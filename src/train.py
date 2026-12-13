from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.cache import IMAGENET_MEAN, IMAGENET_STD, stage_shards_to_local
from src.config import ExperimentConfig, load_config, save_config
from src.dataset import ShardedLatentDataset
from src.dit import PortraitDiT
from src.ema import EMAModel
from src.encoders import DualTextEncoder
from src.flow import (
    flow_matching_loss,
    rectified_flow_interpolate,
    sample_logit_normal_timesteps,
)
from src.metrics import compute_feature_stats, frechet_distance
from src.repa import REPAProjector, dequantize_dino_features, repa_cosine_loss, repa_weight_schedule
from src.sampler import sample_flow_ode
from src.vae import FluxVAEWrapper


FIXED_VAL_PROMPTS = [
    "Close-up portrait of a young woman with wavy auburn hair and green eyes, warm golden hour sunlight, shallow depth of field.",
    "Candid photograph of a middle-aged Black man with short locs and rectangular glasses smiling softly outdoors in natural daylight.",
    "Studio headshot of an elderly East Asian woman with silver hair in a bun, gentle expression, soft diffused key light.",
    "Portrait of a South Asian man in his thirties with a neatly trimmed beard wearing a navy collared shirt, crisp natural window light.",
    "Close-up portrait of a young Latina woman with curly dark hair and small gold hoop earrings, warm indoor lighting, blurred cafe background.",
    "Editorial portrait of a bearded Nordic man with blue eyes and weathered skin, dramatic directional side lighting against a dark backdrop.",
    "Natural daylight portrait of a smiling teenage boy with freckles and messy brown hair wearing a gray hoodie in a park.",
    "High-detail studio portrait of a Middle Eastern woman wearing a dark green headscarf, expressive brown eyes, soft rim lighting.",
]


def save_checkpoint_atomic(state: dict, path: str | Path, keep_last: int = 2) -> None:
    """Write checkpoint once via temp-file + atomic rename, update latest.json pointer, and prune old files."""
    ckpt_path = Path(path)
    ckpt_dir = ckpt_path.parent
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tmp_path = ckpt_path.with_suffix(path.suffix + ".tmp" if isinstance(path, Path) else ckpt_path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, ckpt_path)

    pointer_path = ckpt_dir / "latest.json"
    pointer_tmp = ckpt_dir / "latest.json.tmp"
    pointer_tmp.write_text(json.dumps({"checkpoint": ckpt_path.name}, indent=2), encoding="utf-8")
    os.replace(pointer_tmp, pointer_path)

    if keep_last > 0:
        epoch_files = sorted(ckpt_dir.glob("epoch_*.pt"))
        for old in epoch_files[:-keep_last]:
            if old != ckpt_path:
                old.unlink(missing_ok=True)


def load_latest_checkpoint(ckpt_dir: str | Path) -> Path | None:
    directory = Path(ckpt_dir)
    if not directory.exists():
        return None
    pointer_path = directory / "latest.json"
    if pointer_path.exists():
        try:
            name = json.loads(pointer_path.read_text(encoding="utf-8")).get("checkpoint")
            if name and (directory / name).exists():
                return directory / name
        except (ValueError, OSError):
            pass
    legacy_latest = directory / "latest.pt"
    if legacy_latest.exists():
        return legacy_latest
    epoch_files = sorted(directory.glob("epoch_*.pt"))
    return epoch_files[-1] if epoch_files else None


def _build_cosine_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    lr: float,
    min_lr: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    min_ratio = min_lr / max(lr, 1e-12)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_step(
    model: nn.Module,
    repa_proj: REPAProjector | None,
    text_encoder,
    batch: dict,
    cfg: ExperimentConfig,
    repa_weight: float,
    device: torch.device | str,
    use_bf16: bool = False,
    rng: random.Random | None = None,
    fixed_noise: torch.Tensor | None = None,
    fixed_t: torch.Tensor | None = None,
) -> dict:
    """Compute Rectified Flow + optional REPA alignment loss for one micro-batch."""
    dev = torch.device(device)
    z0 = batch["latent"].to(device=dev, dtype=torch.float32)
    bsz = z0.shape[0]
    prompts = list(batch["prompt"])

    with torch.no_grad():
        t5_hidden, t5_mask, siglip_pooled = text_encoder.encode(
            prompts, cfg_drop_prob=cfg.data.cfg_drop_prob, rng=rng
        )
        t5_hidden = t5_hidden.to(device=dev)
        t5_mask = t5_mask.to(device=dev)
        siglip_pooled = siglip_pooled.to(device=dev)

    noise = fixed_noise.to(device=dev, dtype=torch.float32) if fixed_noise is not None else torch.randn_like(z0)
    if fixed_t is not None:
        t = fixed_t.to(device=dev, dtype=torch.float32)
    else:
        t = sample_logit_normal_timesteps(
            bsz,
            device=dev,
            mean=cfg.flow.logit_mean,
            std=cfg.flow.logit_std,
            shift=cfg.flow.resolution_shift,
            eps=cfg.flow.t_eps,
        )

    zt, v_target = rectified_flow_interpolate(z0, noise, t)
    use_repa = (
        cfg.repa.enabled
        and repa_proj is not None
        and repa_weight > 0.0
        and "dino_q" in batch
        and "dino_scale" in batch
    )
    autocast_enabled = bool(use_bf16 and dev.type == "cuda")

    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=autocast_enabled):
        if use_repa:
            v_pred, repa_hidden = model(
                zt, t, t5_hidden, t5_mask, siglip_pooled, return_repa_layer=cfg.repa.layer_idx
            )
            proj_feats = repa_proj(repa_hidden)
        else:
            v_pred = model(zt, t, t5_hidden, t5_mask, siglip_pooled, return_repa_layer=None)
            proj_feats = None

    fm_loss = flow_matching_loss(v_pred, v_target)
    if use_repa and proj_feats is not None:
        dino_target = dequantize_dino_features(
            batch["dino_q"].to(dev), batch["dino_scale"].to(dev)
        )
        repa_loss = repa_cosine_loss(proj_feats, dino_target)
        total_loss = fm_loss + repa_weight * repa_loss
        repa_loss_val = float(repa_loss.item())
    else:
        total_loss = fm_loss
        repa_loss_val = 0.0

    return {
        "loss_tensor": total_loss,
        "loss": float(total_loss.item()),
        "fm_loss": float(fm_loss.item()),
        "repa_loss": repa_loss_val,
        "repa_weight": float(repa_weight if use_repa else 0.0),
    }


def _tensor_to_pil_list(images: torch.Tensor) -> list[Image.Image]:
    arr = ((images.float().clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round().to(torch.uint8)
    arr_np = arr.permute(0, 2, 3, 1).cpu().numpy()
    return [Image.fromarray(a) for a in arr_np]


@torch.no_grad()
def save_fixed_val_grid(
    model: nn.Module,
    ema: EMAModel,
    text_encoder: DualTextEncoder,
    vae: FluxVAEWrapper,
    cfg: ExperimentConfig,
    out_path: Path,
    device: torch.device,
    dtype: torch.dtype,
    steps: int = 28,
) -> None:
    """Render fixed-seed 2x4 portrait validation grid using EMA weights."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(FIXED_VAL_PROMPTS)
    latent_hw = cfg.train.resolution // 8

    t5_c, mask_c, sig_c = text_encoder.encode(FIXED_VAL_PROMPTS, cfg_drop_prob=0.0)
    t5_u, mask_u, sig_u = text_encoder.get_uncond_embeddings(n)

    gen = torch.Generator(device=device).manual_seed(2026)
    noise = torch.randn((n, cfg.model.in_channels, latent_hw, latent_hw), generator=gen, device=device, dtype=dtype)

    was_training = model.training
    model.eval()
    with ema.average_parameters(model):
        with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
            z0 = sample_flow_ode(
                model,
                noise,
                t5_c,
                mask_c,
                sig_c,
                t5_u,
                mask_u,
                sig_u,
                steps=steps,
                solver="heun",
                guidance_mode="apg",
                guidance_scale=5.0,
                apg_eta=0.0,
                resolution_shift=cfg.flow.resolution_shift,
            )
    if was_training:
        model.train()

    decoded = vae.decode(z0)
    pil_imgs = _tensor_to_pil_list(decoded)
    tile = cfg.train.resolution
    grid = Image.new("RGB", (tile * 4, tile * 2))
    for i, im in enumerate(pil_imgs):
        r, c = divmod(i, 4)
        grid.paste(im.resize((tile, tile)), (c * tile, r * tile))
    grid.save(out_path)


@torch.no_grad()
def run_inline_validation(
    model: nn.Module,
    ema: EMAModel,
    text_encoder: DualTextEncoder,
    vae: FluxVAEWrapper,
    dino_model,
    val_dir: Path,
    cfg: ExperimentConfig,
    num_samples: int,
    device: torch.device,
    dtype: torch.dtype,
    eval_batch_size: int = 32,
) -> dict[str, float]:
    """Fast inline EMA evaluation: val Flow-MSE + FD-DINOv2 + SigLIP-2 alignment."""
    meta_path = val_dir / "val_metadata.json"
    if not meta_path.exists():
        return {}
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    ffhq_meta = [m for m in metadata if m["source"] == "ffhq"]
    sfhq_meta = [m for m in metadata if m["source"] == "sfhq"]
    half = max(num_samples // 2, 2)
    selected = ffhq_meta[:half] + sfhq_meta[:half]
    if len(selected) < 4:
        return {}

    was_training = model.training
    model.eval()

    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    latent_hw = cfg.train.resolution // 8

    # 1. Validation Flow-MSE on cached val latents.
    val_flow_mse = 0.0
    val_lat_file = val_dir / ("val_latents_256.pt" if cfg.train.resolution == 256 else "val_latents_512_sub.pt")
    val_lat_key = "latents_256" if cfg.train.resolution == 256 else "latents_512"

    dino_feats_by_src: dict[str, list[np.ndarray]] = {"ffhq": [], "sfhq": []}
    siglip_cosines: list[float] = []

    with ema.average_parameters(model):
        if val_lat_file.exists():
            lat_file_dict = torch.load(val_lat_file, map_location="cpu", weights_only=False)
            lat_blob = lat_file_dict[val_lat_key]
            lat_prompts = lat_file_dict.get("prompts") or [m["prompt"] for m in metadata]
            n_mse = min(len(lat_blob), 256, len(lat_prompts))
            mse_vals = []
            gen_mse = torch.Generator(device=device).manual_seed(999)
            for s in range(0, n_mse, eval_batch_size):
                z_clean = lat_blob[s : s + eval_batch_size].to(device=device, dtype=torch.float32)
                b_prompts = list(lat_prompts[s : s + len(z_clean)])
                t5_c, m_c, sig_c = text_encoder.encode(b_prompts, cfg_drop_prob=0.0)
                noise = torch.randn(z_clean.shape, generator=gen_mse, device=device, dtype=torch.float32)
                t = torch.linspace(0.05, 0.95, len(z_clean), device=device, dtype=torch.float32)
                zt, vt = rectified_flow_interpolate(z_clean, noise, t)
                with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
                    vp = model(zt, t, t5_c, m_c, sig_c)
                mse_vals.append(float(flow_matching_loss(vp, vt).item()))
            val_flow_mse = float(np.mean(mse_vals)) if mse_vals else 0.0

        # 2. Sample images with 20 Euler steps (APG w=5.0) for fast FD-DINOv2 & SigLIP-2.
        gen_sample = torch.Generator(device=device).manual_seed(20260)
        for s in range(0, len(selected), eval_batch_size):
            chunk = selected[s : s + eval_batch_size]
            prompts = [c["prompt"] for c in chunk]
            sources = [c["source"] for c in chunk]
            bsz = len(chunk)

            t5_c, m_c, sig_c = text_encoder.encode(prompts, cfg_drop_prob=0.0)
            t5_u, m_u, sig_u = text_encoder.get_uncond_embeddings(bsz)
            noise = torch.randn(
                (bsz, cfg.model.in_channels, latent_hw, latent_hw),
                generator=gen_sample,
                device=device,
                dtype=dtype,
            )
            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
                z0 = sample_flow_ode(
                    model,
                    noise,
                    t5_c,
                    m_c,
                    sig_c,
                    t5_u,
                    m_u,
                    sig_u,
                    steps=20,
                    solver="euler",
                    guidance_mode="apg",
                    guidance_scale=5.0,
                    apg_eta=0.0,
                    resolution_shift=cfg.flow.resolution_shift,
                )
            imgs = vae.decode(z0).float()  # [-1, 1], [B, 3, H, W]

            # DINOv2 CLS features on 224x224
            imgs_01 = imgs * 0.5 + 0.5
            x224 = F.interpolate(imgs_01, size=(224, 224), mode="bicubic", align_corners=False, antialias=True)
            x224 = ((x224 - mean_t) / std_t).to(dtype=dtype)
            cls_feats = dino_model(pixel_values=x224).last_hidden_state[:, 0, :].float().cpu().numpy()
            for i, src in enumerate(sources):
                dino_feats_by_src[src].append(cls_feats[i])

            # SigLIP-2 image-text cosine similarity on 256x256
            x256 = F.interpolate(imgs, size=(256, 256), mode="bicubic", align_corners=False, antialias=True)
            img_out = text_encoder.siglip_model.get_image_features(pixel_values=x256.to(dtype=dtype))
            img_emb = img_out if isinstance(img_out, torch.Tensor) else img_out.pooler_output
            img_emb = F.normalize(img_emb.float(), dim=-1, eps=1e-6)
            cos = (img_emb * sig_c.float()).sum(dim=-1).cpu().tolist()
            siglip_cosines.extend(cos)

    if was_training:
        model.train()

    fd_scores = []
    out_metrics: dict[str, float] = {
        "val_flow_mse": val_flow_mse,
        "siglip2_score": float(np.mean(siglip_cosines)) if siglip_cosines else 0.0,
    }
    for src in ("ffhq", "sfhq"):
        ref_path = val_dir / f"ref_{src}_stats.npz"
        if ref_path.exists() and len(dino_feats_by_src[src]) >= 2:
            ref = np.load(ref_path)
            mu_g, cov_g = compute_feature_stats(np.stack(dino_feats_by_src[src], axis=0))
            fd = frechet_distance(mu_g, cov_g, ref["dino_mu"], ref["dino_cov"])
            out_metrics[f"fd_dinov2_{src}"] = fd
            fd_scores.append(fd)
    if fd_scores:
        out_metrics["fd_dinov2"] = float(np.mean(fd_scores))
    return out_metrics


def _capture_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict | None) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def run_training(cfg: ExperimentConfig, resume: bool = True) -> Path:
    """End-to-end auto-resuming trainer for Stage 1 (256px + REPA), Stage 2 (512px), or ablation."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = bool(cfg.train.use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    random.seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    torch.manual_seed(cfg.train.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.train.seed)

    drive_root = Path(cfg.data.drive_root)
    drive_shards = drive_root / "cache" / "shards"
    val_dir = drive_root / "val_stats"
    ckpt_dir = drive_root / "checkpoints" / cfg.train.run_name
    grid_dir = ckpt_dir / "eval_grids"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, ckpt_dir / "config.yaml")

    if cfg.data.stage_shards_to_local and drive_shards.exists():
        shard_dir = stage_shards_to_local(drive_shards, cfg.data.local_cache_dir, stage=cfg.train.stage)
    else:
        shard_dir = drive_shards

    dataset = ShardedLatentDataset(shard_dir, stage=cfg.train.stage, shuffle_shards=True, seed=cfg.train.seed)
    num_samples = len(dataset)
    steps_per_epoch = max(num_samples // (cfg.train.batch_size * cfg.train.grad_accum_steps), 1)
    total_opt_steps = steps_per_epoch * cfg.train.epochs

    model = PortraitDiT(cfg.model).to(device)
    repa_proj = (
        REPAProjector(cfg.model.hidden_dim, cfg.repa.projector_hidden_dim, cfg.repa.target_dim).to(device)
        if cfg.repa.enabled
        else None
    )

    # Optionally initialize Stage 2 from Stage 1 EMA weights before creating EMA/optimizer.
    resume_path = load_latest_checkpoint(ckpt_dir) if resume else None
    if resume_path is None and cfg.train.init_from_ema_path:
        init_path = Path(cfg.train.init_from_ema_path)
        if not init_path.exists():
            raise FileNotFoundError(f"init_from_ema_path not found: {init_path}")
        blob = torch.load(init_path, map_location="cpu", weights_only=False)
        state_dict = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
        model.load_state_dict(state_dict, strict=True)
        print(f"Initialized Stage {cfg.train.stage} weights from {init_path}")

    ema = EMAModel(model, decay=cfg.train.ema_decay, warmup_steps=cfg.train.ema_warmup_steps)
    params = list(model.parameters()) + (list(repa_proj.parameters()) if repa_proj is not None else [])
    optimizer = torch.optim.AdamW(
        params,
        lr=cfg.train.lr,
        betas=cfg.train.betas,
        weight_decay=cfg.train.weight_decay,
    )
    scheduler = _build_cosine_lr_scheduler(
        optimizer, cfg.train.warmup_steps, total_opt_steps, cfg.train.lr, cfg.train.min_lr
    )

    start_epoch = 0
    global_step = 0
    best_fd_dinov2 = float("inf")

    if resume_path is not None:
        print(f"Resuming full training state from {resume_path}")
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        if repa_proj is not None and ckpt.get("repa_proj") is not None:
            repa_proj.load_state_dict(ckpt["repa_proj"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"])
        global_step = int(ckpt["global_step"])
        best_fd_dinov2 = float(ckpt.get("best_fd_dinov2", float("inf")))
        _restore_rng_state(ckpt.get("rng_state"))
        print(f"Resumed at epoch {start_epoch}/{cfg.train.epochs} (step {global_step})")

    compiled_model = model
    if cfg.train.use_compile and device.type == "cuda":
        try:
            compiled_model = torch.compile(model)
        except Exception as exc:
            print(f"torch.compile unavailable ({exc}); running eager mode.")
            compiled_model = model

    text_encoder = DualTextEncoder(
        t5_repo=cfg.data.t5_repo,
        siglip_repo=cfg.data.siglip_repo,
        max_t5_length=cfg.data.t5_max_length,
        device=device,
        dtype=dtype,
    )
    vae = FluxVAEWrapper(repo_id=cfg.data.vae_repo, device=device, dtype=dtype)
    from transformers import AutoModel

    dino_eval = AutoModel.from_pretrained(cfg.data.dinov2_repo, torch_dtype=dtype).to(device)
    dino_eval.requires_grad_(False)
    dino_eval.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Run '{cfg.train.run_name}' | Stage {cfg.train.stage} ({cfg.train.resolution}px) | "
        f"DiT params: {n_params:,} | Samples: {num_samples:,} | Device: {device} ({dtype})"
    )

    metrics_log = ckpt_dir / "metrics.jsonl"
    ablation_log = ckpt_dir / "ablation_metrics.jsonl"
    py_rng = random.Random(cfg.train.seed + start_epoch)

    for epoch in range(start_epoch, cfg.train.epochs):
        dataset.set_epoch(epoch)
        loader = DataLoader(
            dataset,
            batch_size=cfg.train.batch_size,
            num_workers=cfg.data.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
        )
        repa_w = (
            repa_weight_schedule(
                epoch, cfg.train.epochs, cfg.repa.weight, cfg.repa.anneal_start_frac
            )
            if cfg.repa.enabled
            else 0.0
        )

        model.train()
        if repa_proj is not None:
            repa_proj.train()

        t0 = time.time()
        accum_loss = 0.0
        accum_fm = 0.0
        accum_repa = 0.0
        micro_count = 0
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(loader, total=num_samples // cfg.train.batch_size, desc=f"Epoch {epoch + 1}/{cfg.train.epochs}")
        for step_idx, batch in enumerate(pbar, start=1):
            step_out = train_one_step(
                model=compiled_model,
                repa_proj=repa_proj,
                text_encoder=text_encoder,
                batch=batch,
                cfg=cfg,
                repa_weight=repa_w,
                device=device,
                use_bf16=use_bf16,
                rng=py_rng,
            )
            scaled_loss = step_out["loss_tensor"] / float(cfg.train.grad_accum_steps)
            scaled_loss.backward()

            accum_loss += step_out["loss"]
            accum_fm += step_out["fm_loss"]
            accum_repa += step_out["repa_loss"]
            micro_count += 1

            if step_idx % cfg.train.grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(params, cfg.train.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)
                global_step += 1

                if global_step % 50 == 0:
                    pbar.set_postfix(
                        fm=f"{step_out['fm_loss']:.4f}",
                        repa=f"{step_out['repa_loss']:.3f}",
                        lr=f"{scheduler.get_last_lr()[0]:.2e}",
                    )

        ep_num = epoch + 1
        elapsed = time.time() - t0
        row = {
            "epoch": ep_num,
            "global_step": global_step,
            "loss": accum_loss / max(micro_count, 1),
            "fm_loss": accum_fm / max(micro_count, 1),
            "repa_loss": accum_repa / max(micro_count, 1),
            "repa_weight": repa_w,
            "lr": scheduler.get_last_lr()[0],
            "elapsed_sec": round(elapsed, 1),
        }

        if ep_num in cfg.train.ablation_eval_epochs and cfg.train.ablation_eval_samples > 0:
            ab_metrics = run_inline_validation(
                model, ema, text_encoder, vae, dino_eval, val_dir, cfg,
                num_samples=cfg.train.ablation_eval_samples, device=device, dtype=dtype,
            )
            ab_entry = {"epoch": ep_num, "global_step": global_step, "repa_enabled": cfg.repa.enabled, **ab_metrics}
            with open(ablation_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(ab_entry) + "\n")
            row.update({f"ablation_{k}": v for k, v in ab_metrics.items()})

        if ep_num % cfg.train.eval_every_epochs == 0 or ep_num == cfg.train.epochs:
            val_metrics = run_inline_validation(
                model, ema, text_encoder, vae, dino_eval, val_dir, cfg,
                num_samples=cfg.train.eval_num_samples, device=device, dtype=dtype,
            )
            row.update(val_metrics)
            fd_val = val_metrics.get("fd_dinov2")
            if fd_val is not None and fd_val < best_fd_dinov2:
                best_fd_dinov2 = fd_val
                with ema.average_parameters(model):
                    ema_blob = {
                        "model": {k: v.detach().cpu().to(torch.bfloat16) for k, v in model.state_dict().items()},
                        "model_config": asdict(cfg.model),
                        "stage": cfg.train.stage,
                        "resolution": cfg.train.resolution,
                        "epoch": ep_num,
                        "global_step": global_step,
                        "fd_dinov2": best_fd_dinov2,
                    }
                    tmp_best = ckpt_dir / "best_ema.pt.tmp"
                    torch.save(ema_blob, tmp_best)
                    os.replace(tmp_best, ckpt_dir / "best_ema.pt")

        if ep_num % cfg.train.grid_every_epochs == 0 or ep_num == cfg.train.epochs:
            save_fixed_val_grid(
                model, ema, text_encoder, vae, cfg,
                grid_dir / f"stage{cfg.train.stage}_epoch_{ep_num:03d}.png",
                device=device, dtype=dtype,
            )

        with open(metrics_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        fd_disp = row.get("fd_dinov2", row.get("ablation_fd_dinov2", float("nan")))
        sig_disp = row.get("siglip2_score", row.get("ablation_siglip2_score", float("nan")))
        print(
            f"Epoch {ep_num}/{cfg.train.epochs} ({elapsed:.1f}s) | "
            f"fm={row['fm_loss']:.4f} repa={row['repa_loss']:.3f} (w={repa_w:.2f}) | "
            f"fd_dinov2={fd_disp:.2f} siglip2={sig_disp:.3f} best={best_fd_dinov2:.2f}",
            flush=True,
        )

        if ep_num % cfg.train.save_every_epochs == 0 or ep_num == cfg.train.epochs:
            ckpt_state = {
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "repa_proj": repa_proj.state_dict() if repa_proj is not None else None,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "stage": cfg.train.stage,
                "epoch": ep_num,
                "global_step": global_step,
                "best_fd_dinov2": best_fd_dinov2,
                "rng_state": _capture_rng_state(),
                "config": asdict(cfg),
            }
            save_checkpoint_atomic(
                ckpt_state, ckpt_dir / f"epoch_{ep_num:04d}.pt", keep_last=cfg.train.keep_last_checkpoints
            )

    # Save compact final EMA weights for downstream Stage 2 init or inference.
    stage_ema_path = ckpt_dir / f"stage{cfg.train.stage}_ema.pt"
    with ema.average_parameters(model):
        final_blob = {
            "model": {k: v.detach().cpu().to(torch.bfloat16) for k, v in model.state_dict().items()},
            "model_config": asdict(cfg.model),
            "stage": cfg.train.stage,
            "resolution": cfg.train.resolution,
            "epoch": cfg.train.epochs,
            "global_step": global_step,
            "best_fd_dinov2": best_fd_dinov2,
        }
        tmp_final = stage_ema_path.with_suffix(".pt.tmp")
        torch.save(final_blob, tmp_final)
        os.replace(tmp_final, stage_ema_path)

    print(f"Stage {cfg.train.stage} complete. Final EMA weights saved to {stage_ema_path}")
    return stage_ema_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PortraitFlow-DiT with Rectified Flow + REPA")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--override", type=str, nargs="*", default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.override)
    run_training(cfg, resume=not args.no_resume)


if __name__ == "__main__":
    main()
