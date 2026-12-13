from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from src.cache import IMAGENET_MEAN, IMAGENET_STD, _load_dinov2, _load_inception_extractor
from src.config import ModelConfig
from src.dit import PortraitDiT
from src.encoders import DualTextEncoder
from src.metrics import compute_feature_stats, frechet_distance
from src.sampler import sample_flow_ode
from src.vae import FluxVAEWrapper


def format_eval_markdown(results: dict) -> str:
    """Format benchmark JSON results as a clean Markdown table."""
    lines = [
        f"### Evaluation Summary (`{results.get('checkpoint', 'unknown')}`, {results.get('resolution', '?')}px)",
        "",
        "| Split | Samples | FID (Inception-v3) | FD-DINOv2 | SigLIP-2 Alignment |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for split_name, metrics in results.get("splits", {}).items():
        n = metrics.get("num_samples", "-")
        fid = f"{metrics['fid']:.2f}" if "fid" in metrics else "-"
        fd = f"{metrics['fd_dinov2']:.2f}" if "fd_dinov2" in metrics else "-"
        sig = f"{metrics['siglip2_score']:.3f}" if "siglip2_score" in metrics else "-"
        lines.append(f"| `{split_name}` | {n} | {fid} | {fd} | {sig} |")
    return "\n".join(lines) + "\n"


def load_prompts_for_image_dir(
    image_dir: str | Path,
    prompts_json: str | Path,
) -> list[tuple[Path, str]]:
    """Load filename -> prompt mapping and verify every referenced image file exists."""
    img_root = Path(image_dir)
    raw = json.loads(Path(prompts_json).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = list(raw.items())
    elif isinstance(raw, list):
        items = [(entry["filename"], entry["prompt"]) for entry in raw]
    else:
        raise ValueError("prompts_json must be a dict {filename: prompt} or list of {filename, prompt}")

    pairs: list[tuple[Path, str]] = []
    for fname, prompt in items:
        path = img_root / fname
        if not path.exists():
            raise ValueError(f"Referenced image not found: {path}")
        pairs.append((path, str(prompt)))
    return pairs


@torch.no_grad()
def _score_tensor_batch(
    imgs_m1_1: torch.Tensor,
    siglip_text_embs: torch.Tensor,
    inception,
    dino,
    siglip_model,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    imgs_01 = imgs_m1_1.float().clamp(-1.0, 1.0) * 0.5 + 0.5

    x299 = F.interpolate(imgs_01, size=(299, 299), mode="bicubic", align_corners=False, antialias=True)
    x299 = (x299 - mean_t) / std_t
    inc_feats = inception(x299).float().cpu().numpy()

    x224 = F.interpolate(imgs_01, size=(224, 224), mode="bicubic", align_corners=False, antialias=True)
    x224 = ((x224 - mean_t) / std_t).to(dtype=dtype)
    dino_cls = dino(pixel_values=x224).last_hidden_state[:, 0, :].float().cpu().numpy()

    x256 = F.interpolate(imgs_m1_1.float(), size=(256, 256), mode="bicubic", align_corners=False, antialias=True)
    img_out = siglip_model.get_image_features(pixel_values=x256.to(dtype=dtype))
    img_emb = img_out if isinstance(img_out, torch.Tensor) else img_out.pooler_output
    img_emb = F.normalize(img_emb.float(), dim=-1, eps=1e-6)
    cos = (img_emb * siglip_text_embs.float()).sum(dim=-1).cpu().tolist()
    return inc_feats, dino_cls, cos


def load_ema_model(ckpt_path: str | Path, device: torch.device, dtype: torch.dtype) -> tuple[PortraitDiT, dict]:
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m_cfg = ModelConfig(**blob["model_config"]) if "model_config" in blob else ModelConfig()
    model = PortraitDiT(m_cfg).to(device=device, dtype=dtype)
    state_dict = blob["model"] if "model" in blob else blob
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, blob


@torch.no_grad()
def evaluate_checkpoint(
    ckpt_path: str | Path,
    val_stats_dir: str | Path,
    output_dir: str | Path,
    resolution: int | None = None,
    num_per_split: int = 2000,
    steps: int = 28,
    solver: str = "heun",
    guidance_mode: str = "apg",
    guidance_scale: float = 5.0,
    apg_eta: float = 0.0,
    resolution_shift: float | None = None,
    batch_size: int = 32,
    seed: int = 2026,
) -> dict:
    """Evaluate a trained EMA PortraitDiT checkpoint on held-out Real FFHQ and SFHQ-T2I splits."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    model, blob = load_ema_model(ckpt_path, device=device, dtype=dtype)
    res = int(resolution or blob.get("resolution", 512))
    shift = float(resolution_shift if resolution_shift is not None else (2.0 if res >= 512 else 1.0))
    latent_hw = res // 8

    vae = FluxVAEWrapper(device=device, dtype=dtype)
    text_encoder = DualTextEncoder(device=device, dtype=dtype)
    inception = _load_inception_extractor(device=device)
    dino = _load_dinov2("facebook/dinov2-base", device=device, dtype=dtype)

    val_root = Path(val_stats_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((val_root / "val_metadata.json").read_text(encoding="utf-8"))

    results = {
        "checkpoint": str(ckpt_path),
        "resolution": res,
        "steps": steps,
        "solver": solver,
        "guidance_mode": guidance_mode,
        "guidance_scale": guidance_scale,
        "apg_eta": apg_eta,
        "resolution_shift": shift,
        "splits": {},
    }

    for src in ("ffhq", "sfhq"):
        ref_path = val_root / f"ref_{src}_stats.npz"
        if not ref_path.exists():
            continue
        ref = np.load(ref_path)
        split_meta = [m for m in metadata if m["source"] == src][:num_per_split]
        if len(split_meta) < 2:
            continue

        inc_list, dino_list, cos_list = [], [], []
        sample_tiles: list[Image.Image] = []
        gen = torch.Generator(device=device).manual_seed(seed + (0 if src == "ffhq" else 10000))

        for start in tqdm(range(0, len(split_meta), batch_size), desc=f"Evaluating val_{src} ({res}px)"):
            chunk = split_meta[start : start + batch_size]
            prompts = [c["prompt"] for c in chunk]
            bsz = len(prompts)

            t5_c, m_c, sig_c = text_encoder.encode(prompts, cfg_drop_prob=0.0)
            t5_u, m_u, sig_u = text_encoder.get_uncond_embeddings(bsz)
            noise = torch.randn(
                (bsz, model.in_channels, latent_hw, latent_hw),
                generator=gen,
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
                    steps=steps,
                    solver=solver,
                    guidance_mode=guidance_mode,
                    guidance_scale=guidance_scale,
                    apg_eta=apg_eta,
                    resolution_shift=shift,
                )
            imgs = vae.decode(z0)
            inc_b, dino_b, cos_b = _score_tensor_batch(
                imgs, sig_c, inception, dino, text_encoder.siglip_model, device=device, dtype=dtype
            )
            inc_list.append(inc_b)
            dino_list.append(dino_b)
            cos_list.extend(cos_b)

            if len(sample_tiles) < 16:
                arr = ((imgs.float().clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round().to(torch.uint8)
                for im_arr in arr.permute(0, 2, 3, 1).cpu().numpy():
                    if len(sample_tiles) < 16:
                        sample_tiles.append(Image.fromarray(im_arr))

        inc_mu, inc_cov = compute_feature_stats(np.concatenate(inc_list, axis=0))
        dino_mu, dino_cov = compute_feature_stats(np.concatenate(dino_list, axis=0))
        fid = frechet_distance(inc_mu, inc_cov, ref["inception_mu"], ref["inception_cov"])
        fd_dino = frechet_distance(dino_mu, dino_cov, ref["dino_mu"], ref["dino_cov"])
        results["splits"][f"val_{src}"] = {
            "num_samples": len(split_meta),
            "fid": round(fid, 4),
            "fd_dinov2": round(fd_dino, 4),
            "siglip2_score": round(float(np.mean(cos_list)), 4),
        }

        if sample_tiles:
            montage = Image.new("RGB", (res * 4, res * 4))
            for idx, tile_im in enumerate(sample_tiles[:16]):
                r, c = divmod(idx, 4)
                montage.paste(tile_im.resize((res, res)), (c * res, r * res))
            montage.save(out_root / f"samples_val_{src}_{res}px.png")

    (out_root / "eval_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    summary_md = format_eval_markdown(results)
    (out_root / "eval_summary.md").write_text(summary_md, encoding="utf-8")
    print(summary_md)
    return results


@torch.no_grad()
def evaluate_image_dir(
    image_dir: str | Path,
    prompts_json: str | Path,
    ref_stats_npz: str | Path,
    batch_size: int = 64,
) -> dict:
    """Score-only benchmark path for externally generated images (e.g. legacy CelebA-HQ v2 exports)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    pairs = load_prompts_for_image_dir(image_dir, prompts_json)
    ref = np.load(ref_stats_npz)
    text_encoder = DualTextEncoder(device=device, dtype=dtype)
    inception = _load_inception_extractor(device=device)
    dino = _load_dinov2("facebook/dinov2-base", device=device, dtype=dtype)

    inc_list, dino_list, cos_list = [], [], []
    for start in tqdm(range(0, len(pairs), batch_size), desc="Scoring image directory"):
        chunk = pairs[start : start + batch_size]
        tensors = []
        prompts = []
        for path, prompt in chunk:
            with Image.open(path) as im:
                rgb = im.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC)
                arr = torch.from_numpy(np.asarray(rgb, dtype=np.float32)).permute(2, 0, 1) / 127.5 - 1.0
                tensors.append(arr)
                prompts.append(prompt)
        imgs = torch.stack(tensors, dim=0).to(device)
        _, _, sig_c = text_encoder.encode(prompts, cfg_drop_prob=0.0)
        inc_b, dino_b, cos_b = _score_tensor_batch(
            imgs, sig_c, inception, dino, text_encoder.siglip_model, device=device, dtype=dtype
        )
        inc_list.append(inc_b)
        dino_list.append(dino_b)
        cos_list.extend(cos_b)

    inc_mu, inc_cov = compute_feature_stats(np.concatenate(inc_list, axis=0))
    dino_mu, dino_cov = compute_feature_stats(np.concatenate(dino_list, axis=0))
    return {
        "num_samples": len(pairs),
        "fid": round(frechet_distance(inc_mu, inc_cov, ref["inception_mu"], ref["inception_cov"]), 4),
        "fd_dinov2": round(frechet_distance(dino_mu, dino_cov, ref["dino_mu"], ref["dino_cov"]), 4),
        "siglip2_score": round(float(np.mean(cos_list)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PortraitFlow-DiT using FID, FD-DINOv2, and SigLIP-2")
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--val-stats-dir", type=str, default="/content/drive/MyDrive/portrait_flow_dit/val_stats")
    parser.add_argument("--output-dir", type=str, default="/content/drive/MyDrive/portrait_flow_dit/eval_outputs")
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--num-per-split", type=int, default=2000)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--solver", type=str, default="heun", choices=["euler", "heun"])
    parser.add_argument("--guidance-mode", type=str, default="apg", choices=["apg", "cfg"])
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-image-dir", type=str, default=None)
    parser.add_argument("--prompts-json", type=str, default=None)
    parser.add_argument("--ref-stats-npz", type=str, default=None)
    args = parser.parse_args()

    if args.eval_image_dir:
        if not args.prompts_json or not args.ref_stats_npz:
            raise ValueError("--prompts-json and --ref-stats-npz are required with --eval-image-dir")
        out = evaluate_image_dir(
            args.eval_image_dir, args.prompts_json, args.ref_stats_npz, batch_size=args.batch_size
        )
        print(json.dumps(out, indent=2))
    elif args.ckpt:
        evaluate_checkpoint(
            ckpt_path=args.ckpt,
            val_stats_dir=args.val_stats_dir,
            output_dir=args.output_dir,
            resolution=args.resolution,
            num_per_split=args.num_per_split,
            steps=args.steps,
            solver=args.solver,
            guidance_mode=args.guidance_mode,
            guidance_scale=args.guidance_scale,
            batch_size=args.batch_size,
        )
    else:
        raise ValueError("Provide either --ckpt or --eval-image-dir")


if __name__ == "__main__":
    main()
