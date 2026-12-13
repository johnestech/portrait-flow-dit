from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image
import torch
from tqdm.auto import tqdm

from src.config import ExperimentConfig, load_config
from src.metrics import compute_feature_stats
from src.repa import quantize_dino_features
from src.vae import FluxVAEWrapper


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def select_sfhq_rows(
    df: pd.DataFrame,
    max_rows: int = 44000,
    val_count: int = 2000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter out DALLE3, prioritize FLUX1_pro -> FLUX1_dev, and split train/val deterministically."""
    clean = df[df["model_used"] != "DALLE3"].dropna(subset=["image_filename", "text_prompt"]).copy()
    priority_map = {"FLUX1_pro": 0, "FLUX1_dev": 1, "FLUX1_schnell": 2, "SDXL": 3}
    clean["_prio"] = clean["model_used"].map(lambda m: priority_map.get(str(m), 4))

    # Shuffle within each quality tier before selecting the top max_rows.
    shuffled = clean.sample(frac=1.0, random_state=seed)
    ranked = shuffled.sort_values("_prio", kind="mergesort").reset_index(drop=True)
    selected = ranked.iloc[:max_rows].drop(columns=["_prio"])
    selected = selected.sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)

    val_df = selected.iloc[:val_count].reset_index(drop=True)
    train_df = selected.iloc[val_count:].reset_index(drop=True)
    return train_df, val_df


def stage_shards_to_local(
    drive_shard_dir: str | Path,
    local_shard_dir: str | Path,
    stage: int,
) -> Path:
    """Copy active-stage shards sequentially from Google Drive to fast local NVMe SSD."""
    src_dir = Path(drive_shard_dir)
    dst_dir = Path(local_shard_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    pattern = f"stage{stage}_shard_*.pt"
    src_files = sorted(src_dir.glob(pattern))
    manifest = src_dir / "manifest.json"
    if manifest.exists():
        shutil.copy2(manifest, dst_dir / "manifest.json")

    for src_path in tqdm(src_files, desc=f"Staging Stage-{stage} shards to NVMe", leave=False):
        dst_path = dst_dir / src_path.name
        if dst_path.exists() and dst_path.stat().st_size == src_path.stat().st_size:
            continue
        tmp_path = dst_path.with_suffix(".pt.tmp")
        shutil.copy2(src_path, tmp_path)
        os.replace(tmp_path, dst_path)
    return dst_dir


def _atomic_torch_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _pil_batch_to_tensor(images: list[Image.Image], size: int) -> torch.Tensor:
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as TF

    tensors = []
    for img in images:
        rgb = img.convert("RGB")
        # Center-crop to square before anti-aliased bicubic resize; never horizontally flip.
        w, h = rgb.size
        if w != h:
            side = min(w, h)
            rgb = TF.center_crop(rgb, [side, side])
        if rgb.size != (size, size):
            rgb = TF.resize(rgb, [size, size], interpolation=InterpolationMode.BICUBIC, antialias=True)
        arr = torch.from_numpy(np.asarray(rgb, dtype=np.float32)).permute(2, 0, 1) / 127.5 - 1.0
        tensors.append(arr)
    return torch.stack(tensors, dim=0)


def _pil_batch_to_imagenet_norm(images: list[Image.Image], size: int) -> torch.Tensor:
    t = (_pil_batch_to_tensor(images, size) + 1.0) * 0.5  # [0, 1]
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
    return (t - mean) / std


def _load_inception_extractor(device: torch.device):
    from torchvision.models import Inception_V3_Weights, inception_v3

    model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, transform_input=True)
    model.fc = torch.nn.Identity()
    model.aux_logits = False
    model.AuxLogits = None
    model.eval().to(device)
    model.requires_grad_(False)
    return model


def _load_dinov2(repo_id: str, device: torch.device, dtype: torch.dtype):
    from transformers import AutoModel

    model = AutoModel.from_pretrained(repo_id, torch_dtype=dtype).to(device)
    model.eval()
    model.requires_grad_(False)
    return model


def _load_sfhq_source(slug: str) -> tuple[pd.DataFrame, Path]:
    import kagglehub

    root = Path(kagglehub.dataset_download(slug))
    csv_matches = glob.glob(str(root / "**" / "SFHQ_T2I_dataset.csv"), recursive=True)
    if not csv_matches:
        raise FileNotFoundError(f"SFHQ_T2I_dataset.csv not found inside {root}")
    csv_path = Path(csv_matches[0])
    image_dir = csv_path.parent / "images"
    if not image_dir.exists():
        img_dirs = glob.glob(str(root / "**" / "images"), recursive=True)
        if not img_dirs:
            raise FileNotFoundError(f"images/ directory not found inside {root}")
        image_dir = Path(img_dirs[0])
    return pd.read_csv(csv_path), image_dir


def _iter_hybrid_records(
    ffhq_ds,
    ffhq_indices: list[int],
    sfhq_df: pd.DataFrame,
    sfhq_image_dir: Path,
    seed: int = 42,
) -> list[tuple[str, int]]:
    """Return deterministic interleaved (source, local_index) schedule without loading images upfront."""
    order: list[tuple[str, int]] = [("ffhq", i) for i in ffhq_indices] + [
        ("sfhq", i) for i in range(len(sfhq_df))
    ]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(order))
    return [order[int(p_idx)] for p_idx in perm]


def _load_single_record(
    src: str,
    idx: int,
    ffhq_ds,
    sfhq_df: pd.DataFrame,
    sfhq_image_dir: Path,
) -> tuple[Image.Image, str, str]:
    if src == "ffhq":
        row = ffhq_ds[idx]
        return row["image"], str(row["text"]).strip(), "ffhq"
    row = sfhq_df.iloc[idx]
    img_path = sfhq_image_dir / str(row["image_filename"])
    with Image.open(img_path) as im:
        img = im.convert("RGB")
    return img, str(row["text_prompt"]).strip(), "sfhq"


@torch.no_grad()
def _compute_and_save_val_stats(
    val_index_schedule: list[tuple[str, int]],
    ffhq_ds,
    sfhq_val_df: pd.DataFrame,
    sfhq_img_dir: Path,
    vae: FluxVAEWrapper,
    dino,
    inception,
    val_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 32,
) -> None:
    """Persist Drive-resident val_stats/ (reference FID/FD-DINOv2 stats + val latents) by streaming."""
    val_dir.mkdir(parents=True, exist_ok=True)
    meta_path = val_dir / "val_metadata.json"
    if (
        meta_path.exists()
        and (val_dir / "ref_ffhq_stats.npz").exists()
        and (val_dir / "ref_sfhq_stats.npz").exists()
        and (val_dir / "val_latents_256.pt").exists()
    ):
        print(f"Validation stats already present in {val_dir}; skipping.")
        return

    latents_256 = []
    latents_512_sub = []
    sub512_counts = {"ffhq": 0, "sfhq": 0}
    metadata = []
    feats = {
        "ffhq": {"inc": [], "dino": []},
        "sfhq": {"inc": [], "dino": []},
    }

    for start in tqdm(range(0, len(val_index_schedule), batch_size), desc="Encoding validation set"):
        chunk_idx = val_index_schedule[start : start + batch_size]
        chunk = [
            _load_single_record(src, idx, ffhq_ds, sfhq_val_df, sfhq_img_dir)
            for src, idx in chunk_idx
        ]
        imgs = [c[0] for c in chunk]
        prompts = [c[1] for c in chunk]
        sources = [c[2] for c in chunk]

        x256 = _pil_batch_to_tensor(imgs, 256)
        z256 = vae.encode(x256, sample_posterior=False).cpu().to(torch.float16)
        latents_256.append(z256)

        # Keep a balanced 512px validation subset (up to 256 FFHQ + 256 SFHQ).
        want_512 = []
        for i, src in enumerate(sources):
            if sub512_counts[src] < 256:
                want_512.append(i)
                sub512_counts[src] += 1
        if want_512:
            x512 = _pil_batch_to_tensor([imgs[i] for i in want_512], 512)
            z512 = vae.encode(x512, sample_posterior=False).cpu().to(torch.float16)
            latents_512_sub.append(z512)

        x299 = _pil_batch_to_imagenet_norm(imgs, 299).to(device)
        inc_out = inception(x299).float().cpu().numpy()

        x224 = _pil_batch_to_imagenet_norm(imgs, 224).to(device, dtype=dtype)
        dino_cls = dino(pixel_values=x224).last_hidden_state[:, 0, :].float().cpu().numpy()

        for i, (prompt, src) in enumerate(zip(prompts, sources)):
            metadata.append({"idx": start + i, "prompt": prompt, "source": src})
            feats[src]["inc"].append(inc_out[i])
            feats[src]["dino"].append(dino_cls[i])

    for src in ("ffhq", "sfhq"):
        if not feats[src]["inc"]:
            continue
        inc_mu, inc_cov = compute_feature_stats(np.stack(feats[src]["inc"], axis=0))
        dino_mu, dino_cov = compute_feature_stats(np.stack(feats[src]["dino"], axis=0))
        np.savez(
            val_dir / f"ref_{src}_stats.npz",
            inception_mu=inc_mu,
            inception_cov=inc_cov,
            dino_mu=dino_mu,
            dino_cov=dino_cov,
            count=len(feats[src]["inc"]),
        )

    _atomic_torch_save({"latents_256": torch.cat(latents_256, dim=0)}, val_dir / "val_latents_256.pt")
    if latents_512_sub:
        _atomic_torch_save(
            {"latents_512": torch.cat(latents_512_sub, dim=0)},
            val_dir / "val_latents_512_sub.pt",
        )
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


@torch.no_grad()
def build_hybrid_cache(
    cfg: ExperimentConfig,
    stages: tuple[int, ...] = (1, 2),
    encode_batch_size: int = 64,
    max_ffhq: int | None = None,
    max_sfhq: int | None = None,
) -> Path:
    """Download FFHQ + SFHQ-T2I and idempotently cache sharded latents, int8 DINOv2, and val_stats."""
    from datasets import load_dataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    drive_root = Path(cfg.data.drive_root)
    shard_dir = drive_root / "cache" / "shards"
    val_dir = drive_root / "val_stats"
    shard_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = shard_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    print(f"Loading FFHQ ({cfg.data.ffhq_repo})...")
    ffhq_ds = load_dataset(cfg.data.ffhq_repo, split="train")
    total_ffhq = min(len(ffhq_ds), max_ffhq) if max_ffhq is not None else len(ffhq_ds)
    ffhq_val_n = min(cfg.data.ffhq_val_count, total_ffhq // 5)
    ffhq_train_idx = list(range(0, total_ffhq - ffhq_val_n))
    ffhq_val_idx = list(range(total_ffhq - ffhq_val_n, total_ffhq))

    print(f"Loading SFHQ-T2I ({cfg.data.sfhq_kaggle_slug})...")
    sfhq_raw, sfhq_img_dir = _load_sfhq_source(cfg.data.sfhq_kaggle_slug)
    sfhq_total = max_sfhq if max_sfhq is not None else cfg.data.sfhq_total_count
    sfhq_val_n = min(cfg.data.sfhq_val_count, sfhq_total // 5)
    sfhq_train_df, sfhq_val_df = select_sfhq_rows(
        sfhq_raw, max_rows=sfhq_total, val_count=sfhq_val_n, seed=cfg.train.seed
    )

    vae = FluxVAEWrapper(repo_id=cfg.data.vae_repo, device=device, dtype=dtype)
    dino = _load_dinov2(cfg.data.dinov2_repo, device=device, dtype=dtype)
    inception = _load_inception_extractor(device=device)

    # 1. Build persistent validation stats on Drive first (streamed to avoid holding 4k PIL images in RAM).
    val_schedule: list[tuple[str, int]] = [("ffhq", idx) for idx in ffhq_val_idx] + [
        ("sfhq", i) for i in range(len(sfhq_val_df))
    ]
    _compute_and_save_val_stats(
        val_schedule,
        ffhq_ds,
        sfhq_val_df,
        sfhq_img_dir,
        vae,
        dino,
        inception,
        val_dir,
        device=device,
        dtype=dtype,
        batch_size=min(encode_batch_size, 32),
    )
    del inception
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Stream interleaved training pairs into fixed-size shards (skipping image I/O on completed shards).
    shard_size = cfg.data.shard_size
    train_schedule = _iter_hybrid_records(
        ffhq_ds, ffhq_train_idx, sfhq_train_df, sfhq_img_dir, seed=cfg.train.seed
    )
    total_train = len(train_schedule)
    expected_shards = (total_train + shard_size - 1) // shard_size

    completed_s1 = set(manifest.get("completed_stage1", []))
    completed_s2 = set(manifest.get("completed_stage2", []))
    need_s1 = 1 in stages and len(completed_s1) < expected_shards
    need_s2 = 2 in stages and len(completed_s2) < expected_shards

    if not need_s1 and not need_s2:
        print(f"All {expected_shards} shards already cached in {shard_dir}; nothing to do.")
        return shard_dir

    pbar = tqdm(total=total_train, desc="Caching hybrid portraits")

    for shard_idx in range(expected_shards):
        s1_path = shard_dir / f"stage1_shard_{shard_idx:04d}.pt"
        s2_path = shard_dir / f"stage2_shard_{shard_idx:04d}.pt"
        write_s1 = (1 in stages) and not (shard_idx in completed_s1 and s1_path.exists())
        write_s2 = (2 in stages) and not (shard_idx in completed_s2 and s2_path.exists())

        shard_entries = train_schedule[shard_idx * shard_size : (shard_idx + 1) * shard_size]
        if not shard_entries:
            break

        if not write_s1 and not write_s2:
            pbar.update(len(shard_entries))
            continue

        batch_imgs: list[Image.Image] = []
        batch_prompts: list[str] = []
        batch_sources: list[str] = []
        for src, idx in shard_entries:
            img, prompt, s_label = _load_single_record(src, idx, ffhq_ds, sfhq_train_df, sfhq_img_dir)
            batch_imgs.append(img)
            batch_prompts.append(prompt)
            batch_sources.append(s_label)

        s1_latents, s1_dino_q, s1_dino_s = [], [], []
        s2_latents = []

        for sub in range(0, len(batch_imgs), encode_batch_size):
            sub_imgs = batch_imgs[sub : sub + encode_batch_size]
            if write_s1:
                x256 = _pil_batch_to_tensor(sub_imgs, 256)
                z256 = vae.encode(x256, sample_posterior=True).cpu().to(torch.float16)
                s1_latents.append(z256)

                x224 = _pil_batch_to_imagenet_norm(sub_imgs, 224).to(device, dtype=dtype)
                # Strip CLS token (index 0) -> [B, 256, 768] spatial 16x16 patch tokens.
                patches = dino(pixel_values=x224).last_hidden_state[:, 1:, :]
                dq, ds = quantize_dino_features(patches)
                s1_dino_q.append(dq.cpu())
                s1_dino_s.append(ds.cpu())

            if write_s2:
                x512 = _pil_batch_to_tensor(sub_imgs, 512)
                z512 = vae.encode(x512, sample_posterior=True).cpu().to(torch.float16)
                s2_latents.append(z512)

            pbar.update(len(sub_imgs))

        if write_s1:
            _atomic_torch_save(
                {
                    "latents_256": torch.cat(s1_latents, dim=0),
                    "dino_q": torch.cat(s1_dino_q, dim=0),
                    "dino_scale": torch.cat(s1_dino_s, dim=0),
                    "prompts": batch_prompts,
                    "sources": batch_sources,
                },
                s1_path,
            )
            completed_s1.add(shard_idx)

        if write_s2:
            _atomic_torch_save(
                {
                    "latents_512": torch.cat(s2_latents, dim=0),
                    "prompts": batch_prompts,
                    "sources": batch_sources,
                },
                s2_path,
            )
            completed_s2.add(shard_idx)

        manifest.update(
            {
                "total_train_samples": total_train,
                "stage1_samples": total_train if len(completed_s1) == expected_shards else None,
                "stage2_samples": total_train if len(completed_s2) == expected_shards else None,
                "ffhq_train_count": len(ffhq_train_idx),
                "sfhq_train_count": len(sfhq_train_df),
                "shard_size": shard_size,
                "expected_shards": expected_shards,
                "completed_stage1": sorted(completed_s1),
                "completed_stage2": sorted(completed_s2),
            }
        )
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    pbar.close()
    print(f"Hybrid cache complete in {shard_dir} ({total_train:,} train samples).")
    return shard_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build sharded FFHQ + SFHQ-T2I latent & DINOv2 cache")
    parser.add_argument("--config", type=str, default="configs/dit_b2_stage1_256.yaml")
    parser.add_argument("--stages", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--override", type=str, nargs="*", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.override)
    build_hybrid_cache(cfg, stages=tuple(args.stages), encode_batch_size=args.batch_size)


if __name__ == "__main__":
    main()
