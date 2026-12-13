import json
import numpy as np
import pandas as pd
from PIL import Image
import torch
from src.cache import _pil_batch_to_tensor, _resolve_sfhq_paths, select_sfhq_rows, stage_shards_to_local
from src.dataset import ShardedLatentDataset
from src.metrics import compute_feature_stats, frechet_distance


def test_select_sfhq_rows_excludes_dalle3_and_prioritizes_flux_pro():
    rows = []
    for i in range(10):
        rows.append({"image_filename": f"dalle_{i}.jpg", "text_prompt": f"dalle {i}", "model_used": "DALLE3"})
    for i in range(12):
        rows.append({"image_filename": f"pro_{i}.jpg", "text_prompt": f"pro {i}", "model_used": "FLUX1_pro"})
    for i in range(10):
        rows.append({"image_filename": f"dev_{i}.jpg", "text_prompt": f"dev {i}", "model_used": "FLUX1_dev"})
    df = pd.DataFrame(rows)

    train_df, val_df = select_sfhq_rows(df, max_rows=16, val_count=4, seed=42)
    assert len(train_df) == 12
    assert len(val_df) == 4
    combined = pd.concat([train_df, val_df], ignore_index=True)
    assert "DALLE3" not in set(combined["model_used"])
    assert (combined["model_used"] == "FLUX1_pro").sum() == 12
    assert set(train_df["image_filename"]).isdisjoint(set(val_df["image_filename"]))


def test_sharded_dataset_and_local_staging(tmp_path):
    drive_shards = tmp_path / "drive_shards"
    drive_shards.mkdir()
    for s in range(2):
        torch.save(
            {
                "latents_256": torch.randn(4, 16, 32, 32, dtype=torch.float16),
                "dino_q": torch.randint(-127, 127, (4, 256, 768), dtype=torch.int8),
                "dino_scale": torch.ones(4, 256, 1, dtype=torch.float16),
                "prompts": [f"prompt {s}_{i}" for i in range(4)],
                "sources": ["ffhq", "sfhq", "ffhq", "sfhq"],
            },
            drive_shards / f"stage1_shard_{s:04d}.pt",
        )
        torch.save(
            {
                "latents_512": torch.randn(4, 16, 64, 64, dtype=torch.float16),
                "prompts": [f"prompt512 {s}_{i}" for i in range(4)],
                "sources": ["ffhq", "sfhq", "ffhq", "sfhq"],
            },
            drive_shards / f"stage2_shard_{s:04d}.pt",
        )
    (drive_shards / "manifest.json").write_text(json.dumps({"stage1_shards": 2, "stage2_shards": 2}))

    local_shards = tmp_path / "local_shards"
    stage_shards_to_local(drive_shards, local_shards, stage=1)
    assert len(list(local_shards.glob("stage1_shard_*.pt"))) == 2
    assert len(list(local_shards.glob("stage2_shard_*.pt"))) == 0

    ds1 = ShardedLatentDataset(local_shards, stage=1, shuffle_shards=False)
    items1 = list(ds1)
    assert len(items1) == 8
    assert items1[0]["latent"].shape == (16, 32, 32)
    assert items1[0]["dino_q"].shape == (256, 768) and items1[0]["dino_q"].dtype == torch.int8
    assert items1[0]["dino_scale"].shape == (256, 1)

    ds2 = ShardedLatentDataset(drive_shards, stage=2, shuffle_shards=False)
    items2 = list(ds2)
    assert len(items2) == 8
    assert items2[0]["latent"].shape == (16, 64, 64)
    assert "dino_q" not in items2[0]


def test_frechet_distance_identical_and_monotonic():
    rng = np.random.default_rng(0)
    # Intentionally rank-deficient (10 samples in 32-D space) to test numerical guard
    x = rng.normal(size=(10, 32))
    mu, cov = compute_feature_stats(x)
    assert mu.dtype == np.float64 and cov.dtype == np.float64
    assert frechet_distance(mu, cov, mu, cov) < 1e-6

    mu_near, cov_near = compute_feature_stats(x + 1.0)
    mu_far, cov_far = compute_feature_stats(x + 3.0)
    d_near = frechet_distance(mu, cov, mu_near, cov_near)
    d_far = frechet_distance(mu, cov, mu_far, cov_far)
    assert 0.0 < d_near < d_far


def test_resolve_sfhq_paths_handles_flat_and_nested_images(tmp_path):
    # Layout 1: Kaggle SFHQ-T2I nested images/images/
    nested_root = tmp_path / "nested"
    (nested_root / "images" / "images").mkdir(parents=True)
    pd.DataFrame(
        [{"image_filename": "FLUX1_pro_001.jpg", "model_used": "FLUX1_pro", "text_prompt": "portrait"}]
    ).to_csv(nested_root / "SFHQ_T2I_dataset.csv", index=False)
    Image.new("RGB", (64, 64), (128, 64, 32)).save(nested_root / "images" / "images" / "FLUX1_pro_001.jpg")

    df_nested, img_dir_nested = _resolve_sfhq_paths(nested_root)
    assert len(df_nested) == 1
    assert img_dir_nested == nested_root / "images" / "images"
    assert (img_dir_nested / "FLUX1_pro_001.jpg").exists()

    # Layout 2: Flat images/
    flat_root = tmp_path / "flat"
    (flat_root / "images").mkdir(parents=True)
    pd.DataFrame(
        [{"image_filename": "FLUX1_dev_001.jpg", "model_used": "FLUX1_dev", "text_prompt": "portrait"}]
    ).to_csv(flat_root / "SFHQ_T2I_dataset.csv", index=False)
    Image.new("RGB", (64, 64), (10, 20, 30)).save(flat_root / "images" / "FLUX1_dev_001.jpg")

    df_flat, img_dir_flat = _resolve_sfhq_paths(flat_root)
    assert len(df_flat) == 1
    assert img_dir_flat == flat_root / "images"


def test_pil_batch_to_tensor_center_crops_and_scales_range():
    imgs = [Image.new("RGB", (96, 64), (255, 0, 128)), Image.new("RGB", (64, 64), (0, 0, 0))]
    t = _pil_batch_to_tensor(imgs, 32)
    assert t.shape == (2, 3, 32, 32)
    assert t.dtype == torch.float32
    assert float(t.min()) >= -1.001 and float(t.max()) <= 1.001
    assert abs(float(t[0, 0].mean()) - 1.0) < 1e-3
    assert abs(float(t[1].mean()) - (-1.0)) < 1e-3
