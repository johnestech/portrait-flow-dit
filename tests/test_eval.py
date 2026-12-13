import json
from pathlib import Path
import pytest
from PIL import Image
from src.eval import format_eval_markdown, load_prompts_for_image_dir


def test_format_eval_markdown_contains_both_splits_and_metrics():
    results = {
        "checkpoint": "best_ema.pt",
        "resolution": 512,
        "splits": {
            "val_ffhq": {"fid": 12.34, "fd_dinov2": 45.67, "siglip2_score": 0.312, "num_samples": 2000},
            "val_sfhq": {"fid": 8.91, "fd_dinov2": 32.10, "siglip2_score": 0.348, "num_samples": 2000},
        },
    }
    md = format_eval_markdown(results)
    assert "val_ffhq" in md and "val_sfhq" in md
    assert "12.34" in md and "45.67" in md and "0.312" in md
    assert "FID" in md and "FD-DINOv2" in md and "SigLIP-2" in md


def test_load_prompts_for_image_dir_validates_files(tmp_path: Path):
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    Image.new("RGB", (32, 32), color=(120, 80, 40)).save(img_dir / "000.png")
    prompts_json = tmp_path / "prompts.json"
    prompts_json.write_text(json.dumps({"000.png": "a smiling person"}), encoding="utf-8")

    pairs = load_prompts_for_image_dir(img_dir, prompts_json)
    assert len(pairs) == 1
    assert pairs[0][0].name == "000.png" and pairs[0][1] == "a smiling person"

    bad_json = tmp_path / "bad.json"
    bad_json.write_text(json.dumps({"missing.png": "missing"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_prompts_for_image_dir(img_dir, bad_json)
