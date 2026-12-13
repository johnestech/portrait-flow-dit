from pathlib import Path
import pytest
from src.config import ExperimentConfig, load_config, save_config


def test_load_stage1_config_values():
    cfg = load_config(Path("configs/dit_b2_stage1_256.yaml"))
    assert isinstance(cfg, ExperimentConfig)
    assert cfg.model.in_channels == 16
    assert cfg.model.patch_size == 2
    assert cfg.model.hidden_dim == 768
    assert cfg.model.depth == 12
    assert cfg.model.num_heads == 12
    assert cfg.model.mlp_hidden_dim == 2048
    assert cfg.model.t5_dim == 1024
    assert cfg.model.siglip_dim == 768
    assert cfg.flow.resolution_shift == 1.0
    assert cfg.repa.enabled is True
    assert cfg.repa.layer_idx == 4
    assert cfg.repa.weight == 0.5
    assert cfg.train.stage == 1
    assert cfg.train.resolution == 256
    assert cfg.train.epochs == 70
    assert cfg.train.batch_size == 128


def test_load_stage2_and_ablation_and_overrides(tmp_path):
    s2 = load_config(
        Path("configs/dit_b2_stage2_512.yaml"),
        overrides=["train.lr=5e-5", "train.epochs=10"],
    )
    assert s2.train.stage == 2
    assert s2.train.resolution == 512
    assert s2.flow.resolution_shift == 2.0
    assert s2.repa.enabled is False
    assert s2.train.lr == pytest.approx(5e-5)
    assert s2.train.epochs == 10

    ab = load_config(Path("configs/ablation_no_repa.yaml"))
    assert ab.repa.enabled is False
    assert ab.train.epochs == 15
    assert ab.train.ablation_eval_epochs == [3, 6, 9, 12, 15]

    out = tmp_path / "roundtrip.yaml"
    save_config(s2, out)
    reloaded = load_config(out)
    assert reloaded.train.lr == pytest.approx(5e-5)
