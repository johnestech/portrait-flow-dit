import json
from pathlib import Path
import torch
from src.config import ExperimentConfig, ModelConfig, RepaConfig, TrainConfig
from src.dit import PortraitDiT
from src.ema import EMAModel
from src.repa import REPAProjector, quantize_dino_features
from src.train import load_latest_checkpoint, save_checkpoint_atomic, train_one_step


class _StubTextEncoder:
    def __init__(self, t5_dim: int = 64, siglip_dim: int = 48, seq_len: int = 8) -> None:
        self.t5_dim = t5_dim
        self.siglip_dim = siglip_dim
        self.seq_len = seq_len

    def encode(self, prompts, cfg_drop_prob: float = 0.0, rng=None):
        bsz = len(prompts)
        gen = torch.Generator().manual_seed(123)
        t5 = torch.randn(bsz, self.seq_len, self.t5_dim, generator=gen)
        mask = torch.ones(bsz, self.seq_len, dtype=torch.bool)
        siglip = torch.randn(bsz, self.siglip_dim, generator=gen)
        return t5, mask, siglip


def _tiny_cfg() -> ExperimentConfig:
    return ExperimentConfig(
        model=ModelConfig(
            in_channels=16,
            patch_size=2,
            hidden_dim=64,
            depth=4,
            num_heads=4,
            mlp_hidden_dim=128,
            t5_dim=64,
            siglip_dim=48,
            base_grid=8,
        ),
        repa=RepaConfig(
            enabled=True,
            layer_idx=2,
            projector_hidden_dim=128,
            target_dim=32,
            weight=0.5,
            anneal_start_frac=0.85,
        ),
        train=TrainConfig(
            stage=1,
            resolution=128,
            epochs=5,
            batch_size=2,
            lr=3e-3,
            use_bf16=False,
            use_compile=False,
        ),
    )


def test_single_batch_overfit_reduces_flow_and_repa_losses():
    torch.manual_seed(7)
    cfg = _tiny_cfg()
    model = PortraitDiT(cfg.model)
    repa_proj = REPAProjector(cfg.model.hidden_dim, cfg.repa.projector_hidden_dim, cfg.repa.target_dim)
    ema = EMAModel(model, decay=0.9, warmup_steps=5)
    enc = _StubTextEncoder()
    opt = torch.optim.AdamW(list(model.parameters()) + list(repa_proj.parameters()), lr=cfg.train.lr)

    z0 = torch.randn(2, 16, 16, 16)
    dino_raw = torch.randn(2, 64, 32)
    dino_q, dino_scale = quantize_dino_features(dino_raw)
    batch = {
        "latent": z0,
        "dino_q": dino_q,
        "dino_scale": dino_scale,
        "prompt": ["portrait a", "portrait b"],
    }
    fixed_noise = torch.randn_like(z0)
    fixed_t = torch.tensor([0.35, 0.65])

    first = None
    last = None
    for _ in range(18):
        opt.zero_grad(set_to_none=True)
        metrics = train_one_step(
            model=model,
            repa_proj=repa_proj,
            text_encoder=enc,
            batch=batch,
            cfg=cfg,
            repa_weight=0.5,
            device="cpu",
            fixed_noise=fixed_noise,
            fixed_t=fixed_t,
        )
        metrics["loss_tensor"].backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(repa_proj.parameters()), 1.0)
        opt.step()
        ema.update(model)
        if first is None:
            first = metrics
        last = metrics

    assert last["fm_loss"] < first["fm_loss"] * 0.7
    assert last["repa_loss"] < first["repa_loss"] - 0.3
    assert ema.num_updates == 18


def test_atomic_checkpoint_pruning_and_exact_resume(tmp_path: Path):
    cfg = _tiny_cfg()
    model = PortraitDiT(cfg.model)
    repa_proj = REPAProjector(cfg.model.hidden_dim, cfg.repa.projector_hidden_dim, cfg.repa.target_dim)
    ema = EMAModel(model, decay=0.99, warmup_steps=10)
    opt = torch.optim.AdamW(list(model.parameters()) + list(repa_proj.parameters()), lr=1e-3)

    ckpt_dir = tmp_path / "ckpts"
    for ep in (5, 10, 15):
        with torch.no_grad():
            model.final_linear.bias.fill_(float(ep))
        ema.update(model)
        state = {
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "repa_proj": repa_proj.state_dict(),
            "optimizer": opt.state_dict(),
            "stage": 1,
            "epoch": ep,
            "global_step": ep * 10,
            "best_fd_dinov2": 25.0 - ep,
        }
        save_checkpoint_atomic(state, ckpt_dir / f"epoch_{ep:04d}.pt", keep_last=2)

    # Simulate an interrupted temp file left behind after a crash
    (ckpt_dir / "epoch_0020.pt.tmp").write_bytes(b"corrupt")

    rolling = sorted(p.name for p in ckpt_dir.glob("epoch_*.pt"))
    assert rolling == ["epoch_0010.pt", "epoch_0015.pt"]
    latest = load_latest_checkpoint(ckpt_dir)
    assert latest is not None and latest.name == "epoch_0015.pt"

    restored = torch.load(latest, map_location="cpu", weights_only=False)
    m2 = PortraitDiT(cfg.model)
    ema2 = EMAModel(m2, decay=0.99, warmup_steps=10)
    m2.load_state_dict(restored["model"])
    ema2.load_state_dict(restored["ema"])

    assert restored["epoch"] == 15
    assert restored["global_step"] == 150
    assert restored["best_fd_dinov2"] == 10.0
    assert torch.allclose(m2.final_linear.bias, model.final_linear.bias)
    assert ema2.num_updates == ema.num_updates
