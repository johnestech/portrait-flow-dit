import torch
from src.config import ModelConfig
from src.dit import PortraitDiT


def _tiny_cfg() -> ModelConfig:
    return ModelConfig(
        in_channels=16,
        patch_size=2,
        hidden_dim=128,
        depth=4,
        num_heads=4,
        mlp_hidden_dim=256,
        t5_dim=64,
        siglip_dim=48,
        base_grid=8,
    )


def test_dit_zero_init_output_and_repa_hook():
    model = PortraitDiT(_tiny_cfg())
    x = torch.randn(2, 16, 16, 16)
    t = torch.tensor([0.2, 0.8])
    t5 = torch.randn(2, 10, 64)
    mask = torch.ones(2, 10, dtype=torch.bool)
    siglip = torch.randn(2, 48)

    vel, repa_h = model(x, t, t5, mask, siglip, return_repa_layer=2)
    assert vel.shape == (2, 16, 16, 16)
    assert repa_h.shape == (2, 64, 128)
    assert torch.allclose(vel, torch.zeros_like(vel), atol=1e-6)
    assert torch.isfinite(repa_h).all()

    vel_only = model(x, t, t5, mask, siglip, return_repa_layer=None)
    assert isinstance(vel_only, torch.Tensor)
    assert vel_only.shape == (2, 16, 16, 16)


def test_dit_stage1_to_stage2_resolution_and_gradients():
    model = PortraitDiT(_tiny_cfg())
    torch.nn.init.normal_(model.final_linear.weight, std=0.02)
    t = torch.tensor([0.5])
    t5 = torch.randn(1, 8, 64)
    mask = torch.tensor([[1, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.bool)
    siglip = torch.randn(1, 48)

    for hw in (16, 32):
        x = torch.randn(1, 16, hw, hw, requires_grad=True)
        out = model(x, t, t5, mask, siglip)
        assert out.shape == (1, 16, hw, hw)
        assert torch.isfinite(out).all()
        out.pow(2).mean().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()


def test_dit_cross_attention_padding_invariance_and_empty_prompt():
    model = PortraitDiT(_tiny_cfg()).eval()
    torch.nn.init.normal_(model.final_linear.weight, std=0.02)
    for blk in model.blocks:
        torch.nn.init.normal_(blk.cross_attn.out_proj.weight, std=0.02)
        blk.cross_attn_gate.data.fill_(0.5)

    x = torch.randn(1, 16, 16, 16)
    t = torch.tensor([0.4])
    siglip = torch.randn(1, 48)
    t5_a = torch.randn(1, 8, 64)
    t5_b = t5_a.clone()
    t5_b[:, 1:, :] = torch.randn(1, 7, 64) * 100.0
    mask = torch.tensor([[1, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.bool)

    with torch.no_grad():
        out_a = model(x, t, t5_a, mask, siglip)
        out_b = model(x, t, t5_b, mask, siglip)
    assert torch.isfinite(out_a).all()
    assert torch.allclose(out_a, out_b, atol=1e-5)


def test_dit_b2_parameter_count_in_spec_range():
    cfg = ModelConfig()
    model = PortraitDiT(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    assert 150_000_000 <= n_params <= 220_000_000
