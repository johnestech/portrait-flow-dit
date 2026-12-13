import pytest
import torch
from src.rope import apply_2d_rope, build_2d_rope_cache


def test_rope_shapes_and_norm_preservation():
    cos, sin = build_2d_rope_cache(16, 16, head_dim=64)
    assert cos.shape == (256, 64)
    assert sin.shape == (256, 64)
    x = torch.randn(2, 12, 256, 64)
    y = apply_2d_rope(x, cos, sin)
    assert y.shape == x.shape
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)


def test_rope_relative_2d_translation_invariance():
    cos, sin = build_2d_rope_cache(16, 16, head_dim=64)
    q = torch.randn(1, 1, 256, 64)
    k = torch.randn(1, 1, 256, 64)
    q[:, :, 1 * 16 + 2] = q[:, :, 5 * 16 + 7]
    k[:, :, 3 * 16 + 5] = k[:, :, 7 * 16 + 10]
    qr = apply_2d_rope(q, cos, sin)
    kr = apply_2d_rope(k, cos, sin)
    dot1 = (qr[0, 0, 1 * 16 + 2] * kr[0, 0, 3 * 16 + 5]).sum()
    dot2 = (qr[0, 0, 5 * 16 + 7] * kr[0, 0, 7 * 16 + 10]).sum()
    assert torch.allclose(dot1, dot2, atol=1e-4)


def test_rope_stage2_resolution_coordinate_scaling():
    cos_16, sin_16 = build_2d_rope_cache(16, 16, head_dim=64, base_grid=16)
    cos_32, sin_32 = build_2d_rope_cache(32, 32, head_dim=64, base_grid=16)
    assert cos_32.shape == (1024, 64)
    assert torch.isfinite(cos_32).all() and torch.isfinite(sin_32).all()
    assert torch.allclose(cos_16[0], cos_32[0], atol=1e-6)
    assert torch.allclose(cos_16[-1], cos_32[-1], atol=1e-5)


def test_rope_rejects_invalid_head_dim():
    with pytest.raises(ValueError):
        build_2d_rope_cache(16, 16, head_dim=62)
