import torch
from src.flow import (
    flow_matching_loss,
    rectified_flow_interpolate,
    sample_logit_normal_timesteps,
    shift_timesteps,
)


def test_rectified_flow_endpoints_and_velocity():
    z0 = torch.randn(4, 16, 8, 8)
    eps = torch.randn_like(z0)
    t = torch.tensor([0.0, 0.25, 0.5, 1.0])
    zt, v_target = rectified_flow_interpolate(z0, eps, t)
    assert torch.allclose(zt[0], z0[0], atol=1e-6)
    assert torch.allclose(zt[3], eps[3], atol=1e-6)
    assert torch.allclose(zt[2], 0.5 * z0[2] + 0.5 * eps[2], atol=1e-6)
    assert torch.allclose(v_target, eps - z0, atol=1e-6)
    recovered_z0 = zt - t.view(-1, 1, 1, 1) * v_target
    assert torch.allclose(recovered_z0, z0, atol=1e-5)


def test_logit_normal_and_resolution_shift():
    torch.manual_seed(0)
    t_s1 = sample_logit_normal_timesteps(10000, device="cpu", shift=1.0)
    t_s2 = sample_logit_normal_timesteps(10000, device="cpu", shift=2.0)
    assert t_s1.min() >= 1e-4 and t_s1.max() <= 1.0 - 1e-4
    assert abs(t_s1.mean().item() - 0.5) < 0.02
    assert t_s2.mean().item() > t_s1.mean().item() + 0.08
    grid = torch.tensor([0.0, 0.5, 1.0])
    shifted = shift_timesteps(grid, shift=2.0)
    assert torch.allclose(shifted, torch.tensor([0.0, 2.0 / 3.0, 1.0]), atol=1e-6)


def test_flow_matching_loss_float32():
    a = torch.randn(2, 16, 8, 8, dtype=torch.bfloat16)
    b = torch.randn_like(a)
    loss = flow_matching_loss(a, b)
    assert loss.dtype == torch.float32
    assert loss.ndim == 0
    assert loss.item() > 0.0
