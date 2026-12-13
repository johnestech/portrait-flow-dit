from __future__ import annotations

import torch
import torch.nn.functional as F


def shift_timesteps(t: torch.Tensor, shift: float) -> torch.Tensor:
    """Apply SD3/FLUX resolution-dependent timestep warp: s * t / (1 + (s - 1) * t)."""
    if shift == 1.0:
        return t
    return (shift * t) / (1.0 + (shift - 1.0) * t)


def sample_logit_normal_timesteps(
    batch_size: int,
    device: torch.device | str,
    mean: float = 0.0,
    std: float = 1.0,
    shift: float = 1.0,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Sample continuous flow timesteps t in [eps, 1 - eps] from a logit-normal prior."""
    u = torch.randn((batch_size,), device=device, dtype=torch.float32) * std + mean
    t = torch.sigmoid(u)
    t = shift_timesteps(t, shift)
    return t.clamp(min=eps, max=1.0 - eps)


def rectified_flow_interpolate(
    z0: torch.Tensor,
    noise: torch.Tensor,
    t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Linear interpolant from clean latent z0 (t=0) to Gaussian noise (t=1).

    Returns (z_t, target_velocity) where z_t = (1 - t) * z0 + t * noise and
    v* = d(z_t)/dt = noise - z0.
    """
    t_view = t.to(device=z0.device, dtype=z0.dtype).view(-1, *([1] * (z0.ndim - 1)))
    zt = (1.0 - t_view) * z0 + t_view * noise
    v_target = noise - z0
    return zt, v_target


def flow_matching_loss(v_pred: torch.Tensor, v_target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(v_pred.float(), v_target.float())
