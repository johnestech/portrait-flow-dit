from __future__ import annotations

import torch
from src.flow import shift_timesteps


class APGMomentumBuffer:
    """Running momentum buffer for Adaptive Projected Guidance (Sadat et al.)."""

    def __init__(self, momentum: float = -0.5) -> None:
        self.momentum = float(momentum)
        self.running_average: torch.Tensor | None = None

    def update(self, update_vec: torch.Tensor) -> torch.Tensor:
        if self.momentum == 0.0:
            return update_vec
        if self.running_average is None:
            self.running_average = update_vec.clone()
        else:
            self.running_average = update_vec + self.momentum * self.running_average
        return self.running_average


def apply_apg(
    v_cond: torch.Tensor,
    v_uncond: torch.Tensor,
    guidance_scale: float,
    eta: float = 0.0,
    norm_threshold: float = 15.0,
    buffer: APGMomentumBuffer | None = None,
) -> torch.Tensor:
    """Adaptive Projected Guidance: downweight guidance parallel to v_cond to avoid oversaturation."""
    orig_dtype = v_cond.dtype
    vc = v_cond.float()
    vu = v_uncond.float()
    diff = vc - vu

    if buffer is not None:
        diff = buffer.update(diff)

    reduce_dims = tuple(range(1, vc.ndim))
    if norm_threshold > 0.0:
        diff_norm = diff.norm(p=2, dim=reduce_dims, keepdim=True).clamp(min=1e-6)
        scale_factor = torch.clamp(norm_threshold / diff_norm, max=1.0)
        diff = diff * scale_factor

    # Decompose diff into components parallel and orthogonal to v_cond.
    vc_unit = vc / vc.norm(p=2, dim=reduce_dims, keepdim=True).clamp(min=1e-6)
    diff_parallel = (diff * vc_unit).sum(dim=reduce_dims, keepdim=True) * vc_unit
    diff_orthogonal = diff - diff_parallel

    guided_diff = eta * diff_parallel + diff_orthogonal
    return (vc + (guidance_scale - 1.0) * guided_diff).to(dtype=orig_dtype)


def slerp(v0: torch.Tensor, v1: torch.Tensor, alpha: float) -> torch.Tensor:
    """Spherical linear interpolation between two latent tensors."""
    a = float(alpha)
    if a <= 0.0:
        return v0.clone()
    if a >= 1.0:
        return v1.clone()

    orig_dtype = v0.dtype
    x0 = v0.float().flatten(1)
    x1 = v1.float().flatten(1)

    n0 = x0.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    n1 = x1.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    u0 = x0 / n0
    u1 = x1 / n1

    dot = (u0 * u1).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)

    # Fall back to linear interpolation when tensors are nearly collinear.
    linear = (1.0 - a) * x0 + a * x1
    s0 = torch.sin((1.0 - a) * omega) / sin_omega.clamp(min=1e-6)
    s1 = torch.sin(a * omega) / sin_omega.clamp(min=1e-6)
    target_norm = (1.0 - a) * n0 + a * n1
    spherical = (s0 * u0 + s1 * u1) * target_norm

    out = torch.where(dot.abs() > 0.9995, linear, spherical)
    return out.reshape_as(v0).to(dtype=orig_dtype)


@torch.no_grad()
def sample_flow_ode(
    model: torch.nn.Module,
    noise: torch.Tensor,
    t5_cond: torch.Tensor,
    t5_mask_cond: torch.Tensor | None,
    siglip_cond: torch.Tensor,
    t5_uncond: torch.Tensor | None = None,
    t5_mask_uncond: torch.Tensor | None = None,
    siglip_uncond: torch.Tensor | None = None,
    steps: int = 28,
    solver: str = "heun",
    guidance_mode: str = "apg",
    guidance_scale: float = 5.0,
    apg_eta: float = 0.0,
    apg_norm_threshold: float = 15.0,
    apg_momentum: float = -0.5,
    resolution_shift: float = 1.0,
    return_trajectory: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
    """Integrate the Rectified Flow ODE from t=1 (noise) to t=0 (clean latent)."""
    if solver not in ("euler", "heun"):
        raise ValueError(f"Unsupported solver {solver!r}; expected 'euler' or 'heun'")
    if guidance_mode not in ("cfg", "apg"):
        raise ValueError(f"Unsupported guidance_mode {guidance_mode!r}; expected 'cfg' or 'apg'")

    device = noise.device
    bsz = noise.shape[0]
    t_grid = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
    t_grid = shift_timesteps(t_grid, resolution_shift)

    use_guidance = guidance_scale != 1.0
    if use_guidance and (t5_uncond is None or siglip_uncond is None):
        raise ValueError("Unconditional embeddings are required when guidance_scale != 1.0")

    apg_buf = APGMomentumBuffer(momentum=apg_momentum) if guidance_mode == "apg" else None

    if use_guidance:
        t5_both = torch.cat((t5_uncond, t5_cond), dim=0)
        siglip_both = torch.cat((siglip_uncond, siglip_cond), dim=0)
        mask_both = (
            torch.cat((t5_mask_uncond, t5_mask_cond), dim=0)
            if (t5_mask_cond is not None and t5_mask_uncond is not None)
            else None
        )

    def predict_velocity(z_curr: torch.Tensor, t_scalar: float, update_apg: bool) -> torch.Tensor:
        t_batch = torch.full((bsz,), t_scalar, device=device, dtype=torch.float32)
        if not use_guidance:
            return model(z_curr, t_batch, t5_cond, t5_mask_cond, siglip_cond)

        z_in = torch.cat((z_curr, z_curr), dim=0)
        t_in = torch.cat((t_batch, t_batch), dim=0)
        v_both = model(z_in, t_in, t5_both, mask_both, siglip_both)
        v_u, v_c = v_both.chunk(2, dim=0)
        if guidance_mode == "cfg":
            return v_u + guidance_scale * (v_c - v_u)
        return apply_apg(
            v_c,
            v_u,
            guidance_scale=guidance_scale,
            eta=apg_eta,
            norm_threshold=apg_norm_threshold,
            buffer=apg_buf if update_apg else None,
        )

    z = noise.float()
    trajectory: list[torch.Tensor] = []

    for i in range(steps):
        t_curr = float(t_grid[i].item())
        t_next = float(t_grid[i + 1].item())
        dt = t_next - t_curr  # negative since t moves 1 -> 0

        v1 = predict_velocity(z.to(dtype=noise.dtype), t_curr, update_apg=True).float()
        if return_trajectory:
            trajectory.append((z - t_curr * v1).to(dtype=noise.dtype).cpu())

        z_euler = z + dt * v1
        if solver == "heun" and t_next > 1e-6:
            v2 = predict_velocity(z_euler.to(dtype=noise.dtype), t_next, update_apg=False).float()
            z = z + 0.5 * dt * (v1 + v2)
        else:
            z = z_euler

    z_out = z.to(dtype=noise.dtype)
    if return_trajectory:
        return z_out, trajectory
    return z_out
