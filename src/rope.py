from __future__ import annotations

import torch


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    # Pair consecutive even/odd channels: (x0, x1, x2, x3, ...) -> (-x1, x0, -x3, x2, ...)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    rotated = torch.stack((-x_odd, x_even), dim=-1)
    return rotated.flatten(-2)


def build_2d_rope_cache(
    grid_h: int,
    grid_w: int,
    head_dim: int,
    base_grid: int = 16,
    theta: float = 10000.0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build 2D axial RoPE (cos, sin) tables of shape [grid_h * grid_w, head_dim].

    Coordinates map linearly onto [0, base_grid - 1] so Stage 1 (16x16) uses exact
    integer positions while Stage 2 (32x32) interpolates smoothly over the same span.
    """
    if head_dim % 4 != 0:
        raise ValueError(f"head_dim must be divisible by 4 for 2D axial RoPE, got {head_dim}")

    axis_dim = head_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, axis_dim, 2, device=device, dtype=torch.float32) / axis_dim)
    )

    # Map [0 .. grid-1] onto [0 .. base_grid-1] so spatial endpoints remain aligned across stages.
    max_pos = float(max(base_grid - 1, 0))
    pos_y = torch.linspace(0.0, max_pos, steps=grid_h, device=device, dtype=torch.float32)
    pos_x = torch.linspace(0.0, max_pos, steps=grid_w, device=device, dtype=torch.float32)

    grid_y, grid_x = torch.meshgrid(pos_y, pos_x, indexing="ij")
    flat_y = grid_y.reshape(-1)  # [N]
    flat_x = grid_x.reshape(-1)  # [N]

    angles_y = torch.outer(flat_y, inv_freq)  # [N, axis_dim / 2]
    angles_x = torch.outer(flat_x, inv_freq)  # [N, axis_dim / 2]

    # Interleave each angle twice to match the even/odd pairing in _rotate_half.
    emb_y = torch.repeat_interleave(angles_y, repeats=2, dim=-1)  # [N, axis_dim]
    emb_x = torch.repeat_interleave(angles_x, repeats=2, dim=-1)  # [N, axis_dim]
    angles = torch.cat((emb_y, emb_x), dim=-1)  # [N, head_dim]

    return angles.cos().to(dtype=dtype), angles.sin().to(dtype=dtype)


def apply_2d_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply precomputed 2D RoPE to x of shape [B, num_heads, N, head_dim]."""
    orig_dtype = x.dtype
    x_f32 = x.float()
    cos_b = cos.float().unsqueeze(0).unsqueeze(0)  # [1, 1, N, head_dim]
    sin_b = sin.float().unsqueeze(0).unsqueeze(0)  # [1, 1, N, head_dim]
    out = x_f32 * cos_b + _rotate_half(x_f32) * sin_b
    return out.to(dtype=orig_dtype)
