from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import ModelConfig
from src.rope import apply_2d_rope, build_2d_rope_cache


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(dtype=x.dtype)


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class SinusoidalTimestepEmbedding(nn.Module):
    def __init__(self, hidden_dim: int, freq_dim: int = 256) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def _sinusoidal(self, t: torch.Tensor) -> torch.Tensor:
        # Scale t in [0, 1] to [0, 1000] so sinusoidal frequencies span the full noise range.
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        args = (t.float() * 1000.0).unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat((args.cos(), args.sin()), dim=-1)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        emb = self._sinusoidal(t).to(dtype=self.mlp[0].weight.dtype)
        return self.mlp(emb)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate_val = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.w_out = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, val = self.w_gate_val(x).chunk(2, dim=-1)
        return self.w_out(F.silu(gate) * val)


class SelfAttention2D(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, n_tok, dim = x.shape
        qkv = self.qkv(x).reshape(bsz, n_tok, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each [B, H, N, Dh]

        q = apply_2d_rope(self.q_norm(q), cos, sin)
        k = apply_2d_rope(self.k_norm(k), cos, sin)

        attn = F.scaled_dot_product_attention(q, k, v)
        out = attn.transpose(1, 2).reshape(bsz, n_tok, dim)
        return self.out_proj(out)


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.kv_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, n_tok, dim = x.shape
        ctx_len = context.shape[1]

        q = self.q_proj(x).reshape(bsz, n_tok, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(context).reshape(bsz, ctx_len, 2, self.num_heads, self.head_dim)
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)

        q = self.q_norm(q)
        k = self.k_norm(k)

        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = attn.transpose(1, 2).reshape(bsz, n_tok, dim)
        return self.out_proj(out)


class DiTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_hidden_dim: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.self_attn = SelfAttention2D(dim, num_heads)

        self.norm_ca = RMSNorm(dim)
        self.cross_attn = CrossAttention(dim, num_heads)
        self.cross_attn_gate = nn.Parameter(torch.zeros(1))

        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, mlp_hidden_dim)

        self.adaln_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim),
        )
        nn.init.zeros_(self.adaln_mlp[1].weight)
        nn.init.zeros_(self.adaln_mlp[1].bias)

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaln_mlp(c).chunk(6, dim=-1)
        )

        x = x + gate_msa.unsqueeze(1) * self.self_attn(
            _modulate(self.norm1(x), shift_msa, scale_msa), cos, sin
        )
        x = x + torch.tanh(self.cross_attn_gate) * self.cross_attn(
            self.norm_ca(x), context, context_mask
        )
        x = x + gate_mlp.unsqueeze(1) * self.mlp(
            _modulate(self.norm2(x), shift_mlp, scale_mlp)
        )
        return x


class PortraitDiT(nn.Module):
    """Custom Diffusion Transformer with 2D RoPE, QK-Norm, SwiGLU, AdaLN-Zero, and Cross-Attention."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        dim = cfg.hidden_dim
        self.patch_size = cfg.patch_size
        self.in_channels = cfg.in_channels
        self.head_dim = dim // cfg.num_heads

        self.patch_embed = nn.Conv2d(
            cfg.in_channels, dim, kernel_size=cfg.patch_size, stride=cfg.patch_size
        )
        self.time_embed = SinusoidalTimestepEmbedding(dim)
        self.pooled_embed = nn.Sequential(
            RMSNorm(cfg.siglip_dim),
            nn.Linear(cfg.siglip_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.caption_proj = nn.Sequential(
            RMSNorm(cfg.t5_dim),
            nn.Linear(cfg.t5_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

        self.blocks = nn.ModuleList(
            [DiTBlock(dim, cfg.num_heads, cfg.mlp_hidden_dim) for _ in range(cfg.depth)]
        )

        self.final_norm = RMSNorm(dim)
        self.final_adaln = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.final_linear = nn.Linear(dim, cfg.patch_size * cfg.patch_size * cfg.in_channels)

        self._init_weights()

        # Precompute float32 2D RoPE buffers for Stage 1 (base_grid) and Stage 2 (2 * base_grid)
        # so torch.compile traces with zero graph breaks or dict mutations.
        cos_s1, sin_s1 = build_2d_rope_cache(
            cfg.base_grid, cfg.base_grid, self.head_dim, base_grid=cfg.base_grid, theta=cfg.rope_theta
        )
        cos_s2, sin_s2 = build_2d_rope_cache(
            cfg.base_grid * 2, cfg.base_grid * 2, self.head_dim, base_grid=cfg.base_grid, theta=cfg.rope_theta
        )
        self.register_buffer("_rope_cos_s1", cos_s1, persistent=False)
        self.register_buffer("_rope_sin_s1", sin_s1, persistent=False)
        self.register_buffer("_rope_cos_s2", cos_s2, persistent=False)
        self.register_buffer("_rope_sin_s2", sin_s2, persistent=False)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.patch_embed.weight.view(self.patch_embed.weight.shape[0], -1))
        if self.patch_embed.bias is not None:
            nn.init.zeros_(self.patch_embed.bias)

        # Re-zero AdaLN-Zero and final output projections after Xavier sweep.
        for blk in self.blocks:
            nn.init.zeros_(blk.adaln_mlp[1].weight)
            nn.init.zeros_(blk.adaln_mlp[1].bias)
            nn.init.zeros_(blk.cross_attn_gate)
        nn.init.zeros_(self.final_adaln[1].weight)
        nn.init.zeros_(self.final_adaln[1].bias)
        nn.init.zeros_(self.final_linear.weight)
        nn.init.zeros_(self.final_linear.bias)

    def _get_rope(
        self, grid_h: int, grid_w: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if grid_h == self.cfg.base_grid and grid_w == self.cfg.base_grid:
            return self._rope_cos_s1, self._rope_sin_s1
        if grid_h == self.cfg.base_grid * 2 and grid_w == self.cfg.base_grid * 2:
            return self._rope_cos_s2, self._rope_sin_s2
        return build_2d_rope_cache(
            grid_h=grid_h,
            grid_w=grid_w,
            head_dim=self.head_dim,
            base_grid=self.cfg.base_grid,
            theta=self.cfg.rope_theta,
            device=device,
            dtype=torch.float32,
        )

    def _unpatchify(self, x: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        bsz = x.shape[0]
        p = self.patch_size
        c = self.in_channels
        x = x.reshape(bsz, grid_h, grid_w, p, p, c)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        return x.reshape(bsz, c, grid_h * p, grid_w * p)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        t5_hidden: torch.Tensor,
        t5_mask: torch.Tensor | None,
        siglip_pooled: torch.Tensor,
        return_repa_layer: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bsz, _, height, width = x.shape
        if height % self.patch_size != 0 or width % self.patch_size != 0:
            raise ValueError(
                f"Latent spatial size ({height}, {width}) must be divisible by patch_size={self.patch_size}"
            )
        grid_h, grid_w = height // self.patch_size, width // self.patch_size

        # Patchify: [B, C, H, W] -> [B, N, D]
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        cos, sin = self._get_rope(grid_h, grid_w, tokens.device)

        # Branchless guard computed once per forward pass so TorchDynamo produces 0 graph breaks.
        attn_mask = None
        if t5_mask is not None:
            valid = t5_mask.to(dtype=torch.bool).clone()
            valid[:, 0] = valid[:, 0] | (~valid.any(dim=-1))
            attn_mask = valid[:, None, None, :]

        c = self.time_embed(t) + self.pooled_embed(siglip_pooled)  # [B, D]
        context = self.caption_proj(t5_hidden)  # [B, L, D]

        repa_hidden: torch.Tensor | None = None
        for idx, blk in enumerate(self.blocks, start=1):
            tokens = blk(tokens, c, context, attn_mask, cos, sin)
            if return_repa_layer is not None and idx == return_repa_layer:
                repa_hidden = tokens

        shift, scale = self.final_adaln(c).chunk(2, dim=-1)
        out = self.final_linear(_modulate(self.final_norm(tokens), shift, scale))
        velocity = self._unpatchify(out, grid_h, grid_w)  # [B, C, H, W]

        if return_repa_layer is not None:
            if repa_hidden is None:
                raise ValueError(
                    f"return_repa_layer={return_repa_layer} out of bounds for depth={len(self.blocks)}"
                )
            return velocity, repa_hidden
        return velocity
