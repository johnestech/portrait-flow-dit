from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def quantize_dino_features(
    feats: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """L2-normalize DINOv2 patch tokens [B, N, D] and quantize symmetrically to int8."""
    normed = F.normalize(feats.float(), dim=-1, eps=eps)
    max_abs = normed.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    scale = max_abs / 127.0
    q = torch.round(normed / scale).clamp(-127.0, 127.0).to(torch.int8)
    return q, scale.to(torch.float16)


def dequantize_dino_features(
    q: torch.Tensor,
    scale: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reconstruct unit-norm float32 DINOv2 patch tokens from int8 + fp16 per-token scales."""
    rec = q.float() * scale.float()
    return F.normalize(rec, dim=-1, eps=eps)


class REPAProjector(nn.Module):
    """Training-only 3-layer MLP mapping intermediate DiT hidden tokens to DINOv2 space."""

    def __init__(self, in_dim: int = 768, hidden_dim: int = 2048, out_dim: int = 768) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.net(hidden)


def repa_cosine_loss(proj_feats: torch.Tensor, target_feats: torch.Tensor) -> torch.Tensor:
    """Negative mean cosine similarity across [B, N, D] spatial patch tokens."""
    pred_n = F.normalize(proj_feats.float(), dim=-1, eps=1e-6)
    targ_n = F.normalize(target_feats.float(), dim=-1, eps=1e-6)
    return -(pred_n * targ_n).sum(dim=-1).mean()


def repa_weight_schedule(
    epoch: int,
    total_epochs: int,
    base_weight: float = 0.5,
    anneal_start_frac: float = 0.85,
) -> float:
    """HASTE-style schedule: constant base_weight until anneal_start_frac, then linear decay to 0."""
    if base_weight <= 0.0 or total_epochs <= 1:
        return max(0.0, float(base_weight))
    start_epoch = int(total_epochs * anneal_start_frac)
    if epoch < start_epoch:
        return float(base_weight)
    denom = max((total_epochs - 1) - start_epoch, 1)
    progress = min(max((epoch - start_epoch) / denom, 0.0), 1.0)
    return float(base_weight * (1.0 - progress))
