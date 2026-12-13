import torch
import torch.nn.functional as F
from src.repa import (
    REPAProjector,
    dequantize_dino_features,
    quantize_dino_features,
    repa_cosine_loss,
    repa_weight_schedule,
)


def test_dino_int8_quantization_accuracy_and_zero_patch_safety():
    feats = torch.randn(4, 256, 768)
    feats[0, 0] = 0.0
    q, scale = quantize_dino_features(feats)
    assert q.dtype == torch.int8 and q.shape == (4, 256, 768)
    assert scale.dtype == torch.float16 and scale.shape == (4, 256, 1)

    rec = dequantize_dino_features(q, scale)
    assert torch.isfinite(rec).all()
    orig_norm = F.normalize(feats[1:], dim=-1)
    cos = (orig_norm * rec[1:]).sum(dim=-1)
    assert cos.min().item() > 0.999


def test_repa_projector_and_loss_bounds():
    proj = REPAProjector(in_dim=128, hidden_dim=256, out_dim=96)
    h = torch.randn(2, 64, 128, requires_grad=True)
    target = F.normalize(torch.randn(2, 64, 96), dim=-1)
    pred = proj(h)
    assert pred.shape == (2, 64, 96)
    loss = repa_cosine_loss(pred, target)
    assert -1.001 <= loss.item() <= 1.001
    loss.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert abs(repa_cosine_loss(target, target).item() + 1.0) < 1e-5


def test_haste_annealing_schedule():
    assert repa_weight_schedule(0, 70, 0.5, 0.85) == 0.5
    assert repa_weight_schedule(58, 70, 0.5, 0.85) == 0.5
    mid = repa_weight_schedule(64, 70, 0.5, 0.85)
    assert 0.0 < mid < 0.5
    assert repa_weight_schedule(69, 70, 0.5, 0.85) == 0.0
