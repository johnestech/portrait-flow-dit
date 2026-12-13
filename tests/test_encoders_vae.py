import random
import pytest
import torch
from src.encoders import DualTextEncoder, apply_cfg_dropout
from src.vae import FluxVAEWrapper, denormalize_flux_latent, normalize_flux_latent


def test_flux_latent_shift_and_scale_exact_inversion():
    raw = torch.randn(2, 16, 8, 8)
    normed = normalize_flux_latent(raw, shift=0.1159, scale=0.3611)
    assert torch.allclose(normed, (raw - 0.1159) * 0.3611, atol=1e-6)
    # Wrong order (scale before shift) must differ significantly
    wrong = raw * 0.3611 - 0.1159
    assert not torch.allclose(normed, wrong, atol=1e-2)
    recovered = denormalize_flux_latent(normed, shift=0.1159, scale=0.3611)
    assert torch.allclose(recovered, raw, atol=1e-5)


def test_apply_cfg_dropout_replaces_with_empty_string():
    prompts = [f"portrait {i}" for i in range(100)]
    rng = random.Random(42)
    dropped = apply_cfg_dropout(prompts, drop_prob=0.2, rng=rng)
    assert len(dropped) == 100
    n_empty = sum(1 for p in dropped if p == "")
    assert 8 <= n_empty <= 35
    for orig, out in zip(prompts, dropped):
        assert out == "" or out == orig
    assert apply_cfg_dropout(prompts, drop_prob=0.0, rng=rng) == prompts


@pytest.mark.gpu
def test_gpu_flux_vae_and_dual_text_encoders():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for GPU integration test")
    vae = FluxVAEWrapper(device="cuda", dtype=torch.bfloat16)
    img = torch.randn(2, 3, 256, 256, device="cuda", dtype=torch.bfloat16).clamp(-1, 1)
    z = vae.encode(img)
    assert z.shape == (2, 16, 32, 32)
    rec = vae.decode(z)
    assert rec.shape == (2, 3, 256, 256)

    enc = DualTextEncoder(device="cuda", dtype=torch.bfloat16)
    t5_h, t5_m, siglip = enc.encode(["close-up portrait of a smiling woman", ""])
    assert t5_h.shape == (2, 128, 1024)
    assert t5_m.shape == (2, 128) and t5_m.dtype == torch.bool
    assert t5_m[1].any().item() is True  # empty string "" still has >= 1 valid EOS token
    assert siglip.shape == (2, 768)
    assert torch.allclose(siglip.float().norm(dim=-1), torch.ones(2, device="cuda"), atol=1e-2)
