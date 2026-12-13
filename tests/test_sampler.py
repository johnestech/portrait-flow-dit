import torch
from src.sampler import APGMomentumBuffer, apply_apg, sample_flow_ode, slerp


class _LinearVelocityOracle(torch.nn.Module):
    """Exact velocity field v(z_t, t) = (z_t - target_z0) / t."""

    def __init__(self, target_cond: torch.Tensor, target_uncond: torch.Tensor):
        super().__init__()
        self.target_cond = target_cond
        self.target_uncond = target_uncond

    def forward(self, x, t, t5_hidden, t5_mask, siglip_pooled):
        is_cond = (siglip_pooled[:, 0] > 0).view(-1, 1, 1, 1)
        target = torch.where(is_cond, self.target_cond, self.target_uncond)
        t_view = t.view(-1, 1, 1, 1).clamp(min=1e-3)
        return (x - target) / t_view


def test_apg_orthogonal_projection_and_norm_clip():
    v_cond = torch.tensor([[[[3.0, 0.0]]]])
    v_uncond = torch.tensor([[[[-1.0, -3.0]]]])
    out_eta0 = apply_apg(v_cond, v_uncond, guidance_scale=2.0, eta=0.0, norm_threshold=100.0)
    assert torch.allclose(out_eta0, torch.tensor([[[[3.0, 3.0]]]]), atol=1e-5)

    big_uncond = torch.tensor([[[[3.0, -100.0]]]])
    out_clipped = apply_apg(v_cond, big_uncond, guidance_scale=2.0, eta=0.0, norm_threshold=5.0)
    assert torch.allclose(out_clipped, torch.tensor([[[[3.0, 5.0]]]]), atol=1e-5)

    buf = APGMomentumBuffer(momentum=-0.5)
    out1 = apply_apg(v_cond, v_uncond, guidance_scale=2.0, eta=0.0, norm_threshold=100.0, buffer=buf)
    out2 = apply_apg(v_cond, v_uncond, guidance_scale=2.0, eta=0.0, norm_threshold=100.0, buffer=buf)
    assert torch.isfinite(out1).all() and torch.isfinite(out2).all()
    assert not torch.allclose(out1, out2)


def test_euler_and_heun_recover_exact_target_on_linear_field():
    torch.manual_seed(0)
    target = torch.randn(2, 16, 8, 8)
    noise = torch.randn_like(target)
    oracle = _LinearVelocityOracle(target, torch.zeros_like(target))
    t5_c = torch.ones(2, 4, 16)
    m_c = torch.ones(2, 4, dtype=torch.bool)
    s_c = torch.ones(2, 8)
    s_u = -torch.ones(2, 8)

    for solver in ("euler", "heun"):
        z0, traj = sample_flow_ode(
            oracle,
            noise,
            t5_c,
            m_c,
            s_c,
            t5_c,
            m_c,
            s_u,
            steps=10,
            solver=solver,
            guidance_mode="cfg",
            guidance_scale=1.0,
            return_trajectory=True,
        )
        assert torch.allclose(z0, target, atol=1e-3)
        assert len(traj) == 10 and traj[-1].shape == target.shape


def test_slerp_preserves_norm_and_endpoints():
    a = torch.randn(1, 16, 8, 8)
    b = torch.randn(1, 16, 8, 8)
    a = a / a.norm() * 10.0
    b = b / b.norm() * 10.0
    mid = slerp(a, b, 0.5)
    assert torch.allclose(slerp(a, b, 0.0), a, atol=1e-5)
    assert torch.allclose(slerp(a, b, 1.0), b, atol=1e-5)
    assert abs(mid.norm().item() - 10.0) < 1e-4
