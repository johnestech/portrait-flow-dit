import pytest
import torch
from src.ema import EMAModel


def test_ema_warmup_decay_and_updates():
    model = torch.nn.Linear(8, 8)
    ema = EMAModel(model, decay=0.9995, warmup_steps=100)
    with torch.no_grad():
        orig = model.weight.detach().clone()
        model.weight.add_(1.0)
    d1 = ema.update(model)
    assert d1 < 0.9995
    assert not torch.allclose(ema.shadow_params[0], orig)
    assert not torch.allclose(ema.shadow_params[0], model.weight.float())


def test_ema_average_parameters_restores_on_exception():
    model = torch.nn.Linear(4, 4)
    ema = EMAModel(model, decay=0.99, warmup_steps=10)
    with torch.no_grad():
        model.weight.fill_(2.0)
    ema.update(model)
    live_before = model.weight.detach().clone()

    with pytest.raises(RuntimeError):
        with ema.average_parameters(model):
            assert torch.allclose(model.weight.float(), ema.shadow_params[0])
            raise RuntimeError("boom")

    assert torch.allclose(model.weight, live_before)


def test_ema_state_dict_roundtrip():
    m1 = torch.nn.Linear(6, 6)
    ema1 = EMAModel(m1, decay=0.999, warmup_steps=50)
    for _ in range(5):
        with torch.no_grad():
            m1.weight.add_(0.1)
        ema1.update(m1)

    state = ema1.state_dict()
    m2 = torch.nn.Linear(6, 6)
    ema2 = EMAModel(m2, decay=0.999, warmup_steps=50)
    ema2.load_state_dict(state)
    assert ema2.num_updates == ema1.num_updates
    for p1, p2 in zip(ema1.shadow_params, ema2.shadow_params):
        assert torch.allclose(p1, p2)
