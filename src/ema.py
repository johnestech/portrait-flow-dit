from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator
import torch
import torch.nn as nn


class EMAModel:
    """Float32 Exponential Moving Average with step warmup and safe evaluation swap."""

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.9995,
        warmup_steps: int = 1000,
    ) -> None:
        self.decay = float(decay)
        self.warmup_steps = int(warmup_steps)
        self.num_updates = 0
        self.shadow_params: list[torch.Tensor] = [
            p.detach().float().clone() for p in model.parameters()
        ]

    def _effective_decay(self) -> float:
        if self.warmup_steps <= 0:
            return self.decay
        ramp = (1.0 + self.num_updates) / (10.0 + self.num_updates)
        warmup_cap = min(self.decay, ramp)
        frac = min(self.num_updates / float(self.warmup_steps), 1.0)
        return min(self.decay, warmup_cap * (1.0 - frac) + self.decay * frac)

    @torch.no_grad()
    def update(self, model: nn.Module) -> float:
        self.num_updates += 1
        d = self._effective_decay()
        one_minus_d = 1.0 - d
        for shadow, param in zip(self.shadow_params, model.parameters()):
            if shadow.device != param.device:
                shadow.data = shadow.data.to(param.device)
            shadow.mul_(d).add_(param.detach().float(), alpha=one_minus_d)
        return d

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        for shadow, param in zip(self.shadow_params, model.parameters()):
            param.data.copy_(shadow.to(device=param.device, dtype=param.dtype))

    @contextmanager
    def average_parameters(self, model: nn.Module) -> Iterator[None]:
        backup = [p.detach().clone() for p in model.parameters()]
        try:
            self.copy_to(model)
            yield
        finally:
            with torch.no_grad():
                for orig, param in zip(backup, model.parameters()):
                    param.data.copy_(orig)

    def state_dict(self) -> dict:
        return {
            "decay": self.decay,
            "warmup_steps": self.warmup_steps,
            "num_updates": self.num_updates,
            "shadow_params": [p.cpu() for p in self.shadow_params],
        }

    def load_state_dict(self, state: dict) -> None:
        self.decay = float(state["decay"])
        self.warmup_steps = int(state["warmup_steps"])
        self.num_updates = int(state["num_updates"])
        loaded = state["shadow_params"]
        if len(loaded) != len(self.shadow_params):
            raise ValueError(
                f"EMA parameter count mismatch: expected {len(self.shadow_params)}, got {len(loaded)}"
            )
        for idx, tensor in enumerate(loaded):
            self.shadow_params[idx] = tensor.to(
                device=self.shadow_params[idx].device, dtype=torch.float32
            ).clone()
