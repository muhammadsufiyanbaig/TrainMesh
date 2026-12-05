"""Synchronous parameter server: sum pre-scaled worker gradients, step the master model."""
from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

from trainmesh.training.gradients import assign_flat_grads, flatten_params, param_count


class SyncParamServer:
    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer) -> None:
        self.model = model
        self.optimizer = optimizer
        self._n = param_count(model.parameters())

    def apply(self, grads: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(grads) == 0:
            raise ValueError("apply() needs at least one gradient")
        for i, g in enumerate(grads):
            if g.dim() != 1 or g.numel() != self._n:
                raise ValueError(
                    f"gradient {i} has shape {tuple(g.shape)}, expected ({self._n},)"
                )
        total = grads[0].clone()
        for g in grads[1:]:
            total += g
        assign_flat_grads(self.model.parameters(), total)
        self.optimizer.step()
        return flatten_params(self.model.parameters())

    def flat_params(self) -> torch.Tensor:
        return flatten_params(self.model.parameters())
