"""Per-step training loop: slice batch, forward/backward, scale, communicate, report."""
from __future__ import annotations

import statistics
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import Dataset, default_collate

from trainmesh.coordinator.checkpoint import state_to_bytes
from trainmesh.training.gradients import (
    assign_flat_grads,
    assign_flat_params,
    flatten_grads,
)
from trainmesh.training.sampler import epoch_permutation, step_indices
from trainmesh.worker.comm import Comm


class StragglerDelay:
    """Simulated straggler: sleep `factor` x a robust estimate of compute time.

    A raw `factor * last_compute` turns any one-off spike (cold start, GC, GIL
    contention) into a huge sleep. The median of a short window ignores spikes,
    and the first call (cold start) is never delayed.
    """

    def __init__(self, factor: float, window: int = 5) -> None:
        self.factor = float(factor)
        self._history: deque[float] = deque(maxlen=window)

    def delay_for(self, compute_s: float) -> float:
        if self.factor <= 0:
            return 0.0
        if not self._history:
            self._history.append(compute_s)
            return 0.0
        est = statistics.median(list(self._history) + [compute_s])
        self._history.append(compute_s)
        return self.factor * est


@dataclass
class StepContext:
    model: nn.Module
    optimizer: Optimizer | None
    loss_fn: Callable
    dataset: Dataset
    plan: dict
    device: torch.device
    slowdown: float = 0.0


def checkpoint_due(
    steps_done: int, every: int, total: int, steps_per_epoch: int | None = None
) -> bool:
    """True every `every` steps, at epoch ends, and at the final step.

    The worker and the coordinator both call this with the plan's values, so
    they always agree on which steps carry a checkpoint.
    """
    if steps_done % every == 0 or steps_done == total:
        return True
    return bool(steps_per_epoch) and steps_done % steps_per_epoch == 0


def load_batch(dataset, indices: torch.Tensor, device) -> tuple[torch.Tensor, torch.Tensor]:
    msg = "dataset items must be (input, target) pairs"
    items = [dataset[i] for i in indices.tolist()]
    try:
        batch = default_collate(items)
    except Exception as e:  # noqa: BLE001
        raise TypeError(f"{msg}: could not collate items ({e})") from e
    if not isinstance(batch, (list, tuple)) or len(batch) != 2:
        raise TypeError(f"{msg}, got {type(batch).__name__}")
    x, y = batch
    return x.to(device), y.to(device)


def run_steps(ctx: StepContext, comm: Comm) -> None:
    """Run training steps from plan start_step to total_steps.

    loss_fn must use mean reduction over the batch: the b_i/G gradient scaling
    is only exact for mean-reduced losses.
    """
    plan = ctx.plan
    strategy = plan["strategy"]
    if strategy not in ("ring", "ps"):
        raise ValueError(f"unknown strategy {strategy!r}")
    if strategy == "ring" and ctx.optimizer is None:
        raise ValueError("ring strategy requires an optimizer")

    model, opt = ctx.model, ctx.optimizer
    params = list(model.parameters())
    spe = plan["steps_per_epoch"]
    total = plan["total_steps"]
    b = plan["batch_size"]
    # Async PS: every push is its own optimizer step, so send the local mean (no b/G).
    scale = 1.0 if plan.get("mode", "sync") == "async" else b / plan["global_batch"]
    every = plan["checkpoint_every"]
    n = len(ctx.dataset)

    delay = StragglerDelay(ctx.slowdown)
    perm_epoch, perm = -1, None
    for g in range(plan["start_step"], total):
        t0 = time.perf_counter()
        epoch, s = divmod(g, spe)
        if epoch != perm_epoch:
            perm, perm_epoch = epoch_permutation(n, plan["seed"], epoch), epoch
        idx = step_indices(perm, s, plan["global_batch"], plan["offset"], b)
        x, y = load_batch(ctx.dataset, idx, ctx.device)

        t1 = time.perf_counter()
        model.train()
        if opt is not None:
            opt.zero_grad(set_to_none=True)
        else:
            model.zero_grad(set_to_none=True)
        loss = ctx.loss_fn(model(x), y)
        loss.backward()
        flat = flatten_grads(params) * scale
        if ctx.slowdown > 0:
            # Simulated straggler: stretch compute by `slowdown` x a median compute time.
            time.sleep(delay.delay_for(time.perf_counter() - t1))
        t2 = time.perf_counter()

        if strategy == "ring":
            assign_flat_grads(params, comm.allreduce_sum(g, flat))
            opt.step()
        else:
            assign_flat_params(params, comm.ps_step(g, flat))
        t3 = time.perf_counter()

        comm.report({
            "global_step": g,
            "loss": float(loss.detach()),
            "batch_size": b,
            "compute_ms": (t2 - t1) * 1000.0,
            "comm_ms": (t3 - t2) * 1000.0,
            "step_ms": (t3 - t0) * 1000.0,
        })

        done = g + 1
        if comm.rank == 0 and checkpoint_due(done, every, total, spe):
            state = state_to_bytes({
                "model_state": model.state_dict(),
                "optimizer_state": opt.state_dict() if opt is not None else None,
            })
            comm.send_checkpoint(done, state, final=(done == total))
