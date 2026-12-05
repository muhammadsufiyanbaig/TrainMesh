"""Startup throughput profile: how many samples/s can this machine train?"""
from __future__ import annotations

import copy
import time

import torch

from trainmesh.worker.loop import StragglerDelay, load_batch


def profile_throughput(
    model,
    loss_fn,
    dataset,
    device,
    *,
    batch_size: int = 32,
    steps: int = 10,
    slowdown: float = 0.0,
) -> float:
    """Return samples/s for forward + backward on a copy of ``model`` (no optimizer step).

    Uses the first ``min(batch_size, len(dataset))`` samples every step and never
    touches the global RNG, so it cannot disturb training. After each step it sleeps
    ``slowdown * median(recent compute seconds)`` (see StragglerDelay; the first
    timed step is not delayed) to simulate a slow machine.
    """
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if slowdown < 0:
        raise ValueError(f"slowdown must be >= 0, got {slowdown}")
    b = min(batch_size, len(dataset))
    if b < 1:
        raise ValueError("cannot profile an empty dataset")
    device = torch.device(device)
    replica = copy.deepcopy(model).to(device)
    replica.train()
    x, y = load_batch(dataset, torch.arange(b), device)

    def one_step() -> float:
        t0 = time.perf_counter()
        replica.zero_grad(set_to_none=True)
        loss_fn(replica(x), y).backward()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter() - t0

    one_step()  # warm-up (lazy init, allocator); not timed
    delay = StragglerDelay(slowdown)
    start = time.perf_counter()
    for _ in range(steps):
        compute = one_step()
        if slowdown > 0:
            time.sleep(delay.delay_for(compute))
    elapsed = time.perf_counter() - start
    return b * steps / max(elapsed, 1e-9)
