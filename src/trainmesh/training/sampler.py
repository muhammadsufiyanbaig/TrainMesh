"""Deterministic sampling: fixed global batch G sliced from a seeded per-epoch permutation."""
from __future__ import annotations

import math
from typing import Sequence

import torch


def epoch_permutation(n: int, seed: int, epoch: int) -> torch.Tensor:
    g = torch.Generator()
    g.manual_seed(seed * 1_000_003 + epoch)
    return torch.randperm(n, generator=g)


def steps_per_epoch(n: int, global_batch: int) -> int:
    steps = n // global_batch
    if steps == 0:
        raise ValueError(
            f"dataset has {n} samples, fewer than the global batch size {global_batch}"
        )
    return steps


def split_batch(global_batch: int, weights: Sequence[float]) -> list[int]:
    """Largest-remainder split of global_batch by weights; every share >= 1."""
    k = len(weights)
    if global_batch < k:
        raise ValueError(
            f"global batch {global_batch} is smaller than the number of workers {k}"
        )
    if any(not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("all weights must be finite and > 0")
    total = float(sum(weights))
    raw = [global_batch * w / total for w in weights]
    b = [math.floor(r) for r in raw]
    remaining = global_batch - sum(b)
    order = sorted(range(k), key=lambda i: (-(raw[i] - b[i]), i))
    for i in order[:remaining]:
        b[i] += 1
    while 0 in b:
        i = b.index(0)
        j = max(range(k), key=lambda m: (b[m], -m))
        b[j] -= 1
        b[i] += 1
    return b


def offsets(batch_sizes: Sequence[int]) -> list[int]:
    out, acc = [], 0
    for s in batch_sizes:
        out.append(acc)
        acc += s
    return out


def step_indices(
    perm: torch.Tensor,
    step_in_epoch: int,
    global_batch: int,
    offset: int,
    batch_size: int,
) -> torch.Tensor:
    start = step_in_epoch * global_batch + offset
    idx = perm[start:start + batch_size]
    if idx.numel() != batch_size:
        raise ValueError(
            f"slice [{start}:{start + batch_size}] has {idx.numel()} elements, "
            f"expected {batch_size}"
        )
    return idx
