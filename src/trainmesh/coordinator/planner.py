"""Turn registered workers + dataset length + config into a Plan."""
from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from typing import Sequence

from trainmesh.config import TrainConfig
from trainmesh.training.sampler import offsets as _offsets
from trainmesh.training.sampler import split_batch, steps_per_epoch


@dataclass(frozen=True)
class WorkerInfo:
    worker_id: int
    host: str
    data_port: int


@dataclass
class Plan:
    generation: int
    world_size: int
    worker_ids: list[int]
    peers: list[list]
    batch_sizes: list[int]
    offsets: list[int]
    steps_per_epoch: int
    total_steps: int
    start_step: int
    global_batch: int
    seed: int
    strategy: str
    checkpoint_every: int
    step_timeout: float
    mode: str = "sync"

    def for_rank(self, rank: int) -> dict:
        if not isinstance(rank, int) or not 0 <= rank < self.world_size:
            raise IndexError(f"rank {rank!r} out of range for world_size {self.world_size}")
        return {
            "generation": self.generation,
            "rank": rank,
            "world_size": self.world_size,
            "peers": [[h, p] for h, p in self.peers],
            "batch_size": self.batch_sizes[rank],
            "offset": self.offsets[rank],
            "global_batch": self.global_batch,
            "steps_per_epoch": self.steps_per_epoch,
            "start_step": self.start_step,
            "total_steps": self.total_steps,
            "seed": self.seed,
            "strategy": self.strategy,
            "checkpoint_every": self.checkpoint_every,
            "step_timeout": self.step_timeout,
            "mode": self.mode,
        }


def _is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:  # a hostname, not an IP literal
        return False


def make_plan(
    workers: Sequence[WorkerInfo],
    dataset_len: int,
    config: TrainConfig,
    *,
    start_step: int = 0,
    generation: int = 1,
    weights: Sequence[float] | None = None,
) -> Plan:
    if not workers:
        raise ValueError("cannot plan a job with no workers")
    ordered = sorted(workers, key=lambda w: w.worker_id)
    n = len(ordered)
    g = config.global_batch_size
    if g < n:
        raise ValueError(
            f"global_batch_size {g} is smaller than the number of workers {n}"
        )
    spe = steps_per_epoch(dataset_len, g)  # raises "fewer than" if dataset_len < g
    total = config.epochs * spe
    if config.max_steps is not None:
        total = min(total, config.max_steps)
    if start_step < 0:
        raise ValueError(f"start_step must be >= 0, got {start_step}")
    if start_step >= total:
        raise ValueError(
            f"run is already complete: start_step {start_step} >= total_steps {total}"
        )
    loopback = [w for w in ordered if _is_loopback(w.host)]
    if loopback and len(loopback) != n:
        ids = ", ".join(str(w.worker_id) for w in loopback)
        raise ValueError(
            f"cannot mix loopback and LAN workers: worker(s) {ids} joined via "
            "127.0.0.1; start them with the coordinator's LAN IP"
        )
    if weights is not None and len(weights) != n:
        raise ValueError(
            f"weights has {len(weights)} entries but there are {n} workers"
        )
    batch_sizes = split_batch(g, list(weights) if weights is not None else [1.0] * n)
    return Plan(
        generation=generation,
        world_size=n,
        worker_ids=[w.worker_id for w in ordered],
        peers=[[w.host, w.data_port] for w in ordered],
        batch_sizes=batch_sizes,
        offsets=_offsets(batch_sizes),
        steps_per_epoch=spe,
        total_steps=total,
        start_step=start_step,
        global_batch=g,
        seed=config.seed,
        strategy=config.strategy,
        checkpoint_every=config.checkpoint_every,
        step_timeout=config.step_timeout,
        mode=config.mode,
    )
