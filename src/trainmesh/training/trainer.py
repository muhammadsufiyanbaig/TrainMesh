"""Public entry point: ``Trainer.fit`` runs a coordinator (cluster or local sim mode)."""
from __future__ import annotations

import asyncio
import json
import logging
import multiprocessing
import secrets
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
from torch import nn

from trainmesh.config import TrainConfig
from trainmesh.coordinator.checkpoint import load_latest_checkpoint
from trainmesh.coordinator.server import Coordinator
from trainmesh.errors import TrainingAborted, WorkerLost
from trainmesh.monitor.metrics import MetricsLogger
from trainmesh.training.jobspec import JobSpec

log = logging.getLogger("trainmesh.trainer")


_LOCAL_JOIN_TIMEOUT = 120.0
_WATCH_INTERVAL = 0.5
_GRACE = 2.0


async def _run_with_watch(coordinator: Coordinator, procs: list) -> nn.Module:
    """Run the coordinator; fail fast if a local worker dies before training finishes."""
    coord_task = asyncio.create_task(coordinator.run())

    async def watch() -> tuple[int, int]:
        while True:
            await asyncio.sleep(_WATCH_INTERVAL)
            for i, p in enumerate(list(procs)):
                code = p.exitcode
                if code not in (None, 0):
                    return i, code

    watcher = asyncio.create_task(watch())
    try:
        await asyncio.wait({coord_task, watcher}, return_when=asyncio.FIRST_COMPLETED)
        if coord_task.done():
            return coord_task.result()
        i, code = watcher.result()
        # Let the coordinator report its own error (TrainingAborted etc.) first.
        await asyncio.wait({coord_task}, timeout=_GRACE)
        if coord_task.done():
            return coord_task.result()
        coord_task.cancel()
        try:
            await coord_task
        except BaseException:  # noqa: BLE001 - cancellation / abort noise
            pass
        raise WorkerLost(
            f"local worker {i} exited with code {code} before training finished "
            "(see its stderr above)")
    finally:
        watcher.cancel()
        if not coord_task.done():
            coord_task.cancel()


def _training_started(metrics_path: Path, offset: int) -> bool:
    """True if a ``step`` event was written to ``metrics_path`` after byte ``offset``."""
    try:
        with open(metrics_path, "rb") as fh:
            fh.seek(offset)
            data = fh.read()
    except OSError:
        return False
    for line in data.decode("utf-8", errors="replace").splitlines():
        try:
            if json.loads(line).get("event") == "step":
                return True
        except (ValueError, AttributeError):
            continue
    return False


def _make_run_dir(base: Path, strategy: str) -> Path:
    """Create a fresh ``<base>/<timestamp>-<strategy>[-N]`` directory and return it."""
    name = datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{strategy}"
    candidate = base / name
    n = 0
    while True:
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            n += 1
            candidate = base / f"{name}-{n}"


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        dataset: Any,
        loss_fn: Callable,
        optimizer: Callable,
        *,
        mode: str = "sync",
        strategy: str = "ring",
        epochs: int = 1,
        global_batch_size: int = 256,
        compression: str | None = None,
        checkpoint_every: int = 50,
        seed: int = 0,
        max_steps: int | None = None,
        device: str = "cpu",
        run_dir: str | Path = "runs",
        heartbeat_interval: float = 1.0,
        dead_after: float = 5.0,
        step_timeout: float = 60.0,
        ready_timeout: float = 600.0,
        load_balance: bool = True,
        profile_steps: int = 10,
        max_staleness: int = 4,
    ) -> None:
        if isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError(
                "optimizer must be a factory, e.g. lambda params: torch.optim.SGD(params, lr=0.1), "
                "not an Optimizer instance")
        if not callable(optimizer):
            raise TypeError(f"optimizer must be a callable factory, got {type(optimizer).__name__}")
        self.config = TrainConfig(
            epochs=epochs, global_batch_size=global_batch_size, mode=mode, strategy=strategy,
            compression=compression, checkpoint_every=checkpoint_every, seed=seed,
            max_steps=max_steps, device=device, heartbeat_interval=heartbeat_interval,
            dead_after=dead_after, step_timeout=step_timeout, ready_timeout=ready_timeout,
            load_balance=load_balance, profile_steps=profile_steps,
            max_staleness=max_staleness)
        self.config.validate()
        self.model = model
        self.dataset = dataset
        self.loss_fn = loss_fn
        self.optimizer_fn = optimizer
        self.run_dir = run_dir

    def fit(
        self,
        *,
        host: str = "0.0.0.0",
        port: int = 29500,
        token: str | None = None,
        min_workers: int = 1,
        local_workers: int | None = None,
        resume: str | Path | None = None,
        join_timeout: float | None = None,
        local_slowdowns: Sequence[float] | None = None,
        max_restarts: int = 0,
        local_threads: int | None = None,
    ) -> nn.Module:
        # parent_process() is only set once a spawned child's target starts; while spawn
        # re-imports the main script, `_inheriting` is True instead (same flag the stdlib uses).
        if (multiprocessing.parent_process() is not None
                or getattr(multiprocessing.current_process(), "_inheriting", False)):
            raise RuntimeError(
                "Trainer.fit() was called from a child process. Local simulation spawns "
                "worker processes that re-import your script, so wrap the training code in "
                "an `if __name__ == '__main__':` guard.")

        if isinstance(max_restarts, bool) or not isinstance(max_restarts, int) \
                or max_restarts < 0:
            raise ValueError(f"max_restarts must be an int >= 0, got {max_restarts!r}")

        if local_threads is not None:
            if isinstance(local_threads, bool) or not isinstance(local_threads, int) \
                    or local_threads < 1:
                raise ValueError(f"local_threads must be an int >= 1, got {local_threads!r}")
            if local_workers is None:
                raise ValueError("local_threads only applies in sim mode (local_workers=...)")

        if local_workers is not None:
            if isinstance(local_workers, bool) or not isinstance(local_workers, int) \
                    or local_workers < 1:
                raise ValueError(f"local_workers must be an int >= 1, got {local_workers!r}")
            host, port = "127.0.0.1", 0
            token = token or secrets.token_hex(16)
            min_workers = local_workers
            if join_timeout is None:
                join_timeout = _LOCAL_JOIN_TIMEOUT  # backstop for children hanging at startup
        elif local_slowdowns is not None:
            raise ValueError("local_slowdowns only applies in sim mode (local_workers=...)")
        elif not token:
            raise ValueError(
                "token is required in cluster mode: pass fit(token=...) and give the same "
                "token to every `trainmesh join`")

        if local_slowdowns is not None:
            local_slowdowns = [float(s) for s in local_slowdowns]
            if len(local_slowdowns) != local_workers:
                raise ValueError(
                    f"local_slowdowns has {len(local_slowdowns)} entries but "
                    f"local_workers is {local_workers}")
            if any(s < 0 for s in local_slowdowns):
                raise ValueError("local_slowdowns must all be >= 0")

        ckpt = None
        if resume is not None:
            run_dir = Path(resume)
            ckpt = load_latest_checkpoint(run_dir / "checkpoints")
            if ckpt is None:
                raise FileNotFoundError(f"no checkpoint found under {run_dir / 'checkpoints'}")
        else:
            run_dir = _make_run_dir(Path(self.run_dir), self.config.strategy)
        log.info("run directory: %s", run_dir)

        job = JobSpec(model=self.model, dataset=self.dataset, loss_fn=self.loss_fn,
                      optimizer_fn=self.optimizer_fn, config=self.config)

        restarts = 0
        metrics_path = run_dir / "metrics.jsonl"
        while True:
            try:
                offset = metrics_path.stat().st_size
            except OSError:
                offset = 0
            try:
                return self._run_once(
                    job, host=host, port=port, token=token, min_workers=min_workers,
                    local_workers=local_workers, local_slowdowns=local_slowdowns,
                    run_dir=run_dir, ckpt=ckpt, join_timeout=join_timeout,
                    local_threads=local_threads)
            except TrainingAborted as e:
                if restarts >= max_restarts:
                    raise
                if not _training_started(metrics_path, offset):
                    log.info("not restarting: failure happened before training started")
                    raise
                restarts += 1
                ckpt = load_latest_checkpoint(run_dir / "checkpoints")
                from_step = ckpt.global_step if ckpt is not None else 0
                if local_workers is not None:
                    local_workers = max(1, local_workers - 1)
                    min_workers = local_workers
                    if local_slowdowns is not None:
                        local_slowdowns = local_slowdowns[:local_workers]
                    n_workers = local_workers
                else:
                    min_workers = max(1, min_workers - 1)
                    join_timeout = join_timeout or 60.0
                    n_workers = min_workers
                reason = e.reason
                log.warning("worker failure: %s; restarting from step %d with %d worker(s)",
                            reason, from_step, n_workers)
                with MetricsLogger(run_dir / "metrics.jsonl") as ml:
                    ml.log("restart", restart=restarts, from_step=from_step,
                           workers=n_workers, reason=reason)

    def _run_once(
        self, job: JobSpec, *, host: str, port: int, token: str | None, min_workers: int,
        local_workers: int | None, local_slowdowns: list[float] | None, run_dir: Path,
        ckpt: Any, join_timeout: float | None, local_threads: int | None = None,
    ) -> nn.Module:
        """One coordinator attempt; spawns (and always stops) its own local workers."""
        procs: list = []
        on_listening = None
        if local_workers is not None:
            from trainmesh.sim.local import spawn_local_workers

            def on_listening(actual_port: int) -> None:
                procs.extend(spawn_local_workers(
                    local_workers, "127.0.0.1", actual_port, token,
                    threads_per_worker=local_threads, slowdowns=local_slowdowns))

        coordinator = Coordinator(
            job, host=host, port=port, token=token, min_workers=min_workers,
            run_dir=run_dir, resume=ckpt, join_timeout=join_timeout, on_listening=on_listening)
        try:
            if local_workers is None:
                return asyncio.run(coordinator.run())
            return asyncio.run(_run_with_watch(coordinator, procs))
        finally:
            if procs:
                from trainmesh.sim.local import stop_workers

                stop_workers(procs)
