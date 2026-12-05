"""Coordinator job orchestration: ship the job, plan, run the strategy, collect results."""
from __future__ import annotations

import asyncio
import logging
import math
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, NoReturn

import torch
from torch import nn

from trainmesh.coordinator.checkpoint import (
    Checkpoint,
    bytes_to_state,
    save_checkpoint,
    state_to_bytes,
)
from trainmesh.coordinator.param_server import SyncParamServer
from trainmesh.coordinator.planner import Plan, make_plan
from trainmesh.coordinator.registry import Registry, WorkerHandle
from trainmesh.errors import TrainingAborted
from trainmesh.monitor.metrics import MetricsLogger
from trainmesh.protocol.messages import MsgType
from trainmesh.training.gradients import bytes_to_tensor, tensor_to_bytes
from trainmesh.training.jobspec import JobSpec, dumps_job
from trainmesh.worker.loop import checkpoint_due

log = logging.getLogger("trainmesh.coordinator")

_ABORT_TIMEOUT = 10.0
_GONE_TIMEOUT = 3.0
_DRAIN_TIMEOUT = 5.0
_POLL = 0.02
_TIMEOUTS = (TimeoutError, asyncio.TimeoutError)


def _ps_apply(ps: SyncParamServer, payloads: list[bytes]) -> bytes:
    """Sum the gradients, step the optimizer, return the new flat params as bytes."""
    grads = [bytes_to_tensor(p) for p in payloads]
    return tensor_to_bytes(ps.apply(grads))


def accept_push(server_version: int, worker_version: int, max_staleness: int) -> bool:
    """Async PS: a push is applied unless it is older than `max_staleness` versions."""
    return server_version - worker_version <= max_staleness


def _valid_throughput(value: Any) -> float | None:
    """A READY throughput is usable only if it is a finite number > 0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) and value > 0 else None


def _copy_buffers(model: nn.Module, model_state: dict) -> None:
    with torch.no_grad():
        for name, buf in model.named_buffers():
            if name in model_state:
                buf.copy_(model_state[name])


class Coordinator:
    def __init__(
        self,
        job: JobSpec,
        *,
        host: str,
        port: int,
        token: str,
        min_workers: int,
        run_dir: Path,
        resume: Checkpoint | None = None,
        join_timeout: float | None = None,
        on_listening: Callable[[int], None] | None = None,
    ) -> None:
        self.job = job
        self.host = host
        self.port = port
        self.min_workers = min_workers
        self.run_dir = Path(run_dir)
        self.resume = resume
        self.join_timeout = join_timeout
        self.on_listening = on_listening
        self._token = token  # never logged

        self._registry: Registry | None = None
        self._logger: MetricsLogger | None = None
        self._ckpt_dir = self.run_dir / "checkpoints"
        self._last_ckpt: Path | None = None
        self._reported = False  # ERROR already sent to the workers

        # Set once the plan exists; METRICS before then are ignored.
        self._world_size: int | None = None
        self._global_batch: int | None = None
        self._total_steps: int | None = None
        self._pending: dict[int, dict[int, dict]] = {}

        # Async PS counters (reported in run_end).
        self._pushes_applied = 0
        self._pushes_dropped = 0

    # ------------------------------------------------------------------ public

    async def run(self) -> nn.Module:
        cfg = self.job.config
        self._logger = MetricsLogger(self.run_dir / "metrics.jsonl")
        reg = self._registry = Registry(
            token=self._token,
            heartbeat_interval=cfg.heartbeat_interval,
            dead_after=cfg.dead_after,
            on_metrics=self._on_metrics,
        )
        try:
            try:
                return await self._run(reg)
            except TrainingAborted as e:
                await self._abort_workers(e.reason)
                raise TrainingAborted(e.reason, last_checkpoint=self._last_ckpt) from e
            except asyncio.CancelledError:
                await self._abort_workers("coordinator cancelled")
                raise
            except Exception as e:
                if not self._reported:
                    await self._abort_workers(f"coordinator error: {type(e).__name__}: {e}")
                raise
        finally:
            await reg.close()
            self._logger.close()

    # ----------------------------------------------------------------- helpers

    def _event(self, event: str, **fields: Any) -> None:
        if self._logger is not None:
            self._logger.log(event, **fields)

    async def _abort_workers(self, reason: str) -> None:
        reg = self._registry
        if reg is None:
            return
        try:
            await asyncio.wait_for(
                reg.broadcast(MsgType.ABORT, {"reason": reason}), _ABORT_TIMEOUT
            )
        except Exception:  # noqa: BLE001 - best effort
            log.debug("could not broadcast ABORT", exc_info=True)

    async def _wait(self, aw: Awaitable[Any], timeout: float | None, what: str) -> Any:
        try:
            return await self._registry.wait_or_fail(aw, timeout)
        except _TIMEOUTS:
            raise TrainingAborted(f"timed out waiting for {what}") from None

    async def _gather(self, coros: list[Awaitable[Any]]) -> list[Any]:
        tasks = [asyncio.ensure_future(c) for c in coros]
        try:
            return list(await asyncio.gather(*tasks))
        except BaseException:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    async def _wait_gone(self, workers: list[WorkerHandle], timeout: float = _GONE_TIMEOUT) -> None:
        """Give workers a moment to disconnect on their own after DONE / ERROR."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while any(w.alive for w in workers) and loop.time() < deadline:
            await asyncio.sleep(_POLL)

    async def _drain_metrics(self, timeout: float = _DRAIN_TIMEOUT) -> None:
        """The last METRICS of slower workers can trail the final checkpoint."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while self._pending and loop.time() < deadline:
            await asyncio.sleep(_POLL)

    async def _reject(self, workers: list[WorkerHandle], exc: ValueError) -> NoReturn:
        """Pre-training configuration error: tell the workers (ERROR) and re-raise."""
        reg = self._registry
        reg.finish()  # workers exit after ERROR; that must not count as a job failure
        self._reported = True
        await reg.broadcast(MsgType.ERROR, {"reason": str(exc)}, workers=workers)
        await self._wait_gone(workers)
        raise exc

    def _save(self, step: int, model_state: dict, optimizer_state: dict | None) -> Path:
        return save_checkpoint(self._ckpt_dir, Checkpoint(step, model_state, optimizer_state))

    def _record_checkpoint(self, step: int, path: Path) -> None:
        self._last_ckpt = path
        self._event("checkpoint", global_step=step, path=str(path))

    # ------------------------------------------------------------------ metrics

    def _on_metrics(self, handle: WorkerHandle, header: dict) -> None:
        world, gb = self._world_size, self._global_batch
        if self._logger is None or world is None or gb is None:
            return
        fields = {k: v for k, v in header.items() if k not in ("event", "ts", "worker_id")}
        self._event("step", worker_id=handle.worker_id, **fields)
        step = header.get("global_step")
        if not isinstance(step, int) or isinstance(step, bool):
            return
        entry = self._pending.setdefault(step, {})
        entry[handle.worker_id] = header
        if len(entry) < world:
            return
        del self._pending[step]
        rows = list(entry.values())
        loss = sum(float(h["loss"]) * float(h["batch_size"]) for h in rows) / gb
        step_ms = max(float(h["step_ms"]) for h in rows)
        compute_ms = max(float(h["compute_ms"]) for h in rows)
        comm_ms = max(float(h["comm_ms"]) for h in rows)
        self._event(
            "step_summary",
            global_step=step,
            loss=loss,
            step_ms=step_ms,
            compute_ms=compute_ms,
            comm_ms=comm_ms,
        )
        total = self._total_steps
        if (step + 1) % 10 == 0 or step + 1 == total:
            log.info("step %d/%s loss %.4f step_ms %.1f", step + 1, total, loss, step_ms)

    # --------------------------------------------------------------------- run

    async def _run(self, reg: Registry) -> nn.Module:
        loop = asyncio.get_running_loop()
        job = self.job
        cfg = job.config
        t0 = time.monotonic()

        # 1. start
        port = await reg.start(self.host, self.port)
        if self.on_listening is not None:
            self.on_listening(port)
        log.info(
            "listening on %s:%s; waiting for %d worker(s)", self.host, port, self.min_workers
        )

        # 2. workers
        try:
            selected = await reg.wait_for_workers(self.min_workers, self.join_timeout)
        except _TIMEOUTS as e:
            raise TrainingAborted(f"timed out waiting for workers: {e}") from None
        reg.close_registration(keep=selected)  # no await since wait_for_workers
        if not all(w.alive for w in selected):
            raise TrainingAborted("worker lost during registration")
        for w in selected:
            self._event("worker_joined", worker_id=w.worker_id, hostname=w.hostname, host=w.host)

        # 3. job
        job_bytes = await loop.run_in_executor(None, dumps_job, job)
        await reg.broadcast(MsgType.JOB_SPEC, {}, job_bytes, workers=selected)
        del job_bytes

        # 4. readiness
        ready = await self._gather(
            [
                self._wait(w.ready_q.get(), cfg.ready_timeout, f"READY from worker {w.worker_id}")
                for w in selected
            ]
        )
        lens: list[tuple[int, int]] = []
        for w, frame in zip(selected, ready):
            n = frame.header.get("dataset_len")
            if not isinstance(n, int) or isinstance(n, bool):
                await self._reject(selected, ValueError(
                    f"worker {w.worker_id} sent an invalid dataset length {n!r}"))
            lens.append((w.worker_id, n))
        first_id, first_len = lens[0]
        for wid, n in lens[1:]:
            if n != first_len:
                await self._reject(selected, ValueError(
                    f"dataset length mismatch: worker {first_id} has {first_len} samples, "
                    f"worker {wid} has {n}"))
        dataset_len = first_len
        throughputs = {
            w.worker_id: _valid_throughput(frame.header.get("throughput"))
            for w, frame in zip(selected, ready)
        }
        weights = None
        if cfg.load_balance and all(tp is not None for tp in throughputs.values()):
            weights = [throughputs[i] for i in sorted(throughputs)]  # rank order

        # 5. plan
        resume = self.resume
        start = resume.global_step if resume else 0
        try:
            plan: Plan = make_plan(
                [w.info() for w in selected], dataset_len, cfg, start_step=start,
                weights=weights,
            )
        except ValueError as e:
            await self._reject(selected, e)
        by_id = {w.worker_id: w for w in selected}
        ranked = [by_id[i] for i in plan.worker_ids]  # ranked[r] is rank r
        self._world_size = plan.world_size
        self._global_batch = plan.global_batch
        self._total_steps = plan.total_steps
        await self._gather(
            [
                reg.broadcast(MsgType.PLAN, plan.for_rank(r), workers=[w])
                for r, w in enumerate(ranked)
            ]
        )
        self._event(
            "run_start",
            strategy=plan.strategy,
            world_size=plan.world_size,
            global_batch=plan.global_batch,
            steps_per_epoch=plan.steps_per_epoch,
            total_steps=plan.total_steps,
            start_step=plan.start_step,
            dataset_len=dataset_len,
            batch_sizes=plan.batch_sizes,
            config=cfg.to_dict(),
        )
        for wid, bs in zip(plan.worker_ids, plan.batch_sizes):
            self._event(
                "load_balance", worker_id=wid, throughput=throughputs[wid], batch_size=bs
            )
        self._check_failed()

        # 6. initial state
        ring = plan.strategy == "ring"
        if resume is not None:
            await loop.run_in_executor(None, job.model.load_state_dict, resume.model_state)
        optimizer = None
        ps: SyncParamServer | None = None
        if not ring:

            def _make_opt() -> torch.optim.Optimizer:
                # The first torch.optim construction can lazily import torch._dynamo
                # (seconds); keep it off the event loop so heartbeats are not starved.
                opt = job.optimizer_fn(job.model.parameters())
                if resume is not None and resume.optimizer_state is not None:
                    opt.load_state_dict(resume.optimizer_state)
                return opt

            optimizer = await loop.run_in_executor(None, _make_opt)
            ps = SyncParamServer(job.model, optimizer)
        init_state = {
            "model_state": job.model.state_dict(),
            "optimizer_state": resume.optimizer_state if (ring and resume) else None,
        }
        init_bytes = await loop.run_in_executor(None, state_to_bytes, init_state)
        await reg.broadcast(MsgType.PARAMS, {"kind": "init", "version": 0}, init_bytes, workers=ranked)
        del init_bytes, init_state
        self._check_failed()

        # 7/8. training
        if ring:
            await self._ring_loop(reg, plan, ranked[0])
        elif plan.mode == "async":
            await self._async_ps_loop(reg, plan, ranked, ps, optimizer)
        else:
            await self._ps_loop(reg, plan, ranked, ps, optimizer)

        # 9. done
        await self._drain_metrics()
        reg.finish()  # workers disconnect after DONE; that is not a failure
        await reg.broadcast(MsgType.DONE, {}, workers=ranked)
        await self._wait_gone(ranked)
        extra: dict[str, Any] = {}
        if plan.mode == "async":
            extra = {"pushes_applied": self._pushes_applied,
                     "pushes_dropped": self._pushes_dropped}
        self._event(
            "run_end",
            steps=plan.total_steps - plan.start_step,
            total_time_s=time.monotonic() - t0,
            **extra,
        )
        return job.model.cpu()

    def _check_failed(self) -> None:
        reason = self._registry.failure_reason
        if reason is not None:
            raise TrainingAborted(reason)

    async def _ring_loop(self, reg: Registry, plan: Plan, rank0: WorkerHandle) -> None:
        loop = asyncio.get_running_loop()

        def handle(payload: bytes, step: int) -> tuple[Path, dict]:
            state = bytes_to_state(payload)
            path = self._save(step, state["model_state"], state.get("optimizer_state"))
            return path, state

        while True:
            # No timeout: liveness comes from heartbeats.
            frame = await reg.wait_or_fail(rank0.ckpt_q.get())
            step = frame.header.get("global_step")
            if not isinstance(step, int) or isinstance(step, bool):
                raise TrainingAborted(f"protocol error: bad checkpoint header {frame.header!r}")
            path, state = await loop.run_in_executor(None, handle, frame.payload, step)
            self._record_checkpoint(step, path)
            if frame.header.get("final"):
                await loop.run_in_executor(
                    None, self.job.model.load_state_dict, state["model_state"]
                )
                return

    async def _async_ps_loop(
        self,
        reg: Registry,
        plan: Plan,
        ranked: list[WorkerHandle],
        ps: SyncParamServer,
        optimizer: torch.optim.Optimizer,
    ) -> None:
        """Asynchronous PS: one task per worker, one optimizer step per accepted push."""
        loop = asyncio.get_running_loop()
        model = self.job.model
        rank0 = ranked[0]
        max_staleness = self.job.config.max_staleness
        lock = asyncio.Lock()  # serializes every touch of the model/optimizer
        server_version = 0  # only mutated under `lock`, on the event loop thread
        total = plan.total_steps

        def apply(payload: bytes) -> bytes:
            return tensor_to_bytes(ps.apply([bytes_to_tensor(payload)]))

        def current() -> bytes:
            return tensor_to_bytes(ps.flat_params())

        def checkpoint(payload: bytes, step: int) -> Path:
            state = bytes_to_state(payload)
            _copy_buffers(model, state["model_state"])
            return self._save(step, model.state_dict(), optimizer.state_dict())

        def protocol_error(msg: str) -> TrainingAborted:
            reg.fail(msg)
            return TrainingAborted(reg.failure_reason or msg)

        async def save_checkpoint_for(step: int) -> None:
            frame = await self._wait(
                rank0.ckpt_q.get(), plan.step_timeout, f"checkpoint at step {step}"
            )
            if frame.header.get("global_step") != step:
                raise protocol_error(
                    f"protocol error: expected checkpoint for step {step}, "
                    f"got {frame.header.get('global_step')!r}"
                )
            async with lock:
                path = await loop.run_in_executor(None, checkpoint, frame.payload, step)
            self._record_checkpoint(step, path)

        async def serve(rank: int, w: WorkerHandle) -> None:
            nonlocal server_version
            for g in range(plan.start_step, total):
                frame = await self._wait(
                    w.grad_q.get(),
                    plan.step_timeout,
                    f"gradient from worker {w.worker_id} at step {g}",
                )
                got, wv = frame.header.get("step"), frame.header.get("version")
                if got != g:
                    raise protocol_error(
                        f"protocol error: expected step {g}, got {got!r} "
                        f"from worker {w.worker_id}"
                    )
                if isinstance(wv, bool) or not isinstance(wv, int):
                    raise protocol_error(
                        f"protocol error: bad version {wv!r} from worker {w.worker_id}"
                    )
                async with lock:
                    staleness = server_version - wv
                    if staleness < 0:
                        raise protocol_error(
                            f"protocol error: worker {w.worker_id} claims version {wv} "
                            f"but the server is at {server_version}"
                        )
                    applied = accept_push(server_version, wv, max_staleness)
                    if applied:
                        try:
                            params = await loop.run_in_executor(None, apply, frame.payload)
                        except ValueError as e:
                            raise TrainingAborted(
                                f"bad gradient from worker {w.worker_id} at step {g}: {e}"
                            ) from e
                        server_version += 1
                        self._pushes_applied += 1
                    else:
                        params = await loop.run_in_executor(None, current)
                        self._pushes_dropped += 1
                    version = server_version
                await reg.broadcast(
                    MsgType.PARAMS,
                    {"kind": "step", "step": g, "version": version,
                     "applied": applied, "staleness": staleness},
                    params,
                    workers=[w],
                )
                # The final checkpoint is taken after every worker finished (see below).
                if (rank == 0 and g + 1 < total and checkpoint_due(
                        g + 1, plan.checkpoint_every, total, plan.steps_per_epoch)):
                    await save_checkpoint_for(g + 1)

        await self._gather([serve(r, w) for r, w in enumerate(ranked)])
        # Rank 0 sent its final CKPT_STATE after its last step; save it now so the
        # checkpoint includes every applied push.
        await save_checkpoint_for(total)

    async def _ps_loop(
        self,
        reg: Registry,
        plan: Plan,
        ranked: list[WorkerHandle],
        ps: SyncParamServer,
        optimizer: torch.optim.Optimizer,
    ) -> None:
        loop = asyncio.get_running_loop()
        model = self.job.model
        rank0 = ranked[0]

        def checkpoint(payload: bytes, step: int) -> Path:
            state = bytes_to_state(payload)
            _copy_buffers(model, state["model_state"])
            return self._save(step, model.state_dict(), optimizer.state_dict())

        for g in range(plan.start_step, plan.total_steps):
            frames = await self._gather(
                [
                    self._wait(
                        w.grad_q.get(),
                        plan.step_timeout,
                        f"gradient from worker {w.worker_id} at step {g}",
                    )
                    for w in ranked
                ]
            )
            for w, f in zip(ranked, frames):
                got = f.header.get("step")
                if got != g:
                    msg = (
                        f"protocol error: expected step {g}, got {got!r} "
                        f"from worker {w.worker_id}"
                    )
                    reg.fail(msg)
                    raise TrainingAborted(reg.failure_reason or msg)
            try:
                params = await loop.run_in_executor(
                    None, _ps_apply, ps, [f.payload for f in frames]
                )
            except ValueError as e:
                raise TrainingAborted(f"bad gradient at step {g}: {e}") from e
            await reg.broadcast(MsgType.PARAMS, {"kind": "step", "step": g}, params, workers=ranked)

            if checkpoint_due(
                g + 1, plan.checkpoint_every, plan.total_steps, plan.steps_per_epoch
            ):
                frame = await self._wait(
                    rank0.ckpt_q.get(), plan.step_timeout, f"checkpoint at step {g + 1}"
                )
                if frame.header.get("global_step") != g + 1:
                    msg = (
                        f"protocol error: expected checkpoint for step {g + 1}, "
                        f"got {frame.header.get('global_step')!r}"
                    )
                    reg.fail(msg)
                    raise TrainingAborted(reg.failure_reason or msg)
                path = await loop.run_in_executor(None, checkpoint, frame.payload, g + 1)
                self._record_checkpoint(g + 1, path)
