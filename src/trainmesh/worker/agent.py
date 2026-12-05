"""The worker process: ``run_worker`` joins a coordinator and trains until DONE."""
from __future__ import annotations

import logging
import os
import socket
from dataclasses import dataclass, field

import torch

from trainmesh.coordinator.checkpoint import bytes_to_state
from trainmesh.errors import Aborted, ConnectionClosed, HandshakeError, ProtocolError
from trainmesh.protocol.auth import local_versions
from trainmesh.protocol.messages import MsgType
from trainmesh.training.jobspec import build_dataset, loads_job
from trainmesh.worker.comm import NetComm
from trainmesh.worker.control import ControlChannel
from trainmesh.worker.loop import StepContext, run_steps
from trainmesh.worker.profile import profile_throughput
from trainmesh.worker.peers import PeerServer, build_ring_link
from trainmesh.worker.runtime import AsyncRunner

log = logging.getLogger("trainmesh.agent")

CLEANUP_TIMEOUT = 5.0


@dataclass
class WorkerOptions:
    host: str
    port: int
    token: str = field(repr=False)
    data_host: str = "0.0.0.0"
    data_port: int = 29501
    device: str = "cpu"
    connect_timeout: float = 30.0
    job_timeout: float = 3600.0
    slowdown: float = 0.0  # testing only: simulate a slow machine


async def _start_data_server(server: PeerServer, host: str, port: int, token: str) -> int:
    return await server.start(host, port, token)


async def _start_control(control: ControlChannel) -> None:
    control.start()


def _best_effort(runner: AsyncRunner, make_coro, timeout: float = CLEANUP_TIMEOUT) -> None:
    """Run a coroutine, bounded, swallowing every error (cleanup / failure reports)."""
    try:
        runner.run(make_coro(), timeout=timeout)
    except Exception:  # noqa: BLE001
        log.debug("best-effort step failed", exc_info=True)


def run_worker(opts: WorkerOptions) -> int:
    """Join the coordinator, train, and return 0 on DONE or 1 on any failure."""
    where = f"{opts.host}:{opts.port}"
    runner = AsyncRunner()
    runner.start()
    server: PeerServer | None = None
    control: ControlChannel | None = None
    link = None
    try:
        # 1-2. data server for ring peers, then control connection + handshake
        try:
            server = runner.run(_make_server(), timeout=10.0)
            data_port = runner.run(
                _start_data_server(server, opts.data_host, opts.data_port, opts.token),
                timeout=10.0,
            )
        except (OSError, TimeoutError) as e:
            log.error("could not start the data server on %s:%s: %s", opts.data_host, opts.data_port, e)
            return 1
        hello = {
            "versions": local_versions(),
            "hostname": socket.gethostname(),
            "data_port": data_port,
            "device": opts.device,
            "cpu_count": os.cpu_count(),
        }
        try:
            control = runner.run(
                ControlChannel.connect(
                    opts.host,
                    opts.port,
                    token=opts.token,
                    hello=hello,
                    connect_timeout=opts.connect_timeout,
                ),
                timeout=opts.connect_timeout + 30.0,
            )
            runner.run(_start_control(control), timeout=10.0)
        except (
            HandshakeError, ProtocolError, ConnectionClosed, TimeoutError, ConnectionError, OSError,
        ) as e:
            log.error("could not join coordinator at %s: %s", where, e)
            return 1
        log.info("joined coordinator at %s as worker %d", where, control.worker_id)

        # 3-8. job, plan, initial state, ring link, training, DONE
        try:
            frame = runner.run(control.next("job", opts.job_timeout))
            job = loads_job(frame.payload)
            cfg = job.config
            step_timeout = cfg.step_timeout
            dataset = build_dataset(job.dataset)
            throughput = _measure_throughput(job, dataset, opts)
            runner.run(
                control.send(
                    MsgType.READY, {"dataset_len": len(dataset), "throughput": throughput}
                ),
                timeout=step_timeout,
            )

            plan = dict(runner.run(control.next("plan", cfg.ready_timeout + 60.0)).header)
            control.set_progress(plan["generation"], plan["start_step"])
            frame = runner.run(control.next("params", step_timeout))
            if frame.header.get("kind") != "init":
                raise ProtocolError(f"expected initial PARAMS, got header {frame.header!r}")
            state = bytes_to_state(frame.payload)

            device = torch.device(opts.device)
            model = job.model
            model.load_state_dict(state["model_state"])
            model.to(device)
            optimizer = None
            if plan["strategy"] == "ring":
                optimizer = job.optimizer_fn(model.parameters())
                if state.get("optimizer_state") is not None:
                    optimizer.load_state_dict(state["optimizer_state"])
                link = runner.run(
                    control.guarded(
                        build_ring_link(
                            server,
                            plan["peers"],
                            rank=plan["rank"],
                            generation=plan["generation"],
                            token=opts.token,
                            timeout=step_timeout,
                        )
                    ),
                    timeout=2 * step_timeout + 10.0,
                )

            ctx = StepContext(
                model, optimizer, job.loss_fn, dataset, plan, device, slowdown=opts.slowdown
            )
            version = frame.header.get("version", 0)
            if isinstance(version, bool) or not isinstance(version, int):
                raise ProtocolError(f"bad version in initial PARAMS header {frame.header!r}")
            run_steps(ctx, NetComm(runner, control, plan, link, version=version))
            # Async: the fastest worker may finish long before the slowest, so wait
            # up to job_timeout (coordinator death still ends the wait via EOF/ABORT).
            done_timeout = opts.job_timeout if plan.get("mode") == "async" else step_timeout
            runner.run(control.wait_done(done_timeout), timeout=done_timeout + 5.0)
            return 0
        except Aborted as e:
            log.error("worker stopped: %s", e)
            return 1
        except (HandshakeError, ConnectionError, TimeoutError) as e:
            if control.done_received:  # coordinator closed right after DONE
                log.debug("ignoring %r: DONE was already received", e)
                return 0
            log.error("worker stopped (coordinator %s): %s", where, e)
            return 1
        except Exception as e:  # noqa: BLE001
            if control.done_received:
                log.debug("ignoring %r: DONE was already received", e)
                return 0
            log.exception("worker failed")
            reason = f"{type(e).__name__}: {e}"
            _best_effort(runner, lambda: control.send(MsgType.ERROR, {"reason": reason}))
            return 1
    finally:
        # Order matters: PeerServer.close() also closes connections it handed out,
        # so close the ring link first. Every step is bounded so cleanup cannot hang.
        if link is not None:
            _best_effort(runner, link.close)
        if control is not None:
            _best_effort(runner, control.close)
        if server is not None:
            _best_effort(runner, server.close)
        runner.stop()


def _measure_throughput(job, dataset, opts: WorkerOptions) -> float | None:
    """Profile this machine on the main thread (heartbeats run on the background loop).

    Returns None when load balancing is off or profiling fails: the coordinator
    then falls back to an equal split. Profiling never fails the job.
    """
    cfg = job.config
    if not cfg.load_balance:
        return None
    try:
        return profile_throughput(
            job.model, job.loss_fn, dataset, torch.device(opts.device),
            steps=cfg.profile_steps, slowdown=opts.slowdown,
        )
    except Exception as e:  # noqa: BLE001
        log.warning("throughput profiling failed (%s: %s); using an equal split",
                    type(e).__name__, e)
        return None


async def _make_server() -> PeerServer:
    # Created on the runner's loop so its asyncio primitives belong to that loop.
    return PeerServer()
