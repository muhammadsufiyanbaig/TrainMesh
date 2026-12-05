"""run_worker against a scripted fake coordinator (real mutual-auth handshake)."""
from __future__ import annotations

import asyncio
import socket
import threading
import time

import torch
from torch.utils.data import TensorDataset

from trainmesh.coordinator.checkpoint import bytes_to_state, state_to_bytes
from trainmesh.coordinator.param_server import SyncParamServer
from trainmesh.coordinator.planner import WorkerInfo, make_plan
from trainmesh.errors import HandshakeError
from trainmesh.protocol.auth import coordinator_handshake
from trainmesh.protocol.messages import MsgType
from trainmesh.protocol.transport import serve
from trainmesh.training.gradients import bytes_to_tensor, tensor_to_bytes
from trainmesh.training.jobspec import dumps_job
from trainmesh.worker.agent import WorkerOptions, run_worker

from tests.helpers import TinyNet, make_job, start_thread_workers

TOKEN = "test-token"
STEP = 20.0  # bound for every wait inside a fake-coordinator script


def _plan(job, **override) -> dict:
    plan = make_plan([WorkerInfo(0, "127.0.0.1", 0)], 256, job.config).for_rank(0)
    plan.update(override)
    return plan


async def _next(conn, timeout: float = STEP):
    """Next non-HEARTBEAT frame."""
    while True:
        frame = await conn.recv(timeout=timeout)
        if frame.type != MsgType.HEARTBEAT:
            return frame


async def _expect(conn, type: MsgType):
    frame = await _next(conn)
    assert frame.type == type, f"expected {type.name}, got {frame.type.name} {frame.header}"
    return frame


async def _setup(conn, job, plan: dict) -> None:
    """JOB_SPEC -> READY -> PLAN -> initial PARAMS."""
    await conn.send(MsgType.JOB_SPEC, {}, dumps_job(job))
    ready = await _expect(conn, MsgType.READY)
    assert ready.header["dataset_len"] == len(job.dataset)
    await conn.send(MsgType.PLAN, plan)
    init = state_to_bytes({"model_state": TinyNet(0).state_dict(), "optimizer_state": None})
    await conn.send(MsgType.PARAMS, {"kind": "init"}, init)


def _run(script, *, server_token: str = TOKEN, worker_token: str = TOKEN, **opts):
    """Serve ``script`` as the coordinator on the main thread; run one worker in a thread.

    Returns (exit_code, seconds the worker took).
    """
    out: dict = {}

    async def main() -> None:
        finished = asyncio.Event()

        async def handler(conn) -> None:
            try:
                await coordinator_handshake(
                    conn, server_token, worker_id=0, heartbeat_interval=0.2)
                await asyncio.wait_for(script(conn), 30)
            except HandshakeError as e:
                out["handshake_error"] = e
            except BaseException as e:  # noqa: BLE001  (re-raised in the test thread below)
                out["error"] = e
            finally:
                finished.set()  # serve() closes the connection once we return

        server = await serve(handler, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]

        def target() -> None:
            t0 = time.monotonic()
            try:
                out["rc"] = run_worker(WorkerOptions(
                    host="127.0.0.1", port=port, token=worker_token,
                    data_host="127.0.0.1", data_port=0, **opts))
            except BaseException as e:  # noqa: BLE001
                out["worker_exception"] = e
            out["seconds"] = time.monotonic() - t0

        thread = threading.Thread(target=target, name="tm-worker-test", daemon=True)
        thread.start()
        try:
            await asyncio.wait_for(finished.wait(), 30)
            await asyncio.get_running_loop().run_in_executor(None, thread.join, 15)
        finally:
            server.close()
        assert not thread.is_alive(), "worker thread did not exit"

    asyncio.run(main())
    if "error" in out:
        raise out["error"]
    assert "worker_exception" not in out, out.get("worker_exception")
    return out["rc"], out["seconds"], out


def test_ring_world1_completes():
    job = make_job("ring")
    seen: dict = {"steps": [], "ckpts": []}

    async def script(conn):
        await _setup(conn, job, _plan(job, total_steps=4, checkpoint_every=2))
        while True:
            frame = await _next(conn)
            if frame.type == MsgType.METRICS:
                seen["steps"].append(frame.header["global_step"])
            elif frame.type == MsgType.CKPT_STATE:
                h = frame.header
                seen["ckpts"].append((h["global_step"], h["final"]))
                if h["final"]:
                    seen["final_state"] = bytes_to_state(frame.payload)
                    break
            else:
                raise AssertionError(f"unexpected {frame.type.name}")
        await conn.send(MsgType.DONE, {})

    rc, _, _ = _run(script)
    assert rc == 0
    assert seen["steps"] == [0, 1, 2, 3]
    assert seen["ckpts"] == [(2, False), (4, True)]
    assert set(seen["final_state"]["model_state"]) == set(TinyNet(0).state_dict())
    assert seen["final_state"]["optimizer_state"] is not None


def test_ps_world1_completes():
    job = make_job("ps")
    master = TinyNet(0)
    ps = SyncParamServer(master, job.optimizer_fn(master.parameters()))
    seen: dict = {"pushes": [], "steps": [], "final": False}

    async def script(conn):
        await _setup(conn, job, _plan(job, total_steps=4, checkpoint_every=2))
        while not seen["final"]:
            frame = await _next(conn)
            if frame.type == MsgType.GRAD_PUSH:
                step = frame.header["step"]
                seen["pushes"].append(step)
                new = ps.apply([bytes_to_tensor(frame.payload)])
                await conn.send(MsgType.PARAMS, {"kind": "step", "step": step},
                                tensor_to_bytes(new))
            elif frame.type == MsgType.METRICS:
                seen["steps"].append(frame.header["global_step"])
            elif frame.type == MsgType.CKPT_STATE:
                seen["final"] = frame.header["final"]
            else:
                raise AssertionError(f"unexpected {frame.type.name}")
        await conn.send(MsgType.DONE, {})

    rc, _, _ = _run(script)
    assert rc == 0
    assert seen["pushes"] == [0, 1, 2, 3]
    assert seen["steps"] == [0, 1, 2, 3]


def test_abort_mid_run_exits_1():
    job = make_job("ring")

    async def script(conn):
        # Far more steps than the worker can finish before the ABORT lands.
        await _setup(conn, job, _plan(job, total_steps=5000, checkpoint_every=5000))
        await _expect(conn, MsgType.METRICS)
        await conn.send(MsgType.ABORT, {"reason": "test"})

    rc, seconds, _ = _run(script)
    assert rc == 1
    assert seconds < 10


def test_unreachable_coordinator_exits_1():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    t0 = time.monotonic()
    workers = start_thread_workers(1, port, TOKEN, connect_timeout=1.5)
    assert workers.join(timeout=20) == [1]
    assert time.monotonic() - t0 < 5


def test_wrong_token_exits_1():
    async def script(conn):  # never reached: the handshake fails first
        raise AssertionError("handshake should have failed")

    rc, _, out = _run(script, server_token="coordinator-token", worker_token="worker-token")
    assert rc == 1
    assert "handshake_error" in out


def test_bad_dataset_reports_error():
    job = make_job("ring", dataset=TensorDataset(torch.randn(256, 8)))  # items are 1-tuples
    seen: dict = {}

    async def script(conn):
        await _setup(conn, job, _plan(job, total_steps=4, checkpoint_every=2))
        frame = await _expect(conn, MsgType.ERROR)
        seen["reason"] = frame.header["reason"]

    rc, _, _ = _run(script)
    assert rc == 1
    assert "(input, target)" in seen["reason"]


def test_connection_dropped_right_after_done_exits_0():
    job = make_job("ring")

    async def script(conn):
        await _setup(conn, job, _plan(job, total_steps=1, checkpoint_every=1))
        await _expect(conn, MsgType.METRICS)
        ckpt = await _expect(conn, MsgType.CKPT_STATE)
        assert ckpt.header["final"] is True
        await conn.send(MsgType.DONE, {})
        await asyncio.sleep(0.3)  # let the worker's reader consume DONE before the RST
        conn._writer.transport.abort()  # hard close, like a coordinator exiting

    rc, _, _ = _run(script)
    assert rc == 0


def test_async_worker_waits_past_step_timeout_for_done():
    # The fake coordinator delays DONE for longer than step_timeout. In async mode the
    # fastest worker may finish long before the slowest, so it must keep waiting.
    job = make_job("ps", mode="async", step_timeout=1.0)
    master = TinyNet(0)
    ps = SyncParamServer(master, job.optimizer_fn(master.parameters()))
    seen: dict = {"pushes": [], "final": False}

    async def script(conn):
        await _setup(conn, job, _plan(job, total_steps=2, checkpoint_every=2))
        version = 0
        while not seen["final"]:
            frame = await _next(conn)
            if frame.type == MsgType.GRAD_PUSH:
                step = frame.header["step"]
                seen["pushes"].append(step)
                new = ps.apply([bytes_to_tensor(frame.payload)])
                version += 1
                await conn.send(
                    MsgType.PARAMS,
                    {"kind": "step", "step": step, "version": version,
                     "applied": True, "staleness": 0},
                    tensor_to_bytes(new))
            elif frame.type == MsgType.METRICS:
                pass
            elif frame.type == MsgType.CKPT_STATE:
                seen["final"] = frame.header["final"]
            else:
                raise AssertionError(f"unexpected {frame.type.name}")
        await asyncio.sleep(2.5)  # > step_timeout (1.0)
        await conn.send(MsgType.DONE, {})

    rc, _, _ = _run(script)
    assert rc == 0
    assert seen["pushes"] == [0, 1]
