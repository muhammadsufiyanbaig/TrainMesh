from __future__ import annotations

import asyncio
import contextlib

import pytest

from trainmesh.coordinator.registry import Registry
from trainmesh.errors import ConnectionClosed, HandshakeError, TrainingAborted
from trainmesh.protocol.auth import local_versions, worker_handshake
from trainmesh.protocol.messages import MsgType
from trainmesh.protocol.transport import open_connection

TOKEN = "test-token"
STEP = 5.0  # bound for every individual await


def make_hello(data_port: int = 12345) -> dict:
    return {
        "versions": local_versions(),
        "hostname": "h",
        "data_port": data_port,
        "device": "cpu",
        "cpu_count": 1,
    }


def run(coro, timeout: float = 30.0):
    async def bounded():
        return await asyncio.wait_for(coro, timeout)

    return asyncio.run(bounded())


class Env:
    """A running Registry plus the fake worker connections/tasks to clean up."""

    def __init__(self, dead_after: float = 2.0) -> None:
        self.metrics: list[tuple[int, dict]] = []
        self.metrics_event = asyncio.Event()
        self.registry = Registry(
            token=TOKEN,
            heartbeat_interval=0.2,
            dead_after=dead_after,
            on_metrics=self._on_metrics,
        )
        self.port = 0
        self._conns: list = []
        self._tasks: list[asyncio.Task] = []

    def _on_metrics(self, handle, header) -> None:
        self.metrics.append((handle.worker_id, header))
        self.metrics_event.set()

    async def start(self) -> None:
        self.port = await asyncio.wait_for(self.registry.start("127.0.0.1", 0), STEP)

    async def worker(self, token: str = TOKEN, hello: dict | None = None):
        """Connect + handshake. Raises whatever worker_handshake raises."""
        hello = hello if hello is not None else make_hello()
        conn = await open_connection("127.0.0.1", self.port, timeout=STEP)
        self._conns.append(conn)
        welcome = await asyncio.wait_for(worker_handshake(conn, token, hello, timeout=STEP), STEP)
        return conn, welcome

    def heartbeat(self, conn) -> asyncio.Task:
        async def loop() -> None:
            while True:
                await conn.send(MsgType.HEARTBEAT, {"gen": 0, "step": 0})
                await asyncio.sleep(0.2)

        task = asyncio.create_task(loop())
        self._tasks.append(task)
        return task

    async def aclose(self) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        for c in self._conns:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(c.close(), STEP)
        await asyncio.wait_for(self.registry.close(), 2 * STEP)


@contextlib.asynccontextmanager
async def env(dead_after: float = 2.0):
    e = Env(dead_after)
    try:
        await e.start()
        yield e
    finally:
        await e.aclose()


def test_two_workers_register():
    async def main():
        async with env() as e:
            await e.worker(hello=make_hello(data_port=1111))
            await e.worker(hello=make_hello(data_port=2222))
            ws = await e.registry.wait_for_workers(2, timeout=STEP)
            assert [w.worker_id for w in ws] == [0, 1]
            assert all(w.host == "127.0.0.1" for w in ws)
            assert [w.data_port for w in ws] == [1111, 2222]
            assert ws[0].info().worker_id == 0
            assert ws[1].info().data_port == 2222

    run(main())


def test_welcome_carries_worker_id():
    async def main():
        async with env() as e:
            _, welcome = await e.worker()
            assert welcome["worker_id"] == 0

    run(main())


def test_wrong_token_rejected_then_valid_worker_registers():
    async def main():
        async with env() as e:
            with pytest.raises(HandshakeError):
                await e.worker(token="wrong-token")
            await e.worker()
            ws = await e.registry.wait_for_workers(1, timeout=STEP)
            assert len(ws) == 1
            assert e.registry.failure_reason is None

    run(main())


def test_wait_for_workers_times_out():
    async def main():
        async with env() as e:
            await e.worker()
            await e.registry.wait_for_workers(1, timeout=STEP)
            with pytest.raises(TimeoutError, match="only 1 of 2 workers joined"):
                await e.registry.wait_for_workers(2, timeout=0.3)

    run(main())


def test_join_after_close_rejected():
    async def main():
        async with env() as e:
            e.registry.close_registration()
            with pytest.raises(HandshakeError, match="job already running"):
                await e.worker()
            assert e.registry.workers == []

    run(main())


def test_invalid_hello_fields_rejected():
    async def main():
        async with env() as e:
            for bad in ({"data_port": True}, {"data_port": 70000}, {"hostname": 5}, {"cpu_count": "x"}):
                hello = {**make_hello(), **bad}
                conn, _ = await e.worker(hello=hello)  # handshake itself succeeds
                frame = await asyncio.wait_for(conn.recv(), STEP)
                assert frame.type == MsgType.ERROR
                assert frame.header["reason"] == "bad hello fields"
            assert e.registry.workers == []
            # the registry still accepts a valid worker afterwards
            await e.worker()
            assert len(await e.registry.wait_for_workers(1, timeout=STEP)) == 1

    run(main())


def test_silent_worker_fails_job_after_close():
    async def main():
        async with env(dead_after=1.0) as e:
            await e.worker()  # connects, then says nothing
            await e.registry.wait_for_workers(1, timeout=STEP)
            e.registry.close_registration()
            with pytest.raises(TrainingAborted) as info:
                await asyncio.wait_for(e.registry.wait_or_fail(asyncio.sleep(10)), 3.0)
            assert "worker 0" in info.value.reason
            assert "stopped responding" in info.value.reason
            assert "worker 0" in (e.registry.failure_reason or "")

    run(main())


def test_silent_worker_dropped_before_close():
    async def main():
        async with env(dead_after=1.0) as e:
            await e.worker()
            await e.registry.wait_for_workers(1, timeout=STEP)
            await asyncio.sleep(2.0)
            assert e.registry.workers == []
            assert e.registry.failure_reason is None

    run(main())


def test_heartbeating_worker_stays_alive():
    async def main():
        async with env(dead_after=1.0) as e:
            conn, _ = await e.worker()
            e.heartbeat(conn)
            await e.registry.wait_for_workers(1, timeout=STEP)
            await asyncio.sleep(2.5)
            assert [w.worker_id for w in e.registry.workers] == [0]
            assert e.registry.failure_reason is None

    run(main())


def test_disconnect_after_close_fails_job():
    async def main():
        async with env() as e:
            conn, _ = await e.worker()
            e.heartbeat(conn)
            await e.registry.wait_for_workers(1, timeout=STEP)
            e.registry.close_registration()
            await conn.close()
            with pytest.raises(TrainingAborted, match="worker 0"):
                await e.registry.wait_or_fail(asyncio.sleep(10), timeout=3.0)

    run(main())


def test_routing():
    async def main():
        async with env() as e:
            conn, _ = await e.worker()
            (w,) = await e.registry.wait_for_workers(1, timeout=STEP)
            await conn.send(MsgType.READY, {"dataset_len": 7})
            await conn.send(MsgType.GRAD_PUSH, {"step": 3}, b"abcd")
            await conn.send(MsgType.CKPT_STATE, {"step": 4}, b"state")
            await conn.send(MsgType.METRICS, {"loss": 0.5})

            ready = await asyncio.wait_for(w.ready_q.get(), STEP)
            assert ready.header["dataset_len"] == 7
            grad = await asyncio.wait_for(w.grad_q.get(), STEP)
            assert grad.header["step"] == 3 and bytes(grad.payload) == b"abcd"
            ckpt = await asyncio.wait_for(w.ckpt_q.get(), STEP)
            assert ckpt.header["step"] == 4 and bytes(ckpt.payload) == b"state"
            await asyncio.wait_for(e.metrics_event.wait(), STEP)
            assert e.metrics == [(0, {"loss": 0.5})]
            assert w.ready_q.empty() and w.grad_q.empty() and w.ckpt_q.empty()

            await conn.send(MsgType.COMM_FAILURE, {"reason": "x"})
            with pytest.raises(TrainingAborted):
                await e.registry.wait_or_fail(asyncio.sleep(10), timeout=STEP)
            assert (e.registry.failure_reason or "").endswith(": x")

    run(main())


def test_unexpected_message_type_fails_job():
    async def main():
        async with env() as e:
            conn, _ = await e.worker()
            await e.registry.wait_for_workers(1, timeout=STEP)
            await conn.send(MsgType.PLAN, {})
            with pytest.raises(TrainingAborted, match="protocol error"):
                await e.registry.wait_or_fail(asyncio.sleep(10), timeout=STEP)

    run(main())


def test_wait_or_fail_first_reason_wins_and_passes_results():
    async def main():
        async with env() as e:
            async def value():
                return 42

            assert await e.registry.wait_or_fail(value(), timeout=1.0) == 42
            with pytest.raises(TimeoutError):
                await e.registry.wait_or_fail(asyncio.sleep(10), timeout=0.2)
            e.registry.fail("first")
            e.registry.fail("second")
            assert e.registry.failure_reason == "first"
            with pytest.raises(TrainingAborted, match="first"):
                await e.registry.wait_or_fail(asyncio.sleep(10), timeout=STEP)

    run(main())


def test_broadcast_reaches_workers():
    async def main():
        async with env() as e:
            c0, _ = await e.worker()
            c1, _ = await e.worker()
            await e.registry.wait_for_workers(2, timeout=STEP)
            await e.registry.broadcast(MsgType.ABORT, {"reason": "stop"})
            for c in (c0, c1):
                frame = await asyncio.wait_for(c.recv(), STEP)
                assert frame.type == MsgType.ABORT and frame.header["reason"] == "stop"

    run(main())


def test_surplus_worker_released_on_close_registration():
    async def main():
        async with env() as e:
            c0, _ = await e.worker()
            c1, _ = await e.worker()
            c2, _ = await e.worker()
            e.heartbeat(c0)
            e.heartbeat(c1)
            await e.registry.wait_for_workers(3, timeout=STEP)
            sel = await e.registry.wait_for_workers(2, timeout=STEP)
            e.registry.close_registration(keep=sel)
            assert [w.worker_id for w in e.registry.workers] == [0, 1]
            try:
                frame = await asyncio.wait_for(c2.recv(), STEP)
                assert frame.type == MsgType.ERROR
                assert frame.header["reason"] == "job already running"
            except ConnectionClosed:
                pass
            await c2.close()
            await asyncio.sleep(1.5)
            assert e.registry.failure_reason is None
            assert [w.worker_id for w in e.registry.workers] == [0, 1]

    run(main())


def test_finish_suppresses_failure_on_disconnect():
    async def main():
        async with env() as e:
            conn, _ = await e.worker()
            await e.registry.wait_for_workers(1, timeout=STEP)
            e.registry.close_registration()
            e.registry.finish()
            await conn.close()
            await asyncio.sleep(0.5)
            assert e.registry.workers == []
            assert e.registry.failure_reason is None

    run(main())
