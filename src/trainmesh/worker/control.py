"""Worker side of the control connection to the coordinator.

Everything here runs on the AsyncRunner's event loop. The main (training) thread
talks to it through ``AsyncRunner.run``.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from trainmesh.errors import Aborted, ConnectionClosed, ProtocolError
from trainmesh.protocol.auth import worker_handshake
from trainmesh.protocol.framing import Frame
from trainmesh.protocol.messages import MsgType
from trainmesh.protocol.transport import Connection, open_connection

log = logging.getLogger("trainmesh.control")

CONNECT_RETRY_INTERVAL = 1.0
_QUEUE_FOR = {
    MsgType.JOB_SPEC: "job",
    MsgType.PLAN: "plan",
    MsgType.PARAMS: "params",
}


class ControlChannel:
    def __init__(self, conn: Connection, welcome: dict) -> None:
        worker_id = welcome.get("worker_id")
        interval = welcome.get("heartbeat_interval")
        if isinstance(worker_id, bool) or not isinstance(worker_id, int):
            raise ProtocolError("WELCOME has no valid worker_id")
        if isinstance(interval, bool) or not isinstance(interval, (int, float)) or interval <= 0:
            raise ProtocolError("WELCOME has no valid heartbeat_interval")
        self._conn = conn
        self.worker_id: int = worker_id
        self.heartbeat_interval: float = float(interval)
        self.abort_reason: str | None = None
        self._abort = asyncio.Event()
        self._done = asyncio.Event()
        self._queues: dict[str, asyncio.Queue] = {k: asyncio.Queue() for k in ("job", "plan", "params")}
        self._gen = 0
        self._step = 0
        self._tasks: list[asyncio.Task] = []

    # -- connecting ---------------------------------------------------------

    @classmethod
    async def connect(
        cls, host: str, port: int, *, token: str, hello: dict, connect_timeout: float
    ) -> "ControlChannel":
        loop = asyncio.get_running_loop()
        deadline = loop.time() + connect_timeout
        while True:
            remaining = deadline - loop.time()
            try:
                conn = await open_connection(host, port, timeout=max(0.1, min(remaining, 5.0)))
                break
            except (OSError, ConnectionError, TimeoutError) as exc:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise ConnectionError(
                        f"could not reach coordinator at {host}:{port} after {connect_timeout}s"
                    ) from exc
                log.info("coordinator at %s:%s not reachable yet (%s); retrying", host, port, exc)
                await asyncio.sleep(min(CONNECT_RETRY_INTERVAL, remaining))
        try:
            welcome = await worker_handshake(conn, token, hello)
            return cls(conn, welcome)
        except BaseException:
            await conn.close()
            raise

    def start(self) -> None:
        """Start the reader and heartbeat tasks (must be called on the loop)."""
        loop = asyncio.get_running_loop()
        self._tasks = [
            loop.create_task(self._read_loop(), name="tm-control-reader"),
            loop.create_task(self._heartbeat_loop(), name="tm-control-heartbeat"),
        ]

    # -- background tasks ---------------------------------------------------

    def _do_abort(self, reason: str) -> None:
        if self.abort_reason is None:
            self.abort_reason = reason
            log.warning("aborting: %s", reason)
        self._abort.set()

    async def _read_loop(self) -> None:
        try:
            while True:
                # No timeout: a dead coordinator closes the socket (EOF), and the
                # step timeouts of the callers cover a silent one.
                frame = await self._conn.recv()
                name = _QUEUE_FOR.get(frame.type)
                if name is not None:
                    self._queues[name].put_nowait(frame)
                elif frame.type == MsgType.DONE:
                    self._done.set()
                    return
                elif frame.type in (MsgType.ABORT, MsgType.ERROR):
                    self._do_abort(str(frame.header.get("reason", frame.type.name.lower())))
                    return
                else:
                    self._do_abort(f"protocol error: unexpected {frame.type.name}")
                    return
        except (ConnectionClosed, ProtocolError):
            if not self._done.is_set():
                self._do_abort("lost connection to coordinator")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            log.exception("control reader failed")
            self._do_abort(f"control reader failed: {type(exc).__name__}: {exc}")

    async def _heartbeat_loop(self) -> None:
        try:
            while not self._abort.is_set() and not self._done.is_set():
                await asyncio.sleep(self.heartbeat_interval)
                await self._conn.send(
                    MsgType.HEARTBEAT, {"gen": self._gen, "step": self._step}
                )
        except ConnectionClosed:
            pass
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            log.debug("heartbeat stopped", exc_info=True)

    # -- API ----------------------------------------------------------------

    @property
    def done_received(self) -> bool:
        return self._done.is_set()

    def set_progress(self, generation: int, step: int) -> None:
        self._gen = generation
        self._step = step

    async def send(self, type: MsgType, header: dict | None = None, payload: bytes = b"") -> None:
        if self._abort.is_set():
            raise Aborted(self.abort_reason or "aborted")
        await self._conn.send(type, header, payload)

    async def _wait_first(self, task: "asyncio.Future", timeout: float | None) -> None:
        """Wait until ``task`` finishes, the abort event fires, or ``timeout`` passes."""
        abort_wait = asyncio.ensure_future(self._abort.wait())
        try:
            await asyncio.wait({task, abort_wait}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        finally:
            abort_wait.cancel()

    async def next(self, kind: str, timeout: float | None) -> Frame:
        if self._abort.is_set():
            raise Aborted(self.abort_reason or "aborted")
        get = asyncio.ensure_future(self._queues[kind].get())
        try:
            await self._wait_first(get, timeout)
            if self._abort.is_set():
                raise Aborted(self.abort_reason or "aborted")
            if get.done():
                return get.result()
            raise TimeoutError(f"timed out after {timeout}s waiting for {kind}")
        finally:
            if not get.done():
                get.cancel()

    async def wait_done(self, timeout: float) -> None:
        if self._done.is_set():
            return
        waiter = asyncio.ensure_future(self._done.wait())
        try:
            await self._wait_first(waiter, timeout)
            if waiter.done():
                return
            if self._abort.is_set():
                raise Aborted(self.abort_reason or "aborted")
            raise TimeoutError(f"timed out after {timeout}s waiting for DONE")
        finally:
            if not waiter.done():
                waiter.cancel()

    async def guarded(self, coro) -> Any:
        if self._abort.is_set():
            if asyncio.iscoroutine(coro):
                coro.close()
            raise Aborted(self.abort_reason or "aborted")
        task = asyncio.ensure_future(coro)
        try:
            await self._wait_first(task, None)
            if task.done():
                return task.result()
            raise Aborted(self.abort_reason or "aborted")
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def close(self) -> None:
        current = asyncio.current_task()
        tasks = [t for t in self._tasks if t is not current]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await self._conn.close()
