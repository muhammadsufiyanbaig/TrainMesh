"""Coordinator-side worker registry: accept, handshake, liveness, frame routing.

Design notes:

* ``serve()`` closes a connection when its handler returns, so the per-worker
  reader loop runs INSIDE the handler coroutine for the worker's lifetime.
* Queues (``ready_q``, ``grad_q``, ``ckpt_q``) hold whole ``Frame`` objects
  (header + payload), so consumers can read either.
* Worker ids are allocated at accept time, in accept order. A connection that
  fails the handshake (or is rejected) still consumes its id, so ids of
  registered workers can have gaps; ids are unique and increasing.
* Late joiners (after ``close_registration()``) are rejected right after their
  HELLO is read, BEFORE authentication: they get ERROR "job already running"
  and ``worker_handshake`` raises ``HandshakeError`` with that reason. A worker
  that finishes its handshake in the race window just before the close is
  also sent that ERROR right after the handshake.
* When the job ends normally, workers disconnect and the reader reports a
  "disconnected" failure. Callers should stop consulting ``wait_or_fail`` /
  ``failure_reason`` once the job is done (or call ``close()``).
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Sequence

from trainmesh.coordinator.planner import WorkerInfo
from trainmesh.errors import (
    ConnectionClosed,
    HandshakeError,
    ProtocolError,
    TrainingAborted,
)
from trainmesh.protocol.auth import HANDSHAKE_MAX_PAYLOAD, coordinator_handshake
from trainmesh.protocol.messages import MsgType
from trainmesh.protocol.transport import Connection, serve

log = logging.getLogger("trainmesh.registry")

HANDSHAKE_TIMEOUT = 10.0
_CLOSE_TIMEOUT = 5.0
_BROADCAST_TIMEOUT = 5.0
_MAX_PRE_AUTH = 64
_BROADCAST_ERRORS = (ConnectionClosed, TimeoutError, asyncio.TimeoutError, OSError)

_HANDSHAKE_ERRORS = (HandshakeError, ProtocolError, ConnectionClosed, TimeoutError, OSError)


@dataclass(eq=False)
class WorkerHandle:
    worker_id: int
    conn: Connection
    host: str
    data_port: int
    hostname: str
    last_seen: float
    ready_q: asyncio.Queue = field(default_factory=asyncio.Queue)
    grad_q: asyncio.Queue = field(default_factory=asyncio.Queue)
    ckpt_q: asyncio.Queue = field(default_factory=asyncio.Queue)
    alive: bool = True
    cpu_count: int | None = None
    task: asyncio.Task | None = None  # the handler task running this worker's reader

    def info(self) -> WorkerInfo:
        return WorkerInfo(worker_id=self.worker_id, host=self.host, data_port=self.data_port)


def _valid_hello(hello: dict) -> tuple[int, str, int | None] | None:
    data_port = hello.get("data_port")
    hostname = hello.get("hostname")
    cpu_count = hello.get("cpu_count")
    if not isinstance(data_port, int) or isinstance(data_port, bool):
        return None
    if not 0 <= data_port <= 65535:
        return None
    if not isinstance(hostname, str):
        return None
    if cpu_count is not None and (not isinstance(cpu_count, int) or isinstance(cpu_count, bool)):
        return None
    return data_port, hostname[:255], cpu_count


class Registry:
    def __init__(
        self,
        *,
        token: str,
        heartbeat_interval: float,
        dead_after: float,
        on_metrics: Callable[[WorkerHandle, dict], None],
    ) -> None:
        self._token = token
        self._heartbeat_interval = heartbeat_interval
        self._dead_after = dead_after
        self._on_metrics = on_metrics

        self._workers: dict[int, WorkerHandle] = {}
        self._next_id = 0
        self._registration_closed = False
        self._closing = False
        self._finished = False
        self._pre_auth = asyncio.Semaphore(_MAX_PRE_AUTH)
        self._bg_tasks: set[asyncio.Task] = set()
        self._failure: str | None = None
        self._failed = asyncio.Event()
        self._changed = asyncio.Event()  # replaced on every registration change

        self._server: asyncio.Server | None = None
        self._monitor_task: asyncio.Task | None = None
        self._handler_tasks: set[asyncio.Task] = set()

    # ------------------------------------------------------------------ state

    @property
    def workers(self) -> list[WorkerHandle]:
        return sorted(
            (w for w in self._workers.values() if w.alive), key=lambda w: w.worker_id
        )

    @property
    def failure_reason(self) -> str | None:
        return self._failure

    def close_registration(self, keep: Sequence[WorkerHandle] | None = None) -> None:
        """Stop accepting workers. Registered workers not in ``keep`` are released.

        Released workers are marked dead and removed first (so their loss never
        calls fail()), then a background task sends them a best-effort ERROR
        "job already running" and ends their handler (which closes the socket).
        """
        self._registration_closed = True
        if keep is not None:
            keep_ids = {w.worker_id for w in keep}
            for w in list(self._workers.values()):
                if w.worker_id in keep_ids:
                    continue
                w.alive = False
                self._workers.pop(w.worker_id, None)
                bg = asyncio.ensure_future(self._release(w))
                self._bg_tasks.add(bg)
                bg.add_done_callback(self._bg_tasks.discard)
        self._notify_changed()

    async def _release(self, w: WorkerHandle) -> None:
        try:
            await asyncio.wait_for(
                w.conn.send(MsgType.ERROR, {"reason": "job already running"}), 2.0
            )
        except Exception:
            pass
        if w.task is not None:
            w.task.cancel()

    def finish(self) -> None:
        """Job is over: later worker loss no longer fails the job."""
        self._finished = True

    def fail(self, reason: str) -> None:
        if self._failure is not None:
            return
        self._failure = reason
        log.error("job failed: %s", reason)
        self._failed.set()

    def _notify_changed(self) -> None:
        old, self._changed = self._changed, asyncio.Event()
        old.set()

    # ----------------------------------------------------------------- server

    async def start(self, host: str, port: int) -> int:
        self._server = await serve(self._handle, host, port)
        self._monitor_task = asyncio.create_task(self._monitor())
        return self._server.sockets[0].getsockname()[1]

    async def wait_for_workers(self, n: int, timeout: float | None = None) -> list[WorkerHandle]:
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout
        while True:
            alive = self.workers
            if len(alive) >= n:
                return alive[:n]
            changed = self._changed
            remaining = None if deadline is None else deadline - loop.time()
            if remaining is not None and remaining <= 0:
                raise TimeoutError(f"only {len(alive)} of {n} workers joined")
            try:
                await asyncio.wait_for(changed.wait(), remaining)
            except asyncio.TimeoutError:
                raise TimeoutError(f"only {len(self.workers)} of {n} workers joined") from None

    async def wait_or_fail(self, aw: Awaitable[Any], timeout: float | None = None) -> Any:
        """Await ``aw``, but raise TrainingAborted if the job fails first."""
        task = asyncio.ensure_future(aw)
        fail_task = asyncio.ensure_future(self._failed.wait())
        try:
            done, _ = await asyncio.wait(
                {task, fail_task}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
            )
            if task in done:
                return task.result()
            if fail_task in done:
                raise TrainingAborted(self._failure or "job failed")
            raise TimeoutError(f"timed out after {timeout}s")
        finally:
            pending = [t for t in (task, fail_task) if not t.done()]
            for t in pending:
                t.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

    async def broadcast(
        self,
        type: MsgType,
        header: dict | None = None,
        payload: bytes = b"",
        workers: list[WorkerHandle] | None = None,
    ) -> None:
        """Best effort: per-worker errors are ignored."""
        targets = self.workers if workers is None else workers

        async def _send(w: WorkerHandle) -> None:
            try:
                await asyncio.wait_for(w.conn.send(type, header, payload), _BROADCAST_TIMEOUT)
            except _BROADCAST_ERRORS as exc:
                log.debug("broadcast to worker %d failed: %s", w.worker_id, exc)

        await asyncio.gather(*(_send(w) for w in targets))

    async def close(self) -> None:
        self._closing = True
        if self._monitor_task is not None:
            self._monitor_task.cancel()
            await asyncio.gather(self._monitor_task, return_exceptions=True)
        if self._server is not None:
            self._server.close()

        async def _close_conn(w: WorkerHandle) -> None:
            try:
                await asyncio.wait_for(w.conn.close(), 2.0)
            except Exception:
                pass

        await asyncio.gather(*(_close_conn(w) for w in list(self._workers.values())))
        tasks = [t for t in self._handler_tasks | self._bg_tasks if not t.done()]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        if self._server is not None:
            try:
                await asyncio.wait_for(self._server.wait_closed(), _CLOSE_TIMEOUT)
            except Exception:
                log.warning("server did not close within %ss", _CLOSE_TIMEOUT)
        for w in self._workers.values():
            w.alive = False
        self._notify_changed()

    # --------------------------------------------------------------- handling

    async def _handle(self, conn: Connection) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._handler_tasks.add(task)
        try:
            await self._handle_inner(conn, task)
        finally:
            if task is not None:
                self._handler_tasks.discard(task)

    async def _handle_inner(self, conn: Connection, task: asyncio.Task | None) -> None:
        worker_id = self._next_id
        self._next_id += 1
        host = conn.peer_host

        try:
            await asyncio.wait_for(self._pre_auth.acquire(), HANDSHAKE_TIMEOUT)
        except asyncio.TimeoutError:
            log.warning("too many pending handshakes; dropping %s", host)
            return
        try:
            handle = await self._admit(conn, worker_id, host, task)
        finally:
            self._pre_auth.release()
        if handle is None:
            return

        try:
            await self._read_loop(handle)
        finally:
            if handle.alive and not self._closing:
                self._lose(handle, "disconnected")

    async def _admit(
        self, conn: Connection, worker_id: int, host: str, task: asyncio.Task | None
    ) -> WorkerHandle | None:
        if self._registration_closed:
            await self._reject_after_hello(conn, host)
            return None

        try:
            hello = await coordinator_handshake(
                conn,
                self._token,
                worker_id=worker_id,
                heartbeat_interval=self._heartbeat_interval,
                timeout=HANDSHAKE_TIMEOUT,
            )
        except _HANDSHAKE_ERRORS as exc:
            log.warning("handshake with %s failed: %s: %s", host, type(exc).__name__, exc)
            return None

        fields = _valid_hello(hello)
        if fields is None:
            log.warning("worker at %s sent invalid hello fields", host)
            await self._send_error(conn, "bad hello fields")
            return None
        data_port, hostname, cpu_count = fields

        if self._registration_closed:  # closed while this handshake was in flight
            await self._send_error(conn, "job already running")
            return None

        handle = WorkerHandle(
            worker_id=worker_id,
            conn=conn,
            host=host,
            data_port=data_port,
            hostname=hostname,
            last_seen=time.monotonic(),
            cpu_count=cpu_count,
            task=task,
        )
        self._workers[worker_id] = handle
        self._notify_changed()
        log.info("worker %d (%s) registered from %s", worker_id, hostname, host)
        return handle

    async def _reject_after_hello(self, conn: Connection, host: str) -> None:
        try:
            await conn.recv(timeout=HANDSHAKE_TIMEOUT, max_payload=HANDSHAKE_MAX_PAYLOAD)
        except _HANDSHAKE_ERRORS as exc:
            log.warning("late joiner %s failed before rejection: %s", host, exc)
            return
        log.info("rejected late joiner %s: job already running", host)
        await self._send_error(conn, "job already running")

    @staticmethod
    async def _send_error(conn: Connection, reason: str) -> None:
        try:
            await conn.send(MsgType.ERROR, {"reason": reason})
        except Exception:
            pass

    async def _read_loop(self, handle: WorkerHandle) -> None:
        def touch() -> None:
            handle.last_seen = time.monotonic()

        label = f"worker {handle.worker_id} ({handle.hostname})"
        while True:
            try:
                frame = await handle.conn.recv(on_progress=touch)
            except (ConnectionClosed, ProtocolError, OSError) as exc:
                log.info("%s connection ended: %s", label, exc)
                return
            touch()
            t = frame.type
            if t == MsgType.HEARTBEAT:
                continue
            if t == MsgType.READY:
                handle.ready_q.put_nowait(frame)
            elif t == MsgType.GRAD_PUSH:
                handle.grad_q.put_nowait(frame)
            elif t == MsgType.CKPT_STATE:
                handle.ckpt_q.put_nowait(frame)
            elif t == MsgType.METRICS:
                try:
                    self._on_metrics(handle, frame.header)
                except Exception:
                    log.exception("on_metrics callback failed")
            elif t in (MsgType.COMM_FAILURE, MsgType.ERROR):
                self.fail(f"{label}: {frame.header.get('reason', t.name)}")
            else:
                self.fail(f"protocol error: unexpected {t.name} from {label}")

    def _lose(self, handle: WorkerHandle, what: str) -> None:
        """Worker is gone: drop it before registration closes, fail the job after."""
        if not handle.alive:
            return
        handle.alive = False
        self._workers.pop(handle.worker_id, None)
        self._notify_changed()
        label = f"worker {handle.worker_id} ({handle.hostname})"
        if self._finished:
            log.debug("%s gone after finish: %s", label, what)
        elif self._registration_closed:
            self.fail(f"{label} {what}")
        else:
            log.warning("dropping %s: %s", label, what)
        # Ending the handler makes serve() close the connection.
        if handle.task is not None and handle.task is not asyncio.current_task():
            handle.task.cancel()

    async def _monitor(self) -> None:
        interval = min(0.5, self._heartbeat_interval / 2)
        last_tick = time.monotonic()
        while True:
            await asyncio.sleep(interval)
            now = time.monotonic()
            late = now - last_tick > self._dead_after
            last_tick = now
            if late:  # our own loop was blocked; let readers drain heartbeats first
                continue
            for handle in list(self._workers.values()):
                if handle.alive and now - handle.last_seen > self._dead_after:
                    self._lose(
                        handle,
                        f"stopped responding (no heartbeat for {self._dead_after}s)",
                    )
