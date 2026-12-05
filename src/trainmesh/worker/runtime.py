"""Background asyncio loop so the main thread can train while network I/O runs."""
from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from typing import Any


class AsyncRunner:
    def __init__(self, name: str = "trainmesh-io") -> None:
        self._name = name
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None

    @property
    def loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None:
            raise RuntimeError("AsyncRunner is not started")
        return self._loop

    def start(self) -> None:
        if self._thread is not None:
            return
        loop = asyncio.new_event_loop()
        running = threading.Event()

        def target() -> None:
            asyncio.set_event_loop(loop)
            loop.call_soon(running.set)
            loop.run_forever()

        self._loop = loop
        self._thread = threading.Thread(target=target, name=self._name, daemon=True)
        self._thread.start()
        running.wait()

    def submit(self, coro) -> concurrent.futures.Future:
        return asyncio.run_coroutine_threadsafe(coro, self.loop)

    def run(self, coro, timeout: float | None = None) -> Any:
        fut = self.submit(coro)
        try:
            return fut.result(timeout)
        except concurrent.futures.TimeoutError:
            if fut.done():
                raise  # the coroutine's own TimeoutError: keep its message
            fut.cancel()
            raise TimeoutError(f"operation timed out after {timeout}s") from None

    def stop(self) -> None:
        loop, thread = self._loop, self._thread
        if loop is None or thread is None:
            return
        self._loop = None
        self._thread = None

        async def _shutdown() -> None:
            me = asyncio.current_task()
            tasks = [t for t in asyncio.all_tasks() if t is not me]
            for t in tasks:
                t.cancel()
            if tasks:
                await asyncio.wait(tasks, timeout=5.0)

        if thread.is_alive() and not loop.is_closed():
            try:
                asyncio.run_coroutine_threadsafe(_shutdown(), loop).result(7.0)
            except Exception:  # noqa: BLE001 - best effort, still stop the loop
                pass
            loop.call_soon_threadsafe(loop.stop)
            thread.join(5.0)
        if not thread.is_alive():
            loop.close()

    def __enter__(self) -> "AsyncRunner":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
