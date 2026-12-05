from __future__ import annotations

import asyncio
import concurrent.futures
import threading

import pytest

from trainmesh.worker.runtime import AsyncRunner


def test_run_returns_value():
    async def f():
        await asyncio.sleep(0.01)
        return 42

    with AsyncRunner() as r:
        assert r.run(f(), timeout=5) == 42


def test_exception_propagates():
    async def boom():
        raise ValueError("boom")

    with AsyncRunner() as r:
        with pytest.raises(ValueError, match="boom"):
            r.run(boom(), timeout=5)


def test_timeout_raises_builtin_timeouterror():
    with AsyncRunner() as r:
        with pytest.raises(TimeoutError):
            r.run(asyncio.sleep(5), timeout=0.1)


def test_stop_twice_and_never_started():
    r = AsyncRunner()
    r.stop()  # never started
    r.start()
    r.stop()
    r.stop()


def test_inner_timeout_message_preserved():
    async def f():
        raise TimeoutError("peer x:1 timed out")

    with AsyncRunner() as r:
        with pytest.raises(TimeoutError, match="peer x:1"):
            r.run(f())


def test_stop_releases_blocked_run():
    r = AsyncRunner()
    r.start()
    captured: list[BaseException] = []
    started = threading.Event()

    async def slow():
        started.set()
        await asyncio.sleep(30)

    def work():
        try:
            r.run(slow())
        except BaseException as e:  # noqa: BLE001
            captured.append(e)

    t = threading.Thread(target=work)
    t.start()
    assert started.wait(5)
    r.stop()
    t.join(timeout=5)
    assert not t.is_alive()
    assert len(captured) == 1
    assert isinstance(captured[0], (concurrent.futures.CancelledError, asyncio.CancelledError))
