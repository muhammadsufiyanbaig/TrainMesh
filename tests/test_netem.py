from __future__ import annotations

import asyncio
import time

import pytest

from tests.fakes import connection_pair
from trainmesh.protocol import netem
from trainmesh.protocol.messages import MsgType


def _timed(coro_fn) -> float:
    async def main() -> float:
        t0 = time.perf_counter()
        await coro_fn()
        return time.perf_counter() - t0

    return asyncio.run(main())


def test_settings_defaults_and_values(monkeypatch):
    assert netem.settings() == (None, 0.0)
    monkeypatch.setenv("TRAINMESH_NET_MBPS", "8")
    monkeypatch.setenv("TRAINMESH_NET_LATENCY_MS", "250")
    assert netem.settings() == (1_000_000.0, 0.25)
    monkeypatch.setenv("TRAINMESH_NET_MBPS", "")
    assert netem.settings() == (None, 0.25)


@pytest.mark.parametrize("name,value", [
    ("TRAINMESH_NET_MBPS", "abc"), ("TRAINMESH_NET_MBPS", "0"),
    ("TRAINMESH_NET_MBPS", "-5"), ("TRAINMESH_NET_MBPS", "nan"),
    ("TRAINMESH_NET_LATENCY_MS", "-1"), ("TRAINMESH_NET_LATENCY_MS", "x"),
])
def test_invalid_values_raise(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        netem.settings()


def test_invalid_env_raises_from_throttle(monkeypatch):
    monkeypatch.setenv("TRAINMESH_NET_MBPS", "abc")
    with pytest.raises(ValueError, match="TRAINMESH_NET_MBPS"):
        asyncio.run(netem.throttle(10))


def test_no_env_is_instant():
    assert _timed(lambda: netem.throttle(10_000_000)) < 0.05


def test_bandwidth_delays_proportionally(monkeypatch):
    monkeypatch.setenv("TRAINMESH_NET_MBPS", "8")  # 1 MB/s
    assert _timed(lambda: netem.throttle(200_000)) >= 0.15


def test_concurrent_sends_serialize_on_node_lock(monkeypatch):
    monkeypatch.setenv("TRAINMESH_NET_MBPS", "8")

    async def two():
        await asyncio.gather(netem.throttle(100_000), netem.throttle(100_000))

    assert _timed(two) >= 0.15


def test_latency_only_is_not_serialized(monkeypatch):
    monkeypatch.setenv("TRAINMESH_NET_LATENCY_MS", "200")
    assert _timed(lambda: netem.throttle(10)) >= 0.15

    async def two():
        await asyncio.gather(netem.throttle(10), netem.throttle(10))

    assert _timed(two) < 0.35


def test_works_across_event_loops(monkeypatch):
    monkeypatch.setenv("TRAINMESH_NET_MBPS", "8")

    async def contended():
        # Contention is what binds an asyncio.Lock to its loop; a lock reused across
        # loops would raise RuntimeError on the second run.
        await asyncio.gather(netem.throttle(1_000), netem.throttle(1_000))

    for _ in range(3):
        asyncio.run(contended())
    assert len(netem._locks) <= 1


def test_end_to_end_send_is_throttled(monkeypatch):
    monkeypatch.setenv("TRAINMESH_NET_MBPS", "8")

    async def main() -> float:
        client, server_side, server = await connection_pair()
        try:
            t0 = time.perf_counter()
            await client.send(MsgType.PARAMS, {}, b"\x00" * 200_000)
            frame = await server_side.recv(timeout=10)
            elapsed = time.perf_counter() - t0
            assert len(frame.payload) == 200_000
            return elapsed
        finally:
            await client.close()
            await server_side.close()
            server.close()
            await server.wait_closed()

    assert asyncio.run(main()) >= 0.15
