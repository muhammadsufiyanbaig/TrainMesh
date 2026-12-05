from __future__ import annotations

import asyncio
import time

import pytest

from trainmesh.errors import ConnectionClosed
from trainmesh.protocol.messages import MsgType

from tests.fakes import connection_pair


async def _shutdown(client, server_side, server) -> None:
    await client.close()
    await server_side.close()
    server.close()
    await server.wait_closed()


def test_large_payload_roundtrip():
    async def run():
        client, server_side, server = await connection_pair()
        try:
            payload = bytes(range(256)) * (100_000_000 // 256) + b"\x07" * (100_000_000 % 256)
            assert len(payload) == 100_000_000
            sender = asyncio.create_task(client.send(MsgType.PARAMS, {"n": len(payload)}, payload))
            frame = await server_side.recv(timeout=60)
            await sender
            assert frame.type == MsgType.PARAMS
            assert frame.header == {"n": 100_000_000}
            assert frame.payload == payload
        finally:
            await _shutdown(client, server_side, server)

    asyncio.run(run())


def test_concurrent_senders_do_not_interleave():
    async def run():
        client, server_side, server = await connection_pair()
        try:
            async def sender(who: int) -> None:
                for i in range(50):
                    await client.send(
                        MsgType.RING_CHUNK, {"id": i, "who": who}, bytes([i % 256]) * 10_000
                    )

            tasks = [asyncio.create_task(sender(0)), asyncio.create_task(sender(1))]
            frames = [await server_side.recv(timeout=10) for _ in range(100)]
            await asyncio.gather(*tasks)
            assert len(frames) == 100
            for f in frames:
                assert f.payload == bytes([f.header["id"] % 256]) * 10_000
            for who in (0, 1):
                ids = [f.header["id"] for f in frames if f.header["who"] == who]
                assert ids == list(range(50))
        finally:
            await _shutdown(client, server_side, server)

    asyncio.run(run())


def test_recv_timeout():
    async def run():
        client, server_side, server = await connection_pair()
        try:
            with pytest.raises(TimeoutError):
                await client.recv(timeout=0.2)
        finally:
            await _shutdown(client, server_side, server)

    asyncio.run(run())


def test_peer_close_raises():
    async def run():
        client, server_side, server = await connection_pair()
        try:
            await server_side.close()
            with pytest.raises(ConnectionClosed):
                await client.recv(timeout=5)
        finally:
            await _shutdown(client, server_side, server)

    asyncio.run(run())


def test_send_after_peer_close_raises():
    async def run():
        client, server_side, server = await connection_pair()
        try:
            await server_side.close()
            chunk = b"\x00" * (1 << 20)

            async def pump() -> None:
                while True:
                    await client.send(MsgType.PARAMS, {}, chunk)
                    await asyncio.sleep(0)

            start = time.monotonic()
            with pytest.raises(ConnectionClosed):
                await asyncio.wait_for(pump(), 2.0)
            assert time.monotonic() - start < 2.0
        finally:
            await _shutdown(client, server_side, server)

    asyncio.run(run())


def test_send_non_byte_memoryview_counts_bytes():
    import array

    async def run():
        client, server_side, server = await connection_pair()
        try:
            floats = array.array("f", [1.0, 2.0, 3.0])
            await client.send(MsgType.GRAD_PUSH, {"k": 1}, memoryview(floats))
            await client.send(MsgType.PARAMS, {"k": 2}, b"after")
            first = await server_side.recv(timeout=5)
            second = await server_side.recv(timeout=5)
            assert len(first.payload) == 12
            assert first.payload == floats.tobytes()
            assert second.type == MsgType.PARAMS
            assert second.header == {"k": 2}
            assert second.payload == b"after"
        finally:
            await _shutdown(client, server_side, server)

    asyncio.run(run())


def test_peer_host():
    async def run():
        client, server_side, server = await connection_pair()
        try:
            assert client.peer_host == "127.0.0.1"
            assert server_side.peer_host == "127.0.0.1"
        finally:
            await _shutdown(client, server_side, server)

    asyncio.run(run())
