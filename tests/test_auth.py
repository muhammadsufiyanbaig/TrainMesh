from __future__ import annotations

import asyncio

import pytest

from trainmesh.errors import HandshakeError, ProtocolError
from trainmesh.protocol.auth import (
    NONCE_BYTES,
    compute_mac,
    coordinator_handshake,
    local_versions,
    make_nonce,
    peer_mac,
    verify_mac,
    versions_mismatch,
    worker_handshake,
)
from trainmesh.protocol.messages import MsgType

from tests.fakes import connection_pair


def _hello(**overrides) -> dict:
    hello = {
        "versions": local_versions(),
        "hostname": "testhost",
        "data_port": 12345,
        "device": "cpu",
        "cpu_count": 4,
    }
    hello.update(overrides)
    return hello


async def _shutdown(client, server_side, server) -> None:
    await client.close()
    await server_side.close()
    server.close()
    await server.wait_closed()


async def _run_both(coord_token, worker_token, hello, **coord_kwargs):
    """Run both handshakes; return (coordinator_result, worker_result) incl. exceptions."""
    client, server_side, server = await connection_pair()
    try:
        return await asyncio.wait_for(
            asyncio.gather(
                coordinator_handshake(
                    server_side, coord_token, worker_id=7, heartbeat_interval=1.0, **coord_kwargs
                ),
                worker_handshake(client, worker_token, hello),
                return_exceptions=True,
            ),
            10,
        )
    finally:
        await asyncio.wait_for(_shutdown(client, server_side, server), 10)


def test_mac_roundtrip():
    mac = compute_mac("t", b"n")
    assert verify_mac("t", b"n", mac) is True
    assert verify_mac("other", b"n", mac) is False
    assert verify_mac("t", b"other", mac) is False
    assert verify_mac("t", b"n", "zz") is False
    assert verify_mac("t", b"n", None) is False
    assert verify_mac("t", b"n", "\ud800") is False


def test_nonce():
    a, b = make_nonce(), make_nonce()
    assert len(a) == NONCE_BYTES == 32
    assert a != b


def test_local_versions_strip_local_suffix():
    assert "+" not in local_versions()["torch"]


def test_versions_mismatch():
    a = {"python": "3.13", "torch": "2.5.0", "trainmesh": "0.1.0"}
    assert versions_mismatch(a, dict(a)) is None
    assert "python" in versions_mismatch(a, {**a, "python": "3.10"})
    assert "torch" in versions_mismatch(a, {**a, "torch": "2.1.0"})


def test_handshake_success():
    async def run():
        return await _run_both("secret", "secret", _hello())

    coord, worker = asyncio.run(run())
    assert worker["worker_id"] == 7
    assert worker["heartbeat_interval"] == 1.0
    assert "server_mac" in worker
    assert coord["data_port"] == 12345


def test_wrong_token_rejected():
    async def run():
        return await _run_both("secret", "wrong", _hello())

    coord, worker = asyncio.run(run())
    assert isinstance(coord, HandshakeError)
    assert isinstance(worker, HandshakeError)
    assert "authentication failed" in str(worker)


def test_mac_for_other_nonce_rejected():
    async def run():
        hello = {**_hello(), "client_nonce": make_nonce().hex()}
        client, server_side, server = await connection_pair()
        try:
            async def fake_worker():
                await client.send(MsgType.HELLO, hello)
                frame = await client.recv(timeout=10)
                assert frame.type == MsgType.CHALLENGE
                await client.send(MsgType.AUTH, {"mac": compute_mac("secret", b"auth:other")})
                return await client.recv(timeout=10)

            return await asyncio.wait_for(
                asyncio.gather(
                    coordinator_handshake(
                        server_side, "secret", worker_id=1, heartbeat_interval=1.0
                    ),
                    fake_worker(),
                    return_exceptions=True,
                ),
                10,
            )
        finally:
            await asyncio.wait_for(_shutdown(client, server_side, server), 10)

    coord, reply = asyncio.run(run())
    assert isinstance(coord, HandshakeError)
    assert reply.type == MsgType.ERROR
    assert reply.header["reason"] == "authentication failed"


def test_version_mismatch_rejected():
    async def run():
        versions = {**local_versions(), "torch": "0.0.1"}
        return await _run_both("secret", "secret", _hello(versions=versions))

    coord, worker = asyncio.run(run())
    assert isinstance(coord, HandshakeError)
    assert isinstance(worker, HandshakeError)
    assert "version mismatch" in str(worker)
    assert "torch" in str(worker)


def test_coordinator_times_out_on_silent_worker():
    async def run():
        client, server_side, server = await connection_pair()
        try:
            await asyncio.wait_for(
                coordinator_handshake(
                    server_side, "secret", worker_id=1, heartbeat_interval=1.0, timeout=0.2
                ),
                10,
            )
        finally:
            await asyncio.wait_for(_shutdown(client, server_side, server), 10)

    with pytest.raises(TimeoutError):
        asyncio.run(run())


def test_oversized_hello_payload_rejected():
    async def run():
        hello = {**_hello(), "client_nonce": make_nonce().hex()}
        client, server_side, server = await connection_pair()
        sender = None
        try:
            sender = asyncio.create_task(
                client.send(MsgType.HELLO, hello, b"\x00" * (100 * 1024))
            )
            await asyncio.wait_for(
                coordinator_handshake(
                    server_side, "secret", worker_id=1, heartbeat_interval=1.0
                ),
                10,
            )
        finally:
            await asyncio.wait_for(_shutdown(client, server_side, server), 10)
            if sender is not None:
                try:
                    await asyncio.wait_for(sender, 10)
                except Exception:
                    pass

    with pytest.raises(ProtocolError):
        asyncio.run(run())


def test_peer_mac_binds_generation_and_rank():
    base = peer_mac("t", 1, 0)
    assert base != peer_mac("t", 2, 0)
    assert base != peer_mac("t", 1, 1)
    assert base == compute_mac("t", b"peer:1:0")


def test_worker_rejects_short_challenge_nonce():
    async def run():
        hello = _hello()
        client, server_side, server = await connection_pair()
        try:
            async def fake_coordinator():
                frame = await server_side.recv(timeout=10)
                assert frame.type == MsgType.HELLO
                await server_side.send(MsgType.CHALLENGE, {"nonce": b"peer:".hex()})

            return await asyncio.wait_for(
                asyncio.gather(
                    worker_handshake(client, "secret", hello),
                    fake_coordinator(),
                    return_exceptions=True,
                ),
                10,
            )
        finally:
            await asyncio.wait_for(_shutdown(client, server_side, server), 10)

    worker, _ = asyncio.run(run())
    assert isinstance(worker, ProtocolError)


def test_worker_rejects_coordinator_with_wrong_token():
    async def run():
        hello = _hello()
        client, server_side, server = await connection_pair()
        try:
            async def fake_coordinator():
                frame = await server_side.recv(timeout=10)
                assert frame.type == MsgType.HELLO
                client_nonce = bytes.fromhex(frame.header["client_nonce"])
                await server_side.send(MsgType.CHALLENGE, {"nonce": make_nonce().hex()})
                await server_side.recv(timeout=10)  # AUTH, ignored
                await server_side.send(
                    MsgType.WELCOME,
                    {
                        "worker_id": 1,
                        "heartbeat_interval": 1.0,
                        "server_mac": compute_mac("wrong", b"server:" + client_nonce),
                    },
                )

            return await asyncio.wait_for(
                asyncio.gather(
                    worker_handshake(client, "secret", hello),
                    fake_coordinator(),
                    return_exceptions=True,
                ),
                10,
            )
        finally:
            await asyncio.wait_for(_shutdown(client, server_side, server), 10)

    worker, _ = asyncio.run(run())
    assert isinstance(worker, HandshakeError)
    assert "coordinator failed authentication" in str(worker)


def test_coordinator_rejects_hello_without_client_nonce():
    async def run():
        hello = _hello()  # no client_nonce
        client, server_side, server = await connection_pair()
        try:
            async def fake_worker():
                await client.send(MsgType.HELLO, hello)
                return await client.recv(timeout=10)

            return await asyncio.wait_for(
                asyncio.gather(
                    coordinator_handshake(
                        server_side, "secret", worker_id=1, heartbeat_interval=1.0
                    ),
                    fake_worker(),
                    return_exceptions=True,
                ),
                10,
            )
        finally:
            await asyncio.wait_for(_shutdown(client, server_side, server), 10)

    coord, reply = asyncio.run(run())
    assert isinstance(coord, HandshakeError)
    assert reply.type == MsgType.ERROR
    assert reply.header["reason"] == "bad hello"
