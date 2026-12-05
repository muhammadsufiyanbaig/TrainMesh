from __future__ import annotations

import functools
import hashlib
import hmac
import secrets
import sys

from trainmesh import __version__
from trainmesh.errors import HandshakeError, ProtocolError
from trainmesh.protocol.messages import MsgType
from trainmesh.protocol.transport import Connection

NONCE_BYTES = 32
# Unauthenticated peers must not be able to force large allocations.
HANDSHAKE_MAX_PAYLOAD = 64 * 1024


def make_nonce() -> bytes:
    return secrets.token_bytes(NONCE_BYTES)


def compute_mac(token: str, message: bytes) -> str:
    return hmac.new(token.encode("utf-8"), message, hashlib.sha256).hexdigest()


def verify_mac(token: str, message: bytes, mac: object) -> bool:
    # A hex digest is always ASCII; non-ASCII (e.g. lone surrogates) cannot be encoded.
    if not isinstance(mac, str) or not mac.isascii():
        return False
    expected = compute_mac(token, message)
    return hmac.compare_digest(expected.encode("utf-8"), mac.encode("utf-8"))


def peer_mac(token: str, generation: int, from_rank: int) -> str:
    return compute_mac(token, f"peer:{generation}:{from_rank}".encode())


def local_versions() -> dict:
    return dict(_local_versions())


@functools.lru_cache(maxsize=1)
def _local_versions() -> dict:
    import torch

    return {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "torch": str(torch.__version__).split("+")[0],
        "trainmesh": __version__,
    }


def versions_mismatch(a: dict, b: dict) -> str | None:
    diffs = [
        f"{key}: {a.get(key)} != {b.get(key)}"
        for key in ("python", "torch", "trainmesh")
        if a.get(key) != b.get(key)
    ]
    return "; ".join(diffs) if diffs else None


def _decode_nonce(value: object) -> bytes | None:
    """Return the nonce bytes if ``value`` is hex for exactly NONCE_BYTES bytes."""
    if not isinstance(value, str) or not value.isascii():
        return None
    try:
        raw = bytes.fromhex(value)
    except ValueError:
        return None
    return raw if len(raw) == NONCE_BYTES else None


async def _send_error(conn: Connection, reason: str) -> None:
    try:
        await conn.send(MsgType.ERROR, {"reason": reason})
    except Exception:  # the peer may already be gone; the caller raises anyway
        pass


async def coordinator_handshake(
    conn: Connection,
    token: str,
    *,
    worker_id: int,
    heartbeat_interval: float,
    timeout: float = 10.0,
) -> dict:
    frame = await conn.recv(timeout=timeout, max_payload=HANDSHAKE_MAX_PAYLOAD)
    if frame.type != MsgType.HELLO:
        raise ProtocolError(f"expected HELLO, got {frame.type.name}")
    hello = frame.header
    worker_versions = hello.get("versions")
    client_nonce = _decode_nonce(hello.get("client_nonce"))
    if not isinstance(worker_versions, dict) or client_nonce is None:
        await _send_error(conn, "bad hello")
        raise HandshakeError("bad hello: missing versions or client_nonce")

    nonce = make_nonce()
    await conn.send(MsgType.CHALLENGE, {"nonce": nonce.hex()})

    frame = await conn.recv(timeout=timeout, max_payload=HANDSHAKE_MAX_PAYLOAD)
    if frame.type != MsgType.AUTH:
        raise ProtocolError(f"expected AUTH, got {frame.type.name}")
    if not verify_mac(token, b"auth:" + nonce, frame.header.get("mac")):
        await _send_error(conn, "authentication failed")
        raise HandshakeError("authentication failed")

    mismatch = versions_mismatch(local_versions(), worker_versions)
    if mismatch is not None:
        reason = f"version mismatch: {mismatch}"
        await _send_error(conn, reason)
        raise HandshakeError(reason)

    await conn.send(
        MsgType.WELCOME,
        {
            "worker_id": worker_id,
            "heartbeat_interval": heartbeat_interval,
            "server_mac": compute_mac(token, b"server:" + client_nonce),
        },
    )
    return hello


async def _worker_recv(conn: Connection, expected: MsgType, timeout: float):
    frame = await conn.recv(timeout=timeout, max_payload=HANDSHAKE_MAX_PAYLOAD)
    if frame.type == MsgType.ERROR:
        raise HandshakeError(str(frame.header.get("reason", "rejected by coordinator")))
    if frame.type != expected:
        raise ProtocolError(f"expected {expected.name}, got {frame.type.name}")
    return frame


async def worker_handshake(
    conn: Connection, token: str, hello: dict, *, timeout: float = 10.0
) -> dict:
    client_nonce = make_nonce()
    await conn.send(MsgType.HELLO, {**hello, "client_nonce": client_nonce.hex()})

    frame = await _worker_recv(conn, MsgType.CHALLENGE, timeout)
    # Reject odd-length nonces so a rogue coordinator cannot get us to sign
    # another label's message (e.g. "peer:1:0").
    nonce = _decode_nonce(frame.header.get("nonce"))
    if nonce is None:
        raise ProtocolError("malformed CHALLENGE nonce")
    await conn.send(MsgType.AUTH, {"mac": compute_mac(token, b"auth:" + nonce)})

    frame = await _worker_recv(conn, MsgType.WELCOME, timeout)
    # Mutual auth: the worker later unpickles JOB_SPEC, so the coordinator must
    # prove it knows the token.
    if not verify_mac(token, b"server:" + client_nonce, frame.header.get("server_mac")):
        raise HandshakeError("coordinator failed authentication")
    return frame.header
