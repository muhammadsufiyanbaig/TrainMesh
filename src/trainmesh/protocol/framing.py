from __future__ import annotations

import asyncio
import json
import struct
from dataclasses import dataclass
from typing import Callable

from trainmesh.errors import ConnectionClosed, ProtocolError
from trainmesh.protocol.messages import (
    MAGIC,
    MAX_HEADER_BYTES,
    MAX_PAYLOAD_BYTES,
    PROTOCOL_VERSION,
    MsgType,
)

PREFIX = struct.Struct(">2sBBIQ")
READ_CHUNK = 1 << 20


@dataclass(frozen=True)
class Frame:
    type: MsgType
    header: dict
    payload: bytes = b""


def encode_prefix(type: MsgType, header: dict, payload_len: int) -> bytes:
    """Return the fixed 16-byte prefix followed by the JSON header bytes."""
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    if len(header_bytes) > MAX_HEADER_BYTES:
        raise ProtocolError(f"header too large: {len(header_bytes)} bytes")
    return PREFIX.pack(MAGIC, PROTOCOL_VERSION, int(type), len(header_bytes), payload_len) + header_bytes


def encode_frame(frame: Frame) -> bytes:
    return encode_prefix(frame.type, frame.header, len(frame.payload)) + bytes(frame.payload)


async def _readexactly(reader: asyncio.StreamReader, n: int) -> bytes:
    try:
        return await reader.readexactly(n)
    except asyncio.IncompleteReadError as exc:
        raise ConnectionClosed(
            f"connection closed after {len(exc.partial)} of {n} bytes"
        ) from None


async def read_frame(
    reader: asyncio.StreamReader,
    *,
    max_payload: int = MAX_PAYLOAD_BYTES,
    on_progress: Callable[[], None] | None = None,
) -> Frame:
    prefix = await _readexactly(reader, PREFIX.size)
    magic, version, type_value, header_len, payload_len = PREFIX.unpack(prefix)
    if magic != MAGIC:
        raise ProtocolError(f"bad magic {magic!r}")
    if version != PROTOCOL_VERSION:
        raise ProtocolError(
            f"unsupported protocol version {version} (expected {PROTOCOL_VERSION})"
        )
    try:
        msg_type = MsgType(type_value)
    except ValueError:
        raise ProtocolError(f"unknown message type {type_value}") from None
    if header_len > MAX_HEADER_BYTES:
        raise ProtocolError(f"header too large: {header_len} bytes")
    if payload_len > max_payload:
        raise ProtocolError(f"payload too large: {payload_len} bytes (max {max_payload})")
    if on_progress is not None:
        on_progress()

    header_bytes = await _readexactly(reader, header_len) if header_len else b""
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ProtocolError(f"invalid header: {exc}") from None
    if not isinstance(header, dict):
        raise ProtocolError("header must be a JSON object")

    payload = bytearray()
    remaining = payload_len
    while remaining > 0:
        chunk = await _readexactly(reader, min(READ_CHUNK, remaining))
        payload += chunk
        remaining -= len(chunk)
        if on_progress is not None:
            on_progress()
    return Frame(msg_type, header, bytes(payload))
