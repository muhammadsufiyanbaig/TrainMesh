from __future__ import annotations

import asyncio
import json
import struct

import pytest

from trainmesh.errors import ConnectionClosed, ProtocolError
from trainmesh.protocol.framing import (
    PREFIX,
    READ_CHUNK,
    Frame,
    encode_frame,
    encode_prefix,
    read_frame,
)
from trainmesh.protocol.messages import MAX_HEADER_BYTES, MsgType


def _decode(data: bytes, **kwargs) -> Frame:
    async def run() -> Frame:
        reader = asyncio.StreamReader()
        reader.feed_data(data)
        reader.feed_eof()
        return await read_frame(reader, **kwargs)

    return asyncio.run(run())


def _raw(header: bytes, *, magic=b"TM", version=1, type_=1, payload_len=0, header_len=None) -> bytes:
    if header_len is None:
        header_len = len(header)
    return struct.pack(">2sBBIQ", magic, version, type_, header_len, payload_len) + header


def test_roundtrip_all_types():
    header = {"a": 1, "b": {"c": [1, 2]}}
    for msg_type in MsgType:
        for payload in (b"", b"xyz"):
            frame = Frame(msg_type, header, payload)
            assert _decode(encode_frame(frame)) == frame


def test_prefix_layout():
    p = encode_prefix(MsgType.HELLO, {}, 5)
    assert p[:2] == b"TM"
    assert p[2] == 1
    assert p[3] == 1
    assert p[4:8] == (2).to_bytes(4, "big")
    assert p[8:16] == (5).to_bytes(8, "big")
    assert p[16:] == b"{}"
    assert PREFIX.size == 16


def test_rejects_bad_magic():
    with pytest.raises(ProtocolError):
        _decode(_raw(b"{}", magic=b"XX"))


def test_rejects_bad_version():
    with pytest.raises(ProtocolError):
        _decode(_raw(b"{}", version=2))


def test_rejects_unknown_type():
    with pytest.raises(ProtocolError):
        _decode(_raw(b"{}", type_=99))


def test_rejects_reserved_type_14():
    with pytest.raises(ProtocolError):
        _decode(_raw(b"{}", type_=14))


def test_rejects_oversized_header():
    # Only the prefix is supplied: validation must fail before reading the header.
    with pytest.raises(ProtocolError):
        _decode(_raw(b"", header_len=MAX_HEADER_BYTES + 1))


def test_rejects_oversized_payload():
    with pytest.raises(ProtocolError):
        _decode(_raw(b"{}", payload_len=11), max_payload=10)


def test_rejects_non_dict_header():
    with pytest.raises(ProtocolError):
        _decode(_raw(json.dumps([1, 2]).encode()))


def test_rejects_invalid_utf8_header():
    with pytest.raises(ProtocolError):
        _decode(_raw(b"\xff\xfe"))


def test_rejects_invalid_json_header():
    with pytest.raises(ProtocolError):
        _decode(_raw(b"{not json"))


def test_truncated_raises_connection_closed():
    data = encode_frame(Frame(MsgType.PARAMS, {"k": "v"}, b"x" * 100))
    with pytest.raises(ConnectionClosed):
        _decode(data[: len(data) // 2])
    with pytest.raises(ConnectionClosed):
        _decode(b"")


def test_on_progress_called_per_chunk():
    payload = b"\x01" * (3 * (1 << 20))
    calls = []
    frame = _decode(
        encode_frame(Frame(MsgType.PARAMS, {}, payload)),
        on_progress=lambda: calls.append(1),
    )
    assert frame.payload == payload
    assert len(calls) >= 3  # prefix + 3 chunks = 4
    assert READ_CHUNK == 1 << 20
