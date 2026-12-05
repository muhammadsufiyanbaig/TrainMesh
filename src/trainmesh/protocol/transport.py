from __future__ import annotations

import asyncio
import logging
import socket
from typing import Awaitable, Callable

from trainmesh.errors import ConnectionClosed
from trainmesh.protocol import netem
from trainmesh.protocol.framing import Frame, encode_prefix, read_frame
from trainmesh.protocol.messages import MsgType

log = logging.getLogger("trainmesh.transport")


class Connection:
    """A framed, bidirectional connection.

    Any number of tasks may call ``send`` concurrently (an internal lock keeps
    frames from interleaving). Only ONE task may call ``recv`` at a time. A
    ``recv`` that times out or is cancelled mid-frame leaves the stream in an
    undefined position, so the connection should be closed afterwards.
    """

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self._reader = reader
        self._writer = writer
        self._send_lock = asyncio.Lock()
        self._closed = False
        try:
            sock = writer.get_extra_info("socket")
            if sock is not None:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:  # best effort only
            pass

    @property
    def peer_host(self) -> str:
        peername = self._writer.get_extra_info("peername")
        if not peername:
            return ""
        return str(peername[0])

    @property
    def closed(self) -> bool:
        return self._closed or self._writer.is_closing()

    async def send(
        self,
        type: MsgType,
        header: dict | None = None,
        payload: bytes | bytearray | memoryview = b"",
    ) -> None:
        # Normalize to a flat byte view so len/nbytes always count bytes.
        view = memoryview(payload).cast("B")
        head = encode_prefix(type, header or {}, view.nbytes)
        async with self._send_lock:
            if self.closed:
                raise ConnectionClosed("connection is closed")
            # Emulated NIC delay (no-op unless TRAINMESH_NET_* is set); the per-connection
            # lock stays held, so frame order is unchanged.
            await netem.throttle(len(head) + view.nbytes)
            if self.closed:
                raise ConnectionClosed("connection is closed")
            try:
                self._writer.write(head)
                if view.nbytes:
                    self._writer.write(view)
                await self._writer.drain()
            except OSError as exc:  # includes ConnectionResetError, BrokenPipeError
                raise ConnectionClosed(f"send failed: {exc}") from exc

    async def recv(
        self,
        timeout: float | None = None,
        on_progress: Callable[[], None] | None = None,
        max_payload: int | None = None,
    ) -> Frame:
        try:
            if timeout is None:
                return await self._read(on_progress, max_payload)
            return await asyncio.wait_for(self._read(on_progress, max_payload), timeout)
        except asyncio.TimeoutError:
            # On Python 3.10 asyncio.TimeoutError is not the builtin TimeoutError.
            raise TimeoutError(f"no complete frame within {timeout}s") from None

    async def _read(
        self, on_progress: Callable[[], None] | None, max_payload: int | None = None
    ) -> Frame:
        try:
            if max_payload is None:
                return await read_frame(self._reader, on_progress=on_progress)
            return await read_frame(
                self._reader, max_payload=max_payload, on_progress=on_progress
            )
        except ConnectionClosed:
            raise
        except OSError as exc:
            raise ConnectionClosed(f"receive failed: {exc}") from exc

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._writer.close()
            await self._writer.wait_closed()
        except Exception:  # peer may already be gone
            pass


async def open_connection(host: str, port: int, *, timeout: float = 10.0) -> Connection:
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout)
    except asyncio.TimeoutError:
        raise TimeoutError(f"timed out connecting to {host}:{port}") from None
    return Connection(reader, writer)


async def serve(
    handler: Callable[[Connection], Awaitable[None]], host: str, port: int
) -> asyncio.Server:
    async def on_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        conn = Connection(reader, writer)
        try:
            await handler(conn)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("connection handler failed for %s", conn.peer_host)
        finally:
            await conn.close()

    return await asyncio.start_server(on_client, host, port)
