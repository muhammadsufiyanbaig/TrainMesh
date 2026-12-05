"""Peer-to-peer connections for the ring: an accepting server and a connecting helper."""
from __future__ import annotations

import asyncio
import logging

from trainmesh.errors import ConnectionClosed, ProtocolError
from trainmesh.protocol.auth import peer_mac, verify_mac
from trainmesh.protocol.messages import MsgType
from trainmesh.protocol.transport import Connection, open_connection, serve
from trainmesh.worker.ring import RingPeerLink

log = logging.getLogger("trainmesh.peers")

HELLO_TIMEOUT = 10.0
HELLO_MAX_PAYLOAD = 64 * 1024  # PEER_HELLO carries no payload
CONNECT_RETRY_INTERVAL = 0.5


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class PeerServer:
    """Accepts authenticated PEER_HELLO connections from the left neighbour.

    ``transport.serve`` closes a connection as soon as its handler returns, so the
    handler of an accepted peer must stay alive. It parks until the connection is
    closed by its owner or until ``close()`` sets the stop event. Consequence:
    ``close()`` also ends (closes) connections that ``accept_left`` already handed out.
    """

    def __init__(self) -> None:
        self._queue: asyncio.Queue[tuple[int, int, Connection]] = asyncio.Queue()
        self._stop = asyncio.Event()
        self._server: asyncio.Server | None = None
        self._token = ""

    async def start(self, host: str, port: int, token: str) -> int:
        self._token = token
        self._server = await serve(self._handle, host, port)
        return self._server.sockets[0].getsockname()[1]

    async def _handle(self, conn: Connection) -> None:
        try:
            frame = await conn.recv(timeout=HELLO_TIMEOUT, max_payload=HELLO_MAX_PAYLOAD)
        except (TimeoutError, ConnectionClosed, ProtocolError, OSError):
            return  # serve() closes the connection
        gen = frame.header.get("gen")
        from_rank = frame.header.get("from_rank")
        if (
            frame.type != MsgType.PEER_HELLO
            or not _is_int(gen)
            or not _is_int(from_rank)
            or not verify_mac(
                self._token, f"peer:{gen}:{from_rank}".encode(), frame.header.get("mac")
            )
        ):
            log.warning("rejected peer connection from %s", conn.peer_host)
            return
        await self._queue.put((gen, from_rank, conn))
        # Stay alive so serve() does not close the connection under its new owner.
        while not conn.closed and not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), 0.25)
            except asyncio.TimeoutError:
                pass

    async def accept_left(
        self, generation: int, expected_rank: int, timeout: float
    ) -> Connection:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError(
                    f"no peer connection from rank {expected_rank} (generation "
                    f"{generation}) within {timeout}s"
                )
            try:
                gen, from_rank, conn = await asyncio.wait_for(self._queue.get(), remaining)
            except asyncio.TimeoutError:
                continue  # the deadline check above raises TimeoutError
            if gen == generation and from_rank == expected_rank and not conn.closed:
                return conn
            await conn.close()

    async def close(self) -> None:
        self._stop.set()
        while not self._queue.empty():
            _, _, conn = self._queue.get_nowait()
            await conn.close()
        if self._server is not None:
            server, self._server = self._server, None
            server.close()
            try:
                await asyncio.wait_for(server.wait_closed(), 5.0)
            except (asyncio.TimeoutError, Exception):
                log.warning("peer server did not close cleanly")


async def connect_right(
    host: str,
    port: int,
    *,
    token: str,
    generation: int,
    my_rank: int,
    timeout: float,
) -> Connection:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    last_error: Exception | None = None
    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            raise TimeoutError(
                f"could not connect to peer {host}:{port} within {timeout}s ({last_error})"
            )
        try:
            conn = await open_connection(host, port, timeout=min(remaining, 5.0))
            break
        except (OSError, TimeoutError) as exc:
            last_error = exc
            await asyncio.sleep(min(CONNECT_RETRY_INTERVAL, max(0.0, deadline - loop.time())))
    try:
        await conn.send(
            MsgType.PEER_HELLO,
            {
                "gen": generation,
                "from_rank": my_rank,
                "mac": peer_mac(token, generation, my_rank),
            },
        )
    except BaseException:
        await conn.close()
        raise
    return conn


async def build_ring_link(
    server: PeerServer,
    peers: list,
    *,
    rank: int,
    generation: int,
    token: str,
    timeout: float,
) -> RingPeerLink | None:
    n = len(peers)
    if n == 1:
        return None
    if not 0 <= rank < n:
        raise ValueError(f"rank {rank} out of range for {n} peers")
    host, port = peers[(rank + 1) % n]
    right_task = asyncio.ensure_future(
        connect_right(
            host, int(port), token=token, generation=generation, my_rank=rank, timeout=timeout
        )
    )
    left_task = asyncio.ensure_future(server.accept_left(generation, (rank - 1) % n, timeout))
    try:
        right, left = await asyncio.gather(right_task, left_task)
    except BaseException:
        for task in (right_task, left_task):
            task.cancel()
        results = await asyncio.gather(right_task, left_task, return_exceptions=True)
        for result in results:  # close whichever side did connect
            if isinstance(result, Connection):
                await result.close()
        raise
    return RingPeerLink(right, left, timeout)
