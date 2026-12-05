from __future__ import annotations

import asyncio
import threading

from trainmesh.protocol.transport import Connection, open_connection, serve


async def connection_pair() -> tuple[Connection, Connection, asyncio.Server]:
    """Return (client, server_side, server) connected over 127.0.0.1."""
    accepted: asyncio.Future[Connection] = asyncio.get_running_loop().create_future()

    async def handler(conn: Connection) -> None:
        accepted.set_result(conn)
        # Keep the handler alive; serve() closes the connection when it returns,
        # so wait until the test closes the connection itself.
        while not conn.closed:
            await asyncio.sleep(0.05)

    server = await serve(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    client = await open_connection("127.0.0.1", port)
    server_side = await asyncio.wait_for(accepted, 5.0)
    return client, server_side, server


class QueueLink:
    """In-memory RingLink: send puts on the out-queue, recv gets from the in-queue."""

    def __init__(self, inbox: asyncio.Queue, outbox: asyncio.Queue):
        self.inbox = inbox
        self.outbox = outbox

    async def send(self, header: dict, payload) -> None:
        await self.outbox.put((dict(header), bytes(payload)))

    async def recv(self) -> tuple[dict, bytes]:
        return await self.inbox.get()

    async def close(self) -> None:
        pass


def make_queue_ring(n: int) -> list[QueueLink]:
    """Link r's out-queue is link (r+1) % n's in-queue."""
    queues: list[asyncio.Queue] = [asyncio.Queue() for _ in range(n)]
    return [QueueLink(queues[r], queues[(r + 1) % n]) for r in range(n)]


class LocalCommGroup:
    """In-process all-reduce group for threaded loop tests."""

    def __init__(self, world_size: int, timeout: float = 30.0) -> None:
        self.world_size = world_size
        self.timeout = timeout
        self.barrier = threading.Barrier(world_size)
        self.slots: list = [None] * world_size

    def comm(self, rank: int) -> "LocalComm":
        return LocalComm(self, rank)


class LocalComm:
    generation = 1

    def __init__(self, group: LocalCommGroup, rank: int) -> None:
        self.group = group
        self.rank = rank
        self.world_size = group.world_size
        self.reports: list[dict] = []
        self.checkpoints: list[tuple[int, bytes, bool]] = []

    def allreduce_sum(self, step: int, flat):
        g = self.group
        g.slots[self.rank] = flat.clone()
        g.barrier.wait(g.timeout)
        total = g.slots[0].clone()
        for i in range(1, g.world_size):
            total += g.slots[i]
        g.barrier.wait(g.timeout)
        return total

    def ps_step(self, step: int, flat_grad):
        raise NotImplementedError

    def report(self, metrics: dict) -> None:
        self.reports.append(dict(metrics))

    def send_checkpoint(self, global_step: int, state: bytes, final: bool) -> None:
        self.checkpoints.append((global_step, state, final))
