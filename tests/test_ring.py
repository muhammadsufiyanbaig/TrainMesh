from __future__ import annotations

import asyncio

import pytest
import torch

from tests.fakes import make_queue_ring
from trainmesh.errors import ProtocolError
from trainmesh.protocol.transport import open_connection
from trainmesh.protocol.messages import MsgType
from trainmesh.protocol.auth import peer_mac
from trainmesh.training.gradients import tensor_to_bytes
from trainmesh.worker.peers import PeerServer, build_ring_link, connect_right
from trainmesh.worker.ring import ring_allreduce

TOKEN = "test-token"


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("length", [1, 3, 7, 10, 1001])
def test_allreduce_queue_links(n, length):
    async def main():
        links = make_queue_ring(n)
        inputs = [torch.arange(length, dtype=torch.float32) * (r + 1) for r in range(n)]
        results = await asyncio.wait_for(
            asyncio.gather(
                *[
                    ring_allreduce(
                        inputs[r], rank=r, world_size=n, link=links[r], step=3, generation=2
                    )
                    for r in range(n)
                ]
            ),
            20,
        )
        return results

    results = asyncio.run(main())
    expected = torch.arange(length, dtype=torch.float32) * (n * (n + 1) / 2)
    for result in results:
        assert torch.equal(result, expected)
        assert torch.equal(result, results[0])


def test_world_size_one_does_not_touch_link():
    flat = torch.ones(4)
    out = asyncio.run(
        asyncio.wait_for(
            ring_allreduce(flat, rank=0, world_size=1, link=None, step=0, generation=0), 5
        )
    )
    assert out is flat and torch.equal(out, torch.ones(4))


def test_rejects_non_fp32_or_non_contiguous():
    async def call(flat):
        return await ring_allreduce(flat, rank=0, world_size=1, link=None, step=0, generation=0)

    with pytest.raises(ValueError):
        asyncio.run(call(torch.ones(4, dtype=torch.float64)))
    with pytest.raises(ValueError):
        asyncio.run(call(torch.ones(8)[::2]))


class _ScriptedLink:
    """Discards sends and replies with a fixed (header, payload)."""

    def __init__(self, header, payload):
        self.reply = (header, payload)

    async def send(self, header, payload):
        pass

    async def recv(self):
        return self.reply


def _run_scripted(header, payload):
    # N=2, rank 0, L=4: step s=0 sends chunk 0, expects chunk 1 (2 elements).
    link = _ScriptedLink(header, payload)
    flat = torch.zeros(4)
    return asyncio.run(
        asyncio.wait_for(
            ring_allreduce(flat, rank=0, world_size=2, link=link, step=5, generation=7), 5
        )
    )


GOOD = {"gen": 7, "step": 5, "phase": "rs", "s": 0, "chunk": 1}
TWO = tensor_to_bytes(torch.ones(2))


@pytest.mark.parametrize(
    "override",
    [
        {"chunk": 0},  # wrong chunk
        {"gen": 6},
        {"step": 4},
        {"phase": "ag"},
        {"s": 1},
    ],
)
def test_header_mismatch_raises(override):
    with pytest.raises(ProtocolError):
        _run_scripted({**GOOD, **override}, TWO)


def test_wrong_element_count_raises():
    with pytest.raises(ProtocolError):
        _run_scripted(GOOD, tensor_to_bytes(torch.ones(3)))


def test_ragged_payload_raises():
    with pytest.raises(ProtocolError):
        _run_scripted(GOOD, b"\x00" * 7)


async def _tcp_ring(n: int, length: int, run_timeout: float):
    servers = [PeerServer() for _ in range(n)]
    links = []
    try:
        ports = [await s.start("127.0.0.1", 0, TOKEN) for s in servers]
        peers = [["127.0.0.1", p] for p in ports]
        links = await asyncio.wait_for(
            asyncio.gather(
                *[
                    build_ring_link(
                        servers[r], peers, rank=r, generation=1, token=TOKEN, timeout=30.0
                    )
                    for r in range(n)
                ]
            ),
            40,
        )
        base = torch.arange(length, dtype=torch.int64).remainder(1000).to(torch.float32)
        inputs = [base * (r + 1) for r in range(n)]
        results = await asyncio.wait_for(
            asyncio.gather(
                *[
                    ring_allreduce(
                        inputs[r], rank=r, world_size=n, link=links[r], step=0, generation=1
                    )
                    for r in range(n)
                ]
            ),
            run_timeout,
        )
        return base, results
    finally:
        await asyncio.gather(*[link.close() for link in links], return_exceptions=True)
        await asyncio.gather(*[s.close() for s in servers], return_exceptions=True)


def test_tcp_ring_three_workers_large_buffer():
    base, results = asyncio.run(_tcp_ring(3, 4_000_000, 60))
    expected = base * 6
    for result in results:
        assert torch.equal(result, expected)


def test_tcp_ring_two_workers():
    base, results = asyncio.run(_tcp_ring(2, 1001, 20))
    expected = base * 3
    for result in results:
        assert torch.equal(result, expected)


def test_build_ring_link_single_peer_returns_none():
    async def main():
        server = PeerServer()
        try:
            return await asyncio.wait_for(
                build_ring_link(
                    server, [["127.0.0.1", 1]], rank=0, generation=0, token=TOKEN, timeout=1.0
                ),
                5,
            )
        finally:
            await server.close()

    assert asyncio.run(main()) is None


def test_bad_peer_token_rejected():
    async def main():
        server = PeerServer()
        conn = None
        try:
            port = await server.start("127.0.0.1", 0, TOKEN)
            conn = await asyncio.wait_for(
                connect_right(
                    "127.0.0.1", port, token="wrong-token", generation=1, my_rank=0, timeout=5.0
                ),
                10,
            )
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(server.accept_left(1, 0, timeout=1.0), 5)
        finally:
            if conn is not None:
                await conn.close()
            await server.close()

    asyncio.run(main())


def test_wrong_generation_or_rank_is_skipped_then_match_accepted():
    async def main():
        server = PeerServer()
        conns = []
        try:
            port = await server.start("127.0.0.1", 0, TOKEN)
            for gen, rank in [(0, 0), (1, 2), (1, 0)]:
                conns.append(
                    await asyncio.wait_for(
                        connect_right(
                            "127.0.0.1", port, token=TOKEN, generation=gen, my_rank=rank,
                            timeout=5.0,
                        ),
                        10,
                    )
                )
            accepted = await asyncio.wait_for(server.accept_left(1, 0, timeout=5.0), 10)
            assert accepted.peer_host == "127.0.0.1"
            await accepted.close()
        finally:
            for c in conns:
                await c.close()
            await server.close()

    asyncio.run(main())


def test_non_hello_frame_is_rejected():
    async def main():
        server = PeerServer()
        conn = None
        try:
            port = await server.start("127.0.0.1", 0, TOKEN)
            conn = await open_connection("127.0.0.1", port)
            await conn.send(MsgType.RING_CHUNK, {"gen": 1, "from_rank": 0,
                                                 "mac": peer_mac(TOKEN, 1, 0)})
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(server.accept_left(1, 0, timeout=1.0), 5)
        finally:
            if conn is not None:
                await conn.close()
            await server.close()

    asyncio.run(main())
