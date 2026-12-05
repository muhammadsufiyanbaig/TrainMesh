"""Ring all-reduce (reduce-scatter then all-gather) over a pair of ring links."""
from __future__ import annotations

import asyncio
from typing import Protocol

import torch

from trainmesh.errors import ProtocolError
from trainmesh.protocol.messages import MsgType
from trainmesh.protocol.transport import Connection
from trainmesh.training.gradients import bytes_to_tensor, tensor_to_bytes


class RingLink(Protocol):
    async def send(self, header: dict, payload) -> None: ...

    async def recv(self) -> tuple[dict, bytes]: ...


class RingPeerLink:
    """A ring link over two TCP connections: send to the right, receive from the left."""

    def __init__(self, right: Connection, left: Connection, timeout: float):
        self.right = right
        self.left = left
        self.timeout = timeout

    async def send(self, header: dict, payload) -> None:
        await self.right.send(MsgType.RING_CHUNK, header, payload)

    async def recv(self) -> tuple[dict, bytes]:
        # TimeoutError propagates unchanged; the caller decides how to react.
        frame = await self.left.recv(timeout=self.timeout)
        if frame.type != MsgType.RING_CHUNK:
            raise ProtocolError(f"expected RING_CHUNK, got {frame.type.name}")
        return frame.header, frame.payload

    async def close(self) -> None:
        await asyncio.gather(self.right.close(), self.left.close(), return_exceptions=True)


async def _exchange(
    link: RingLink, header: dict, chunk: torch.Tensor
) -> tuple[dict, bytes]:
    """Send and receive concurrently: a sequential send-then-recv deadlocks once
    every rank's socket buffers are full."""
    send_task = asyncio.ensure_future(link.send(header, tensor_to_bytes(chunk)))
    recv_task = asyncio.ensure_future(link.recv())
    try:
        _, received = await asyncio.gather(send_task, recv_task)
        return received
    except BaseException:
        for task in (send_task, recv_task):
            task.cancel()
        await asyncio.gather(send_task, recv_task, return_exceptions=True)
        raise


def _check_incoming(
    header: dict,
    payload: bytes,
    expected: dict,
    expected_chunk: torch.Tensor,
) -> torch.Tensor:
    for key, want in expected.items():
        got = header.get(key)
        if got != want or isinstance(got, bool):
            raise ProtocolError(
                f"ring header mismatch on {key!r}: expected {want!r}, got {got!r}"
            )
    try:
        incoming = bytes_to_tensor(payload)
    except ValueError as exc:
        raise ProtocolError(f"bad ring payload: {exc}") from None
    if incoming.numel() != expected_chunk.numel():
        raise ProtocolError(
            f"ring chunk has {incoming.numel()} elements, expected {expected_chunk.numel()}"
        )
    return incoming


async def ring_allreduce(
    flat: torch.Tensor,
    *,
    rank: int,
    world_size: int,
    link: RingLink | None,
    step: int,
    generation: int,
) -> torch.Tensor:
    """Sum ``flat`` across all ranks in place and return it."""
    if flat.dtype != torch.float32 or flat.device.type != "cpu" or not flat.is_contiguous():
        raise ValueError("flat must be a contiguous float32 CPU tensor")
    if world_size == 1:
        return flat
    if link is None:
        raise ValueError("link is required when world_size > 1")

    n = world_size
    chunks = torch.tensor_split(flat, n)  # views into flat; empty chunks are allowed

    for s in range(n - 1):  # reduce-scatter
        si, ri = (rank - s) % n, (rank - s - 1) % n
        header = {"gen": generation, "step": step, "phase": "rs", "s": s, "chunk": si}
        got_header, payload = await _exchange(link, header, chunks[si])
        expected = {"gen": generation, "step": step, "phase": "rs", "s": s, "chunk": ri}
        incoming = _check_incoming(got_header, payload, expected, chunks[ri])
        chunks[ri].add_(incoming)

    for s in range(n - 1):  # all-gather
        si, ri = (rank + 1 - s) % n, (rank - s) % n
        header = {"gen": generation, "step": step, "phase": "ag", "s": s, "chunk": si}
        got_header, payload = await _exchange(link, header, chunks[si])
        expected = {"gen": generation, "step": step, "phase": "ag", "s": s, "chunk": ri}
        incoming = _check_incoming(got_header, payload, expected, chunks[ri])
        chunks[ri].copy_(incoming)

    return flat
