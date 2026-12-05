"""Communication interface the training loop uses (implemented by NetComm in Task 9)."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Protocol

from torch import Tensor

from trainmesh.errors import Aborted, ConnectionClosed, ProtocolError
from trainmesh.protocol.messages import MsgType
from trainmesh.training.gradients import bytes_to_tensor, tensor_to_bytes
from trainmesh.worker.ring import ring_allreduce

if TYPE_CHECKING:  # pragma: no cover
    from trainmesh.worker.control import ControlChannel
    from trainmesh.worker.ring import RingPeerLink
    from trainmesh.worker.runtime import AsyncRunner


class Comm(Protocol):
    rank: int
    world_size: int
    generation: int

    def allreduce_sum(self, step: int, flat: Tensor) -> Tensor: ...

    def ps_step(self, step: int, flat_grad: Tensor) -> Tensor: ...

    def report(self, metrics: dict) -> None: ...

    def send_checkpoint(self, global_step: int, state: bytes, final: bool) -> None: ...


# ---------------------------------------------------------------------------
# NetComm: bridges the (synchronous) training loop on the main thread to the
# network (asyncio loop in AsyncRunner's background thread).
# ---------------------------------------------------------------------------
_netlog = logging.getLogger("trainmesh.comm")
_FAILURE_SEND_TIMEOUT = 5.0


class NetComm(Comm):
    """Comm over the network. All methods are called from the main (training) thread."""

    def __init__(
        self,
        runner: "AsyncRunner",
        control: "ControlChannel",
        plan: dict,
        link: "RingPeerLink | None",
        version: int = 0,
    ) -> None:
        self.runner = runner
        self.control = control
        self.plan = plan
        self.link = link
        self.rank = int(plan["rank"])
        self.world_size = int(plan["world_size"])
        self.generation = int(plan["generation"])
        self.step_timeout = float(plan["step_timeout"])
        self.is_async = plan.get("mode", "sync") == "async"
        self.version = int(version)  # last server param version this worker holds
        self.last_staleness = 0
        self.last_applied = True

    def _send(self, type: MsgType, header: dict, payload: bytes = b"") -> None:
        self.runner.run(
            self.control.send(type, header, payload), timeout=self.step_timeout
        )

    def allreduce_sum(self, step: int, flat: Tensor) -> Tensor:
        # No outer timeout: the ring's per-receive timeouts handle hangs, and
        # guarded() ends the wait as soon as the coordinator aborts.
        coro = ring_allreduce(
            flat,
            rank=self.rank,
            world_size=self.world_size,
            link=self.link,
            step=step,
            generation=self.generation,
        )
        try:
            return self.runner.run(self.control.guarded(coro))
        except (TimeoutError, ConnectionClosed, ProtocolError) as e:
            reason = f"ring failure at step {step}: {e!r}"
            try:  # best effort: tell the coordinator which side noticed the failure
                self.runner.run(
                    self.control.send(MsgType.COMM_FAILURE, {"reason": reason}),
                    timeout=_FAILURE_SEND_TIMEOUT,
                )
            except Exception:  # noqa: BLE001
                _netlog.debug("could not send COMM_FAILURE", exc_info=True)
            raise Aborted(reason) from e

    def ps_step(self, step: int, flat_grad: Tensor) -> Tensor:
        self._send(
            MsgType.GRAD_PUSH,
            {"gen": self.generation, "step": step, "version": self.version},
            tensor_to_bytes(flat_grad),
        )
        try:
            frame = self.runner.run(
                self.control.next("params", self.step_timeout),
                timeout=self.step_timeout + 5.0,
            )
        except TimeoutError as e:
            raise Aborted(f"timed out waiting for params at step {step}") from e
        if frame.header.get("kind") != "step" or frame.header.get("step") != step:
            raise ProtocolError(
                f"expected PARAMS for step {step}, got header {frame.header!r}"
            )
        try:
            params = bytes_to_tensor(frame.payload)
        except ValueError as e:
            raise ProtocolError(f"bad PARAMS payload: {e}") from None
        # Sync replies carry no version/staleness; keep the previous values then.
        version = frame.header.get("version", self.version)
        staleness = frame.header.get("staleness", 0)
        if (isinstance(version, bool) or not isinstance(version, int)
                or isinstance(staleness, bool) or not isinstance(staleness, int)):
            raise ProtocolError(f"bad PARAMS version/staleness in header {frame.header!r}")
        applied = frame.header.get("applied", True)
        if not isinstance(applied, bool):
            raise ProtocolError(f"bad PARAMS applied flag in header {frame.header!r}")
        self.version = version
        self.last_staleness = staleness
        self.last_applied = applied
        return params

    def report(self, metrics: dict) -> None:
        extra = (
            {"staleness": self.last_staleness, "applied": self.last_applied}
            if self.is_async else {}
        )
        self._send(MsgType.METRICS, {"gen": self.generation, **metrics, **extra})
        step = metrics.get("global_step")
        if isinstance(step, int):
            self.control.set_progress(self.generation, step)

    def send_checkpoint(self, global_step: int, state: bytes, final: bool) -> None:
        self._send(
            MsgType.CKPT_STATE,
            {"gen": self.generation, "global_step": global_step, "final": final},
            state,
        )
