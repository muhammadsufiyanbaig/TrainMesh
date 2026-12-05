"""Per-process ("per-node") egress bandwidth and latency emulation.

Configured through environment variables, so spawned local workers inherit it:

* ``TRAINMESH_NET_MBPS``: egress bandwidth of this node in megabits per second (> 0).
  Unset or empty means no bandwidth limit.
* ``TRAINMESH_NET_LATENCY_MS``: one-way latency added to every frame (>= 0, default 0).

Model: each process is one node with one NIC. Every connection of the process (control
plane and ring) shares that NIC, so frames are serialized on a node egress lock and each
costs ``nbytes / bandwidth`` seconds. Latency is propagation delay, so it is applied
outside the lock and overlaps with other sends. Only egress is modelled; ingress is not.
The environment is read at call time, so it can change between runs in one process.
"""
from __future__ import annotations

import asyncio
import atexit
import logging
import os
import sys
import weakref

log = logging.getLogger("trainmesh.netem")

ENV_MBPS = "TRAINMESH_NET_MBPS"
ENV_LATENCY_MS = "TRAINMESH_NET_LATENCY_MS"

# One lock per running event loop: an asyncio.Lock must never be reused across loops.
_locks: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = (
    weakref.WeakKeyDictionary())


def _parse(name: str, raw: str) -> float:
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be a finite number, got {raw!r}")
    return value


def settings() -> tuple[float | None, float]:
    """Return ``(bytes_per_second | None, latency_seconds)`` from the environment."""
    bandwidth: float | None = None
    raw = os.environ.get(ENV_MBPS, "").strip()
    if raw:
        mbps = _parse(ENV_MBPS, raw)
        if mbps <= 0:
            raise ValueError(f"{ENV_MBPS} must be > 0, got {raw!r}")
        bandwidth = mbps * 1_000_000 / 8
    latency = 0.0
    raw = os.environ.get(ENV_LATENCY_MS, "").strip()
    if raw:
        ms = _parse(ENV_LATENCY_MS, raw)
        if ms < 0:
            raise ValueError(f"{ENV_LATENCY_MS} must be >= 0, got {raw!r}")
        latency = ms / 1000.0
    return bandwidth, latency


_timer_raised = False


def _raise_timer_resolution() -> None:
    """On Windows, ask for a 1 ms timer tick (default 15.6 ms makes short sleeps ~15 ms)."""
    global _timer_raised
    if _timer_raised:
        return
    _timer_raised = True
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.winmm.timeBeginPeriod(1)
    except (OSError, AttributeError) as exc:
        log.debug("could not raise Windows timer resolution: %s", exc)
        return

    def _restore() -> None:
        try:
            ctypes.windll.winmm.timeEndPeriod(1)
        except (OSError, AttributeError):
            pass

    atexit.register(_restore)


def _egress_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _locks.get(loop)
    if lock is None:
        # A contended Lock holds a strong ref to its loop, so weak keys alone never free
        # entries; drop the ones whose loop has been closed.
        for old in [lp for lp in _locks if lp.is_closed()]:
            del _locks[old]
        lock = _locks[loop] = asyncio.Lock()
    return lock


async def throttle(nbytes: int) -> None:
    """Delay a send of ``nbytes`` as a node with the configured NIC would."""
    bandwidth, latency = settings()
    if bandwidth is None and latency == 0.0:
        return  # fast path: no emulation, no awaits
    _raise_timer_resolution()
    if bandwidth is not None:
        async with _egress_lock():
            await asyncio.sleep(nbytes / bandwidth)
    if latency > 0.0:
        await asyncio.sleep(latency)
