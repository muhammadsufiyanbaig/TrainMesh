"""Local simulation: run N worker processes on this machine."""
from __future__ import annotations

import logging
import multiprocessing
import os
import sys
import time
from typing import Sequence


def _worker_main(
    host: str, port: int, token: str, threads: int, slowdown: float = 0.0
) -> None:
    """Entry point of a spawned worker process (module-level so it pickles)."""
    import torch

    from trainmesh.worker.agent import WorkerOptions, run_worker

    torch.set_num_threads(threads)
    logging.basicConfig(level=logging.WARNING)
    sys.exit(run_worker(WorkerOptions(
        host=host, port=port, token=token, data_host="127.0.0.1", data_port=0, slowdown=slowdown)))


def spawn_local_workers(
    n: int,
    host: str,
    port: int,
    token: str,
    *,
    threads_per_worker: int | None = None,
    slowdowns: Sequence[float] | None = None,
) -> list[multiprocessing.Process]:
    if slowdowns is not None and len(slowdowns) != n:
        raise ValueError(f"slowdowns has {len(slowdowns)} entries but n is {n}")
    threads = threads_per_worker or max(1, (os.cpu_count() or 1) // n)
    ctx = multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(
            target=_worker_main,
            args=(host, port, token, threads, float(slowdowns[i]) if slowdowns else 0.0),
            daemon=True,
        )
        for i in range(n)
    ]
    started: list = []
    try:
        for p in procs:
            p.start()
            started.append(p)
    except BaseException:
        for p in started:
            p.terminate()
        stop_workers(started, timeout=2.0)
        raise
    return procs


def stop_workers(procs, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    for p in procs:
        p.join(max(0.0, deadline - time.monotonic()))
    for p in procs:
        if p.is_alive():
            p.terminate()
            p.join(2)
