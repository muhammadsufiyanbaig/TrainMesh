from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import Dataset, TensorDataset

from trainmesh.config import TrainConfig
from trainmesh.training.jobspec import JobSpec


class TinyNet(nn.Module):
    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.fc1 = nn.Linear(8, 16)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(16, 3)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def make_dataset(n: int = 256, seed: int = 0) -> TensorDataset:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 8, generator=g)
    y = (x[:, 0] > 0).long() + (x[:, 1] > 0).long()
    return TensorDataset(x, y)


def make_job(strategy="ring", dataset=None, **config_overrides) -> JobSpec:
    config = TrainConfig(
        **{"global_batch_size": 32, "checkpoint_every": 4, **config_overrides},
        strategy=strategy,
    )
    return JobSpec(
        model=TinyNet(0),
        dataset=dataset if dataset is not None else make_dataset(),
        loss_fn=nn.CrossEntropyLoss(),
        optimizer_fn=lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.9),
        config=config,
    )


class ThreadWorkers:
    """Handle for workers started by ``start_thread_workers``."""

    def __init__(self, threads: list, results: list, errors: list | None = None) -> None:
        self.threads = threads
        self._results = results
        self.errors: list = errors if errors is not None else []

    def join(self, timeout: float = 60) -> list[int]:
        """Wait for all workers; return exit codes (-1 for a worker still running)."""
        import time

        deadline = time.monotonic() + timeout
        for t in self.threads:
            t.join(max(0.0, deadline - time.monotonic()))
        return [r if (r is not None and not t.is_alive()) else -1
                for t, r in zip(self.threads, self._results)]


def start_thread_workers(
    n: int, port: int, token: str, *, per_worker_opts: list[dict] | None = None, **opts
) -> ThreadWorkers:
    """Run ``n`` workers (``run_worker``) in daemon threads named ``tm-worker-<i>``.

    ``per_worker_opts[i]`` is merged over the shared ``opts`` for worker ``i``.
    """
    import threading

    from trainmesh.worker.agent import WorkerOptions, run_worker

    import logging

    if per_worker_opts is not None and len(per_worker_opts) != n:
        raise ValueError(f"per_worker_opts has {len(per_worker_opts)} entries, expected {n}")
    results: list = [None] * n
    errors: list = []

    def target(i: int) -> None:
        try:
            results[i] = run_worker(WorkerOptions(
                host="127.0.0.1", port=port, token=token,
                data_host="127.0.0.1", data_port=0,
                **{**opts, **(per_worker_opts[i] if per_worker_opts else {})}))
        except BaseException as e:  # noqa: BLE001
            logging.getLogger("tests").exception("worker %d raised", i)
            errors.append(e)
            results[i] = 1

    threads = [threading.Thread(target=target, args=(i,), name=f"tm-worker-{i}", daemon=True)
               for i in range(n)]
    for t in threads:
        t.start()
    return ThreadWorkers(threads, results, errors)


class KillOnceDataset(Dataset):
    """Dataset wrapper: exactly one worker process dies once, after ``kill_after`` reads.

    Every process counts its own ``__getitem__`` calls. At ``kill_after``, it tries to
    delete ``flag_path``; only the process whose ``os.remove`` succeeds calls
    ``os._exit(7)``, so the kill happens once across all workers and all restarts.
    """

    def __init__(self, base, flag_path: str, kill_after: int = 40) -> None:
        self.base = base
        self.flag_path = flag_path
        self.kill_after = kill_after
        self._count = 0

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i):
        import os

        self._count += 1
        if self._count == self.kill_after:
            try:
                os.remove(self.flag_path)
            except FileNotFoundError:
                pass
            else:
                os._exit(7)
        return self.base[i]
