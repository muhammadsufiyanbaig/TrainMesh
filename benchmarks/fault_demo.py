"""Reproducible fault-tolerance demo: one worker is killed mid-training, the run restarts.

Plot the result with:
    python -m benchmarks.plot_results --loss-restart <run>/metrics.jsonl --out report/figures/fault
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset

from benchmarks.run_benchmark import _model_spec, _net_env, _new_run_dir, _subdirs
from trainmesh import Trainer
from trainmesh.monitor.metrics import read_metrics

SEED = 0
GLOBAL_BATCH = 256


class KillOnce(Dataset):
    """Dataset wrapper: exactly one worker process dies once, after ``kill_after`` reads.

    Every process counts its own ``__getitem__`` calls. At ``kill_after`` it tries to delete
    ``flag_path``; only the process whose ``os.remove`` succeeds calls ``os._exit(7)``, so the
    kill happens once across all workers and all restarts. Module-level on purpose: when this
    file runs as ``__main__`` cloudpickle ships the class by value to the workers.
    """

    def __init__(self, base, flag_path: str, kill_after: int) -> None:
        self.base = base
        self.flag_path = flag_path
        self.kill_after = kill_after
        self._count = 0

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i):
        self._count += 1
        if self._count == self.kill_after:
            try:
                os.remove(self.flag_path)
            except FileNotFoundError:
                pass
            else:
                os._exit(7)
        return self.base[i]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["synthetic", "mlp", "cnn"], default="mlp")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--kill-after-reads", type=int, default=400,
                    help="reads (per worker process) before one worker dies; with load balancing "
                         "off each worker reads ~G/workers samples per step")
    ap.add_argument("--checkpoint-every", type=int, default=2,
                    help="must be small enough that a checkpoint exists before the kill")
    ap.add_argument("--threads-per-worker", type=int, default=2)
    ap.add_argument("--net-mbps", type=float, default=1000.0)
    ap.add_argument("--out-dir", type=Path, default=Path("runs/fault-demo"))
    args = ap.parse_args()

    if args.workers < 2:
        ap.error("--workers must be >= 2 (a restart needs a survivor)")
    if args.steps < 1 or args.kill_after_reads < 1 or args.checkpoint_every < 1:
        ap.error("--steps, --kill-after-reads and --checkpoint-every must be >= 1")
    if args.threads_per_worker < 1:
        ap.error("--threads-per-worker must be >= 1")
    if not (math.isfinite(args.net_mbps) and args.net_mbps > 0):
        ap.error("--net-mbps must be a finite number > 0")

    approx_kill_step = args.kill_after_reads * args.workers / GLOBAL_BATCH
    if approx_kill_step < args.checkpoint_every:
        print(f"[fault] WARNING: kill lands near step {approx_kill_step:.1f}, before the first "
              f"checkpoint (every {args.checkpoint_every}); the resume would start from step 0.",
              flush=True)
    if approx_kill_step >= args.steps:
        print(f"[fault] WARNING: kill lands near step {approx_kill_step:.1f}, after the run "
              f"ends ({args.steps} steps); nothing will be killed.", flush=True)

    model_cls, train_factory, _ = _model_spec(args.model)
    base_ds = train_factory()  # pre-download once, before any fit
    # Enough epochs that max_steps (not the epoch count) ends the run.
    epochs = math.ceil(args.steps * GLOBAL_BATCH / len(base_ds)) + 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    flag = args.out_dir / "kill.flag"
    flag.write_text("armed", encoding="utf-8")  # must exist before fit
    dataset = KillOnce(base_ds, str(flag), args.kill_after_reads)

    torch.manual_seed(SEED)
    trainer = Trainer(
        model_cls(), dataset, nn.CrossEntropyLoss(),
        lambda params: torch.optim.SGD(params, lr=0.05),
        global_batch_size=GLOBAL_BATCH, epochs=epochs, max_steps=args.steps,
        checkpoint_every=args.checkpoint_every, seed=SEED, run_dir=str(args.out_dir),
        load_balance=False,  # reads then happen only in training: the kill step is predictable
    )
    before = _subdirs(args.out_dir)
    print(f"[fault] {args.model}: {args.workers} workers, kill after {args.kill_after_reads} "
          f"reads (~step {approx_kill_step:.1f}), checkpoint every {args.checkpoint_every}",
          flush=True)
    with _net_env(args.net_mbps, None):
        trainer.fit(local_workers=args.workers, max_restarts=1,
                    local_threads=args.threads_per_worker, join_timeout=60)

    run_dir = _new_run_dir(before, _subdirs(args.out_dir))
    events = read_metrics(run_dir / "metrics.jsonl")
    restarts = [e for e in events if e.get("event") == "restart"]
    steps = [e["global_step"] for e in events if e.get("event") == "step_summary"]
    print(f"[fault] run dir: {run_dir}")
    for e in restarts:
        print(f"[fault] restart event: {e}")
    if not restarts:
        print("[fault] WARNING: no restart event (the kill did not fire)")
    print(f"[fault] final step: {max(steps) + 1 if steps else 0} of {args.steps}")
    print(f"[fault] plot: python -m benchmarks.plot_results --loss-restart "
          f"{run_dir / 'metrics.jsonl'} --out report/figures/fault")


if __name__ == "__main__":
    main()
