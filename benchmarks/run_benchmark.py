"""Run the scaling benchmark: strategy x workers x repeat, write results JSON."""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import torch
from torch import nn

from benchmarks import models
from benchmarks.analysis import summarize_run
from trainmesh import Trainer
from trainmesh.monitor.metrics import read_metrics

SEED = 0


def _model_spec(name: str):
    """-> (model_cls, train_dataset_factory, test_dataset_factory | None)"""
    if name == "synthetic":
        return models.SyntheticMLP, models.synthetic_dataset, None
    if name == "mlp":
        return models.MnistMLP, models.mnist_train, models.mnist_test
    if name == "cnn":
        return models.CifarCNN, models.cifar_train, models.cifar_test
    raise ValueError(f"unknown model {name!r}")


def _subdirs(base: Path) -> set[Path]:
    return {p for p in base.iterdir() if p.is_dir()}


def _new_run_dir(before: set[Path], after: set[Path]) -> Path:
    """The single directory that appeared between two snapshots of `base`."""
    new = after - before
    if len(new) != 1:
        raise RuntimeError(
            f"expected exactly one new run directory, found {len(new)}: "
            f"{sorted(str(p) for p in new)}"
        )
    return next(iter(new))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["synthetic", "mlp", "cnn"], default="synthetic")
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--strategies", nargs="+", default=["ring", "ps"],
                    choices=["ring", "ps", "ps-async"],
                    help="ps-async = parameter server in async mode")
    ap.add_argument("--steps", type=int, default=220)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--global-batch", type=int, default=256)
    ap.add_argument("--out", type=Path, default=Path("benchmarks/results/results.json"))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--local", action="store_true", help="sim mode: spawn local worker processes")
    ap.add_argument("--host", default=None, help="cluster mode: coordinator bind host")
    ap.add_argument("--port", type=int, default=29500)
    ap.add_argument("--token", default=None)
    ap.add_argument("--straggler", type=float, default=0.0, metavar="FACTOR",
                    help="local mode: slow worker 0 by FACTOR (>= 0) to demonstrate a straggler")
    ap.add_argument("--no-load-balance", action="store_true",
                    help="split the global batch equally instead of by measured speed")
    ap.add_argument("--eval", action="store_true", help="evaluate accuracy on the test set")
    args = ap.parse_args()

    if not args.local and not (args.host and args.token):
        ap.error("choose --local, or cluster mode with --host and --token")
    if args.straggler < 0:
        ap.error("--straggler must be >= 0")
    if args.straggler > 0 and not args.local:
        ap.error("--straggler needs --local (in cluster mode start a worker with --slowdown)")

    model_cls, train_factory, test_factory = _model_spec(args.model)
    # Pre-download once, before any fit (avoids concurrent-download races).
    train_ds = train_factory()
    test_ds = test_factory() if (args.eval and test_factory) else None

    args.out.parent.mkdir(parents=True, exist_ok=True)
    bench_root = Path("runs") / "bench"
    result = {
        "meta": {
            "model": args.model, "steps": args.steps, "warmup": args.warmup,
            "repeats": args.repeats, "global_batch": args.global_batch,
            "load_balance": not args.no_load_balance, "straggler": args.straggler,
            "mode": "local" if args.local else "cluster",
            "platform": platform.platform(), "torch": torch.__version__,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "runs": [],
    }

    for strategy in args.strategies:
        for n in args.workers:
            for rep in range(args.repeats):
                torch.manual_seed(SEED)
                model = model_cls()
                base = bench_root / f"{strategy}-n{n}-r{rep}"
                base.mkdir(parents=True, exist_ok=True)
                before = _subdirs(base)  # base is reused across invocations
                is_async = strategy == "ps-async"
                trainer = Trainer(
                    model, train_factory, nn.CrossEntropyLoss(),
                    lambda params: torch.optim.SGD(params, lr=0.05),
                    strategy="ps" if is_async else strategy,
                    mode="async" if is_async else "sync",
                    global_batch_size=args.global_batch,
                    max_steps=args.steps, seed=SEED, run_dir=str(base),
                    load_balance=not args.no_load_balance,
                )
                print(f"[bench] {strategy} workers={n} repeat={rep}", flush=True)
                if args.local:
                    slowdowns = [args.straggler] + [0.0] * (n - 1) if args.straggler > 0 else None
                    trained = trainer.fit(local_workers=n, local_slowdowns=slowdowns)
                else:
                    trained = trainer.fit(host=args.host, port=args.port,
                                          token=args.token, min_workers=n)
                run_dir = _new_run_dir(before, _subdirs(base))
                events = read_metrics(run_dir / "metrics.jsonl")
                row = {"strategy": strategy, "workers": n, "repeat": rep,
                       "load_balance": not args.no_load_balance,
                       "straggler": args.straggler,
                       **summarize_run(events, args.warmup),
                       "accuracy": models.evaluate(trained, test_ds) if test_ds is not None else None,
                       "run_dir": str(run_dir)}
                result["runs"].append(row)
                # Write after every run so partial results survive a crash.
                args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
                print(f"[bench]   step_ms={row['step_ms_median']:.1f} "
                      f"comm_fraction={row['comm_fraction']:.2f}", flush=True)

    print(f"[bench] wrote {args.out}")


if __name__ == "__main__":
    main()
