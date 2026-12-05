"""Run the scaling benchmark: strategy x workers x repeat, write results JSON."""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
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


@contextlib.contextmanager
def _net_env(mbps: float | None, latency_ms: float | None):
    """Set the netem env vars for one fit, then restore the previous values exactly."""
    wanted = {"TRAINMESH_NET_MBPS": mbps, "TRAINMESH_NET_LATENCY_MS": latency_ms}
    saved = {k: os.environ.get(k) for k in wanted}
    try:
        for key, value in wanted.items():
            if value is not None:
                os.environ[key] = repr(float(value))
        yield
    finally:
        for key, old in saved.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def validate_train_flags(epochs, lr, momentum) -> None:
    """Raise ValueError unless epochs >= 1, lr > 0, 0 <= momentum < 1 (all finite)."""
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError(f"--epochs must be an int >= 1, got {epochs!r}")
    if not (math.isfinite(lr) and lr > 0):
        raise ValueError(f"--lr must be a finite number > 0, got {lr!r}")
    if not (math.isfinite(momentum) and 0 <= momentum < 1):
        raise ValueError(f"--momentum must be a finite number in [0, 1), got {momentum!r}")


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
    ap.add_argument("--threads-per-worker", type=int, default=None, metavar="INT",
                    help="local mode: fixed torch threads per worker (default: cores // N); "
                         "2 is recommended on an 8-core machine")
    ap.add_argument("--net-mbps", type=float, default=None, metavar="FLOAT",
                    help="emulate this per-node egress bandwidth in Mbit/s")
    ap.add_argument("--net-latency-ms", type=float, default=None, metavar="FLOAT",
                    help="emulate this one-way latency per frame in ms")
    ap.add_argument("--no-load-balance", action="store_true",
                    help="split the global batch equally instead of by measured speed")
    ap.add_argument("--eval", action="store_true", help="evaluate accuracy on the test set")
    ap.add_argument("--epochs", type=int, default=1,
                    help="epochs for Trainer; --steps still caps the run (default 1)")
    ap.add_argument("--lr", type=float, default=0.05, help="SGD learning rate (default 0.05)")
    ap.add_argument("--momentum", type=float, default=0.0, help="SGD momentum (default 0.0)")
    args = ap.parse_args()

    try:
        validate_train_flags(args.epochs, args.lr, args.momentum)
    except ValueError as e:
        ap.error(str(e))

    if not args.local and not (args.host and args.token):
        ap.error("choose --local, or cluster mode with --host and --token")
    if args.straggler < 0:
        ap.error("--straggler must be >= 0")
    if args.straggler > 0 and not args.local:
        ap.error("--straggler needs --local (in cluster mode start a worker with --slowdown)")
    if args.threads_per_worker is not None:
        if not args.local:
            ap.error("--threads-per-worker needs --local")
        if args.threads_per_worker < 1:
            ap.error("--threads-per-worker must be >= 1")
    if args.net_mbps is not None and not (math.isfinite(args.net_mbps) and args.net_mbps > 0):
        ap.error("--net-mbps must be a finite number > 0")
    if args.net_latency_ms is not None and not (
            math.isfinite(args.net_latency_ms) and args.net_latency_ms >= 0):
        ap.error("--net-latency-ms must be a finite number >= 0")
    if not args.local and (args.net_mbps is not None or args.net_latency_ms is not None):
        print("[bench] WARNING: without --local, --net-mbps/--net-latency-ms only throttle "
              "the coordinator; workers on other machines do not inherit the environment "
              "(set TRAINMESH_NET_* on each worker yourself).", flush=True)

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
            "epochs": args.epochs, "lr": args.lr, "momentum": args.momentum,
            "mode": "local" if args.local else "cluster",
            "threads_per_worker": args.threads_per_worker,
            "net_mbps": args.net_mbps, "net_latency_ms": args.net_latency_ms,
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
                    lambda params, lr=args.lr, momentum=args.momentum: torch.optim.SGD(
                        params, lr=lr, momentum=momentum),
                    strategy="ps" if is_async else strategy,
                    mode="async" if is_async else "sync",
                    epochs=args.epochs,
                    global_batch_size=args.global_batch,
                    max_steps=args.steps, seed=SEED, run_dir=str(base),
                    load_balance=not args.no_load_balance,
                )
                print(f"[bench] {strategy} workers={n} repeat={rep}", flush=True)
                with _net_env(args.net_mbps, args.net_latency_ms):
                    # What the run really used (a shell-level setting applies when no flag).
                    eff_mbps = os.environ.get("TRAINMESH_NET_MBPS") or None
                    eff_lat = os.environ.get("TRAINMESH_NET_LATENCY_MS") or None
                    eff_mbps = float(eff_mbps) if eff_mbps is not None else None
                    eff_lat = float(eff_lat) if eff_lat is not None else None
                    if args.local:
                        slowdowns = ([args.straggler] + [0.0] * (n - 1)
                                     if args.straggler > 0 else None)
                        trained = trainer.fit(local_workers=n, local_slowdowns=slowdowns,
                                              local_threads=args.threads_per_worker)
                    else:
                        trained = trainer.fit(host=args.host, port=args.port,
                                              token=args.token, min_workers=n)
                run_dir = _new_run_dir(before, _subdirs(base))
                events = read_metrics(run_dir / "metrics.jsonl")
                row = {"strategy": strategy, "workers": n, "repeat": rep,
                       "load_balance": not args.no_load_balance,
                       "straggler": args.straggler,
                       "threads_per_worker": args.threads_per_worker,
                       "net_mbps": eff_mbps, "net_latency_ms": eff_lat,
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
