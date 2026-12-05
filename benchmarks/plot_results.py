"""Plot benchmark results: speedup, efficiency, compute vs comm, PS vs ring."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from benchmarks.analysis import efficiency, karp_flatt, speedup  # noqa: E402

DPI = 300


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def _aggregate(results: dict) -> dict[str, dict[int, dict[str, float]]]:
    """strategy -> workers -> mean of each metric over repeats."""
    grouped = defaultdict(lambda: defaultdict(list))
    for r in results["runs"]:
        grouped[r["strategy"]][r["workers"]].append(r)
    out: dict = {}
    for strat, by_n in grouped.items():
        out[strat] = {}
        for n, rs in by_n.items():
            out[strat][n] = {k: _mean(r[k] for r in rs)
                             for k in ("step_ms_median", "compute_ms_median", "comm_ms_median")}
    return out


def _scaling(agg) -> dict[str, list[tuple[int, float, float]]]:
    """strategy -> [(n, speedup, efficiency)] using that strategy's n=1 run as T1."""
    out = {}
    for strat, by_n in agg.items():
        if 1 not in by_n:
            continue
        t1 = by_n[1]["step_ms_median"]
        rows = []
        for n in sorted(by_n):
            s = speedup(t1, by_n[n]["step_ms_median"])
            rows.append((n, s, efficiency(s, n)))
        out[strat] = rows
    return out


def karp_flatt_table(results: dict) -> list[dict]:
    rows = []
    for strat, pts in _scaling(_aggregate(results)).items():
        for n, s, e in pts:
            if n > 1:
                rows.append({"strategy": strat, "workers": n, "speedup": s,
                             "efficiency": e, "karp_flatt": karp_flatt(s, n)})
    return rows


def plot_all(results: dict, out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    agg = _aggregate(results)
    scaling = _scaling(agg)
    paths = []

    def save(fig, name):
        p = out_dir / name
        fig.tight_layout()
        fig.savefig(p, dpi=DPI)
        plt.close(fig)
        paths.append(p)

    # speedup
    fig, ax = plt.subplots(figsize=(6, 4.5))
    max_n = max((n for pts in scaling.values() for n, _, _ in pts), default=1)
    ax.plot([1, max_n], [1, max_n], "k--", label="ideal (y = N)")
    for strat, pts in scaling.items():
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=strat)
    ax.set(xlabel="workers (N)", ylabel="speedup", title="Speedup vs workers")
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "speedup.png")

    # efficiency
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for strat, pts in scaling.items():
        ax.plot([p[0] for p in pts], [p[2] for p in pts], "o-", label=strat)
    ax.axhline(1.0, color="k", linestyle="--", label="ideal")
    ax.set(xlabel="workers (N)", ylabel="efficiency (speedup / N)",
           title="Parallel efficiency", ylim=(0, 1.1))
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "efficiency.png")

    # compute vs comm (stacked bars, one group per workers, one bar per strategy)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    strategies = sorted(agg)
    ns = sorted({n for by_n in agg.values() for n in by_n})
    width = 0.8 / max(len(strategies), 1)
    for i, strat in enumerate(strategies):
        xs, comp, comm = [], [], []
        for j, n in enumerate(ns):
            if n in agg[strat]:
                xs.append(j + i * width)
                comp.append(agg[strat][n]["compute_ms_median"])
                comm.append(agg[strat][n]["comm_ms_median"])
        ax.bar(xs, comp, width, label=f"{strat} compute")
        ax.bar(xs, comm, width, bottom=comp, label=f"{strat} comm", hatch="//")
    ax.set_xticks([j + width * (len(strategies) - 1) / 2 for j in range(len(ns))])
    ax.set_xticklabels([str(n) for n in ns])
    ax.set(xlabel="workers (N)", ylabel="ms per step", title="Compute vs communication")
    ax.legend(fontsize=8)
    save(fig, "compute_comm.png")

    # PS vs ring
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for strat in strategies:
        pts = sorted(agg[strat].items())
        axes[0].plot([n for n, _ in pts], [v["step_ms_median"] for _, v in pts], "o-", label=strat)
        axes[1].plot([n for n, _ in pts], [v["comm_ms_median"] for _, v in pts], "o-", label=strat)
    axes[0].set(xlabel="workers (N)", ylabel="step time (ms)", title="Step time")
    axes[1].set(xlabel="workers (N)", ylabel="comm time (ms)", title="Communication time")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    save(fig, "ps_vs_ring.png")

    return paths


def plot_straggler(lb_results: dict, nolb_results: dict, out_dir: Path) -> Path:
    """Bar chart of step_ms_median (first run of each results dict), with vs without LB."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lb = float(lb_results["runs"][0]["step_ms_median"])
    nolb = float(nolb_results["runs"][0]["step_ms_median"])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    bars = ax.bar(["with load balancing", "without"], [lb, nolb],
                  color=["tab:green", "tab:red"])
    ax.bar_label(bars, fmt="%.1f ms")
    ratio = nolb / lb if lb > 0 else float("nan")
    ax.set(ylabel="median step time (ms)",
           title=f"Straggler: {ratio:.2f}x slower without load balancing")
    ax.set_ylim(0, max(lb, nolb) * 1.15)
    ax.grid(axis="y", alpha=0.3)
    p = out_dir / "straggler.png"
    fig.tight_layout()
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    return p


def plot_loss_with_restart(metrics_path: Path, out_dir: Path) -> Path:
    """Loss vs global_step; one colour per attempt (split at run_start), dashed line per restart."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    attempts: list[tuple[list[int], list[float]]] = []
    restarts: list[dict] = []
    for line in Path(metrics_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        kind = ev.get("event")
        if kind == "run_start" or (kind == "step_summary" and not attempts):
            attempts.append(([], []))
        if kind == "step_summary":
            attempts[-1][0].append(ev["global_step"])
            attempts[-1][1].append(ev["loss"])
        elif kind == "restart":
            restarts.append(ev)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (xs, ys) in enumerate(attempts):
        if xs:
            ax.plot(xs, ys, "-", label=f"attempt {i + 1}", alpha=0.9)
    for ev in restarts:
        ax.axvline(ev["from_step"], color="k", linestyle="--", linewidth=1,
                   label=f"restart ({ev['workers']} workers)")
    ax.set(xlabel="global step", ylabel="loss", title="Training loss across a worker failure")
    ax.legend()
    ax.grid(alpha=0.3)
    p = out_dir / "loss_restart.png"
    fig.tight_layout()
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    return p


def _load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot TrainMesh benchmark results.")
    ap.add_argument("results", type=Path, nargs="?")
    ap.add_argument("--out", type=Path, default=Path("report/figures"))
    ap.add_argument("--straggler", type=Path, nargs=2, metavar=("LB_JSON", "NOLB_JSON"),
                    help="bar chart of step time with vs without load balancing")
    ap.add_argument("--loss-restart", type=Path, metavar="METRICS_JSONL",
                    help="loss curve with restart markers from a fault-demo metrics.jsonl")
    args = ap.parse_args()
    if args.straggler or args.loss_restart:
        if args.results is not None:
            ap.error("RESULTS cannot be combined with --straggler/--loss-restart")
        if args.straggler:
            print(plot_straggler(_load(args.straggler[0]), _load(args.straggler[1]), args.out))
        if args.loss_restart:
            print(plot_loss_with_restart(args.loss_restart, args.out))
        return
    if args.results is None:
        ap.error("give RESULTS.json, or --straggler LB NOLB, or --loss-restart METRICS")
    results = _load(args.results)
    for p in plot_all(results, args.out):
        print(p)
    print(f"{'strategy':<8} {'N':>3} {'speedup':>8} {'eff':>6} {'karp-flatt':>10}")
    for r in karp_flatt_table(results):
        print(f"{r['strategy']:<8} {r['workers']:>3} {r['speedup']:>8.2f} "
              f"{r['efficiency']:>6.2f} {r['karp_flatt']:>10.3f}")


if __name__ == "__main__":
    main()
