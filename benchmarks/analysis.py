"""Pure analysis helpers for benchmark metrics (no torch)."""
from __future__ import annotations

from statistics import median


def summarize_run(events: list[dict], warmup: int) -> dict:
    start_step = 0
    global_batch = None
    for e in events:
        if e.get("event") == "run_start":
            start_step = e.get("start_step", 0)
            global_batch = e.get("global_batch")
            break
    cutoff = start_step + warmup

    per_step: dict[int, dict[str, float]] = {}
    for e in events:
        if e.get("event") != "step" or e["global_step"] < cutoff:
            continue
        agg = per_step.setdefault(e["global_step"], {"step_ms": 0.0, "compute_ms": 0.0, "comm_ms": 0.0})
        for k in agg:
            agg[k] = max(agg[k], e[k])
    if not per_step:
        raise ValueError(f"no step events with global_step >= {cutoff}")
    if not global_batch:
        raise ValueError("run_start event with global_batch is missing")

    step_med = median(a["step_ms"] for a in per_step.values())
    comp_med = median(a["compute_ms"] for a in per_step.values())
    comm_med = median(a["comm_ms"] for a in per_step.values())
    denom = comp_med + comm_med
    summaries = [e for e in events if e.get("event") == "step_summary"]
    return {
        "step_ms_median": step_med,
        "compute_ms_median": comp_med,
        "comm_ms_median": comm_med,
        "comm_fraction": comm_med / denom if denom else 0.0,
        "samples_per_s": global_batch / (step_med / 1000) if step_med else 0.0,
        "final_loss": summaries[-1]["loss"] if summaries else None,
    }


def speedup(t1: float, tn: float) -> float:
    return t1 / tn


def efficiency(s: float, n: int) -> float:
    return s / n


def karp_flatt(s: float, n: int) -> float | None:
    if n == 1:
        return None
    return (1 / s - 1 / n) / (1 - 1 / n)
