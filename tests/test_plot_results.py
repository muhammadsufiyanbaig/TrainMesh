import json

from benchmarks.plot_results import (karp_flatt_table, plot_all, plot_loss_with_restart,
                                     plot_straggler)


def test_plot_straggler_writes_png(tmp_path):
    lb = {"runs": [{"step_ms_median": 120.0}]}
    nolb = {"runs": [{"step_ms_median": 300.0}]}
    p = plot_straggler(lb, nolb, tmp_path / "f")
    assert p.name == "straggler.png" and p.stat().st_size > 0


def test_plot_loss_with_restart_writes_png(tmp_path):
    ev = [{"event": "run_start"}]
    ev += [{"event": "step_summary", "global_step": s, "loss": 2.0 - 0.1 * s} for s in range(6)]
    ev += [{"event": "restart", "restart": 1, "from_step": 4, "workers": 2, "reason": "x"},
           {"event": "run_start"}]
    ev += [{"event": "step_summary", "global_step": s, "loss": 2.0 - 0.1 * s} for s in range(4, 10)]
    m = tmp_path / "metrics.jsonl"
    m.write_text("\n".join(json.dumps(e) for e in ev) + "\n", encoding="utf-8")
    p = plot_loss_with_restart(m, tmp_path / "f")
    assert p.name == "loss_restart.png" and p.stat().st_size > 0


def _results():
    runs = []
    for strat, comm in (("ring", 10.0), ("ps", 25.0)):
        for n in (1, 2, 3, 4):
            for rep in range(2):
                step = 100.0 / n + comm * (n > 1) + rep
                runs.append({
                    "strategy": strat, "workers": n, "repeat": rep,
                    "step_ms_median": step,
                    "compute_ms_median": 100.0 / n,
                    "comm_ms_median": comm * (n > 1),
                    "comm_fraction": (comm * (n > 1)) / step,
                    "samples_per_s": 256 / (step / 1000),
                    "final_loss": 0.5, "accuracy": None, "run_dir": "x",
                })
    return {"meta": {"model": "synthetic"}, "runs": runs}


def test_plot_all_writes_four_pngs(tmp_path):
    paths = plot_all(_results(), tmp_path / "figs")
    assert len(paths) == 4
    names = {p.name for p in paths}
    assert names == {"speedup.png", "efficiency.png", "compute_comm.png", "ps_vs_ring.png"}
    for p in paths:
        assert p.exists() and p.stat().st_size > 0


def test_karp_flatt_table_rows():
    rows = karp_flatt_table(_results())
    assert len(rows) == 6  # 2 strategies x workers 2,3,4
    assert {(r["strategy"], r["workers"]) for r in rows} == {
        (s, n) for s in ("ring", "ps") for n in (2, 3, 4)}
    for r in rows:
        assert set(r) == {"strategy", "workers", "speedup", "efficiency", "karp_flatt"}
