import pytest

from benchmarks.analysis import efficiency, karp_flatt, speedup, summarize_run


def _events():
    ev = [{"ts": 0.0, "event": "run_start", "global_batch": 256, "start_step": 0}]
    for g in range(10):
        for wid, (s, c, m) in enumerate([(100, 80, 20), (120, 90, 30)]):
            ev.append({"ts": 1.0, "event": "step", "worker_id": wid, "global_step": g,
                       "step_ms": s, "compute_ms": c, "comm_ms": m})
        ev.append({"ts": 1.0, "event": "step_summary", "global_step": g,
                   "loss": 1.0 - 0.05 * g})
    return ev


def test_summarize_run():
    r = summarize_run(_events(), warmup=2)
    assert r["step_ms_median"] == 120
    assert r["compute_ms_median"] == 90
    assert r["comm_ms_median"] == 30
    assert r["comm_fraction"] == pytest.approx(0.25)
    assert r["samples_per_s"] == pytest.approx(256 / 0.12)
    assert r["final_loss"] == pytest.approx(0.55)


def test_summarize_run_no_steps_raises():
    with pytest.raises(ValueError):
        summarize_run(_events(), warmup=10)


def test_scaling_helpers():
    assert speedup(10, 4) == 2.5
    assert efficiency(2.5, 4) == 0.625
    assert karp_flatt(2.5, 4) == pytest.approx(0.2)
    assert karp_flatt(1.0, 1) is None
