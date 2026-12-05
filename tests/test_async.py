"""Async parameter server (S5): staleness rule, training, drops, config rules."""
from __future__ import annotations

import pytest

from tests.helpers import make_job
from tests.test_coordinator import _events, run_job
from trainmesh.config import TrainConfig
from trainmesh.coordinator.server import accept_push

CFG = {"heartbeat_interval": 0.2, "dead_after": 5.0}


@pytest.mark.parametrize("server, worker, max_stale, expected", [
    (5, 5, 4, True),
    (9, 5, 4, True),
    (10, 5, 4, False),
    (0, 0, 0, True),
    (1, 0, 0, False),
])
def test_accept_push(server, worker, max_stale, expected):
    assert accept_push(server, worker, max_stale) is expected


def test_async_trains(tmp_path):
    job = make_job("ps", mode="async", epochs=4, max_steps=30, **CFG)
    model, codes, run_dir = run_job(job, 2, tmp_path)

    assert codes == [0, 0]
    summaries = _events(run_dir, "step_summary")
    losses = [s["loss"] for s in sorted(summaries, key=lambda s: s["global_step"])]
    assert len(losses) == 30
    assert sum(losses[-5:]) / 5 < sum(losses[:5]) / 5

    steps = _events(run_dir, "step")
    assert len(steps) == 60
    assert all("staleness" in e for e in steps)

    start = _events(run_dir, "run_start")[0]
    assert start["config"]["mode"] == "async"
    end = _events(run_dir, "run_end")[0]
    assert end["pushes_applied"] > 0
    assert end["pushes_applied"] + end["pushes_dropped"] == 2 * 30


def test_async_max_staleness_zero_completes(tmp_path):
    job = make_job("ps", mode="async", epochs=4, max_steps=30, max_staleness=0, **CFG)
    model, codes, run_dir = run_job(job, 2, tmp_path)

    assert codes == [0, 0]
    end = _events(run_dir, "run_end")[0]
    assert end["pushes_applied"] + end["pushes_dropped"] == 2 * 30
    assert end["pushes_applied"] > 0  # the very first push is always fresh
    # Checkpoints are still written (final one at step 30).
    names = sorted(p.name for p in (run_dir / "checkpoints").iterdir())
    assert names[-1] == "ckpt-00000030.pt"


def test_async_straggler_completes(tmp_path):
    # The fast worker finishes long before the slow one (gap >> step_timeout);
    # it must keep waiting for DONE instead of timing out and failing the job.
    # End-to-end only: async with a straggler completes. The DONE-wait bug (fast worker
    # timing out while the slow one finishes) is covered deterministically by
    # tests/test_worker_agent.py::test_async_worker_waits_past_step_timeout_for_done.
    job = make_job("ps", mode="async", epochs=4, max_steps=30, load_balance=False,
                   step_timeout=30.0, **CFG)
    model, codes, run_dir = run_job(
        job, 2, tmp_path, per_worker_opts=[{}, {"slowdown": 20.0}])

    assert codes == [0, 0]
    end = _events(run_dir, "run_end")[0]
    assert end["pushes_applied"] + end["pushes_dropped"] == 2 * 30


def test_async_with_ring_is_rejected():
    with pytest.raises(ValueError, match="async mode requires strategy='ps'"):
        TrainConfig(mode="async", strategy="ring").validate()
