from __future__ import annotations

import multiprocessing
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
from torch import nn

from trainmesh import Trainer
from trainmesh.monitor.metrics import read_metrics
from trainmesh.training.gradients import flatten_params
from tests.helpers import KillOnceDataset, TinyNet, make_dataset

pytestmark = pytest.mark.integration


def _trainer(tmp_path, **kw) -> Trainer:
    opts = dict(global_batch_size=32, run_dir=tmp_path, heartbeat_interval=0.5,
                dead_after=10.0, step_timeout=60)
    opts.update(kw)
    return Trainer(TinyNet(0), make_dataset(256), nn.CrossEntropyLoss(),
                   lambda p: torch.optim.SGD(p, lr=0.1), **opts)


def _run_dir(tmp_path):
    dirs = [d for d in tmp_path.iterdir() if d.is_dir()]
    assert len(dirs) == 1
    return dirs[0]


def _events(tmp_path):
    return read_metrics(_run_dir(tmp_path) / "metrics.jsonl")


def _check_two_workers(tmp_path, strategy):
    model = _trainer(tmp_path, strategy=strategy, max_steps=8).fit(
        local_workers=2, join_timeout=60)
    assert isinstance(model, nn.Module)
    assert any(e["event"] == "run_end" for e in _events(tmp_path))
    assert multiprocessing.active_children() == []


def test_local_ring_two_workers(tmp_path):
    _check_two_workers(tmp_path, "ring")


def test_local_ps_two_workers(tmp_path):
    _check_two_workers(tmp_path, "ps")


def test_local_two_matches_one(tmp_path):
    d1, d2 = tmp_path / "one", tmp_path / "two"
    m1 = _trainer(d1, max_steps=8).fit(local_workers=1, join_timeout=60)
    m2 = _trainer(d2, max_steps=8).fit(local_workers=2, join_timeout=60)
    assert multiprocessing.active_children() == []
    assert torch.allclose(flatten_params(m1.parameters()), flatten_params(m2.parameters()),
                          atol=1e-5)


def test_local_resume(tmp_path):
    _trainer(tmp_path, max_steps=4, checkpoint_every=2).fit(local_workers=2, join_timeout=60)
    run_dir = _run_dir(tmp_path)
    model = _trainer(tmp_path, max_steps=6, checkpoint_every=2).fit(
        local_workers=1, resume=run_dir, join_timeout=60)
    assert isinstance(model, nn.Module)
    assert multiprocessing.active_children() == []
    assert len([d for d in tmp_path.iterdir() if d.is_dir()]) == 1
    events = read_metrics(run_dir / "metrics.jsonl")  # logger appends
    last_start = max(i for i, e in enumerate(events) if e["event"] == "run_start")
    steps = [e for e in events[last_start:] if e["event"] == "step_summary"]
    assert steps and steps[0]["global_step"] == 4


def test_kill_worker_restarts_from_checkpoint(tmp_path):
    flag = tmp_path / "kill.flag"
    flag.write_text("x")
    runs = tmp_path / "runs"
    opts = dict(global_batch_size=24, max_steps=12, checkpoint_every=2, epochs=2,
                heartbeat_interval=0.5, dead_after=10.0, load_balance=False)
    killed = Trainer(
        TinyNet(0), KillOnceDataset(make_dataset(256), str(flag), kill_after=40),
        nn.CrossEntropyLoss(), lambda p: torch.optim.SGD(p, lr=0.1), run_dir=runs, **opts,
    ).fit(local_workers=3, max_restarts=1, join_timeout=60)
    assert isinstance(killed, nn.Module)
    assert multiprocessing.active_children() == []
    assert not flag.exists()
    events = read_metrics(_run_dir(runs) / "metrics.jsonl")
    restarts = [e for e in events if e["event"] == "restart"]
    assert len(restarts) == 1
    assert restarts[0]["from_step"] >= 2  # resumed from a checkpoint, not from scratch
    assert restarts[0]["workers"] == 2
    steps = [e for e in events if e["event"] == "step_summary"]
    assert steps[-1]["global_step"] == 11

    straight = Trainer(
        TinyNet(0), make_dataset(256), nn.CrossEntropyLoss(),
        lambda p: torch.optim.SGD(p, lr=0.1), run_dir=tmp_path / "straight", **opts,
    ).fit(local_workers=1, join_timeout=60)
    assert torch.allclose(flatten_params(killed.parameters()),
                          flatten_params(straight.parameters()), atol=1e-5)


def test_unguarded_script_fails_fast(tmp_path):
    repo = Path(__file__).resolve().parent.parent
    runs = tmp_path / "runs"
    script = tmp_path / "unguarded.py"
    lines = [
        "import torch",
        "from trainmesh import Trainer",
        "from tests.helpers import KillOnceDataset, TinyNet, make_dataset",
        "Trainer(TinyNet(0), make_dataset(64), torch.nn.CrossEntropyLoss(),",
        "        lambda p: torch.optim.SGD(p, lr=0.1), global_batch_size=16, max_steps=2,",
        f"        run_dir={str(runs)!r}).fit(local_workers=1, join_timeout=60)",
    ]
    script.write_text("\n".join(lines) + "\n", encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(repo) + os.pathsep + str(repo / "src")}
    t0 = time.monotonic()
    result = subprocess.run([sys.executable, str(script)], cwd=repo, env=env,
                            capture_output=True, text=True, timeout=120)
    elapsed = time.monotonic() - t0
    output = result.stdout + result.stderr
    assert result.returncode != 0
    assert "if __name__" in output
    # The worker watcher fires in ~11 s; the join_timeout=60 fallback would take > 60 s.
    assert "exited with code" in output
    assert elapsed < 45
    run_dirs = [d for d in runs.iterdir() if d.is_dir()] if runs.exists() else []
    assert len(run_dirs) <= 1
