from __future__ import annotations

import datetime as _dt
import json
import multiprocessing

import pytest
import torch
from torch import nn

import trainmesh.training.trainer as trainer_mod
from trainmesh.training.trainer import Trainer, _make_run_dir
from tests.helpers import TinyNet, make_dataset


def _trainer(tmp_path, **kw) -> Trainer:
    return Trainer(TinyNet(0), make_dataset(64), nn.CrossEntropyLoss(),
                   lambda p: torch.optim.SGD(p, lr=0.1), run_dir=tmp_path, **kw)


def test_optimizer_instance_rejected(tmp_path):
    model = TinyNet(0)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with pytest.raises(TypeError, match="factory"):
        Trainer(model, make_dataset(64), nn.CrossEntropyLoss(), opt, run_dir=tmp_path)


def test_non_callable_optimizer_rejected(tmp_path):
    with pytest.raises(TypeError):
        Trainer(TinyNet(0), make_dataset(64), nn.CrossEntropyLoss(), 42, run_dir=tmp_path)


def test_bad_config_fails_in_constructor(tmp_path):
    with pytest.raises(ValueError):
        _trainer(tmp_path, global_batch_size=0)


def test_cluster_mode_requires_token(tmp_path, monkeypatch):
    class Boom:
        def __init__(self, *a, **k):
            pytest.fail("Coordinator must not be constructed without a token")

    monkeypatch.setattr(trainer_mod, "Coordinator", Boom)
    with pytest.raises(ValueError, match="token"):
        _trainer(tmp_path).fit(min_workers=1)
    assert list(tmp_path.iterdir()) == []  # no run dir created before the check


def test_fit_in_child_process_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: object())
    with pytest.raises(RuntimeError, match="__main__"):
        _trainer(tmp_path).fit(local_workers=1)


def test_fit_during_spawn_bootstrap_raises(tmp_path, monkeypatch):
    class Booting:
        _inheriting = True

    monkeypatch.setattr(multiprocessing, "parent_process", lambda: None)
    monkeypatch.setattr(multiprocessing, "current_process", lambda: Booting())
    with pytest.raises(RuntimeError, match="if __name__ == '__main__':"):
        _trainer(tmp_path).fit(local_workers=1)
    assert list(tmp_path.iterdir()) == []


def test_run_dirs_unique(tmp_path, monkeypatch):
    class FixedDT:
        @staticmethod
        def now():
            return _dt.datetime(2026, 1, 1, 12, 0, 0)

    monkeypatch.setattr(trainer_mod, "datetime", FixedDT)
    a = _make_run_dir(tmp_path, "ring")
    b = _make_run_dir(tmp_path, "ring")
    assert a != b
    assert b.name == a.name + "-1"
    assert a.is_dir() and b.is_dir()
    assert a.name.endswith("-ring")


def test_resume_without_checkpoint_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        _trainer(tmp_path).fit(local_workers=1, resume=tmp_path)


def test_invalid_local_workers(tmp_path):
    with pytest.raises(ValueError):
        _trainer(tmp_path).fit(local_workers=0)


def test_negative_max_restarts_rejected(tmp_path):
    with pytest.raises(ValueError, match="max_restarts"):
        _trainer(tmp_path).fit(local_workers=1, max_restarts=-1)
    assert list(tmp_path.iterdir()) == []


def test_invalid_local_threads_rejected_before_run_dir(tmp_path):
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="local_threads"):
            _trainer(tmp_path).fit(local_workers=1, local_threads=bad)
    assert list(tmp_path.iterdir()) == []


def test_local_threads_requires_local_workers(tmp_path):
    with pytest.raises(ValueError, match="local_threads"):
        _trainer(tmp_path).fit(token="t", local_threads=2)
    assert list(tmp_path.iterdir()) == []


def test_local_threads_passed_to_every_attempt(tmp_path, monkeypatch):
    from trainmesh.errors import TrainingAborted

    spawned: list = []
    _stub_spawn(monkeypatch, spawned)
    fake = _fake_coordinator(TrainingAborted("x"))

    class SpawningCoordinator(fake):
        def __init__(self, job, **kw):
            super().__init__(job, **kw)
            kw["on_listening"](12345)

    monkeypatch.setattr(trainer_mod, "Coordinator", SpawningCoordinator)
    _trainer(tmp_path).fit(local_workers=3, max_restarts=1, local_threads=2)
    assert [s[3] for s in spawned] == [2, 2]


def _fake_coordinator(fail_with, save_ckpt=False, write_step=True):
    from trainmesh.coordinator.checkpoint import Checkpoint, save_checkpoint

    class FakeCoordinator:
        calls: list = []

        def __init__(self, job, **kw):
            self.kw = kw
            FakeCoordinator.calls.append(kw)

        async def run(self):
            if len(FakeCoordinator.calls) == 1:
                if write_step:
                    with open(self.kw["run_dir"] / "metrics.jsonl", "a") as fh:
                        fh.write(json.dumps({"event": "step", "global_step": 1}) + "\n")
                if save_ckpt:
                    save_checkpoint(self.kw["run_dir"] / "checkpoints",
                                    Checkpoint(global_step=6, model_state={}))
                raise fail_with
            return "trained"

    return FakeCoordinator


def _stub_spawn(monkeypatch, spawned):
    import trainmesh.sim.local as local_mod

    def fake_spawn(n, host, port, token, slowdowns=None, threads_per_worker=None):
        spawned.append((n, token, slowdowns, threads_per_worker))
        return []

    monkeypatch.setattr(local_mod, "spawn_local_workers", fake_spawn)
    monkeypatch.setattr(local_mod, "stop_workers", lambda procs: None)


def test_restart_retries_once_with_fewer_workers_and_resumes(tmp_path, monkeypatch):
    from trainmesh.errors import TrainingAborted

    fake = _fake_coordinator(TrainingAborted("worker 1 lost"), save_ckpt=True)
    monkeypatch.setattr(trainer_mod, "Coordinator", fake)
    result = _trainer(tmp_path).fit(local_workers=3, max_restarts=1, local_slowdowns=[0, 1, 2])
    assert result == "trained"
    assert len(fake.calls) == 2
    first, second = fake.calls
    assert first["resume"] is None
    assert second["resume"].global_step == 6
    assert first["run_dir"] == second["run_dir"]
    assert first["token"] == second["token"]
    assert (first["min_workers"], second["min_workers"]) == (3, 2)
    from trainmesh.monitor.metrics import read_metrics

    events = [e for e in read_metrics(first["run_dir"] / "metrics.jsonl")
              if e["event"] == "restart"]
    assert len(events) == 1
    assert events[0]["restart"] == 1 and events[0]["from_step"] == 6
    assert events[0]["workers"] == 2 and "worker 1 lost" in events[0]["reason"]


def test_restart_without_checkpoint_starts_from_scratch(tmp_path, monkeypatch):
    from trainmesh.errors import WorkerLost

    fake = _fake_coordinator(WorkerLost("local worker 0 exited with code 7"))
    monkeypatch.setattr(trainer_mod, "Coordinator", fake)
    assert _trainer(tmp_path).fit(local_workers=2, max_restarts=1) == "trained"
    assert len(fake.calls) == 2
    assert fake.calls[1]["resume"] is None
    assert fake.calls[0]["run_dir"] == fake.calls[1]["run_dir"]


def test_restart_trims_slowdowns_and_spawns_per_attempt(tmp_path, monkeypatch):
    from trainmesh.errors import TrainingAborted

    spawned: list = []
    _stub_spawn(monkeypatch, spawned)
    fake = _fake_coordinator(TrainingAborted("x"))

    class SpawningCoordinator(fake):
        def __init__(self, job, **kw):
            super().__init__(job, **kw)
            kw["on_listening"](12345)

    monkeypatch.setattr(trainer_mod, "Coordinator", SpawningCoordinator)
    _trainer(tmp_path).fit(local_workers=3, max_restarts=1, local_slowdowns=[0, 1, 2])
    assert [s[0] for s in spawned] == [3, 2]
    assert spawned[1][2] == [0.0, 1.0]
    assert spawned[0][1] == spawned[1][1]


def test_restart_cluster_mode_lowers_min_workers(tmp_path, monkeypatch):
    from trainmesh.errors import TrainingAborted

    fake = _fake_coordinator(TrainingAborted("lost"))
    monkeypatch.setattr(trainer_mod, "Coordinator", fake)
    _trainer(tmp_path).fit(token="t", min_workers=3, max_restarts=1)
    assert [c["min_workers"] for c in fake.calls] == [3, 2]
    assert [c["join_timeout"] for c in fake.calls] == [None, 60.0]


def test_aborted_without_restarts_reraises(tmp_path, monkeypatch):
    from trainmesh.errors import TrainingAborted

    fake = _fake_coordinator(TrainingAborted("boom"))
    monkeypatch.setattr(trainer_mod, "Coordinator", fake)
    with pytest.raises(TrainingAborted, match="boom"):
        _trainer(tmp_path).fit(token="t")
    assert len(fake.calls) == 1


def test_restarts_exhausted_reraises(tmp_path, monkeypatch):
    from trainmesh.errors import TrainingAborted

    self_run_dir = [None]

    class AlwaysFails:
        calls = 0

        def __init__(self, job, **kw):
            AlwaysFails.calls += 1
            self_run_dir[0] = kw["run_dir"]

        async def run(self):
            with open(self_run_dir[0] / "metrics.jsonl", "a") as fh:
                fh.write(json.dumps({"event": "step"}) + "\n")
            raise TrainingAborted("again")

    monkeypatch.setattr(trainer_mod, "Coordinator", AlwaysFails)
    with pytest.raises(TrainingAborted, match="again"):
        _trainer(tmp_path).fit(token="t", min_workers=3, max_restarts=2)
    assert AlwaysFails.calls == 3


def test_value_error_is_not_retried(tmp_path, monkeypatch):
    fake = _fake_coordinator(ValueError("bad plan"))
    monkeypatch.setattr(trainer_mod, "Coordinator", fake)
    with pytest.raises(ValueError, match="bad plan"):
        _trainer(tmp_path).fit(token="t", max_restarts=3)
    assert len(fake.calls) == 1


def test_training_started_helper(tmp_path):
    f = tmp_path / "metrics.jsonl"
    assert trainer_mod._training_started(f, 0) is False  # missing file
    old = json.dumps({"event": "step"}) + "\n"
    f.write_text(old + json.dumps({"event": "run_start"}) + "\n")
    offset = len(old.encode())
    assert trainer_mod._training_started(f, offset) is False  # only run_start after offset
    assert trainer_mod._training_started(f, 0) is True  # step before offset counts at 0
    with open(f, "a") as fh:
        fh.write(json.dumps({"event": "step"}) + "\n")
    assert trainer_mod._training_started(f, offset) is True


def test_failure_before_training_is_not_retried(tmp_path, monkeypatch):
    from trainmesh.errors import TrainingAborted

    fake = _fake_coordinator(TrainingAborted("join timeout"), write_step=False)
    monkeypatch.setattr(trainer_mod, "Coordinator", fake)
    with pytest.raises(TrainingAborted, match="join timeout"):
        _trainer(tmp_path).fit(token="t", min_workers=3, max_restarts=1)
    assert len(fake.calls) == 1
