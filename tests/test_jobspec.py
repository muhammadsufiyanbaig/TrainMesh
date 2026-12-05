from __future__ import annotations

import os
import subprocess
import sys

import cloudpickle
import pytest
from torch.utils.data import TensorDataset

from tests.helpers import make_dataset, make_job
from trainmesh.training.jobspec import build_dataset, dumps_job, loads_job


def test_roundtrip_in_fresh_interpreter(tmp_path):
    data = dumps_job(make_job())
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    code = (
        "import sys; from trainmesh.training.jobspec import loads_job; "
        "j = loads_job(sys.stdin.buffer.read()); "
        "print(type(j.model).__name__, len(j.dataset))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        input=data, cwd=tmp_path, env=env, capture_output=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert proc.stdout.decode().strip() == "TinyNet 256"


def test_roundtrip_in_process():
    job = loads_job(dumps_job(make_job(strategy="ps")))
    assert job.config.strategy == "ps"
    assert job.config.checkpoint_every == 4
    assert len(job.dataset) == 256


def test_config_overrides_replace_defaults():
    job = make_job(global_batch_size=64, checkpoint_every=10)
    assert job.config.global_batch_size == 64
    assert job.config.checkpoint_every == 10


def test_registration_undone():
    dumps_job(make_job())
    assert "tests.helpers" not in cloudpickle.list_registry_pickle_by_value()


def test_build_dataset():
    ds = make_dataset(10)
    assert build_dataset(ds) is ds
    built = build_dataset(lambda: make_dataset(5))
    assert isinstance(built, TensorDataset) and len(built) == 5
    with pytest.raises(TypeError):
        build_dataset(42)
    with pytest.raises(TypeError):
        build_dataset(lambda: 42)
