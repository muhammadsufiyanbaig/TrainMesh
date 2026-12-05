from __future__ import annotations

import pickle

import pytest
import torch

from tests.helpers import TinyNet
from trainmesh.coordinator.checkpoint import (
    Checkpoint, bytes_to_state, load_latest_checkpoint, save_checkpoint,
    state_to_bytes,
)


class Evil:
    def __reduce__(self):
        import os
        return (os.system, ("echo pwned",))


def _ckpt(step: int) -> Checkpoint:
    model = TinyNet(step)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    model(torch.randn(4, 8)).sum().backward()
    opt.step()
    return Checkpoint(step, model.state_dict(), opt.state_dict())


def test_save_prunes_and_load_latest(tmp_path):
    saved = {}
    for step in (1, 2, 3):
        saved[step] = _ckpt(step)
        save_checkpoint(tmp_path, saved[step], keep=2)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["ckpt-00000002.pt", "ckpt-00000003.pt"]
    assert not list(tmp_path.glob("*.tmp"))

    loaded = load_latest_checkpoint(tmp_path)
    assert loaded.global_step == 3
    for k, v in saved[3].model_state.items():
        assert torch.equal(loaded.model_state[k], v)
    assert loaded.optimizer_state is not None


def test_save_creates_missing_directory(tmp_path):
    target = tmp_path / "a" / "b"
    path = save_checkpoint(target, _ckpt(7))
    assert path.name == "ckpt-00000007.pt" and path.exists()


def test_load_ignores_tmp_and_other_names(tmp_path):
    save_checkpoint(tmp_path, _ckpt(5))
    (tmp_path / ".ckpt-00000009.pt.tmp").write_bytes(b"junk")
    (tmp_path / "notes.txt").write_text("x")
    assert load_latest_checkpoint(tmp_path).global_step == 5


def test_load_empty_or_missing(tmp_path):
    assert load_latest_checkpoint(tmp_path) is None
    assert load_latest_checkpoint(tmp_path / "nope") is None


def test_state_bytes_roundtrip():
    state = {"a": torch.arange(4), "n": 3}
    out = bytes_to_state(state_to_bytes(state))
    assert torch.equal(out["a"], state["a"]) and out["n"] == 3


@pytest.mark.filterwarnings("ignore:Detected pickle protocol")
def test_bytes_to_state_rejects_arbitrary_pickle():
    with pytest.raises(pickle.UnpicklingError):
        bytes_to_state(pickle.dumps(Evil()))
