from __future__ import annotations

import pytest
import torch
from torch import nn

from tests.helpers import TinyNet, make_dataset
from trainmesh.worker.profile import profile_throughput


def _profile(**kw):
    return profile_throughput(
        TinyNet(0), nn.CrossEntropyLoss(), make_dataset(64), torch.device("cpu"), steps=5, **kw
    )


def test_throughput_positive():
    assert _profile() > 0


def test_slowdown_lowers_throughput():
    tp_fast = _profile(slowdown=0.0)
    tp_slow = _profile(slowdown=1.0)
    assert tp_slow < tp_fast


def test_does_not_modify_model_or_rng():
    model = TinyNet(0)
    before = [p.detach().clone() for p in model.parameters()]
    state = torch.get_rng_state()
    profile_throughput(model, nn.CrossEntropyLoss(), make_dataset(64), torch.device("cpu"), steps=3)
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert all(p.grad is None for p in model.parameters())
    assert torch.equal(state, torch.get_rng_state())


def test_small_dataset_uses_whole_dataset():
    tp = profile_throughput(
        TinyNet(0), nn.CrossEntropyLoss(), make_dataset(5), torch.device("cpu"), steps=2
    )
    assert tp > 0


def test_bad_steps():
    with pytest.raises(ValueError):
        profile_throughput(
            TinyNet(0), nn.CrossEntropyLoss(), make_dataset(8), torch.device("cpu"), steps=0
        )
