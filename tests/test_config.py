import pytest

import trainmesh
from trainmesh import TrainConfig


def test_defaults_are_valid():
    TrainConfig().validate()


def test_version():
    assert trainmesh.__version__ == "0.1.0"


@pytest.mark.parametrize("kwargs, exc, match", [
    (dict(epochs=0), ValueError, "epochs"),
    (dict(global_batch_size=0), ValueError, "global_batch_size"),
    (dict(strategy="tree"), ValueError, "strategy"),
    (dict(mode="turbo"), ValueError, "mode"),
    (dict(mode="async", strategy="ring"), ValueError, "async mode requires strategy='ps'"),
    (dict(max_staleness=-1), ValueError, "max_staleness"),
    (dict(compression="topk", strategy="ring"), ValueError, "topk compression requires strategy='ps'"),
    (dict(compression="topk", strategy="ps"), NotImplementedError, "C1"),
    (dict(compression="fp16"), NotImplementedError, "S4"),
    (dict(compression="zip"), ValueError, "compression"),
    (dict(checkpoint_every=0), ValueError, "checkpoint_every"),
    (dict(max_steps=0), ValueError, "max_steps"),
    (dict(step_timeout=0), ValueError, "step_timeout"),
    (dict(heartbeat_interval=1.0, dead_after=1.0), ValueError, "dead_after"),
])
def test_invalid(kwargs, exc, match):
    with pytest.raises(exc, match=match):
        TrainConfig(**kwargs).validate()


def test_async_ps_is_valid():
    cfg = TrainConfig(mode="async", strategy="ps")
    cfg.validate()
    assert cfg.max_staleness == 4
    TrainConfig(mode="async", strategy="ps", max_staleness=0).validate()


def test_to_dict():
    assert TrainConfig(epochs=2).to_dict()["epochs"] == 2


def test_load_balance_defaults_and_profile_steps_validation():
    cfg = TrainConfig()
    assert cfg.load_balance is True and cfg.profile_steps == 10
    with pytest.raises(ValueError, match="profile_steps"):
        TrainConfig(profile_steps=0).validate()
