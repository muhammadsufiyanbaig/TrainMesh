import json

import pytest

from trainmesh.config import TrainConfig
from trainmesh.coordinator.planner import WorkerInfo, make_plan

KEYS = {
    "generation", "rank", "world_size", "peers", "batch_size", "offset",
    "global_batch", "steps_per_epoch", "start_step", "total_steps", "seed",
    "strategy", "checkpoint_every", "step_timeout", "mode",
}


def _workers(ids):
    return [WorkerInfo(worker_id=i, host=f"10.0.0.{i + 1}", data_port=29501 + i) for i in ids]


def test_make_plan_three_workers():
    cfg = TrainConfig(global_batch_size=256, epochs=2)
    plan = make_plan(_workers([2, 0, 1]), 1000, cfg)
    assert plan.steps_per_epoch == 3
    assert plan.total_steps == 6
    assert plan.batch_sizes == [86, 85, 85]
    assert plan.offsets == [0, 86, 171]
    assert plan.worker_ids == [0, 1, 2]
    assert plan.peers == [["10.0.0.1", 29501], ["10.0.0.2", 29502], ["10.0.0.3", 29503]]
    msg = plan.for_rank(1)
    assert set(msg) == KEYS
    assert msg["batch_size"] == 85
    assert msg["offset"] == 86
    assert msg["rank"] == 1
    assert msg["world_size"] == 3
    json.dumps(msg)
    # returned peers must be a copy
    msg["peers"][0][0] = "evil"
    assert plan.peers[0][0] == "10.0.0.1"
    with pytest.raises((IndexError, ValueError)):
        plan.for_rank(3)


def test_max_steps_caps():
    cfg = TrainConfig(global_batch_size=256, epochs=2, max_steps=4)
    plan = make_plan(_workers([0, 1, 2]), 1000, cfg)
    assert plan.total_steps == 4


def test_mixed_loopback_and_lan_rejected():
    cfg = TrainConfig(global_batch_size=256, epochs=2)
    ws = [WorkerInfo(0, "192.168.1.5", 29501), WorkerInfo(1, "127.0.0.1", 29502)]
    with pytest.raises(ValueError, match="cannot mix loopback and LAN workers") as ei:
        make_plan(ws, 1000, cfg)
    assert "worker(s) 1" in str(ei.value)
    ws = [WorkerInfo(0, "localhost", 1), WorkerInfo(1, "10.0.0.2", 2)]
    with pytest.raises(ValueError, match="cannot mix"):
        make_plan(ws, 1000, cfg)
    ws = [WorkerInfo(0, "::1", 1), WorkerInfo(1, "10.0.0.2", 2)]
    with pytest.raises(ValueError, match="cannot mix"):
        make_plan(ws, 1000, cfg)


def test_all_loopback_and_all_lan_ok():
    cfg = TrainConfig(global_batch_size=256, epochs=2)
    lo = [WorkerInfo(0, "127.0.0.1", 1), WorkerInfo(1, "127.0.0.1", 2)]
    assert make_plan(lo, 1000, cfg).world_size == 2
    lan = [WorkerInfo(0, "192.168.1.5", 1), WorkerInfo(1, "192.168.1.6", 2)]
    assert make_plan(lan, 1000, cfg).world_size == 2
    named = [WorkerInfo(0, "pc-a.lan", 1), WorkerInfo(1, "pc-b.lan", 2)]
    assert make_plan(named, 1000, cfg).world_size == 2


def test_make_plan_errors():
    cfg = TrainConfig(global_batch_size=256, epochs=2)
    with pytest.raises(ValueError, match="worker"):
        make_plan([], 1000, cfg)
    with pytest.raises(ValueError, match="global_batch_size"):
        make_plan(_workers(range(4)), 1000, TrainConfig(global_batch_size=3))
    with pytest.raises(ValueError, match="fewer than"):
        make_plan(_workers([0, 1]), 100, cfg)
    with pytest.raises(ValueError, match="already complete"):
        make_plan(_workers([0, 1]), 1000, cfg, start_step=6)
    with pytest.raises(ValueError):
        make_plan(_workers([0, 1]), 1000, cfg, start_step=-1)


def test_make_plan_weights_split_by_speed():
    cfg = TrainConfig(global_batch_size=32)
    plan = make_plan(_workers([0, 1]), 256, cfg, weights=[3, 1])
    assert plan.batch_sizes == [24, 8]
    assert plan.offsets == [0, 24]
    assert sum(plan.batch_sizes) == 32


def test_make_plan_weights_wrong_length():
    cfg = TrainConfig(global_batch_size=32)
    with pytest.raises(ValueError, match="weights"):
        make_plan(_workers([0, 1]), 256, cfg, weights=[1.0])


def test_make_plan_weights_default_equal():
    cfg = TrainConfig(global_batch_size=32)
    assert make_plan(_workers([0, 1]), 256, cfg).batch_sizes == [16, 16]
