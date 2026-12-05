from __future__ import annotations

import threading

import pytest
import torch
from torch import nn

from trainmesh.config import TrainConfig
from trainmesh.coordinator.planner import WorkerInfo, make_plan
from trainmesh.training.gradients import flatten_params
from trainmesh.training.sampler import offsets, split_batch
from trainmesh.worker.loop import StepContext, checkpoint_due, run_steps

from tests.fakes import LocalComm, LocalCommGroup
from tests.helpers import TinyNet, make_dataset

G = 32


def _plans(n, **cfg):
    workers = [WorkerInfo(i, "127.0.0.1", 30000 + i) for i in range(n)]
    config = TrainConfig(global_batch_size=G, strategy="ring", **cfg)
    plan = make_plan(workers, 256, config)
    return [plan.for_rank(r) for r in range(n)]


def _ctx(plan, dataset=None):
    model = TinyNet(0)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    return StepContext(
        model=model,
        optimizer=opt,
        loss_fn=nn.CrossEntropyLoss(),
        dataset=dataset if dataset is not None else make_dataset(256),
        plan=plan,
        device=torch.device("cpu"),
    )


def _run_group(plans, dataset=None):
    n = len(plans)
    group = LocalCommGroup(n)
    comms = [group.comm(r) for r in range(n)]
    ctxs = [_ctx(p, dataset) for p in plans]
    errors: list[BaseException] = []

    def work(r):
        try:
            run_steps(ctxs[r], comms[r])
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
            group.barrier.abort()

    threads = [threading.Thread(target=work, args=(r,)) for r in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    if errors:
        raise errors[0]
    assert not any(t.is_alive() for t in threads)
    return ctxs, comms


def test_four_workers_match_one_worker():
    (c1,), _ = _run_group(_plans(1, max_steps=6))
    ctxs, _ = _run_group(_plans(4, max_steps=6))
    ref = flatten_params(c1.model.parameters())
    for c in ctxs:
        assert torch.allclose(flatten_params(c.model.parameters()), ref, atol=1e-5)


def test_uneven_batches_match_one_worker():
    (c1,), _ = _run_group(_plans(1, max_steps=6))
    plans = _plans(4, max_steps=6)
    sizes = split_batch(G, [4, 3, 2, 1])
    offs = offsets(sizes)
    for r, p in enumerate(plans):
        p["batch_size"] = sizes[r]
        p["offset"] = offs[r]
    ctxs, _ = _run_group(plans)
    ref = flatten_params(c1.model.parameters())
    for c in ctxs:
        assert torch.allclose(flatten_params(c.model.parameters()), ref, atol=1e-5)


def test_rank0_checkpoints():
    plans = _plans(2, checkpoint_every=2, max_steps=5)
    _, comms = _run_group(plans)
    assert [(s, f) for s, _, f in comms[0].checkpoints] == [(2, False), (4, False), (5, True)]
    assert comms[1].checkpoints == []


def test_checkpoint_due_epoch_end():
    assert checkpoint_due(8, 50, 100, steps_per_epoch=8) is True
    assert checkpoint_due(7, 50, 100, 8) is False
    # old 3-arg behaviour is unchanged
    assert checkpoint_due(50, 50, 100) is True
    assert checkpoint_due(100, 50, 100) is True
    assert checkpoint_due(8, 50, 100) is False


def test_rank0_checkpoints_at_epoch_end():
    # 256 samples / G=32 -> 8 steps per epoch; epochs=2 -> 16, capped at max_steps=11,
    # so checkpoints are 5, 8 (epoch end), 10 and 11 (final).
    plans = _plans(2, checkpoint_every=5, max_steps=11, epochs=2)
    _, comms = _run_group(plans)
    assert [(s, f) for s, _, f in comms[0].checkpoints] == [
        (5, False), (8, False), (10, False), (11, True)
    ]


def test_reports_every_step():
    plan = _plans(1, max_steps=6)[0]
    plan["start_step"] = 3
    ctx = _ctx(plan)
    comm = LocalComm(LocalCommGroup(1), 0)
    run_steps(ctx, comm)
    assert [r["global_step"] for r in comm.reports] == [3, 4, 5]
    for r in comm.reports:
        assert set(r) == {"global_step", "loss", "batch_size", "compute_ms", "comm_ms", "step_ms"}


def test_bad_dataset_item():
    class Bad(torch.utils.data.Dataset):
        def __len__(self):
            return 256

        def __getitem__(self, i):
            return torch.zeros(8)

    plan = _plans(1, max_steps=2)[0]
    ctx = _ctx(plan, dataset=Bad())
    comm = LocalComm(LocalCommGroup(1), 0)
    with pytest.raises(TypeError, match=r"\(input, target\)"):
        run_steps(ctx, comm)


def test_unknown_strategy_raises():
    plan = _plans(1, max_steps=2)[0]
    plan["strategy"] = "nope"
    with pytest.raises(ValueError):
        run_steps(_ctx(plan), LocalComm(LocalCommGroup(1), 0))


def test_straggler_delay_zero_factor():
    from trainmesh.worker.loop import StragglerDelay

    d = StragglerDelay(0.0)
    assert d.delay_for(0.5) == 0.0
    assert d.delay_for(0.5) == 0.0


def test_straggler_delay_first_call_not_delayed():
    from trainmesh.worker.loop import StragglerDelay

    assert StragglerDelay(10.0).delay_for(5.0) == 0.0  # cold start is skipped


def test_straggler_delay_ignores_spike():
    from trainmesh.worker.loop import StragglerDelay

    d = StragglerDelay(100.0)
    for _ in range(5):
        d.delay_for(0.001)
    assert d.delay_for(1.0) == pytest.approx(100.0 * 0.001, rel=1e-6)


def test_straggler_delay_steady():
    from trainmesh.worker.loop import StragglerDelay

    d = StragglerDelay(50.0)
    d.delay_for(0.002)
    assert d.delay_for(0.002) == pytest.approx(50.0 * 0.002, rel=1e-6)
    assert d.delay_for(0.002) == pytest.approx(50.0 * 0.002, rel=1e-6)
