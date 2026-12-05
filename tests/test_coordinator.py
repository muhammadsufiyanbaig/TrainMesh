from __future__ import annotations

import asyncio
import threading

import pytest
import torch

from tests.helpers import TinyNet, make_dataset, make_job, start_thread_workers
from trainmesh.coordinator.checkpoint import load_latest_checkpoint
from trainmesh.coordinator.server import Coordinator
from trainmesh.errors import TrainingAborted
from trainmesh.monitor.metrics import read_metrics
from trainmesh.protocol.auth import local_versions, worker_handshake
from trainmesh.protocol.messages import MsgType
from trainmesh.protocol.transport import open_connection

TOKEN = "test-token"
# A bit wider than the defaults of the spec: Windows CI machines can be slow.
CFG = {"heartbeat_interval": 0.2, "dead_after": 3.0}


def mismatched():
    """Dataset factory: worker 0 sees 256 samples, every other worker 240.

    Uses the thread name (not a counter): cloudpickle copies by-value module
    globals separately into each worker, so a counter would never increment.
    """
    return make_dataset(256 if threading.current_thread().name.endswith("-0") else 240)


def _drive(job, n, tmp_path, *, name="run", resume=None, min_workers=None, extra_start=None,
           per_worker_opts=None):
    """Run a coordinator with ``n`` thread workers. Returns (model, error, codes, run_dir)."""
    run_dir = tmp_path / name
    holder = []

    def on_listening(port):
        holder.append(start_thread_workers(n, port, TOKEN, per_worker_opts=per_worker_opts))
        if extra_start is not None:
            extra_start(port)

    coord = Coordinator(
        job,
        host="127.0.0.1",
        port=0,
        token=TOKEN,
        min_workers=n if min_workers is None else min_workers,
        run_dir=run_dir,
        resume=resume,
        on_listening=on_listening,
    )
    model, error = None, None
    try:
        model = asyncio.run(asyncio.wait_for(coord.run(), 120))
    except Exception as e:  # noqa: BLE001
        error = e
    codes = holder[0].join(60) if holder else []
    if holder:
        assert holder[0].errors == []
    return model, error, codes, run_dir


def run_job(job, n, tmp_path, **kw):
    """Successful run: returns (model, worker_exit_codes, run_dir)."""
    model, error, codes, run_dir = _drive(job, n, tmp_path, **kw)
    if error is not None:
        raise error
    return model, codes, run_dir


def _events(run_dir, kind):
    return [e for e in read_metrics(run_dir / "metrics.jsonl") if e["event"] == kind]


def _params(model):
    return [p.detach().clone() for p in model.parameters()]


def _assert_close(a, b, atol=1e-5):
    for x, y in zip(_params(a), _params(b)):
        assert torch.allclose(x, y, atol=atol)


@pytest.mark.parametrize("strategy", ["ring", "ps"])
def test_two_workers_train(strategy, tmp_path):
    job = make_job(strategy, epochs=2, **CFG)  # 2 epochs * 8 steps = 16
    model, codes, run_dir = run_job(job, 2, tmp_path)

    assert codes == [0, 0]
    init = TinyNet(0)
    assert any(not torch.equal(a, b) for a, b in zip(_params(model), _params(init)))

    events = read_metrics(run_dir / "metrics.jsonl")
    kinds = [e["event"] for e in events]
    assert kinds.count("run_start") == 1
    assert kinds.count("run_end") == 1
    assert kinds.count("worker_joined") == 2
    summaries = _events(run_dir, "step_summary")
    assert [s["global_step"] for s in summaries] == list(range(16))
    assert len(_events(run_dir, "step")) == 32
    start = _events(run_dir, "run_start")[0]
    assert start["strategy"] == strategy and start["world_size"] == 2
    assert start["total_steps"] == 16 and start["global_batch"] == 32

    names = sorted(p.name for p in (run_dir / "checkpoints").iterdir())
    assert names == ["ckpt-00000012.pt", "ckpt-00000016.pt"]


def test_ring_three_matches_one(tmp_path):
    m3, codes3, _ = run_job(make_job("ring", epochs=2, max_steps=8, **CFG), 3, tmp_path, name="n3")
    m1, codes1, _ = run_job(make_job("ring", epochs=2, max_steps=8, **CFG), 1, tmp_path, name="n1")
    assert codes3 == [0, 0, 0] and codes1 == [0]
    _assert_close(m3, m1)


def test_ps_two_matches_one(tmp_path):
    m2, codes2, _ = run_job(make_job("ps", epochs=2, max_steps=8, **CFG), 2, tmp_path, name="n2")
    m1, codes1, _ = run_job(make_job("ps", epochs=2, max_steps=8, **CFG), 1, tmp_path, name="n1")
    assert codes2 == [0, 0] and codes1 == [0]
    _assert_close(m2, m1)


def test_resume_matches_straight_run(tmp_path):
    kw = dict(epochs=2, checkpoint_every=3, **CFG)
    _, codes_a, dir_a = run_job(make_job("ring", max_steps=6, **kw), 1, tmp_path, name="a")
    assert codes_a == [0]
    ckpt = load_latest_checkpoint(dir_a / "checkpoints")
    assert ckpt is not None and ckpt.global_step == 6

    mb, codes_b, dir_b = run_job(
        make_job("ring", max_steps=10, **kw), 1, tmp_path, name="b", resume=ckpt
    )
    mc, codes_c, _ = run_job(make_job("ring", max_steps=10, **kw), 1, tmp_path, name="c")
    assert codes_b == [0] and codes_c == [0]

    summaries = _events(dir_b, "step_summary")
    assert summaries[0]["global_step"] == 6
    assert [s["global_step"] for s in summaries] == [6, 7, 8, 9]
    _assert_close(mb, mc)


# Heartbeats must survive the slow worker's profile and sleeps.
LB_CFG = {"heartbeat_interval": 0.2, "dead_after": 5.0}
SLOW = [{"slowdown": 2.0}, {}]


@pytest.mark.parametrize("strategy", ["ring", "ps"])
def test_straggler_gets_smaller_batch_and_math_unchanged(strategy, tmp_path):
    kw = dict(epochs=2, max_steps=8, **LB_CFG)
    m2, codes, run_dir = run_job(
        make_job(strategy, **kw), 2, tmp_path, name="n2", per_worker_opts=SLOW)
    m1, codes1, _ = run_job(make_job(strategy, **kw), 1, tmp_path, name="n1")
    assert codes == [0, 0] and codes1 == [0]

    start = _events(run_dir, "run_start")[0]
    bs = start["batch_sizes"]
    assert len(bs) == 2 and sum(bs) == 32
    # Thread index != worker_id, so find the slow worker by its measured throughput.
    lb = sorted(_events(run_dir, "load_balance"), key=lambda e: e["worker_id"])
    assert [e["batch_size"] for e in lb] == bs  # rank order == worker_id order
    assert all(e["throughput"] > 0 for e in lb)
    slow, fast = sorted(lb, key=lambda e: e["throughput"])
    assert slow["batch_size"] < fast["batch_size"]
    _assert_close(m2, m1)


def test_load_balance_off_splits_equally(tmp_path):
    job = make_job("ring", epochs=2, max_steps=4, load_balance=False, **LB_CFG)
    _, codes, run_dir = run_job(job, 2, tmp_path, per_worker_opts=SLOW)
    assert codes == [0, 0]
    assert _events(run_dir, "run_start")[0]["batch_sizes"] == [16, 16]
    assert all(e["throughput"] is None for e in _events(run_dir, "load_balance"))


def test_dataset_length_mismatch_aborts(tmp_path):
    job = make_job("ring", dataset=mismatched, **CFG)
    _, error, codes, _ = _drive(job, 2, tmp_path)
    assert isinstance(error, ValueError)
    assert "dataset length mismatch" in str(error)
    assert codes == [1, 1]


def test_global_batch_smaller_than_workers_fails(tmp_path):
    job = make_job("ring", global_batch_size=2, **CFG)
    _, error, codes, _ = _drive(job, 3, tmp_path)
    assert isinstance(error, ValueError)
    assert "global_batch_size" in str(error)
    assert codes == [1, 1, 1]


def _fake_worker(port: int, errors: list) -> None:
    """Handshakes, heartbeats, answers READY, then drops the connection on PLAN."""
    hello = {
        "versions": local_versions(),
        "hostname": "fake-worker",
        "data_port": 0,
        "device": "cpu",
        "cpu_count": 1,
    }

    async def heartbeats(conn):
        while True:
            await asyncio.sleep(0.2)
            await conn.send(MsgType.HEARTBEAT, {"gen": 0, "step": 0})

    async def main():
        conn = await open_connection("127.0.0.1", port, timeout=10)
        await worker_handshake(conn, TOKEN, hello)
        hb = asyncio.ensure_future(heartbeats(conn))
        try:
            frame = await conn.recv(timeout=30)
            assert frame.type == MsgType.JOB_SPEC
            await conn.send(MsgType.READY, {"dataset_len": 256})
            while True:
                frame = await conn.recv(timeout=30)
                if frame.type == MsgType.PLAN:
                    break
        finally:
            hb.cancel()
            await asyncio.gather(hb, return_exceptions=True)
            await conn.close()

    try:
        asyncio.run(main())
    except BaseException as e:  # noqa: BLE001
        errors.append(e)


def test_worker_disconnect_aborts(tmp_path):
    fake_errors: list = []
    fakes: list[threading.Thread] = []

    def start_fake(port):
        t = threading.Thread(
            target=_fake_worker, args=(port, fake_errors), name="fake-worker", daemon=True
        )
        fakes.append(t)
        t.start()

    job = make_job("ps", epochs=2, **CFG)
    _, error, codes, _ = _drive(job, 1, tmp_path, min_workers=2, extra_start=start_fake)
    for t in fakes:
        t.join(30)
        assert not t.is_alive()

    assert fake_errors == []
    assert isinstance(error, TrainingAborted)
    assert "disconnected" in error.reason
    assert codes == [1]
