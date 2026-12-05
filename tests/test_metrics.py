from __future__ import annotations

import threading

from trainmesh.monitor.metrics import MetricsLogger, read_metrics


def test_log_and_read(tmp_path):
    path = tmp_path / "sub" / "metrics.jsonl"
    with MetricsLogger(path) as m:
        m.log("step", step=1, loss=0.5)
        m.log("step", step=2, loss=0.4)
        m.log("done", total=2)
    rows = read_metrics(path)
    assert len(rows) == 3
    assert all("ts" in r and "event" in r for r in rows)
    assert rows[0]["step"] == 1 and rows[1]["loss"] == 0.4
    assert rows[2]["event"] == "done" and rows[2]["total"] == 2


def test_concurrent_logging(tmp_path):
    path = tmp_path / "m.jsonl"
    logger = MetricsLogger(path)

    def work(t):
        for i in range(100):
            logger.log("tick", thread=t, i=i)

    threads = [threading.Thread(target=work, args=(t,)) for t in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    logger.close()
    assert len(read_metrics(path)) == 400


def test_read_skips_blank_lines(tmp_path):
    path = tmp_path / "m.jsonl"
    path.write_text('{"event": "a"}\n\n   \n{"event": "b"}\n', encoding="utf-8")
    assert [r["event"] for r in read_metrics(path)] == ["a", "b"]
