from __future__ import annotations

import pytest

from trainmesh import cli
from trainmesh.cli import main, parse_address


def test_parse_address_with_port():
    assert parse_address("10.0.0.5:29500") == ("10.0.0.5", 29500)


def test_parse_address_default_port():
    assert parse_address("10.0.0.5") == ("10.0.0.5", 29500)


@pytest.mark.parametrize("bad", ["host:abc", "host:0", "host:65536", ":29500", ""])
def test_parse_address_invalid(bad):
    with pytest.raises(ValueError):
        parse_address(bad)


def test_bad_address_through_main_exits_2(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["join", "host:abc", "--token", "t"])
    assert exc.value.code == 2


def test_no_subcommand_returns_2(capsys):
    assert main([]) == 2


def test_version_output(capsys):
    assert main(["version"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("trainmesh 0.1.0")
    assert "torch" in out and "python" in out


def test_join_requires_token(monkeypatch, capsys):
    monkeypatch.delenv("TRAINMESH_TOKEN", raising=False)
    called = []
    monkeypatch.setattr("trainmesh.cli.run_worker", lambda opts: called.append(opts) or 0)
    assert main(["join", "1.2.3.4"]) == 2
    assert "token required" in capsys.readouterr().err
    assert called == []


def _recorder(monkeypatch, results=None):
    seen = []
    results = list(results or [0])

    def fake(opts):
        seen.append(opts)
        r = results.pop(0) if results else 0
        if isinstance(r, BaseException):
            raise r
        return r

    monkeypatch.setattr("trainmesh.cli.run_worker", fake)
    return seen


def test_join_builds_options(monkeypatch):
    monkeypatch.delenv("TRAINMESH_TOKEN", raising=False)
    seen = _recorder(monkeypatch)
    assert main(["join", "1.2.3.4:4000", "--token", "t", "--data-port", "5000"]) == 0
    assert len(seen) == 1
    o = seen[0]
    assert (o.host, o.port, o.token, o.data_port) == ("1.2.3.4", 4000, "t", 5000)


def test_join_returns_worker_exit_code(monkeypatch):
    seen = _recorder(monkeypatch, [1])
    assert main(["join", "1.2.3.4", "--token", "t"]) == 1
    assert seen[0].port == 29500


def test_join_token_from_env(monkeypatch):
    monkeypatch.setenv("TRAINMESH_TOKEN", "abc")
    seen = _recorder(monkeypatch)
    assert main(["join", "1.2.3.4"]) == 0
    assert seen[0].token == "abc"


def test_persist_loops_until_interrupt(monkeypatch):
    seen = _recorder(monkeypatch, [0, 0, KeyboardInterrupt()])
    monkeypatch.setattr("trainmesh.cli.time.sleep", lambda s: None)
    assert main(["join", "1.2.3.4", "--token", "t", "--persist"]) == 0
    assert len(seen) == 3


def test_join_slowdown_reaches_options(monkeypatch):
    monkeypatch.delenv("TRAINMESH_TOKEN", raising=False)
    seen = _recorder(monkeypatch)
    assert main(["join", "1.2.3.4", "--token", "t", "--slowdown", "0.5"]) == 0
    assert seen[0].slowdown == 0.5


def test_join_slowdown_defaults_to_zero(monkeypatch):
    seen = _recorder(monkeypatch)
    assert main(["join", "1.2.3.4", "--token", "t"]) == 0
    assert seen[0].slowdown == 0.0


def test_join_negative_slowdown_rejected(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["join", "1.2.3.4", "--token", "t", "--slowdown", "-1"])
    assert exc.value.code == 2
