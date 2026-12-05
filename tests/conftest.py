import pytest


@pytest.fixture(autouse=True)
def _no_net_emulation(monkeypatch):
    """A shell-level TRAINMESH_NET_* setting must not throttle the whole suite."""
    monkeypatch.delenv("TRAINMESH_NET_MBPS", raising=False)
    monkeypatch.delenv("TRAINMESH_NET_LATENCY_MS", raising=False)
