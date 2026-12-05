import pytest
import torch

from tests.helpers import TinyNet
from trainmesh.coordinator.param_server import SyncParamServer
from trainmesh.training.gradients import flatten_params, param_count


def _server():
    model = TinyNet(0)
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    return model, SyncParamServer(model, opt)


def test_param_server_sgd():
    model, ps = _server()
    n = param_count(model.parameters())
    p0 = flatten_params(model.parameters())
    g1 = torch.full((n,), 0.5)
    g2 = torch.full((n,), 0.25)
    out = ps.apply([g1, g2])
    assert torch.allclose(out, p0 - 0.75, atol=1e-6)
    assert torch.allclose(out, ps.flat_params(), atol=1e-6)


def test_param_server_bad_size():
    model, ps = _server()
    n = param_count(model.parameters())
    with pytest.raises(ValueError):
        ps.apply([torch.zeros(n - 1)])
    with pytest.raises(ValueError):
        ps.apply([])
