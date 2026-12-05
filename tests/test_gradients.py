import warnings

import pytest
import torch
from torch import nn

from trainmesh.training.gradients import (
    assign_flat_grads,
    assign_flat_params,
    bytes_to_tensor,
    flatten_grads,
    flatten_params,
    param_count,
    tensor_to_bytes,
)


def _params():
    return [nn.Parameter(torch.randn(3, 4)), nn.Parameter(torch.randn(4))]


def test_param_count():
    assert param_count(_params()) == 16


def test_flatten_assign_grads_round_trip():
    params = _params()
    flat = torch.arange(16, dtype=torch.float32)
    assign_flat_grads(params, flat)
    assert torch.equal(params[0].grad, flat[:12].reshape(3, 4))
    assert torch.equal(params[1].grad, flat[12:])
    out = flatten_grads(params)
    assert out.dtype == torch.float32 and out.is_contiguous()
    assert torch.equal(out, flat)
    # second assign copies in place into the existing grad
    g0 = params[0].grad
    assign_flat_grads(params, flat + 1)
    assert params[0].grad is g0
    assert torch.equal(flatten_grads(params), flat + 1)


def test_none_grad_gives_zeros():
    params = _params()
    params[0].grad = torch.ones(3, 4)
    out = flatten_grads(params)
    assert torch.equal(out[:12], torch.ones(12))
    assert torch.equal(out[12:], torch.zeros(4))


def test_flatten_assign_params_round_trip():
    params = _params()
    flat = flatten_params(params)
    assert not flat.requires_grad
    assert flat.shape == (16,)
    new = torch.arange(16, dtype=torch.float32)
    assign_flat_params(params, new)
    assert torch.equal(flatten_params(params), new)
    assert torch.equal(params[1].detach(), new[12:])


def test_size_mismatch_raises():
    params = _params()
    with pytest.raises(ValueError):
        assign_flat_grads(params, torch.zeros(15))
    with pytest.raises(ValueError):
        assign_flat_params(params, torch.zeros(17))


def test_bytes_round_trip_and_writable():
    torch.manual_seed(0)
    t = torch.randn(10)
    data = tensor_to_bytes(t)
    assert isinstance(data, bytes) and len(data) == 40
    back = bytes_to_tensor(data)
    assert torch.equal(back, t)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        back.add_(1)
    assert torch.allclose(back, t + 1)
    assert bytes_to_tensor(b"").numel() == 0
    with pytest.raises(ValueError):
        bytes_to_tensor(b"abc")


def _grad(model, loss_fn, x, y):
    model.zero_grad()
    loss_fn(model(x), y).backward()
    return flatten_grads(model.parameters())


@pytest.mark.parametrize("b", [[8, 8, 8, 8], [10, 9, 7, 6]])
def test_weighted_sum_equals_full_batch_gradient(b):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 3))
    x = torch.randn(32, 8)
    y = torch.randint(0, 3, (32,))
    loss_fn = nn.CrossEntropyLoss()
    g_full = _grad(model, loss_fn, x, y)

    grads = []
    start = 0
    for n in b:
        grads.append(_grad(model, loss_fn, x[start:start + n], y[start:start + n]))
        start += n
    assert start == 32
    weighted = sum((n / 32) * g for n, g in zip(b, grads))
    assert torch.allclose(weighted, g_full, atol=1e-6)

    if b == [10, 9, 7, 6]:
        plain_mean = sum(grads) / len(grads)
        assert not torch.allclose(plain_mean, g_full, atol=1e-6)
