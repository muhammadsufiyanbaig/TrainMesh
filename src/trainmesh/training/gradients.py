"""Flatten/assign gradients and params; tensor <-> raw fp32 bytes."""
from __future__ import annotations

from typing import Iterable

import numpy as np
import torch


def param_count(params: Iterable[torch.nn.Parameter]) -> int:
    return sum(p.numel() for p in list(params))


def flatten_grads(params: Iterable[torch.nn.Parameter]) -> torch.Tensor:
    parts = []
    for p in list(params):
        if p.grad is None:
            parts.append(torch.zeros(p.numel(), dtype=torch.float32))
        else:
            parts.append(p.grad.detach().reshape(-1).to(device="cpu", dtype=torch.float32))
    if not parts:
        return torch.empty(0, dtype=torch.float32)
    return torch.cat(parts).contiguous()


def flatten_params(params: Iterable[torch.nn.Parameter]) -> torch.Tensor:
    parts = [
        p.detach().reshape(-1).to(device="cpu", dtype=torch.float32) for p in list(params)
    ]
    if not parts:
        return torch.empty(0, dtype=torch.float32)
    return torch.cat(parts).contiguous()


def _check_size(plist, flat: torch.Tensor) -> None:
    n = sum(p.numel() for p in plist)
    if flat.numel() != n:
        raise ValueError(f"flat tensor has {flat.numel()} elements, params need {n}")


def assign_flat_grads(params: Iterable[torch.nn.Parameter], flat: torch.Tensor) -> None:
    plist = list(params)
    _check_size(plist, flat)
    flat = flat.detach().reshape(-1)
    pos = 0
    for p in plist:
        n = p.numel()
        chunk = flat[pos:pos + n].reshape(p.shape).to(device=p.device, dtype=p.dtype)
        pos += n
        if p.grad is None:
            p.grad = chunk.clone()
        else:
            p.grad.copy_(chunk)


def assign_flat_params(params: Iterable[torch.nn.Parameter], flat: torch.Tensor) -> None:
    plist = list(params)
    _check_size(plist, flat)
    flat = flat.detach().reshape(-1)
    pos = 0
    with torch.no_grad():
        for p in plist:
            n = p.numel()
            p.copy_(flat[pos:pos + n].reshape(p.shape))
            pos += n


def tensor_to_bytes(t: torch.Tensor) -> bytes:
    return t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes()


def bytes_to_tensor(data: "bytes | bytearray | memoryview") -> torch.Tensor:
    if len(data) % 4 != 0:
        raise ValueError(f"byte length {len(data)} is not a multiple of 4")
    if len(data) == 0:
        return torch.empty(0, dtype=torch.float32)
    return torch.from_numpy(np.frombuffer(data, dtype=np.float32).copy())
