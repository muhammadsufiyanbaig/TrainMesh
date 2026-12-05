from __future__ import annotations

import inspect
import logging
import sys
import threading
from dataclasses import dataclass
from typing import Any, Callable

import cloudpickle
from torch import nn
from torch.utils.data import Dataset

from trainmesh.config import TrainConfig

log = logging.getLogger("trainmesh.jobspec")

_SKIP_PREFIXES = ("torch", "torchvision", "numpy", "cloudpickle", "trainmesh")


@dataclass
class JobSpec:
    model: nn.Module
    dataset: Any
    loss_fn: Callable
    optimizer_fn: Callable
    config: TrainConfig


def _module_of(obj: Any) -> str | None:
    """Module name of a function/class, or of an instance's type."""
    if inspect.isfunction(obj) or inspect.isclass(obj) or inspect.isbuiltin(obj):
        return getattr(obj, "__module__", None)
    return getattr(type(obj), "__module__", None)


def _should_register(name: str | None) -> bool:
    if not name or name in ("__main__", "builtins"):
        return False
    top = name.split(".")[0]
    if top in sys.stdlib_module_names:
        return False
    if name.startswith(_SKIP_PREFIXES):
        return False
    return name in sys.modules


_DUMPS_LOCK = threading.Lock()  # cloudpickle's by-value registry is process-global


def dumps_job(job: JobSpec) -> bytes:
    with _DUMPS_LOCK:
        return _dumps_job(job)


def _dumps_job(job: JobSpec) -> bytes:
    names: set[str | None] = {type(m).__module__ for m in job.model.modules()}
    names.add(_module_of(job.loss_fn))
    names.add(_module_of(job.dataset))
    names.add(_module_of(job.optimizer_fn))

    registered = []
    try:
        for name in sorted(n for n in names if _should_register(n)):
            if name in cloudpickle.list_registry_pickle_by_value():
                continue  # registered by someone else; not ours to undo
            cloudpickle.register_pickle_by_value(sys.modules[name])
            registered.append(name)
        return cloudpickle.dumps(job)
    finally:
        for name in registered:
            try:
                cloudpickle.unregister_pickle_by_value(sys.modules[name])
            except Exception:  # pragma: no cover - best effort cleanup
                log.warning("could not unregister %s", name)


def loads_job(data: bytes) -> JobSpec:
    return cloudpickle.loads(data)


def build_dataset(obj: Any) -> Dataset:
    if isinstance(obj, Dataset):
        return obj
    if callable(obj):
        ds = obj()
        if hasattr(ds, "__len__") and hasattr(ds, "__getitem__"):
            return ds
        raise TypeError(
            f"dataset factory must return an object with __len__ and __getitem__, "
            f"got {type(ds).__name__}")
    raise TypeError(
        f"dataset must be a torch Dataset or a callable returning one, "
        f"got {type(obj).__name__}")
