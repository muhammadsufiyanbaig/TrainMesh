from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

_NAME_RE = re.compile(r"^ckpt-(\d{8})\.pt$")


def state_to_bytes(obj: Any) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def bytes_to_state(data: bytes) -> Any:
    # weights_only=True rejects arbitrary pickled objects (no code execution).
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


@dataclass
class Checkpoint:
    global_step: int
    model_state: dict
    optimizer_state: dict | None = None


def _list_checkpoints(directory: Path) -> list[tuple[int, Path]]:
    found = []
    for p in Path(directory).iterdir():
        m = _NAME_RE.match(p.name)
        if m:
            found.append((int(m.group(1)), p))
    found.sort()
    return found


def save_checkpoint(directory: Path, ckpt: Checkpoint, keep: int = 2) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / f"ckpt-{ckpt.global_step:08d}.pt"
    tmp = directory / f".ckpt-{ckpt.global_step:08d}.pt.tmp"
    payload = {
        "global_step": ckpt.global_step,
        "model_state": ckpt.model_state,
        "optimizer_state": ckpt.optimizer_state,
    }
    torch.save(payload, tmp)
    os.replace(tmp, final)
    for _, old in _list_checkpoints(directory)[:-keep] if keep > 0 else []:
        try:
            old.unlink()
        except OSError:
            pass
    return final


def load_latest_checkpoint(directory: Path) -> Checkpoint | None:
    directory = Path(directory)
    if not directory.is_dir():
        return None
    found = _list_checkpoints(directory)
    if not found:
        return None
    _, path = found[-1]
    state = bytes_to_state(path.read_bytes())
    return Checkpoint(
        global_step=int(state["global_step"]),
        model_state=state["model_state"],
        optimizer_state=state.get("optimizer_state"),
    )
