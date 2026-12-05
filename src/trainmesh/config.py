from __future__ import annotations

import dataclasses
from dataclasses import dataclass


@dataclass
class TrainConfig:
    epochs: int = 1
    global_batch_size: int = 256
    mode: str = "sync"
    strategy: str = "ring"
    compression: str | None = None
    checkpoint_every: int = 50
    seed: int = 0
    max_steps: int | None = None
    device: str = "cpu"
    heartbeat_interval: float = 1.0
    dead_after: float = 5.0
    step_timeout: float = 60.0
    ready_timeout: float = 600.0
    load_balance: bool = True
    profile_steps: int = 10
    max_staleness: int = 4

    def validate(self) -> None:
        positive = ["epochs", "global_batch_size", "checkpoint_every",
                    "heartbeat_interval", "dead_after", "step_timeout", "ready_timeout"]
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)!r}")
        if isinstance(self.profile_steps, bool) or not isinstance(self.profile_steps, int)                 or self.profile_steps < 1:
            raise ValueError(f"profile_steps must be an int >= 1, got {self.profile_steps!r}")
        if self.max_steps is not None and self.max_steps <= 0:
            raise ValueError(f"max_steps must be > 0 when set, got {self.max_steps!r}")
        if self.dead_after <= self.heartbeat_interval:
            raise ValueError(
                f"dead_after ({self.dead_after}) must be greater than "
                f"heartbeat_interval ({self.heartbeat_interval})"
            )
        if self.strategy not in ("ring", "ps"):
            raise ValueError(f"strategy must be 'ring' or 'ps', got {self.strategy!r}")
        if self.mode not in ("sync", "async"):
            raise ValueError(f"mode must be 'sync' or 'async', got {self.mode!r}")
        if isinstance(self.max_staleness, bool) or not isinstance(self.max_staleness, int) \
                or self.max_staleness < 0:
            raise ValueError(f"max_staleness must be an int >= 0, got {self.max_staleness!r}")
        if self.mode == "async" and self.strategy != "ps":
            raise ValueError("async mode requires strategy='ps'")
        if self.compression is None:
            return
        if self.compression == "topk":
            if self.strategy != "ps":
                raise ValueError("topk compression requires strategy='ps'")
            raise NotImplementedError(
                "topk compression is planned (Could tier C1) and not implemented yet")
        if self.compression == "fp16":
            raise NotImplementedError(
                "fp16 compression is planned (Should tier S4) and not implemented yet")
        raise ValueError(
            f"compression must be None, 'fp16' or 'topk', got {self.compression!r}")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)
