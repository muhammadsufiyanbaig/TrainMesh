from __future__ import annotations

from pathlib import Path


class TrainMeshError(Exception):
    """Base class for all TrainMesh errors."""


class ProtocolError(TrainMeshError):
    """Malformed or unexpected data on the wire."""


class ConnectionClosed(TrainMeshError, ConnectionError):
    """The peer closed the connection."""


class HandshakeError(TrainMeshError):
    """Authentication or version handshake failed."""


class Aborted(TrainMeshError):
    """The current operation was aborted."""


class TrainingAborted(TrainMeshError):
    """Training stopped before completion."""

    def __init__(self, reason: str, last_checkpoint: Path | None = None):
        super().__init__(reason)
        self.reason = reason
        self.last_checkpoint = last_checkpoint


class WorkerLost(TrainingAborted):
    """A local worker process exited with a non-zero code before training finished."""
