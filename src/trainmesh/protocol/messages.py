from __future__ import annotations

from enum import IntEnum

MAGIC = b"TM"
PROTOCOL_VERSION = 1

MAX_HEADER_BYTES = 1 << 20
MAX_PAYLOAD_BYTES = 4 << 30

DEFAULT_CONTROL_PORT = 29500
DEFAULT_DATA_PORT = 29501


class MsgType(IntEnum):
    HELLO = 1
    CHALLENGE = 2
    AUTH = 3
    WELCOME = 4
    JOB_SPEC = 5
    READY = 6
    PLAN = 7
    PARAMS = 8
    HEARTBEAT = 9
    METRICS = 10
    GRAD_PUSH = 11
    RING_CHUNK = 12
    COMM_FAILURE = 13
    # 14 is reserved (former CKPT_REQ); do not define it.
    CKPT_STATE = 15
    ABORT = 16
    DONE = 17
    ERROR = 18
    PEER_HELLO = 19
