"""Command line interface: ``trainmesh join`` and ``trainmesh version``."""

from __future__ import annotations

import argparse
import logging
import os
import platform
import sys
import time

from trainmesh._version import __version__
from trainmesh.protocol.messages import DEFAULT_CONTROL_PORT, DEFAULT_DATA_PORT
from trainmesh.worker.agent import WorkerOptions, run_worker


def parse_address(text: str) -> tuple[str, int]:
    """Parse ``host[:port]``. Port defaults to the control port. IPv6 unsupported."""
    host, sep, port_text = text.rpartition(":")
    if not sep:
        host, port = text, DEFAULT_CONTROL_PORT
    else:
        if not port_text.isdigit():
            raise ValueError(f"invalid port in address {text!r}: {port_text!r}")
        port = int(port_text)
    if not host:
        raise ValueError(f"missing host in address {text!r}")
    if not 1 <= port <= 65535:
        raise ValueError(f"port out of range (1-65535) in address {text!r}")
    return host, port


def _address_arg(text: str) -> tuple[str, int]:
    try:
        return parse_address(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _nonneg_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid float: {text!r}") from None
    if not value >= 0 or value == float("inf"):
        raise argparse.ArgumentTypeError(f"must be a finite number >= 0, got {text!r}")
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trainmesh", description="TrainMesh worker CLI")
    sub = parser.add_subparsers(dest="command")

    join = sub.add_parser("join", help="join a coordinator as a worker")
    join.add_argument("address", type=_address_arg, help="coordinator HOST[:PORT]")
    join.add_argument("--token", default=None, help="shared token (or env TRAINMESH_TOKEN)")
    join.add_argument("--data-port", type=int, default=DEFAULT_DATA_PORT)
    join.add_argument("--data-host", default="0.0.0.0")
    join.add_argument("--device", default="cpu")
    join.add_argument("--connect-timeout", type=float, default=30.0)
    join.add_argument("--slowdown", type=_nonneg_float, default=0.0,
                      help="testing only: slow this worker by this factor (>= 0)")
    join.add_argument("--persist", action="store_true", help="rejoin after each job")

    sub.add_parser("version", help="print version info")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "version":
        import torch

        print(f"trainmesh {__version__} (torch {torch.__version__}, python {platform.python_version()})")
        return 0

    if args.command != "join":
        parser.print_help()
        return 2

    token = args.token or os.environ.get("TRAINMESH_TOKEN")
    if not token:
        print("error: token required (--token or TRAINMESH_TOKEN)", file=sys.stderr)
        return 2

    logging.basicConfig(level=logging.INFO, format="[trainmesh worker] %(message)s")
    host, port = args.address
    opts = WorkerOptions(
        host=host,
        port=port,
        token=token,
        data_host=args.data_host,
        data_port=args.data_port,
        device=args.device,
        connect_timeout=args.connect_timeout,
        slowdown=args.slowdown,
    )

    if not args.persist:
        return run_worker(opts)

    try:
        while True:
            run_worker(opts)
            time.sleep(2)
    except KeyboardInterrupt:
        return 0
