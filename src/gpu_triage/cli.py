"""CLI entry point for gpu-triage."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from gpu_triage import __version__
from gpu_triage.engine import build_report
from gpu_triage.errors import ParseError
from gpu_triage.report import render_human, render_json


def _read(path: str) -> str:
    file_path = Path(path)
    try:
        return file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ParseError(f"cannot read {path}: {exc}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-triage",
        description=(
            "Triage an NVIDIA GPU node from nvidia-smi query and topology dumps. "
            "Classifies thermal slowdown, HBM ECC/RMA, and PIX rail alignment."
        ),
    )
    parser.add_argument("--version", action="version", version=f"gpu-triage {__version__}")

    sub = parser.add_subparsers(dest="command")

    triage = sub.add_parser("triage", help="Run Module 01 node triage")
    triage.add_argument("--node", required=True, help="Slurm NodeName, e.g. gpu-h100-r04u12")
    triage.add_argument(
        "--query",
        required=True,
        help="Path to `nvidia-smi -q -d TEMPERATURE,POWER,ECC` text dump",
    )
    triage.add_argument(
        "--topo",
        required=True,
        help="Path to `nvidia-smi topo -m` text dump",
    )
    triage.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of the bridge-call report",
    )

    # Allow `gpu-triage --node ...` without the subcommand for on-call speed.
    parser.add_argument("--node", help=argparse.SUPPRESS)
    parser.add_argument("--query", help=argparse.SUPPRESS)
    parser.add_argument("--topo", help=argparse.SUPPRESS)
    parser.add_argument("--json", action="store_true", help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    node = getattr(args, "node", None)
    query = getattr(args, "query", None)
    topo = getattr(args, "topo", None)
    as_json = bool(getattr(args, "json", False))

    if args.command not in {None, "triage"}:
        parser.print_help()
        return 2

    if not (node and query and topo):
        if args.command is None and not any([node, query, topo]):
            parser.print_help()
            return 2
        parser.error("triage requires --node, --query, and --topo")

    try:
        report = build_report(node, _read(query), _read(topo))
    except ParseError as exc:
        print(f"gpu-triage: {exc}", file=sys.stderr)
        return 2

    output = render_json(report) if as_json else render_human(report)
    sys.stdout.write(output)
    if report.verdict.value == "FAIL":
        return 1
    return 0
