"""CLI entry point for gpu-triage."""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

from gpu_triage import __version__
from gpu_triage.engine import build_report
from gpu_triage.errors import ParseError
from gpu_triage.models import EXIT_CODES, THROTTLE_EXIT_CODES
from gpu_triage.nvlink import build_nvlink_report
from gpu_triage.nvlink_parser import parse_nvlink
from gpu_triage.nvlink_report import render_nvlink_human, render_nvlink_json
from gpu_triage.pci_parser import compare_nics, parse_lspci
from gpu_triage.report import render_human, render_json
from gpu_triage.throttle import (
    DEFAULT_BASELINE_CLOCK_MHZ,
    DEFAULT_SLOWDOWN_TEMP_C,
    build_throttle_report,
)
from gpu_triage.throttle_parser import parse_telemetry_csv
from gpu_triage.throttle_report import render_throttle_human, render_throttle_json


def _read(path: str) -> str:
    file_path = Path(path)
    try:
        return file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ParseError(f"cannot read {path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ParseError(f"cannot read {path}: it is not UTF-8 text") from exc


def _gpu_count(text: str) -> int:
    count = int(text)
    if count < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-triage",
        description=(
            "Triage an NVIDIA GPU node from nvidia-smi query and topology dumps, "
            "classify power/thermal throttling from 1-minute telemetry CSV, "
            "or check NVLink state and error counters."
        ),
    )
    parser.add_argument("--version", action="version", version=f"gpu-triage {__version__}")

    sub = parser.add_subparsers(dest="command")

    triage = sub.add_parser("triage", help="Run Module 01 node triage")
    triage.add_argument("--node", required=True, help="Slurm NodeName, e.g. gpu-h100-r04u12")
    triage.add_argument(
        "--query",
        required=True,
        help="Path to `nvidia-smi -q -d TEMPERATURE,POWER,ECC,PERFORMANCE,ROW_REMAPPER` text dump",
    )
    triage.add_argument(
        "--topo",
        required=True,
        help="Path to `nvidia-smi topo -m` text dump",
    )
    triage.add_argument("--pci", help="Path to an `lspci -D` dump from now")
    triage.add_argument(
        "--pci-baseline",
        help="Path to an `lspci -D` dump saved while the compute node was healthy",
    )
    triage.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of the bridge-call report",
    )

    throttle = sub.add_parser(
        "throttle",
        help="Run Module 02 power and thermal throttling diagnostics",
    )
    throttle.add_argument(
        "csv_path",
        help="Path to 1-minute nvidia-smi GPU telemetry CSV",
    )
    throttle.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of the throttle report",
    )
    throttle.add_argument(
        "--slowdown-temp",
        type=int,
        default=DEFAULT_SLOWDOWN_TEMP_C,
        help="GPU slowdown temperature in C (default: 85)",
    )
    throttle.add_argument(
        "--baseline-clock",
        type=int,
        default=DEFAULT_BASELINE_CLOCK_MHZ,
        help="Expected SM clock in MHz (default: 1980)",
    )

    nvlink = sub.add_parser("nvlink", help="Check NVLink state and error counters")
    nvlink.add_argument("--node", required=True, help="Slurm NodeName, e.g. gpu-h100-r04u12")
    nvlink.add_argument(
        "first",
        help="Path to a reading: the output of `nvidia-smi nvlink -s` and `nvidia-smi nvlink -e`",
    )
    nvlink.add_argument("second", nargs="?", help="Path to a second reading, taken later")
    nvlink.add_argument(
        "--seconds", type=float, help="Seconds between the two readings, to work out the CRC rate"
    )
    nvlink.add_argument(
        "--gpus",
        type=_gpu_count,
        help="Number of GPUs in this compute node. A reading with another number is UNKNOWN",
    )
    nvlink.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of the NVLink report",
    )

    # Allow `gpu-triage --node ...` without the subcommand for on-call speed.
    parser.add_argument("--node", help=argparse.SUPPRESS)
    parser.add_argument("--query", help=argparse.SUPPRESS)
    parser.add_argument("--topo", help=argparse.SUPPRESS)
    parser.add_argument("--pci", help=argparse.SUPPRESS)
    parser.add_argument("--pci-baseline", help=argparse.SUPPRESS)
    parser.add_argument("--json", action="store_true", help=argparse.SUPPRESS)
    return parser


def _run_throttle(args: argparse.Namespace) -> int:
    try:
        rows = parse_telemetry_csv(_read(args.csv_path))
        report = build_throttle_report(
            rows,
            slowdown_temp_c=args.slowdown_temp,
            baseline_clock_mhz=args.baseline_clock,
        )
    except ParseError as exc:
        print(f"gpu-triage: {exc}", file=sys.stderr)
        return 2

    output = render_throttle_json(report) if args.json else render_throttle_human(report)
    sys.stdout.write(output)
    return THROTTLE_EXIT_CODES[report.verdict]


def _run_nvlink(args: argparse.Namespace) -> int:
    try:
        # One reading passed twice would look like a confirmed failure.
        if args.second and Path(args.first).resolve() == Path(args.second).resolve():
            raise ParseError("the first and second reading are the same file")
        first = parse_nvlink(_read(args.first))
        second = parse_nvlink(_read(args.second)) if args.second else None
        report = build_nvlink_report(args.node, first, second, args.seconds, args.gpus)
    except ParseError as exc:
        print(f"gpu-triage: {exc}", file=sys.stderr)
        return 2

    sys.stdout.write(render_nvlink_json(report) if args.json else render_nvlink_human(report))
    return EXIT_CODES[report.verdict]


def main(argv: list[str] | None = None) -> int:
    if isinstance(sys.stdout, io.TextIOWrapper):
        # The report quotes damaged text. A terminal that cannot show a character would crash
        # Python with exit code 1, which means a drain.
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "throttle":
        return _run_throttle(args)

    if args.command == "nvlink":
        if args.seconds is not None and not args.second:
            parser.error("--seconds is the time between two readings, so pass both")
        if args.seconds is not None and args.seconds <= 0:
            parser.error("--seconds must be more than 0")
        return _run_nvlink(args)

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

    if bool(args.pci) != bool(args.pci_baseline):
        parser.error("--pci and --pci-baseline are compared, so pass both")

    try:
        pci = None
        if args.pci:
            pci = compare_nics(parse_lspci(_read(args.pci_baseline)), parse_lspci(_read(args.pci)))
        report = build_report(node, _read(query), _read(topo), pci)
    except ParseError as exc:
        print(f"gpu-triage: {exc}", file=sys.stderr)
        return 2

    output = render_json(report) if as_json else render_human(report)
    sys.stdout.write(output)
    return EXIT_CODES[report.verdict]
