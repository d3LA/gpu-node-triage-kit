"""Check the fault library or write the fixtures it generates.

python -m gpu_triage.faultlib check
python -m gpu_triage.faultlib generate
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from gpu_triage.faultlib.generate import build_fixtures
from gpu_triage.faultlib.rules import fault_rule_errors
from gpu_triage.faultlib.schema import fault_errors, load_library, platform_errors
from gpu_triage.faultlib.verdict import verdict_errors


def find_errors(repo: Path) -> list[str]:
    """Check evidence first, then hardware rules and verdicts, then fixtures on disk."""
    root = repo / "faults"
    platforms, faults = load_library(root)
    if not platforms or not faults:
        return [f"no fault library found in {root}"]
    errors = [e for platform in platforms.values() for e in platform_errors(platform)]
    for name, fault in faults.items():
        if fault.get("id") != name:
            errors.append(f"{name}: the ID must match the file name")
        errors.extend(fault_errors(fault, platforms))
    if errors:
        return errors

    for fault in faults.values():
        platform = platforms[fault["platform"]]
        errors.extend(fault_rule_errors(platform, fault))
        errors.extend(verdict_errors(platform, fault))
    for path, text in build_fixtures(root, platforms, faults).items():
        target = repo / path
        if not target.exists() or target.read_text(encoding="utf-8") != text:
            errors.append(f"{path}: differs from the fault library, run the generate command")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gpu_triage.faultlib")
    parser.add_argument("command", choices=["check", "generate"])
    parser.add_argument("--repo", type=Path, default=Path("."), help="Path to the repo root")
    args = parser.parse_args(argv)

    if args.command == "generate":
        fixtures = build_fixtures(args.repo / "faults", *load_library(args.repo / "faults"))
        for path, text in fixtures.items():
            (args.repo / path).write_text(text, encoding="utf-8")
            print(f"wrote {path}")

    errors = find_errors(args.repo)
    for error in errors:
        print(f"FAIL  {error}", file=sys.stderr)
    if not errors:
        print("PASS  every fault has evidence, obeys the hardware rules and gets its verdict")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
