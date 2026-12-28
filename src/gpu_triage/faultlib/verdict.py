"""Run the kit on generated output and compare its verdict with the definition."""

from __future__ import annotations

from typing import Any, Iterator

from gpu_triage.faultlib.generate import observed_output
from gpu_triage.throttle import build_throttle_report
from gpu_triage.throttle_parser import parse_telemetry_csv
from gpu_triage.topo_parser import parse_topo
from gpu_triage.topology import classify_topology


def diagnose(command: str, output: str) -> dict[str, Any]:
    """Diagnose from tool output alone. This function never receives the fault."""
    if command == "gpu-triage throttle":
        report = build_throttle_report(parse_telemetry_csv(output))
        lengths = [window.duration_minutes for window in report.incident_windows]
        return {"verdict": report.worst_classification.value, "incident_lengths": lengths}
    if command == "gpu-triage triage":
        report = classify_topology(parse_topo(output))
        failed = [finding for finding in report.findings if finding.severity == "FAIL"]
        return {"verdict": report.status, "findings": sorted({f.code for f in failed})}
    raise ValueError(f"unknown command {command!r}")


def verdict_errors(platform: dict[str, Any], fault: dict[str, Any]) -> Iterator[str]:
    expected = fault["expected"]
    result = diagnose(expected["command"], observed_output(platform, fault))
    if result["verdict"] != expected["verdict"]:
        yield f"{fault['id']}: expected {expected['verdict']}, the kit says {result['verdict']}"
    if "finding" in expected and expected["finding"] not in result["findings"]:
        yield f"{fault['id']}: expected finding {expected['finding']}, got {result['findings']}"
    if "incident_lengths" in result and result["incident_lengths"] != [fault["samples"]]:
        yield (
            f"{fault['id']}: expected one incident of {fault['samples']} samples, "
            f"got {result['incident_lengths']}"
        )
