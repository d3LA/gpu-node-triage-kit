"""Human and JSON renderers for the NVLink check."""

from __future__ import annotations

import json

from gpu_triage.models import NodeVerdict, NvlinkReport


def render_nvlink_json(report: NvlinkReport) -> str:
    data = {
        "node": report.node,
        "verdict": report.verdict.value,
        "readings": report.readings,
        "seconds": report.seconds,
        "errors_read": report.errors_read,
        "expected_gpus": report.expected_gpus,
        "gpus": [
            {
                "index": gpu.index,
                "name": gpu.name,
                "uuid": gpu.uuid,
                "active_links": sum(speed is not None for speed in gpu.links.values()),
                "inactive_links": [link for link, speed in gpu.links.items() if speed is None],
            }
            for gpu in report.gpus
        ],
        "findings": [
            {
                "code": finding.code,
                "severity": finding.severity,
                "message": finding.message,
                "gpu_index": finding.gpu_index,
                "gpu_uuid": finding.bus_id,
                "steps": finding.steps,
            }
            for finding in report.findings
        ],
        "steps": report.steps,
        "drain_command": report.drain_command,
    }
    return json.dumps(data, indent=2) + "\n"


def render_nvlink_human(report: NvlinkReport) -> str:
    states = [speed for gpu in report.gpus for speed in gpu.links.values()]
    inactive = sum(speed is None for speed in states)
    readings = f"{report.readings} reading{'s' if report.readings > 1 else ''}"
    if report.seconds is not None:
        readings += f", {report.seconds:g} seconds apart"
    lines = [
        f"NVLINK {report.node}    TRIAGE {report.verdict.value}",
        f"GPUs={len(report.gpus)}  links active={len(states) - inactive}  inactive={inactive}  "
        f"({readings})",
        "",
        "FINDINGS",
    ]
    for finding in report.findings:
        flag = "" if finding.severity == "PASS" else "  <<<"
        where = "NODE " if finding.gpu_index is None else f"GPU {finding.gpu_index}"
        lines.append(f"  {where}  [{finding.code}] {finding.message}{flag}")
    if not report.findings:
        lines.append("  Every link is active at full speed")
    if report.expected_gpus is None:
        lines.append("  GPU count not checked. Pass `--gpus` with the number this compute node has")
    if report.steps:
        lines += ["", "STEPS"]
        lines += [f"  {number}. {step}" for number, step in enumerate(report.steps, 1)]
    lines.append("")
    if report.drain_command:
        lines += ["ACTION  drain this compute node. Running jobs finish first", report.drain_command]
    elif report.verdict == NodeVerdict.UNKNOWN:
        lines.append(
            "ACTION  take another reading. This one does not show if this compute node is healthy"
        )
    elif report.verdict == NodeVerdict.WARN:
        lines.append("ACTION  watch this compute node and follow the steps before deciding to drain")
    else:
        lines.append("ACTION  keep this compute node in service")
    return "\n".join(lines) + "\n"
