"""Human bridge-call and JSON renderers for triage reports."""

from __future__ import annotations

import json
from typing import Any

from gpu_triage.models import Finding, GpuStatus, NodeVerdict, TriageReport


def _finding(finding: Finding) -> dict[str, Any]:
    return {
        "code": finding.code,
        "severity": finding.severity
        if isinstance(finding.severity, str)
        else finding.severity.value,
        "message": finding.message,
        "gpu_index": finding.gpu_index,
        "bus_id": finding.bus_id,
        "steps": finding.steps,
    }


def report_to_dict(report: TriageReport) -> dict[str, Any]:
    return {
        "node": report.node,
        "verdict": report.verdict.value,
        "summary_counts": report.summary_counts,
        "gpus": [
            {
                "index": gpu.index,
                "bus_id": gpu.bus_id,
                "status": gpu.status.value,
                "reasons": gpu.reasons,
                "floor_guidance": gpu.floor_guidance,
                "escalation_guidance": gpu.escalation_guidance,
                "metrics": gpu.metrics,
                "recheck": gpu.recheck,
            }
            for gpu in report.gpus
        ],
        "topology": {
            "status": report.topology.status,
            "nvlink_ok": report.topology.nvlink_ok,
            "rail_aligned": report.topology.rail_aligned,
            "findings": [_finding(finding) for finding in report.topology.findings],
            "rail_map": report.topology.rail_map,
        },
        "findings": [_finding(finding) for finding in report.findings],
        "drain_command": report.drain_command,
    }


def _true_or_false(value: bool | None) -> str:
    return "unknown" if value is None else str(value).lower()


def _only_topology_is_unknown(report: TriageReport) -> bool:
    """Then another reading would look the same."""
    return not report.findings and all(gpu.status != GpuStatus.UNKNOWN for gpu in report.gpus)


def render_json(report: TriageReport) -> str:
    return json.dumps(report_to_dict(report), indent=2, sort_keys=False) + "\n"


def render_human(report: TriageReport) -> str:
    lines: list[str] = []
    counts = report.summary_counts
    lines.append(f"NODE {report.node}    TRIAGE {report.verdict.value}")
    lines.append(
        "GPUs  "
        f"HEALTHY={counts.get('HEALTHY', 0)}  "
        f"WARN={counts.get('WARN', 0)}  "
        f"UNKNOWN={counts.get('UNKNOWN', 0)}  "
        f"DRAIN_THERMAL={counts.get('DRAIN_THERMAL', 0)}  "
        f"DRAIN_RMA={counts.get('DRAIN_RMA', 0)}"
    )
    lines.append("")
    if report.findings:
        lines.append("GPU COUNT")
        for finding in report.findings:
            lines.append(f"  - [{finding.code}] {finding.message}")
            lines.extend(f"      {number}. {step}" for number, step in enumerate(finding.steps, 1))
        lines.append("")
    lines.append("GPU HEALTH")
    for gpu in report.gpus:
        flag = "" if gpu.status == GpuStatus.HEALTHY else "  <<<"
        lines.append(f"  GPU {gpu.index}  {gpu.bus_id}  {gpu.status.value}{flag}")
        metrics = gpu.metrics
        temp = metrics.get("gpu_temp_c")
        mem = metrics.get("memory_temp_c")
        pwr = metrics.get("power_draw_w")
        cap = metrics.get("power_limit_w")
        pwr_s = f"{pwr:.2f} W / {cap:.2f} W" if pwr is not None and cap is not None else "n/a"
        temp_s, mem_s = (f"{value} C" if value is not None else "n/a" for value in (temp, mem))
        lines.append(f"    temp={temp_s}  hbm={mem_s}  power={pwr_s}")
        for reason in gpu.reasons:
            lines.append(f"    - {reason}")
        if gpu.status != GpuStatus.HEALTHY:
            lines.append("    Floor:")
            for item in gpu.floor_guidance:
                lines.append(f"      * {item}")
            lines.append("    Escalate:")
            for item in gpu.escalation_guidance:
                lines.append(f"      * {item}")
    lines.append("")
    lines.append(
        f"TOPOLOGY  {report.topology.status}  "
        f"nvlink_ok={_true_or_false(report.topology.nvlink_ok)}  "
        f"rail_aligned={_true_or_false(report.topology.rail_aligned)}"
    )
    for finding in report.topology.findings:
        lines.append(f"  - [{finding.code}] {finding.message}")
        lines.extend(f"      {number}. {step}" for number, step in enumerate(finding.steps, 1))
    lines.append("  Rail map (GPU -> expected NIC, link):")
    for rail in report.topology.rail_map:
        lines.append(
            f"    {rail['gpu']} -> {rail['expected_nic'] or 'none'}  {rail['expected_link']}"
            + (f"  NUMA {rail['numa']}" if rail.get("numa") is not None else "")
        )
    lines.append("")
    if report.drain_command:
        lines.append("ACTION  drain this node before the next job lands")
        lines.append(report.drain_command)
    elif report.verdict == NodeVerdict.UNKNOWN and _only_topology_is_unknown(report):
        lines.append(
            "ACTION  compare the topology with a healthy copy from the same server model. "
            "This reading does not show if the node is healthy"
        )
    elif report.verdict == NodeVerdict.UNKNOWN:
        lines.append(
            "ACTION  take another reading. This one does not show if the node is healthy"
        )
    elif report.topology.status == "WARN" or any(gpu.recheck for gpu in report.gpus):
        lines.append(
            "ACTION  watch the node and take another reading now, before deciding to drain"
        )
    elif report.verdict.value == "WARN":
        lines.append("ACTION  keep the node in service, open a watch ticket, re-triage after the job")
    else:
        lines.append("ACTION  node passed thermal/ECC and rail-alignment checks")
    lines.append("")
    return "\n".join(lines)
