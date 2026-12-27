"""Combine GPU health and topology checks into a node triage report."""

from __future__ import annotations

from gpu_triage.models import GpuStatus, NodeVerdict, TopologyTriage, TriageReport
from gpu_triage.query_parser import parse_query
from gpu_triage.thermal_ecc import classify_gpus
from gpu_triage.topo_parser import parse_topo
from gpu_triage.topology import classify_topology


def _drain_reason(report_gpus, topology: TopologyTriage) -> str:
    parts: list[str] = []
    for gpu in report_gpus:
        if gpu.status in {GpuStatus.DRAIN_THERMAL, GpuStatus.DRAIN_RMA}:
            parts.append(f"GPU{gpu.index} {gpu.status.value}")
    if topology.status != "PASS":
        parts.append("topology rail/NVLink mismatch")
    reason = "gpu-triage FAIL: " + "; ".join(parts)
    return reason[:120]


def build_report(node: str, query_text: str, topo_text: str) -> TriageReport:
    records = parse_query(query_text)
    gpus = classify_gpus(records)
    topology = classify_topology(parse_topo(topo_text))

    counts = {status.value: 0 for status in GpuStatus}
    for gpu in gpus:
        counts[gpu.status.value] += 1

    fail = (
        counts[GpuStatus.DRAIN_THERMAL.value] > 0
        or counts[GpuStatus.DRAIN_RMA.value] > 0
        or topology.status != "PASS"
    )
    warn = counts[GpuStatus.WARN.value] > 0
    if fail:
        verdict = NodeVerdict.FAIL
    elif warn:
        verdict = NodeVerdict.WARN
    else:
        verdict = NodeVerdict.PASS

    drain_command = None
    if verdict == NodeVerdict.FAIL:
        reason = _drain_reason(gpus, topology).replace('"', "'")
        drain_command = (
            f'scontrol update NodeName={node} State=drain Reason="{reason}"'
        )

    return TriageReport(
        node=node,
        verdict=verdict,
        gpus=gpus,
        topology=topology,
        drain_command=drain_command,
        summary_counts=counts,
    )
