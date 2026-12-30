"""Combine GPU health and topology checks into a node triage report."""

from __future__ import annotations

from gpu_triage.completeness import READ_AGAIN, gpu_count_findings, node_verdict
from gpu_triage.models import GpuStatus, NicCheck, NodeVerdict, TopologyTriage, TriageReport
from gpu_triage.query_parser import parse_attached, parse_query
from gpu_triage.thermal_ecc import WATCH_NEXT_JOB, classify_gpus
from gpu_triage.topo_parser import parse_topo
from gpu_triage.topology import classify_topology


def _drain_reason(report_gpus, topology: TopologyTriage) -> str:
    parts: list[str] = []
    for gpu in report_gpus:
        if gpu.status in {GpuStatus.DRAIN_THERMAL, GpuStatus.DRAIN_RMA}:
            parts.append(f"GPU{gpu.index} {gpu.status.value}")
    failed = [finding for finding in topology.findings if finding.severity == "FAIL"]
    lost_nic = next((finding for finding in failed if finding.code == "NIC_OFF_PCIE"), None)
    if lost_nic:
        parts.append(f"NIC {lost_nic.bus_id or 'card'} gone from PCIe")
    if any(finding is not lost_nic for finding in failed):
        parts.append("topology rail/NVLink mismatch")
    reason = "gpu-triage FAIL: " + "; ".join(parts)
    return reason[:120]


def build_report(
    node: str, query_text: str, topo_text: str, pci: NicCheck | None = None
) -> TriageReport:
    records = parse_query(query_text)
    gpus = classify_gpus(records)
    matrix = parse_topo(topo_text)
    topology = classify_topology(matrix, pci)
    findings = gpu_count_findings(records, parse_attached(query_text), len(matrix.gpus))

    counts = {status.value: 0 for status in GpuStatus}
    for gpu in gpus:
        counts[gpu.status.value] += 1

    drained = {GpuStatus.DRAIN_THERMAL, GpuStatus.DRAIN_RMA}
    verdict = node_verdict(
        [NodeVerdict.FAIL.value if gpu.status in drained else gpu.status.value for gpu in gpus]
        + [str(finding.severity) for finding in findings]
        + [topology.status]
    )

    if verdict == NodeVerdict.UNKNOWN:
        # The next job waits until another reading shows that the node is healthy.
        for gpu in gpus:
            if gpu.status == GpuStatus.WARN:
                steps = [step for step in gpu.floor_guidance if step != WATCH_NEXT_JOB]
                gpu.floor_guidance = [READ_AGAIN, *steps]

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
        findings=findings,
    )
