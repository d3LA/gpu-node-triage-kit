"""Typed records produced by parsers and the triage engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class GpuStatus(str, Enum):
    HEALTHY = "HEALTHY"
    WARN = "WARN"
    DRAIN_THERMAL = "DRAIN_THERMAL"
    DRAIN_RMA = "DRAIN_RMA"


class NodeVerdict(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


STATUS_RANK = {
    GpuStatus.HEALTHY: 0,
    GpuStatus.WARN: 1,
    GpuStatus.DRAIN_THERMAL: 2,
    GpuStatus.DRAIN_RMA: 3,
}


@dataclass
class GpuQueryRecord:
    index: int
    bus_id: str
    product_name: str | None = None
    uuid: str | None = None
    gpu_temp_c: int | None = None
    shutdown_temp_c: int | None = None
    slowdown_temp_c: int | None = None
    max_operating_temp_c: int | None = None
    memory_temp_c: int | None = None
    memory_max_operating_temp_c: int | None = None
    power_draw_w: float | None = None
    power_limit_w: float | None = None
    sw_thermal_slowdown: bool | None = None
    hw_thermal_slowdown: bool | None = None
    sw_power_cap: bool | None = None
    volatile_dram_correctable: int | None = None
    volatile_dram_uncorrectable: int | None = None
    aggregate_dram_uncorrectable: int | None = None
    remapped_rows_uncorrectable: int | None = None
    remapping_failure: bool | None = None


@dataclass
class TopoMatrix:
    devices: list[str]
    gpus: list[str]
    nics: list[str]
    links: dict[str, dict[str, str]]
    cpu_affinity: dict[str, str] = field(default_factory=dict)
    numa_affinity: dict[str, str] = field(default_factory=dict)
    nic_legend: dict[str, str] = field(default_factory=dict)


@dataclass
class Finding:
    code: str
    severity: GpuStatus | str
    message: str
    gpu_index: int | None = None
    bus_id: str | None = None


@dataclass
class GpuTriage:
    index: int
    bus_id: str
    status: GpuStatus
    reasons: list[str]
    floor_guidance: list[str]
    escalation_guidance: list[str]
    metrics: dict[str, Any]


@dataclass
class TopologyTriage:
    nvlink_ok: bool
    rail_aligned: bool
    status: str
    findings: list[Finding]
    rail_map: list[dict[str, Any]]


@dataclass
class TriageReport:
    node: str
    verdict: NodeVerdict
    gpus: list[GpuTriage]
    topology: TopologyTriage
    drain_command: str | None
    summary_counts: dict[str, int]
