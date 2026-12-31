"""Typed records produced by parsers and the triage engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class GpuStatus(str, Enum):
    HEALTHY = "HEALTHY"
    WARN = "WARN"
    UNKNOWN = "UNKNOWN"
    DRAIN_THERMAL = "DRAIN_THERMAL"
    DRAIN_RMA = "DRAIN_RMA"


class NodeVerdict(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    UNKNOWN = "UNKNOWN"
    FAIL = "FAIL"


# UNKNOWN is not a fault and not a parse error (2), so scripts can tell all four apart.
EXIT_CODES = {
    NodeVerdict.PASS: 0,
    NodeVerdict.WARN: 0,
    NodeVerdict.FAIL: 1,
    NodeVerdict.UNKNOWN: 3,
}


STATUS_RANK = {
    GpuStatus.HEALTHY: 0,
    GpuStatus.WARN: 1,
    GpuStatus.UNKNOWN: 2,
    GpuStatus.DRAIN_THERMAL: 3,
    GpuStatus.DRAIN_RMA: 4,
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
    # T.Limit: degrees left before the maximum operating temperature, and the margins at
    # which the clocks may drop. GPUs that print these leave out the three limits above.
    tlimit_c: int | None = None
    slowdown_tlimit_c: int | None = None
    max_operating_tlimit_c: int | None = None
    memory_temp_c: int | None = None
    memory_max_operating_temp_c: int | None = None
    power_draw_w: float | None = None
    instant_power_draw_w: float | None = None
    power_limit_w: float | None = None
    sw_thermal_slowdown: bool | None = None
    hw_thermal_slowdown: bool | None = None
    hw_slowdown: bool | None = None
    hw_power_brake: bool | None = None
    sw_power_cap: bool | None = None
    volatile_dram_correctable: int | None = None
    volatile_dram_uncorrectable: int | None = None
    aggregate_dram_uncorrectable: int | None = None
    remapped_rows_uncorrectable: int | None = None
    remapping_failure: bool | None = None
    # The text of every value that was there and could not be read, by field name.
    unreadable: dict[str, str] = field(default_factory=dict)


@dataclass
class TopoMatrix:
    devices: list[str]
    gpus: list[str]
    nics: list[str]
    links: dict[str, dict[str, str]]
    cpu_affinity: dict[str, str] = field(default_factory=dict)
    numa_affinity: dict[str, str] = field(default_factory=dict)
    nic_legend: dict[str, str] = field(default_factory=dict)
    # Set when the list is cut off: how many NICs the server has, not how many are shown.
    nics_found: int | None = None


@dataclass
class Finding:
    code: str
    severity: GpuStatus | str
    message: str
    gpu_index: int | None = None
    bus_id: str | None = None
    steps: list[str] = field(default_factory=list)


@dataclass
class PciNic:
    address: str
    name: str
    answers: bool


@dataclass
class NicCheck:
    """What changed on PCIe since the healthy copy was saved.

    missing: lost cards whose old address can still be trusted.
    lost: how many are lost in total, including any that cannot be named.
    moved: a model sits at new addresses, so the healthy copy is out of date.
    """

    missing: list[PciNic]
    lost: int
    moved: bool


@dataclass
class GpuTriage:
    index: int
    bus_id: str
    status: GpuStatus
    reasons: list[str]
    floor_guidance: list[str]
    escalation_guidance: list[str]
    metrics: dict[str, Any]
    recheck: bool = False


@dataclass
class TopologyTriage:
    # None: the reading does not show it.
    nvlink_ok: bool | None
    rail_aligned: bool | None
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
    findings: list[Finding] = field(default_factory=list)


@dataclass
class NvlinkGpu:
    """One GPU in an `nvidia-smi nvlink` reading.

    links: speed in GB/s for each link, or None when the link is inactive.
    errors: the replay, recovery and crc counters for each link.
    """

    index: int
    name: str
    uuid: str | None
    links: dict[int, float | None] = field(default_factory=dict)
    errors: dict[int, dict[str, int]] = field(default_factory=dict)


@dataclass
class NvlinkReport:
    node: str
    verdict: NodeVerdict
    gpus: list[NvlinkGpu]
    findings: list[Finding]
    steps: list[str]
    readings: int
    seconds: float | None
    errors_read: bool
    drain_command: str | None
    expected_gpus: int | None = None


class ThrottleClass(str, Enum):
    HEALTHY = "HEALTHY"
    UNKNOWN = "UNKNOWN"
    SW_POWER_CAP = "SW_POWER_CAP"
    THERMAL_SLOWDOWN = "THERMAL_SLOWDOWN"
    SLOW_CLOCK_UNKNOWN = "SLOW_CLOCK_UNKNOWN"
    HW_SLOWDOWN_UNKNOWN = "HW_SLOWDOWN_UNKNOWN"
    HW_POWER_BRAKE = "HW_POWER_BRAKE"


THROTTLE_EXIT_CODES = {"HEALTHY": 0, "INCIDENT": 1, "UNKNOWN": 3}

# A higher number is worse. Any slowdown outranks UNKNOWN, so a confirmed fault still wins.
THROTTLE_RANK = {
    ThrottleClass.HEALTHY: 0,
    ThrottleClass.UNKNOWN: 1,
    ThrottleClass.SW_POWER_CAP: 2,
    ThrottleClass.THERMAL_SLOWDOWN: 3,
    ThrottleClass.SLOW_CLOCK_UNKNOWN: 4,
    ThrottleClass.HW_SLOWDOWN_UNKNOWN: 5,
    ThrottleClass.HW_POWER_BRAKE: 6,
}


@dataclass
class TelemetryRow:
    timestamp: str
    minute: int
    temperature_gpu_c: float
    temperature_mem_c: float | None
    power_draw_w: float
    power_limit_w: float
    clocks_sm_mhz: int
    clocks_throttle_reasons_active: str
    throttle_mask: int | None
    source_line: int
    utilization_gpu_pct: float | None = None


@dataclass
class ClassifiedSample:
    row: TelemetryRow
    classification: ThrottleClass
    reasons: list[str]


@dataclass
class IncidentWindow:
    classification: ThrottleClass
    start_minute: int
    end_minute: int
    start_timestamp: str
    end_timestamp: str
    duration_minutes: int
    peak_temp_c: float
    min_sm_clock_mhz: int
    min_power_draw_w: float
    max_power_draw_w: float
    power_limit_w: float
    straggler_slowdown_pct: float
    reasons: list[str]
    action: str | None = None


@dataclass
class ThrottleReport:
    verdict: str
    sample_count: int
    peak_temp_c: float
    min_sm_clock_mhz: int
    baseline_clock_mhz: int
    slowdown_temp_c: int
    straggler_slowdown_pct: float
    worst_classification: ThrottleClass
    samples: list[ClassifiedSample]
    incident_windows: list[IncidentWindow]
    triage_steps: dict[str, Any]
    summary_counts: dict[str, int]
