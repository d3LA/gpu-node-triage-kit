"""List what a verdict needs and the input did not give.

The maintainer's rule: missing or unreadable is never HEALTHY. A gap makes the result UNKNOWN,
and a confirmed fault still wins.
"""

from __future__ import annotations

from collections.abc import Iterable

from gpu_triage.models import Finding, GpuQueryRecord, NodeVerdict

# The record fields a GPU verdict needs, with the names nvidia-smi prints for them.
NEEDED = {
    "sw_power_cap": "SW Power Cap",
    "hw_slowdown": "HW Slowdown",
    "hw_thermal_slowdown": "HW Thermal Slowdown",
    "hw_power_brake": "HW Power Brake Slowdown",
    "sw_thermal_slowdown": "SW Thermal Slowdown",
    "volatile_dram_correctable": "Volatile DRAM Correctable",
    "volatile_dram_uncorrectable": "Volatile DRAM Uncorrectable",
    "aggregate_dram_uncorrectable": "Aggregate DRAM Uncorrectable",
    "remapped_rows_uncorrectable": "Remapped Rows Uncorrectable Error",
    "remapping_failure": "Remapping Failure Occurred",
    "gpu_temp_c": "GPU Current Temp",
    "memory_temp_c": "Memory Current Temp",
}
# A GPU prints its limits as temperatures or as T.Limit margins. With margins the HBM limit is
# a margin too, and `thermal_ecc.py` uses its own limit for the HBM.
LIMITS = {
    "slowdown_temp_c": "GPU Slowdown Temp",
    "max_operating_temp_c": "GPU Max Operating Temp",
    "memory_max_operating_temp_c": "Memory Max Operating Temp",
}
MARGINS = {
    "tlimit_c": "GPU T.Limit Temp",
    "slowdown_tlimit_c": "GPU Slowdown T.Limit Temp",
    "max_operating_tlimit_c": "GPU Max Operating T.Limit Temp",
}
NAMES = NEEDED | LIMITS | MARGINS | {"limits": "GPU temperature limits", "bus_id": "GPU bus ID"}

READ_AGAIN = "Take another reading: `nvidia-smi -q > query.txt`. Then check that the whole file was copied."
READ_TOPO_AGAIN = "Take another topology reading: `nvidia-smi topo -m > topo.txt`."


def _unread(record: GpuQueryRecord, names: dict[str, str]) -> list[str]:
    return [
        field for field in names if getattr(record, field) is None or field in record.unreadable
    ]


def _limit_gaps(record: GpuQueryRecord) -> list[str]:
    """One whole form is enough. A GPU that uses temperatures can print N/A for the margins."""
    printed = [
        form
        for form in (LIMITS, MARGINS)
        if any(getattr(record, field) is not None or field in record.unreadable for field in form)
    ]
    if not printed:
        return ["limits"]
    gaps = min((_unread(record, form) for form in printed), key=len)
    damaged = [
        field for form in printed for field in form if record.unreadable.get(field, "N/A") != "N/A"
    ]
    return gaps + [field for field in damaged if field not in gaps]


def gpu_gaps(record: GpuQueryRecord) -> list[str]:
    """Return one reason for the values that are missing and one for those that are unreadable."""
    gaps = _unread(record, NEEDED) + _limit_gaps(record)
    if "bus_id" in record.unreadable:
        gaps.append("bus_id")

    missing = [NAMES[field] for field in gaps if field not in record.unreadable]
    damaged = [
        f"{NAMES[field]} ({record.unreadable[field]})" for field in gaps if field in record.unreadable
    ]
    if len(missing) == len(NEEDED) + 1:
        missing = ["every value the verdict needs"]
    reasons = []
    if missing:
        reasons.append(f"Not in the text: {', '.join(missing)}")
    if damaged:
        reasons.append(f"Not readable: {', '.join(damaged)}")
    return reasons


def gpu_count_findings(
    records: list[GpuQueryRecord], attached: int | None, topo_gpus: int
) -> list[Finding]:
    """Compare the GPUs in the query text with its own header and with the topology."""
    findings = []
    buses = [record.bus_id.upper() for record in records if "bus_id" not in record.unreadable]
    twice = sorted({bus for bus in buses if buses.count(bus) > 1})
    if twice:
        message = f"listed more than once: {', '.join(twice)}. Two readings may be in one file"
        findings.append(Finding("GPU_LISTED_TWICE", "UNKNOWN", message, steps=[READ_AGAIN]))

    listed = len(set(buses)) + len(records) - len(buses)
    if attached is None:
        message = "`Attached GPUs` is missing or not readable, so the number of GPUs is not confirmed"
        findings.append(Finding("GPU_COUNT_NOT_READ", "UNKNOWN", message, steps=[READ_AGAIN]))
    if topo_gpus != listed or attached not in {None, listed}:
        header = "" if attached is None else f"`Attached GPUs` says {attached}, "
        message = f"{header}the query text lists {listed} and `topo -m` lists {topo_gpus}"
        steps = [
            READ_AGAIN,
            READ_TOPO_AGAIN,
            "If the counts still differ, compare `nvidia-smi -L` with `lspci -D` on the node.",
        ]
        if listed < max(topo_gpus, attached or 0):
            # inferred: the parser cannot see a header line that is not there.
            steps.append(
                "Check the bus ID before you touch a GPU. When a GPU's header line is lost, its "
                "values can show up under the GPU above it and the later GPU numbers are too low."
            )
        findings.append(Finding("GPU_NOT_LISTED", "UNKNOWN", message, steps=steps))
    return findings


def node_verdict(severities: Iterable[str]) -> NodeVerdict:
    """The worst one decides: a confirmed fault, then a gap, then a warning."""
    found = set(severities)
    for verdict in (NodeVerdict.FAIL, NodeVerdict.UNKNOWN, NodeVerdict.WARN):
        if verdict.value in found:
            return verdict
    return NodeVerdict.PASS
