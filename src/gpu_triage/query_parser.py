"""Parse `nvidia-smi -q -d TEMPERATURE,POWER,ECC,PERFORMANCE,ROW_REMAPPER` text dumps."""

from __future__ import annotations

import re

from gpu_triage.errors import ParseError
from gpu_triage.models import GpuQueryRecord

GPU_HEADER = re.compile(
    r"^GPU\s+([0-9A-Fa-f]{8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-9A-Fa-f])"
    r"(?:\s+\(GPU\s+(\d+)[^)]*\))?"
)
KV_LINE = re.compile(r"^(\s*)(.+?)\s*:\s*(.*?)\s*$")
INT_RE = re.compile(r"[-+]?\d+")
FLOAT_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")

EVENT_REASON_FIELDS = {
    "sw power cap": "sw_power_cap",
    "sw thermal slowdown": "sw_thermal_slowdown",
    "hw slowdown": "hw_slowdown",
    "hw thermal slowdown": "hw_thermal_slowdown",
    "hw power brake": "hw_power_brake",
    "hw power brake slowdown": "hw_power_brake",
}


def _norm(key: str) -> str:
    return re.sub(r"\s+", " ", key.strip()).lower()


def _parse_int(value: str) -> int | None:
    if not value or value.upper() in {"N/A", "UNKNOWN", "NONE"}:
        return None
    match = INT_RE.search(value.replace(",", ""))
    return int(match.group(0)) if match else None


def _parse_float(value: str) -> float | None:
    if not value or value.upper() in {"N/A", "UNKNOWN", "NONE"}:
        return None
    match = FLOAT_RE.search(value.replace(",", ""))
    return float(match.group(0)) if match else None


def _parse_active(value: str) -> bool | None:
    token = value.strip().lower()
    if token in {"active", "yes"}:
        return True
    if token in {"not active", "no"}:
        return False
    return None


def parse_query(text: str) -> list[GpuQueryRecord]:
    """Parse a TEMPERATURE/POWER/ECC query dump into per-GPU records."""
    if not text or not text.strip():
        raise ParseError("empty nvidia-smi query dump")

    records: list[GpuQueryRecord] = []
    current: GpuQueryRecord | None = None
    section = ""
    ecc_scope = ""  # volatile | aggregate | ""

    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue

        header = GPU_HEADER.match(line.strip())
        if header:
            bus_id = header.group(1)
            hinted = header.group(2)
            index = int(hinted) if hinted is not None else len(records)
            current = GpuQueryRecord(index=index, bus_id=bus_id)
            records.append(current)
            section = ""
            ecc_scope = ""
            continue

        if current is None:
            continue

        kv = KV_LINE.match(line)
        if not kv:
            label = _norm(line)
            if label in {"temperature", "gpu power readings", "clocks event reasons",
                         "ecc errors", "remapped rows", "retired pages"}:
                section = label
                ecc_scope = ""
            elif section == "ecc errors" and label in {"volatile", "aggregate"}:
                ecc_scope = label
            continue

        indent, key, value = kv.group(1), kv.group(2), kv.group(3)
        nkey = _norm(key)

        if nkey == "product name":
            current.product_name = value
        elif nkey in {"product uuid", "uuid"}:
            current.uuid = value
        elif nkey == "gpu current temp":
            current.gpu_temp_c = _parse_int(value)
        elif nkey == "gpu shutdown temp":
            current.shutdown_temp_c = _parse_int(value)
        elif nkey == "gpu slowdown temp":
            current.slowdown_temp_c = _parse_int(value)
        elif nkey == "gpu max operating temp":
            current.max_operating_temp_c = _parse_int(value)
        elif nkey in {"gpu memory current temp", "memory current temp"}:
            current.memory_temp_c = _parse_int(value)
        elif nkey == "memory max operating temp":
            current.memory_max_operating_temp_c = _parse_int(value)
        elif nkey == "power draw":
            current.power_draw_w = _parse_float(value)
        elif nkey in {"current power limit", "power limit"}:
            current.power_limit_w = _parse_float(value)
        elif nkey in EVENT_REASON_FIELDS:
            # The time counters section repeats some of these names with
            # microsecond values. Those must not overwrite Active or Not Active.
            active = _parse_active(value)
            if active is not None:
                setattr(current, EVENT_REASON_FIELDS[nkey], active)
        elif nkey in {"volatile dram correctable", "volatile dram correctable errors"}:
            current.volatile_dram_correctable = _parse_int(value)
        elif nkey in {"volatile dram uncorrectable", "volatile dram uncorrectable errors"}:
            current.volatile_dram_uncorrectable = _parse_int(value)
        elif nkey in {"aggregate dram uncorrectable", "aggregate dram uncorrectable errors"}:
            current.aggregate_dram_uncorrectable = _parse_int(value)
        elif nkey == "dram correctable" and section == "ecc errors":
            if ecc_scope == "volatile":
                current.volatile_dram_correctable = _parse_int(value)
        elif nkey == "dram uncorrectable" and section == "ecc errors":
            parsed = _parse_int(value)
            if ecc_scope == "volatile":
                current.volatile_dram_uncorrectable = parsed
            elif ecc_scope == "aggregate":
                current.aggregate_dram_uncorrectable = parsed
        elif nkey == "uncorrectable error" and section == "remapped rows":
            current.remapped_rows_uncorrectable = _parse_int(value)
        elif nkey == "remapping failure occurred":
            current.remapping_failure = _parse_active(value)

        _ = indent

    if not records:
        raise ParseError("no GPU records found in nvidia-smi query dump")

    headers = [
        GPU_HEADER.match(line.strip())
        for line in text.splitlines()
        if GPU_HEADER.match(line.strip())
    ]
    if headers and all(match is not None and match.group(2) is None for match in headers):
        for i, record in enumerate(records):
            record.index = i

    return records
