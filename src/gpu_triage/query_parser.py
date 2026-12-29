"""Parse `nvidia-smi -q -d TEMPERATURE,POWER,ECC,PERFORMANCE,ROW_REMAPPER` text dumps."""

from __future__ import annotations

import re
from collections.abc import Callable

from gpu_triage.errors import ParseError
from gpu_triage.models import GpuQueryRecord

GPU_HEADER = re.compile(
    r"^GPU\s+([0-9A-Fa-f]{8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-9A-Fa-f])"
    r"(?:\s+\(GPU\s+(\d+)[^)]*\))?"
)
KV_LINE = re.compile(r"^\s*(.+?)\s*:\s*(.*?)\s*$")
INT_RE = re.compile(r"[-+]?\d+")
FLOAT_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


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


def _parse_text(value: str) -> str:
    return value


Reader = Callable[[str], object]

# One row per value: the record field, how to read it and the names drivers print for it.
FIELDS: list[tuple[str, Reader, tuple[str, ...]]] = [
    ("product_name", _parse_text, ("product name",)),
    ("uuid", _parse_text, ("gpu uuid", "product uuid", "uuid")),
    ("gpu_temp_c", _parse_int, ("gpu current temp",)),
    ("shutdown_temp_c", _parse_int, ("gpu shutdown temp",)),
    ("slowdown_temp_c", _parse_int, ("gpu slowdown temp",)),
    ("max_operating_temp_c", _parse_int, ("gpu max operating temp",)),
    ("tlimit_c", _parse_int, ("gpu t.limit temp", "gpu current t.limit temp")),
    ("slowdown_tlimit_c", _parse_int, ("gpu slowdown t.limit temp",)),
    ("max_operating_tlimit_c", _parse_int, ("gpu max operating t.limit temp",)),
    ("memory_temp_c", _parse_int, ("gpu memory current temp", "memory current temp")),
    ("memory_max_operating_temp_c", _parse_int, ("memory max operating temp",)),
    ("power_draw_w", _parse_float, ("average power draw", "power draw")),
    ("instant_power_draw_w", _parse_float, ("instantaneous power draw",)),
    ("power_limit_w", _parse_float, ("current power limit", "power limit")),
    ("sw_power_cap", _parse_active, ("sw power cap",)),
    ("sw_thermal_slowdown", _parse_active, ("sw thermal slowdown",)),
    ("hw_slowdown", _parse_active, ("hw slowdown",)),
    ("hw_thermal_slowdown", _parse_active, ("hw thermal slowdown",)),
    ("hw_power_brake", _parse_active, ("hw power brake slowdown", "hw power brake")),
    (
        "volatile_dram_correctable",
        _parse_int,
        ("volatile dram correctable", "volatile dram correctable errors"),
    ),
    (
        "volatile_dram_uncorrectable",
        _parse_int,
        ("volatile dram uncorrectable", "volatile dram uncorrectable errors"),
    ),
    (
        "aggregate_dram_uncorrectable",
        _parse_int,
        ("aggregate dram uncorrectable", "aggregate dram uncorrectable errors"),
    ),
    ("remapped_rows_uncorrectable", _parse_int, ("uncorrectable error",)),
    ("remapping_failure", _parse_active, ("remapping failure occurred",)),
]
BY_NAME = {name: (field, reader) for field, reader, names in FIELDS for name in names}

# Two groups of names repeat under different headings. Each group follows its own headings,
# so a stray line or a heading in the wrong place cannot hide the values of the other.
ECC_COUNTS = {"dram correctable", "dram uncorrectable"}
ECC_HEADINGS = {"volatile", "aggregate"}
POWER_FIELDS = {"power_draw_w", "instant_power_draw_w", "power_limit_w"}
GPU_POWER_HEADINGS = {"gpu power readings", "power readings"}
OTHER_POWER_HEADINGS = {"gpu memory power readings", "module power readings"}
ERROR_COUNTS = {
    "volatile_dram_correctable",
    "volatile_dram_uncorrectable",
    "aggregate_dram_uncorrectable",
    "remapped_rows_uncorrectable",
}


def parse_query(text: str) -> list[GpuQueryRecord]:
    """Parse a TEMPERATURE/POWER/ECC query dump into per-GPU records."""
    if not text or not text.strip():
        raise ParseError("empty nvidia-smi query dump")

    records: list[GpuQueryRecord] = []
    current: GpuQueryRecord | None = None
    ecc_heading = ""
    gpu_power = True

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
            ecc_heading = ""
            gpu_power = True
            continue

        if current is None:
            continue

        kv = KV_LINE.match(line)
        if not kv:
            heading = _norm(line)
            if heading in ECC_HEADINGS:
                ecc_heading = heading
            elif heading in GPU_POWER_HEADINGS | OTHER_POWER_HEADINGS:
                gpu_power = heading in GPU_POWER_HEADINGS
            continue

        # Newer drivers add this word to the names of fixed limits.
        name = _norm(kv.group(1)).removesuffix(" specification")
        if name in ECC_COUNTS:
            name = f"{ecc_heading} {name}"
        if name not in BY_NAME:
            continue
        field, reader = BY_NAME[name]
        value = reader(kv.group(2))
        # The time counters repeat some flag names with microseconds. A value that cannot be
        # read never replaces one that could.
        if value is None:
            continue
        before = getattr(current, field)
        if field in POWER_FIELDS and (not gpu_power or before is not None):
            continue  # GPU power comes first. Memory and module power use the same names.
        if field in ERROR_COUNTS and before is not None:
            value = max(before, value)  # A repeated count never erases an error.
        setattr(current, field, value)

    for record in records:
        if record.power_draw_w is None:
            record.power_draw_w = record.instant_power_draw_w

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
