"""Parse `nvidia-smi -q -d TEMPERATURE,POWER,ECC,PERFORMANCE,ROW_REMAPPER` text dumps."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field as new

from gpu_triage.completeness import LIMITS, MARGINS, NEEDED
from gpu_triage.errors import ParseError
from gpu_triage.models import GpuQueryRecord

GPU_HEADER = re.compile(
    r"GPU\s+([0-9A-Fa-f]{8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-9A-Fa-f])"
    r"(?:\s+\(GPU\s+(\d{1,4})[^)]*\))?"
)
# A damaged header still starts a new GPU, so two GPUs do not share one record.
# `GPU 0: NVIDIA H100` is a line from `nvidia-smi -L` and not a header.
DAMAGED_HEADER = re.compile(
    r"GPU\s+(?P<start>\d(?!\d*:\s).*)"
    r"|[GPU]{1,3}\s*(?P<end>\S{0,9}(?::[0-9A-Fa-f]{2}){2}\.[0-9A-Fa-f].*)"
)
KV_LINE = re.compile(r"^\s*(.+?)\s*:\s*(.*?)\s*$")
# The lengths are bounded because int() refuses a number with thousands of digits.
INT_RE = re.compile(r"(?<!\d)[-+]?\d{1,18}(?!\d)")
TEMP_RE = re.compile(r"([-+]?\d{1,4})(?:\.\d+)?\s*C")
ATTACHED_RE = re.compile(r"(?m)^[ \t]*Attached GPUs[ \t]*:(.*)$")
FLOAT_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


def _norm(key: str) -> str:
    return re.sub(r"\s+", " ", key.strip()).lower()


def _parse_int(value: str) -> int | None:
    if not value or value.upper() in {"N/A", "UNKNOWN", "NONE"}:
        return None
    match = INT_RE.search(value.replace(",", ""))
    return int(match.group(0)) if match else None


def _parse_temp(value: str) -> int | None:
    """The unit has to be there. Without it, `8` could be a cut `86 C`."""
    match = TEMP_RE.fullmatch(value)
    return int(match.group(1)) if match else None


def _parse_float(value: str) -> float | None:
    if not value or value.upper() in {"N/A", "UNKNOWN", "NONE"}:
        return None
    match = FLOAT_RE.search(value.replace(",", ""))
    return float(match.group(0)) if match else None


def _parse_active(value: str) -> bool | None:
    """`No` is not an answer here. It could be a cut `Not Active`."""
    return {"active": True, "not active": False}.get(value.strip().lower())


def _parse_yes(value: str) -> bool | None:
    return {"yes": True, "no": False}.get(value.strip().lower())


def _parse_text(value: str) -> str:
    return value


Reader = Callable[[str], object]

# One row per value: the record field, how to read it and the names drivers print for it.
FIELDS: list[tuple[str, Reader, tuple[str, ...]]] = [
    ("product_name", _parse_text, ("product name",)),
    ("uuid", _parse_text, ("gpu uuid", "product uuid", "uuid")),
    ("gpu_temp_c", _parse_temp, ("gpu current temp",)),
    ("shutdown_temp_c", _parse_temp, ("gpu shutdown temp",)),
    ("slowdown_temp_c", _parse_temp, ("gpu slowdown temp",)),
    ("max_operating_temp_c", _parse_temp, ("gpu max operating temp",)),
    ("tlimit_c", _parse_temp, ("gpu t.limit temp", "gpu current t.limit temp")),
    ("slowdown_tlimit_c", _parse_temp, ("gpu slowdown t.limit temp",)),
    ("max_operating_tlimit_c", _parse_temp, ("gpu max operating t.limit temp",)),
    ("memory_temp_c", _parse_temp, ("gpu memory current temp", "memory current temp")),
    ("memory_max_operating_temp_c", _parse_temp, ("memory max operating temp",)),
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
    ("remapping_failure", _parse_yes, ("remapping failure occurred",)),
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
# When a line is there twice, the worse value counts. For these the lower one is worse.
LOWER_IS_WORSE = {*LIMITS, "tlimit_c"}
JUDGED = {*NEEDED, *LIMITS, *MARGINS}


@dataclass
class _Block:
    """The lines of one GPU. Nothing here carries over to the next GPU."""

    record: GpuQueryRecord | None = None
    first_text: dict[str, str] = new(default_factory=dict)
    ecc_heading: str = ""
    gpu_power: bool = True


def parse_attached(text: str) -> int | None:
    """Return the number of GPUs the header promises, or None when it cannot be read."""
    counts = {value.strip() for value in ATTACHED_RE.findall(text)}
    if len(counts) != 1:
        return None
    count = counts.pop()
    return int(count) if count.isdecimal() and len(count) <= 4 else None


def parse_query(text: str) -> list[GpuQueryRecord]:
    """Parse a TEMPERATURE/POWER/ECC query dump into per-GPU records."""
    if not text or not text.strip():
        raise ParseError("empty nvidia-smi query dump")

    records: list[GpuQueryRecord] = []
    block = _Block()

    def start(index: int, bus_id: str, damage: str | None = None) -> GpuQueryRecord:
        records.append(
            GpuQueryRecord(index, bus_id, unreadable={"bus_id": damage} if damage else {})
        )
        return records[-1]

    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue

        header = GPU_HEADER.fullmatch(line.strip())
        damaged = None if header else DAMAGED_HEADER.fullmatch(line.strip())
        if header:
            hinted = header.group(2)
            index = int(hinted) if hinted is not None else len(records)
            block = _Block(start(index, header.group(1)))
            continue
        if damaged:
            bus_id = (damaged["start"] or damaged["end"])[:20]
            block = _Block(start(len(records), bus_id, bus_id))
            continue

        kv = KV_LINE.match(line)
        if not kv:
            heading = _norm(line)
            if heading in ECC_HEADINGS:
                block.ecc_heading = heading
            elif heading in GPU_POWER_HEADINGS | OTHER_POWER_HEADINGS:
                block.gpu_power = heading in GPU_POWER_HEADINGS
            continue

        # Newer drivers add this word to the names of fixed limits.
        name = _norm(kv.group(1)).removesuffix(" specification")
        if name in ECC_COUNTS:
            name = f"{block.ecc_heading} {name}"
        if name not in BY_NAME:
            continue
        field, reader = BY_NAME[name]
        text_value = kv.group(2)
        if text_value.endswith(" us"):
            continue  # The time counters repeat some flag names with microseconds.
        value = reader(text_value)

        # inferred: a GPU has one UUID, so a second one belongs to a GPU whose header is lost.
        is_uuid = field == "uuid" and text_value.startswith("GPU-")
        if is_uuid and block.record and block.record.uuid not in {None, text_value}:
            block = _Block()
        if block.record is None:
            # The header line is lost. A fault in this GPU still has to count. Other commands
            # print a `Product Name` too, so only a UUID or a readable verdict value counts.
            if not is_uuid and (field not in JUDGED or value is None):
                continue
            block.record = start(len(records), "unknown", "no header line")
        current = block.record

        before = getattr(current, field)
        if field in POWER_FIELDS and not block.gpu_power:
            continue  # Memory and module power use the same names.
        if field not in JUDGED and before is not None:
            continue
        # A count such as `3 ?` still shows an error, and it is not a clean reading.
        if value is None or (field in ERROR_COUNTS and not text_value.isdecimal()):
            current.unreadable[field] = text_value[:20] or "empty"
        if value is None:
            continue  # It never replaces a value that could be read.
        if field in JUDGED:
            first = block.first_text.setdefault(field, text_value[:20])
            if before is not None and value != before:
                current.unreadable.setdefault(field, f"{first}, then {text_value[:20]}")
                value = (min if field in LOWER_IS_WORSE else max)(before, value)
        setattr(current, field, value)

    for record in records:
        if record.power_draw_w is None:
            record.power_draw_w = record.instant_power_draw_w

    if not records:
        raise ParseError("no GPU records found in nvidia-smi query dump")

    return records
