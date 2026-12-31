"""Parse 1-minute nvidia-smi GPU telemetry CSV dumps."""

from __future__ import annotations

import csv
import io
import re

from gpu_triage.errors import ParseError
from gpu_triage.models import TelemetryRow

FLOAT_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
HEX_RE = re.compile(r"0x[0-9A-Fa-f]+")
UNIT_SUFFIX_RE = re.compile(r"\s*\[[^\]]+\]\s*$")

HEADER_ALIASES = {
    "timestamp": "timestamp",
    "minute": "minute",
    "index": "index",
    "gpu_index": "index",
    "utilization.gpu": "utilization_gpu_pct",
    "utilization_gpu": "utilization_gpu_pct",
    "utilization_gpu_pct": "utilization_gpu_pct",
    "temperature_gpu_c": "temperature_gpu_c",
    "temperature_gpu": "temperature_gpu_c",
    "temperature.gpu": "temperature_gpu_c",
    "gpu_temp_c": "temperature_gpu_c",
    "temperature_mem_c": "temperature_mem_c",
    "temperature_memory": "temperature_mem_c",
    "temperature.memory": "temperature_mem_c",
    "memory_temp_c": "temperature_mem_c",
    "power_draw_w": "power_draw_w",
    "power_draw": "power_draw_w",
    "power.draw": "power_draw_w",
    "power_limit_w": "power_limit_w",
    "power_limit": "power_limit_w",
    "power.limit": "power_limit_w",
    "clocks_sm_mhz": "clocks_sm_mhz",
    "clocks_sm": "clocks_sm_mhz",
    "clocks.sm": "clocks_sm_mhz",
    "clocks.current.sm": "clocks_sm_mhz",
    "clocks_throttle_reasons_active": "clocks_throttle_reasons_active",
    "clocks_throttle_reasons.active": "clocks_throttle_reasons_active",
    "clocks_event_reasons_active": "clocks_throttle_reasons_active",
    "clocks_event_reasons.active": "clocks_throttle_reasons_active",
}

REQUIRED_FIELDS = (
    "temperature_gpu_c",
    "power_draw_w",
    "power_limit_w",
    "clocks_sm_mhz",
    "clocks_throttle_reasons_active",
)


def _normalize_header(name: str) -> str:
    token = UNIT_SUFFIX_RE.sub("", name.strip().lower())
    token = token.replace(" ", "_")
    return HEADER_ALIASES.get(token, token)


def _parse_float(value: str, field: str, line_no: int) -> float:
    text = value.strip()
    if not text or text.upper() in {"N/A", "[N/A]", "UNKNOWN", "NONE"}:
        raise ParseError(f"line {line_no}: missing {field}")
    match = FLOAT_RE.search(text.replace(",", ""))
    if not match:
        raise ParseError(f"line {line_no}: cannot parse {field} from {value!r}")
    return float(match.group(0))


def _parse_int(value: str, field: str, line_no: int) -> int:
    return int(round(_parse_float(value, field, line_no)))


def _parse_load(value: str, line_no: int) -> float | None:
    """GPU load in percent, or None when the capture has no usable reading."""
    text = value.strip()
    if not text or text.strip("[]").upper() in {"N/A", "NOT SUPPORTED", "UNKNOWN", "NONE"}:
        return None
    return _parse_float(text, "utilization_gpu_pct", line_no)


def parse_throttle_mask(reasons: str) -> int | None:
    """Extract the NVML clocks-throttle bitmask from hex and/or reason names.

    None means the reading has no usable value, which is not the same as "no reason active".
    """
    text = reasons.strip()
    # documented: nvml.h calls the value 0 "None".
    if text.lower() in {"none", "not active"}:
        return 0

    mask = 0
    hex_match = HEX_RE.search(text)
    number = hex_match is not None or re.fullmatch(r"\d+", text) is not None
    if hex_match:
        mask |= int(hex_match.group(0), 16)
    elif number:
        mask |= int(text, 10)

    lowered = text.lower().replace(" ", "_")
    if "hw_power_brake" in lowered or "hw_power_brake_slowdown" in lowered:
        mask |= 0x80
    if "hw_slowdown" in lowered:
        mask |= 0x08
    if "hw_thermal_slowdown" in lowered:
        mask |= 0x40
    if "sw_thermal_slowdown" in lowered:
        mask |= 0x20
    if "thermal_slowdown" in lowered and (mask & 0x60) == 0:
        mask |= 0x60
    if "sw_power_cap" in lowered:
        mask |= 0x04
    return mask if number or mask else None


def parse_telemetry_csv(text: str) -> list[TelemetryRow]:
    """Parse lab CSV or raw `nvidia-smi --query-gpu=... --format=csv` telemetry."""
    if not text or not text.strip():
        raise ParseError("empty GPU telemetry CSV")

    stripped = text.lstrip("\ufeff")
    reader = csv.reader(io.StringIO(stripped))
    try:
        raw_header = next(reader)
    except StopIteration as exc:
        raise ParseError("empty GPU telemetry CSV") from exc

    headers = [_normalize_header(col) for col in raw_header]
    if not any(headers):
        raise ParseError("GPU telemetry CSV is missing a header row")

    index = {name: i for i, name in enumerate(headers) if name}
    missing = [field for field in REQUIRED_FIELDS if field not in index]
    if missing:
        raise ParseError(
            "GPU telemetry CSV missing columns: " + ", ".join(missing)
        )
    if "timestamp" not in index and "minute" not in index:
        raise ParseError("GPU telemetry CSV missing columns: timestamp or minute")

    rows: list[TelemetryRow] = []
    gpus: set[str] = set()
    for line_no, raw in enumerate(reader, start=2):
        if not raw or all(not cell.strip() for cell in raw):
            continue
        if len(raw) < len(headers):
            raw = raw + [""] * (len(headers) - len(raw))

        def cell(field: str) -> str:
            pos = index.get(field)
            if pos is None or pos >= len(raw):
                return ""
            return raw[pos]

        gpu = cell("index").strip()
        if gpu:
            gpus.add(gpu)
        if len(gpus) > 1:
            raise ParseError(
                f"line {line_no}: found GPUs {', '.join(sorted(gpus))}, but this report reads "
                "one GPU at a time. Capture one GPU with `nvidia-smi -i <index>`"
            )

        timestamp = cell("timestamp").strip()
        minute_text = cell("minute").strip()
        if minute_text:
            minute = _parse_int(minute_text, "minute", line_no)
        else:
            minute = len(rows)

        mem_text = cell("temperature_mem_c").strip()
        mem_temp = (
            _parse_float(mem_text, "temperature_mem_c", line_no) if mem_text else None
        )
        reasons = cell("clocks_throttle_reasons_active").strip()
        rows.append(
            TelemetryRow(
                timestamp=timestamp,
                minute=minute,
                temperature_gpu_c=_parse_float(
                    cell("temperature_gpu_c"), "temperature_gpu_c", line_no
                ),
                temperature_mem_c=mem_temp,
                power_draw_w=_parse_float(cell("power_draw_w"), "power_draw_w", line_no),
                power_limit_w=_parse_float(
                    cell("power_limit_w"), "power_limit_w", line_no
                ),
                clocks_sm_mhz=_parse_int(cell("clocks_sm_mhz"), "clocks_sm_mhz", line_no),
                clocks_throttle_reasons_active=reasons,
                throttle_mask=parse_throttle_mask(reasons),
                source_line=line_no,
                utilization_gpu_pct=_parse_load(cell("utilization_gpu_pct"), line_no),
            )
        )

    if not rows:
        raise ParseError("no telemetry samples found in GPU CSV")
    return rows
