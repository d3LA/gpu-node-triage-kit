"""Turn fault definitions into the output an operator would see."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from gpu_triage.faultlib.schema import EVENT_BITS, load

LAB_HEADER = (
    "timestamp,minute,temperature_gpu_c,temperature_mem_c,power_draw_w,"
    "power_limit_w,clocks_sm_mhz,clocks_throttle_reasons_active"
)
NVIDIA_SMI_HEADER = (
    "timestamp, temperature.gpu, power.draw [W], power.limit [W], "
    "clocks.sm [MHz], clocks_throttle_reasons.active"
)
TOPOLOGY_LEGEND = """
Legend:
  X    = Self
  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
  NODE = Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node
  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
  PXB  = Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
  PIX  = Connection traversing at most a single PCIe bridge
  NV#  = Connection traversing a bonded set of # NVLinks

NIC Legend:
"""


@dataclass
class Reading:
    temperature_gpu_c: float
    power_draw_w: float
    power_limit_w: float
    clocks_sm_mhz: float
    mask: int


def ramp(start: float, end: float, count: int) -> list[float]:
    """Spread values evenly from start to end."""
    if count == 1:
        return [start]
    return [start + (end - start) * i / (count - 1) for i in range(count)]


def signal_values(signal: dict[str, Any], count: int) -> list[float]:
    if "start" in signal:
        return ramp(signal["start"], signal["end"], count)
    value = signal["value"]
    if not isinstance(value, list):
        return [value] * count
    if len(value) != count:
        raise ValueError(f"{signal['field']} has {len(value)} values for {count} samples")
    return value


def fault_readings(fault: dict[str, Any]) -> list[Reading]:
    signals = {signal["field"]: signal for signal in fault["signals"]}
    mask = sum(EVENT_BITS[name] for name in signals.pop("event_reasons")["value"])
    columns = {name: signal_values(sig, fault["samples"]) for name, sig in signals.items()}
    return [
        Reading(mask=mask, **{name: values[i] for name, values in columns.items()})
        for i in range(fault["samples"])
    ]


def healthy_readings(platform: dict[str, Any], count: int, first: int) -> list[Reading]:
    """Repeat the healthy pattern, starting at the given minute of the timeline."""
    facts, samples = platform["facts"], platform["healthy_samples"]
    temps, power = samples["temperature_gpu_c"], samples["power_draw_w"]
    return [
        Reading(
            temperature_gpu_c=temps[i % len(temps)],
            power_draw_w=power[i % len(power)],
            power_limit_w=facts["max_power_limit_w"]["value"],
            clocks_sm_mhz=facts["full_clock_mhz"]["value"],
            mask=0,
        )
        for i in range(first, first + count)
    ]


def timeline(
    platform: dict[str, Any], faults: dict[str, dict], segments: list[dict[str, Any]]
) -> list[Reading]:
    readings: list[Reading] = []
    for segment in segments:
        if "fault" in segment:
            rows = fault_readings(faults[segment["fault"]])
            rows = rows[-segment.get("last", len(rows)) :]
        else:
            rows = healthy_readings(platform, segment["healthy"], first=len(readings))
            if "temperature_gpu_c" in segment:
                temps = ramp(*segment["temperature_gpu_c"], len(rows))
                for row, temp in zip(rows, temps):
                    row.temperature_gpu_c = temp
        readings.extend(rows)
    return readings


def render_lab_csv(readings: list[Reading], start: str, memory_offset_c: int) -> str:
    first = datetime.fromisoformat(start)
    lines = [LAB_HEADER]
    for minute, row in enumerate(readings):
        temp = round(row.temperature_gpu_c)
        lines.append(
            f"{first + timedelta(minutes=minute)},{minute},{temp},{temp + memory_offset_c},"
            f"{row.power_draw_w:.1f},{row.power_limit_w:.1f},{round(row.clocks_sm_mhz)},"
            f"0x{row.mask:016x}"
        )
    return "\n".join(lines) + "\n"


def render_nvidia_smi_csv(readings: list[Reading], start: str) -> str:
    first = datetime.fromisoformat(start)
    lines = [NVIDIA_SMI_HEADER]
    for minute, row in enumerate(readings):
        stamp = (first + timedelta(minutes=minute)).strftime("%Y/%m/%d %H:%M:%S.000")
        lines.append(
            f"{stamp}, {round(row.temperature_gpu_c)}, {row.power_draw_w:.2f} W, "
            f"{row.power_limit_w:.2f} W, {round(row.clocks_sm_mhz)} MHz, 0x{row.mask:016x}"
        )
    return "\n".join(lines) + "\n"


def topology_links(
    platform: dict[str, Any], fault: dict[str, Any] | None = None
) -> dict[str, dict[str, str]]:
    """Build the healthy 8-GPU, 8-NIC matrix, then apply the fault in both directions."""
    devices = [f"{kind}{i}" for kind in ("GPU", "NIC") for i in range(8)]

    def link(a: str, b: str) -> str:
        if a == b:
            return "X"
        if a[:3] == b[:3] == "GPU":
            return platform["facts"]["gpu_link"]["value"]
        if a[:3] != b[:3] and a[3:] == b[3:]:
            return "PIX"
        same_numa_node = (int(a[3:]) < 4) == (int(b[3:]) < 4)
        return "NODE" if same_numa_node else "SYS"

    links = {a: {b: link(a, b) for b in devices} for a in devices}
    for signal in fault["signals"] if fault else []:
        change = signal["value"]
        links[change["a"]][change["b"]] = change["link"]
        links[change["b"]][change["a"]] = change["link"]
    return links


def render_topology(links: dict[str, dict[str, str]]) -> str:
    def cell(text: str) -> str:
        return f"{' X' if text == 'X' else text:<8}"

    lines = [" " * 8 + "".join(f"{name:<8}" for name in links) + "CPU Affinity    NUMA Affinity"]
    for name, row in links.items():
        line = f"{name:<8}" + "".join(cell(link) for link in row.values())
        if name.startswith("GPU"):
            cpus, numa = ("0-55", 0) if int(name[3:]) < 4 else ("56-111", 1)
            line += f"{cpus:<16}{numa}"
        lines.append(line.rstrip())
    nics = [name for name in links if name.startswith("NIC")]
    legend = "".join(f"  {name}: mlx5_{name[3:]}\n" for name in nics)
    return "\n".join(lines) + "\n" + TOPOLOGY_LEGEND + legend


def observed_output(platform: dict[str, Any], fault: dict[str, Any]) -> str:
    """Return only what the tool prints. The fault name never appears in it."""
    if fault["kind"] == "topology":
        return render_topology(topology_links(platform, fault))
    segments = [{"healthy": 2}, {"fault": fault["id"]}, {"healthy": 2}]
    readings = timeline(platform, {fault["id"]: fault}, segments)
    return render_nvidia_smi_csv(readings, "2026-12-27 10:00:00")


def build_fixtures(
    root: Path, platforms: dict[str, dict], faults: dict[str, dict]
) -> dict[str, str]:
    """Return the text of every generated fixture, keyed by its path in the repo."""
    plan = load(root / "fixtures.json")
    platform = platforms[plan["platform"]]
    output: dict[str, str] = {}
    for path, spec in plan["files"].items():
        if spec["format"] == "topology":
            fault = faults[spec["fault"]] if "fault" in spec else None
            output[path] = render_topology(topology_links(platform, fault))
            continue
        readings = timeline(platform, faults, spec["segments"])
        if spec["format"] == "lab_csv":
            offset = platform["facts"]["memory_temp_offset_c"]["value"]
            output[path] = render_lab_csv(readings, spec["start"], offset)
        else:
            output[path] = render_nvidia_smi_csv(readings, spec["start"])
    return output
