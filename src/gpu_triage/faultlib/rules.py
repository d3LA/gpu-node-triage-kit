"""Hardware rules every fault has to obey, each with its source."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterator

from gpu_triage.faultlib.generate import Reading, fault_readings, topology_links
from gpu_triage.faultlib.schema import EVENT_BITS

NVML_REASONS = (
    "https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlClocksEventReasons.html"
)
NVML_HEADER = "https://github.com/NVIDIA/go-nvml/blob/main/gen/nvml/nvml.h"
NVIDIA_SMI = "https://docs.nvidia.com/deploy/nvidia-smi/index.html"

HW_SLOWDOWN = EVENT_BITS["HW_SLOWDOWN"]
HW_THERMAL = EVENT_BITS["HW_THERMAL_SLOWDOWN"]
HW_BRAKE = EVENT_BITS["HW_POWER_BRAKE_SLOWDOWN"]
SW_THERMAL = EVENT_BITS["SW_THERMAL_SLOWDOWN"]
SAME_NUMA_LINKS = {"NODE", "PHB", "PXB", "PIX"}
KNOWN_LINKS = {"X", "SYS"} | SAME_NUMA_LINKS

Facts = dict[str, float]
Links = dict[str, dict[str, str]]


@dataclass(frozen=True)
class ReadingRule:
    """A rule for one line of telemetry. It is broken when the check returns True."""

    id: str
    text: str
    label: str
    source: str
    broken: Callable[[Reading, Facts], bool]


READING_RULES = [
    ReadingRule(
        "hw-cause-sets-hw-slowdown",
        "HW Thermal Slowdown or HW Power Brake always comes with HW Slowdown",
        "documented",
        NVIDIA_SMI,
        lambda r, f: bool(r.mask & (HW_THERMAL | HW_BRAKE)) and not r.mask & HW_SLOWDOWN,
    ),
    ReadingRule(
        "hw-slowdown-halves-clock",
        "A HW slowdown cuts the clock to half of the full clock or less",
        # documented: "a factor of 2 or more". inferred: measured from the full clock.
        "inferred",
        NVML_REASONS,
        lambda r, f: bool(r.mask & (HW_SLOWDOWN | HW_THERMAL | HW_BRAKE))
        and r.clocks_sm_mhz > f["full_clock_mhz"] / 2,
    ),
    ReadingRule(
        "slow-clock-needs-a-reason",
        "Under load, a clock below full speed has at least one reason set",
        # documented: no reason set means clocks are as high as possible.
        # Real exception: DGX Spark units ran near 507 MHz under load with no reason set.
        # https://forums.developer.nvidia.com/t/investigating-513mhz-cap-for-gpu/361296
        "inferred",
        NVML_REASONS,
        lambda r, f: r.mask == 0 and r.clocks_sm_mhz < f["full_clock_mhz"],
    ),
    ReadingRule(
        "sw-thermal-above-max-operating-temp",
        "SW Thermal Slowdown needs a GPU above its maximum operating temperature",
        # documented: the GPU or its memory. inferred: checked on the GPU alone, because
        # definitions have no memory temperature. A memory fault would need one first.
        "inferred",
        NVML_HEADER,
        lambda r, f: bool(r.mask & SW_THERMAL)
        and r.temperature_gpu_c <= f["max_operating_temp_c"],
    ),
    ReadingRule(
        "hw-thermal-at-slowdown-temp",
        "HW Thermal Slowdown needs a GPU at or above its slowdown temperature",
        "documented",
        NVML_HEADER,
        lambda r, f: bool(r.mask & HW_THERMAL) and r.temperature_gpu_c < f["slowdown_temp_c"],
    ),
    ReadingRule(
        "power-within-limit",
        "Average power stays at or below the limit, and the limit stays within the GPU maximum",
        # Real power can pass the limit for a moment. These are 1-minute readings.
        "inferred",
        NVML_REASONS,
        lambda r, f: not r.power_draw_w <= r.power_limit_w <= f["max_power_limit_w"],
    ),
]


def reading_errors(name: str, readings: list[Reading], facts: Facts) -> Iterator[str]:
    for rule in READING_RULES:
        for i, reading in enumerate(readings):
            if rule.broken(reading, facts):
                yield (
                    f"{name}: breaks {rule.id} at sample {i}: {rule.text} "
                    f"(mask 0x{reading.mask:02x}, {reading.clocks_sm_mhz:.0f} MHz, "
                    f"{reading.temperature_gpu_c:.0f} C, {reading.power_draw_w:.1f} W)"
                )
                break


def topology_errors(name: str, links: Links) -> Iterator[str]:
    """A link is one physical path, so the whole matrix has to agree with itself."""
    missing = sorted({b for row in links.values() for b in row} - set(links))
    if missing:
        yield f"{name}: no row for {', '.join(missing)}"
        return
    for a, row in links.items():
        for b, link in row.items():
            if (a == b) != (link == "X"):
                yield f"{name}: {a} to {b} reads {link}, and only a device to itself reads X"
            if link not in KNOWN_LINKS and not (link[:2] == "NV" and link[2:].isdigit()):
                yield f"{name}: {a} to {b} has unknown link type {link!r}"
            if a < b and links[b][a] != link:
                yield f"{name}: {a} to {b} reads {link} but {b} to {a} reads {links[b][a]}"
            # documented: SYS crosses NUMA nodes and the other PCIe links do not (nvidia-smi).
            # So two devices that share a NUMA node with a third cannot read SYS to each other.
            if a < b and link == "SYS":
                for c in links:
                    if {links[a][c], links[b][c]} <= SAME_NUMA_LINKS:
                        yield (
                            f"{name}: {a} to {b} reads SYS, but both are on the same "
                            f"NUMA node as {c}"
                        )
                        break


def fault_rule_errors(platform: dict[str, Any], fault: dict[str, Any]) -> Iterator[str]:
    if fault["kind"] == "topology":
        yield from topology_errors(fault["id"], topology_links(platform, fault))
        return
    facts = {name: fact["value"] for name, fact in platform["facts"].items()}
    yield from reading_errors(fault["id"], fault_readings(fault), facts)
