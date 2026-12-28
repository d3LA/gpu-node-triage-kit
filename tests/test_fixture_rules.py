"""Check the Day 2 fixtures against NVIDIA's documented clock-event rules.

The classifier tests prove the code agrees with the fixtures. These tests prove
the fixtures agree with the hardware documentation.

Sources:
- nvml.h, group nvmlClocksEventReasons:
  https://github.com/NVIDIA/go-nvml/blob/main/gen/nvml/nvml.h
- nvidia-smi manual, "Clocks Event Reasons":
  https://docs.nvidia.com/deploy/nvidia-smi/index.html
"""

from pathlib import Path

import pytest

from gpu_triage.models import TelemetryRow
from gpu_triage.throttle_parser import parse_telemetry_csv

DAY2_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "day2_throttle"
DAY2_CSVS = sorted(DAY2_DIR.glob("*.csv"))

# documented: bit values from nvml.h.
HW_SLOWDOWN = 0x08
HW_THERMAL_SLOWDOWN = 0x40
HW_POWER_BRAKE_SLOWDOWN = 0x80

# synthetic: the full SM clock these under-load fixtures were written around.
FULL_CLOCK_MHZ = 1980
# derived: 1980 / 2 = 990. nvml.h says each HW slowdown reduces the core clocks
# "by a factor of 2 or more".
# inferred: NVIDIA does not name the reference clock. Using the full clock is
# our reading.
MAX_HW_SLOWDOWN_CLOCK_MHZ = FULL_CLOCK_MHZ // 2


def _describe(rows: list[TelemetryRow]) -> str:
    return "\n".join(
        f"  line {row.source_line}: mask 0x{row.throttle_mask:02x}, "
        f"{row.clocks_sm_mhz} MHz, {row.temperature_gpu_c:.0f} C"
        for row in rows
    )


def test_day2_fixtures_are_found() -> None:
    assert len(DAY2_CSVS) >= 3


@pytest.mark.parametrize("csv_path", DAY2_CSVS, ids=lambda path: path.name)
def test_specific_hw_bit_always_comes_with_hw_slowdown(csv_path: Path) -> None:
    # documented: the nvidia-smi manual says HW Slowdown is active if either
    # HW Thermal Slowdown or HW Power Brake is active.
    specific = HW_THERMAL_SLOWDOWN | HW_POWER_BRAKE_SLOWDOWN
    bad = [
        row
        for row in parse_telemetry_csv(csv_path.read_text(encoding="utf-8"))
        if row.throttle_mask & specific and not row.throttle_mask & HW_SLOWDOWN
    ]
    assert not bad, f"0x40 or 0x80 without 0x08:\n{_describe(bad)}"


@pytest.mark.parametrize("csv_path", DAY2_CSVS, ids=lambda path: path.name)
def test_hw_slowdown_at_least_halves_the_clock(csv_path: Path) -> None:
    any_hw = HW_SLOWDOWN | HW_THERMAL_SLOWDOWN | HW_POWER_BRAKE_SLOWDOWN
    bad = [
        row
        for row in parse_telemetry_csv(csv_path.read_text(encoding="utf-8"))
        if row.throttle_mask & any_hw
        and row.clocks_sm_mhz > MAX_HW_SLOWDOWN_CLOCK_MHZ
    ]
    assert not bad, (
        f"HW slowdown above {MAX_HW_SLOWDOWN_CLOCK_MHZ} MHz:\n{_describe(bad)}"
    )


@pytest.mark.parametrize("csv_path", DAY2_CSVS, ids=lambda path: path.name)
def test_empty_mask_means_full_clock(csv_path: Path) -> None:
    # documented: nvml.h defines mask 0x0 as "Clocks are as high as possible".
    # inferred: under load that means the full clock used by these fixtures.
    bad = [
        row
        for row in parse_telemetry_csv(csv_path.read_text(encoding="utf-8"))
        if row.throttle_mask == 0 and row.clocks_sm_mhz < FULL_CLOCK_MHZ
    ]
    assert not bad, f"mask 0x0 below {FULL_CLOCK_MHZ} MHz:\n{_describe(bad)}"
