"""The maintainer's rule for a slow clock with no flag that explains it.

Slow means below half of the full clock.

- Idle, or set on purpose: healthy.
- No load reading: watch, and capture again with utilization.gpu.
- Busy: watch below 3 readings in a row, drain at 3 or more.

Real case behind it: DGX Spark units ran near 507 MHz at 96% utilization with no
reason set. https://forums.developer.nvidia.com/t/investigating-513mhz-cap-for-gpu/361296
"""

import json
from pathlib import Path

import pytest

from gpu_triage.cli import main
from gpu_triage.errors import ParseError
from gpu_triage.models import ThrottleClass
from gpu_triage.throttle import build_throttle_report, classify_sample
from gpu_triage.throttle_parser import parse_telemetry_csv

HEADER = (
    "timestamp, index, utilization.gpu [%], temperature.gpu, power.draw [W], "
    "power.limit [W], clocks.sm [MHz], clocks_throttle_reasons.active"
)
SLOW = 507
FULL = 1980


def _line(minute: int, load: str, clock: int, mask: int = 0, gpu: int = 3) -> str:
    # synthetic: 60 C and 300 W, so no thermal or power cap signature.
    return (
        f"2026/12/27 10:{minute:02d}:00.000, {gpu}, {load}, 60, 300.00 W, 700.00 W, "
        f"{clock} MHz, 0x{mask:016x}"
    )


def _csv(readings: list[tuple[str, int]], mask: int = 0) -> str:
    rows = [_line(i, load, clock, mask) for i, (load, clock) in enumerate(readings)]
    return "\n".join([HEADER, *rows]) + "\n"


def _classify(load: str, clock: int, mask: int = 0) -> ThrottleClass:
    return classify_sample(parse_telemetry_csv(_csv([(load, clock)], mask))[0]).classification


def _windows(readings: list[tuple[str, int]]) -> list[tuple[str, int, str | None]]:
    report = build_throttle_report(parse_telemetry_csv(_csv(readings)))
    return [
        (window.classification.value, window.duration_minutes, window.action)
        for window in report.incident_windows
    ]


def test_busy_and_slow_with_no_flag_is_not_healthy() -> None:
    assert _classify("96 %", SLOW) == ThrottleClass.SLOW_CLOCK_UNKNOWN


def test_idle_gpu_is_allowed_to_be_slow() -> None:
    assert _classify("0 %", SLOW) == ThrottleClass.HEALTHY


@pytest.mark.parametrize("mask", [0x01, 0x02])
def test_idle_flag_or_clock_set_on_purpose_is_healthy(mask: int) -> None:
    assert _classify("[N/A]", SLOW, mask) == ThrottleClass.HEALTHY


@pytest.mark.parametrize(
    ("clock", "expected"),
    [(989, ThrottleClass.SLOW_CLOCK_UNKNOWN), (990, ThrottleClass.HEALTHY)],
)
def test_slow_means_below_half_of_full_clock(clock: int, expected: ThrottleClass) -> None:
    assert _classify("96 %", clock) == expected


@pytest.mark.parametrize(
    ("load", "expected"),
    [("49 %", ThrottleClass.HEALTHY), ("50 %", ThrottleClass.SLOW_CLOCK_UNKNOWN)],
)
def test_busy_starts_at_half_load(load: str, expected: ThrottleClass) -> None:
    assert _classify(load, SLOW) == expected


@pytest.mark.parametrize(
    ("mask", "expected"),
    [
        (0x88, ThrottleClass.HW_POWER_BRAKE),
        (0x20, ThrottleClass.THERMAL_SLOWDOWN),
        (0x08, ThrottleClass.HW_SLOWDOWN_UNKNOWN),
        (0x04, ThrottleClass.SW_POWER_CAP),
    ],
)
def test_a_flag_that_explains_it_wins(mask: int, expected: ThrottleClass) -> None:
    assert _classify("96 %", SLOW, mask) == expected


def test_watch_below_three_busy_readings_and_drain_at_three() -> None:
    busy = ("96 %", SLOW)
    assert _windows([busy] * 2) == [("SLOW_CLOCK_UNKNOWN", 2, "WATCH")]
    assert _windows([busy] * 3) == [("SLOW_CLOCK_UNKNOWN", 3, "DRAIN")]


def test_a_full_speed_reading_restarts_the_count() -> None:
    busy, good = ("96 %", SLOW), ("96 %", FULL)
    assert _windows([busy, busy, good, busy, busy]) == [
        ("SLOW_CLOCK_UNKNOWN", 2, "WATCH"),
        ("SLOW_CLOCK_UNKNOWN", 2, "WATCH"),
    ]


def test_without_a_load_reading_it_never_drains() -> None:
    assert _windows([("[N/A]", SLOW)] * 5) == [("SLOW_CLOCK_UNKNOWN", 5, "WATCH")]


def test_only_busy_readings_in_a_row_count_toward_a_drain() -> None:
    busy, unknown = ("96 %", SLOW), ("[N/A]", SLOW)
    assert _windows([busy, busy, unknown, busy]) == [("SLOW_CLOCK_UNKNOWN", 4, "WATCH")]


def test_missing_load_column_is_watched_and_asks_for_it(tmp_path: Path, capsys) -> None:
    path = tmp_path / "old_capture.csv"
    path.write_text(
        "timestamp, temperature.gpu, power.draw [W], power.limit [W], clocks.sm [MHz], "
        "clocks_throttle_reasons.active\n"
        "2026/12/27 10:00:00.000, 60, 300.00 W, 700.00 W, 507 MHz, 0x0000000000000000\n",
        encoding="utf-8",
    )
    assert main(["throttle", str(path)]) == 1
    out = capsys.readouterr().out
    assert "action=WATCH" in out
    assert "capture again with utilization.gpu" in out


def test_cli_drains_and_orders_the_checks(tmp_path: Path, capsys) -> None:
    path = tmp_path / "telemetry.csv"
    path.write_text(_csv([("96 %", SLOW)] * 3), encoding="utf-8")

    assert main(["throttle", str(path)]) == 1
    out = capsys.readouterr().out
    assert "worst=SLOW_CLOCK_UNKNOWN" in out
    assert "ACTION  drain the node; the slow clock persisted" in out
    steps = [out.index(text) for text in ("-lgc", "BMC SEL", "cold boot", "re-seat", "swap in")]
    assert steps == sorted(steps)

    assert main(["throttle", str(path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["incident_windows"][0]["action"] == "DRAIN"
    assert payload["samples"][0]["utilization_gpu_pct"] == 96


def test_drain_is_not_hidden_by_a_worse_class_that_only_needs_watching(
    tmp_path: Path, capsys
) -> None:
    rows = [_line(i, "96 %", SLOW) for i in range(3)]
    rows += [_line(3, "96 %", FULL), _line(4, "96 %", 450, 0x08)]
    path = tmp_path / "telemetry.csv"
    path.write_text("\n".join([HEADER, *rows]) + "\n", encoding="utf-8")
    main(["throttle", str(path)])
    out = capsys.readouterr().out
    assert "worst=HW_SLOWDOWN_UNKNOWN" in out
    assert "ACTION  drain the node; the slow clock persisted" in out


def test_a_file_with_several_gpus_is_refused(tmp_path: Path, capsys) -> None:
    # One reading each from 8 GPUs is not 8 readings in a row from one GPU.
    text = "\n".join([HEADER, *(_line(0, "96 %", 450, 0x08, gpu=g) for g in range(8))]) + "\n"
    with pytest.raises(ParseError, match="one GPU"):
        parse_telemetry_csv(text)
    path = tmp_path / "all_gpus.csv"
    path.write_text(text, encoding="utf-8")
    assert main(["throttle", str(path)]) == 2
    assert "nvidia-smi -i" in capsys.readouterr().err
