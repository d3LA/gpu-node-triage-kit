"""The maintainer's rule for HW Slowdown (0x08) with no bit that names the cause.

Fewer than 3 readings in a row: watch. 3 or more: drain.

The threshold is the maintainer's floor judgment (inferred). NVIDIA does not
publish one. nvml.h says 0x08 "may be also reported during PState or clock
change", so a single reading can be harmless.
"""

import json
from pathlib import Path

import pytest

from gpu_triage.cli import main
from gpu_triage.models import THROTTLE_RANK, ThrottleClass
from gpu_triage.throttle import build_throttle_report, classify_sample, hw_slowdown_action
from gpu_triage.throttle_parser import parse_telemetry_csv

HEADER = (
    "timestamp,minute,temperature_gpu_c,temperature_mem_c,power_draw_w,"
    "power_limit_w,clocks_sm_mhz,clocks_throttle_reasons_active"
)


def _csv(masks: list[int]) -> str:
    # synthetic: 63 C and 180 MHz whenever a bit is set, full clock otherwise.
    lines = [HEADER]
    for minute, mask in enumerate(masks):
        power, clock = ("400.0", 180) if mask else ("670.0", 1980)
        lines.append(
            f"2026-12-27 11:{minute:02d}:00,{minute},63,71,{power},700.0,{clock},0x{mask:016x}"
        )
    return "\n".join(lines) + "\n"


def _windows(masks: list[int]) -> list[tuple[str, int, str | None]]:
    report = build_throttle_report(parse_telemetry_csv(_csv(masks)))
    return [
        (window.classification.value, window.duration_minutes, window.action)
        for window in report.incident_windows
    ]


def test_every_throttle_class_has_a_rank() -> None:
    assert set(THROTTLE_RANK) == set(ThrottleClass)


def test_0x08_alone_is_hw_slowdown_unknown() -> None:
    row = parse_telemetry_csv(_csv([0x08]))[0]
    assert classify_sample(row).classification == ThrottleClass.HW_SLOWDOWN_UNKNOWN


@pytest.mark.parametrize(
    ("mask", "expected"),
    [
        (0x88, ThrottleClass.HW_POWER_BRAKE),
        (0x48, ThrottleClass.THERMAL_SLOWDOWN),
        (0x68, ThrottleClass.THERMAL_SLOWDOWN),
    ],
)
def test_a_named_cause_wins_over_unknown(mask: int, expected: ThrottleClass) -> None:
    row = parse_telemetry_csv(_csv([mask]))[0]
    assert classify_sample(row).classification == expected


@pytest.mark.parametrize(
    ("readings", "action"), [(1, "WATCH"), (2, "WATCH"), (3, "DRAIN"), (4, "DRAIN")]
)
def test_action_changes_at_three_readings(readings: int, action: str) -> None:
    assert hw_slowdown_action(readings) == action


def test_blip_is_watched_and_persistent_slowdown_is_drained() -> None:
    assert _windows([0, 0x08, 0, 0]) == [("HW_SLOWDOWN_UNKNOWN", 1, "WATCH")]
    assert _windows([0, 0x08, 0x08, 0x08]) == [("HW_SLOWDOWN_UNKNOWN", 3, "DRAIN")]


def test_a_clear_reading_restarts_the_count() -> None:
    assert _windows([0x08, 0x08, 0, 0x08, 0x08]) == [
        ("HW_SLOWDOWN_UNKNOWN", 2, "WATCH"),
        ("HW_SLOWDOWN_UNKNOWN", 2, "WATCH"),
    ]


@pytest.mark.parametrize(
    ("masks", "action", "action_line"),
    [
        ([0, 0x08, 0], "WATCH", "ACTION  watch the node"),
        ([0x08, 0x08, 0x08], "DRAIN", "ACTION  drain the node"),
    ],
)
def test_cli_reports_the_action_and_exits_1(
    tmp_path: Path, capsys, masks: list[int], action: str, action_line: str
) -> None:
    csv_path = tmp_path / "telemetry.csv"
    csv_path.write_text(_csv(masks), encoding="utf-8")

    assert main(["throttle", str(csv_path)]) == 1
    out = capsys.readouterr().out
    assert "worst=HW_SLOWDOWN_UNKNOWN" in out
    assert f"action={action}" in out
    assert action_line in out
    steps = [out.index(text) for text in ("BMC SEL", "cold boot", "re-seat", "swap in")]
    assert steps == sorted(steps)

    assert main(["throttle", str(csv_path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["incident_windows"][0]["action"] == action
