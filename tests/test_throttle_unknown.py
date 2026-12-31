"""A telemetry file that does not show enough is UNKNOWN, never HEALTHY.

The maintainer's rules from 2026-12-31:

- A reading without a throttle value cannot be called healthy.
- HEALTHY needs at least 3 readings. A GPU can look fine now and slow down minutes later.
- A slowdown in the file is still an INCIDENT, however short the file is.
"""

import json
from pathlib import Path

import pytest

from gpu_triage.cli import main
from gpu_triage.models import ThrottleClass, ThrottleReport
from gpu_triage.throttle import build_throttle_report
from gpu_triage.throttle_parser import parse_telemetry_csv, parse_throttle_mask

HEADER = (
    "timestamp, index, utilization.gpu [%], temperature.gpu, power.draw [W], "
    "power.limit [W], clocks.sm [MHz], clocks_event_reasons.active"
)
CLEAN = "0x0000000000000000"
THERMAL = "0x0000000000000020"
MISSING = ["", "N/A", "[N/A]", "[Not Supported]", "[Unknown Error]", "Unknown"]


def _csv(masks: list[str], clock: int = 1980, temp: int = 60, watts: int = 650) -> str:
    # synthetic: a busy GPU at full clock, unless the test asks for something else.
    rows = [
        f"2026/12/31 10:{minute:02d}:00.000, 3, 98 %, {temp}, {watts}.00 W, 700.00 W, "
        f"{clock} MHz, {mask}"
        for minute, mask in enumerate(masks)
    ]
    return "\n".join([HEADER, *rows]) + "\n"


def _report(masks: list[str], **row: int) -> ThrottleReport:
    return build_throttle_report(parse_telemetry_csv(_csv(masks, **row)))


@pytest.mark.parametrize("text", MISSING)
def test_a_missing_throttle_value_is_not_zero(text: str) -> None:
    assert parse_throttle_mask(text) is None


@pytest.mark.parametrize("text", ["0", "None", "Not Active", CLEAN])
def test_no_active_reason_is_zero(text: str) -> None:
    """nvml.h calls the value 0 "None": the clocks run as high as they can."""
    assert parse_throttle_mask(text) == 0


@pytest.mark.parametrize("text", MISSING)
def test_one_missing_value_makes_a_clean_file_unknown(text: str) -> None:
    report = _report([CLEAN, CLEAN, text, CLEAN, CLEAN])
    assert report.verdict == "UNKNOWN"
    assert report.worst_classification == ThrottleClass.UNKNOWN
    assert report.summary_counts["UNKNOWN"] == 1
    assert report.incident_windows == []


@pytest.mark.parametrize(
    ("readings", "verdict"), [(1, "UNKNOWN"), (2, "UNKNOWN"), (3, "HEALTHY"), (4, "HEALTHY")]
)
def test_healthy_needs_three_readings(readings: int, verdict: str) -> None:
    assert _report([CLEAN] * readings).verdict == verdict


@pytest.mark.parametrize("masks", [[THERMAL], [CLEAN, THERMAL], ["N/A", THERMAL, "N/A"]])
def test_a_slowdown_still_wins(masks: list[str]) -> None:
    report = _report(masks)
    assert report.verdict == "INCIDENT"
    assert report.worst_classification == ThrottleClass.THERMAL_SLOWDOWN


def test_a_slow_clock_is_found_without_a_throttle_value() -> None:
    report = _report(["N/A"], clock=507, watts=300)
    assert report.worst_classification == ThrottleClass.SLOW_CLOCK_UNKNOWN


def test_heat_is_found_without_a_throttle_value() -> None:
    report = _report(["N/A"], clock=1395, temp=88, watts=488)
    assert report.worst_classification == ThrottleClass.THERMAL_SLOWDOWN


@pytest.mark.parametrize(
    ("masks", "expected"),
    [
        ([CLEAN], "1 reading in this file. HEALTHY needs at least 3"),
        ([CLEAN, "N/A", CLEAN, CLEAN], "1 of 4 readings has no throttle value"),
        (["N/A", "N/A", CLEAN], "2 of 3 readings have no throttle value"),
    ],
)
def test_the_report_says_why_and_what_to_do(
    masks: list[str], expected: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "gpu3.csv"
    path.write_text(_csv(masks), encoding="utf-8")
    assert main(["throttle", str(path)]) == 3
    out = capsys.readouterr().out
    assert out.startswith("THROTTLE  UNKNOWN  worst=UNKNOWN")
    assert expected in out
    assert "ACTION  take more readings" in out
    assert "retain this CSV as the healthy baseline" not in out


def test_json_shows_the_missing_value_as_null(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "gpu3.csv"
    path.write_text(_csv([CLEAN, "N/A", CLEAN]), encoding="utf-8")
    assert main(["throttle", str(path), "--json"]) == 3
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "UNKNOWN"
    assert [sample["throttle_mask"] for sample in payload["samples"]] == [0, None, 0]
    assert list(payload["triage_steps"]) == ["UNKNOWN"]
