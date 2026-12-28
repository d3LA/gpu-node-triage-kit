from gpu_triage.models import TelemetryRow, ThrottleClass
from gpu_triage.throttle import (
    build_throttle_report,
    classify_sample,
    classify_samples,
    clock_slowdown_pct,
    group_incident_windows,
)
from gpu_triage.throttle_parser import parse_telemetry_csv


def _row(
    minute: int,
    *,
    temp: float = 61,
    power: float = 670,
    limit: float = 700,
    clock: int = 1980,
    reasons: str = "0x0000000000000000",
    mask: int | None = None,
) -> TelemetryRow:
    from gpu_triage.throttle_parser import parse_throttle_mask

    return TelemetryRow(
        timestamp=f"2026-12-27 10:{minute:02d}:00",
        minute=minute,
        temperature_gpu_c=temp,
        temperature_mem_c=temp + 8,
        power_draw_w=power,
        power_limit_w=limit,
        clocks_sm_mhz=clock,
        clocks_throttle_reasons_active=reasons,
        throttle_mask=parse_throttle_mask(reasons) if mask is None else mask,
        source_line=minute + 2,
    )


def test_healthy_baseline_row() -> None:
    sample = classify_sample(_row(0))
    assert sample.classification == ThrottleClass.HEALTHY


def test_hw_power_brake_outranks_other_reasons() -> None:
    sample = classify_sample(
        _row(3, temp=63, power=412, clock=210, reasons="HW_Slowdown|HW_Power_Brake_Slowdown (0x0000000000000088)")
    )
    assert sample.classification == ThrottleClass.HW_POWER_BRAKE
    assert any("PWR_BRK#" in reason for reason in sample.reasons)


def test_hw_slowdown_alone_is_never_healthy() -> None:
    # HW Slowdown (0x08) with no bit that names the cause.
    # The maintainer's rule decides the verdict. This only pins what it cannot be.
    sample = classify_sample(
        _row(3, temp=63, power=400, clock=180, reasons="0x0000000000000008")
    )
    assert sample.classification != ThrottleClass.HEALTHY


def test_thermal_slowdown_from_bitmask() -> None:
    sample = classify_sample(
        _row(
            34,
            temp=84,
            power=488,
            clock=1395,
            reasons="SW_Thermal_Slowdown (0x0000000000000020)",
        )
    )
    assert sample.classification == ThrottleClass.THERMAL_SLOWDOWN


def test_hw_thermal_slowdown_from_bitmask() -> None:
    # synthetic: 0x68 = SW thermal + HW thermal + HW Slowdown, at half clock or less.
    sample = classify_sample(_row(34, temp=88, power=300, clock=900, reasons="0x68"))
    assert sample.classification == ThrottleClass.THERMAL_SLOWDOWN
    assert "HW_Thermal_Slowdown active" in sample.reasons


def test_thermal_slowdown_heuristic_without_bitmask() -> None:
    sample = classify_sample(_row(21, temp=86, power=500, clock=1500, reasons="0x0"))
    assert sample.classification == ThrottleClass.THERMAL_SLOWDOWN
    joined = " ".join(sample.reasons)
    assert "slowdown temp 85 C" in joined
    assert "well below" in joined


def test_sw_power_cap_from_bitmask() -> None:
    sample = classify_sample(
        _row(
            45,
            temp=55,
            power=498,
            limit=500,
            clock=1605,
            reasons="SW_Power_Cap (0x0000000000000004)",
        )
    )
    assert sample.classification == ThrottleClass.SW_POWER_CAP


def test_sw_power_cap_heuristic_without_bitmask() -> None:
    sample = classify_sample(
        _row(46, temp=55, power=498, limit=500, clock=1605, reasons="0x0"),
        series_peak_power_limit_w=700,
    )
    assert sample.classification == ThrottleClass.SW_POWER_CAP
    assert any("reduced power limit" in reason for reason in sample.reasons)


def test_custom_slowdown_temp_changes_thermal_heuristic() -> None:
    row = _row(10, temp=82, power=500, clock=1500, reasons="0x0")
    assert classify_sample(row, slowdown_temp_c=85).classification == ThrottleClass.HEALTHY
    assert (
        classify_sample(row, slowdown_temp_c=80).classification
        == ThrottleClass.THERMAL_SLOWDOWN
    )


def test_60m_fixture_row_classes(telemetry_60m: str) -> None:
    samples = classify_samples(parse_telemetry_csv(telemetry_60m))
    assert all(s.classification == ThrottleClass.HEALTHY for s in samples[0:20])
    assert all(s.classification == ThrottleClass.THERMAL_SLOWDOWN for s in samples[20:35])
    assert all(s.classification == ThrottleClass.HEALTHY for s in samples[35:45])
    assert all(s.classification == ThrottleClass.SW_POWER_CAP for s in samples[45:55])
    assert all(s.classification == ThrottleClass.HEALTHY for s in samples[55:60])


def test_contiguous_incident_windows_on_60m_fixture(telemetry_60m: str) -> None:
    report = build_throttle_report(parse_telemetry_csv(telemetry_60m))
    assert report.verdict == "INCIDENT"
    assert report.peak_temp_c == 84
    assert report.min_sm_clock_mhz == 1395
    assert report.straggler_slowdown_pct == clock_slowdown_pct(1395, 1980)
    assert len(report.incident_windows) == 2

    thermal, power_cap = report.incident_windows
    assert thermal.classification == ThrottleClass.THERMAL_SLOWDOWN
    assert thermal.start_minute == 20
    assert thermal.end_minute == 34
    assert thermal.duration_minutes == 15
    assert thermal.peak_temp_c == 84
    assert thermal.min_sm_clock_mhz == 1395

    assert power_cap.classification == ThrottleClass.SW_POWER_CAP
    assert power_cap.start_minute == 45
    assert power_cap.end_minute == 54
    assert power_cap.duration_minutes == 10
    assert power_cap.min_sm_clock_mhz == 1605

    thermal_steps = report.triage_steps["THERMAL_SLOWDOWN"]
    assert any("ipmitool sdr type Fan" in item for item in thermal_steps["air_cooled_h100_h200"])
    assert any("delta-T" in item for item in thermal_steps["liquid_cooled_gb200_gb300"])
    cap_steps = report.triage_steps["SW_POWER_CAP"]
    assert any("Redfish" in item for item in cap_steps["actions"])


def test_hw_power_brake_window(hw_power_brake_csv: str) -> None:
    report = build_throttle_report(parse_telemetry_csv(hw_power_brake_csv))
    assert report.worst_classification == ThrottleClass.HW_POWER_BRAKE
    assert len(report.incident_windows) == 1
    window = report.incident_windows[0]
    assert window.classification == ThrottleClass.HW_POWER_BRAKE
    assert window.start_minute == 3
    assert window.end_minute == 5
    steps = report.triage_steps["HW_POWER_BRAKE"]
    joined = " ".join(steps["actions"])
    assert "PSU redundancy" in joined
    assert "GPU board supply voltage" in joined
    assert "BMC SEL" in joined


def test_split_windows_when_class_changes_or_gap() -> None:
    rows = [
        _row(0, temp=84, power=488, clock=1395, reasons="0x20"),
        _row(1, temp=84, power=488, clock=1395, reasons="0x20"),
        _row(2),
        _row(3, temp=55, power=498, limit=500, clock=1605, reasons="0x4"),
        _row(5, temp=55, power=498, limit=500, clock=1605, reasons="0x4"),
    ]
    windows = group_incident_windows(classify_samples(rows))
    assert [(w.classification, w.start_minute, w.end_minute) for w in windows] == [
        (ThrottleClass.THERMAL_SLOWDOWN, 0, 1),
        (ThrottleClass.SW_POWER_CAP, 3, 3),
        (ThrottleClass.SW_POWER_CAP, 5, 5),
    ]


def test_all_healthy_report_has_no_windows() -> None:
    report = build_throttle_report([_row(0), _row(1), _row(2)])
    assert report.verdict == "HEALTHY"
    assert report.incident_windows == []
    assert report.straggler_slowdown_pct == 0.0
