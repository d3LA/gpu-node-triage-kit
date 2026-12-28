import pytest

from gpu_triage.errors import ParseError
from gpu_triage.throttle_parser import parse_telemetry_csv, parse_throttle_mask


def test_parse_60m_lab_csv(telemetry_60m: str) -> None:
    rows = parse_telemetry_csv(telemetry_60m)
    assert len(rows) == 60
    assert [row.minute for row in rows] == list(range(60))
    assert rows[0].temperature_gpu_c == 60
    assert rows[0].power_limit_w == 700.0
    assert rows[0].clocks_sm_mhz == 1980
    assert rows[0].throttle_mask == 0
    assert rows[20].throttle_mask == 0x60
    assert rows[34].temperature_gpu_c == 88
    assert rows[34].clocks_sm_mhz == 1395
    assert rows[34].power_draw_w == 488.0
    assert rows[45].throttle_mask == 0x04
    assert rows[45].power_limit_w == 500.0
    assert rows[59].throttle_mask == 0


def test_parse_raw_nvidia_smi_csv_headers_and_units(raw_nvidia_smi_csv: str) -> None:
    rows = parse_telemetry_csv(raw_nvidia_smi_csv)
    assert len(rows) == 5
    assert rows[0].minute == 0
    assert rows[0].temperature_gpu_c == 61
    assert rows[0].temperature_mem_c is None
    assert rows[0].power_draw_w == 665.20
    assert rows[0].power_limit_w == 700.00
    assert rows[0].clocks_sm_mhz == 1980
    assert rows[2].throttle_mask == 0x60
    assert rows[4].throttle_mask == 0x04
    assert rows[4].power_limit_w == 500.00


def test_parse_hw_power_brake_fixture(hw_power_brake_csv: str) -> None:
    rows = parse_telemetry_csv(hw_power_brake_csv)
    assert len(rows) == 8
    assert rows[3].throttle_mask == 0x80
    assert rows[5].clocks_throttle_reasons_active == "0x0000000000000080"
    assert rows[5].throttle_mask == 0x80


def test_parse_throttle_mask_from_names_and_hex() -> None:
    assert parse_throttle_mask("0x0000000000000000") == 0
    assert parse_throttle_mask("Not Active") == 0
    assert (
        parse_throttle_mask(
            "SW_Thermal_Slowdown|HW_Thermal_Slowdown (0x0000000000000060)"
        )
        == 0x60
    )
    assert parse_throttle_mask("SW_Power_Cap (0x0000000000000004)") == 0x04
    assert parse_throttle_mask("HW_Power_Brake") == 0x80
    assert parse_throttle_mask("Thermal_Slowdown") == 0x60


def test_parse_hw_slowdown_name() -> None:
    assert parse_throttle_mask("HW_Slowdown") == 0x08
    assert parse_throttle_mask("HW Slowdown") == 0x08
    assert parse_throttle_mask("HW_Slowdown|HW_Thermal_Slowdown") == 0x48
    assert parse_throttle_mask("HW_Slowdown|HW_Power_Brake_Slowdown") == 0x88


def test_specific_hw_names_do_not_imply_hw_slowdown() -> None:
    # The parser reports what the row says. It does not add missing bits.
    assert parse_throttle_mask("HW_Thermal_Slowdown") == 0x40
    assert parse_throttle_mask("HW_Power_Brake_Slowdown") == 0x80


def test_empty_csv_raises() -> None:
    with pytest.raises(ParseError, match="empty"):
        parse_telemetry_csv("")


def test_missing_columns_raise() -> None:
    with pytest.raises(ParseError, match="missing columns"):
        parse_telemetry_csv("timestamp,minute\n2026-12-27 10:00:00,0\n")


def test_bad_numeric_cell_raises() -> None:
    csv_text = (
        "timestamp,minute,temperature_gpu_c,power_draw_w,power_limit_w,"
        "clocks_sm_mhz,clocks_throttle_reasons_active\n"
        "2026-12-27 10:00:00,0,hot,665,700,1980,0x0\n"
    )
    with pytest.raises(ParseError, match="cannot parse temperature_gpu_c"):
        parse_telemetry_csv(csv_text)
