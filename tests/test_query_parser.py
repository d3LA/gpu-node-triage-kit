from gpu_triage.errors import ParseError
from gpu_triage.query_parser import parse_query
import pytest


def test_parse_day1_compact_query_finds_eight_gpus(day1_query: str) -> None:
    records = parse_query(day1_query)
    assert len(records) == 8
    assert [r.index for r in records] == list(range(8))
    assert records[3].bus_id == "00000000:61:00.0"
    assert records[5].bus_id == "00000000:B2:00.0"


def test_parse_day1_thermal_and_ecc_fields(day1_query: str) -> None:
    records = parse_query(day1_query)
    gpu3 = records[3]
    assert gpu3.gpu_temp_c == 86
    assert gpu3.memory_temp_c == 94
    assert gpu3.power_draw_w == 492.40
    assert gpu3.power_limit_w == 700.00
    assert gpu3.sw_thermal_slowdown is True
    assert gpu3.hw_thermal_slowdown is True
    assert gpu3.sw_power_cap is False
    assert gpu3.volatile_dram_uncorrectable == 0

    gpu5 = records[5]
    assert gpu5.gpu_temp_c == 61
    assert gpu5.volatile_dram_correctable == 47
    assert gpu5.volatile_dram_uncorrectable == 3
    assert gpu5.aggregate_dram_uncorrectable == 12
    assert gpu5.remapped_rows_uncorrectable == 2
    assert gpu5.remapping_failure is True

    gpu0 = records[0]
    assert gpu0.gpu_temp_c == 60
    assert gpu0.sw_thermal_slowdown is False
    assert gpu0.remapping_failure is False


def test_parse_nested_real_nvidia_smi_ecc_layout(day1_query_full: str) -> None:
    records = parse_query(day1_query_full)
    assert len(records) == 8
    gpu5 = records[5]
    assert gpu5.product_name == "NVIDIA H100 80GB HBM3"
    assert gpu5.uuid == "GPU-1a2b3c4d-0005-4a1b-9c2d-000000000005"
    assert gpu5.volatile_dram_uncorrectable == 3
    assert gpu5.aggregate_dram_uncorrectable == 12
    assert gpu5.memory_max_operating_temp_c == 95
    gpu3 = records[3]
    assert gpu3.sw_thermal_slowdown is True
    assert gpu3.hw_thermal_slowdown is True


def test_parse_healthy_query(healthy_query: str) -> None:
    records = parse_query(healthy_query)
    assert len(records) == 8
    assert all(r.volatile_dram_uncorrectable == 0 for r in records)
    assert all(r.remapping_failure is False for r in records)
    assert all(r.sw_thermal_slowdown is False for r in records)


def test_empty_query_raises() -> None:
    with pytest.raises(ParseError):
        parse_query("")
