"""Module 01 reads one snapshot, so a HW slowdown flag means watch and re-read.

The maintainer's rule: one reading is weak evidence. Keep the node on watch and
take another reading before deciding to drain. A flag is never reported HEALTHY.

documented: the nvidia-smi manual says HW Slowdown is active if either HW
Thermal Slowdown or HW Power Brake is active.
https://docs.nvidia.com/deploy/nvidia-smi/index.html
"""

import json
from pathlib import Path

import pytest

from gpu_triage.cli import main
from gpu_triage.engine import build_report
from gpu_triage.models import GpuStatus, NodeVerdict
from gpu_triage.query_parser import parse_query

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
QUERY_DUMPS = sorted(FIXTURES.glob("*/nvidia_smi_q_thermal_ecc*.txt"))


def _activate(query: str, *flags: str) -> str:
    """Turn flags on for GPU 0, the first GPU in the dump."""
    for flag in flags:
        line = next(
            raw for raw in query.splitlines() if raw.strip().startswith(f"{flag} ")
        )
        query = query.replace(line, line.replace("Not Active", "Active"), 1)
    return query


def test_parser_reads_hw_slowdown_and_power_brake(healthy_query: str) -> None:
    healthy = parse_query(healthy_query)[0]
    assert healthy.hw_slowdown is False
    assert healthy.hw_power_brake is False

    query = _activate(healthy_query, "HW Slowdown", "HW Power Brake Slowdown")
    gpu0, gpu1 = parse_query(query)[:2]
    assert gpu0.hw_slowdown is True
    assert gpu0.hw_power_brake is True
    assert gpu1.hw_slowdown is False


def test_power_brake_is_watched_and_read_again(healthy_query: str, healthy_topo: str) -> None:
    query = _activate(healthy_query, "HW Slowdown", "HW Power Brake Slowdown")
    report = build_report("n1", query, healthy_topo)
    gpu0 = report.gpus[0]
    assert gpu0.status == GpuStatus.WARN
    assert gpu0.recheck is True
    assert any("HW Power Brake Slowdown Active" in reason for reason in gpu0.reasons)
    assert not any("no flag names the cause" in reason for reason in gpu0.reasons)
    assert any("another reading" in item for item in gpu0.floor_guidance)
    assert any("PSU" in item and "SEL" in item for item in gpu0.floor_guidance)
    assert report.verdict == NodeVerdict.WARN
    assert report.drain_command is None


def test_hw_slowdown_alone_is_watched_and_read_again(
    healthy_query: str, healthy_topo: str
) -> None:
    report = build_report("n1", _activate(healthy_query, "HW Slowdown"), healthy_topo)
    gpu0 = report.gpus[0]
    assert gpu0.status == GpuStatus.WARN
    assert gpu0.recheck is True
    assert any("no flag names the cause" in reason for reason in gpu0.reasons)
    assert report.verdict == NodeVerdict.WARN


def test_a_named_thermal_cause_still_drains(healthy_query: str, healthy_topo: str) -> None:
    query = _activate(healthy_query, "HW Slowdown", "HW Thermal Slowdown")
    gpu0 = build_report("n1", query, healthy_topo).gpus[0]
    assert gpu0.status == GpuStatus.DRAIN_THERMAL
    assert gpu0.recheck is False
    assert not any("no flag names the cause" in reason for reason in gpu0.reasons)


def test_power_brake_does_not_downgrade_a_drain(day1_query_full: str, day1_topo: str) -> None:
    before, after = day1_query_full.split("GPU 00000000:61:00.0", 1)
    query = before + "GPU 00000000:61:00.0" + _activate(after, "HW Power Brake Slowdown")
    gpu3 = build_report("n1", query, day1_topo).gpus[3]
    assert gpu3.status == GpuStatus.DRAIN_THERMAL
    assert any("HW Power Brake Slowdown Active" in reason for reason in gpu3.reasons)


def test_time_counters_do_not_hide_an_active_flag(day1_query_full: str) -> None:
    # documented: "Clock Event Reasons Counters" repeats the thermal names with
    # microsecond values. inferred: the exact layout of the section.
    counters = (
        "    Clocks Event Reasons Counters\n"
        "        SW Power Capping                  : 0 us\n"
        "        SW Thermal Slowdown               : 5120334 us\n"
        "        HW Thermal Slowdown               : 2210450 us\n"
        "        HW Power Braking                  : 0 us\n"
        "    ECC Errors\n"
    )
    query = day1_query_full.replace("    ECC Errors\n", counters)
    assert query != day1_query_full
    gpu3 = parse_query(query)[3]
    assert gpu3.sw_thermal_slowdown is True
    assert gpu3.hw_thermal_slowdown is True


@pytest.mark.parametrize("path", QUERY_DUMPS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_query_fixtures_set_hw_slowdown_with_its_cause(path: Path) -> None:
    # The compact Day 1 dump has no HW Slowdown line, so it reads as None there.
    bad = [
        gpu.index
        for gpu in parse_query(path.read_text(encoding="utf-8"))
        if (gpu.hw_thermal_slowdown or gpu.hw_power_brake) and gpu.hw_slowdown is False
    ]
    assert not bad, f"GPU {bad}: a HW cause is Active while HW Slowdown is Not Active"


def test_cli_tells_the_operator_to_take_another_reading(
    tmp_path: Path, healthy_query: str, healthy_dir: Path, capsys
) -> None:
    query_path = tmp_path / "query.txt"
    query_path.write_text(
        _activate(healthy_query, "HW Slowdown", "HW Power Brake Slowdown"), encoding="utf-8"
    )
    args = ["triage", "--node", "n1", "--query", str(query_path)]
    args += ["--topo", str(healthy_dir / "nvidia_smi_topo.txt")]

    assert main(args) == 0
    out = capsys.readouterr().out
    assert "TRIAGE WARN" in out
    assert "ACTION  watch the node and take another reading now" in out
    assert "scontrol" not in out

    assert main([*args, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["gpus"][0]["recheck"] is True
