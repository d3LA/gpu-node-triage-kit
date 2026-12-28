"""The fault library has to be sourced, obey the hardware and get the right verdict.

Each broken fault below is a real definition with one deliberate mistake.
"""

import copy
import shutil
from pathlib import Path

import pytest

from gpu_triage.faultlib.__main__ import find_errors, main
from gpu_triage.faultlib.generate import observed_output, topology_links
from gpu_triage.faultlib.rules import fault_rule_errors, topology_errors
from gpu_triage.faultlib.schema import evaluate, fault_errors, load_library, platform_errors
from gpu_triage.faultlib.verdict import verdict_errors
from gpu_triage.topo_parser import parse_topo

REPO = Path(__file__).resolve().parents[1]
PLATFORMS, FAULTS = load_library(REPO / "faults")
PLATFORM = PLATFORMS["hgx_h100_sxm5"]


def _broken(name: str) -> dict:
    return copy.deepcopy(FAULTS[name])


def _signal(fault: dict, field: str) -> dict:
    return next(signal for signal in fault["signals"] if signal["field"] == field)


def test_library_is_clean_and_fixtures_match() -> None:
    assert find_errors(REPO) == []


def test_the_four_faults_are_present() -> None:
    assert set(FAULTS) == {"thermal_slowdown", "sw_power_cap", "hw_power_brake", "rail_off_pix"}


@pytest.mark.parametrize("name", sorted(FAULTS))
def test_output_never_names_the_fault(name: str) -> None:
    output = observed_output(PLATFORM, FAULTS[name]).lower()
    assert name not in output
    assert FAULTS[name]["title"].lower() not in output
    assert FAULTS[name]["expected"]["verdict"].lower() not in output


@pytest.mark.parametrize(
    ("name", "field", "value", "rule"),
    [
        ("hw_power_brake", "event_reasons", ["HW_POWER_BRAKE_SLOWDOWN"], "hw-cause-sets-hw-slowdown"),
        ("hw_power_brake", "clocks_sm_mhz", 1200, "hw-slowdown-halves-clock"),
        ("sw_power_cap", "event_reasons", [], "slow-clock-needs-a-reason"),
        ("thermal_slowdown", "temperature_gpu_c", 83, "sw-thermal-above-max-operating-temp"),
        (
            "hw_power_brake",
            "event_reasons",
            ["HW_SLOWDOWN", "HW_THERMAL_SLOWDOWN"],
            "hw-thermal-at-slowdown-temp",
        ),
        ("sw_power_cap", "power_draw_w", 520.0, "power-within-limit"),
    ],
)
def test_breaking_a_hardware_rule_is_caught(name: str, field: str, value: object, rule: str) -> None:
    fault = _broken(name)
    _signal(fault, field)["value"] = value
    assert any(rule in error for error in fault_rule_errors(PLATFORM, fault))


def test_one_way_topology_link_is_caught() -> None:
    links = topology_links(PLATFORM, FAULTS["rail_off_pix"])
    assert list(topology_errors("rail", links)) == []
    links["NIC3"]["GPU3"] = "PIX"
    assert any("GPU3 to NIC3" in error for error in topology_errors("rail", links))


def test_sys_between_devices_on_one_numa_node_is_caught() -> None:
    fault = _broken("rail_off_pix")
    fault["signals"][0]["value"]["link"] = "SYS"
    errors = list(topology_errors("rail", topology_links(PLATFORM, fault)))
    assert len(errors) == 1
    assert "GPU3 to NIC3 reads SYS" in errors[0]


@pytest.mark.parametrize("path", sorted(REPO.glob("fixtures/*/nvidia_smi_topo*.txt")), ids=str)
def test_every_topology_fixture_is_physically_possible(path: Path) -> None:
    links = parse_topo(path.read_text(encoding="utf-8")).links
    assert list(topology_errors(path.name, links)) == []


def test_missing_topology_row_is_caught() -> None:
    links = topology_links(PLATFORM)
    del links["NIC7"]
    assert list(topology_errors("matrix", links)) == ["matrix: no row for NIC7"]


def test_brake_clock_is_a_quarter_of_the_full_clock() -> None:
    clock = _signal(FAULTS["hw_power_brake"], "clocks_sm_mhz")
    assert clock["value"] == PLATFORM["facts"]["full_clock_mhz"]["value"] / 4 == 495
    assert clock["evidence"]["label"] == "derived"
    assert PLATFORM["facts"]["full_clock_mhz"]["evidence"]["label"] == "documented"


def test_derived_value_must_equal_its_calculation() -> None:
    fault = _broken("hw_power_brake")
    _signal(fault, "clocks_sm_mhz")["value"] = 450
    assert any("450, but its calculation gives 495" in e for e in fault_errors(fault, PLATFORMS))


def test_wrong_verdict_is_caught() -> None:
    fault = _broken("sw_power_cap")
    fault["expected"]["verdict"] = "THERMAL_SLOWDOWN"
    assert any("the kit says SW_POWER_CAP" in error for error in verdict_errors(PLATFORM, fault))


@pytest.mark.parametrize(
    ("evidence", "message"),
    [
        (None, "needs an evidence label"),
        ({"label": "probably"}, "needs an evidence label"),
        ({"label": "documented"}, "needs a source URL"),
        ({"label": "documented", "sources": ["a colleague"]}, "https URL"),
        ({"label": "derived"}, "needs a calculation"),
        ({"label": "derived", "calculation": "700 * 103.59 / 250 = 390"}, "calculation is wrong"),
        ({"label": "inferred"}, "needs a note"),
    ],
)
def test_weak_evidence_is_caught(evidence: object, message: str) -> None:
    fault = _broken("hw_power_brake")
    _signal(fault, "power_draw_w")["evidence"] = evidence
    assert any(message in error for error in fault_errors(fault, PLATFORMS))


def test_platform_numbers_need_evidence_too() -> None:
    platform = copy.deepcopy(PLATFORM)
    del platform["facts"]["slowdown_temp_c"]["evidence"]
    assert any("slowdown_temp_c" in error for error in platform_errors(platform))


def test_calculations_are_arithmetic_only() -> None:
    assert evaluate("70 * 1980 / 450 + 15") == 323
    with pytest.raises(ValueError):
        evaluate("__import__('os').getcwd()")


def test_hand_edited_fixture_is_caught_and_generate_repairs_it(tmp_path: Path, capsys) -> None:
    for folder in ("faults", "fixtures"):
        shutil.copytree(REPO / folder, tmp_path / folder)
    csv = tmp_path / "fixtures" / "day2_throttle" / "hw_power_brake.csv"
    csv.write_text(csv.read_text(encoding="utf-8").replace(",495,", ",615,"), encoding="utf-8")

    assert main(["check", "--repo", str(tmp_path)]) == 1
    assert "hw_power_brake.csv: differs" in capsys.readouterr().err
    assert main(["generate", "--repo", str(tmp_path)]) == 0
    assert find_errors(tmp_path) == []
