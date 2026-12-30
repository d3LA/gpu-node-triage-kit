"""Missing or unreadable is never HEALTHY.

The maintainer's rules: a value the verdict needs that is missing or unreadable makes the GPU
UNKNOWN. A GPU count that does not match makes the node UNKNOWN. A confirmed fault still wins.
UNKNOWN asks for another reading and has its own exit code, 3.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import gpu_triage
from gpu_triage.cli import main
from gpu_triage.completeness import MARGINS, NEEDED, READ_AGAIN, gpu_count_findings
from gpu_triage.engine import build_report
from gpu_triage.errors import ParseError
from gpu_triage.models import GpuStatus, NodeVerdict
from gpu_triage.query_parser import parse_attached, parse_query
from gpu_triage.thermal_ecc import classify_gpus

CAPTURES = Path(__file__).resolve().parents[1] / "fixtures" / "public_captures"
H100 = "h100_driver_590_load.txt"

# Every line the verdict needs, as a real H100 prints it. The number picks one of two lines
# with the same name: 0 is the volatile count and 1 is the aggregate count.
LINES = [
    ("SW Power Cap", 0),
    ("HW Slowdown", 0),
    ("HW Thermal Slowdown", 0),
    ("HW Power Brake Slowdown", 0),
    ("SW Thermal Slowdown", 0),
    ("DRAM Correctable", 0),
    ("DRAM Uncorrectable", 0),
    ("DRAM Uncorrectable", 1),
    ("Uncorrectable Error", 0),
    ("Remapping Failure Occurred", 0),
    ("GPU Current Temp", 0),
    ("GPU T.Limit Temp", 0),
    ("GPU Slowdown T.Limit Temp", 0),
    ("GPU Max Operating T.Limit Temp", 0),
    ("Memory Current Temp", 0),
]


@pytest.fixture
def h100() -> str:
    return (CAPTURES / H100).read_text(encoding="utf-8")


def _set(text: str, name: str, which: int, value: str | None) -> str:
    """Give one line another value, or drop the line when value is None."""
    lines = text.splitlines()
    places = [i for i, line in enumerate(lines) if re.match(rf"\s+{re.escape(name)}\s*:", line)]
    place = places[which]
    if value is None:
        del lines[place]
    else:
        lines[place] = f"{lines[place].split(':')[0]}: {value}"
    return "\n".join(lines) + "\n"


def test_the_list_above_covers_every_value_the_verdict_needs() -> None:
    needed = [*NEEDED.values(), *MARGINS.values()]
    assert len(LINES) == len(needed)
    assert all(any(label.endswith(name) for name, _ in LINES) for label in needed)


def test_a_complete_real_gpu_is_healthy(h100: str) -> None:
    assert classify_gpus(parse_query(h100))[0].status == GpuStatus.HEALTHY


@pytest.mark.parametrize("value", [None, "ERR!", "N/A", "", "Unknown Error", "[Not Supported]"])
@pytest.mark.parametrize(("name", "which"), LINES)
def test_one_missing_value_is_unknown(h100: str, name: str, which: int, value: str | None) -> None:
    gpu = classify_gpus(parse_query(_set(h100, name, which, value)))[0]
    assert gpu.status == GpuStatus.UNKNOWN
    assert gpu.recheck is True
    assert any(name in reason for reason in gpu.reasons), gpu.reasons


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("GPU Current Temp", "5"),  # 59 C, cut
        ("GPU T.Limit Temp", "2"),  # 26 C, cut
        ("GPU T.Limit Temp", "26"),
        ("Memory Current Temp", "5?5 C"),
        ("DRAM Uncorrectable", "0x"),
        ("SW Power Cap", "Not"),
        ("SW Power Cap", "No"),
        ("Remapping Failure Occurred", "N"),
    ],
)
def test_a_half_written_value_is_unknown(h100: str, name: str, value: str) -> None:
    assert classify_gpus(parse_query(_set(h100, name, 0, value)))[0].status == GpuStatus.UNKNOWN


@pytest.mark.parametrize("value", [None, "ERR!", "N/A", "85"])
@pytest.mark.parametrize(
    "name", ["GPU Slowdown Temp", "GPU Max Operating Temp", "Memory Max Operating Temp"]
)
def test_the_older_temperature_limits_are_needed_too(
    healthy_query: str, name: str, value: str | None
) -> None:
    gpu = classify_gpus(parse_query(_set(healthy_query, name, 0, value)))[0]
    assert gpu.status == GpuStatus.UNKNOWN
    assert any(name in reason for reason in gpu.reasons)


def test_a_damaged_hbm_limit_is_not_replaced_by_the_default(healthy_query: str) -> None:
    hot = _set(healthy_query, "GPU Memory Current Temp", 0, "92 C")
    whole = _set(hot, "Memory Max Operating Temp", 0, "90 C")
    assert classify_gpus(parse_query(whole))[0].status == GpuStatus.DRAIN_THERMAL
    for value in ("90", "ERR!", ""):
        gpu = classify_gpus(parse_query(_set(hot, "Memory Max Operating Temp", 0, value)))[0]
        assert gpu.status == GpuStatus.UNKNOWN
        assert any("Memory Max Operating Temp" in reason for reason in gpu.reasons)


@pytest.mark.parametrize(
    ("value", "status"),
    [("N/A", GpuStatus.HEALTHY), ("ERR!", GpuStatus.UNKNOWN), ("90", GpuStatus.UNKNOWN)],
)
def test_a_gpu_with_margins_does_not_need_the_hbm_limit(
    h100: str, value: str, status: GpuStatus
) -> None:
    """A real H100 does not print this line. N/A says the same, and damage is still a gap."""
    assert "Memory Max Operating Temp " not in h100
    line = "        Memory Current Temp"
    text = h100.replace(line, f"        Memory Max Operating Temp : {value}\n{line}", 1)
    assert classify_gpus(parse_query(text))[0].status == status


def test_whole_margins_are_enough_when_the_temperatures_read_na(h100: str) -> None:
    line = "        GPU Slowdown T.Limit Temp"
    limits = "".join(f"        {name} : N/A\n" for name in ("GPU Slowdown Temp", "GPU Max Operating Temp"))
    text = h100.replace(line, limits + line, 1)
    assert classify_gpus(parse_query(text))[0].status == GpuStatus.HEALTHY


def test_the_reason_names_the_limits_this_gpu_prints(h100: str) -> None:
    names = ["GPU T.Limit Temp", "GPU Slowdown T.Limit Temp", "GPU Max Operating T.Limit Temp"]
    text = h100
    for name in names:
        text = _set(text, name, 0, "ERR!")
    reasons = classify_gpus(parse_query(text))[0].reasons
    assert reasons == [f"Not readable: {', '.join(f'{name} (ERR!)' for name in names)}"]
    for name in names:
        h100 = _set(h100, name, 0, None)
    reasons = classify_gpus(parse_query(h100))[0].reasons
    assert reasons == ["Not in the text: GPU temperature limits"]


@pytest.mark.parametrize(
    ("value", "status"), [("N/A", GpuStatus.HEALTHY), ("ERR!", GpuStatus.UNKNOWN)]
)
def test_a_gpu_that_prints_both_limit_forms(
    healthy_query: str, value: str, status: GpuStatus
) -> None:
    """N/A says the margin does not apply. ERR! says the driver could not read it."""
    line = "        GPU Slowdown Temp"
    text = healthy_query.replace(line, f"        GPU T.Limit Temp : {value}\n{line}", 1)
    gpu = classify_gpus(parse_query(text))[0]
    assert gpu.status == status
    assert (gpu.reasons == ["Not readable: GPU T.Limit Temp (ERR!)"]) == (value == "ERR!")


@pytest.mark.parametrize(
    ("name", "first", "second", "status"),
    [
        ("HW Thermal Slowdown", "Active", "Not Active", GpuStatus.DRAIN_THERMAL),
        ("HW Thermal Slowdown", "Not Active", "Active", GpuStatus.DRAIN_THERMAL),
        ("Remapping Failure Occurred", "Yes", "No", GpuStatus.DRAIN_RMA),
        ("GPU T.Limit Temp", "-3 C", "26 C", GpuStatus.DRAIN_THERMAL),
        ("Memory Current Temp", "96 C", "55 C", GpuStatus.DRAIN_THERMAL),
        ("GPU Current Temp", "59 C", "60 C", GpuStatus.UNKNOWN),
        ("HW Slowdown", "Active", "Not Active", GpuStatus.UNKNOWN),
        ("GPU Slowdown T.Limit Temp", "-2 C", "-9 C", GpuStatus.UNKNOWN),
        ("Memory Current Temp", "55 C", "55 C", GpuStatus.HEALTHY),
    ],
)
def test_a_line_that_is_there_twice(
    h100: str, name: str, first: str, second: str, status: GpuStatus
) -> None:
    """The worse value counts, and two different values are not a clean reading."""
    line = f"        {name} : "
    text = _set(h100, name, 0, f"{first}\n{line}{second}")
    gpu = classify_gpus(parse_query(text))[0]
    assert gpu.status == status
    if first != second:
        assert any(f"{name} ({first}, then {second})" in reason for reason in gpu.reasons)


@pytest.mark.parametrize(
    ("limit", "reading"),
    [
        ("GPU Slowdown Temp", ("GPU Current Temp", "80 C")),
        ("Memory Max Operating Temp", ("GPU Memory Current Temp", "80 C")),
    ],
)
@pytest.mark.parametrize("order", [("79 C", "95 C"), ("95 C", "79 C")])
def test_the_lower_of_two_limits_counts(
    healthy_query: str, limit: str, reading: tuple[str, str], order: tuple[str, str]
) -> None:
    text = _set(healthy_query, *reading[:1], 0, reading[1])
    text = _set(text, limit, 0, f"{order[0]}\n        {limit} : {order[1]}")
    assert classify_gpus(parse_query(text))[0].status == GpuStatus.DRAIN_THERMAL


def test_two_different_hbm_limits_are_a_gap(healthy_query: str) -> None:
    name = "Memory Max Operating Temp"
    text = _set(healthy_query, name, 0, f"95 C\n        {name} : 94 C")
    gpu = classify_gpus(parse_query(text))[0]
    assert gpu.status == GpuStatus.UNKNOWN
    assert gpu.reasons == [f"Not readable: {name} (95 C, then 94 C)"]


def test_nothing_carries_over_to_the_next_gpu(healthy_query: str, h100: str) -> None:
    # A repeated value on GPU 1 has to quote the text of GPU 1.
    text = _set(healthy_query, "GPU Current Temp", 1, "70 C\n        GPU Current Temp : 71 C")
    gpu = classify_gpus(parse_query(text))[1]
    assert gpu.reasons == ["Not readable: GPU Current Temp (70 C, then 71 C)"]
    # The last ECC heading of GPU 0 must not name the counts of GPU 1.
    second = "\n".join(line for line in h100.splitlines() if line.strip() not in {"Volatile", "Aggregate"})
    second = second[second.index("GPU 00000000") :].replace(":09.0", ":0A.0", 1)
    reasons = " ".join(classify_gpus(parse_query(h100 + second))[1].reasons)
    assert "Volatile DRAM Uncorrectable" in reasons and "Aggregate DRAM Uncorrectable" in reasons


def test_a_time_counter_does_not_stand_in_for_a_missing_flag(h100: str) -> None:
    gpu = classify_gpus(parse_query(_set(h100, "SW Thermal Slowdown", 0, None)))[0]
    assert "Not in the text: SW Thermal Slowdown" in gpu.reasons


def test_ecc_turned_off_is_unknown() -> None:
    # This capture has `ECC Mode / Current : Disabled` and prints N/A for the DRAM counts.
    text = (CAPTURES / "h100_driver_620.txt").read_text(encoding="utf-8")
    gpu = classify_gpus(parse_query(text))[0]
    assert gpu.status == GpuStatus.UNKNOWN
    assert any("Volatile DRAM Uncorrectable (N/A)" in reason for reason in gpu.reasons)
    assert any("ECC" in step for step in gpu.floor_guidance)


@pytest.mark.parametrize(("name", "which"), LINES)
def test_a_confirmed_fault_still_wins(h100: str, name: str, which: int) -> None:
    text = _set(h100, name, which, "ERR!")
    fault = "HW Thermal Slowdown" if name == "Uncorrectable Error" else "Uncorrectable Error"
    text = _set(text, fault, 0, "Active" if fault == "HW Thermal Slowdown" else "3")
    gpu = classify_gpus(parse_query(text))[0]
    assert gpu.status in {GpuStatus.DRAIN_THERMAL, GpuStatus.DRAIN_RMA}
    assert any(name in reason and "ERR!" in reason for reason in gpu.reasons)


def test_a_fault_in_a_damaged_value_still_counts(h100: str) -> None:
    gpu = classify_gpus(parse_query(_set(h100, "Uncorrectable Error", 0, "3 ?")))[0]
    assert gpu.status == GpuStatus.DRAIN_RMA


COUNTS = [line for line in LINES if "orrectable" in line[0]]


@pytest.mark.parametrize("value", ["0 ?", "9" * 5000])
@pytest.mark.parametrize(("name", "which"), COUNTS)
def test_a_damaged_count_is_unknown(h100: str, name: str, which: int, value: str) -> None:
    gpu = classify_gpus(parse_query(_set(h100, name, which, value)))[0]
    assert gpu.status == GpuStatus.UNKNOWN


def test_unknown_outranks_warn(h100: str) -> None:
    text = _set(_set(h100, "SW Power Cap", 0, "Active"), "Memory Current Temp", 0, "ERR!")
    gpu = classify_gpus(parse_query(text))[0]
    assert gpu.status == GpuStatus.UNKNOWN
    assert "SW Power Cap Active" in gpu.reasons
    # The advice for a warning says to watch the next job. An unknown GPU is read again first.
    assert gpu.floor_guidance == [READ_AGAIN]
    assert not any("next job" in step for step in gpu.floor_guidance + gpu.escalation_guidance)


def test_an_unknown_gpu_with_a_power_brake_keeps_the_power_check(h100: str) -> None:
    text = _set(_set(h100, "HW Power Brake Slowdown", 0, "Active"), "Memory Current Temp", 0, "ERR!")
    gpu = classify_gpus(parse_query(text))[0]
    assert gpu.status == GpuStatus.UNKNOWN
    assert gpu.floor_guidance[0] == READ_AGAIN
    assert any("PSU" in step for step in gpu.floor_guidance)


def test_a_warning_with_no_gap_still_says_to_watch_the_next_job(h100: str) -> None:
    gpu = classify_gpus(parse_query(_set(h100, "SW Power Cap", 0, "Active")))[0]
    assert gpu.status == GpuStatus.WARN
    assert any("next job" in step for step in gpu.floor_guidance)


# The GPU count


def _without(query: str, *indexes: int) -> str:
    head, *blocks = re.split(r"(?m)^(?=GPU 0)", query)
    return head + "".join(block for i, block in enumerate(blocks) if i not in indexes)


def test_fewer_gpus_than_the_header_says(healthy_query: str, healthy_topo: str) -> None:
    report = build_report("n1", _without(healthy_query, 3, 5), healthy_topo)
    assert report.verdict == NodeVerdict.UNKNOWN
    assert report.drain_command is None
    assert [finding.code for finding in report.findings] == ["GPU_NOT_LISTED"]
    assert "8" in report.findings[0].message and "6" in report.findings[0].message


def test_fewer_gpus_than_the_topology_lists(healthy_query: str, healthy_topo: str) -> None:
    query = _without(healthy_query, 3, 5).replace(
        "Attached GPUs                             : 8", "Attached GPUs                             : 6"
    )
    report = build_report("n1", query, healthy_topo)
    assert report.verdict == NodeVerdict.UNKNOWN
    assert "topo" in report.findings[0].message


def test_the_header_alone_can_show_a_missing_gpu(healthy_query: str, healthy_topo: str) -> None:
    query = healthy_query.replace(": 8\n", ": 9\n", 1)
    report = build_report("n1", query, healthy_topo)
    assert report.verdict == NodeVerdict.UNKNOWN
    assert "says 9" in report.findings[0].message


def test_two_headers_that_disagree_give_no_count(healthy_query: str) -> None:
    assert parse_attached(healthy_query) == 8
    assert parse_attached(healthy_query + healthy_query) == 8
    assert parse_attached(healthy_query + "Attached GPUs : 6\n") is None


def test_a_gap_on_one_gpu_outranks_a_warning_on_another(warn_dir: Path, healthy_topo: str) -> None:
    query = (warn_dir / "nvidia_smi_q_thermal_ecc.txt").read_text(encoding="utf-8")
    assert build_report("n1", query, healthy_topo).verdict == NodeVerdict.WARN
    report = build_report("n1", _set(query, "HW Slowdown", 0, "ERR!"), healthy_topo)
    assert report.verdict == NodeVerdict.UNKNOWN
    assert [gpu.status.value for gpu in report.gpus[:3]] == ["UNKNOWN", "HEALTHY", "WARN"]


@pytest.mark.parametrize("gap", ["a value", "the count"])
def test_no_gpu_on_an_unknown_node_waits_for_the_next_job(
    warn_dir: Path, healthy_topo: str, gap: str
) -> None:
    query = (warn_dir / "nvidia_smi_q_thermal_ecc.txt").read_text(encoding="utf-8")
    steps = build_report("n1", query, healthy_topo).gpus[2].floor_guidance
    assert "next job" in steps[0]
    damaged = _set(query, "HW Slowdown", 0, "ERR!") if gap == "a value" else _without(query, 7)
    report = build_report("n1", damaged, healthy_topo)
    assert report.verdict == NodeVerdict.UNKNOWN
    assert report.gpus[2].status == GpuStatus.WARN
    assert report.gpus[2].floor_guidance == [READ_AGAIN, *steps[1:]]


@pytest.mark.parametrize("fault_on", [0, 1])
@pytest.mark.parametrize(
    "header",
    [
        "GPU 00000000:3D:0",
        "GPU 00000000",
        "GPU 00000000:3D:00.0?",
        "PU 00000000:3D:00.0",
        "GPU ?0000000:3D:00.0",
        "GPU00000000:3D:00.0",
    ],
)
def test_a_damaged_gpu_header_keeps_the_gpus_apart(
    healthy_query: str, healthy_topo: str, header: str, fault_on: int
) -> None:
    query = _set(healthy_query, "HW Thermal Slowdown", fault_on, "Active")
    assert query.count("GPU 00000000:3D:00.0") == 1
    # Real dumps with `-d` have no UUID lines, so the header alone has to be enough.
    query = re.sub(r".*UUID.*\n", "", re.sub(r"GPU 00000000:3D:00\.0.*", header, query))
    report = build_report("n1", query, healthy_topo)
    assert report.verdict == NodeVerdict.FAIL
    status = [gpu.status for gpu in report.gpus]
    assert len(status) == 8
    assert status[fault_on] == GpuStatus.DRAIN_THERMAL
    assert status[1] == (GpuStatus.DRAIN_THERMAL if fault_on else GpuStatus.UNKNOWN)
    assert any("GPU bus ID" in reason for reason in report.gpus[1].reasons)


def test_two_headers_with_the_same_damage_are_two_gpus(
    healthy_query: str, healthy_topo: str
) -> None:
    query = re.sub(r"GPU 00000000:(3D|4F):00\.0", "GPU 00000000", healthy_query)
    report = build_report("n1", query, healthy_topo)
    assert report.verdict == NodeVerdict.UNKNOWN
    assert len(report.gpus) == 8
    assert report.findings == []


@pytest.mark.parametrize("fault_on", [0, 1, 2])
def test_a_lost_gpu_header_with_a_uuid_keeps_the_gpus_apart(
    healthy_query: str, healthy_topo: str, fault_on: int
) -> None:
    """One GPU has one UUID, so a second one belongs to a GPU whose header line is gone."""
    whole = _set(healthy_query, "Remapping Failure Occurred", fault_on, "Yes")
    uuids = [gpu.metrics["uuid"] for gpu in build_report("n1", whole, healthy_topo).gpus]
    query = re.sub(r"GPU 00000000:3D:00\.0.*\n", "", whole)
    report = build_report("n1", query, healthy_topo)
    assert report.verdict == NodeVerdict.FAIL
    assert f"GPU{fault_on} DRAIN_RMA" in report.drain_command
    assert [gpu.metrics["uuid"] for gpu in report.gpus] == uuids
    assert "Not readable: GPU bus ID (no header line)" in report.gpus[1].reasons


@pytest.mark.parametrize("fault_on", [0, 1])
def test_a_lost_gpu_header_does_not_erase_a_fault(
    healthy_query: str, healthy_topo: str, fault_on: int
) -> None:
    query = _set(healthy_query, "HW Thermal Slowdown", fault_on, "Active")
    query = re.sub(r"GPU 00000000:3D:00\.0.*\n|.*UUID.*\n", "", query)
    report = build_report("n1", query, healthy_topo)
    assert report.verdict == NodeVerdict.FAIL
    assert [finding.code for finding in report.findings] == ["GPU_NOT_LISTED"]
    warning = report.findings[0].steps[-1]
    assert "bus ID" in warning and "number" in warning


def test_more_gpus_than_expected_is_not_a_lost_header(healthy_query: str, healthy_topo: str) -> None:
    query = healthy_query.replace(": 8\n", ": 7\n", 1)
    finding = build_report("n1", query, healthy_topo).findings[0]
    assert finding.code == "GPU_NOT_LISTED"
    assert not any("bus ID" in step for step in finding.steps)


def test_text_before_the_first_gpu_is_not_a_gpu(healthy_query: str, healthy_topo: str) -> None:
    before = (
        "System Information\n\tProduct Name: Example Server\n"
        "\tUUID: 00000000-0000-0000-0000-000000000000\n\tHW Slowdown: see below\n"
    )
    report = build_report("n1", before + healthy_query, healthy_topo)
    assert report.verdict == NodeVerdict.PASS
    assert len(report.gpus) == 8
    with pytest.raises(ParseError):
        parse_query(before)


def test_a_copy_that_misses_the_top_keeps_the_fault(healthy_query: str, healthy_topo: str) -> None:
    query = _set(healthy_query, "HW Thermal Slowdown", 0, "Active")
    query = query[query.index("GPU 00000000:1B:00.0") :].split("\n", 1)[1]
    report = build_report("n1", query, healthy_topo)
    assert report.verdict == NodeVerdict.FAIL
    assert len(report.gpus) == 8
    assert report.gpus[0].status == GpuStatus.DRAIN_THERMAL
    assert "Not readable: GPU bus ID (no header line)" in report.gpus[0].reasons
    uuids = [gpu.metrics["uuid"] for gpu in report.gpus]
    assert None not in uuids and len(set(uuids)) == 8


def test_a_copy_that_starts_in_the_ecc_counts_keeps_the_fault(h100: str) -> None:
    text = _set(h100, "DRAM Uncorrectable", 0, "3")
    assert text.count("        Volatile\n") == 1
    gpus = classify_gpus(parse_query(text[text.index("        Volatile\n") :]))
    assert [gpu.status for gpu in gpus] == [GpuStatus.DRAIN_RMA]


def test_the_steps_read_the_topology_again_too(healthy_query: str, healthy_topo: str) -> None:
    query = _without(healthy_query, 3).replace(": 8\n", ": 7\n", 1)
    steps = " ".join(build_report("n1", query, healthy_topo).findings[0].steps)
    assert "nvidia-smi -q" in steps and "nvidia-smi topo -m" in steps


@pytest.mark.parametrize("header", ["", "Attached GPUs : ERR!\n", f"Attached GPUs : {'8' * 5000}\n"])
def test_no_gpu_count_in_the_header(healthy_query: str, healthy_topo: str, header: str) -> None:
    query, changed = re.subn(r"Attached GPUs.*\n", header, healthy_query)
    assert changed == 1
    assert build_report("n1", query, healthy_topo).verdict == NodeVerdict.UNKNOWN


def test_two_readings_in_one_file(healthy_query: str, healthy_topo: str) -> None:
    report = build_report("n1", healthy_query + healthy_query, healthy_topo)
    assert report.verdict == NodeVerdict.UNKNOWN
    assert "GPU_LISTED_TWICE" in {finding.code for finding in report.findings}


def test_the_same_gpu_in_upper_and_lower_case_is_one_gpu(healthy_query: str) -> None:
    lower = healthy_query.replace("GPU 00000000:1B", "GPU 00000000:1b")
    assert lower != healthy_query
    records = parse_query(healthy_query + lower)
    codes = [finding.code for finding in gpu_count_findings(records, 8, 8)]
    assert codes == ["GPU_LISTED_TWICE"]


def test_a_list_of_gpus_is_not_a_header(healthy_query: str, healthy_topo: str) -> None:
    query = healthy_query + "\nGPU 0: NVIDIA H100 80GB HBM3 (UUID: GPU-0)\n"
    assert build_report("n1", query, healthy_topo).verdict == NodeVerdict.PASS


def test_a_fault_wins_over_a_wrong_count(day1_query_full: str, day1_topo: str) -> None:
    report = build_report("n1", _without(day1_query_full, 0), day1_topo)
    assert report.verdict == NodeVerdict.FAIL
    assert report.drain_command is not None
    assert [finding.code for finding in report.findings] == ["GPU_NOT_LISTED"]


# Cut files


@pytest.mark.parametrize("name", ["day1_query", "day1_query_full", "healthy_query"])
def test_a_cut_file_never_passes(name: str, healthy_topo: str, request) -> None:
    lines = request.getfixturevalue(name).splitlines()
    last_needed = max(i for i, line in enumerate(lines) if "Remapping Failure Occurred" in line)
    first_gpu = next(i for i, line in enumerate(lines) if line.startswith("GPU 0"))
    for kept in range(first_gpu + 1, last_needed + 1):
        report = build_report("n1", "\n".join(lines[:kept]), healthy_topo)
        assert report.verdict in {NodeVerdict.UNKNOWN, NodeVerdict.FAIL}, f"cut after line {kept}"


# The command


def _run(tmp_path: Path, query: str | bytes, topo: Path, *extra: str) -> int:
    path = tmp_path / "query.txt"
    path.write_bytes(query if isinstance(query, bytes) else query.encode())
    return main(["triage", "--node", "n1", "--query", str(path), "--topo", str(topo), *extra])


UNKNOWN_ACTION = "ACTION  take another reading. This one does not show if the node is healthy"


def _action(report: str) -> str:
    """The action and everything after it."""
    return report[report.index("ACTION") :].strip()


def test_unknown_has_its_own_exit_code(
    tmp_path: Path, healthy_query: str, healthy_dir: Path, capsys
) -> None:
    topo = healthy_dir / "nvidia_smi_topo.txt"
    query = _set(healthy_query, "HW Slowdown", 0, "ERR!")
    assert _run(tmp_path, query, topo) == 3
    out = capsys.readouterr().out
    assert "TRIAGE UNKNOWN" in out
    assert "UNKNOWN=1" in out
    assert "HW Slowdown (ERR!)" in out
    assert _action(out) == UNKNOWN_ACTION

    assert _run(tmp_path, query, topo, "--json") == 3
    data = json.loads(capsys.readouterr().out)
    assert data["verdict"] == "UNKNOWN"
    assert data["summary_counts"]["UNKNOWN"] == 1
    assert data["findings"] == []

    assert _run(tmp_path, healthy_query, topo) == 0


def test_a_gpu_with_no_values_gets_a_short_reason(
    tmp_path: Path, healthy_query: str, healthy_dir: Path, capsys
) -> None:
    query = healthy_query[: healthy_query.rindex("GPU 00000000") + 20]
    assert _run(tmp_path, query, healthy_dir / "nvidia_smi_topo.txt") == 3
    out = capsys.readouterr().out
    assert "Not in the text: every value the verdict needs" in out
    assert "temp=n/a  hbm=n/a  power=n/a" in out


def test_unknown_decides_the_action_when_a_nic_is_missing_too(
    tmp_path: Path, healthy_query: str, healthy_dir: Path, capsys
) -> None:
    topo = healthy_dir.parent / "nic_missing_h100_r04u12" / "nvidia_smi_topo.txt"
    assert _run(tmp_path, healthy_query, topo) == 0  # WARN
    capsys.readouterr()
    assert _run(tmp_path, _set(healthy_query, "HW Slowdown", 0, "ERR!"), topo) == 3
    assert _action(capsys.readouterr().out) == UNKNOWN_ACTION


def test_the_count_is_in_the_report(
    tmp_path: Path, healthy_query: str, healthy_dir: Path, capsys
) -> None:
    topo = healthy_dir / "nvidia_smi_topo.txt"
    assert _run(tmp_path, _without(healthy_query, 7), topo) == 3
    out = capsys.readouterr().out
    assert "[GPU_NOT_LISTED]" in out
    assert _action(out) == UNKNOWN_ACTION
    assert _run(tmp_path, _without(healthy_query, 7), topo, "--json") == 3
    findings = json.loads(capsys.readouterr().out)["findings"]
    assert findings[0]["code"] == "GPU_NOT_LISTED"
    assert findings[0]["severity"] == "UNKNOWN"
    assert findings[0]["steps"]


@pytest.mark.parametrize("damage", [b"\xff\xfe", b"\x80\x81"])
def test_a_file_that_is_not_text_is_a_parse_error(
    tmp_path: Path, healthy_query: str, healthy_dir: Path, capsys, damage: bytes
) -> None:
    # Python's own exit code for a crash is 1, the same as a drain.
    topo = healthy_dir / "nvidia_smi_topo.txt"
    assert _run(tmp_path, damage + healthy_query.encode(), topo) == 2
    assert "not UTF-8 text" in capsys.readouterr().err


@pytest.mark.parametrize("encoding", ["ascii", "latin-1", "utf-8"])
def test_damaged_text_never_crashes_the_report(
    tmp_path: Path, healthy_query: str, healthy_dir: Path, encoding: str
) -> None:
    """A terminal that cannot show a character must not turn UNKNOWN into exit code 1."""
    path = tmp_path / "query.txt"
    path.write_text(_set(healthy_query, "HW Slowdown", 0, "Not \ufffdctive"), encoding="utf-8")
    topo = str(healthy_dir / "nvidia_smi_topo.txt")
    command = [sys.executable, "-m", "gpu_triage", "--node", "n1", "--query", str(path)]
    src = str(Path(gpu_triage.__file__).parents[1])
    env = {**os.environ, "PYTHONIOENCODING": encoding, "PYTHONPATH": src}
    done = subprocess.run([*command, "--topo", topo], capture_output=True, env=env, check=False)
    assert done.returncode == 3, done.stderr
    assert b"TRIAGE UNKNOWN" in done.stdout
