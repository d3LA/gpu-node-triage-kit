"""NVLink state and error counters from `nvidia-smi nvlink -s` and `-e`.

The maintainer's rules: an inactive link needs a second reading before a drain,
and new errors between two readings decide, never the totals on their own. A GPU,
link or counter that is missing makes the result UNKNOWN, and a confirmed fault
still wins.
"""

import json
from pathlib import Path

import pytest

from gpu_triage.cli import main
from gpu_triage.errors import ParseError
from gpu_triage.nvlink import build_nvlink_report
from gpu_triage.nvlink_parser import parse_nvlink

NODE = "gpu-h100-r04u12"
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "nvlink_h100_r04u12"


def _read(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


@pytest.fixture
def healthy() -> str:
    return _read("healthy.txt")


@pytest.fixture
def down() -> str:
    return _read("link_down_first.txt")


def _count(text: str, gpu: int, link: int, kind: str, value: int) -> str:
    """Set one error counter, such as GPU 5, link 12, "CRC"."""
    lines = text.splitlines()
    current = None
    for number, line in enumerate(lines):
        if line.startswith("GPU "):
            current = int(line.split(":")[0].split()[1])
        elif current == gpu and line.strip().startswith(f"Link {link}: {kind} Errors:"):
            lines[number] = f"\t Link {link}: {kind} Errors: {value}"
            return "\n".join(lines) + "\n"
    raise AssertionError("counter not found")


def _status_only(text: str) -> str:
    """Keep the `-s` half of a reading."""
    return text[: text.index("GPU 0:", 10)]


def _set_state(text: str, gpu: int, link: int, state: str) -> str:
    start = text.index(f"GPU {gpu}:")
    line = text.index(f"Link {link}: ", start)
    return f"{text[:line]}Link {link}: {state}{text[text.index(chr(10), line):]}"


def _without_gpu(text: str, *gone: int) -> str:
    """Drop every block of these GPUs, in the `-s` half and in the `-e` half."""
    blocks = text.split("GPU ")[1:]
    return "".join(f"GPU {block}" for block in blocks if int(block.split(":")[0]) not in gone)


def _without_line(text: str, gpu: int, line: str) -> str:
    """Drop one line of one GPU, such as "Link 12: CRC Errors: 0"."""
    half = 0 if "GB/s" in line else len(_status_only(text))
    block = text.index(f"GPU {gpu}:", half)
    start = text.index(line, block)
    assert "GPU " not in text[block + 4 : start], "that line is not in the block of this GPU"
    return text[:start] + text[start + len(line) :]


def _report(
    first: str, second: str | None = None, seconds: float | None = None, gpus: int | None = None
):
    after = parse_nvlink(second) if second else None
    return build_nvlink_report(NODE, parse_nvlink(first), after, seconds, gpus)


def _codes(report) -> list[str]:
    return [finding.code for finding in report.findings]


# Parsing


def test_healthy_fixture_has_18_active_links_on_8_gpus(healthy: str) -> None:
    gpus = parse_nvlink(healthy)
    assert [gpu.index for gpu in gpus] == list(range(8))
    assert all(list(gpu.links) == list(range(18)) for gpu in gpus)
    assert {speed for gpu in gpus for speed in gpu.links.values()} == {26.562}
    assert all(len(gpu.errors) == 18 for gpu in gpus)


def test_inactive_link_is_read_as_no_speed(down: str) -> None:
    links = parse_nvlink(down)[3].links
    assert [link for link, speed in links.items() if speed is None] == [7]


def test_blank_state_counts_as_inactive(down: str) -> None:
    """Web pages drop `<inactive>` because it looks like an HTML tag."""
    links = parse_nvlink(down.replace("<inactive>", ""))[3].links
    assert links[7] is None


def test_all_links_inactive_message_marks_every_link() -> None:
    text = (
        "GPU 0: NVIDIA H100 80GB HBM3 (UUID: GPU-a)\n"
        "NVML: Unable to retrieve NVLink information as all links are inActive\n"
    )
    assert set(parse_nvlink(text)[0].links.values()) == {None}


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "empty"),
        ("hello\n", "nvlink -s"),
        ("GPU 0: NVIDIA H100 80GB HBM3 (UUID: GPU-a)\n\t Link 0: CRC Errors: 0\n", "nvlink -s"),
        ("GPU 0: NVIDIA H100 PCIe (UUID: GPU-a)\n\t Link 0: 26.562 GB/s\n", "H100 PCIe"),
        ("GPU 0: NVIDIA H200 NVL (UUID: GPU-a)\n\t Link 0: 26.562 GB/s\n", "H200 NVL"),
        ("GPU 0: NVIDIA B200 (UUID: GPU-a)\n\t Link 0: 53.125 GB/s\n", "B200"),
        ("GPU 0: NVIDIA H100 80GB HBM3 (UUID: GPU-a)\n\t Link 0: Sleep\n", "Sleep"),
    ],
)
def test_input_the_check_cannot_judge_is_refused(text: str, message: str) -> None:
    with pytest.raises(ParseError, match=message):
        parse_nvlink(text)


def test_far_end_output_in_the_same_file_is_skipped(healthy: str) -> None:
    far_end = "GPU 0: NVIDIA H100 80GB HBM3 (UUID: GPU-00000000-0000-4000-8000-000000000000)\n"
    far_end += "\t Link 0: Remote Device 00000008:00:00.0: Link 29\n"
    assert parse_nvlink(healthy + far_end) == parse_nvlink(healthy)


def test_two_readings_in_one_file_are_refused(healthy: str) -> None:
    status = _status_only(healthy)
    for text in (healthy + healthy, status + status):
        with pytest.raises(ParseError, match="separate files"):
            parse_nvlink(text)


def test_two_servers_in_one_file_are_refused(healthy: str) -> None:
    status = _status_only(healthy)
    other_server = healthy[len(status) :].replace("UUID: GPU-0", "UUID: GPU-1")
    with pytest.raises(ParseError, match="different GPUs"):
        parse_nvlink(status + other_server)


# Link state


def test_healthy_node_passes(healthy: str) -> None:
    report = _report(healthy)
    assert report.verdict.value == "PASS"
    assert report.findings == []


def test_one_inactive_reading_is_watch(down: str) -> None:
    report = _report(down)
    assert report.verdict.value == "WARN"
    assert _codes(report) == ["NVLINK_INACTIVE_ONCE"]
    assert report.findings[0].gpu_index == 3
    assert "Link 7" in report.findings[0].message
    assert report.drain_command is None


def test_same_link_inactive_twice_is_a_drain(down: str) -> None:
    report = _report(down, _read("link_down_second.txt"), 60)
    assert report.verdict.value == "FAIL"
    assert _codes(report) == ["NVLINK_INACTIVE"]
    assert "GPU3" in report.drain_command
    evidence = next(i for i, step in enumerate(report.steps) if "nvidia-bug-report.sh" in step)
    reset = next(i for i, step in enumerate(report.steps) if step.startswith("Reset the GPU"))
    assert evidence < reset


def test_link_that_drops_between_readings_needs_one_more(healthy: str, down: str) -> None:
    report = _report(healthy, down, 60)
    assert report.verdict.value == "WARN"
    assert _codes(report) == ["NVLINK_INACTIVE_ONCE"]


def test_different_links_down_are_not_two_readings_of_one_link(healthy: str, down: str) -> None:
    report = _report(down, _set_state(healthy, 3, 9, "<inactive>"), 60)
    assert report.verdict.value == "WARN"
    assert set(_codes(report)) == {"NVLINK_INACTIVE_ONCE", "NVLINK_CAME_BACK"}


def test_link_that_comes_back_is_not_a_pass(healthy: str, down: str) -> None:
    report = _report(down, healthy, 60)
    assert report.verdict.value == "WARN"
    assert _codes(report) == ["NVLINK_CAME_BACK"]


def test_slow_link_is_not_a_pass(healthy: str) -> None:
    report = _report(_set_state(healthy, 0, 4, "13.281 GB/s"))
    assert report.verdict.value == "WARN"
    assert _codes(report) == ["NVLINK_SLOW"]


def test_link_missing_from_the_text_is_not_a_drain(healthy: str) -> None:
    cut = healthy.replace("\t Link 17: 26.562 GB/s\n", "", 1)
    report = _report(cut, cut, 60)
    assert report.verdict.value == "UNKNOWN"
    assert _codes(report) == ["NVLINK_NOT_LISTED"]


# Error counters


def test_one_reading_cannot_date_an_error(healthy: str) -> None:
    report = _report(_count(healthy, 5, 12, "Replay", 9))
    assert report.verdict.value == "WARN"
    assert _codes(report) == ["NVLINK_ERRORS_UNDATED"]


@pytest.mark.parametrize("kind", ["Replay", "Recovery"])
def test_one_new_replay_or_recovery_error_is_a_drain(healthy: str, kind: str) -> None:
    report = _report(healthy, _count(healthy, 5, 12, kind, 1), 600)
    assert report.verdict.value == "FAIL"
    assert _codes(report) == ["NVLINK_NEW_ERRORS"]
    assert f"1 new {kind.lower()} error" in report.findings[0].message
    assert "GPU5" in report.drain_command


@pytest.mark.parametrize(
    ("errors", "code", "verdict"),
    [
        (1, "NVLINK_CRC_LOW", "WARN"),
        (5999, "NVLINK_CRC_LOW", "WARN"),
        (6000, "NVLINK_CRC_HIGH", "FAIL"),
    ],
)
def test_crc_errors_are_judged_by_rate(healthy: str, errors: int, code: str, verdict: str) -> None:
    """60 seconds at 100 errors per second is 6000 errors."""
    report = _report(healthy, _count(healthy, 5, 12, "CRC", errors), 60)
    assert _codes(report) == [code]
    assert report.verdict.value == verdict


def test_crc_rate_adds_up_every_link_of_one_gpu(healthy: str) -> None:
    after = _count(_count(healthy, 5, 12, "CRC", 3000), 5, 13, "CRC", 3000)
    assert _codes(_report(healthy, after, 60)) == ["NVLINK_CRC_HIGH"]


def test_crc_errors_on_two_gpus_are_not_added_together(healthy: str) -> None:
    after = _count(_count(healthy, 5, 12, "CRC", 3000), 6, 12, "CRC", 3000)
    assert _codes(_report(healthy, after, 60)) == ["NVLINK_CRC_LOW", "NVLINK_CRC_LOW"]


def test_crc_errors_without_a_time_stay_on_watch(healthy: str) -> None:
    report = _report(healthy, _count(healthy, 5, 12, "CRC", 10**6))
    assert _codes(report) == ["NVLINK_CRC_NO_RATE"]
    assert report.verdict.value == "WARN"
    assert "--seconds" in report.findings[0].message


def test_old_errors_with_none_new_pass_and_stay_visible(healthy: str) -> None:
    old = _count(healthy, 5, 12, "Recovery", 10)
    report = _report(old, old, 600)
    assert report.verdict.value == "PASS"
    assert _codes(report) == ["NVLINK_OLD_ERRORS"]


def test_counters_that_restarted_count_from_zero(healthy: str) -> None:
    before = _count(healthy, 5, 12, "Replay", 40)
    report = _report(before, _count(healthy, 5, 12, "Replay", 2), 600)
    assert report.verdict.value == "FAIL"
    assert "2 new replay errors" in report.findings[0].message


def test_status_without_counters_says_so(healthy: str) -> None:
    report = _report(_status_only(healthy))
    assert report.verdict.value == "UNKNOWN"
    assert _codes(report) == ["NVLINK_ERRORS_NOT_LISTED"]
    assert report.findings[0].gpu_index is None
    assert report.errors_read is False


def test_counters_missing_from_the_first_reading_cannot_be_compared(healthy: str) -> None:
    report = _report(_status_only(healthy), _count(healthy, 5, 12, "Replay", 1), 600)
    assert _codes(report) == ["NVLINK_ERRORS_UNDATED"]


# Missing input


def test_no_line_can_be_lost_without_a_trace(healthy: str) -> None:
    """Take out each line in turn. None of the readings may pass."""
    lines = healthy.splitlines(keepends=True)
    passed = []
    for number, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            report = _report("".join(lines[:number] + lines[number + 1 :]))
        except ParseError:
            continue
        if report.verdict.value != "UNKNOWN":
            passed.append((number + 1, line.strip(), report.verdict.value))
    assert passed == []


def test_no_cut_file_passes(healthy: str) -> None:
    lines = healthy.splitlines(keepends=True)
    for end in range(3, len(lines) - 1, 7):
        assert _report("".join(lines[:end]), gpus=8).verdict.value == "UNKNOWN", end


@pytest.mark.parametrize("kind", ["Replay", "Recovery", "CRC"])
def test_one_missing_counter_is_named(healthy: str, kind: str) -> None:
    report = _report(_without_line(healthy, 5, f"Link 12: {kind} Errors: 0"))
    assert report.verdict.value == "UNKNOWN"
    assert _codes(report) == ["NVLINK_ERRORS_NOT_LISTED"]
    assert report.findings[0].gpu_index == 5
    assert "Link 12" in report.findings[0].message
    assert report.errors_read is False


def test_inactive_link_needs_no_counters(down: str) -> None:
    """The manual does not say what `-e` prints for a link that is down, so the sample has none."""
    assert 7 not in parse_nvlink(down)[3].errors
    report = _report(down)
    assert _codes(report) == ["NVLINK_INACTIVE_ONCE"]
    assert report.errors_read is True


def test_gpu_without_link_states_is_a_gap_and_not_a_refusal(healthy: str) -> None:
    status = _status_only(healthy)
    report = _report(_without_gpu(status, 2) + healthy[len(status) :])
    assert report.verdict.value == "UNKNOWN"
    assert _codes(report) == ["NVLINK_NOT_LISTED"]
    assert report.findings[0].gpu_index == 2


def test_counter_lost_from_the_first_reading_is_not_a_new_error(healthy: str) -> None:
    """Ten old errors must not look like ten new ones, which would be a drain."""
    old = _count(healthy, 5, 12, "Recovery", 10)
    first = _without_line(old, 5, "Link 12: Recovery Errors: 10")
    report = _report(first, old, 600)
    assert report.verdict.value == "WARN"
    assert _codes(report) == ["NVLINK_ERRORS_UNDATED"]
    assert "10 NVLink errors" in report.findings[0].message
    assert report.drain_command is None


def test_new_error_counts_next_to_one_without_a_date(healthy: str) -> None:
    first = _without_line(healthy, 5, "Link 12: Recovery Errors: 0")
    second = _count(_count(healthy, 5, 12, "Recovery", 10), 5, 13, "Replay", 1)
    report = _report(first, second, 600)
    assert report.verdict.value == "FAIL"
    assert set(_codes(report)) == {"NVLINK_ERRORS_UNDATED", "NVLINK_NEW_ERRORS"}


def test_gap_in_the_gpu_numbers_is_a_missing_gpu(healthy: str) -> None:
    report = _report(_without_gpu(healthy, 3))
    assert report.verdict.value == "UNKNOWN"
    assert _codes(report) == ["GPU_NOT_LISTED"]
    assert report.findings[0].gpu_index == 3


@pytest.mark.parametrize("expected", [7, 9])
def test_gpu_count_has_to_match(healthy: str, expected: int) -> None:
    report = _report(healthy, gpus=expected)
    assert report.verdict.value == "UNKNOWN"
    assert _codes(report) == ["GPU_NOT_LISTED"]
    assert "8 GPUs" in report.findings[0].message
    assert str(expected) in report.findings[0].message


def test_last_gpu_missing_needs_the_expected_count(healthy: str) -> None:
    text = _without_gpu(healthy, 7)
    assert _report(text, gpus=8).verdict.value == "UNKNOWN"
    assert _report(text).verdict.value == "PASS"


@pytest.mark.parametrize("gap", ["counters", "GPU", "link"])
def test_confirmed_fault_wins_over_a_gap(down: str, gap: str) -> None:
    second = _read("link_down_second.txt")
    cut = {
        "counters": _status_only(second),
        "GPU": _without_gpu(second, 6),
        "link": _without_line(second, 0, "Link 4: 26.562 GB/s"),
    }[gap]
    report = _report(down, cut, 60)
    assert report.verdict.value == "FAIL"
    assert len(report.findings) == 2
    assert "GPU3" in report.drain_command


def test_gap_wins_over_a_watch_and_keeps_its_steps(healthy: str, down: str) -> None:
    report = _report(down, _status_only(healthy), 60)
    assert report.verdict.value == "UNKNOWN"
    assert set(_codes(report)) == {"NVLINK_CAME_BACK", "NVLINK_ERRORS_NOT_LISTED"}
    assert report.steps[0].startswith("Take another reading")
    assert any("nvidia-bug-report.sh" in step for step in report.steps)


# The next reading


@pytest.mark.parametrize("fault", ["inactive", "slow", "counted"])
def test_one_reading_asks_for_a_second(healthy: str, down: str, fault: str) -> None:
    first = {
        "inactive": down,
        "slow": _set_state(healthy, 0, 4, "13.281 GB/s"),
        "counted": _count(healthy, 5, 12, "Replay", 1),
    }[fault]
    take, compare = _report(first).steps
    assert take.startswith("Take a second reading") and "> second.txt" in take
    assert "first.txt second.txt" in compare


@pytest.mark.parametrize("fault", ["inactive", "slow", "counted", "new GPU"])
def test_two_readings_ask_for_a_third(healthy: str, down: str, fault: str) -> None:
    """The third reading has its own file, so the second one stays for the comparison."""
    first, second = {
        "inactive": (healthy, down),
        "slow": (healthy, _set_state(healthy, 0, 4, "13.281 GB/s")),
        "counted": (_status_only(healthy), _count(healthy, 5, 12, "Replay", 1)),
        "new GPU": (_without_gpu(healthy, 3), down),
    }[fault]
    take, compare = _report(first, second, 60).steps
    assert take.startswith("Take another reading") and "> third.txt" in take
    assert "second.txt third.txt" in compare


def test_next_reading_keeps_the_gpu_count(healthy: str) -> None:
    """Without it, a second short file would turn the UNKNOWN into a PASS."""
    short = _without_gpu(healthy, 7)
    assert "--gpus 8`" in _report(short, gpus=8).steps[1]
    assert "--gpus 8`" in _report(short, short, 60, gpus=8).steps[1]
    assert "--gpus" not in _report(_status_only(healthy)).steps[1]


# Comparing two readings


def test_readings_from_two_servers_are_refused(healthy: str) -> None:
    with pytest.raises(ParseError, match="different GPUs"):
        _report(healthy, healthy.replace("UUID: GPU-0", "UUID: GPU-1"), 60)


def test_gpu_gone_from_the_second_reading_is_not_a_pass(healthy: str) -> None:
    report = _report(healthy, _without_gpu(healthy, 7), 60)
    assert report.verdict.value == "UNKNOWN"
    assert _codes(report) == ["GPU_NOT_LISTED"]
    assert report.findings[0].gpu_index == 7


def test_worst_finding_decides(healthy: str, down: str) -> None:
    report = _report(down, _count(down, 5, 12, "CRC", 1), 60)
    assert report.verdict.value == "FAIL"
    assert set(_codes(report)) == {"NVLINK_INACTIVE", "NVLINK_CRC_LOW"}


# Command line


def _paths(*names: str) -> list[str]:
    return [str(FIXTURES / name) for name in names]


@pytest.mark.parametrize(
    ("args", "code", "text"),
    [
        (_paths("healthy.txt"), 0, "TRIAGE PASS"),
        (_paths("link_down_first.txt"), 0, "ACTION  watch"),
        (
            _paths("link_down_first.txt", "link_down_second.txt"),
            1,
            f"scontrol update NodeName={NODE} State=drain",
        ),
        ([*_paths("healthy.txt", "crc_errors_second.txt"), "--seconds", "600"], 0, "0.4 per second"),
    ],
)
def test_cli_exit_codes(args: list[str], code: int, text: str, capsys) -> None:
    assert main(["nvlink", "--node", NODE, *args]) == code
    assert text in capsys.readouterr().out


def test_cli_gives_unknown_its_own_exit_code(healthy: str, tmp_path, capsys) -> None:
    path = tmp_path / "status.txt"
    path.write_text(_status_only(healthy), encoding="utf-8")
    assert main(["nvlink", "--node", NODE, str(path)]) == 3
    out = capsys.readouterr().out
    assert "TRIAGE UNKNOWN" in out
    assert "NODE   [NVLINK_ERRORS_NOT_LISTED]" in out
    assert "ACTION  take another reading" in out
    assert "keep this compute node in service" not in out


def test_cli_says_when_the_gpu_count_was_not_checked(capsys) -> None:
    command = ["nvlink", "--node", NODE, *_paths("healthy.txt")]
    assert main(command) == 0
    assert "GPU count not checked" in capsys.readouterr().out
    assert main([*command, "--gpus", "8"]) == 0
    assert "GPU count not checked" not in capsys.readouterr().out
    assert main([*command, "--gpus", "9", "--json"]) == 3
    assert json.loads(capsys.readouterr().out)["expected_gpus"] == 9


@pytest.mark.parametrize("gpus", ["0", "-8", "eight"])
def test_cli_refuses_an_impossible_gpu_count(gpus: str) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["nvlink", "--node", NODE, *_paths("healthy.txt"), "--gpus", gpus])
    assert exit_info.value.code == 2


def test_cli_json(capsys) -> None:
    readings = _paths("link_down_first.txt", "link_down_second.txt")
    assert main(["nvlink", "--node", NODE, *readings, "--json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["verdict"] == "FAIL"
    assert data["gpus"][3]["inactive_links"] == [7]
    assert data["findings"][0]["code"] == "NVLINK_INACTIVE"


def test_cli_refuses_the_same_file_twice(capsys) -> None:
    """One reading passed twice would look like a confirmed failure."""
    assert main(["nvlink", "--node", NODE, *_paths("link_down_first.txt") * 2]) == 2
    assert "same file" in capsys.readouterr().err


@pytest.mark.parametrize("seconds", ["0", "-5"])
def test_cli_refuses_an_impossible_time(seconds: str) -> None:
    readings = _paths("healthy.txt", "crc_errors_second.txt")
    with pytest.raises(SystemExit) as exit_info:
        main(["nvlink", "--node", NODE, *readings, "--seconds", seconds])
    assert exit_info.value.code == 2


def test_cli_refuses_a_time_with_one_reading() -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["nvlink", "--node", NODE, *_paths("healthy.txt"), "--seconds", "60"])
    assert exit_info.value.code == 2
