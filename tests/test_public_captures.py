"""Read `nvidia-smi -q` as real drivers print it.

The other `nvidia-smi -q` fixtures are synthetic. These four files come from real GPUs
and four driver versions. Where they come from: fixtures/public_captures/README.md

documented: T.Limit is the current margin to the maximum operating temperature. At 0 C or
lower the GPU may optimize its clock for thermal conditions. GPUs with this sensor print
their temperature limits as margins too.
https://docs.nvidia.com/deploy/nvidia-smi/index.html
"""

import json
import re
from pathlib import Path

import pytest

from gpu_triage.cli import main
from gpu_triage.models import GpuStatus
from gpu_triage.query_parser import parse_query
from gpu_triage.thermal_ecc import classify_gpus

CAPTURES = Path(__file__).resolve().parents[1] / "fixtures" / "public_captures"
FILES = sorted(CAPTURES.glob("*.txt"))

# Copied from the files by hand: temperature, margin, HBM temperature, average power.
EXPECTED = {
    "h100_driver_590_load.txt": [(59, 26, 55, 629.45)],
    "h100_driver_595_two_gpus.txt": [(31, 56, 34, 72.89), (30, 57, 33, 70.13)],
    "h100_driver_620.txt": [(33, 53, 41, 70.89)],
    "h200_driver_610.txt": [(38, 49, 38, 83.32)],
}
# The two names of the margin, before and after NVIDIA renamed it.
LAYOUTS = ["h100_driver_590_load.txt", "h200_driver_610.txt"]


def _read(name: str) -> str:
    return (CAPTURES / name).read_text(encoding="utf-8")


def _with_margin(name: str, margin: int) -> str:
    text, changed = re.subn(
        r"(GPU (?:Current )?T\.Limit Temp +: )\d+ C", rf"\g<1>{margin} C", _read(name)
    )
    assert changed == 1
    return text


def test_every_capture_is_checked() -> None:
    assert [path.name for path in FILES] == sorted(EXPECTED)


@pytest.mark.parametrize("name", EXPECTED)
def test_reads_the_values_of_a_real_gpu(name: str) -> None:
    records = parse_query(_read(name))
    assert [
        (gpu.gpu_temp_c, gpu.tlimit_c, gpu.memory_temp_c, gpu.power_draw_w) for gpu in records
    ] == EXPECTED[name]
    for gpu in records:
        assert gpu.power_limit_w == 700.0
        assert (gpu.max_operating_tlimit_c, gpu.slowdown_tlimit_c) == (0, -2)
        assert gpu.remapping_failure is False
        assert gpu.hw_slowdown is False
        assert gpu.uuid.startswith("GPU-0000000")


@pytest.mark.parametrize("name", EXPECTED)
def test_a_real_gpu_with_margin_left_is_healthy(name: str) -> None:
    # ECC is off in the driver 620 capture, so its memory errors cannot be read.
    expected = GpuStatus.UNKNOWN if name == "h100_driver_620.txt" else GpuStatus.HEALTHY
    for gpu in classify_gpus(parse_query(_read(name))):
        assert gpu.status == expected


@pytest.mark.parametrize("name", LAYOUTS)
@pytest.mark.parametrize(
    ("margin", "status"),
    [
        (1, GpuStatus.HEALTHY),
        (0, GpuStatus.WARN),
        (-1, GpuStatus.WARN),
        (-2, GpuStatus.DRAIN_THERMAL),
        (-3, GpuStatus.DRAIN_THERMAL),
    ],
)
def test_no_margin_left_is_never_healthy(name: str, margin: int, status: GpuStatus) -> None:
    gpu = classify_gpus(parse_query(_with_margin(name, margin)))[0]
    assert gpu.status == status
    if status != GpuStatus.HEALTHY:
        assert any("margin" in reason and f"{margin} C" in reason for reason in gpu.reasons)


def test_module_power_does_not_replace_gpu_power() -> None:
    # documented: a module is the GPU, a supported NVIDIA CPU and other components that use
    # power. Its section comes later and uses the same names.
    text = _read("h100_driver_620.txt")
    start = text.index("Module Power Readings")
    module = text[start:].replace(": N/A", ": 999.00 W", 8)
    gpu = parse_query(text[:start] + module)[0]
    assert (gpu.power_draw_w, gpu.power_limit_w) == (70.89, 700.0)

    no_heading = module.replace("Module Power Readings\n", "\n", 1)
    gpu = parse_query(text[:start] + no_heading)[0]
    assert (gpu.power_draw_w, gpu.power_limit_w) == (70.89, 700.0)

    no_gpu_power = re.sub(r": [\d.]+ W", ": N/A", text[:start])
    gpu = parse_query(no_gpu_power + module)[0]
    assert (gpu.power_draw_w, gpu.power_limit_w) == (None, None)


def test_memory_power_does_not_replace_gpu_power_when_its_heading_is_lost() -> None:
    text = _read("h100_driver_590_load.txt")
    assert "    GPU Memory Power Readings \n" in text
    gpu = parse_query(text.replace("    GPU Memory Power Readings \n", ""))[0]
    assert gpu.power_draw_w == 629.45


def test_volatile_and_aggregate_counts_stay_apart() -> None:
    volatile, aggregate = _read("h100_driver_590_load.txt").split("        Aggregate\n")
    volatile = re.sub(r"(DRAM Correctable +: )0", r"\g<1>1", volatile)
    volatile = re.sub(r"(DRAM Uncorrectable +: )0", r"\g<1>2", volatile)
    aggregate = re.sub(r"(DRAM Correctable +: )0", r"\g<1>3", aggregate)
    aggregate = re.sub(r"(DRAM Uncorrectable +: )0", r"\g<1>4", aggregate)
    gpu = parse_query(f"{volatile}        Aggregate\n{aggregate}")[0]
    assert (gpu.volatile_dram_correctable, gpu.volatile_dram_uncorrectable) == (1, 2)
    assert gpu.aggregate_dram_uncorrectable == 4


FAULTS = {
    "Uncorrectable Error": GpuStatus.DRAIN_RMA,
    "DRAM Uncorrectable": GpuStatus.DRAIN_RMA,
    "DRAM Correctable": GpuStatus.WARN,
}


STRAY = [
    "--More--",
    "Correctable Error",
    "    Volatile",
    "    Temperature",
    "    Power Readings",
    "    Module Power Readings",
    "    Clocks Throttle Reasons",
]


@pytest.mark.parametrize("stray", STRAY)
@pytest.mark.parametrize("name", FAULTS)
def test_a_stray_line_does_not_hide_a_fault(name: str, stray: str) -> None:
    """A console log can hold a pager prompt, a line that lost its value or a repeated heading.

    The stray line is tried at every place around the error counts.
    """
    text, changed = re.subn(rf"(?m)^( +{name} +: )0$", r"\g<1>3", _read(LAYOUTS[0]), count=1)
    assert changed == 1
    lines = text.splitlines()
    first, last = lines.index("    ECC Errors"), lines.index("    Temperature")
    for place in range(first, last + 1):
        damaged = "\n".join([*lines[:place], stray, *lines[place:]])
        gpu = classify_gpus(parse_query(damaged))[0]
        allowed = {FAULTS[name]}
        if FAULTS[name] == GpuStatus.WARN and stray == "    Volatile":
            allowed.add(GpuStatus.UNKNOWN)  # It mixes the two counts, and a gap outranks WARN.
        assert gpu.status in allowed, f"{stray!r} before line {place + 1}"


@pytest.mark.parametrize("counts", [(0, 3), (3, 0)])
def test_a_repeated_count_keeps_the_higher_number(counts: tuple[int, int]) -> None:
    line = "        Uncorrectable Error                            : "
    text = _read(LAYOUTS[0])
    assert text.count(f"{line}0\n") == 1
    twice = "".join(f"{line}{count}\n" for count in counts)
    assert parse_query(text.replace(f"{line}0\n", twice))[0].remapped_rows_uncorrectable == 3


def test_uses_the_instant_power_when_there_is_no_average() -> None:
    # documented: the average is only supported on Ampere (except GA100) or newer.
    text = _read("h100_driver_620.txt").replace(": 70.89 W", ": N/A")
    assert parse_query(text)[0].power_draw_w == 70.76


def test_reads_the_layout_of_an_older_driver() -> None:
    gpu = parse_query(
        "GPU 00000000:01:00.0\n"
        "    Clocks Throttle Reasons\n"
        "        HW Slowdown                       : Active\n"
        "    Temperature\n"
        "        GPU Current Temp                  : 66 C\n"
        "        GPU Slowdown Temp                 : 97 C\n"
        "        GPU Max Operating Temp            : 89 C\n"
        "    Power Readings\n"
        "        Power Draw                        : 62.10 W\n"
        "        Power Limit                       : 250.00 W\n"
    )[0]
    assert gpu.hw_slowdown is True
    assert (gpu.gpu_temp_c, gpu.slowdown_temp_c, gpu.max_operating_temp_c) == (66, 97, 89)
    assert (gpu.power_draw_w, gpu.power_limit_w) == (62.10, 250.0)


def test_the_reason_only_names_limits_that_were_read() -> None:
    text = _with_margin("h100_driver_590_load.txt", -5)
    text, changed = re.subn(r"(GPU Slowdown T\.Limit Temp +: )-2 C", r"\g<1>N/A", text)
    assert changed == 1
    gpu = classify_gpus(parse_query(text))[0]
    assert gpu.status == GpuStatus.UNKNOWN
    assert "GPU T.Limit margin -5 C <= max operating margin 0 C" in gpu.reasons
    assert not any("slowdown margin" in reason for reason in gpu.reasons)


def test_json_shows_the_margin(tmp_path: Path, healthy_dir: Path, capsys) -> None:
    query = tmp_path / "query.txt"
    query.write_text(_with_margin("h200_driver_610.txt", -2), encoding="utf-8")
    topo = str(healthy_dir / "nvidia_smi_topo.txt")
    assert main(["triage", "--node", "n1", "--query", str(query), "--topo", topo, "--json"]) == 1
    metrics = json.loads(capsys.readouterr().out)["gpus"][0]["metrics"]
    assert metrics["tlimit_c"] == -2
    assert metrics["slowdown_tlimit_c"] == -2
    assert metrics["max_operating_tlimit_c"] == 0
