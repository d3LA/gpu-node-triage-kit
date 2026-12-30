"""Read the header of `nvidia-smi topo -m` as newer drivers print it.

The topology fixtures are synthetic and end with the NUMA Affinity column. Newer drivers add a last
column, "GPU NUMA ID", and underline the header with control codes. The codes stay in a saved file.
Documented in public reports, for example https://github.com/NVIDIA/nccl/issues/1264 (the column) and
https://github.com/sgl-project/sglang/issues/57877 (the column and the codes).
"""

import re
from pathlib import Path

import pytest

from gpu_triage.cli import main
from gpu_triage.errors import ParseError
from gpu_triage.topo_parser import parse_topo

GPUS = [f"GPU{i}" for i in range(8)]
NICS = [f"NIC{i}" for i in range(8)]


def as_newer_driver(text: str, underline: bool) -> str:
    """The same matrix with tabs, the extra column and, if asked, the underlined header."""
    lines = []
    for line in text.splitlines():
        if re.match(r"\s+GPU0\s+GPU1", line):
            header = "\t".join([*GPUS, *NICS, "CPU Affinity", "NUMA Affinity", "GPU NUMA ID"])
            line = f"\t\x1b[4m{header}\x1b[0m" if underline else f"\t{header}"
        elif re.match(r"GPU\d\s", line):
            line = "\t".join(line.split()) + "\t\tN/A"
        elif re.match(r"NIC\d\s", line):
            line = "\t".join(line.split()) + "\t\t\t\t"
        lines.append(line)
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("underline", [False, True], ids=["plain", "underlined"])
def test_reads_the_same_matrix_as_before(healthy_topo: str, underline: bool) -> None:
    old = parse_topo(healthy_topo)
    new = parse_topo(as_newer_driver(healthy_topo, underline))
    assert new.gpus == GPUS
    assert new.nics == NICS
    assert new.links == old.links
    assert new.cpu_affinity == old.cpu_affinity
    assert new.nic_legend == old.nic_legend


@pytest.mark.parametrize("underline", [False, True], ids=["plain", "underlined"])
def test_numa_affinity_is_not_the_gpu_numa_id(healthy_topo: str, underline: bool) -> None:
    matrix = parse_topo(as_newer_driver(healthy_topo, underline))
    assert matrix.numa_affinity["GPU0"] == "0"
    assert matrix.numa_affinity["GPU7"] == "1"


@pytest.mark.parametrize("underline", [False, True], ids=["plain", "underlined"])
@pytest.mark.parametrize(
    ("folder", "topo", "code"),
    [
        ("healthy_h100_r04u12", "nvidia_smi_topo.txt", 0),
        ("day1_h100_r04u12", "nvidia_smi_topo_degraded.txt", 1),
    ],
    ids=["healthy", "degraded"],
)
def test_the_verdict_stays_the_same(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], folder: str, topo: str, code: int, underline: bool
) -> None:
    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    query = str(fixtures / "healthy_h100_r04u12" / "nvidia_smi_q_thermal_ecc.txt")
    old = fixtures / folder / topo
    new = tmp_path / "topo.txt"
    new.write_text(as_newer_driver(old.read_text(encoding="utf-8"), underline), encoding="utf-8")

    def triage(path: Path) -> tuple[int, str]:
        exit_code = main(["triage", "--node", "r04u12", "--query", query, "--topo", str(path)])
        return exit_code, capsys.readouterr().out

    before = triage(old)
    assert before[0] == code
    assert triage(new) == before


def test_a_column_name_it_cannot_read_is_an_error(healthy_topo: str) -> None:
    """A lost space joins two names. Skipping that name would move every later column by one.

    Seen in a public report: https://github.com/deepseek-ai/DeepEP/issues/485
    """
    joined = as_newer_driver(healthy_topo, underline=False).replace("NIC4\tNIC5\tNIC6", "NIC4NIC5\tNIC6", 1)
    with pytest.raises(ParseError, match="NIC4NIC5"):
        parse_topo(joined)
