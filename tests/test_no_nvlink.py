"""No NVLink in the reading is UNKNOWN. Some links missing is a FAIL.

The maintainer's rule from 2026-12-31. The reading cannot tell a server that was built without
NVLink from one that lost all of it, so a healthy copy has to decide. Public readings without any
NVLink: 8 L40S (https://github.com/jax-ml/jax/issues/31626) and 2 A100
(https://github.com/NVIDIA/nccl/issues/981). The matrices here are synthetic.
"""

from pathlib import Path

import pytest

from gpu_triage.cli import main
from gpu_triage.models import TopoMatrix
from gpu_triage.topology import classify_topology

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
QUERY = str(FIXTURES / "healthy_h100_r04u12" / "nvidia_smi_q_thermal_ecc.txt")


def server(nvlink_pairs: set[tuple[int, int]], nic: str = "PIX", gpus: int = 4) -> TopoMatrix:
    """Every GPU has its own NIC. Pairs that are not listed read NODE."""
    names = [f"GPU{i}" for i in range(gpus)]
    nics = [f"NIC{i}" for i in range(gpus)]
    links = {
        f"GPU{i}": {
            **{
                f"GPU{j}": "NV12" if (min(i, j), max(i, j)) in nvlink_pairs else "NODE"
                for j in range(gpus)
                if j != i
            },
            **{f"NIC{j}": nic if i == j else "NODE" for j in range(gpus)},
        }
        for i in range(gpus)
    }
    return TopoMatrix(devices=names + nics, gpus=names, nics=nics, links=links)


ALL_PAIRS = {(i, j) for i in range(4) for j in range(i + 1, 4)}


def test_no_nvlink_anywhere_is_unknown() -> None:
    result = classify_topology(server(set()))
    assert result.status == "UNKNOWN"
    assert result.nvlink_ok is None
    assert result.rail_aligned is True
    assert [finding.code for finding in result.findings] == ["NVLINK_UNKNOWN"]
    assert "healthy copy" in " ".join(result.findings[0].steps)


@pytest.mark.parametrize("lost", [{(0, 1)}, ALL_PAIRS - {(0, 1)}], ids=["one lost", "one left"])
def test_some_links_missing_is_still_a_fault(lost: set[tuple[int, int]]) -> None:
    result = classify_topology(server(ALL_PAIRS - lost))
    assert result.status == "FAIL"
    assert result.nvlink_ok is False
    assert {finding.code for finding in result.findings} == {"NVLINK_NOT_NV"}


def test_no_nvlink_does_not_hide_a_far_nic() -> None:
    matrix = server(set())
    matrix.links["GPU3"]["NIC3"] = "SYS"
    result = classify_topology(matrix)
    assert result.status == "FAIL"
    assert result.nvlink_ok is None
    assert {f.gpu_index for f in result.findings if f.severity == "FAIL"} == {3}


def test_no_nvlink_and_no_near_nic_gives_both_reasons() -> None:
    result = classify_topology(server(set(), nic="NODE"))
    assert result.status == "UNKNOWN"
    assert [finding.code for finding in result.findings] == ["NVLINK_UNKNOWN", "RAIL_UNKNOWN"]


def test_the_report_asks_for_a_healthy_copy_and_does_not_drain(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], healthy_topo: str
) -> None:
    topo = tmp_path / "topo.txt"
    topo.write_text(healthy_topo.replace("NV18", "NODE"), encoding="utf-8")
    assert main(["triage", "--node", "r04u12", "--query", QUERY, "--topo", str(topo)]) == 3
    report = capsys.readouterr().out
    assert "nvlink_ok=unknown" in report
    assert "healthy copy" in report[report.index("ACTION") :]
    assert "scontrol" not in report
