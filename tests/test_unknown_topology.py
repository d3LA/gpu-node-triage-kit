"""The reading decides if the PIX or PXB rule can be used. If it cannot, the result is UNKNOWN.

The maintainer's rule from 2026-12-31. Healthy servers that the older rule drained, all documented:
GB200, where every GPU and NIC pair reads SYS:
https://github.com/kubernetes-sigs/dranet/blob/813b22602abf4131916ceb900096b2317d7c27a9/examples/oci_oke_examples/BM.GPU.GB200-v3.4/README.md
DGX H100 with a list that is cut off:
https://docs.nvidia.com/dgx-basepod/deployment-guide-dgx-basepod/latest/nvlink.html
HGX B200 without NIC columns:
https://docs.vultr.com/inference-cookbook/cuda/getting-started/hardware-overview
The matrices here are synthetic and follow those layouts.
"""

from pathlib import Path

import pytest

from gpu_triage.cli import main
from gpu_triage.models import NicCheck, PciNic, TopoMatrix
from gpu_triage.topo_parser import parse_topo
from gpu_triage.topology import classify_topology

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
QUERY = str(FIXTURES / "healthy_h100_r04u12" / "nvidia_smi_q_thermal_ecc.txt")
CUT_OFF = "76 NICs found in the topology, only displaying 8 in the matrix.\n"


def matrix(rows: list[str], nvlink: str = "NV18") -> TopoMatrix:
    """One text per GPU with its NIC links, for example "PIX NODE SYS"."""
    gpus = [f"GPU{i}" for i in range(len(rows))]
    cells = [row.split() for row in rows]
    nics = [f"NIC{i}" for i in range(len(cells[0]))]
    links = {
        gpu: {**{other: nvlink for other in gpus if other != gpu}, **dict(zip(nics, row))}
        for gpu, row in zip(gpus, cells)
    }
    return TopoMatrix(devices=gpus + nics, gpus=gpus, nics=nics, links=links)


GB200 = ["NODE NODE SYS SYS"] * 2 + ["SYS SYS NODE NODE"] * 2
GB200_ORACLE = ["SYS SYS SYS SYS"] * 4
NO_NICS = [""] * 8
SHARED = ["PIX NODE", "PXB NODE", "NODE PXB", "NODE PIX"]


@pytest.mark.parametrize("rows", [GB200, GB200_ORACLE, NO_NICS], ids=["node", "sys", "no-nics"])
def test_no_near_nic_anywhere_is_unknown(rows: list[str]) -> None:
    result = classify_topology(matrix(rows))
    assert result.status == "UNKNOWN"
    assert result.rail_aligned is None
    assert [finding.code for finding in result.findings] == ["RAIL_UNKNOWN"]
    assert "healthy copy" in " ".join(result.findings[0].steps)


def test_one_gpu_without_a_near_nic_is_still_a_fault() -> None:
    rows = ["PIX NODE SYS SYS", "NODE PIX SYS SYS", "SYS SYS PIX NODE", "SYS SYS NODE NODE"]
    result = classify_topology(matrix(rows))
    assert result.status == "FAIL"
    assert {finding.gpu_index for finding in result.findings} == {3}


def test_two_gpus_can_share_one_nic() -> None:
    """Fewer NICs than GPUs is fine while every GPU has a near one. The layout is documented:
    https://github.com/NVIDIA/nccl-tests/issues/276 (8 H200 and 4 NICs)."""
    result = classify_topology(matrix(SHARED))
    assert result.status == "PASS"
    assert result.rail_aligned is True


def test_a_list_that_is_cut_off_is_unknown(healthy_topo: str) -> None:
    result = classify_topology(parse_topo(CUT_OFF + healthy_topo))
    assert result.status == "UNKNOWN"
    assert "8 of 76" in result.findings[0].message


def test_a_cut_off_list_does_not_drain_a_gpu(day1_topo_degraded: str) -> None:
    result = classify_topology(parse_topo(CUT_OFF + day1_topo_degraded))
    assert result.status == "UNKNOWN"


def test_a_broken_nvlink_still_wins() -> None:
    broken = matrix(GB200)
    broken.links["GPU0"]["GPU1"] = broken.links["GPU1"]["GPU0"] = "SYS"
    assert classify_topology(broken).status == "FAIL"


@pytest.mark.parametrize("rows", [GB200, NO_NICS, SHARED], ids=["node", "no-nics", "shared"])
def test_a_card_that_pcie_lost_still_wins(rows: list[str]) -> None:
    card = PciNic("0000:5e:00.0", "ConnectX-7", answers=False)
    result = classify_topology(matrix(rows), NicCheck(missing=[card], lost=1, moved=False))
    assert result.status == "FAIL"
    assert result.findings[0].code == "NIC_OFF_PCIE"


def test_the_report_does_not_ask_for_a_reading_that_cannot_help(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], healthy_topo: str
) -> None:
    """A second reading of a GB200 looks the same, so the report asks for a healthy copy."""
    topo = tmp_path / "topo.txt"
    topo.write_text(healthy_topo.replace("PIX", "NODE"), encoding="utf-8")
    assert main(["triage", "--node", "r04u12", "--query", QUERY, "--topo", str(topo)]) == 3
    report = capsys.readouterr().out
    action = report[report.index("ACTION") :]
    assert "TRIAGE UNKNOWN" in report
    assert "rail_aligned=unknown" in report
    assert "healthy copy" in action
    assert "another reading" not in action
    assert "scontrol" not in report
