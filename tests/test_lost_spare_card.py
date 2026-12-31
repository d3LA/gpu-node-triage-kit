"""A card that `lspci` no longer sees is a FAIL, also when every GPU still has a near NIC.

The maintainer's rule from 2026-12-31. The dumps are the synthetic ones from the missing NIC
fixture, with one spare card added. A virtual function is a share of a card and not a card:
https://docs.kernel.org/PCI/pci-iov-howto.html
"""

from pathlib import Path

import pytest

from gpu_triage.cli import main
from gpu_triage.errors import ParseError
from gpu_triage.models import TopologyTriage
from gpu_triage.pci_parser import compare_nics, parse_lspci
from gpu_triage.topo_parser import parse_topo
from gpu_triage.topology import classify_topology

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
HEALTHY = FIXTURES / "healthy_h100_r04u12"
LSPCI = (FIXTURES / "nic_missing_h100_r04u12" / "lspci_healthy.txt").read_text(encoding="utf-8")
SPARE = "0000:d8:00.0 Ethernet controller: Mellanox Technologies MT2894 Family [ConnectX-6 Lx]\n"
SHARES = "".join(
    f"0000:18:00.{i} Infiniband controller: Mellanox Technologies ConnectX Family mlx5Gen "
    "Virtual Function\n"
    for i in range(1, 5)
)


def triage(topo: str, before: str, now: str) -> TopologyTriage:
    return classify_topology(parse_topo(topo), compare_nics(parse_lspci(before), parse_lspci(now)))


def test_a_lost_spare_card_is_a_fault(healthy_topo: str) -> None:
    result = triage(healthy_topo, LSPCI + SPARE, LSPCI)
    assert result.status == "FAIL"
    assert result.rail_aligned is True
    assert [finding.code for finding in result.findings] == ["NIC_OFF_PCIE"]
    finding = result.findings[0]
    assert finding.bus_id == "0000:d8:00.0"
    assert finding.gpu_index is None
    assert "every GPU has a PIX or PXB NIC" in finding.message
    assert "Reseat" in " ".join(finding.steps)


def test_a_far_nic_does_not_hide_the_lost_card(day1_topo_degraded: str) -> None:
    result = triage(day1_topo_degraded, LSPCI + SPARE, LSPCI)
    codes = [finding.code for finding in result.findings]
    assert result.status == "FAIL"
    assert "RAIL_NOT_PIX" in codes
    assert codes.count("NIC_OFF_PCIE") == 1


def test_a_list_that_is_cut_off_does_not_hide_the_lost_card(healthy_topo: str) -> None:
    cut_off = "76 NICs found in the topology, only displaying 8 in the matrix.\n"
    result = triage(cut_off + healthy_topo, LSPCI + SPARE, LSPCI)
    assert result.status == "FAIL"
    assert result.rail_aligned is None


@pytest.mark.parametrize("now", [LSPCI + SPARE, LSPCI + SPARE.replace("d8:", "e9:")])
def test_no_card_lost_is_a_pass(healthy_topo: str, now: str) -> None:
    """The second case is a card with a new address. The number of cards is the same."""
    assert triage(healthy_topo, LSPCI + SPARE, now).status == "PASS"


def test_virtual_functions_that_are_turned_off_are_not_lost_cards(healthy_topo: str) -> None:
    assert triage(healthy_topo, LSPCI + SHARES, LSPCI).status == "PASS"


def test_a_dump_with_only_virtual_functions_is_an_error() -> None:
    with pytest.raises(ParseError, match="virtual functions"):
        parse_lspci(SHARES)


def test_the_report_names_the_card(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    before, now = tmp_path / "before.txt", tmp_path / "now.txt"
    before.write_text(LSPCI + SPARE, encoding="utf-8")
    now.write_text(LSPCI, encoding="utf-8")
    query, topo = HEALTHY / "nvidia_smi_q_thermal_ecc.txt", HEALTHY / "nvidia_smi_topo.txt"
    argv = ["triage", "--node", "r04u12", "--query", str(query), "--topo", str(topo)]
    assert main([*argv, "--pci", str(now), "--pci-baseline", str(before)]) == 1
    report = capsys.readouterr().out
    assert 'Reason="gpu-triage FAIL: NIC 0000:d8:00.0 gone from PCIe"' in report
