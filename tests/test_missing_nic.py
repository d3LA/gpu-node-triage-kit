"""A NIC that disappears from `nvidia-smi topo -m`.

The maintainer's rule: watch while the logs and data are being checked, drain
once they point to physical work. PCIe addresses decide which one it is.
"""

import json
from pathlib import Path

import pytest

from gpu_triage.cli import main
from gpu_triage.errors import ParseError
from gpu_triage.faultlib.rules import topology_errors
from gpu_triage.pci_parser import compare_nics, parse_lspci
from gpu_triage.topo_parser import parse_topo
from gpu_triage.topology import classify_topology

GONE = "0000:5e:00.0"

# documented: Dell's own lists from an XE server before and after a BIOS update.
# On the XE9680 the addresses change with BIOS 2.4.4.
# https://www.dell.com/support/kbdoc/en-us/000377022/poweredge-xe-16g-servers
CX6 = "Ethernet controller: Mellanox Technologies MT2892 Family [ConnectX-6 Dx]"
CX7 = "Ethernet controller: Mellanox Technologies MT2910 Family [ConnectX-7]"
BCM = (
    "Ethernet controller: Broadcom Inc. and subsidiaries NetXtreme BCM5720 Gigabit Ethernet PCIe"
)
DELL_BEFORE = f"""\
01:00.0 {BCM}
01:00.1 {BCM}
2a:00.0 {CX6}
2a:00.1 {CX6}
54:00.0 {CX7}
67:00.0 {CX7}
d1:00.0 {CX7}
e3:00.0 {CX7}
"""
DELL_AFTER = f"""\
01:00.0 {BCM}
01:00.1 {BCM}
27:00.0 {CX6}
27:00.1 {CX6}
4d:00.0 {CX7}
5e:00.0 {CX7}
ca:00.0 {CX7}
da:00.0 {CX7}
"""


@pytest.fixture
def nic_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "fixtures" / "nic_missing_h100_r04u12"


@pytest.fixture
def renumbered(nic_dir: Path) -> str:
    return (nic_dir / "nvidia_smi_topo.txt").read_text(encoding="utf-8")


@pytest.fixture
def healthy_pci(nic_dir: Path) -> str:
    return (nic_dir / "lspci_healthy.txt").read_text(encoding="utf-8")


@pytest.fixture
def gone_pci(nic_dir: Path) -> str:
    return (nic_dir / "lspci_nic_gone.txt").read_text(encoding="utf-8")


def _without(matrix, *names: str):
    """Drop devices and keep the other names, as if nothing were renumbered."""
    for name in names:
        matrix.nics.remove(name)
        matrix.devices.remove(name)
        del matrix.links[name]
        for row in matrix.links.values():
            del row[name]
    return matrix


def _codes(result) -> list[str]:
    return [finding.code for finding in result.findings]


def test_fixture_is_a_possible_matrix(renumbered: str) -> None:
    matrix = parse_topo(renumbered)
    assert len(matrix.gpus) == 8
    assert matrix.nics == [f"NIC{i}" for i in range(7)]
    assert list(topology_errors("missing NIC", matrix.links)) == []


def test_only_the_gpu_that_lost_its_nic_is_named_after_renumbering(renumbered: str) -> None:
    result = classify_topology(parse_topo(renumbered))
    assert _codes(result) == ["NIC_MISSING"]
    assert result.findings[0].gpu_index == 3
    assert "GPU3" in result.findings[0].message
    assert "7 NICs" in result.findings[0].message


def test_only_the_gpu_that_lost_its_nic_is_named_with_old_names(healthy_topo: str) -> None:
    result = classify_topology(_without(parse_topo(healthy_topo), "NIC3"))
    assert _codes(result) == ["NIC_MISSING"]
    assert result.findings[0].gpu_index == 3


def test_every_other_gpu_keeps_its_rail(renumbered: str) -> None:
    rails = classify_topology(parse_topo(renumbered)).rail_map
    links = {rail["gpu"]: (rail["expected_nic"], rail["expected_link"]) for rail in rails}
    assert links.pop("GPU3") == (None, "MISSING")
    assert {link for _, link in links.values()} == {"PIX"}
    assert links["GPU4"] == ("NIC3", "PIX")


def test_without_pcie_data_the_verdict_is_watch(renumbered: str) -> None:
    result = classify_topology(parse_topo(renumbered))
    assert result.status == "WARN"
    assert result.rail_aligned is False
    assert "lspci -D" in " ".join(result.findings[0].steps)


def test_card_gone_from_pcie_is_a_drain(renumbered: str, healthy_pci: str, gone_pci: str) -> None:
    check = compare_nics(parse_lspci(healthy_pci), parse_lspci(gone_pci))
    result = classify_topology(parse_topo(renumbered), check)
    assert result.status == "FAIL"
    finding = result.findings[0]
    assert finding.code == "NIC_OFF_PCIE"
    assert finding.bus_id == GONE
    assert GONE in finding.message
    assert finding.gpu_index == 3
    assert "Reseat" in " ".join(finding.steps)


def test_card_still_on_pcie_stays_on_watch(renumbered: str, healthy_pci: str) -> None:
    check = compare_nics(parse_lspci(healthy_pci), parse_lspci(healthy_pci))
    result = classify_topology(parse_topo(renumbered), check)
    assert result.status == "WARN"
    assert _codes(result) == ["NIC_MISSING"]
    steps = " ".join(result.findings[0].steps)
    assert "driver" in steps
    assert "Reseat" not in steps


def test_card_that_no_longer_answers_counts_as_gone(renumbered: str, healthy_pci: str) -> None:
    """lspci still lists a card whose link is down, but every field reads as ones."""
    dead = "\n".join(
        f"{line} (rev ff)" if line.startswith(GONE) else line for line in healthy_pci.splitlines()
    )
    check = compare_nics(parse_lspci(healthy_pci), parse_lspci(dead))
    result = classify_topology(parse_topo(renumbered), check)
    assert result.status == "FAIL"
    assert result.findings[0].bus_id == GONE


def test_moved_bus_numbers_do_not_name_a_card(renumbered: str, healthy_pci: str) -> None:
    """Bus numbers can shift, so an old address no longer points at the lost card."""
    moved = "\n".join(
        line.replace("0000:99:", "0000:98:") for line in healthy_pci.splitlines()
        if not line.startswith(GONE)
    )
    check = compare_nics(parse_lspci(healthy_pci), parse_lspci(moved))
    finding = classify_topology(parse_topo(renumbered), check).findings[0]
    assert finding.code == "NIC_OFF_PCIE"
    assert finding.bus_id is None
    assert GONE not in finding.message
    assert "slot map" in finding.message


def test_moved_bus_numbers_with_every_card_present_stay_on_watch(
    renumbered: str, healthy_pci: str
) -> None:
    moved = healthy_pci.replace("0000:99:", "0000:98:")
    check = compare_nics(parse_lspci(healthy_pci), parse_lspci(moved))
    assert classify_topology(parse_topo(renumbered), check).status == "WARN"


def test_two_missing_nics_name_both_gpus(healthy_topo: str) -> None:
    result = classify_topology(_without(parse_topo(healthy_topo), "NIC3", "NIC6"))
    assert _codes(result) == ["NIC_MISSING"]
    assert result.findings[0].gpu_index is None
    assert "GPU3" in result.findings[0].message
    assert "GPU6" in result.findings[0].message


def test_missing_nic_does_not_hide_a_nic_in_the_wrong_slot(day1_topo_degraded: str) -> None:
    """NIC3 is in the wrong slot and NIC5 is missing. The wrong slot is still a drain."""
    result = classify_topology(_without(parse_topo(day1_topo_degraded), "NIC5"))
    assert result.status == "FAIL"
    assert set(_codes(result)) == {"RAIL_NOT_PIX", "NIC_MISSING"}


def test_missing_nic_does_not_hide_a_broken_nvlink(renumbered: str) -> None:
    matrix = parse_topo(renumbered)
    matrix.links["GPU0"]["GPU1"] = matrix.links["GPU1"]["GPU0"] = "NODE"
    result = classify_topology(matrix)
    assert result.status == "FAIL"
    assert result.nvlink_ok is False


def test_no_nics_at_all_is_not_a_pass(healthy_topo: str) -> None:
    matrix = _without(parse_topo(healthy_topo), *[f"NIC{i}" for i in range(8)])
    result = classify_topology(matrix)
    assert result.status == "UNKNOWN"
    assert "0 NICs" in result.findings[0].message


def test_lspci_without_a_domain_matches_one_with_it(healthy_pci: str) -> None:
    short = healthy_pci.replace("0000:", "")
    check = compare_nics(parse_lspci(healthy_pci), parse_lspci(short))
    assert check.missing == []
    assert check.lost == 0
    assert check.moved is False


def test_bios_update_that_moves_every_card_loses_none(renumbered: str) -> None:
    check = compare_nics(parse_lspci(DELL_BEFORE), parse_lspci(DELL_AFTER))
    assert (check.lost, check.moved) == (0, True)
    finding = classify_topology(parse_topo(renumbered), check).findings[0]
    assert (finding.code, finding.severity) == ("NIC_MISSING", "WARN")
    assert "healthy copy is out of date" in finding.message
    assert "PCIe still sees every card" not in " ".join(finding.steps)


def test_card_that_dies_after_the_bios_update_is_a_drain_without_an_address(
    renumbered: str,
) -> None:
    """The old copy holds four ConnectX-7 addresses that no longer mean anything."""
    now = "".join(line for line in DELL_AFTER.splitlines(True) if not line.startswith("da:"))
    check = compare_nics(parse_lspci(DELL_BEFORE), parse_lspci(now))
    assert check.lost == 1
    finding = classify_topology(parse_topo(renumbered), check).findings[0]
    assert (finding.code, finding.severity) == ("NIC_OFF_PCIE", "FAIL")
    assert finding.bus_id is None
    assert "healthy copy is out of date" in finding.message
    for old in ("2a:00", "54:00", "67:00", "d1:00", "e3:00"):
        assert old not in finding.message


def test_added_card_does_not_hide_a_dead_one(renumbered: str, nic_dir: Path) -> None:
    """A 10G card went in after the healthy copy was saved, then a ConnectX-7 died."""
    healthy = parse_lspci((nic_dir / "lspci_healthy.txt").read_text(encoding="utf-8"))
    now = parse_lspci((nic_dir / "lspci_card_added_nic_gone.txt").read_text(encoding="utf-8"))
    assert len(healthy) == len(now)
    result = classify_topology(parse_topo(renumbered), compare_nics(healthy, now))
    assert result.status == "FAIL"
    assert result.findings[0].bus_id == GONE


def test_same_model_at_a_new_address_is_not_called_healthy(
    renumbered: str, healthy_pci: str
) -> None:
    """One ConnectX-7 gone and one new: a card that moved, or a dead one and a new one."""
    now = healthy_pci.replace("0000:5e:", "0000:5d:")
    check = compare_nics(parse_lspci(healthy_pci), parse_lspci(now))
    finding = classify_topology(parse_topo(renumbered), check).findings[0]
    assert finding.severity == "WARN"
    assert "slot map" in " ".join(finding.steps)
    assert "PCIe still sees every card" not in " ".join(finding.steps)


def test_a_tech_is_told_to_confirm_the_slot_before_pulling_a_card(
    renumbered: str, healthy_pci: str, gone_pci: str
) -> None:
    check = compare_nics(parse_lspci(healthy_pci), parse_lspci(gone_pci))
    steps = classify_topology(parse_topo(renumbered), check).findings[0].steps
    confirm = next(i for i, step in enumerate(steps) if "slot map" in step)
    reseat = next(i for i, step in enumerate(steps) if step.startswith("Reseat"))
    assert confirm < reseat
    assert "BIOS update" in steps[confirm]


def test_new_card_names_in_lspci_do_not_look_like_lost_cards(healthy_pci: str) -> None:
    """The name comes from a database on the server, so an update can rename every card."""
    old_names = healthy_pci.replace("MT2910 Family [ConnectX-7]", "Device 1021")
    assert compare_nics(parse_lspci(old_names), parse_lspci(healthy_pci)).lost == 0
    now = "".join(line for line in healthy_pci.splitlines(True) if not line.startswith(GONE))
    check = compare_nics(parse_lspci(old_names), parse_lspci(now))
    assert [nic.address for nic in check.missing] == [GONE]
    assert check.lost == 1


def test_text_that_is_not_lspci_is_refused() -> None:
    with pytest.raises(ParseError):
        parse_lspci("NVIDIA-SMI has failed")
    with pytest.raises(ParseError):
        parse_lspci("0000:1b:00.0 3D controller: NVIDIA Corporation GH100 [H100 SXM5 80GB]\n")


def _run(healthy_dir: Path, nic_dir: Path, *extra: str) -> int:
    return main(
        [
            "triage", "--node", "gpu-h100-r04u12",
            "--query", str(healthy_dir / "nvidia_smi_q_thermal_ecc.txt"),
            "--topo", str(nic_dir / "nvidia_smi_topo.txt"),
            *extra,
        ]
    )  # fmt: skip


def test_cli_watches_without_pcie_data(healthy_dir: Path, nic_dir: Path, capsys) -> None:
    rc = _run(healthy_dir, nic_dir)
    out = capsys.readouterr().out
    assert rc == 0
    assert "TRIAGE WARN" in out
    assert "ACTION  watch the node" in out
    assert "scontrol" not in out


def test_cli_drains_when_the_card_is_gone(healthy_dir: Path, nic_dir: Path, capsys) -> None:
    rc = _run(
        healthy_dir, nic_dir,
        "--pci", str(nic_dir / "lspci_nic_gone.txt"),
        "--pci-baseline", str(nic_dir / "lspci_healthy.txt"),
        "--json",
    )  # fmt: skip
    payload = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert payload["verdict"] == "FAIL"
    assert GONE in payload["drain_command"]
    assert "mismatch" not in payload["drain_command"]
    assert payload["topology"]["findings"][0]["steps"]


@pytest.mark.parametrize("flag", ["--pci", "--pci-baseline"])
def test_cli_needs_both_pcie_files(healthy_dir: Path, nic_dir: Path, flag: str, capsys) -> None:
    with pytest.raises(SystemExit) as error:
        _run(healthy_dir, nic_dir, flag, str(nic_dir / "lspci_healthy.txt"))
    assert error.value.code == 2
    assert "--pci-baseline" in capsys.readouterr().err
