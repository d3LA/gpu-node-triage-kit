from gpu_triage.errors import ParseError
from gpu_triage.topo_parser import parse_topo
import pytest


def test_parse_healthy_nv18_mesh_and_pix_rails(day1_topo: str) -> None:
    matrix = parse_topo(day1_topo)
    assert matrix.gpus == [f"GPU{i}" for i in range(8)]
    assert matrix.nics == [f"NIC{i}" for i in range(8)]
    assert matrix.links["GPU0"]["GPU1"] == "NV18"
    assert matrix.links["GPU0"]["NIC0"] == "PIX"
    assert matrix.links["GPU7"]["NIC7"] == "PIX"
    assert matrix.links["GPU0"]["NIC7"] == "SYS"
    assert matrix.numa_affinity["GPU0"] == "0"
    assert matrix.numa_affinity["GPU7"] == "1"
    assert matrix.cpu_affinity["GPU0"] == "0-55"
    assert "mlx5_0" in matrix.nic_legend.get("NIC0", "")


def test_parse_degraded_rail_node_fallback(day1_topo_degraded: str) -> None:
    matrix = parse_topo(day1_topo_degraded)
    assert matrix.links["GPU3"]["NIC3"] == "NODE"
    assert matrix.links["GPU3"]["GPU4"] == "NV18"
    assert matrix.links["GPU2"]["NIC2"] == "PIX"


def test_empty_topo_raises() -> None:
    with pytest.raises(ParseError):
        parse_topo("   ")
