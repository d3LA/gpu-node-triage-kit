"""A GPU passes when at least one NIC is PIX or PXB to it, whatever the NIC's number.

The maintainer's rule from 2026-12-30. The first two layouts are documented in real readings:
DGX H100, also in NVIDIA's guide with NODE inside one CPU:
https://www.juniper.net/documentation/us/en/software/jvd/jvd-ai-dc-apstra-nvidia-weka/nvidia_configuration.html
H100 server with 10 NICs: https://github.com/triton-lang/triton/issues/4502
"""

import pytest

from gpu_triage.models import TopoMatrix
from gpu_triage.topology import classify_topology

GPUS = [f"GPU{i}" for i in range(8)]
DGX_H100 = {"own": [0, 3, 4, 5, 6, 9, 10, 11], "nics": 12, "own_link": "PXB", "same_cpu": "SYS"}
TEN_NICS = {"own": [0, 1, 2, 5, 6, 7, 8, 9], "nics": 10, "own_link": "PIX", "same_cpu": "NODE"}
SAME_NUMBERS = {"own": list(range(8)), "nics": 8, "own_link": "PIX", "same_cpu": "NODE"}


def matrix(own: list[int], nics: int, own_link: str, same_cpu: str) -> TopoMatrix:
    names = [f"NIC{i}" for i in range(nics)]
    links: dict[str, dict[str, str]] = {}
    for i, gpu in enumerate(GPUS):
        row = {other: "X" if other == gpu else "NV18" for other in GPUS}
        for j, nic in enumerate(names):
            # The first own NIC of CPU 1 marks where its NICs begin.
            near_cpu = (i < 4) == (j < own[4])
            row[nic] = own_link if j == own[i] else same_cpu if near_cpu else "SYS"
        links[gpu] = row
    return TopoMatrix(
        devices=GPUS + names,
        gpus=GPUS,
        nics=names,
        links=links,
        cpu_affinity={},
        numa_affinity={gpu: str(i // 4) for i, gpu in enumerate(GPUS)},
        nic_legend={},
    )


@pytest.mark.parametrize("layout", [DGX_H100, TEN_NICS, SAME_NUMBERS], ids=["dgx", "ten", "same"])
def test_a_healthy_server_passes_whatever_the_nic_numbers(layout: dict) -> None:
    result = classify_topology(matrix(**layout))
    assert result.status == "PASS"
    assert result.rail_aligned is True
    assert [rail["expected_nic"] for rail in result.rail_map] == [f"NIC{n}" for n in layout["own"]]
    assert {rail["expected_link"] for rail in result.rail_map} == {layout["own_link"]}


@pytest.mark.parametrize("layout", [DGX_H100, TEN_NICS, SAME_NUMBERS], ids=["dgx", "ten", "same"])
@pytest.mark.parametrize("link", ["PHB", "NODE", "SYS"])
def test_a_gpu_without_a_near_nic_still_fails(layout: dict, link: str) -> None:
    broken = matrix(**layout)
    own = f"NIC{layout['own'][3]}"
    broken.links["GPU3"][own] = link
    result = classify_topology(broken)
    assert result.status == "FAIL"
    assert result.rail_aligned is False
    failed = [finding for finding in result.findings if finding.severity == "FAIL"]
    assert {finding.gpu_index for finding in failed} == {3}
    assert "RAIL_NOT_PIX" in {finding.code for finding in failed}


def test_the_report_names_a_near_nic_with_pix_before_pxb() -> None:
    both = matrix(**DGX_H100)
    both.links["GPU3"]["NIC8"] = "PIX"
    rail = classify_topology(both).rail_map[3]
    assert (rail["expected_nic"], rail["expected_link"]) == ("NIC8", "PIX")


def test_the_healthy_message_does_not_claim_matching_numbers() -> None:
    messages = [finding.message for finding in classify_topology(matrix(**DGX_H100)).findings]
    assert messages == ["NVLink mesh intact across 8 GPUs; every GPU has a PIX or PXB NIC"]


def test_a_missing_nic_is_matched_by_pxb_too() -> None:
    """Seven NICs for eight GPUs: only the GPU that lost its card is named."""
    lost = matrix(own=list(range(8)), nics=8, own_link="PXB", same_cpu="SYS")
    lost.nics.remove("NIC3")
    for row in lost.links.values():
        del row["NIC3"]
    result = classify_topology(lost)
    assert [(finding.code, finding.gpu_index) for finding in result.findings] == [("NIC_MISSING", 3)]


def test_spare_nics_are_not_blamed_for_a_far_path() -> None:
    """With storage NICs in the server, the reading cannot say which NIC GPU 3 should have."""
    broken = matrix(**DGX_H100)
    broken.links["GPU3"]["NIC5"] = "SYS"
    message = classify_topology(broken).findings[0].message
    assert message == "GPU3's closest NIC is SYS, expected PIX or PXB for GPUDirect RDMA"
