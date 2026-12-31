"""Verify NVLink mesh health and that every GPU has a NIC close to it."""

from __future__ import annotations

import re

from gpu_triage.completeness import node_verdict
from gpu_triage.models import Finding, NicCheck, TopoMatrix, TopologyTriage

NVLINK_RE = re.compile(r"^NV\d+$", re.IGNORECASE)

# The maintainer's rule: a GPU passes when at least one NIC is PIX or PXB to it, whatever the NIC's
# number. A GPU without one is a fault only when another GPU has one, because some servers have no
# PCIe switch between GPU and NIC. Neither path crosses the CPU's host bridge, and NCCL allows
# GPUDirect RDMA up to PXB by default. Both lists run from near to far.
NEAR_LINKS = ("PIX", "PXB")
FAR_LINKS = ("PHB", "NODE", "SYS")

# The maintainer's rule: watch while the logs and data are being checked, and
# drain once they point to physical work.
CHECK_PCIE_STEPS = [
    "Take another reading with `sudo nvidia-smi topo -m`.",
    "Read `dmesg` and the BMC SEL for PCIe errors.",
    "Save `lspci -D` and compare it with a healthy copy: --pci now.txt --pci-baseline healthy.txt",
]
CHECK_SOFTWARE_STEPS = [
    "PCIe still sees every card, so check the NIC driver and firmware: `dmesg | grep mlx5`",
    "Drain first if the fix would interrupt running jobs, such as a driver reload.",
]
OUT_OF_DATE_STEPS = [
    "Find out what changed since the healthy copy was saved, such as a BIOS update, a part swap "
    "or a new card.",
    "Check every rail NIC against the server's slot map.",
    "If every card is there, check the NIC driver and firmware, then save a new healthy copy.",
]
NO_NVLINK_STEPS = [
    "Compare this matrix with a healthy copy from the same server model.",
    "If the copy has no NV# either, the server was built that way. Another reading will look the "
    "same.",
    "If the copy has NV#, the server lost its NVLinks. Read each link with `nvidia-smi nvlink -s`.",
]
NO_NEAR_NIC_STEPS = [
    "Compare this matrix with a healthy copy from the same server model.",
    "If they match, the wiring has not changed. Another reading will look the same.",
    "If they differ, compare the cards too: --pci now.txt --pci-baseline healthy.txt",
]
PHYSICAL_STEPS = [
    "Save `dmesg` and the BMC SEL before powering off.",
    "Confirm the slot before pulling a card: match the PCIe address to the server's slot map, and "
    "check that the healthy copy is newer than the last BIOS update or part swap.",
    "Reseat the card, then the riser or internal cable. Do one part at a time and run `lspci` "
    "after each.",
    "Swap in a known good card.",
    "If the known good card is missing too, suspect the slot, the riser or the PCIe switch.",
]

# The maintainer's rule: find the cause before a reset clears the clues, then
# prove the repair under a real load. The limits come from NVIDIA DCGM.
NVLINK_REPAIR_STEPS = [
    "Before any reset, save `nvidia-bug-report.sh`, `dmesg` and the error counters from "
    "`nvidia-smi nvlink -e`.",
    "Find the far end with `nvidia-smi nvlink -R`. Links down on one GPU point to that GPU or its "
    "connection. Links down on several GPUs to one NVSwitch point to that NVSwitch.",
    "Reset the GPU, then restart the server if the link is still down.",
    "Run a burn-in with `dcgmi diag -r 4 -p nvbandwidth.is_allowed=true` and the NCCL tests "
    "installed, then loop an NCCL all-reduce test.",
    "Compare the counters before and after. Replace the failed part after any replay or recovery "
    "error, 100 or more CRC errors per second or another inactive link. For fewer CRC errors, run "
    "a longer test and replace the part if they keep climbing.",
    "Return the compute node to the pool if it passes and keep watching that link. If it drops "
    "again, replace the part.",
]
NVLINK_STEPS = [
    "Read every link with `nvidia-smi nvlink -s` and take a second reading. Drain the compute node "
    "if a link is still inactive.",
    *NVLINK_REPAIR_STEPS,
]


def _gpu_index(name: str) -> int:
    match = re.search(r"(\d+)$", name)
    return int(match.group(1)) if match else -1


def _nics_at(matrix: TopoMatrix, gpu: str, links: tuple[str, ...]) -> list[str]:
    """The NICs that reach this GPU over one of these links, in the order of the links."""
    row = matrix.links.get(gpu, {})
    return [nic for link in links for nic in matrix.nics if row.get(nic, "").upper() == link]


def _rail(matrix: TopoMatrix, gpu: str, nic: str | None) -> dict:
    return {
        "gpu": gpu,
        "gpu_index": _gpu_index(gpu),
        "expected_nic": nic,
        "expected_link": matrix.links.get(gpu, {}).get(nic, "MISSING") if nic else "MISSING",
        "pix_nics": _nics_at(matrix, gpu, ("PIX",)),
        "numa": matrix.numa_affinity.get(gpu),
        "nic_legend": matrix.nic_legend.get(nic, "") if nic else "",
    }


def _missing_nic_finding(matrix: TopoMatrix, no_near: list[str], pci: NicCheck | None) -> Finding:
    """Say which GPU lost its NIC, and whether PCIe still sees the card."""
    message = f"{len(matrix.nics)} NICs listed for {len(matrix.gpus)} GPUs"
    if no_near:
        message += f"; no PIX or PXB NIC for {', '.join(no_near)}"
    else:
        message += "; every GPU has a PIX or PXB NIC"
    gpu_index = _gpu_index(no_near[0]) if len(no_near) == 1 else None

    if pci is None:
        return Finding("NIC_MISSING", "WARN", message, gpu_index, steps=CHECK_PCIE_STEPS)
    out_of_date = "the healthy copy is out of date because cards sit at new addresses"
    if not pci.lost and pci.moved:
        message += f"; no card is lost, but {out_of_date}"
        return Finding("NIC_MISSING", "WARN", message, gpu_index, steps=OUT_OF_DATE_STEPS)
    if not pci.lost:
        return Finding("NIC_MISSING", "WARN", message, gpu_index, steps=CHECK_SOFTWARE_STEPS)

    bus_id = None
    if pci.lost == len(pci.missing):
        cards = ", ".join(f"{nic.address} ({nic.name})" for nic in pci.missing)
        message += f"; PCIe no longer sees {cards}"
        bus_id = pci.missing[0].address if len(pci.missing) == 1 else None
    else:
        message += (
            f"; PCIe lost {pci.lost} network card(s), but {out_of_date}, so find the card with "
            "the server's slot map"
        )
    return Finding("NIC_OFF_PCIE", "FAIL", message, gpu_index, bus_id, steps=PHYSICAL_STEPS)


def _unclear_finding(matrix: TopoMatrix) -> Finding | None:
    """Say why this reading cannot be judged by the PIX or PXB rule, if that is so."""
    if matrix.nics_found is not None:
        reason = (
            f"the list is cut off and shows {len(matrix.nics)} of {matrix.nics_found} NICs, "
            "so a near NIC can be missing from it"
        )
    elif not matrix.nics:
        reason = (
            f"0 NICs listed for {len(matrix.gpus)} GPUs, so the reading does not show how the GPUs "
            "reach the network"
        )
    elif not any(_nics_at(matrix, gpu, NEAR_LINKS) for gpu in matrix.gpus):
        reason = (
            "no GPU has a PIX or PXB NIC, which is normal in a server that has no PCIe switch "
            "between GPU and NIC, such as a GB200"
        )
    else:
        return None
    return Finding("RAIL_UNKNOWN", "UNKNOWN", reason, steps=NO_NEAR_NIC_STEPS)


def _check_rails(
    matrix: TopoMatrix, pci: NicCheck | None
) -> tuple[list[Finding], list[dict], bool | None]:
    """Every GPU needs a near NIC. NIC numbers follow the order the system found the cards in.

    The last value says if every GPU has one, or None when the reading does not show it."""
    near = {gpu: _nics_at(matrix, gpu, NEAR_LINKS) for gpu in matrix.gpus}
    no_near = [gpu for gpu in matrix.gpus if not near[gpu]]
    paired = {nic for nics in near.values() for nic in nics}
    unpaired = [nic for nic in matrix.nics if nic not in paired]

    near_rails = [_rail(matrix, gpu, next(iter(near[gpu]), None)) for gpu in matrix.gpus]
    # The maintainer's rule: a card that PCIe lost is a fault, whatever the matrix shows.
    lost = [_missing_nic_finding(matrix, no_near, pci)] if pci and pci.lost else []
    unclear = _unclear_finding(matrix)
    if unclear:
        return lost or [unclear], near_rails, None
    if not no_near:
        return lost, near_rails, True

    if len(matrix.nics) < len(matrix.gpus):
        findings = [
            Finding(
                code="RAIL_NOT_PIX",
                severity="FAIL",
                message=(
                    f"{nic} is not PIX or PXB to any GPU, expected one of {', '.join(no_near)}"
                ),
            )
            for nic in unpaired
        ]
        findings.extend(lost or [_missing_nic_finding(matrix, no_near, pci)])
        return findings, near_rails, False

    findings = []
    rail_map = []
    for gpu in matrix.gpus:
        if near[gpu]:
            rail_map.append(_rail(matrix, gpu, near[gpu][0]))
            continue
        # One NIC without a GPU and one GPU without a NIC belong together. With more than one spare
        # NIC, such as storage cards, the reading cannot say which one the GPU should have.
        nic = unpaired[0] if len(unpaired) == len(no_near) == 1 else None
        far = _nics_at(matrix, gpu, FAR_LINKS)
        rail = _rail(matrix, gpu, nic or next(iter(far), None))
        rail_map.append(rail)
        findings.extend(_far_rail_findings(rail, nic))
    return findings + lost, rail_map, False


def _far_rail_findings(rail: dict, nic: str | None) -> list[Finding]:
    gpu, link = rail["gpu"], rail["expected_link"]
    legend = f" ({rail['nic_legend']})" if nic and rail["nic_legend"] else ""
    pair = f"{gpu}<->{nic} is {link}" if nic else f"{gpu}'s closest NIC is {link}"
    messages = [("RAIL_NOT_PIX", f"{pair}, expected PIX or PXB for GPUDirect RDMA{legend}")]
    if link.upper() in FAR_LINKS:
        crossing = " and crosses the SMP interconnect" if link.upper() == "SYS" else ""
        messages.append(
            (
                "RAIL_FAR_PATH",
                f"{gpu} primary NIC path is {link}: traffic leaves the local PCIe switch{crossing}",
            )
        )
    messages.append(
        ("RAIL_NO_PIX", f"{gpu} has no PIX or PXB NIC; GPUDirect RDMA cannot stay on-rail")
    )
    return [Finding(code, "FAIL", text, rail["gpu_index"]) for code, text in messages]


def _check_nvlink(matrix: TopoMatrix) -> tuple[list[Finding], bool | None]:
    """The maintainer's rule: some links missing is a fault. No NVLink at all is UNKNOWN, because
    the reading cannot tell a server built without NVLink from one that lost all of it."""
    gpus = matrix.gpus
    links = [matrix.links.get(src, {}).get(dst, "") for src in gpus for dst in gpus if src != dst]
    if links and not any(NVLINK_RE.match(link) for link in links):
        message = (
            "no GPU shows NVLink (NV#) to another GPU, which is normal in a server built without "
            "it, such as one with L40S cards"
        )
        return [Finding("NVLINK_UNKNOWN", "UNKNOWN", message, steps=NO_NVLINK_STEPS)], None

    findings: list[Finding] = []
    nvlink_ok = True
    for src in gpus:
        row = matrix.links.get(src, {})
        for dst in gpus:
            if src == dst:
                continue
            link = row.get(dst, "MISSING")
            if not NVLINK_RE.match(link):
                steps = NVLINK_STEPS if nvlink_ok else []
                nvlink_ok = False
                findings.append(
                    Finding(
                        code="NVLINK_NOT_NV",
                        severity="FAIL",
                        message=(
                            f"{src}<->{dst} is {link}, expected NV# bonded NVLink; "
                            "read each link with `nvidia-smi nvlink -s`"
                        ),
                        gpu_index=_gpu_index(src),
                        steps=steps,
                    )
                )
    return findings, nvlink_ok


def classify_topology(matrix: TopoMatrix, pci: NicCheck | None = None) -> TopologyTriage:
    gpus = matrix.gpus
    findings, nvlink_ok = _check_nvlink(matrix)
    rail_findings, rail_map, rail_aligned = _check_rails(matrix, pci)
    findings.extend(rail_findings)

    if not gpus:
        nvlink_ok = False
        findings.append(
            Finding(code="NO_GPUS", severity="FAIL", message="topology matrix contains no GPUs")
        )

    status = node_verdict(str(finding.severity) for finding in findings).value
    if status == "PASS":
        findings.append(
            Finding(
                code="TOPOLOGY_OK",
                severity="PASS",
                message=(
                    f"NVLink mesh intact across {len(gpus)} GPUs; "
                    "every GPU has a PIX or PXB NIC"
                ),
            )
        )

    return TopologyTriage(
        nvlink_ok=nvlink_ok,
        rail_aligned=rail_aligned,
        status=status,
        findings=findings,
        rail_map=rail_map,
    )
