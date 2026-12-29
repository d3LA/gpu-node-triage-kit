"""Verify NVLink mesh health and 1:1 PIX GPU-to-NIC rail alignment."""

from __future__ import annotations

import re

from gpu_triage.models import Finding, NicCheck, TopoMatrix, TopologyTriage

NVLINK_RE = re.compile(r"^NV\d+$", re.IGNORECASE)
FAR_LINKS = {"NODE", "PHB", "SYS", "PXB"}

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


def _missing_nic_finding(matrix: TopoMatrix, no_pix: list[str], pci: NicCheck | None) -> Finding:
    """Say which GPU lost its NIC, and whether PCIe still sees the card."""
    message = f"{len(matrix.nics)} NICs listed for {len(matrix.gpus)} GPUs"
    if no_pix:
        message += f"; no PIX NIC for {', '.join(no_pix)}"
    gpu_index = _gpu_index(no_pix[0]) if len(no_pix) == 1 else None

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


def _match_rails_by_pix(
    matrix: TopoMatrix, pci: NicCheck | None
) -> tuple[list[Finding], list[dict]]:
    """With a NIC missing, the numbers no longer line up, so go by the PIX links."""
    rail_map: list[dict] = []
    for src in matrix.gpus:
        row = matrix.links.get(src, {})
        pix_nics = [nic for nic in matrix.nics if row.get(nic, "").upper() == "PIX"]
        nic = pix_nics[0] if pix_nics else None
        rail_map.append(
            {
                "gpu": src,
                "gpu_index": _gpu_index(src),
                "expected_nic": nic,
                "expected_link": "PIX" if nic else "MISSING",
                "pix_nics": pix_nics,
                "numa": matrix.numa_affinity.get(src),
                "nic_legend": matrix.nic_legend.get(nic, "") if nic else "",
            }
        )

    no_pix = [rail["gpu"] for rail in rail_map if not rail["pix_nics"]]
    paired = {nic for rail in rail_map for nic in rail["pix_nics"]}
    findings = [
        Finding(
            code="RAIL_NOT_PIX",
            severity="FAIL",
            message=f"{nic} is not PIX to any GPU, expected PIX to one of {', '.join(no_pix)}",
        )
        for nic in matrix.nics
        if nic not in paired
    ]
    findings.append(_missing_nic_finding(matrix, no_pix, pci))
    return findings, rail_map


def classify_topology(matrix: TopoMatrix, pci: NicCheck | None = None) -> TopologyTriage:
    findings: list[Finding] = []
    rail_map: list[dict] = []
    nvlink_ok = True
    rail_aligned = True

    gpus = matrix.gpus
    nics = matrix.nics
    nic_missing = len(nics) < len(gpus)

    for i, src in enumerate(gpus):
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

        if nic_missing:
            continue

        expected_nic = nics[i]
        pix_nics = [nic for nic in nics if row.get(nic, "").upper() == "PIX"]
        primary_link = row.get(expected_nic, "MISSING")
        numa = matrix.numa_affinity.get(src)
        legend = matrix.nic_legend.get(expected_nic, "")

        rail_map.append(
            {
                "gpu": src,
                "gpu_index": _gpu_index(src),
                "expected_nic": expected_nic,
                "expected_link": primary_link,
                "pix_nics": pix_nics,
                "numa": numa,
                "nic_legend": legend,
            }
        )

        if primary_link.upper() != "PIX":
            rail_aligned = False
            findings.append(
                Finding(
                    code="RAIL_NOT_PIX",
                    severity="FAIL",
                    message=(
                        f"{src}<->{expected_nic} is {primary_link}, expected PIX "
                        f"rail-aligned path for GPUDirect RDMA"
                        + (f" ({legend})" if legend else "")
                    ),
                    gpu_index=_gpu_index(src),
                )
            )
            if primary_link.upper() in FAR_LINKS:
                findings.append(
                    Finding(
                        code="RAIL_FAR_PATH",
                        severity="FAIL",
                        message=(
                            f"{src} primary NIC path is {primary_link}: traffic leaves the "
                            "local PCIe switch"
                            + (
                                " and crosses the SMP interconnect"
                                if primary_link.upper() == "SYS"
                                else ""
                            )
                        ),
                        gpu_index=_gpu_index(src),
                    )
                )

        if pix_nics and expected_nic not in pix_nics:
            rail_aligned = False
            findings.append(
                Finding(
                    code="RAIL_WRONG_NIC",
                    severity="FAIL",
                    message=(
                        f"{src} PIX peer is {', '.join(pix_nics)}, expected {expected_nic}"
                    ),
                    gpu_index=_gpu_index(src),
                )
            )
        elif not pix_nics:
            rail_aligned = False
            findings.append(
                Finding(
                    code="RAIL_NO_PIX",
                    severity="FAIL",
                    message=f"{src} has no PIX NIC; GPUDirect RDMA cannot stay on-rail",
                    gpu_index=_gpu_index(src),
                )
            )

    if nic_missing:
        rail_aligned = False
        rail_findings, rail_map = _match_rails_by_pix(matrix, pci)
        findings.extend(rail_findings)

    if not gpus:
        nvlink_ok = False
        findings.append(
            Finding(code="NO_GPUS", severity="FAIL", message="topology matrix contains no GPUs")
        )

    if any(finding.severity == "FAIL" for finding in findings):
        status = "FAIL"
    else:
        status = "WARN" if findings else "PASS"
    if status == "PASS":
        findings.append(
            Finding(
                code="TOPOLOGY_OK",
                severity="PASS",
                message=(
                    f"NVLink mesh intact across {len(gpus)} GPUs; "
                    f"1:1 PIX rail alignment for {len(nics)} NICs"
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
