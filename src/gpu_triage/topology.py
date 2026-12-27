"""Verify NVLink mesh health and 1:1 PIX GPU-to-NIC rail alignment."""

from __future__ import annotations

import re

from gpu_triage.models import Finding, TopoMatrix, TopologyTriage

NVLINK_RE = re.compile(r"^NV\d+$", re.IGNORECASE)
FAR_LINKS = {"NODE", "PHB", "SYS", "PXB"}


def _gpu_index(name: str) -> int:
    match = re.search(r"(\d+)$", name)
    return int(match.group(1)) if match else -1


def classify_topology(matrix: TopoMatrix) -> TopologyTriage:
    findings: list[Finding] = []
    rail_map: list[dict] = []
    nvlink_ok = True
    rail_aligned = True

    gpus = matrix.gpus
    nics = matrix.nics

    for i, src in enumerate(gpus):
        row = matrix.links.get(src, {})
        for dst in gpus:
            if src == dst:
                continue
            link = row.get(dst, "MISSING")
            if not NVLINK_RE.match(link):
                nvlink_ok = False
                findings.append(
                    Finding(
                        code="NVLINK_NOT_NV",
                        severity="FAIL",
                        message=(
                            f"{src}<->{dst} is {link}, expected NV# bonded NVLink "
                            "(SYS/NODE/PHB means the GPUs fell back to PCIe/UPI)"
                        ),
                        gpu_index=_gpu_index(src),
                    )
                )

        expected_nic = nics[i] if i < len(nics) else None
        pix_nics = [nic for nic in nics if row.get(nic, "").upper() == "PIX"]
        primary_link = row.get(expected_nic, "MISSING") if expected_nic else "MISSING"
        numa = matrix.numa_affinity.get(src)
        legend = matrix.nic_legend.get(expected_nic, "") if expected_nic else ""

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

        if expected_nic is None:
            rail_aligned = False
            findings.append(
                Finding(
                    code="NIC_MISSING",
                    severity="FAIL",
                    message=f"{src} has no matching NIC column for 1:1 rail alignment",
                    gpu_index=_gpu_index(src),
                )
            )
            continue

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

    if not gpus:
        nvlink_ok = False
        findings.append(
            Finding(code="NO_GPUS", severity="FAIL", message="topology matrix contains no GPUs")
        )

    status = "PASS" if nvlink_ok and rail_aligned and not findings else "FAIL"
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
