"""Parse `nvidia-smi topo -m` connectivity matrices."""

from __future__ import annotations

import re

from gpu_triage.errors import ParseError
from gpu_triage.models import TopoMatrix

NIC_LEGEND_RE = re.compile(
    r"(NIC\d+)\s*:\s*([^\n]+?)(?=\s{2,}NIC\d+:|$)",
    re.IGNORECASE,
)
# A column of the matrix, such as GPU0, NIC0 or mlx5_0.
DEVICE_RE = re.compile(r"(?:GPU|NIC)\d+|MLX.*", re.IGNORECASE)

# nvidia-smi underlines the header with control codes, and they stay in a saved file.
CONTROL_CODE_RE = re.compile(r"\x1b\[[0-9;]*m")

# "76 NICs found in the topology, only displaying 56 in the matrix."
CUT_OFF_RE = re.compile(r"(\d+) NICs? found in the topology, only displaying", re.IGNORECASE)


def _split_row(line: str) -> list[str]:
    return line.split()


def parse_topo(text: str) -> TopoMatrix:
    """Parse an nvidia-smi topology matrix into GPU/NIC link records."""
    if not text or not text.strip():
        raise ParseError("empty nvidia-smi topology dump")

    lines = CONTROL_CODE_RE.sub("", text).splitlines()
    header_idx = None
    headers: list[str] = []
    for i, line in enumerate(lines):
        tokens = _split_row(line)
        gpu_tokens = [t for t in tokens if t.upper().startswith("GPU")]
        if len(gpu_tokens) >= 2 and tokens[0].upper().startswith("GPU"):
            header_idx = i
            headers = tokens
            break

    if header_idx is None:
        raise ParseError("topology header row with GPU columns not found")

    devices: list[str] = []
    cpu_affinity: dict[str, str] = {}
    numa_affinity: dict[str, str] = {}
    # Header is typically: GPU0 GPU1 ... NIC0 ... CPU Affinity NUMA Affinity GPU NUMA ID
    # After split, "CPU" "Affinity" "NUMA" "Affinity" are separate tokens. Older drivers
    # end with NUMA Affinity. The devices come first.
    for token in headers:
        if token.upper() in ("CPU", "NUMA"):
            break
        if not DEVICE_RE.fullmatch(token):
            raise ParseError(f"topology header has a column it cannot read: {token}")
        devices.append(token)

    has_cpu = any(t.upper() == "CPU" for t in headers)
    has_numa = any(t.upper() == "NUMA" for t in headers)

    links: dict[str, dict[str, str]] = {}
    for line in lines[header_idx + 1 :]:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith("legend") or stripped.lower().startswith("nic legend"):
            break
        tokens = _split_row(line)
        if not tokens:
            continue
        row_name = tokens[0]
        if not (row_name.upper().startswith("GPU") or row_name.upper().startswith("NIC")):
            continue
        cells = tokens[1:]
        expected = len(devices)
        if len(cells) < expected:
            raise ParseError(
                f"topology row {row_name} has {len(cells)} cells, expected at least {expected}"
            )
        links[row_name] = {devices[i]: cells[i] for i in range(expected)}
        tail = cells[expected:]
        if row_name.upper().startswith("GPU") and tail:
            if has_cpu and has_numa and len(tail) >= 2:
                cpu_affinity[row_name] = tail[0]
                numa_affinity[row_name] = tail[1]
            elif has_numa:
                numa_affinity[row_name] = tail[-1]
            elif has_cpu:
                cpu_affinity[row_name] = tail[0]

    if not links:
        raise ParseError("no topology rows parsed")

    gpus = [d for d in devices if d.upper().startswith("GPU")]
    nics = [d for d in devices if d.upper().startswith("NIC") or d.upper().startswith("MLX")]

    nic_legend: dict[str, str] = {}
    legend_blob = "\n".join(lines)
    for match in NIC_LEGEND_RE.finditer(legend_blob):
        nic_legend[match.group(1)] = match.group(2).strip()

    cut_off = CUT_OFF_RE.search(legend_blob)

    return TopoMatrix(
        devices=devices,
        gpus=gpus,
        nics=nics,
        links=links,
        cpu_affinity=cpu_affinity,
        numa_affinity=numa_affinity,
        nic_legend=nic_legend,
        nics_found=int(cut_off.group(1)) if cut_off else None,
    )
