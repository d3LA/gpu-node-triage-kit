"""Parse `nvidia-smi nvlink -s` and `nvidia-smi nvlink -e` text dumps.

documented: an active link shows its speed and a link that is down shows as inactive.
https://manpages.ubuntu.com/manpages/resolute/man1/nvidia-smi.1.html
"""

from __future__ import annotations

import re

from gpu_triage.errors import ParseError
from gpu_triage.models import NvlinkGpu

# documented: 18 links on an H100, each at 26562 MB/s or more.
# https://docs.nvidia.com/health-validation/reference/checks/nvlink
# The H200 SXM uses the same NVLink 4 generation. H100 PCIe and the NVL cards leave links
# unused, and Blackwell prints other counters, so these limits do not fit them.
LINKS_PER_GPU = 18
COVERED_RE = re.compile(r"\bH[12]00\b(?!.*\b(?:PCIe|NVL)\b)", re.IGNORECASE)

GPU_RE = re.compile(r"^GPU (\d+): (.+?)(?:\s+\(UUID: ([^)]+)\))?$")
ERROR_RE = re.compile(r"^Link (\d+): (Replay|Recovery|CRC) Errors: (\d+)$", re.IGNORECASE)
STATE_RE = re.compile(r"^Link (\d+):\s*(.*)$")
SPEED_RE = re.compile(r"^(\d+(?:\.\d+)?) GB/s$")
ALL_INACTIVE = "all links are inactive"
# documented: the three counters of NVLink 4, in the manual above.
COUNTERS = ("replay", "recovery", "crc")


def _speed(state: str, gpu: NvlinkGpu, link: int) -> float | None:
    """Return the speed in GB/s, or None for an inactive link.

    A blank state is inactive too: web pages drop `<inactive>` as if it were an HTML tag.
    """
    if state.strip("<>").lower() in {"", "inactive"}:
        return None
    match = SPEED_RE.match(state)
    if not match:
        raise ParseError(f"GPU {gpu.index} link {link}: cannot read the link state {state!r}")
    return float(match[1])


def parse_nvlink(text: str) -> list[NvlinkGpu]:
    """Read one reading: `nvlink -s`, with or without `nvlink -e` in the same text."""
    if not text.strip():
        raise ParseError("empty nvidia-smi nvlink dump")

    gpus: dict[int, NvlinkGpu] = {}
    gpu: NvlinkGpu | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if match := GPU_RE.match(line):
            index, name, uuid = int(match[1]), match[2], match[3]
            if not COVERED_RE.search(name):
                raise ParseError(f"this check covers H100 and H200 SXM GPUs, not {name}")
            gpu = gpus.setdefault(index, NvlinkGpu(index, name, uuid))
            if gpu.uuid != uuid:
                raise ParseError(f"GPU {index} has two UUIDs, so the text mixes different GPUs")
            continue
        # `nvlink -R` output often sits in the same file and says nothing about the link state.
        if gpu is None or "Remote Device" in line:
            continue
        if ALL_INACTIVE in line.lower():
            gpu.links = dict.fromkeys(range(LINKS_PER_GPU))
        elif match := ERROR_RE.match(line):
            counters, kind = gpu.errors.setdefault(int(match[1]), {}), match[2].lower()
            if kind in counters:
                raise ParseError("the text holds two readings, so save them in separate files")
            counters[kind] = int(match[3])
        elif match := STATE_RE.match(line):
            link = int(match[1])
            if link in gpu.links:
                raise ParseError("the text holds two readings, so save them in separate files")
            gpu.links[link] = _speed(match[2], gpu, link)

    # One GPU without link states is a gap, and `nvlink.py` reports it.
    if not any(gpu.links for gpu in gpus.values()):
        raise ParseError("no link states found, expected `nvidia-smi nvlink -s` output")
    return [gpus[index] for index in sorted(gpus)]
