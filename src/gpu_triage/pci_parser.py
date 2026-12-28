"""Parse `lspci -D` and compare the network cards in two dumps.

inferred: NIC numbers follow the order the system found the cards in, so they can
move when a card disappears. A PCIe address (domain:bus:device.function) names the
path to the card and moves far less often.
"""

from __future__ import annotations

import re

from gpu_triage.errors import ParseError
from gpu_triage.models import NicCheck, PciNic

LINE_RE = re.compile(
    r"^(?:([0-9a-f]{4,8}):)?([0-9a-f]{2}:[0-9a-f]{2}\.[0-7])\s+([^:]+):\s+(.+)$", re.IGNORECASE
)
NIC_CLASSES = {"infiniband controller", "ethernet controller"}
# documented: reads from a card that stopped answering return all ones.
# https://docs.kernel.org/PCI/pci-error-recovery.html
# inferred: lspci prints that as revision ff.
NOT_ANSWERING = "(rev ff)"


def parse_lspci(text: str) -> dict[str, PciNic]:
    """Return the network cards in an `lspci -D` dump, keyed by PCIe address."""
    nics: dict[str, PciNic] = {}
    for line in text.splitlines():
        match = LINE_RE.match(line.strip())
        if not match or match[3].strip().lower() not in NIC_CLASSES:
            continue
        address = f"{match[1] or '0000'}:{match[2]}".lower()
        name = match[4].replace(NOT_ANSWERING, "").strip()
        nics[address] = PciNic(address, name, answers=NOT_ANSWERING not in match[4])
    if not nics:
        raise ParseError("no network cards found in the lspci dump, expected `lspci -D` output")
    return nics


def compare_nics(healthy: dict[str, PciNic], now: dict[str, PciNic]) -> NicCheck:
    """Compare a dump from now with one saved while the compute node was healthy."""
    working = {address for address, nic in now.items() if nic.answers}
    gone = [nic for address, nic in healthy.items() if nic.answers and address not in working]
    added = working - set(healthy)
    # Every new address may be an old card whose bus number moved.
    return NicCheck(gone=gone, lost=max(0, len(gone) - len(added)), moved=bool(added))
