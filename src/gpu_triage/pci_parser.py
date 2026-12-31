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
# documented: a virtual function is a share of a card. Turning it off takes no card away.
# https://docs.kernel.org/PCI/pci-iov-howto.html
SHARE_OF_A_CARD = "virtual function"


def parse_lspci(text: str) -> dict[str, PciNic]:
    """Return the network cards in an `lspci -D` dump, keyed by PCIe address."""
    nics: dict[str, PciNic] = {}
    shares = 0
    for line in text.splitlines():
        match = LINE_RE.match(line.strip())
        if not match or match[3].strip().lower() not in NIC_CLASSES:
            continue
        if SHARE_OF_A_CARD in match[4].lower():
            shares += 1
            continue
        address = f"{match[1] or '0000'}:{match[2]}".lower()
        name = match[4].replace(NOT_ANSWERING, "").strip()
        nics[address] = PciNic(address, name, answers=NOT_ANSWERING not in match[4])
    if shares and not nics:
        raise ParseError(
            "the lspci dump lists only virtual functions, so run `lspci -D` on the server itself"
        )
    if not nics:
        raise ParseError("no network cards found in the lspci dump, expected `lspci -D` output")
    return nics


def compare_nics(healthy: dict[str, PciNic], now: dict[str, PciNic]) -> NicCheck:
    """Compare a dump from now with one saved while the compute node was healthy.

    Cards are compared model by model, so a new card of another model cannot hide
    a lost one. Once a model shows up at a new address its old addresses mean
    nothing, and only the number of cards can say whether one is lost.
    """
    before = [nic for nic in healthy.values() if nic.answers]
    after = [nic for nic in now.values() if nic.answers]
    seen_now = {nic.address for nic in after}
    gone = [nic for nic in before if nic.address not in seen_now]
    moved_models = {nic.name for nic in after if nic.address not in healthy}
    moved_models &= {nic.name for nic in gone}

    missing = [nic for nic in gone if nic.name not in moved_models]
    lost = len(missing)
    for model in moved_models:
        count_before = sum(nic.name == model for nic in before)
        count_after = sum(nic.name == model for nic in after)
        lost += max(0, count_before - count_after)
    return NicCheck(missing=missing, lost=lost, moved=bool(moved_models))
