"""Export the fault library as one JSON file for the portfolio site."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Iterator

from gpu_triage.faultlib.generate import (
    Reading,
    fault_readings,
    healthy_readings,
    render_topology,
    topology_links,
)
from gpu_triage.faultlib.schema import calculation_result

KIT_URL = "https://github.com/d3LA/gpu-node-triage-kit"
GPUS_PER_NODE = 8


def clean_commit(repo: Path) -> str:
    """Return the current commit. Refuse if the exported files have uncommitted changes."""

    def git(*args: str) -> str:
        command = ["git", "-C", str(repo), *args]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        return result.stdout.strip()

    try:
        if git("status", "--porcelain", "--", "faults", "src"):
            raise ValueError("faults/ or src/ has uncommitted changes, commit them first")
        return git("rev-parse", "HEAD")
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(f"cannot read the git commit of {repo}") from exc


def _reading(reading: Reading) -> dict[str, Any]:
    return {
        "temperature_gpu_c": reading.temperature_gpu_c,
        "power_draw_w": reading.power_draw_w,
        "power_limit_w": reading.power_limit_w,
        "clocks_sm_mhz": reading.clocks_sm_mhz,
        "mask": f"0x{reading.mask:016x}",
    }


def step_times(platform: dict[str, Any], fault: dict[str, Any] | None = None) -> dict[str, float]:
    """Training step in ms. Compute time is assumed to scale with 1 / SM clock (inferred)."""
    facts = {name: fact["value"] for name, fact in platform["facts"].items()}
    healthy_compute = compute = facts["step_compute_ms"]
    sync = healthy_sync = facts["step_sync_ms"]
    wait = 0.0
    if fault and fault["kind"] == "telemetry":
        compute = healthy_compute * facts["full_clock_mhz"] / fault_readings(fault)[-1].clocks_sm_mhz
        if fault["origin"]["scope"] == "gpu":
            wait = compute - healthy_compute
    if fault and "step_sync_ms" in fault:
        sync = fault["step_sync_ms"]["value"]
    healthy_total = healthy_compute + healthy_sync
    total = compute + sync
    return {
        "compute_ms": round(compute, 1),
        "sync_ms": round(sync, 1),
        "wait_ms": round(wait, 1),
        "total_ms": round(total, 1),
        "increase_pct": round((total - healthy_total) / healthy_total * 100, 1),
    }


def step_errors(platform: dict[str, Any], fault: dict[str, Any]) -> Iterator[str]:
    """The L4 text shows a calculation. It has to give the same step time as the readings."""
    calculation = fault["layers"]["L4"]["evidence"].get("calculation")
    total = step_times(platform, fault)["total_ms"]
    if not calculation or abs(calculation_result(calculation) - total) > 0.1:
        yield f"{fault['id']}: L4 needs a calculation that gives {total} ms, got {calculation!r}"


def build_export(
    platforms: dict[str, dict], faults: dict[str, dict], commit: str
) -> dict[str, Any]:
    (platform,) = platforms.values()
    exported = []
    for fault in faults.values():
        entry = {**fault, "step": step_times(platform, fault)}
        if fault["kind"] == "telemetry":
            entry["reading"] = _reading(fault_readings(fault)[-1])
        else:
            entry["topology"] = render_topology(topology_links(platform, fault))
        exported.append(entry)
    return {
        "kit_commit": commit,
        "kit_url": f"{KIT_URL}/tree/{commit}/faults",
        "platform": platform,
        "healthy": {
            "readings": [_reading(r) for r in healthy_readings(platform, GPUS_PER_NODE, 0)],
            "step": step_times(platform),
            "topology": render_topology(topology_links(platform)),
        },
        "faults": exported,
    }
