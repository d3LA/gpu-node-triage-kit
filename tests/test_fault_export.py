"""The export is the only thing the portfolio site reads, so its numbers must be the kit's."""

import copy
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from gpu_triage.faultlib.__main__ import find_errors, main
from gpu_triage.faultlib.export import build_export, step_errors, step_times
from gpu_triage.faultlib.generate import fault_readings
from gpu_triage.faultlib.schema import load_library
from gpu_triage.topo_parser import parse_topo

REPO = Path(__file__).resolve().parents[1]
PLATFORMS, FAULTS = load_library(REPO / "faults")
PLATFORM = PLATFORMS["hgx_h100_sxm5"]
COMMIT = "a" * 40
EXPORT = build_export(PLATFORMS, FAULTS, COMMIT)
EXPORTED = {fault["id"]: fault for fault in EXPORT["faults"]}


def test_every_fault_is_exported_with_its_evidence_and_commit() -> None:
    assert EXPORT["kit_commit"] == COMMIT
    assert set(EXPORTED) == set(FAULTS)
    for name, fault in FAULTS.items():
        for key, value in fault.items():
            assert EXPORTED[name][key] == value


@pytest.mark.parametrize("name", ["thermal_slowdown", "sw_power_cap", "hw_power_brake"])
def test_reading_is_the_last_generated_sample(name: str) -> None:
    last = fault_readings(FAULTS[name])[-1]
    assert EXPORTED[name]["reading"] == {
        "temperature_gpu_c": last.temperature_gpu_c,
        "power_draw_w": last.power_draw_w,
        "power_limit_w": last.power_limit_w,
        "clocks_sm_mhz": last.clocks_sm_mhz,
        "mask": f"0x{last.mask:016x}",
    }


@pytest.mark.parametrize(
    ("name", "compute", "sync", "wait", "total"),
    [
        ("thermal_slowdown", 99.4, 15, 29.4, 114.4),
        ("sw_power_cap", 86.4, 15, 0, 101.4),
        ("hw_power_brake", 280.0, 15, 0, 295.0),
        ("rail_off_pix", 70, 38, 0, 108),
    ],
)
def test_step_times(name: str, compute: float, sync: float, wait: float, total: float) -> None:
    step = EXPORTED[name]["step"]
    assert (step["compute_ms"], step["sync_ms"], step["wait_ms"], step["total_ms"]) == (
        compute,
        sync,
        wait,
        total,
    )


def test_healthy_node_has_eight_readings_and_an_85_ms_step() -> None:
    healthy = EXPORT["healthy"]
    assert len(healthy["readings"]) == 8
    assert {r["mask"] for r in healthy["readings"]} == {"0x0000000000000000"}
    assert healthy["step"]["total_ms"] == 85
    assert parse_topo(healthy["topology"]).links["GPU3"]["NIC3"] == "PIX"


def test_rail_fault_reads_the_same_in_both_directions() -> None:
    links = parse_topo(EXPORTED["rail_off_pix"]["topology"]).links
    assert links["GPU3"]["NIC3"] == links["NIC3"]["GPU3"] == "NODE"


def test_layer_text_that_disagrees_with_the_step_time_is_caught() -> None:
    assert [e for f in FAULTS.values() for e in step_errors(PLATFORM, f)] == []
    fault = copy.deepcopy(FAULTS["hw_power_brake"])
    clock = next(s for s in fault["signals"] if s["field"] == "clocks_sm_mhz")
    clock["value"] = 615
    assert step_times(PLATFORM, fault)["total_ms"] == pytest.approx(240.4)
    assert any("L4" in error for error in step_errors(PLATFORM, fault))


def _git(repo: Path, *args: str) -> str:
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    command = ["git", "-C", str(repo), *identity, *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def test_export_command_records_the_commit_and_refuses_uncommitted_faults(
    tmp_path: Path, capsys
) -> None:
    for folder in ("faults", "fixtures"):
        shutil.copytree(REPO / folder, tmp_path / folder)
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "library")
    out = tmp_path / "library.json"

    assert find_errors(tmp_path) == []
    assert main(["export", "--repo", str(tmp_path), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["kit_commit"] == _git(
        tmp_path, "rev-parse", "HEAD"
    )

    out.unlink()
    path = tmp_path / "faults" / "definitions" / "sw_power_cap.json"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert main(["export", "--repo", str(tmp_path), "--out", str(out)]) == 1
    assert not out.exists()
    assert "uncommitted" in capsys.readouterr().err
