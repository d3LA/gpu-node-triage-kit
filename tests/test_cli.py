import json
from pathlib import Path

from gpu_triage.cli import main


def test_cli_human_day1_fail_prints_drain(day1_dir: Path, capsys) -> None:
    rc = main(
        [
            "triage",
            "--node",
            "gpu-h100-r04u12",
            "--query",
            str(day1_dir / "nvidia_smi_q_thermal_ecc.txt"),
            "--topo",
            str(day1_dir / "nvidia_smi_topo.txt"),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "TRIAGE FAIL" in out
    assert "DRAIN_THERMAL" in out
    assert "DRAIN_RMA" in out
    assert "GPU 3" in out
    assert "GPU 5" in out
    assert 'scontrol update NodeName=gpu-h100-r04u12 State=drain Reason="' in out
    assert "PIX" in out


def test_cli_json_day1(day1_dir: Path, capsys) -> None:
    rc = main(
        [
            "triage",
            "--node",
            "gpu-h100-r04u12",
            "--query",
            str(day1_dir / "nvidia_smi_q_thermal_ecc.txt"),
            "--topo",
            str(day1_dir / "nvidia_smi_topo.txt"),
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert payload["verdict"] == "FAIL"
    assert payload["gpus"][3]["status"] == "DRAIN_THERMAL"
    assert payload["gpus"][5]["status"] == "DRAIN_RMA"
    assert payload["topology"]["status"] == "PASS"
    assert payload["drain_command"].startswith("scontrol update NodeName=gpu-h100-r04u12")


def test_cli_healthy_pass(healthy_dir: Path, capsys) -> None:
    rc = main(
        [
            "--node",
            "gpu-h100-r04u12",
            "--query",
            str(healthy_dir / "nvidia_smi_q_thermal_ecc.txt"),
            "--topo",
            str(healthy_dir / "nvidia_smi_topo.txt"),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "TRIAGE PASS" in out
    assert "scontrol" not in out


def test_cli_degraded_topology_fails_even_with_healthy_gpus(
    healthy_dir: Path, day1_dir: Path, capsys
) -> None:
    rc = main(
        [
            "triage",
            "--node",
            "gpu-h100-r04u12",
            "--query",
            str(healthy_dir / "nvidia_smi_q_thermal_ecc.txt"),
            "--topo",
            str(day1_dir / "nvidia_smi_topo_degraded.txt"),
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert payload["verdict"] == "FAIL"
    assert payload["topology"]["rail_aligned"] is False
    assert payload["drain_command"] is not None
    assert "topology" in payload["drain_command"]


def test_cli_missing_file_returns_2(healthy_dir: Path, capsys) -> None:
    rc = main(
        [
            "triage",
            "--node",
            "gpu-h100-r04u12",
            "--query",
            str(healthy_dir / "does-not-exist.txt"),
            "--topo",
            str(healthy_dir / "nvidia_smi_topo.txt"),
        ]
    )
    err = capsys.readouterr().err
    assert rc == 2
    assert "cannot read" in err
