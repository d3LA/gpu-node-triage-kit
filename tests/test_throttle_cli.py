import json
from pathlib import Path

from gpu_triage.cli import main


def test_cli_throttle_human_60m_incident(day2_dir: Path, capsys) -> None:
    rc = main(["throttle", str(day2_dir / "gpu_telemetry_60m.csv")])
    out = capsys.readouterr().out
    assert rc == 1
    assert "THROTTLE  INCIDENT" in out
    assert "peak_temp=84 C" in out
    assert "min_sm_clock=1395 MHz" in out
    assert "min 20-34  THERMAL_SLOWDOWN" in out
    assert "min 45-54  SW_POWER_CAP" in out
    assert "straggler_slowdown=" in out
    assert "ipmitool sdr type Fan" in out
    assert "quick-disconnect" in out
    assert "Fleet Power Manager" in out
    assert "do not RMA the GPU" in out


def test_cli_throttle_json_60m(day2_dir: Path, capsys) -> None:
    rc = main(["throttle", str(day2_dir / "gpu_telemetry_60m.csv"), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert payload["verdict"] == "INCIDENT"
    assert payload["peak_temp_c"] == 84
    assert payload["min_sm_clock_mhz"] == 1395
    assert payload["baseline_clock_mhz"] == 1980
    assert payload["slowdown_temp_c"] == 85
    assert payload["incident_windows"][0]["start_minute"] == 20
    assert payload["incident_windows"][0]["end_minute"] == 34
    assert payload["incident_windows"][1]["classification"] == "SW_POWER_CAP"
    assert payload["samples"][3]["classification"] == "HEALTHY"
    assert payload["samples"][20]["classification"] == "THERMAL_SLOWDOWN"
    assert "THERMAL_SLOWDOWN" in payload["triage_steps"]
    assert "SW_POWER_CAP" in payload["triage_steps"]


def test_cli_throttle_hw_power_brake(day2_dir: Path, capsys) -> None:
    rc = main(["throttle", str(day2_dir / "hw_power_brake.csv"), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert payload["worst_classification"] == "HW_POWER_BRAKE"
    assert payload["incident_windows"][0]["start_minute"] == 3
    assert payload["incident_windows"][0]["end_minute"] == 5
    actions = " ".join(payload["triage_steps"]["HW_POWER_BRAKE"]["actions"])
    assert "PWR_BRK#" in payload["triage_steps"]["HW_POWER_BRAKE"]["summary"]
    assert "PSU redundancy" in actions


def test_cli_throttle_raw_nvidia_smi_csv(day2_dir: Path, capsys) -> None:
    rc = main(["throttle", str(day2_dir / "nvidia_smi_query_gpu.csv"), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 1
    classes = [sample["classification"] for sample in payload["samples"]]
    assert classes == [
        "HEALTHY",
        "HEALTHY",
        "THERMAL_SLOWDOWN",
        "THERMAL_SLOWDOWN",
        "SW_POWER_CAP",
    ]


def test_cli_throttle_custom_thresholds(day2_dir: Path, capsys) -> None:
    rc = main(
        [
            "throttle",
            str(day2_dir / "gpu_telemetry_60m.csv"),
            "--slowdown-temp",
            "90",
            "--baseline-clock",
            "1980",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert payload["slowdown_temp_c"] == 90
    # Bitmask still classifies thermal slowdown even with a higher threshold.
    assert payload["incident_windows"][0]["classification"] == "THERMAL_SLOWDOWN"


def test_cli_throttle_healthy_csv_exits_0(tmp_path: Path, capsys) -> None:
    healthy = tmp_path / "healthy.csv"
    healthy.write_text(
        "timestamp,minute,temperature_gpu_c,temperature_mem_c,power_draw_w,"
        "power_limit_w,clocks_sm_mhz,clocks_throttle_reasons_active\n"
        "2026-12-27 10:00:00,0,61,69,670.0,700.0,1980,0x0000000000000000\n"
        "2026-12-27 10:01:00,1,62,70,668.0,700.0,1980,0x0000000000000000\n"
        "2026-12-27 10:02:00,2,62,70,669.0,700.0,1980,0x0000000000000000\n",
        encoding="utf-8",
    )
    rc = main(["throttle", str(healthy)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "THROTTLE  HEALTHY" in out
    assert "INCIDENT WINDOWS\n  none" in out


def test_cli_throttle_hw_slowdown_alone_exits_1(tmp_path: Path, capsys) -> None:
    csv_path = tmp_path / "hw_slowdown_only.csv"
    csv_path.write_text(
        "timestamp,minute,temperature_gpu_c,temperature_mem_c,power_draw_w,"
        "power_limit_w,clocks_sm_mhz,clocks_throttle_reasons_active\n"
        "2026-12-27 11:00:00,0,63,71,400.0,700.0,180,0x0000000000000008\n",
        encoding="utf-8",
    )
    rc = main(["throttle", str(csv_path)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "THROTTLE  INCIDENT" in out


def test_cli_throttle_missing_file_returns_2(capsys) -> None:
    rc = main(["throttle", "does-not-exist.csv"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "cannot read" in err


def test_cli_throttle_parse_error_returns_2(tmp_path: Path, capsys) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("timestamp,minute\n2026-12-27 10:00:00,0\n", encoding="utf-8")
    rc = main(["throttle", str(bad)])
    err = capsys.readouterr().err
    assert rc == 2
    assert "missing columns" in err
