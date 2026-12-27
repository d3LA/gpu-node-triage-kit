from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures"


@pytest.fixture
def day1_dir() -> Path:
    return FIXTURES / "day1_h100_r04u12"


@pytest.fixture
def healthy_dir() -> Path:
    return FIXTURES / "healthy_h100_r04u12"


@pytest.fixture
def warn_dir() -> Path:
    return FIXTURES / "warn_h100_r04u12"


@pytest.fixture
def day1_query(day1_dir: Path) -> str:
    return (day1_dir / "nvidia_smi_q_thermal_ecc.txt").read_text(encoding="utf-8")


@pytest.fixture
def day1_query_full(day1_dir: Path) -> str:
    return (day1_dir / "nvidia_smi_q_thermal_ecc_full.txt").read_text(encoding="utf-8")


@pytest.fixture
def day1_topo(day1_dir: Path) -> str:
    return (day1_dir / "nvidia_smi_topo.txt").read_text(encoding="utf-8")


@pytest.fixture
def day1_topo_degraded(day1_dir: Path) -> str:
    return (day1_dir / "nvidia_smi_topo_degraded.txt").read_text(encoding="utf-8")


@pytest.fixture
def healthy_query(healthy_dir: Path) -> str:
    return (healthy_dir / "nvidia_smi_q_thermal_ecc.txt").read_text(encoding="utf-8")


@pytest.fixture
def healthy_topo(healthy_dir: Path) -> str:
    return (healthy_dir / "nvidia_smi_topo.txt").read_text(encoding="utf-8")


@pytest.fixture
def day2_dir() -> Path:
    return FIXTURES / "day2_throttle"


@pytest.fixture
def telemetry_60m(day2_dir: Path) -> str:
    return (day2_dir / "gpu_telemetry_60m.csv").read_text(encoding="utf-8")


@pytest.fixture
def hw_power_brake_csv(day2_dir: Path) -> str:
    return (day2_dir / "hw_power_brake.csv").read_text(encoding="utf-8")


@pytest.fixture
def raw_nvidia_smi_csv(day2_dir: Path) -> str:
    return (day2_dir / "nvidia_smi_query_gpu.csv").read_text(encoding="utf-8")
