from gpu_triage.engine import build_report
from gpu_triage.models import GpuStatus, NodeVerdict
from gpu_triage.query_parser import parse_query
from gpu_triage.thermal_ecc import classify_gpu, classify_gpus


def test_healthy_baseline_all_gpus_healthy(healthy_query: str, healthy_topo: str) -> None:
    report = build_report("gpu-h100-r04u12", healthy_query, healthy_topo)
    assert report.verdict == NodeVerdict.PASS
    assert report.drain_command is None
    assert all(gpu.status == GpuStatus.HEALTHY for gpu in report.gpus)
    assert report.summary_counts["HEALTHY"] == 8


def test_gpu3_thermal_slowdown_is_drain_thermal(day1_query: str) -> None:
    gpu3 = classify_gpus(parse_query(day1_query))[3]
    assert gpu3.status == GpuStatus.DRAIN_THERMAL
    joined = " ".join(gpu3.reasons)
    assert "SW Thermal Slowdown Active" in joined
    assert "HW Thermal Slowdown Active" in joined
    assert "86 C" in joined
    assert any("cold-plate" in item.lower() or "QD" in item for item in gpu3.floor_guidance)
    assert any("fan" in item.lower() or "inlet" in item.lower() for item in gpu3.floor_guidance)


def test_gpu5_uncorrectable_ecc_remap_failure_is_drain_rma(day1_query: str) -> None:
    gpu5 = classify_gpus(parse_query(day1_query))[5]
    assert gpu5.status == GpuStatus.DRAIN_RMA
    joined = " ".join(gpu5.reasons)
    assert "Remapping Failure Occurred: Yes" in joined
    assert "Volatile DRAM Uncorrectable: 3" in joined
    assert "Aggregate DRAM Uncorrectable: 12" in joined
    assert "Remapped Rows Uncorrectable: 2" in joined
    assert any("automatic RMA" in item for item in gpu5.escalation_guidance)


def test_day1_node_fails_with_thermal_and_rma(day1_query_full: str, day1_topo: str) -> None:
    report = build_report("gpu-h100-r04u12", day1_query_full, day1_topo)
    assert report.verdict == NodeVerdict.FAIL
    assert report.gpus[3].status == GpuStatus.DRAIN_THERMAL
    assert report.gpus[5].status == GpuStatus.DRAIN_RMA
    assert report.summary_counts["HEALTHY"] == 6
    assert report.drain_command is not None
    assert "State=drain" in report.drain_command
    assert "NodeName=gpu-h100-r04u12" in report.drain_command
    assert report.topology.status == "PASS"


def test_short_day1_dump_fails_and_names_the_missing_flags(day1_query: str, day1_topo: str) -> None:
    report = build_report("gpu-h100-r04u12", day1_query, day1_topo)
    assert report.verdict == NodeVerdict.FAIL
    assert report.gpus[3].status == GpuStatus.DRAIN_THERMAL
    assert report.gpus[5].status == GpuStatus.DRAIN_RMA
    assert report.summary_counts["UNKNOWN"] == 6
    missing = "Not in the text: HW Slowdown, HW Power Brake Slowdown, Memory Max Operating Temp"
    assert all(missing in gpu.reasons for gpu in report.gpus)


def test_warn_correctable_ecc_and_near_thermal_limit(warn_dir, healthy_topo: str) -> None:
    query = (warn_dir / "nvidia_smi_q_thermal_ecc.txt").read_text(encoding="utf-8")
    records = parse_query(query)
    gpu2 = classify_gpu(records[2])
    assert gpu2.status == GpuStatus.WARN
    joined = " ".join(gpu2.reasons)
    assert "Volatile DRAM Correctable: 18" in joined
    assert "SW Power Cap Active" in joined
    report = build_report("gpu-h100-r04u12", query, healthy_topo)
    assert report.verdict == NodeVerdict.WARN
    assert report.drain_command is None
