from gpu_triage.faultlib.rules import topology_errors
from gpu_triage.topo_parser import parse_topo
from gpu_triage.topology import classify_topology


def test_healthy_topology_nvlink_and_rail_alignment(day1_topo: str) -> None:
    result = classify_topology(parse_topo(day1_topo))
    assert result.status == "PASS"
    assert result.nvlink_ok is True
    assert result.rail_aligned is True
    assert len(result.rail_map) == 8
    assert result.rail_map[0]["expected_nic"] == "NIC0"
    assert result.rail_map[0]["expected_link"] == "PIX"
    assert result.rail_map[7]["expected_nic"] == "NIC7"


def test_degraded_topology_node_primary_nic_fails(day1_topo_degraded: str) -> None:
    result = classify_topology(parse_topo(day1_topo_degraded))
    assert result.status == "FAIL"
    assert result.rail_aligned is False
    codes = {finding.code for finding in result.findings}
    assert "RAIL_NOT_PIX" in codes
    assert "RAIL_FAR_PATH" in codes
    assert "RAIL_NO_PIX" in codes
    messages = " ".join(finding.message for finding in result.findings)
    assert "GPU3" in messages
    assert "NODE" in messages
    assert "GPUDirect RDMA" in messages
    assert "SMP interconnect" not in messages


def test_nic_on_the_other_numa_node_fails_with_sys(day1_topo: str) -> None:
    """NIC3 plugged into the other CPU: every link it has changes, not just the one to GPU3."""
    matrix = parse_topo(day1_topo)
    for name in matrix.links:
        if name != "NIC3":
            near = int(name[3:]) >= 4
            matrix.links[name]["NIC3"] = matrix.links["NIC3"][name] = "NODE" if near else "SYS"
    assert list(topology_errors("moved NIC", matrix.links)) == []

    result = classify_topology(matrix)
    assert result.status == "FAIL"
    assert result.rail_aligned is False
    codes = {finding.code for finding in result.findings}
    assert {"RAIL_NOT_PIX", "RAIL_FAR_PATH", "RAIL_NO_PIX"} <= codes
    messages = " ".join(finding.message for finding in result.findings)
    assert "GPU3" in messages
    assert "SYS" in messages
    assert "GPUDirect RDMA" in messages
    assert "SMP interconnect" in messages


def test_gpu_pair_without_nvlink_fails(day1_dir) -> None:
    text = (day1_dir / "nvidia_smi_topo_pair_not_nv.txt").read_text(encoding="utf-8")
    result = classify_topology(parse_topo(text))
    assert result.status == "FAIL"
    assert result.nvlink_ok is False
    messages = " ".join(finding.message for finding in result.findings)
    assert "GPU2" in messages and "GPU6" in messages
    assert "SYS" in messages


def test_nvlink_message_does_not_claim_a_fallback(day1_dir) -> None:
    text = (day1_dir / "nvidia_smi_topo_pair_not_nv.txt").read_text(encoding="utf-8")
    result = classify_topology(parse_topo(text))
    for finding in result.findings:
        assert "fell back" not in finding.message
        assert "nvidia-smi nvlink -s" in finding.message


def test_nvlink_steps_save_evidence_before_any_reset(day1_dir) -> None:
    text = (day1_dir / "nvidia_smi_topo_pair_not_nv.txt").read_text(encoding="utf-8")
    findings = classify_topology(parse_topo(text)).findings
    with_steps = [finding for finding in findings if finding.steps]
    assert len(findings) == 2
    assert with_steps == findings[:1], "the steps are printed once, not once per GPU pair"

    steps = with_steps[0].steps

    def position(text: str) -> int:
        return next(number for number, step in enumerate(steps) if text in step)

    assert position("second reading") < position("nvidia-bug-report.sh")
    assert position("nvidia-bug-report.sh") < position("Reset the GPU")
    assert position("Reset the GPU") < position("dcgmi diag -r 4")
    assert position("dcgmi diag -r 4") < position("Return the compute node")
    assert "nvbandwidth.is_allowed=true" in steps[position("dcgmi diag -r 4")]
    assert "NCCL" in steps[position("dcgmi diag -r 4")]


def test_healthy_topology_has_no_nvlink_steps(day1_topo: str) -> None:
    assert not any(finding.steps for finding in classify_topology(parse_topo(day1_topo)).findings)
