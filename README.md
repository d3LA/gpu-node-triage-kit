# gpu-node-triage-kit

Hands-on triage toolkit for AI infrastructure operations: GPU cluster reliability, rack-scale NVIDIA platforms, and forward-deployed hardware work across H100/H200, GB200/GB300/VR200 NVL systems, and adjacent accelerators.

The kit turns raw `nvidia-smi` dumps into an on-call decision: keep the node, watch it, or drain it with a ready-to-run Slurm command. Module 01 covers an 8-GPU H100 SXM node. Later modules extend the same parsers and report format to fabric, cooling, and rack-scale domains.

## Architecture

```
fixtures/                  raw nvidia-smi text dumps (lab + healthy baselines)
src/gpu_triage/
  query_parser.py          TEMPERATURE / POWER / ECC query parser
  topo_parser.py           nvidia-smi topo -m matrix parser
  thermal_ecc.py           HEALTHY | WARN | DRAIN_THERMAL | DRAIN_RMA
  topology.py              NV# mesh + 1:1 PIX GPU-to-NIC rail checks
  engine.py                node verdict + Slurm drain command
  report.py                bridge-call text and --json
  cli.py                   gpu-triage entry point
modules/01_h100_node_triage/   operator notes for the Day 1 faults
tests/                     pytest coverage for parsers, classification, CLI
```

Runtime is Python 3.10+ with zero third-party dependencies. `pytest` is the only dev dependency.

## Roadmap

| Module | Scope | Status |
| --- | --- | --- |
| 01 | 8-GPU H100 thermal / ECC / row-remap and PIX rail-aligned topology | **this release** |
| 02 | Xid + dmesg correlation against the same node verdict | planned |
| 03 | `nvidia-smi dmon` and DCGM field watches for thermal soak | planned |
| 04 | InfiniBand link health and NCCL all-reduce regression | planned |
| 05 | GB200/GB300/VR200 NVL domain, IMEX, and NVLink SHARP | planned |
| 06 | Liquid cooling: cold-plate seating, QD flow, CDU delta-T, leak rope | planned |
| 07 | Slurm drain/undrain runbooks and Ansible collection | planned |

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

gpu-triage triage \
  --node gpu-h100-r04u12 \
  --query fixtures/day1_h100_r04u12/nvidia_smi_q_thermal_ecc.txt \
  --topo  fixtures/day1_h100_r04u12/nvidia_smi_topo.txt
```

`--json` prints the same report for automation. Exit code `0` is PASS, `1` is FAIL (drain), `2` is a parse or usage error. WARN stays in service and exits `0`.

Healthy baseline:

```bash
gpu-triage triage \
  --node gpu-h100-r04u12 \
  --query fixtures/healthy_h100_r04u12/nvidia_smi_q_thermal_ecc.txt \
  --topo  fixtures/healthy_h100_r04u12/nvidia_smi_topo.txt
```

Degraded rail (GPU 3 primary NIC falls from PIX to SYS):

```bash
gpu-triage triage \
  --node gpu-h100-r04u12 \
  --query fixtures/healthy_h100_r04u12/nvidia_smi_q_thermal_ecc.txt \
  --topo  fixtures/day1_h100_r04u12/nvidia_smi_topo_degraded.txt
```

## Sample output

Day 1 node `gpu-h100-r04u12` with GPU 3 in thermal slowdown and GPU 5 in remapping-failure RMA:

```
NODE gpu-h100-r04u12    TRIAGE FAIL
GPUs  HEALTHY=6  WARN=0  DRAIN_THERMAL=1  DRAIN_RMA=1

GPU HEALTH
  GPU 3  00000000:61:00.0  DRAIN_THERMAL  <<<
    temp=86 C  hbm=94 C  power=492.40 W / 700.00 W
    - SW Thermal Slowdown Active
    - HW Thermal Slowdown Active
    - GPU temp 86 C >= slowdown temp 85 C
    - Power draw 492.40 W is well below the 700.00 W limit while thermal slowdown is Active
  GPU 5  00000000:B2:00.0  DRAIN_RMA  <<<
    temp=61 C  hbm=68 C  power=658.05 W / 700.00 W
    - Remapping Failure Occurred: Yes (spare HBM rows exhausted; automatic RMA)
    - Volatile DRAM Uncorrectable: 3
    - Remapped Rows Uncorrectable: 2
    - Aggregate DRAM Uncorrectable: 12

TOPOLOGY  PASS  nvlink_ok=true  rail_aligned=true
  - [TOPOLOGY_OK] NVLink mesh intact across 8 GPUs; 1:1 PIX rail alignment for 8 NICs
    GPU0 -> NIC0  PIX  NUMA 0
    GPU7 -> NIC7  PIX  NUMA 1

ACTION  drain this node before the next job lands
scontrol update NodeName=gpu-h100-r04u12 State=drain Reason="gpu-triage FAIL: GPU3 DRAIN_THERMAL; GPU5 DRAIN_RMA"
```

## Tests

```bash
pytest
```

CI runs the same suite on Python 3.10 and 3.12 for pushes to `main` and for pull requests.

## License

MIT. See [LICENSE](LICENSE).
