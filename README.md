# gpu-node-triage-kit

Hands-on triage toolkit for AI infrastructure operations: GPU cluster reliability, rack-scale NVIDIA platforms, and forward-deployed hardware work across H100/H200, GB200/GB300/VR200 NVL systems, and adjacent accelerators.

The kit turns raw `nvidia-smi` dumps into an on-call decision: keep the node, watch it, or drain it with a ready-to-run Slurm command. Module 01 covers an 8-GPU H100 SXM node. Module 02 classifies 1-minute power and thermal throttle telemetry. Later modules extend the same parsers and report format to fabric, cooling, and rack-scale domains.

## Architecture

```
faults/                    one definition per fault, with a source or label on every number
fixtures/                  synthetic nvidia-smi text dumps, plus real ones in public_captures/
src/gpu_triage/
  query_parser.py          TEMPERATURE / POWER / ECC query parser
  topo_parser.py           nvidia-smi topo -m matrix parser
  pci_parser.py            lspci -D parser and healthy-versus-now comparison
  nvlink_parser.py         nvidia-smi nvlink -s and -e parser
  nvlink.py                link state and new errors between two readings
  nvlink_report.py         NVLink text and --json
  completeness.py          what a verdict needs, and UNKNOWN when it is not there
  thermal_ecc.py           HEALTHY | WARN | UNKNOWN | DRAIN_THERMAL | DRAIN_RMA
  topology.py              NV# mesh + a PIX or PXB NIC for every GPU, or UNKNOWN
  engine.py                node verdict + Slurm drain command
  report.py                bridge-call text and --json
  throttle_parser.py       1-minute nvidia-smi CSV telemetry parser
  throttle.py              HEALTHY | UNKNOWN | SW_POWER_CAP | THERMAL_SLOWDOWN | SLOW_CLOCK_UNKNOWN | HW_SLOWDOWN_UNKNOWN | HW_POWER_BRAKE
  throttle_report.py       throttle text and --json
  cli.py                   gpu-triage entry point
  faultlib/                fault schema, hardware rules and output generator
modules/01_h100_node_triage/         operator notes for the Day 1 faults
modules/02_power_thermal_throttling/ operator notes for Day 2 throttle windows
tests/                     pytest coverage for parsers, classification, CLI
```

Runtime is Python 3.10+ with zero third-party dependencies. `pytest` is the only dev dependency.

## Roadmap

| Module | Scope | Status |
| --- | --- | --- |
| 01 | 8-GPU H100 thermal / ECC / row-remap, PIX rail-aligned topology and NVLink state | shipped |
| 02 | Power and thermal throttling diagnostics from 1-minute CSV telemetry | **this release** |
| 03 | InfiniBand link health and NCCL all-reduce regression | planned |
| 04 | `nvidia-smi dmon` and DCGM field watches for thermal soak | planned |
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
  --query fixtures/day1_h100_r04u12/nvidia_smi_q_thermal_ecc_full.txt \
  --topo  fixtures/day1_h100_r04u12/nvidia_smi_topo.txt
```

`--json` prints the same report for automation. Exit code `0` is PASS, `1` is FAIL (drain), `2` is a parse or usage error and `3` is UNKNOWN. WARN stays in service and exits `0`.

UNKNOWN means one of three things: a value the verdict needs is missing or unreadable, the GPU counts do not match or the topology does not show if the NVLinks or NICs are as they should be. It asks for another reading or, for the topology, a comparison with a healthy copy. A confirmed fault still gives FAIL.

Healthy baseline:

```bash
gpu-triage triage \
  --node gpu-h100-r04u12 \
  --query fixtures/healthy_h100_r04u12/nvidia_smi_q_thermal_ecc.txt \
  --topo  fixtures/healthy_h100_r04u12/nvidia_smi_topo.txt
```

Wrong slot (NIC 3 does not share a PCIe switch with GPU 3, so the pair reads NODE instead of PIX):

```bash
gpu-triage triage \
  --node gpu-h100-r04u12 \
  --query fixtures/healthy_h100_r04u12/nvidia_smi_q_thermal_ecc.txt \
  --topo  fixtures/day1_h100_r04u12/nvidia_smi_topo_degraded.txt
```

Missing NIC (`topo -m` lists 7 NICs for 8 GPUs). Without the two `lspci` files the verdict is watch. With them, a card that PCIe no longer sees is a drain:

```bash
gpu-triage triage \
  --node gpu-h100-r04u12 \
  --query fixtures/healthy_h100_r04u12/nvidia_smi_q_thermal_ecc.txt \
  --topo  fixtures/nic_missing_h100_r04u12/nvidia_smi_topo.txt \
  --pci   fixtures/nic_missing_h100_r04u12/lspci_nic_gone.txt \
  --pci-baseline fixtures/nic_missing_h100_r04u12/lspci_healthy.txt
```

One NVLink down. Save each reading with `(nvidia-smi nvlink -s; nvidia-smi nvlink -e) > first.txt`. One reading is a watch. The same link inactive in a second reading is a drain:

```bash
gpu-triage nvlink --node gpu-h100-r04u12 \
  fixtures/nvlink_h100_r04u12/link_down_first.txt \
  fixtures/nvlink_h100_r04u12/link_down_second.txt \
  --gpus 8 \
  --seconds 60
```

The exit codes are the same as for `triage`. A GPU, link or error counter that is missing from the newest reading gives UNKNOWN. The rules and sources are in [modules/01_h100_node_triage/README.md](modules/01_h100_node_triage/README.md#when-an-nvlink-fails).

## Sample output

Day 1 node `gpu-h100-r04u12` with GPU 3 in thermal slowdown and GPU 5 in remapping-failure RMA:

```
NODE gpu-h100-r04u12    TRIAGE FAIL
GPUs  HEALTHY=6  WARN=0  UNKNOWN=0  DRAIN_THERMAL=1  DRAIN_RMA=1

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
  - [TOPOLOGY_OK] NVLink mesh intact across 8 GPUs; every GPU has a PIX or PXB NIC
    GPU0 -> NIC0  PIX  NUMA 0
    GPU7 -> NIC7  PIX  NUMA 1

ACTION  drain this node before the next job lands
scontrol update NodeName=gpu-h100-r04u12 State=drain Reason="gpu-triage FAIL: GPU3 DRAIN_THERMAL; GPU5 DRAIN_RMA"
```

## Module 02 — `gpu-triage throttle`

Classify 1-minute GPU telemetry as `HEALTHY`, `UNKNOWN`, `SW_POWER_CAP`, `THERMAL_SLOWDOWN`, `SLOW_CLOCK_UNKNOWN`, `HW_SLOWDOWN_UNKNOWN` or `HW_POWER_BRAKE`, then group contiguous incident windows. Each file holds one GPU.

```bash
gpu-triage throttle fixtures/day2_throttle/gpu_telemetry_60m.csv
gpu-triage throttle fixtures/day2_throttle/gpu_telemetry_60m.csv --json
gpu-triage throttle fixtures/day2_throttle/hw_power_brake.csv \
  --slowdown-temp 85 --baseline-clock 1980
```

`--json` prints the same report for automation. Exit code `0` is HEALTHY, `1` is INCIDENT, `2` is a parse or usage error and `3` is UNKNOWN. Operator notes live in [modules/02_power_thermal_throttling/README.md](modules/02_power_thermal_throttling/README.md).

### Sample output

Day 2 60-minute CSV with a thermal slowdown window and a later rack power-cap window:

```
THROTTLE  INCIDENT  worst=THERMAL_SLOWDOWN  samples=60
peak_temp=84 C  min_sm_clock=1395 MHz  baseline_clock=1980 MHz  slowdown_temp=85 C
straggler_slowdown=29.55%  HEALTHY=35  SW_POWER_CAP=10  THERMAL_SLOWDOWN=15  HW_POWER_BRAKE=0  HW_SLOWDOWN_UNKNOWN=0  SLOW_CLOCK_UNKNOWN=0

INCIDENT WINDOWS
  min 20-34  THERMAL_SLOWDOWN  peak=84 C  min_clock=1395 MHz  slowdown=29.55%
    - SW_Thermal_Slowdown active
    - throttle reasons 0x0000000000000020
  min 45-54  SW_POWER_CAP  peak=55 C  min_clock=1605 MHz  slowdown=18.94%
    - SW_Power_Cap asserted (mask 0x4); software/rack power cap

TRIAGE
  THERMAL_SLOWDOWN
    THERMAL_SLOWDOWN is a throttle state caused by cooling or airflow. Do not RMA the GPU until air-cooled or liquid-cooled checks fail.
    Air-cooled H100/H200:
      * Do not RMA the GPU for thermal slowdown alone.
      * Check `ipmitool sdr type Fan` for failed or slow fans on this node.
      * Verify intake airflow, blanking panels, and rack containment.
      * Inspect TIM and heatsink seating on the affected H100/H200.
    Liquid-cooled GB200/GB300:
      * Do not RMA the GPU for thermal slowdown alone.
      * Check coolant inlet/outlet delta-T against the CDU baseline.
      * Read cold-plate sensors for the affected GPU.
      * Verify quick-disconnect seating and CDU flow on the loop.
  SW_POWER_CAP
    SW_POWER_CAP is a throttle state from a software or rack power cap, not a GPU thermal failure.
      * Check Fleet Power Manager and Redfish PowerLimit logs for a rack or job cap.
      * Inspect the Slurm job power profile and any `nvidia-smi -pl` change on this node.
      * Confirm PSU/PDB shelf policy and that the cap is intentional for this SKU.
      * Compare the reduced power limit against peer nodes in the same rack.

ACTION  do not RMA the GPU; run the air-cooled or liquid-cooled checks above
```

### Thermal slowdown vs SW power cap vs HW power brake

| Class | Signature | Typical telemetry | Do this |
| --- | --- | --- | --- |
| `THERMAL_SLOWDOWN` | Bit `0x20` or `0x40` / `Thermal_Slowdown`, or temp >= slowdown with falling clocks and power well below the limit | 84 C, 488 W / 700 W, 1395 MHz | Do not RMA the GPU. Air-cooled H100/H200: fans, intake, TIM/heatsink. Liquid-cooled GB200/GB300: delta-T, cold plate, QD, CDU flow |
| `SW_POWER_CAP` | Mask `0x04` / `SW_Power_Cap`, or a cool GPU hugging >=95% of a reduced limit with reduced SM clock | 55 C, 498 W / 500 W, 1605 MHz | Fleet Power Manager / Redfish `PowerLimit`, Slurm `nvidia-smi -pl`, PSU/PDB shelf policy |
| `HW_POWER_BRAKE` | Bit `0x80` / `HW_Power_Brake` (mask `0x88` with HW Slowdown) | 62 C, 290 W / 700 W, 495 MHz ([sources](modules/02_power_thermal_throttling/README.md#where-the-power-brake-numbers-come-from)) | PSU redundancy, PDB / GPU board rails, BMC SEL for OCP or rail droop |
| `HW_SLOWDOWN_UNKNOWN` | Bit `0x08` with no `0x20`, `0x40` or `0x80` | Clocks cut by a factor of 2 or more with no cause named | Watch below 3 readings in a row, drain at 3 or more. BMC SEL, cold boot, re-seat, then swap test |
| `SLOW_CLOCK_UNKNOWN` | Mask `0x0` and a clock below half speed on a GPU that is not idle | 507 of 1980 MHz at 96% load | Watch below 3 busy readings in a row, drain at 3 or more. Check for a locked clock first |
| `UNKNOWN` | No slowdown in the file, but a throttle value is missing or there are fewer than 3 readings | One clean reading, or `[N/A]` in the throttle column | Take more readings under load |
| `HEALTHY` | No active throttle bits or heuristic match in 3 or more readings | ~61 C, ~670 W / 700 W, 1980 MHz | Keep |

## Fault library

Each fault is defined once in [`faults/`](faults/README.md). The kit generates sample output from it, then has to reach the right verdict from that output alone.

```bash
python -m gpu_triage.faultlib check
```

## Tests

```bash
pytest
```

CI runs the same suite on Python 3.10 and 3.12 for pushes to `main` and for pull requests.

## License

MIT. See [LICENSE](LICENSE).
