# Module 02 — Power and thermal throttling diagnostics

Day 2 lab: 1-minute `nvidia-smi --query-gpu=...` CSV telemetry from an H100-class node. Module 01 answers "is this GPU sick right now?" Module 02 answers "when did the clocks clamp, and was it heat, a software power cap, or a hardware `PWR_BRK#` brake?"

## Planted timeline (`fixtures/day2_throttle/gpu_telemetry_60m.csv`)

| Minutes | What the CSV shows | Classification |
| --- | --- | --- |
| 0–19 | ~60–63 C, ~665–677 W / 700 W, 1980 MHz, throttle mask `0x0` | `HEALTHY` |
| 20–34 | Held at 84 C, power falling to 488 W / 700 W, SM clock falling to 1395 MHz, `SW_Thermal_Slowdown (0x20)` | `THERMAL_SLOWDOWN` |
| 35–44 | Airflow restored: power and clocks return, temperature falls from 80 C to 62 C | `HEALTHY` |
| 45–54 | ~55 C, 498 W / 500 W, 1605 MHz, `SW_Power_Cap (0x4)` | `SW_POWER_CAP` |
| 55–59 | Cap lifted, 700 W limit restored | `HEALTHY` |

A second fixture, `fixtures/day2_throttle/hw_power_brake.csv`, asserts `HW_Slowdown\|HW_Power_Brake_Slowdown (0x88)` for minutes 3–5 so `PWR_BRK#` detection is covered independently of the thermal/power-cap story.

### Evidence

All telemetry in `fixtures/day2_throttle/` is `synthetic`. It is written to obey these rules, which `tests/test_fixture_rules.py` checks:

| Rule | Label | Source |
| --- | --- | --- |
| HW Thermal Slowdown (`0x40`) or HW Power Brake (`0x80`) always comes with HW Slowdown (`0x08`) | `documented` | [nvidia-smi manual](https://docs.nvidia.com/deploy/nvidia-smi/index.html) |
| A HW slowdown reduces the core clocks by a factor of 2 or more | `documented` | [nvml.h](https://github.com/NVIDIA/go-nvml/blob/main/gen/nvml/nvml.h) |
| That means 990 MHz or less here (1980 / 2) | `inferred` | NVIDIA does not name the reference clock |
| Mask `0x0` means clocks are as high as possible | `documented` | [nvml.h](https://github.com/NVIDIA/go-nvml/blob/main/gen/nvml/nvml.h) |

## Classification

| Class | How it is detected | What it means | First checks |
| --- | --- | --- | --- |
| `HW_POWER_BRAKE` | Bit `0x80` or `HW_Power_Brake` in throttle reasons | Emergency PSU/PDB/CPLD `PWR_BRK#` (<100 µs hardware signal) | PSU redundancy, PDB rails / Bianca supply voltage, BMC SEL for OCP or rail droop |
| `THERMAL_SLOWDOWN` | Bit `0x20` or `0x40` / `Thermal_Slowdown`, or GPU temp >= slowdown threshold while SM clock drops and power falls well below the limit | Cooling or airflow clamp | Do not RMA the GPU. Air-cooled H100/H200: `ipmitool sdr type Fan`, intake, TIM/heatsink. Liquid-cooled GB200/GB300: inlet/outlet delta-T, cold-plate sensors, QD seating, CDU flow |
| `SW_POWER_CAP` | Bit `0x04` / `SW_Power_Cap`, or a cool GPU hugging >=95% of a reduced power limit with a reduced SM clock | Software or rack power cap | Fleet Power Manager / Redfish `PowerLimit` logs, Slurm job power profile (`nvidia-smi -pl`), PSU/PDB shelf policy |
| `HW_SLOWDOWN_UNKNOWN` | Bit `0x08` with no `0x20`, `0x40` or `0x80` | The hardware cut the clocks and no bit names the cause. It can be a short power spike or a harmless clock change | Fewer than 3 readings in a row: watch. 3 or more: drain, then BMC SEL, cold boot, re-seat and swap test, one at a time. The threshold is `inferred` |
| `HEALTHY` | None of the above | No active throttling | Keep |

`HW_POWER_BRAKE` outranks `HW_SLOWDOWN_UNKNOWN`, which outranks thermal slowdown, which outranks a software power cap. Contiguous minutes of the same class collapse into one incident window with start/end minutes, peak temp, min SM clock, and estimated step-time straggler slowdown:

```
slowdown % = (baseline_clock - min_sm_clock) / baseline_clock * 100
```

On the 60-minute fixture the thermal window drops 1980 -> 1395 MHz, about **29.55%**. A distributed step waits on the slowest rank, so that clock clamp is the straggler tax.

The parser also accepts raw `nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,power.limit,clocks.sm,clocks_throttle_reasons.active --format=csv` headers, including unit suffixes such as `power.draw [W]`.

## CLI

```bash
gpu-triage throttle fixtures/day2_throttle/gpu_telemetry_60m.csv
gpu-triage throttle fixtures/day2_throttle/gpu_telemetry_60m.csv --json
gpu-triage throttle fixtures/day2_throttle/hw_power_brake.csv --slowdown-temp 85 --baseline-clock 1980
```

Exit `0` is HEALTHY, `1` is INCIDENT, `2` is a parse or usage error.

Capture live telemetry:

```bash
nvidia-smi --query-gpu=timestamp,temperature.gpu,temperature.memory,power.draw,power.limit,clocks.sm,clocks_throttle_reasons.active \
  --format=csv -l 60 > /tmp/gpu_telemetry.csv
gpu-triage throttle /tmp/gpu_telemetry.csv
```
