# Module 02 — Power and thermal throttling diagnostics

Day 2 lab: 1-minute `nvidia-smi --query-gpu=...` CSV telemetry from an H100-class node. Module 01 answers "is this GPU sick right now?" Module 02 answers "when did the clocks drop, and was it heat, a software power cap, or a hardware `PWR_BRK#` brake?"

## Planted timeline (`fixtures/day2_throttle/gpu_telemetry_60m.csv`)

| Minutes | What the CSV shows | Classification |
| --- | --- | --- |
| 0–19 | ~60–63 C, ~665–677 W / 700 W, 1980 MHz, throttle mask `0x0` | `HEALTHY` |
| 20–34 | Held at 84 C, power falling to 488 W / 700 W, SM clock falling to 1395 MHz, `SW_Thermal_Slowdown (0x20)` | `THERMAL_SLOWDOWN` |
| 35–44 | Airflow restored: power and clocks return, temperature falls from 80 C to 62 C | `HEALTHY` |
| 45–54 | ~55 C, 498 W / 500 W, 1605 MHz, `SW_Power_Cap (0x4)` | `SW_POWER_CAP` |
| 55–59 | Cap lifted, 700 W limit restored | `HEALTHY` |

A second fixture, `fixtures/day2_throttle/hw_power_brake.csv`, shows mask `0x88` (HW Slowdown and HW Power Brake), 495 MHz and 290 W for minutes 3–5 so `PWR_BRK#` detection is covered independently of the thermal/power-cap story.

### Evidence

All telemetry in `fixtures/day2_throttle/` is generated from the [fault library](../../faults/README.md) and is not from a real node. It has to obey these rules, which the tests check:

| Rule | Label | Source |
| --- | --- | --- |
| HW Thermal Slowdown (`0x40`) or HW Power Brake (`0x80`) always comes with HW Slowdown (`0x08`) | `documented` | [nvidia-smi manual](https://docs.nvidia.com/deploy/nvidia-smi/index.html) |
| A HW slowdown reduces the core clocks by a factor of 2 or more | `documented` | [nvml.h](https://github.com/NVIDIA/go-nvml/blob/main/gen/nvml/nvml.h) |
| That means 990 MHz or less here (1980 / 2) | `inferred` | NVIDIA does not name the reference clock |
| Mask `0x0` means clocks are as high as possible | `documented` | [nvml.h](https://github.com/NVIDIA/go-nvml/blob/main/gen/nvml/nvml.h) |

#### Where the power brake numbers come from

The clock is `derived` from two vendor documents:

```
NVIDIA H100 whitepaper, PDF page 39 maximum boost clock           1980 MHz
Dell XE9680 manual, page 30         brake cuts clocks to          one-fourth
                                    1980 / 4 =                    495 MHz
```

The [Dell XE9680](https://dl.dell.com/content/manual32710519-dell-poweredge-xe9680-installation-and-service-manual.pdf?language=en-us) is an 8-GPU HGX H100 server. Its manual says the brake triggers when two or more PSUs fail and the redundancy policy is set to PSU redundant. One failed PSU does not trigger it. The number of PSUs differs by vendor.

The whitepaper ([public copy](https://github.com/tpn/pdfs/blob/master/NVIDIA%20H100%20Tensor%20Core%20GPU%20Architecture%20-%20NVIDIA%20Whitepaper%20(2023).pdf)) rates FP16 and BF16 tensor work at 1830 MHz. The lab keeps a healthy GPU at 1980 MHz.

Older GPUs agree with one-fourth:

| GPU | Reading while braked | Share of maximum | Source |
| --- | --- | --- | --- |
| A100 | 288 MHz | 20.4% of 1410 MHz | [Microsoft, POLCA paper](https://arxiv.org/abs/2308.12908), [maximum clock](https://forums.developer.nvidia.com/t/power-consumption-of-gpus-does-not-go-above-100w-nvidia-smi/256737) |
| V100 | 360 MHz at 97% utilization | 24.7% of 1455 MHz | [NVIDIA forum](https://forums.developer.nvidia.com/t/hw-power-brake-slowdown/72351) |

The power is still `inferred`, because no public H100 reading was found. 290 W is the top of the range:

| GPU | Power while braked | Share of limit | On a 700 W GPU |
| --- | --- | --- | --- |
| A100 | under 100 W | 25% of 400 W | about 175 W |
| V100 | 103.59 W | 41.4% of 250 W | about 290 W |

Dell also says performance drops to around one-fifth, a little worse than the clock alone. The library scales compute time by the clock, which gives a 295 ms step. One-fifth would give 365 ms.

## Classification

| Class | How it is detected | What it means | First checks |
| --- | --- | --- | --- |
| `HW_POWER_BRAKE` | Bit `0x80` or `HW_Power_Brake` in throttle reasons | Emergency PSU/PDB/CPLD `PWR_BRK#` signal that cuts the clocks in hardware | PSU redundancy, PDB rails / GPU board supply voltage, BMC SEL for OCP or rail droop |
| `THERMAL_SLOWDOWN` | Bit `0x20` or `0x40` / `Thermal_Slowdown`, or GPU temp >= slowdown threshold while SM clock drops and power falls well below the limit | Cooling or airflow problem | Do not RMA the GPU. Air-cooled H100/H200: `ipmitool sdr type Fan`, intake, TIM/heatsink. Liquid-cooled GB200/GB300: inlet/outlet delta-T, cold-plate sensors, QD seating, CDU flow |
| `SW_POWER_CAP` | Bit `0x04` / `SW_Power_Cap`, or a cool GPU hugging >=95% of a reduced power limit with a reduced SM clock | Software or rack power cap | Fleet Power Manager / Redfish `PowerLimit` logs, Slurm job power profile (`nvidia-smi -pl`), PSU/PDB shelf policy |
| `HW_SLOWDOWN_UNKNOWN` | Bit `0x08` with no `0x20`, `0x40` or `0x80` | The hardware cut the clocks and no bit names the cause. It can be a short power spike or a harmless clock change | Fewer than 3 readings in a row: watch. 3 or more: drain, then BMC SEL, cold boot, re-seat and swap test, one at a time. The threshold is `inferred` |
| `SLOW_CLOCK_UNKNOWN` | Mask `0x0`, SM clock below half of the baseline and a GPU that is busy or has no load reading | The GPU is slow and no flag explains it | See the decision below |
| `UNKNOWN` | None of the above, but a throttle value is missing or the file has fewer than 3 readings | The file does not show enough | Take more readings, see below |
| `HEALTHY` | None of the above in 3 or more readings | No active throttling | Keep |

`HW_POWER_BRAKE` outranks `HW_SLOWDOWN_UNKNOWN`, which outranks `SLOW_CLOCK_UNKNOWN`, which outranks thermal slowdown, which outranks a software power cap, which outranks `UNKNOWN`. Contiguous minutes of the same class collapse into one incident window with start/end minutes, peak temp, min SM clock, and estimated step-time straggler slowdown:

```
slowdown % = (baseline_clock - min_sm_clock) / baseline_clock * 100
```

On the 60-minute fixture the thermal window drops 1980 -> 1395 MHz, about **29.55%**. A distributed step waits on the slowest rank, so that clock drop is the straggler tax.

The parser also accepts raw `nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,power.limit,clocks.sm,clocks_throttle_reasons.active --format=csv` headers, including unit suffixes such as `power.draw [W]`.

### When the file does not show enough

```
no slowdown in the file
   |-- a reading has no throttle value ---> UNKNOWN
   |-- 1 or 2 readings -------------------> UNKNOWN
   '-- 3 or more, all with a value -------> HEALTHY
```

A GPU can look fine at 10:00 and slow down at 10:05, so one clean reading is not a healthy baseline. A slowdown always counts, also in a file with one reading. The heat, power and clock checks still run on a reading without a throttle value.

| Claim | Label | Source |
| --- | --- | --- |
| The value `0` means no reason is active | documented | [nvml.h](https://github.com/NVIDIA/go-nvml/blob/main/gen/nvml/nvml.h), `nvmlClocksEventReasonNone` |
| NVIDIA renamed throttle reasons to event reasons and added the old column name back | documented | [nvidia-smi change log](https://docs.nvidia.com/deploy/nvidia-smi/index.html) |
| At least 3 readings for `HEALTHY` | `inferred` | Lab judgment. NVIDIA does not publish a limit |

### A slow clock with no flag

```
clock below half speed, mask 0x0
   |-- load below 50% ---------> HEALTHY, an idle GPU slows down
   |-- no load reading --------> WATCH, capture again with utilization.gpu
   '-- load 50% or more
        |-- 1 or 2 in a row ---> WATCH
        '-- 3 or more in a row -> DRAIN
```

The idle flag (`0x01`) and the applications clocks flag (`0x02`) also count as healthy, because they explain the slow clock.

| Claim | Label | Source |
| --- | --- | --- |
| A GPU can run slow under load with no flag set | Reported by owners, not by NVIDIA | [DGX Spark thread](https://forums.developer.nvidia.com/t/investigating-513mhz-cap-for-gpu/361296): 507 MHz at 96% utilization |
| Half speed, 50% load and 3 readings | `inferred` | Lab judgment. NVIDIA does not publish these limits |
| `0x02` is no longer used, so a clock locked with `nvidia-smi -lgc` may show no flag | `inferred` | [nvml.h](https://github.com/NVIDIA/go-nvml/blob/main/gen/nvml/nvml.h) marks `0x02` as no longer used. It does not say what a locked clock reports |

`utilization.gpu` is the share of time that any work was running on the GPU. It does not say how hard the GPU was working.

## CLI

```bash
gpu-triage throttle fixtures/day2_throttle/gpu_telemetry_60m.csv
gpu-triage throttle fixtures/day2_throttle/gpu_telemetry_60m.csv --json
gpu-triage throttle fixtures/day2_throttle/hw_power_brake.csv --slowdown-temp 85 --baseline-clock 1980
```

Exit `0` is HEALTHY, `1` is INCIDENT, `2` is a parse or usage error and `3` is UNKNOWN.

Capture live telemetry from one GPU. Without `-i`, `nvidia-smi` prints every GPU in turn and "3 readings in a row" would count different GPUs. The kit refuses a file whose `index` column shows more than one GPU. It cannot detect the mix without that column.

```bash
nvidia-smi -i 3 --query-gpu=timestamp,index,utilization.gpu,temperature.gpu,temperature.memory,power.draw,power.limit,clocks.sm,clocks_throttle_reasons.active \
  --format=csv -l 60 > /tmp/gpu3_telemetry.csv
gpu-triage throttle /tmp/gpu3_telemetry.csv
```
