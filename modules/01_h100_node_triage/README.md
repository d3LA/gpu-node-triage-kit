# Module 01 — 8-GPU H100 thermal, ECC, and rail-aligned topology

Day 1 lab node: `gpu-h100-r04u12`, 8x NVIDIA H100 80GB HBM3 SXM5, driver 550.90.07, CUDA 12.4.

This module answers the first bridge-call questions:

1. Is any GPU in thermal slowdown, and is the clamp software or hardware?
2. Is any GPU showing uncorrectable HBM ECC or a row-remap failure?
3. Is the NVLink mesh still `NV18` all-to-all?
4. Is each GPU still `PIX` to its rail-aligned InfiniBand HCA (`GPU0<->NIC0` … `GPU7<->NIC7`)?

## Planted faults

| GPU | Bus-Id | Finding | Classification |
| --- | --- | --- | --- |
| 3 | `00000000:61:00.0` | 86 C GPU, 94 C HBM, 492.40 W / 700 W, SW and HW Thermal Slowdown Active, SW Power Cap Not Active | `DRAIN_THERMAL` |
| 5 | `00000000:B2:00.0` | Volatile DRAM Uncorrectable 3, Aggregate 12, Remapped Rows Uncorrectable 2, Remapping Failure Occurred: Yes | `DRAIN_RMA` |

The other six GPUs sit near 60 C, ~660–670 W, ECC counters at zero. Topology on the Day 1 dump is healthy: full `NV18` mesh and 1:1 `PIX` rails across NUMA 0 (`GPU0–3`) and NUMA 1 (`GPU4–7`).

## Classification

| Status | Meaning | Node action |
| --- | --- | --- |
| `HEALTHY` | Thermals, clocks-event reasons, and HBM ECC inside limits | Keep |
| `WARN` | Correctable ECC, SW Power Cap, GPU temp at/above max operating but below slowdown, or elevated HBM temp | Watch, do not drain |
| `WARN` with `recheck` | HW Power Brake Slowdown, or HW Slowdown with no flag that names the cause | Watch and take another reading now. One snapshot is weak evidence, so the next reading backs the drain decision |
| `DRAIN_THERMAL` | SW/HW thermal slowdown, GPU temp at/above slowdown, or HBM at/above memory max operating temp | Drain |
| `DRAIN_RMA` | Uncorrectable DRAM ECC, remapped-row uncorrectable count, or remapping failure | Drain and RMA the GPU |

`DRAIN_RMA` outranks `DRAIN_THERMAL` on the same GPU. Any drain-class GPU or a topology FAIL fails the node and prints:

```bash
scontrol update NodeName=<node> State=drain Reason="..."
```

Floor guidance covers air-cooled HGX H100 checks (inlet, fans, heatsink seating) and the liquid-cooled GB200/GB300/VR200 equivalents (cold-plate seating, QD flow, CDU delta-T, leak rope). A remap failure stays a GPU RMA on a liquid-cooled rack.

## Why `Remapping Failure Occurred: Yes` is an automatic RMA

H100 HBM3 uses row remapping: a failing row is retired and traffic moves to a spare row. That is a containment mechanism with a finite spare pool.

When the remapper reports **Remapping Failure Occurred: Yes**, spare rows are exhausted or the remap itself did not complete. The GPU can still show clocks and power, which is why GPU 5 looks thermally healthy at 61 C / 658 W. The memory path is not trustworthy:

- Volatile uncorrectable ECC means a live job already consumed bad HBM.
- Aggregate uncorrectable ECC is the lifetime count; 12 on GPU 5 is not a one-off.
- Remapped Rows Uncorrectable: 2 plus remap failure means containment failed.

Clearing counters, resetting the GPU, or “seeing if the next job survives” puts silent data corruption back into a distributed training run. Drain the node, record the UUID, and RMA the GPU.

## Why `PIX` versus `SYS` matters for GPUDirect RDMA

On this HGX layout each GPU has a local ConnectX HCA on the same PCIe switch:

- `PIX` — at most one PCIe bridge. GPUDirect RDMA stays on-rail; the NIC DMAs HBM without bouncing through the CPU or UPI.
- `NODE` — crosses PCIe host bridges inside the same NUMA node. Extra latency, still local socket.
- `PHB` — traverses the PCIe host bridge (typically the CPU root complex).
- `SYS` — crosses the SMP interconnect between NUMA nodes (UPI). A rail on `SYS` means the NIC sits on the other CPU: NCCL/IB traffic hairpins across sockets, GPUDirect RDMA often falls off the fast path, and all-reduce tails spike even though `nvidia-smi` still shows the GPU as present.

A healthy 8-rail node is 1:1: `GPU i` is `PIX` to `NIC i`, `NV18` to every other GPU. `NODE` between a GPU and a non-primary NIC on the same socket is expected. `SYS` from `GPU0–3` to `NIC4–7` is expected. `SYS` (or `NODE`/`PHB`) on the **primary** pair is a triage FAIL.

The degraded fixture `fixtures/day1_h100_r04u12/nvidia_smi_topo_degraded.txt` shows NIC 3 plugged into the wrong slot, so `GPU3<->NIC3` reads `NODE` instead of `PIX`.

A broken link does not do this. The label says which switches and CPUs sit between two devices, not how well the link works:

| What happened to NIC 3 | `GPU3<->NIC3` | What to check |
| --- | --- | --- |
| Link runs slow | still `PIX` | Link speed and width, for example `current_link_width` in sysfs |
| Link is dead | NIC 3 is not listed | Count the NICs, then `lspci` |
| Card is in the wrong slot | `NODE` or `SYS` | The slot against the server's slot map |

NVIDIA documents what the labels mean ([nvml.h](https://github.com/NVIDIA/go-nvml/blob/main/gen/nvml/nvml.h)). The slow and dead rows are `inferred` from that.

In this fixture the pair cannot read `SYS`. GPU 3 and NIC 3 both read `NODE` to the other devices on NUMA node 0, so they are on the same CPU, and `SYS` only appears between two CPUs:

```
CPU 0                                   CPU 1
GPU 0-3 and NIC 0-3   <---- SYS ---->   GPU 4-7 and NIC 4-7
own NIC: PIX                            own NIC: PIX
other NICs: NODE                        other NICs: NODE
```

For `SYS`, NIC 3 would have to be plugged into CPU 1, and then every link NIC 3 has would change. NVIDIA's [DGX H100 matrix](https://docs.nvidia.com/dgx-basepod/deployment-guide-dgx-basepod/latest/nvlink.html) follows the same pattern.

## Fixtures

| Path | Contents |
| --- | --- |
| `fixtures/day1_h100_r04u12/nvidia_smi_summary.txt` | `nvidia-smi` table with GPU 3 at 86 C / 492 W and GPU 5 Volatile Uncorr. ECC 3 |
| `fixtures/day1_h100_r04u12/nvidia_smi_q_thermal_ecc.txt` | Compact `-q -d TEMPERATURE,POWER,ECC` dump matching the Day 1 simulator keys, expanded to 8 GPUs |
| `fixtures/day1_h100_r04u12/nvidia_smi_q_thermal_ecc_full.txt` | Nested ECC layout closer to stock `nvidia-smi -q` |
| `fixtures/day1_h100_r04u12/nvidia_smi_topo.txt` | Healthy `NV18` + `PIX` rails |
| `fixtures/day1_h100_r04u12/nvidia_smi_topo_degraded.txt` | NIC 3 in the wrong slot, so `GPU3<->NIC3` reads `NODE` |
| `fixtures/day1_h100_r04u12/nvidia_smi_topo_nvlink_down.txt` | `GPU2<->GPU6` falls from `NV18` to `SYS` |
| `fixtures/healthy_h100_r04u12/` | All-healthy query, summary, and topology |
| `fixtures/warn_h100_r04u12/` | GPU 2 WARN: 84 C, correctable ECC, SW Power Cap |

Capture the same dumps on a live node:

```bash
nvidia-smi -q -d TEMPERATURE,POWER,ECC,PERFORMANCE,ROW_REMAPPER > /tmp/nvidia_smi_q_thermal_ecc.txt
nvidia-smi topo -m > /tmp/nvidia_smi_topo.txt
gpu-triage triage --node "$(hostname -s)" --query /tmp/nvidia_smi_q_thermal_ecc.txt --topo /tmp/nvidia_smi_topo.txt
```

## CLI examples

Day 1 faults (expect FAIL, drain command, exit 1):

```bash
gpu-triage triage \
  --node gpu-h100-r04u12 \
  --query fixtures/day1_h100_r04u12/nvidia_smi_q_thermal_ecc.txt \
  --topo fixtures/day1_h100_r04u12/nvidia_smi_topo.txt
```

JSON for a ticket or a Slack bot:

```bash
gpu-triage triage \
  --node gpu-h100-r04u12 \
  --query fixtures/day1_h100_r04u12/nvidia_smi_q_thermal_ecc.txt \
  --topo fixtures/day1_h100_r04u12/nvidia_smi_topo.txt \
  --json
```

Healthy baseline (expect PASS, exit 0):

```bash
gpu-triage triage \
  --node gpu-h100-r04u12 \
  --query fixtures/healthy_h100_r04u12/nvidia_smi_q_thermal_ecc.txt \
  --topo fixtures/healthy_h100_r04u12/nvidia_smi_topo.txt
```

On-call shorthand without the `triage` subcommand also works:

```bash
gpu-triage --node gpu-h100-r04u12 --query QUERY.txt --topo TOPO.txt
```
