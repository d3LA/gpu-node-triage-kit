# Module 01 — 8-GPU H100 thermal, ECC, and rail-aligned topology

Day 1 lab node: `gpu-h100-r04u12`, 8x NVIDIA H100 80GB HBM3 SXM5, driver 550.90.07, CUDA 12.4.

This module answers the first bridge-call questions:

1. Is any GPU in thermal slowdown, and is the throttle state software or hardware?
2. Is any GPU showing uncorrectable HBM ECC or a row-remap failure?
3. Is the NVLink mesh still `NV18` all-to-all?
4. Does each GPU still have an InfiniBand HCA at `PIX` or `PXB`?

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
| `WARN` | Correctable ECC, SW Power Cap, GPU temp at/above max operating but below slowdown, no T.Limit margin left or elevated HBM temp | Watch, do not drain |
| `WARN` with `recheck` | HW Power Brake Slowdown, or HW Slowdown with no flag that names the cause | Watch and take another reading now. One snapshot is weak evidence, so the next reading backs the drain decision |
| `UNKNOWN` | A value the verdict needs is missing or unreadable, or the topology does not show if the NVLinks or NICs are as they should be | Take another reading, or compare the topology with a healthy copy. It outranks `WARN`, and a drain still outranks it |
| `DRAIN_THERMAL` | SW/HW thermal slowdown, GPU temp at/above slowdown, T.Limit margin at/below the slowdown margin or HBM at/above memory max operating temp | Drain |
| `DRAIN_RMA` | Uncorrectable DRAM ECC, remapped-row uncorrectable count, or remapping failure | Drain and RMA the GPU |

### When a value is missing

A GPU is `HEALTHY` only when the kit has read every value the verdict needs:

- GPU temperature and HBM temperature
- its limits, as temperatures (GPU slowdown, GPU maximum operating and HBM maximum operating) or as T.Limit margins
- the five slowdown and power flags
- the DRAM error counts, the remapped row count and the remapping failure field

`ERR!`, `N/A`, an empty value and half a value such as `8` for a cut `86 C` all count as unreadable. Two more cases count as a gap:

- A line is there twice with different values. The worse value counts, so a fault is never erased.
- The `GPU` header line is damaged or missing. The values are still read and a fault in them still counts.

A GPU that prints T.Limit margins does not need `Memory Max Operating Temp`. None of the H100 and H200 files we read print that line (`derived`), so the kit uses its own 95 C limit for the HBM there (`synthetic`). The two A100 files we read print temperatures, and that line is in both.

The report names each gap:

```
  GPU 0  00000000:1B:00.0  UNKNOWN  <<<
    temp=60 C  hbm=66 C  power=664.12 W / 700.00 W
    - Not readable: HW Slowdown (ERR!)
```

The number of GPUs has to agree in three places: the `Attached GPUs` line, the GPUs in the text and the GPUs in `topo -m`. If one differs, the node is `UNKNOWN`.

| Input | Verdict | Exit code |
| --- | --- | --- |
| Complete and healthy | `PASS` | 0 |
| A gap and no fault | `UNKNOWN` | 3 |
| A gap and a confirmed fault | `FAIL` | 1 |
| No GPU in the text, or a file that is not text | parse error | 2 |

With ECC turned off, the DRAM counts read `N/A` and the GPU is `UNKNOWN`. Three of the eight H100 and H200 files in the [source project](../../fixtures/public_captures/README.md) look like that.

If one header line in the middle of the text is lost, the UUID line below it still shows where the next GPU starts (`inferred`). The report then lists that GPU as `unknown` in place of its bus ID. If the text has no UUID lines, the values show up under the GPU above and the later GPU numbers are one too low. The node is `UNKNOWN` or `FAIL` and the report says to check the bus ID first.

The kit cannot notice a GPU that is gone from all three places. A node that lost one GPU could report 7 everywhere (`inferred`).

### Temperature limits on a real H100

The Day 1 dump prints limits such as `GPU Slowdown Temp : 85 C`. A real H100 or H200 prints the margin that is left, called T.Limit:

```
        GPU Current Temp                               : 59 C
        GPU T.Limit Temp                               : 26 C
        GPU Slowdown T.Limit Temp                      : -2 C
        GPU Max Operating T.Limit Temp                 : 0 C
```

| Rule | With limits | With margins | Label |
| --- | --- | --- | --- |
| `DRAIN_THERMAL` | temp >= slowdown temp | margin <= slowdown margin | `inferred` |
| `WARN` | temp >= max operating temp | margin <= max operating margin | `inferred` |

NVIDIA describes T.Limit as the current margin to the maximum operating temperature. At 0 C or lower the GPU may optimize its clock for thermal conditions, and at the slowdown margin the hardware may do so ([nvidia-smi manual](https://docs.nvidia.com/deploy/nvidia-smi/index.html)). The kit applies its two temperature rules to these margins. The margin shows how hot the GPU is. The slowdown flags show if the clocks dropped.

The temperature and the margin do not add up to one fixed limit. In the four files here the sum is 85 C to 87 C.

For the HBM these GPUs print a limit as a margin and no current margin to compare it with. The kit uses its own HBM limits there: `WARN` at 85 C and `DRAIN_THERMAL` at 95 C. Label: `synthetic`, lab values that no NVIDIA source backs yet.

A missing NIC has its own rule: see [When a NIC disappears](#when-a-nic-disappears).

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

## When the matrix shows no NVLink

On an 8-GPU HGX H100 every GPU reads `NV18` to every other GPU. Not every server is built like that, so the kit looks at the whole matrix first:

| What the reading shows | Result |
| --- | --- |
| Every GPU pair reads `NV#` | `PASS` for NVLink |
| Some pairs read `NV#` and others do not | `FAIL` with `NVLINK_NOT_NV` |
| No pair reads `NV#` | `UNKNOWN` with `NVLINK_UNKNOWN` |

The L40S has no NVLink ([NVIDIA](https://www.nvidia.com/en-us/data-center/l40s/), `documented`), so an L40S server without `NV#` is normal. An H100 server that lost all its NVLinks looks the same in `topo -m`. Only a healthy copy from the same server model tells the two apart.

The rule still gives a wrong `FAIL` for servers where NVLink bridges join only some of the GPUs, such as [this one](https://github.com/NVIDIA/k8s-device-plugin/issues/436) with a bridge between two of its four A100 cards.

## Why `PIX` versus `SYS` matters for GPUDirect RDMA

On this HGX layout each GPU has a local ConnectX HCA on the same PCIe switch:

- `PIX` — at most one PCIe bridge. GPUDirect RDMA stays on-rail; the NIC DMAs HBM without bouncing through the CPU or UPI.
- `PXB`: several PCIe bridges, but still not the CPU's host bridge. This is the normal reading on a DGX H100.
- `NODE` — crosses PCIe host bridges inside the same NUMA node. Extra latency, still local socket.
- `PHB` — traverses the PCIe host bridge (typically the CPU root complex).
- `SYS` — crosses the SMP interconnect between NUMA nodes (UPI). A rail on `SYS` means the NIC sits on the other CPU: NCCL/IB traffic hairpins across sockets, GPUDirect RDMA often falls off the fast path, and all-reduce tails spike even though `nvidia-smi` still shows the GPU as present.

**The rule:** a GPU passes when at least one NIC is `PIX` or `PXB` to it, whatever the NIC's number. `NODE` or `SYS` to all the other NICs is expected. The rule only fits servers that connect GPUs and NICs through PCIe switches, and the reading itself shows if that is so:

| What the reading shows | Result |
| --- | --- |
| Every GPU has a `PIX` or `PXB` NIC | `PASS` |
| Some GPUs have one and another GPU has none | `FAIL`. With fewer NICs than GPUs, see [When a NIC disappears](#when-a-nic-disappears) |
| No GPU has one, or no NICs are listed | `UNKNOWN` with `RAIL_UNKNOWN` |
| `nvidia-smi` cut the list off: "only displaying 56 in the matrix" | `UNKNOWN` with `RAIL_UNKNOWN` |

No near NIC for any GPU is normal in a GB200. Its GPUs reach the CPU over NVLink C2C and its NICs over PCIe, so this one reads `SYS` for every GPU and NIC pair ([DRANET example](https://github.com/kubernetes-sigs/dranet/blob/813b22602abf4131916ceb900096b2317d7c27a9/examples/oci_oke_examples/BM.GPU.GB200-v3.4/README.md), `documented`). Another reading would look the same, so the report asks for a comparison with a healthy copy from the same server model. A card that `lspci` no longer sees is still a FAIL.

The number does not count because it follows the order the system found the cards in, and storage cards get numbers too (`inferred`). On the DGX H100 in [NVIDIA's guide](https://docs.nvidia.com/dgx-basepod/deployment-guide-dgx-basepod/latest/nvlink.html), GPU 3 is `PXB` to NIC 5 and `NODE` to NIC 3 (`documented`). The limit is the one NCCL uses for GPUDirect RDMA by default: `netGdrLevel = PATH_PXB` in [paths.cc](https://github.com/NVIDIA/nccl/blob/master/src/graph/paths.cc) (`documented`).

The rule cannot see a card that sits next to the wrong GPU as long as every GPU still has a near NIC. Compare the server with its slot map for that.

In the Day 1 lab server the numbers do match: `GPU i` is `PIX` to `NIC i`.

The degraded fixture `fixtures/day1_h100_r04u12/nvidia_smi_topo_degraded.txt` shows NIC 3 plugged into the wrong slot, so `GPU3<->NIC3` reads `NODE` instead of `PIX`.

A broken link does not do this. The label says which switches and CPUs sit between two devices, not how well the link works:

| What happened to NIC 3 | `GPU3<->NIC3` | What to check |
| --- | --- | --- |
| Link runs slow | still `PIX` | Link speed and width, for example `current_link_width` in sysfs |
| Link is dead | No `PIX` NIC for GPU 3, and one NIC fewer in the list | [When a NIC disappears](#when-a-nic-disappears) |
| Card is in the wrong slot | `NODE` or `SYS` | The slot against the server's slot map |

NVIDIA documents what the labels mean ([nvml.h](https://github.com/NVIDIA/go-nvml/blob/main/gen/nvml/nvml.h)). The slow and dead rows are `inferred` from that.

In this fixture the pair cannot read `SYS`. GPU 3 and NIC 3 both read `NODE` to the other devices on NUMA node 0, so they are on the same CPU, and `SYS` only appears between two CPUs:

```
CPU 0                                   CPU 1
GPU 0-3 and NIC 0-3   <---- SYS ---->   GPU 4-7 and NIC 4-7
own NIC: PIX                            own NIC: PIX
other NICs: NODE                        other NICs: NODE
```

For `SYS`, NIC 3 would have to be plugged into CPU 1, and then every link NIC 3 has would change. NVIDIA's [DGX H100 matrix](https://docs.nvidia.com/dgx-basepod/deployment-guide-dgx-basepod/latest/nvlink.html) follows the same pattern, with `PXB` for the own NIC.

## When a NIC disappears

`nvidia-smi topo -m` lists 7 NICs instead of 8. Drain means no new jobs start on the compute node, running jobs finish and a tech gets it for hands-on work ([Slurm `DRAIN`](https://slurm.schedmd.com/scontrol.html)). So the rule is: watch while the logs and data are being checked, and drain once they point to physical work.

```
fewer NICs than GPUs in topo -m, and a GPU without a near one
        |
        v
does lspci still see every card?
        |-- not checked yet --> WATCH  NIC_MISSING    read dmesg and the SEL, save lspci -D
        |-- yes --------------> WATCH  NIC_MISSING    driver or firmware
        |-- same count, but
        |   at new addresses -> WATCH  NIC_MISSING    the healthy copy is out of date
        '-- no ---------------> DRAIN  NIC_OFF_PCIE   card, riser, slot or PCIe switch
```

**A spare card counts too.** Some servers have more network cards than the GPUs need, for example for storage. If `--pci` shows that any network card is gone, the result is `FAIL` with `NIC_OFF_PCIE`, even when every GPU still has a near NIC. The report names the card. Without `--pci` the kit cannot see it.

A virtual function is a share of a card and not a card ([Linux kernel](https://docs.kernel.org/PCI/pci-iov-howto.html), `documented`). `lspci` lists each one, and the kit skips them, so turning them off does not look like a lost card.

Once drained, work from the least to the most impact, one part at a time, and run `lspci` after each step: confirm the slot, reseat the card, reseat the riser or internal cable, swap in a known good card, then suspect the slot or the PCIe switch.

**Which card is it?** The kit does not trust NIC numbers here. They follow the order the system found the cards in, so when NIC 3 disappears NIC 4 can become the new NIC 3 (`inferred`). It uses two things instead:

- **The `PIX` and `PXB` links.** The GPU with neither is the one that lost its card.
- **The PCIe address**, such as `0000:5e:00.0`. The kit compares `lspci -D` from now with a copy saved while the compute node was healthy.

### When the healthy copy is out of date

PCIe addresses can move too. Dell documents it on the XE9680, an 8-GPU HGX server: BIOS 2.4.4 changes the addresses on purpose. The addresses are from Dell's example for its XE servers (`documented`, [Dell 000377022](https://www.dell.com/support/kbdoc/en-us/000377022/poweredge-xe-16g-servers)). Pairing each old address with a new one follows the order of Dell's lists (`inferred`):

| Card | Before the BIOS update | After |
| --- | --- | --- |
| ConnectX-6 Dx | `2a:00.0` | `27:00.0` |
| ConnectX-7 | `54:00.0` | `4d:00.0` |
| ConnectX-7 | `67:00.0` | `5e:00.0` |
| ConnectX-7 | `d1:00.0` | `ca:00.0` |
| ConnectX-7 | `e3:00.0` | `da:00.0` |

A ConnectX-7 that fails after the update cannot be found with the old list, and a tech who trusts it can pull the wrong card. So the kit compares model by model:

| What happened since the healthy copy | What the kit says |
| --- | --- |
| BIOS update, no card lost | Watch. The healthy copy is out of date |
| BIOS update, then a ConnectX-7 dies | Drain, without naming an address |
| A 10G card was added, then a ConnectX-7 dies | Drain, naming the ConnectX-7. The new card does not hide it |
| One ConnectX-7 gone and one at a new address | Watch. It moved, or one died and another was added |

The kit cannot catch every case. If one NIC was moved to another slot, no new copy was saved and that NIC then dies, the kit names its old address. Save a new copy after every BIOS update, part swap or slot move, and confirm the slot before pulling a card.

| Claim | Label | Source |
| --- | --- | --- |
| A card can vanish from `lspci` while the bridges above it stay listed | `documented` as one user's report on a DGX Spark | [NVIDIA forum](https://forums.developer.nvidia.com/t/connectx-7-nics-no-longer-appear/363193) |
| A card that stopped answering reads as all ones | `documented` | [Linux kernel PCI error recovery](https://docs.kernel.org/PCI/pci-error-recovery.html) |
| `lspci` shows that card as `(rev ff)`, so the kit counts it as gone | `inferred` | From the row above |
| Newer drivers print the PCIe address and slot with `nvidia-smi topo -nic` | `documented` | [nvidia-smi manual](https://docs.nvidia.com/deploy/nvidia-smi/index.html) |
| NVIDIA's NIC monitor treats a NIC missing for 3 checks in a row as fatal | `documented` | [NVSentinel](https://docs.nvidia.com/nvsentinel/v1.36.0/components/nic-health-monitor.md) |

The kit reads one snapshot, so it does not count checks in a row.

## When an NVLink fails

One failed NVLink is not documented to turn a GPU pair into `SYS`. On an HGX H100, `nvidia-smi nvlink -s` shows that link as inactive. If a whole NVSwitch is unavailable, new CUDA jobs fail to start.

`gpu-triage nvlink` reads the state of every link and the error counters:

```bash
(nvidia-smi nvlink -s; nvidia-smi nvlink -e) > first.txt
sleep 60
(nvidia-smi nvlink -s; nvidia-smi nvlink -e) > second.txt
gpu-triage nvlink --node gpu-h100-r04u12 first.txt second.txt --seconds 60 --gpus 8
```

`--gpus` is the number of GPUs in the compute node. The output does not say how many there should be, so without this option the report says that the count was not checked.

| What the readings show | Verdict | Finding |
| --- | --- | --- |
| 18 active links on every GPU and no errors | `PASS` | None |
| An inactive link in one reading | `WARN`, watch | `NVLINK_INACTIVE_ONCE` |
| The same link inactive in both readings | `FAIL`, drain | `NVLINK_INACTIVE` |
| A link that was inactive and is active again | `WARN`, watch | `NVLINK_CAME_BACK` |
| A link below 26.562 GB/s | `WARN`, watch | `NVLINK_SLOW` |
| Errors in a single reading | `WARN`, watch | `NVLINK_ERRORS_UNDATED` |
| A new replay or recovery error | `FAIL`, drain | `NVLINK_NEW_ERRORS` |
| 100 or more new CRC errors per second on one GPU | `FAIL`, drain | `NVLINK_CRC_HIGH` |
| Fewer new CRC errors | `WARN`, watch | `NVLINK_CRC_LOW` |
| Errors from before the first reading and none new | `PASS` | `NVLINK_OLD_ERRORS` |
| A link that is not in the text | `UNKNOWN` | `NVLINK_NOT_LISTED` |
| An active link without its three error counters | `UNKNOWN` | `NVLINK_ERRORS_NOT_LISTED` |
| A GPU missing from the numbering or from the second reading, or a count that differs from `--gpus` | `UNKNOWN` | `GPU_NOT_LISTED` |

`UNKNOWN` exits with 3 and asks for another reading. It outranks a watch, and a confirmed fault still gives `FAIL`. `nvidia-smi nvlink -s` on its own has no error counters, so it is `UNKNOWN` too. A line the kit cannot read at all, such as `N/A` in place of a counter, is refused with exit code 2.

Only the newest reading has to be complete. When the first one misses a counter, the errors on it get no date and never count as new.

The counters run until something resets them. A total on its own cannot say whether the errors came today or last month, so new errors between two readings decide. NVIDIA DCGM compares a time window in the same way.

The rate is an average over the time between the readings. A short burst looks small in a long gap, so keep the gap near one minute unless you are comparing a burn-in.

The check covers H100 and H200 SXM GPUs. It refuses H100 PCIe and NVL cards, which leave some links unused, and Blackwell GPUs, which print other counters.

After a drain, follow the steps the kit prints:

```
second reading still inactive
        |
      drain (running jobs finish)
        |
save the evidence -> find the far end -> reset -> burn-in under real load
                                                        |
                                   compare the error counters before and after
                                        |                              |
                                  back to the pool              replace the part
```

| New errors during the burn-in | NVIDIA DCGM | Call |
| --- | --- | --- |
| None | Pass | Back to the pool, keep watching that link |
| Fewer than 100 CRC errors per second | One check warns, a stricter one fails | Longer test. Replace the part if they keep climbing |
| 100 or more CRC errors per second | Fail | Replace the part |
| Any replay or recovery error | Fail | Replace the part |
| An inactive link | Fail | Replace the part |

If a link drops again after a passed burn-in, the part is a test escape: it is bad and the test missed it. Replace it.

| Claim | Label | Source |
| --- | --- | --- |
| What a failed link and an unavailable NVSwitch look like on an HGX H100 | `documented` | [Fabric Manager guide](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html) |
| No inactive link is allowed. Drain, reset the GPU, restart the OS, then service | `documented` | [NVIDIA health checks](https://docs.nvidia.com/health-validation/reference/checks/nvlink) |
| The error limits | `documented` | [DCGM thresholds](https://github.com/NVIDIA/DCGM/blob/master/common/ErrorThresholds/error_thresholds.yaml.in) |
| DCGM subtracts the start of a time window from its end, one GPU at a time | `documented` | [DCGM source](https://github.com/NVIDIA/DCGM/blob/master/modules/health/DcgmHealthWatch.cpp), `MonitorNVLink4Fields` |
| The limit of 100 also fits the CRC column in `nvidia-smi nvlink -e` | `inferred` | DCGM reads two CRC counters and `nvidia-smi` prints one |
| 18 links on an H100, each at 26.562 GB/s or more | `documented` | [NVIDIA health checks](https://docs.nvidia.com/health-validation/reference/checks/nvlink) |
| The H200 SXM has the same limits as the H100 | `inferred` | Same NVLink generation. NVIDIA's page does not list the H200 |
| N GPUs have the numbers 0 to N-1, so a hole in the numbers is a missing GPU | `documented` | [NVML manual](https://docs.nvidia.com/deploy/archive/R550/nvml-api/group__nvmlDeviceQueries.html) |
| An inactive link needs no error counters | `inferred` | The manual does not say what `-e` prints for one |
| What the three counters count, and `nvidia-smi nvlink -re` sets them to zero | `documented` | [nvidia-smi manual](https://manpages.ubuntu.com/manpages/resolute/man1/nvidia-smi.1.html) |
| A total since boot can keep an alert on long after the link recovered | `documented` as one user's report on GB200 | [NVSentinel issue 1990](https://github.com/NVIDIA/NVSentinel/issues/1990) |
| The layout of the `-e` output on an H100 | `documented` as one user's sample | [ml-engineering guide](https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/nvidia/debug.md) |
| The text `<inactive>` for a link that is down | `documented` as one user's sample on a GV100 | [NVIDIA forum](https://forums.developer.nvidia.com/t/nv-link-setup-troubleshooting-and-nv-link-status-output-help/112851) |
| `dcgmi diag -r 4` takes under 2.25 hours on 8 Hopper GPUs. NVBandwidth is off by default and the NCCL tests are skipped until they are installed | `documented` | [DCGM Diagnostics](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html) |
| Comparing GPUs to find the bad side, and a reset clearing clues | `inferred` | Not tested on a real server |
| Which errors mean "replace the part" | The maintainer's rule | NVIDIA's limits only say pass or fail |

## Fixtures

| Path | Contents |
| --- | --- |
| `fixtures/day1_h100_r04u12/nvidia_smi_summary.txt` | `nvidia-smi` table with GPU 3 at 86 C / 492 W and GPU 5 Volatile Uncorr. ECC 3 |
| `fixtures/day1_h100_r04u12/nvidia_smi_q_thermal_ecc.txt` | Compact `-q -d TEMPERATURE,POWER,ECC` dump matching the Day 1 simulator keys, expanded to 8 GPUs. It has no HW Slowdown and HW Power Brake lines, so its six other GPUs are `UNKNOWN` |
| `fixtures/day1_h100_r04u12/nvidia_smi_q_thermal_ecc_full.txt` | Nested ECC layout closer to stock `nvidia-smi -q` |
| `fixtures/day1_h100_r04u12/nvidia_smi_topo.txt` | Healthy `NV18` + `PIX` rails |
| `fixtures/day1_h100_r04u12/nvidia_smi_topo_degraded.txt` | NIC 3 in the wrong slot, so `GPU3<->NIC3` reads `NODE` |
| `fixtures/day1_h100_r04u12/nvidia_smi_topo_pair_not_nv.txt` | Synthetic. `GPU2<->GPU6` reads `SYS`, to check that the kit flags a GPU pair without NVLink. No source says a failed NVLink looks like this |
| `fixtures/nic_missing_h100_r04u12/` | Synthetic. `topo -m` without GPU 3's NIC and the other NICs renumbered, plus `lspci -D` from before, after, and after with a new card added |
| `fixtures/nvlink_h100_r04u12/` | Synthetic. `nvlink -s` and `-e` output: healthy, link 7 on GPU 3 inactive in two readings and 240 CRC errors on GPU 5. The files leave out the counters of the inactive link, because no source shows what `-e` prints for one |
| `fixtures/public_captures/` | Real H100 and H200 output from a public project, with four driver versions. [Source and license](../../fixtures/public_captures/README.md) |
| `fixtures/healthy_h100_r04u12/` | All-healthy query, summary, and topology |
| `fixtures/warn_h100_r04u12/` | GPU 2 WARN: 84 C, correctable ECC, SW Power Cap |

Capture the same dumps on a live node:

```bash
nvidia-smi -q -d TEMPERATURE,POWER,ECC,PERFORMANCE,ROW_REMAPPER > /tmp/nvidia_smi_q_thermal_ecc.txt
nvidia-smi topo -m > /tmp/nvidia_smi_topo.txt
gpu-triage triage --node "$(hostname -s)" --query /tmp/nvidia_smi_q_thermal_ecc.txt --topo /tmp/nvidia_smi_topo.txt
```

Save the network cards while the compute node is healthy, and again after every BIOS update, part swap or slot move:

```bash
lspci -D > lspci_healthy.txt
```

## CLI examples

Day 1 faults (expect FAIL, drain command, exit 1):

```bash
gpu-triage triage \
  --node gpu-h100-r04u12 \
  --query fixtures/day1_h100_r04u12/nvidia_smi_q_thermal_ecc_full.txt \
  --topo fixtures/day1_h100_r04u12/nvidia_smi_topo.txt
```

JSON for a ticket or a Slack bot:

```bash
gpu-triage triage \
  --node gpu-h100-r04u12 \
  --query fixtures/day1_h100_r04u12/nvidia_smi_q_thermal_ecc_full.txt \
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
