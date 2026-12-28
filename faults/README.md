# Fault library

Each fault is defined once, in one JSON file. Sample output, checks and docs all come from that file.

```
definitions/hw_power_brake.json
   |
   |-- 1. evidence check   every number has a source or a label
   |-- 2. hardware rules   the numbers obey NVIDIA's documented behavior
   |-- 3. generated output what nvidia-smi would print, without the fault name
   |        '-- the kit diagnoses that output, and its verdict must match
   '-- 4. fixtures         files in fixtures/ must match what the library generates
```

The tests run all four checks, so a broken fault fails CI.

## Commands

```bash
python -m gpu_triage.faultlib check      # run the four checks
python -m gpu_triage.faultlib generate   # rewrite the fixtures, then run the checks
python -m gpu_triage.faultlib export --out library.json   # one file for the portfolio site
```

To change a number, edit the definition and run `generate`. Do not edit a generated fixture by hand.

The export adds the last reading, the step time and the topology matrix to each fault, plus the kit commit it came from. It refuses to run with uncommitted changes, so the site can always point back to the exact source.

## Faults

| ID | Starts at | Verdict |
| --- | --- | --- |
| `thermal_slowdown` | GPU | `THERMAL_SLOWDOWN` |
| `sw_power_cap` | compute node | `SW_POWER_CAP` |
| `hw_power_brake` | compute node | `HW_POWER_BRAKE` |
| `rail_off_pix` | rail | `FAIL` with `RAIL_NOT_PIX` |

## Evidence labels

| Label | Meaning | Must include |
| --- | --- | --- |
| `documented` | Stated in a vendor manual, specification or source code | A URL |
| `derived` | Calculated from documented values | The calculation |
| `synthetic` | Made up for the lab, within the documented rules | A note |
| `inferred` | Reasoned, with no direct source | A note |

The check works out every calculation again and fails if the stated result is wrong. A `derived` value must also equal its calculation. It cannot tell whether a source really says what the definition claims. A person has to read it.

## Topology checks

A matrix has to agree with itself, or no real server could print it:

- Both directions of a link read the same.
- Every device has a row and a column.
- Two devices that share a NUMA node with a third cannot read `SYS` to each other.

## Stack layers

| Layer | What it covers |
| --- | --- |
| L0 | Silicon and package: the GPU die |
| L1 | Node and hardware: what `nvidia-smi` reads |
| L2 | Fabric and networking: NVLink, PCIe and NICs |
| L3 | Cluster and orchestration: collectives such as All-Reduce |
| L4 | The workload: time per training step |

## Not generated yet

The Day 1 `nvidia-smi -q` dumps, the summary tables and `nvidia_smi_topo_nvlink_down.txt` are still written by hand.
