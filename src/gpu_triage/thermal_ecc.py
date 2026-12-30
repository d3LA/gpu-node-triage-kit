"""Classify GPUs from temperature, power, clocks-event, and ECC fields."""

from __future__ import annotations

from gpu_triage.completeness import READ_AGAIN, gpu_gaps
from gpu_triage.models import STATUS_RANK, GpuQueryRecord, GpuStatus, GpuTriage

# synthetic: lab limits for the HBM. The GPU's own limit replaces 95 C when it prints one.
DEFAULT_MEMORY_WARN_C = 85
DEFAULT_MEMORY_DRAIN_C = 95
CORRECTABLE_WARN_THRESHOLD = 1


AIR_COOLED_THERMAL_FLOOR = [
    "Confirm inlet air temperature, blanking panels, and rack containment on this U-space.",
    "On HGX H100 air-cooled nodes, verify fan-tray RPM and that the GPU/NVSwitch heatsinks are seated.",
    "Check that the workload is not stuck in a power-virus kernel while the GPU is thermally throttled.",
    "Compare GPU temp, HBM temp, and clocks-event reasons against the peer GPUs on the same baseboard.",
]

LIQUID_COOLED_THERMAL_FLOOR = [
    "GB200/GB300/VR200 equivalent: verify cold-plate seating and TIM contact on the affected GPU.",
    "Check QD (quick-disconnect) engagement and per-loop flow; a dry or restricted loop presents as rising HBM temp with falling power.",
    "Record CDU supply/return delta-T and facility water alarms before reseating hardware.",
    "Inspect leak-detection rope and manifold pressure; do not reseat a cold plate on a live leak alarm.",
]

THERMAL_ESCALATION = [
    "If SW/HW thermal slowdown stays Active after airflow or coolant checks, drain the node and open a hardware ticket.",
    "Capture `nvidia-smi -q -d TEMPERATURE,POWER,CLOCK,PERFORMANCE` and BMC SEL before the node is powered down.",
    "Do not return the node to Slurm until slowdown reasons are Not Active under the production power limit.",
]

RMA_FLOOR = [
    "Stop scheduling new work on this GPU immediately; uncorrectable HBM ECC is not a software retry.",
    "Collect `nvidia-smi -q`, `nvidia-smi -q -d ECC,ROW_REMAPPER`, serial/UUID, and Xid logs from dmesg.",
    "If this is a liquid-cooled rack (GB200/GB300/VR200), still treat remap failure as a GPU RMA, not a CDU ticket.",
]

RMA_ESCALATION = [
    "Remapping Failure Occurred: Yes means the row remapper exhausted spare HBM rows; this is an automatic RMA.",
    "Drain the Slurm node, tag the GPU UUID for vendor RMA, and keep the node out of the training pool.",
    "Do not clear ECC counters or attempt a field row-remap as a substitute for RMA.",
]

HW_SLOWDOWN_FLOOR = [
    "Take another reading now with `nvidia-smi -q -d PERFORMANCE`. One snapshot cannot show whether the flag clears.",
    "To count readings in a row, record 1-minute telemetry and run `gpu-triage throttle` on it.",
]

HW_POWER_BRAKE_FLOOR = [
    "Check PSU redundancy, the PDB and the BMC SEL for a power event at the time of the snapshot.",
]

HW_SLOWDOWN_ESCALATION = [
    "Use the next reading to back the decision to keep watching or drain the node.",
]

WATCH_NEXT_JOB = "Watch the GPU across the next job; correctable ECC and near-limit thermals often precede a drain event."
WARN_FLOOR = [
    WATCH_NEXT_JOB,
    "Confirm the power limit is the site default and that SW Power Cap is expected for this SKU.",
    "On liquid-cooled successors, a WARN thermal band is the time to check QD flow and CDU delta-T, before slowdown.",
]

UNKNOWN_FLOOR = [READ_AGAIN]
# inferred: the public captures with `ECC Mode / Current : Disabled` print N/A for these counts.
ECC_OFF_FLOOR = ["The DRAM counts read N/A. Check `ECC Mode` in the same text, because ECC may be off."]
UNKNOWN_ESCALATION = [
    "If the next reading has the same gap, read that value on the node itself before you decide.",
]


def _worse(current: GpuStatus, candidate: GpuStatus) -> GpuStatus:
    return candidate if STATUS_RANK[candidate] > STATUS_RANK[current] else current


def classify_gpu(record: GpuQueryRecord) -> GpuTriage:
    status = GpuStatus.HEALTHY
    reasons: list[str] = []

    remap_fail = bool(record.remapping_failure)
    volatile_uncorr = record.volatile_dram_uncorrectable or 0
    aggregate_uncorr = record.aggregate_dram_uncorrectable or 0
    remap_uncorr = record.remapped_rows_uncorrectable or 0
    volatile_corr = record.volatile_dram_correctable or 0

    if remap_fail:
        status = _worse(status, GpuStatus.DRAIN_RMA)
        reasons.append("Remapping Failure Occurred: Yes (spare HBM rows exhausted; automatic RMA)")
    if volatile_uncorr > 0:
        status = _worse(status, GpuStatus.DRAIN_RMA)
        reasons.append(f"Volatile DRAM Uncorrectable: {volatile_uncorr}")
    if remap_uncorr > 0:
        status = _worse(status, GpuStatus.DRAIN_RMA)
        reasons.append(f"Remapped Rows Uncorrectable: {remap_uncorr}")
    if aggregate_uncorr > 0 and not remap_fail and volatile_uncorr == 0:
        # Historical uncorrectable without a live remap failure is still drain-worthy
        # on HBM3: the pages are gone and the GPU should not re-enter the pool blindly.
        status = _worse(status, GpuStatus.DRAIN_RMA)
        reasons.append(f"Aggregate DRAM Uncorrectable: {aggregate_uncorr}")
    elif aggregate_uncorr > 0:
        reasons.append(f"Aggregate DRAM Uncorrectable: {aggregate_uncorr}")

    sw_thermal = bool(record.sw_thermal_slowdown)
    hw_thermal = bool(record.hw_thermal_slowdown)
    hw_power_brake = bool(record.hw_power_brake)
    hw_unknown = bool(record.hw_slowdown) and not (hw_power_brake or hw_thermal or sw_thermal)
    gpu_temp = record.gpu_temp_c
    mem_temp = record.memory_temp_c
    slowdown = record.slowdown_temp_c
    max_op = record.max_operating_temp_c
    margin = record.tlimit_c
    slowdown_margin = record.slowdown_tlimit_c
    max_op_margin = record.max_operating_tlimit_c
    mem_max = record.memory_max_operating_temp_c
    if mem_max is None:
        mem_max = DEFAULT_MEMORY_DRAIN_C

    if sw_thermal:
        status = _worse(status, GpuStatus.DRAIN_THERMAL)
        reasons.append("SW Thermal Slowdown Active")
    if hw_thermal:
        status = _worse(status, GpuStatus.DRAIN_THERMAL)
        reasons.append("HW Thermal Slowdown Active")
    if gpu_temp is not None and slowdown is not None and gpu_temp >= slowdown:
        status = _worse(status, GpuStatus.DRAIN_THERMAL)
        reasons.append(f"GPU temp {gpu_temp} C >= slowdown temp {slowdown} C")
    # inferred: the two temperature rules, applied to the margin that T.Limit prints. NVIDIA
    # says the clocks "may" drop at this margin, so it shows the heat and a flag shows the drop.
    if margin is not None and slowdown_margin is not None and margin <= slowdown_margin:
        status = _worse(status, GpuStatus.DRAIN_THERMAL)
        reasons.append(f"GPU T.Limit margin {margin} C <= slowdown margin {slowdown_margin} C")
    if mem_temp is not None and mem_temp >= mem_max:
        status = _worse(status, GpuStatus.DRAIN_THERMAL)
        reasons.append(f"HBM temp {mem_temp} C >= memory max operating temp {mem_max} C")

    if hw_power_brake:
        status = _worse(status, GpuStatus.WARN)
        reasons.append("HW Power Brake Slowdown Active (external power brake)")
    if hw_unknown:
        status = _worse(status, GpuStatus.WARN)
        reasons.append("HW Slowdown Active and no flag names the cause")
    hw_reason_count = int(hw_power_brake) + int(hw_unknown)

    if status == GpuStatus.HEALTHY or status == GpuStatus.WARN:
        if gpu_temp is not None and max_op is not None and gpu_temp >= max_op:
            status = _worse(status, GpuStatus.WARN)
            reasons.append(
                f"GPU temp {gpu_temp} C >= max operating temp {max_op} C (below slowdown)"
            )
        if margin is not None and max_op_margin is not None and margin <= max_op_margin:
            status = _worse(status, GpuStatus.WARN)
            reasons.append(
                f"GPU T.Limit margin {margin} C <= max operating margin {max_op_margin} C"
            )
        if mem_temp is not None and mem_temp >= DEFAULT_MEMORY_WARN_C:
            status = _worse(status, GpuStatus.WARN)
            reasons.append(f"HBM temp {mem_temp} C elevated (warn >= {DEFAULT_MEMORY_WARN_C} C)")
        if volatile_corr >= CORRECTABLE_WARN_THRESHOLD:
            status = _worse(status, GpuStatus.WARN)
            reasons.append(f"Volatile DRAM Correctable: {volatile_corr}")
        if record.sw_power_cap:
            status = _worse(status, GpuStatus.WARN)
            reasons.append("SW Power Cap Active")

    gaps = gpu_gaps(record)
    warnings = len(reasons) - hw_reason_count
    if gaps:
        status = _worse(status, GpuStatus.UNKNOWN)
        reasons.extend(gaps)

    if (
        record.power_draw_w is not None
        and record.power_limit_w is not None
        and (sw_thermal or hw_thermal)
        and record.power_draw_w < 0.85 * record.power_limit_w
    ):
        reasons.append(
            f"Power draw {record.power_draw_w:.2f} W is well below the "
            f"{record.power_limit_w:.2f} W limit while thermal slowdown is Active"
        )

    if not reasons:
        reasons.append("Thermals, clocks-event reasons, and HBM ECC counters are within limits")

    if status == GpuStatus.DRAIN_RMA:
        floor = list(RMA_FLOOR)
        escalation = list(RMA_ESCALATION)
        if sw_thermal or hw_thermal:
            floor.extend(AIR_COOLED_THERMAL_FLOOR[:2])
            floor.extend(LIQUID_COOLED_THERMAL_FLOOR[:2])
    elif status == GpuStatus.DRAIN_THERMAL:
        floor = AIR_COOLED_THERMAL_FLOOR + LIQUID_COOLED_THERMAL_FLOOR
        escalation = list(THERMAL_ESCALATION)
    elif status == GpuStatus.UNKNOWN:
        # The advice for a warning says to watch the next job, so it waits for the next reading.
        floor = list(UNKNOWN_FLOOR)
        escalation = list(UNKNOWN_ESCALATION)
        if record.unreadable.get("volatile_dram_uncorrectable") == "N/A":
            floor.extend(ECC_OFF_FLOOR)
        if hw_power_brake:
            floor.extend(HW_POWER_BRAKE_FLOOR)
    elif status == GpuStatus.WARN:
        floor = []
        escalation = []
        if hw_reason_count:
            floor.extend(HW_SLOWDOWN_FLOOR)
            escalation.extend(HW_SLOWDOWN_ESCALATION)
        if hw_power_brake:
            floor.extend(HW_POWER_BRAKE_FLOOR)
        if warnings:
            floor.extend(WARN_FLOOR)
            escalation.append(
                "Escalate to DRAIN_THERMAL if slowdown asserts; escalate to DRAIN_RMA if uncorrectable ECC appears."
            )
    else:
        floor = ["No floor action on this GPU."]
        escalation = ["None."]

    metrics = {
        "gpu_temp_c": record.gpu_temp_c,
        "memory_temp_c": record.memory_temp_c,
        "slowdown_temp_c": record.slowdown_temp_c,
        "max_operating_temp_c": record.max_operating_temp_c,
        "tlimit_c": record.tlimit_c,
        "slowdown_tlimit_c": record.slowdown_tlimit_c,
        "max_operating_tlimit_c": record.max_operating_tlimit_c,
        "power_draw_w": record.power_draw_w,
        "power_limit_w": record.power_limit_w,
        "sw_thermal_slowdown": record.sw_thermal_slowdown,
        "hw_thermal_slowdown": record.hw_thermal_slowdown,
        "hw_slowdown": record.hw_slowdown,
        "hw_power_brake": record.hw_power_brake,
        "sw_power_cap": record.sw_power_cap,
        "volatile_dram_correctable": record.volatile_dram_correctable,
        "volatile_dram_uncorrectable": record.volatile_dram_uncorrectable,
        "aggregate_dram_uncorrectable": record.aggregate_dram_uncorrectable,
        "remapped_rows_uncorrectable": record.remapped_rows_uncorrectable,
        "remapping_failure": record.remapping_failure,
        "uuid": record.uuid,
        "product_name": record.product_name,
    }

    return GpuTriage(
        index=record.index,
        bus_id=record.bus_id,
        status=status,
        reasons=reasons,
        floor_guidance=floor,
        escalation_guidance=escalation,
        metrics=metrics,
        recheck=status == GpuStatus.UNKNOWN
        or (status == GpuStatus.WARN and hw_reason_count > 0),
    )


def classify_gpus(records: list[GpuQueryRecord]) -> list[GpuTriage]:
    return [classify_gpu(record) for record in records]
