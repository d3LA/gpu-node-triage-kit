"""Classify power and thermal throttling from 1-minute GPU telemetry."""

from __future__ import annotations

from gpu_triage.models import (
    THROTTLE_RANK,
    ClassifiedSample,
    IncidentWindow,
    TelemetryRow,
    ThrottleClass,
    ThrottleReport,
)

DEFAULT_SLOWDOWN_TEMP_C = 85
DEFAULT_BASELINE_CLOCK_MHZ = 1980
CLOCK_DROP_RATIO = 0.95
POWER_HUG_RATIO = 0.95
POWER_DROP_RATIO = 0.85
HW_POWER_BRAKE_BIT = 0x80
HW_SLOWDOWN_BIT = 0x08
THERMAL_SLOWDOWN_MASK = 0x60
SW_POWER_CAP_BIT = 0x04
# inferred: the maintainer's floor judgment. NVIDIA does not publish a threshold.
HW_SLOWDOWN_DRAIN_READINGS = 3

# documented: nvml.h, group nvmlClocksEventReasons.
GPU_IDLE_BIT = 0x01
APPLICATIONS_CLOCKS_BIT = 0x02
# inferred: the maintainer's floor judgment. NVIDIA does not publish these limits.
SLOW_CLOCK_RATIO = 0.5
BUSY_LOAD_PCT = 50
SLOW_CLOCK_DRAIN_READINGS = 3
# inferred: the maintainer's rule. A GPU can look fine in one reading and slow down later.
HEALTHY_MIN_READINGS = 3

HW_POWER_BRAKE_STEPS = {
    "summary": (
        "HW_POWER_BRAKE is an emergency PSU/PDB/CPLD PWR_BRK# event "
        "that cuts the clocks in hardware. Do not treat this as a thermal RMA."
    ),
    "actions": [
        "Check PSU redundancy and that every PSU in the shelf is online.",
        "Inspect PDB rails and GPU board supply voltage for droop during the brake window.",
        "Pull BMC SEL for OCP, rail droop, and PWR_BRK# assertions around the incident timestamps.",
        "Capture `nvidia-smi -q -d PERFORMANCE,POWER` and the raw throttle bitmask before reseating PSUs.",
    ],
}

HW_SLOWDOWN_UNKNOWN_STEPS = {
    "summary": (
        "HW_SLOWDOWN_UNKNOWN means the hardware cut the clocks and no bit names the cause. "
        "A clean log does not rule out a short power spike."
    ),
    "actions": [
        "Pull the BMC SEL and power sensors and look for a power event at the incident timestamps.",
        "WATCH: keep the node in service and check whether the next readings clear.",
        "DRAIN: cold boot the drained node, then check the throttle state under load.",
        "If it returns, re-seat the GPU and check again. Change one thing at a time.",
        "If it still returns, swap in a known-good GPU. A fault that follows the GPU points to the "
        "GPU. A fault that stays with the slot points to the baseboard or power path.",
    ],
}

SLOW_CLOCK_UNKNOWN_STEPS = {
    "summary": (
        "SLOW_CLOCK_UNKNOWN means the clock is below half speed and no flag explains it. "
        "The GPU does not know why it is slow, or it is not telling you."
    ),
    "actions": [
        "Check whether someone locked the clock with `nvidia-smi -lgc`. A lock may not show a flag.",
        "Compare the other GPUs in the node. One slow GPU points to that GPU or its slot. "
        "All of them slow points to node power or settings.",
        "Pull the BMC SEL and power sensors and look for a power event at the incident timestamps.",
        "DRAIN: cold boot the drained node, then check the clock under load.",
        "If it returns, re-seat the GPU and check again. Change one thing at a time.",
        "If it still returns, swap in a known-good GPU and see whether the fault follows the GPU.",
    ],
}

THERMAL_SLOWDOWN_STEPS = {
    "summary": (
        "THERMAL_SLOWDOWN is a throttle state caused by cooling or airflow. Do not RMA the GPU "
        "until air-cooled or liquid-cooled checks fail."
    ),
    "air_cooled_h100_h200": [
        "Do not RMA the GPU for thermal slowdown alone.",
        "Check `ipmitool sdr type Fan` for failed or slow fans on this node.",
        "Verify intake airflow, blanking panels, and rack containment.",
        "Inspect TIM and heatsink seating on the affected H100/H200.",
    ],
    "liquid_cooled_gb200_gb300": [
        "Do not RMA the GPU for thermal slowdown alone.",
        "Check coolant inlet/outlet delta-T against the CDU baseline.",
        "Read cold-plate sensors for the affected GPU.",
        "Verify quick-disconnect seating and CDU flow on the loop.",
    ],
}

SW_POWER_CAP_STEPS = {
    "summary": (
        "SW_POWER_CAP is a throttle state from a software or rack power cap, not a GPU thermal failure."
    ),
    "actions": [
        "Check Fleet Power Manager and Redfish PowerLimit logs for a rack or job cap.",
        "Inspect the Slurm job power profile and any `nvidia-smi -pl` change on this node.",
        "Confirm PSU/PDB shelf policy and that the cap is intentional for this SKU.",
        "Compare the reduced power limit against peer nodes in the same rack.",
    ],
}

HEALTHY_STEPS = {
    "summary": "No active power or thermal throttling in this telemetry window.",
    "actions": ["Keep the node in service and retain this CSV as the healthy baseline."],
}


def _unknown_steps(samples: list[ClassifiedSample]) -> dict[str, object]:
    total = len(samples)
    missing = sum(sample.classification == ThrottleClass.UNKNOWN for sample in samples)
    reasons: list[str] = []
    actions: list[str] = []
    if missing:
        noun = "reading" if total == 1 else "readings"
        verb = "has" if missing == 1 else "have"
        reasons.append(f"{missing} of {total} {noun} {verb} no throttle value.")
        actions.append(
            "Capture again with `clocks_throttle_reasons.active`. Newer drivers also call it "
            "`clocks_event_reasons.active`. `nvidia-smi --help-query-gpu` lists the names."
        )
    if total < HEALTHY_MIN_READINGS:
        noun = "reading" if total == 1 else "readings"
        reasons.append(
            f"{total} {noun} in this file. HEALTHY needs at least {HEALTHY_MIN_READINGS}, "
            "because a GPU can look fine now and slow down minutes later."
        )
    actions.append(
        f"Take at least {HEALTHY_MIN_READINGS} readings, one per minute, while a job keeps the "
        "GPU busy."
    )
    actions.append("Do not keep this CSV as the healthy baseline.")
    return {"summary": " ".join(reasons), "actions": actions}


def hw_slowdown_action(readings: int) -> str:
    """Return "WATCH" or "DRAIN" for a run of HW_SLOWDOWN_UNKNOWN readings in a row."""
    if readings >= HW_SLOWDOWN_DRAIN_READINGS:
        return "DRAIN"
    return "WATCH"


def _is_busy(row: TelemetryRow) -> bool:
    return row.utilization_gpu_pct is not None and row.utilization_gpu_pct >= BUSY_LOAD_PCT


def slow_clock_action(samples: list[ClassifiedSample]) -> str:
    """Return "DRAIN" once enough busy readings in a row are slow, otherwise "WATCH"."""
    streak = 0
    for sample in samples:
        streak = streak + 1 if _is_busy(sample.row) else 0
        if streak >= SLOW_CLOCK_DRAIN_READINGS:
            return "DRAIN"
    return "WATCH"


def clock_slowdown_pct(min_clock_mhz: int, baseline_clock_mhz: int) -> float:
    if baseline_clock_mhz <= 0:
        return 0.0
    drop = (baseline_clock_mhz - min_clock_mhz) / baseline_clock_mhz * 100.0
    return round(max(0.0, drop), 2)


def _clock_dropped(row: TelemetryRow, baseline_clock_mhz: int) -> bool:
    return row.clocks_sm_mhz < CLOCK_DROP_RATIO * baseline_clock_mhz


def classify_sample(
    row: TelemetryRow,
    *,
    slowdown_temp_c: int = DEFAULT_SLOWDOWN_TEMP_C,
    baseline_clock_mhz: int = DEFAULT_BASELINE_CLOCK_MHZ,
    series_peak_power_limit_w: float | None = None,
) -> ClassifiedSample:
    reasons: list[str] = []
    # Without a throttle value the clock, heat and power checks below still run.
    mask = row.throttle_mask or 0
    classification = ThrottleClass.HEALTHY

    if mask & HW_POWER_BRAKE_BIT:
        classification = ThrottleClass.HW_POWER_BRAKE
        reasons.append(
            f"HW_Power_Brake asserted (mask 0x{mask:x}); emergency PWR_BRK# path"
        )
    elif mask & THERMAL_SLOWDOWN_MASK:
        classification = ThrottleClass.THERMAL_SLOWDOWN
        if mask & 0x20:
            reasons.append("SW_Thermal_Slowdown active")
        if mask & 0x40:
            reasons.append("HW_Thermal_Slowdown active")
        reasons.append(f"throttle reasons {row.clocks_throttle_reasons_active}")
    elif mask & HW_SLOWDOWN_BIT:
        classification = ThrottleClass.HW_SLOWDOWN_UNKNOWN
        reasons.append(
            f"HW_Slowdown active (mask 0x{mask:x}) and no bit names the cause"
        )
    elif (
        row.temperature_gpu_c >= slowdown_temp_c
        and _clock_dropped(row, baseline_clock_mhz)
        and row.power_limit_w > 0
        and row.power_draw_w < POWER_DROP_RATIO * row.power_limit_w
    ):
        classification = ThrottleClass.THERMAL_SLOWDOWN
        reasons.append(
            f"GPU temp {row.temperature_gpu_c:.0f} C >= slowdown temp {slowdown_temp_c} C"
        )
        reasons.append(
            f"SM clock {row.clocks_sm_mhz} MHz dropped from baseline {baseline_clock_mhz} MHz"
        )
        reasons.append(
            f"Power draw {row.power_draw_w:.1f} W is well below the "
            f"{row.power_limit_w:.1f} W limit"
        )
    elif mask & SW_POWER_CAP_BIT:
        classification = ThrottleClass.SW_POWER_CAP
        reasons.append(
            f"SW_Power_Cap asserted (mask 0x{mask:x}); software/rack power cap"
        )
    elif (
        row.temperature_gpu_c < slowdown_temp_c
        and row.power_limit_w > 0
        and row.power_draw_w >= POWER_HUG_RATIO * row.power_limit_w
        and _clock_dropped(row, baseline_clock_mhz)
        and (
            series_peak_power_limit_w is None
            or row.power_limit_w < series_peak_power_limit_w
        )
    ):
        classification = ThrottleClass.SW_POWER_CAP
        reasons.append(
            f"Cool GPU {row.temperature_gpu_c:.0f} C hugging "
            f"{row.power_draw_w:.1f} W / {row.power_limit_w:.1f} W "
            f"(>= {int(POWER_HUG_RATIO * 100)}% of a reduced power limit)"
        )
        reasons.append(
            f"SM clock {row.clocks_sm_mhz} MHz dropped from baseline {baseline_clock_mhz} MHz"
        )

    elif mask == 0 and row.clocks_sm_mhz < SLOW_CLOCK_RATIO * baseline_clock_mhz:
        flags = row.clocks_throttle_reasons_active or "not reported"
        slow = f"SM clock {row.clocks_sm_mhz} MHz is below half of {baseline_clock_mhz} MHz"
        if row.utilization_gpu_pct is None:
            classification = ThrottleClass.SLOW_CLOCK_UNKNOWN
            reasons.append(f"{slow} and no flag explains it (throttle reasons {flags})")
            reasons.append("No GPU load reading; capture again with utilization.gpu")
        elif _is_busy(row):
            classification = ThrottleClass.SLOW_CLOCK_UNKNOWN
            reasons.append(f"{slow} and no flag explains it (throttle reasons {flags})")
            reasons.append(f"GPU is busy, at or above {BUSY_LOAD_PCT}% load")

    if classification == ThrottleClass.HEALTHY and row.throttle_mask is None:
        classification = ThrottleClass.UNKNOWN
        reasons.append("No throttle value in this reading")
    elif classification == ThrottleClass.HEALTHY:
        reasons.append("No active power or thermal throttling")

    return ClassifiedSample(row=row, classification=classification, reasons=reasons)


def classify_samples(
    rows: list[TelemetryRow],
    *,
    slowdown_temp_c: int = DEFAULT_SLOWDOWN_TEMP_C,
    baseline_clock_mhz: int = DEFAULT_BASELINE_CLOCK_MHZ,
) -> list[ClassifiedSample]:
    peak_limit = max((row.power_limit_w for row in rows), default=None)
    return [
        classify_sample(
            row,
            slowdown_temp_c=slowdown_temp_c,
            baseline_clock_mhz=baseline_clock_mhz,
            series_peak_power_limit_w=peak_limit,
        )
        for row in rows
    ]


def group_incident_windows(
    samples: list[ClassifiedSample],
    *,
    baseline_clock_mhz: int = DEFAULT_BASELINE_CLOCK_MHZ,
) -> list[IncidentWindow]:
    windows: list[IncidentWindow] = []
    current: list[ClassifiedSample] = []

    def flush() -> None:
        if not current:
            return
        first = current[0]
        last = current[-1]
        peak_temp = max(sample.row.temperature_gpu_c for sample in current)
        min_clock = min(sample.row.clocks_sm_mhz for sample in current)
        reasons: list[str] = []
        for sample in current:
            for reason in sample.reasons:
                if reason not in reasons:
                    reasons.append(reason)
        duration = last.row.minute - first.row.minute + 1
        action = None
        if first.classification == ThrottleClass.HW_SLOWDOWN_UNKNOWN:
            action = hw_slowdown_action(duration)
        elif first.classification == ThrottleClass.SLOW_CLOCK_UNKNOWN:
            action = slow_clock_action(current)
        windows.append(
            IncidentWindow(
                classification=first.classification,
                start_minute=first.row.minute,
                end_minute=last.row.minute,
                start_timestamp=first.row.timestamp,
                end_timestamp=last.row.timestamp,
                duration_minutes=duration,
                peak_temp_c=peak_temp,
                min_sm_clock_mhz=min_clock,
                min_power_draw_w=min(sample.row.power_draw_w for sample in current),
                max_power_draw_w=max(sample.row.power_draw_w for sample in current),
                power_limit_w=current[-1].row.power_limit_w,
                straggler_slowdown_pct=clock_slowdown_pct(min_clock, baseline_clock_mhz),
                reasons=reasons,
                action=action,
            )
        )
        current.clear()

    previous_minute: int | None = None
    previous_class: ThrottleClass | None = None
    for sample in samples:
        if sample.classification in {ThrottleClass.HEALTHY, ThrottleClass.UNKNOWN}:
            flush()
            previous_minute = sample.row.minute
            previous_class = sample.classification
            continue
        contiguous = (
            current
            and previous_class == sample.classification
            and previous_minute is not None
            and sample.row.minute == previous_minute + 1
        )
        if current and not contiguous:
            flush()
        current.append(sample)
        previous_minute = sample.row.minute
        previous_class = sample.classification
    flush()
    return windows


def _triage_steps_for(windows: list[IncidentWindow]) -> dict[str, object]:
    present = {window.classification for window in windows}
    steps: dict[str, object] = {}
    if ThrottleClass.HW_POWER_BRAKE in present:
        steps[ThrottleClass.HW_POWER_BRAKE.value] = HW_POWER_BRAKE_STEPS
    if ThrottleClass.HW_SLOWDOWN_UNKNOWN in present:
        steps[ThrottleClass.HW_SLOWDOWN_UNKNOWN.value] = HW_SLOWDOWN_UNKNOWN_STEPS
    if ThrottleClass.SLOW_CLOCK_UNKNOWN in present:
        steps[ThrottleClass.SLOW_CLOCK_UNKNOWN.value] = SLOW_CLOCK_UNKNOWN_STEPS
    if ThrottleClass.THERMAL_SLOWDOWN in present:
        steps[ThrottleClass.THERMAL_SLOWDOWN.value] = THERMAL_SLOWDOWN_STEPS
    if ThrottleClass.SW_POWER_CAP in present:
        steps[ThrottleClass.SW_POWER_CAP.value] = SW_POWER_CAP_STEPS
    return steps


def build_throttle_report(
    rows: list[TelemetryRow],
    *,
    slowdown_temp_c: int = DEFAULT_SLOWDOWN_TEMP_C,
    baseline_clock_mhz: int = DEFAULT_BASELINE_CLOCK_MHZ,
) -> ThrottleReport:
    samples = classify_samples(
        rows,
        slowdown_temp_c=slowdown_temp_c,
        baseline_clock_mhz=baseline_clock_mhz,
    )
    windows = group_incident_windows(samples, baseline_clock_mhz=baseline_clock_mhz)
    counts = {item.value: 0 for item in ThrottleClass}
    worst = ThrottleClass.HEALTHY
    for sample in samples:
        counts[sample.classification.value] += 1
        if THROTTLE_RANK[sample.classification] > THROTTLE_RANK[worst]:
            worst = sample.classification

    peak_temp = max(row.temperature_gpu_c for row in rows)
    min_clock = min(row.clocks_sm_mhz for row in rows)
    if worst == ThrottleClass.HEALTHY and len(rows) < HEALTHY_MIN_READINGS:
        worst = ThrottleClass.UNKNOWN

    steps = _triage_steps_for(windows)
    if worst == ThrottleClass.HEALTHY:
        verdict = "HEALTHY"
        steps[worst.value] = HEALTHY_STEPS
    elif worst == ThrottleClass.UNKNOWN:
        verdict = "UNKNOWN"
        steps[worst.value] = _unknown_steps(samples)
    else:
        verdict = "INCIDENT"
    return ThrottleReport(
        verdict=verdict,
        sample_count=len(rows),
        peak_temp_c=peak_temp,
        min_sm_clock_mhz=min_clock,
        baseline_clock_mhz=baseline_clock_mhz,
        slowdown_temp_c=slowdown_temp_c,
        straggler_slowdown_pct=clock_slowdown_pct(min_clock, baseline_clock_mhz),
        worst_classification=worst,
        samples=samples,
        incident_windows=windows,
        triage_steps=steps,
        summary_counts=counts,
    )
