"""Human and JSON renderers for power/thermal throttle reports."""

from __future__ import annotations

import json
from typing import Any

from gpu_triage.models import THROTTLE_RANK, ThrottleClass, ThrottleReport

UNKNOWN_CAUSE_NAMES = {
    ThrottleClass.HW_SLOWDOWN_UNKNOWN: "hardware slowdown",
    ThrottleClass.SLOW_CLOCK_UNKNOWN: "slow clock",
}


def throttle_report_to_dict(report: ThrottleReport) -> dict[str, Any]:
    return {
        "verdict": report.verdict,
        "worst_classification": report.worst_classification.value,
        "sample_count": report.sample_count,
        "peak_temp_c": report.peak_temp_c,
        "min_sm_clock_mhz": report.min_sm_clock_mhz,
        "baseline_clock_mhz": report.baseline_clock_mhz,
        "slowdown_temp_c": report.slowdown_temp_c,
        "straggler_slowdown_pct": report.straggler_slowdown_pct,
        "summary_counts": report.summary_counts,
        "incident_windows": [
            {
                "classification": window.classification.value,
                "start_minute": window.start_minute,
                "end_minute": window.end_minute,
                "start_timestamp": window.start_timestamp,
                "end_timestamp": window.end_timestamp,
                "duration_minutes": window.duration_minutes,
                "peak_temp_c": window.peak_temp_c,
                "min_sm_clock_mhz": window.min_sm_clock_mhz,
                "min_power_draw_w": window.min_power_draw_w,
                "max_power_draw_w": window.max_power_draw_w,
                "power_limit_w": window.power_limit_w,
                "straggler_slowdown_pct": window.straggler_slowdown_pct,
                "reasons": window.reasons,
                "action": window.action,
            }
            for window in report.incident_windows
        ],
        "triage_steps": report.triage_steps,
        "samples": [
            {
                "minute": sample.row.minute,
                "timestamp": sample.row.timestamp,
                "classification": sample.classification.value,
                "temperature_gpu_c": sample.row.temperature_gpu_c,
                "temperature_mem_c": sample.row.temperature_mem_c,
                "power_draw_w": sample.row.power_draw_w,
                "power_limit_w": sample.row.power_limit_w,
                "clocks_sm_mhz": sample.row.clocks_sm_mhz,
                "utilization_gpu_pct": sample.row.utilization_gpu_pct,
                "clocks_throttle_reasons_active": sample.row.clocks_throttle_reasons_active,
                "throttle_mask": sample.row.throttle_mask,
                "reasons": sample.reasons,
            }
            for sample in report.samples
        ],
    }


def render_throttle_json(report: ThrottleReport) -> str:
    return json.dumps(throttle_report_to_dict(report), indent=2, sort_keys=False) + "\n"


def _append_steps(lines: list[str], title: str, steps: dict[str, Any]) -> None:
    lines.append(f"  {title}")
    summary = steps.get("summary")
    if summary:
        lines.append(f"    {summary}")
    if "air_cooled_h100_h200" in steps:
        lines.append("    Air-cooled H100/H200:")
        for item in steps["air_cooled_h100_h200"]:
            lines.append(f"      * {item}")
        lines.append("    Liquid-cooled GB200/GB300:")
        for item in steps["liquid_cooled_gb200_gb300"]:
            lines.append(f"      * {item}")
    for item in steps.get("actions", []):
        lines.append(f"      * {item}")


def render_throttle_human(report: ThrottleReport) -> str:
    lines: list[str] = []
    counts = report.summary_counts
    lines.append(
        f"THROTTLE  {report.verdict}  worst={report.worst_classification.value}  "
        f"samples={report.sample_count}"
    )
    lines.append(
        f"peak_temp={report.peak_temp_c:.0f} C  "
        f"min_sm_clock={report.min_sm_clock_mhz} MHz  "
        f"baseline_clock={report.baseline_clock_mhz} MHz  "
        f"slowdown_temp={report.slowdown_temp_c} C"
    )
    lines.append(
        f"straggler_slowdown={report.straggler_slowdown_pct:.2f}%  "
        f"HEALTHY={counts.get('HEALTHY', 0)}  "
        f"SW_POWER_CAP={counts.get('SW_POWER_CAP', 0)}  "
        f"THERMAL_SLOWDOWN={counts.get('THERMAL_SLOWDOWN', 0)}  "
        f"HW_POWER_BRAKE={counts.get('HW_POWER_BRAKE', 0)}  "
        f"HW_SLOWDOWN_UNKNOWN={counts.get('HW_SLOWDOWN_UNKNOWN', 0)}  "
        f"SLOW_CLOCK_UNKNOWN={counts.get('SLOW_CLOCK_UNKNOWN', 0)}"
        + (f"  UNKNOWN={counts['UNKNOWN']}" if counts.get("UNKNOWN") else "")
    )
    lines.append("")
    lines.append("INCIDENT WINDOWS")
    if not report.incident_windows:
        lines.append("  none")
    for window in report.incident_windows:
        lines.append(
            f"  min {window.start_minute}-{window.end_minute}  "
            f"{window.classification.value}  "
            f"peak={window.peak_temp_c:.0f} C  "
            f"min_clock={window.min_sm_clock_mhz} MHz  "
            f"slowdown={window.straggler_slowdown_pct:.2f}%"
            + (f"  action={window.action}" if window.action else "")
        )
        for reason in window.reasons:
            lines.append(f"    - {reason}")
    lines.append("")
    lines.append("TRIAGE")
    order = [
        ThrottleClass.HW_POWER_BRAKE.value,
        ThrottleClass.HW_SLOWDOWN_UNKNOWN.value,
        ThrottleClass.SLOW_CLOCK_UNKNOWN.value,
        ThrottleClass.THERMAL_SLOWDOWN.value,
        ThrottleClass.SW_POWER_CAP.value,
        ThrottleClass.UNKNOWN.value,
        ThrottleClass.HEALTHY.value,
    ]
    for key in order:
        steps = report.triage_steps.get(key)
        if isinstance(steps, dict):
            _append_steps(lines, key, steps)
    lines.append("")
    if report.worst_classification == ThrottleClass.HW_POWER_BRAKE:
        lines.append(
            "ACTION  treat this as a PSU/PDB/CPLD PWR_BRK# emergency; "
            "check redundancy, rails, and BMC SEL"
        )
    elif report.worst_classification in UNKNOWN_CAUSE_NAMES:
        drained = [w.classification for w in report.incident_windows if w.action == "DRAIN"]
        if drained:
            name = UNKNOWN_CAUSE_NAMES[max(drained, key=THROTTLE_RANK.__getitem__)]
            lines.append(f"ACTION  drain the node; the {name} persisted and its cause is unknown")
        else:
            lines.append(
                "ACTION  watch the node; take more readings to see whether the slowdown clears"
            )
    elif report.worst_classification == ThrottleClass.THERMAL_SLOWDOWN:
        lines.append(
            "ACTION  do not RMA the GPU; run the air-cooled or liquid-cooled checks above"
        )
    elif report.worst_classification == ThrottleClass.SW_POWER_CAP:
        lines.append(
            "ACTION  check Fleet Power Manager, Redfish PowerLimit, and the job power profile"
        )
    elif report.worst_classification == ThrottleClass.UNKNOWN:
        lines.append(
            "ACTION  take more readings. This file does not show if the GPU is healthy"
        )
    else:
        lines.append("ACTION  telemetry shows no power or thermal throttle incidents")
    lines.append("")
    return "\n".join(lines)
