"""Load fault definitions and check that every value has evidence."""

from __future__ import annotations

import ast
import json
import operator
from pathlib import Path
from typing import Any, Iterator

LABELS = {"documented", "derived", "synthetic", "inferred"}
LAYERS = ("L0", "L1", "L2", "L3", "L4")
SCOPES = {"gpu", "baseboard", "compute node", "numa node", "rail", "fabric link"}
KINDS = {"telemetry", "topology"}
TELEMETRY_FIELDS = {
    "event_reasons",
    "temperature_gpu_c",
    "clocks_sm_mhz",
    "power_draw_w",
    "power_limit_w",
}

# documented: https://github.com/NVIDIA/go-nvml/blob/main/gen/nvml/nvml.h
EVENT_BITS = {
    "SW_POWER_CAP": 0x04,
    "HW_SLOWDOWN": 0x08,
    "SW_THERMAL_SLOWDOWN": 0x20,
    "HW_THERMAL_SLOWDOWN": 0x40,
    "HW_POWER_BRAKE_SLOWDOWN": 0x80,
}

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_library(root: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    """Return platforms and faults, each keyed by ID."""
    platforms = {p.stem: load(p) for p in sorted((root / "platforms").glob("*.json"))}
    faults = {p.stem: load(p) for p in sorted((root / "definitions").glob("*.json"))}
    return platforms, faults


def evaluate(expression: str) -> float:
    """Work out plain arithmetic. Anything other than numbers and + - * / is refused."""

    def visit(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](visit(node.left), visit(node.right))
        raise ValueError(f"not plain arithmetic: {expression!r}")

    return visit(ast.parse(expression.strip(), mode="eval"))


def calculation_result(calculation: str) -> float:
    """Return the stated result of 'a * b = c'."""
    return evaluate(calculation.rpartition("=")[2])


def _calculation_error(calculation: str) -> str | None:
    left, equals, right = calculation.rpartition("=")
    if not equals:
        return f"calculation needs the form 'a * b = c': {calculation!r}"
    decimals = len(right.strip().partition(".")[2])
    try:
        actual, stated = evaluate(left), evaluate(right)
    except (SyntaxError, ValueError, ZeroDivisionError) as exc:
        return f"calculation cannot be read: {exc}"
    if abs(actual - stated) > 0.5 * 10**-decimals + 1e-9:
        return f"calculation is wrong: {left.strip()} is {actual:.4g}, not {right.strip()}"
    return None


def evidence_errors(where: str, evidence: Any) -> Iterator[str]:
    if not isinstance(evidence, dict) or evidence.get("label") not in LABELS:
        yield f"{where}: needs an evidence label, one of {', '.join(sorted(LABELS))}"
        return
    label = evidence["label"]
    sources = evidence.get("sources", [])
    if label == "documented" and not sources:
        yield f"{where}: documented needs a source URL"
    if any(not str(url).startswith("https://") for url in sources):
        yield f"{where}: every source must be an https URL"
    if label == "derived" and not evidence.get("calculation"):
        yield f"{where}: derived needs a calculation"
    if label in {"synthetic", "inferred"} and not evidence.get("note"):
        yield f"{where}: {label} needs a note that says why"
    if evidence.get("calculation"):
        error = _calculation_error(evidence["calculation"])
        if error:
            yield f"{where}: {error}"


def _derived_value_error(where: str, value: Any, evidence: Any) -> Iterator[str]:
    """A derived number has to be the result of the calculation shown next to it."""
    if not isinstance(evidence, dict) or evidence.get("label") != "derived":
        return
    calculation = evidence.get("calculation")
    if not calculation or _calculation_error(calculation):
        return
    result = calculation_result(calculation)
    if value != result:
        yield f"{where}: is {value}, but its calculation gives {result:g}"


def platform_errors(platform: dict[str, Any]) -> Iterator[str]:
    for name, fact in platform["facts"].items():
        where = f"{platform['id']}.{name}"
        yield from evidence_errors(where, fact.get("evidence"))
        yield from _derived_value_error(where, fact.get("value"), fact.get("evidence"))
    yield from evidence_errors(
        f"{platform['id']}.healthy_samples", platform["healthy_samples"].get("evidence")
    )


def fault_errors(fault: dict[str, Any], platforms: dict[str, dict]) -> Iterator[str]:
    """Check the shape of one fault. Hardware rules live in rules.py."""
    name = fault.get("id", "?")
    required = {"id", "title", "platform", "kind", "origin", "signals", "layers", "expected"}
    missing = required - set(fault)
    if missing:
        yield f"{name}: missing {', '.join(sorted(missing))}"
        return
    if fault["platform"] not in platforms:
        yield f"{name}: unknown platform {fault['platform']!r}"
    if fault["kind"] not in KINDS:
        yield f"{name}: unknown kind {fault['kind']!r}"
    if fault["origin"].get("scope") not in SCOPES:
        yield f"{name}: origin scope must be one of {', '.join(sorted(SCOPES))}"
    yield from evidence_errors(f"{name}.origin", fault["origin"].get("evidence"))

    fields = [signal.get("field") for signal in fault["signals"]]
    expected = TELEMETRY_FIELDS if fault["kind"] == "telemetry" else {"topology_link"}
    if set(fields) != expected or len(fields) != len(set(fields)):
        yield f"{name}: signals must be exactly {', '.join(sorted(expected))}"
    if fault["kind"] == "telemetry" and not isinstance(fault.get("samples"), int):
        yield f"{name}: telemetry needs a whole number of samples"
    for signal in fault["signals"]:
        if signal.get("field") == "event_reasons":
            for reason in set(signal.get("value", [])) - set(EVENT_BITS):
                yield f"{name}: unknown event reason {reason!r}"
        where = f"{name}.{signal.get('field')}"
        if not signal.get("shown_by"):
            yield f"{where}: name the command that shows it"
        yield from evidence_errors(where, signal.get("evidence"))
        yield from _derived_value_error(where, signal.get("value"), signal.get("evidence"))

    if "step_sync_ms" in fault:
        yield from evidence_errors(f"{name}.step_sync_ms", fault["step_sync_ms"].get("evidence"))

    if tuple(fault["layers"]) != LAYERS:
        yield f"{name}: layers must be {', '.join(LAYERS)}"
    for layer, body in fault["layers"].items():
        if not body.get("effect"):
            yield f"{name}.{layer}: needs an effect"
        yield from evidence_errors(f"{name}.{layer}", body.get("evidence"))

    for key in ("command", "verdict", "next_action"):
        if not fault["expected"].get(key):
            yield f"{name}: expected needs {key}"
