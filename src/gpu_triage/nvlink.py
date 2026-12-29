"""Judge NVLink state and error counters from one or two readings."""

from __future__ import annotations

from gpu_triage.errors import ParseError
from gpu_triage.models import Finding, NodeVerdict, NvlinkGpu, NvlinkReport
from gpu_triage.nvlink_parser import LINKS_PER_GPU
from gpu_triage.topology import NVLINK_REPAIR_STEPS

# documented: https://docs.nvidia.com/health-validation/reference/checks/nvlink
MIN_SPEED_GBPS = 26.562
# documented: DCGM fails a GPU on any new replay or recovery error, and on new CRC errors at
# this rate. It compares the start and the end of a time window.
# https://github.com/NVIDIA/DCGM/blob/master/modules/health/DcgmHealthWatch.cpp
CRC_ERRORS_PER_SECOND = 100

# The maintainer's rules: a second reading comes before a drain, the cause comes before a
# reset, and new errors decide.
SECOND_READING_STEPS = [
    "Take a second reading: `(nvidia-smi nvlink -s; nvidia-smi nvlink -e) > second.txt`",
    "Compare the two: `gpu-triage nvlink --node NODE first.txt second.txt --seconds SECONDS`",
]
# After two readings, the next one is compared with the latest, so that one has to stay.
THIRD_READING_STEPS = [
    "Take another reading: `(nvidia-smi nvlink -s; nvidia-smi nvlink -e) > third.txt`",
    "Compare the last two: `gpu-triage nvlink --node NODE second.txt third.txt --seconds SECONDS`",
]
CAME_BACK_STEPS = [
    "Save `nvidia-bug-report.sh` and `dmesg` now, while they still show why the link dropped.",
    "Keep watching that link. An active link only shows that it is up now.",
]
CRC_LOW_STEPS = [
    "Run a longer test under load and compare the counters again. Replace the part if they keep "
    "climbing.",
]
GPU_GONE_STEPS = [
    "Check that the second reading covers every GPU, then run `nvidia-smi -L` and `lspci -D`.",
]


def _names(links: list[int]) -> str:
    return f"Link{'s' if len(links) > 1 else ''} {', '.join(map(str, links))}"


def _plural(count: int, what: str) -> str:
    return f"{count} {what} error{'' if count == 1 else 's'}"


def _key(gpu: NvlinkGpu) -> str:
    return gpu.uuid or f"GPU {gpu.index}"


def _judge_links(
    gpu: NvlinkGpu, before: NvlinkGpu | None, next_reading: list[str]
) -> list[Finding]:
    found: list[Finding] = []

    def add(code: str, severity: str, links: list[int], text: str, steps: list[str]) -> None:
        if links:
            message = f"{_names(links)} {text}"
            found.append(Finding(code, severity, message, gpu.index, gpu.uuid, steps))

    down = [link for link, speed in gpu.links.items() if speed is None]
    down_before = [link for link, speed in before.links.items() if speed is None] if before else []
    both = [link for link in down if link in down_before]
    once = [link for link in down if link not in down_before]
    back = [link for link in down_before if gpu.links.get(link) is not None]
    slow = [link for link, speed in gpu.links.items() if speed and speed < MIN_SPEED_GBPS]
    unlisted = [link for link in range(LINKS_PER_GPU) if link not in gpu.links]

    add("NVLINK_INACTIVE", "FAIL", both, "inactive in both readings", NVLINK_REPAIR_STEPS)
    add("NVLINK_INACTIVE_ONCE", "WARN", once, "inactive in one reading", next_reading)
    add("NVLINK_CAME_BACK", "WARN", back, "inactive before and active now", CAME_BACK_STEPS)
    add("NVLINK_SLOW", "WARN", slow, f"below {MIN_SPEED_GBPS} GB/s", next_reading)
    add(
        "NVLINK_NOT_LISTED",
        "WARN",
        unlisted,
        f"not in the text, expected {LINKS_PER_GPU} links",
        ["Copy the whole output of `nvidia-smi nvlink -s` again."],
    )
    return found


def _judge_errors(
    gpu: NvlinkGpu, before: NvlinkGpu | None, seconds: float | None, next_reading: list[str]
) -> list[Finding]:
    total = sum(sum(counters.values()) for counters in gpu.errors.values())
    if not total:
        return []

    def finding(code: str, severity: str, message: str, steps: list[str]) -> Finding:
        return Finding(code, severity, message, gpu.index, gpu.uuid, steps)

    if before is None or not before.errors:
        message = (
            f"{total} NVLink errors counted, but the counters run until they are reset, so one "
            "reading cannot show when they happened"
        )
        return [finding("NVLINK_ERRORS_UNDATED", "WARN", message, next_reading)]

    new = {"replay": 0, "recovery": 0, "crc": 0}
    links: dict[str, list[int]] = {kind: [] for kind in new}
    for link, counters in gpu.errors.items():
        for kind, count in counters.items():
            old = before.errors.get(link, {}).get(kind, 0)
            # A lower count means the counters restarted, so everything counted since is new.
            added = count - old if count >= old else count
            if added:
                new[kind] += added
                links[kind].append(link)

    if not any(new.values()):
        message = f"{total} NVLink errors from before the first reading, none new"
        return [finding("NVLINK_OLD_ERRORS", "PASS", message, [])]

    found: list[Finding] = []
    serious = [kind for kind in ("replay", "recovery") if new[kind]]
    if serious:
        counts = " and ".join(_plural(new[kind], f"new {kind}") for kind in serious)
        where = _names(sorted({link for kind in serious for link in links[kind]}))
        message = f"{counts} on {where}"
        found.append(finding("NVLINK_NEW_ERRORS", "FAIL", message, NVLINK_REPAIR_STEPS))
    if new["crc"]:
        message = f"{_plural(new['crc'], 'new CRC')} on {_names(links['crc'])}"
        if seconds is None:
            message += "; pass --seconds to get the rate"
            found.append(finding("NVLINK_CRC_NO_RATE", "WARN", message, CRC_LOW_STEPS))
        else:
            rate = new["crc"] / seconds
            high = rate >= CRC_ERRORS_PER_SECOND
            message += f", {rate:.2g} per second" if rate < 1 else f", {rate:.0f} per second"
            message += f" (limit {CRC_ERRORS_PER_SECOND})"
            found.append(
                finding("NVLINK_CRC_HIGH", "FAIL", message, NVLINK_REPAIR_STEPS)
                if high
                else finding("NVLINK_CRC_LOW", "WARN", message, CRC_LOW_STEPS)
            )
    return found


def build_nvlink_report(
    node: str,
    first: list[NvlinkGpu],
    second: list[NvlinkGpu] | None = None,
    seconds: float | None = None,
) -> NvlinkReport:
    gpus = second or first
    before = {_key(gpu): gpu for gpu in first} if second else {}
    next_reading = THIRD_READING_STEPS if second else SECOND_READING_STEPS
    findings: list[Finding] = []
    if second:
        now = {_key(gpu) for gpu in second}
        if not now & set(before):
            raise ParseError("the two readings come from different GPUs")
        for key, gpu in before.items():
            if key not in now:
                message = "in the first reading and missing from the second"
                findings.append(
                    Finding("GPU_NOT_LISTED", "WARN", message, gpu.index, gpu.uuid, GPU_GONE_STEPS)
                )
    for gpu in gpus:
        old = before.get(_key(gpu))
        findings += _judge_links(gpu, old, next_reading)
        findings += _judge_errors(gpu, old, seconds, next_reading)

    severities = {finding.severity for finding in findings}
    verdict = next((v for v in (NodeVerdict.FAIL, NodeVerdict.WARN) if v.value in severities), None)
    failed = [finding for finding in findings if finding.severity == "FAIL"]
    drain_command = None
    if failed:
        reason = "; ".join(f"GPU{finding.gpu_index} {finding.code}" for finding in failed)
        reason = f"gpu-triage FAIL: {reason}"[:120]
        drain_command = f'scontrol update NodeName={node} State=drain Reason="{reason}"'

    # The worst findings decide what to do next. Lesser ones keep their own steps in the JSON.
    worst = [finding for finding in findings if verdict and finding.severity == verdict.value]
    return NvlinkReport(
        node=node,
        verdict=verdict or NodeVerdict.PASS,
        gpus=gpus,
        findings=findings,
        steps=list(dict.fromkeys(step for finding in worst for step in finding.steps)),
        readings=2 if second else 1,
        seconds=seconds,
        errors_read=all(gpu.errors for gpu in gpus),
        drain_command=drain_command,
    )
