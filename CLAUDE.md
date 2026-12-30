# gpu-node-triage-kit

Open-source triage toolkit for GPU nodes. Turns raw command output into a keep, watch or drain decision.

## Commands
- Install: `pip install -e ".[dev]"`
- Test: `pytest`

## Rules
- Python 3.10+. No runtime dependencies.
- Exit codes: 0 pass, 1 fault, 2 parse or usage error, 3 unknown.
- Missing or unreadable is never HEALTHY. It is UNKNOWN, and a confirmed fault still wins.
- Every number and causal claim carries a source or an evidence label: documented, derived, synthetic or inferred.
- Synthetic data must obey documented hardware behavior.
- An active slowdown flag is never reported as HEALTHY.
- Write a failing test before changing a classifier. Never weaken a test to make it pass.
- The maintainer writes classification rules and thresholds. Ask for them.
- Public information only. No employer systems, tools, procedures or data.

## Writing
- Plain and direct. Normal capitalization. No Oxford commas and no em-dashes.
- Say "throttle state" or "thermal throttling", never "clamp".
- Say which node is meant: compute node or NUMA node.
- Show the command with its output, in the exact format that tool prints.

## Pull requests
- One concern per PR. Run the tests first and report the result.
- Never merge. The maintainer merges.
