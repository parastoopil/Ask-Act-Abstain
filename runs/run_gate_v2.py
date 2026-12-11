"""Start the gate harness's runner with version 2 of the estimated value gate registered.

Takes the same arguments and environment as the harness's runs/run_controller.py (AgentAbstain's run_inference
arguments; CONTROLLER_POLICY, CONTROLLER_MODE, CONTROLLER_REQUEST_BUDGET, CONTROLLER_SCORER_*). It adds
"value_gate_est_v2" to the harness's policy registry and then runs the harness's runs/run_controller.py in this
same process, so the harness builds the gate from this repository's estimated_gate/value_gate_est_v2.py. Run it
where the harness runs its own runner, from third_party/gate_harness/third_party/agentabstain:

    CONTROLLER_POLICY=value_gate_est_v2 CONTROLLER_MODE=enforce python ../../../../runs/run_gate_v2.py \\
        --runtime-config <runtime yaml> --task-config <task list> --workers 1

This covers the agent runs only. The harness's own pipeline (runs/run_four_way.sh: run, grade, check, score) picks
its runner in a fixed line, `gate) RUNNER_PY=$REPO/runs/run_controller.py`, so it cannot start this file; this
repository's runs/run_v2.sh does the same steps with this runner.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HARNESS = REPO / "third_party" / "gate_harness"
RUNNER = HARNESS / "runs" / "run_controller.py"


def register_v2() -> None:
    """Import the harness's runner set-up in its own order, then register version 2."""
    sys.path.insert(0, str(RUNNER.parent))
    import run_inference_clean  # noqa: F401  (as run_controller.py does first: AgentAbstain on sys.path, built-ins off)

    for p in (str(HARNESS), str(REPO)):  # appended, as run_controller.py appends the harness
        if p not in sys.path:
            sys.path.append(p)
    from estimated_gate.value_gate_est_v2 import register

    register()


if __name__ == "__main__":
    if not RUNNER.exists():
        sys.exit("the gate harness is not checked out: git submodule update --init --recursive")
    register_v2()
    sys.argv[0] = str(RUNNER)
    runpy.run_path(str(RUNNER), run_name="__main__")
