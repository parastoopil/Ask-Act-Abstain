"""Start the gate harness's runner with this repository's policies registered.

Registers value_gate_est_v2 and value_gate_est_v3 (estimated_gate/), knowno_style (baselines/knowno_style.py) and
crc_threshold (baselines/crc_threshold.py) in the harness's policy registry, then runs the harness's
runs/run_controller.py in this same process. Takes the same arguments and environment as that runner
(CONTROLLER_POLICY names the policy; see runs/run_gate.sh, which calls it). With GATE_USAGE_LOG set, the token
counts of every gate-side model call are logged (runs/gate_usage.py).
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HARNESS = REPO / "third_party" / "gate_harness"
RUNNER = HARNESS / "runs" / "run_controller.py"
POLICIES = ("value_gate_est_v2", "value_gate_est_v3", "knowno_style", "crc_threshold")


def register_all() -> None:
    """Import the harness's runner set-up in its own order, then register this repository's policies."""
    sys.path.insert(0, str(RUNNER.parent))
    import run_inference_clean  # noqa: F401  (as run_controller.py does first: AgentAbstain on sys.path, built-ins off)

    for p in (str(HARNESS), str(REPO)):  # appended, as run_controller.py appends the harness
        if p not in sys.path:
            sys.path.append(p)
    from baselines.crc_threshold import register as register_crc
    from baselines.knowno_style import register as register_knowno
    from estimated_gate.value_gate_est_v2 import register as register_v2
    from estimated_gate.value_gate_est_v3 import register as register_v3

    register_v2()
    register_v3()
    register_knowno()
    register_crc()


if __name__ == "__main__":
    if not RUNNER.exists():
        sys.exit("the gate harness is not checked out: git submodule update --init --recursive")
    register_all()
    if os.environ.get("GATE_USAGE_LOG"):  # the API's token counts of every gate-side model call (runs/gate_usage.py)
        import gate_usage

        gate_usage.install(os.environ["GATE_USAGE_LOG"])
    sys.argv[0] = str(RUNNER)
    runpy.run_path(str(RUNNER), run_name="__main__")
