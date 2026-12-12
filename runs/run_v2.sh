#!/usr/bin/env bash
# Run version 2 of the estimated value gate (value_gate_est_v2) on one task list, end to end: runs/run_gate.sh with
# that policy, the graded runs copied to dev_runs_v2/<TAG> (default TAG value_gate_est_v2_<list name>).
#
#   DRY_RUN=1 bash runs/run_v2.sh        # print every command; reads no key and calls nothing
#   bash runs/run_v2.sh                  # runs/dev_smoke_v2.yaml (6 development task versions)
#
# Every setting of runs/run_gate.sh applies (LIST, TAG, SEEDS, CONTROLLER_REQUEST_BUDGET, VENV, ...).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
DEST_BASE=${DEST_BASE:-$REPO/dev_runs_v2} exec bash "$REPO/runs/run_gate.sh" value_gate_est_v2
