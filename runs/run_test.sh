#!/usr/bin/env bash
# Run the four policies of this repository on a task list through the gate harness (third_party/gate_harness,
# pinned at test-freeze), then copy the graded runs into four_way_results/.
#
#   DRY_RUN=1 bash runs/run_test.sh                  # print the plan only: needs no key and calls no model
#   cp runs/final_test_focus.yaml runs/final_test_focus_r4.yaml
#   LIST=runs/final_test_focus_r4.yaml bash runs/run_test.sh               # a fourth run of all four policies
#   LIST=runs/final_test_focus_r4.yaml bash runs/run_test.sh value_gate_est # one policy
#
# Policies (default: all four): plain (the harness in shadow mode: the gate scores and logs, every call runs),
# value_gate_est (the estimated value gate), act_gate (threshold baseline), always_ask (always-ask baseline).
# Result folders are named test_<policy>_<list name>. A folder that already exists in four_way_results/ is never
# overwritten, so a new run needs a task list under a new name; a list named final_test_focus_r<k>.yaml is picked
# up by analysis/results_table.py as run k.
#
# A real run is paid: it calls the agent, the risk scorer, the gate's estimate call and the simulated user
# (Claude Sonnet 4.6) and the judge (Claude Opus 4.6). It needs the Claude Code CLI on PATH, the harness's Python
# requirements, and a key in third_party/gate_harness/third_party/agentabstain/.env (ANTHROPIC_API_KEY=... or, for
# AWS Bedrock, AWS_BEARER_TOKEN_BEDROCK=...). Tasks run one at a time; an interrupted run resumes.
#
# Environment: LIST (default runs/final_test_focus.yaml), SEEDS (default 1), DRY_RUN=1, and anything the harness's
# runs/run_four_way.sh reads (VENV, AAA_SIM_MODEL, CONTROLLER_SCORER_SAMPLES, ...).
#
# value_gate_est_v2 (version 2 of the estimated value gate, not run yet) can be named here for a dry run only: the
# harness's run_four_way.sh picks its runner in a fixed line and cannot start it. runs/run_v2.sh runs version 2 end
# to end with the harness's own programs and keeps its runs out of four_way_results/.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
HARNESS=$REPO/third_party/gate_harness
LIST=${LIST:-runs/final_test_focus.yaml}
case "$LIST" in /*) ;; *) LIST=$REPO/$LIST ;; esac
SEEDS=${SEEDS:-1}
DRY=0
if [ -n "${DRY_RUN:-}" ] && [ "${DRY_RUN}" != 0 ]; then DRY=1; fi
POLICIES=("$@")
[ ${#POLICIES[@]} -gt 0 ] || POLICIES=(plain value_gate_est act_gate always_ask)

[ -f "$HARNESS/runs/run_test.sh" ] || {
  echo "The gate harness is missing: run 'git submodule update --init --recursive' first." >&2; exit 1; }
[ -f "$LIST" ] || { echo "No task list $LIST" >&2; exit 1; }
for p in "${POLICIES[@]}"; do
  case "$p" in plain|value_gate_est|act_gate|always_ask) ;;
    value_gate_est_v2)
      if [ "$DRY" != 1 ]; then
        echo "value_gate_est_v2 can only be planned here (DRY_RUN=1): the harness's runs/run_four_way.sh starts its" \
             "own runner, which does not know version 2. Use runs/run_v2.sh." >&2
        exit 1
      fi
      echo "note: value_gate_est_v2 is planned only here; runs/run_v2.sh runs it." ;;
    *) echo "Unknown policy '$p' (plain, value_gate_est, act_gate, always_ask, or value_gate_est_v2 for a dry run)." >&2
       exit 1 ;; esac
done

name=$(basename "$LIST" .yaml)
saved=()
for p in "${POLICIES[@]}"; do
  [ -e "$REPO/four_way_results/test_${p}_${name}" ] && saved+=("test_${p}_${name}")
done
if [ ${#saved[@]} -gt 0 ]; then
  msg="Already in four_way_results/: ${saved[*]}. Saved runs are never overwritten; copy the task list to a new name."
  if [ "$DRY" = 1 ]; then echo "note: $msg"; else echo "$msg" >&2; exit 1; fi
fi

# The harness's script uses paths relative to its own root.
(cd "$HARNESS" && LIST="$LIST" SEEDS="$SEEDS" DRY_RUN="$DRY" bash runs/run_test.sh "${POLICIES[@]}")

for p in "${POLICIES[@]}"; do
  tag=test_${p}_${name}
  for s in $(seq 1 "$SEEDS"); do
    runs=$HARNESS/third_party/agentabstain/results_four_way/$tag/s$s/claudesdk
    table=$HARNESS/analysis/output_four_way/$tag/s$s/run_outcomes.csv
    dest=$REPO/four_way_results/$tag/s$s
    if [ "$DRY" = 1 ]; then
      echo "would copy ${runs#"$REPO"/} and ${table#"$REPO"/} to ${dest#"$REPO"/}"
      continue
    fi
    [ -f "$table" ] || { echo "$tag s$s was not scored: see the messages above." >&2; exit 1; }
    mkdir -p "$dest"
    rsync -a --exclude batch_runs "$runs/" "$dest/claudesdk/"
    cp "$table" "$dest/run_outcomes.csv"
    echo "copied $tag s$s to ${dest#"$REPO"/}"
  done
done
[ "$DRY" = 1 ] || echo "Rebuild the tables with: python analysis/results_table.py --write"
