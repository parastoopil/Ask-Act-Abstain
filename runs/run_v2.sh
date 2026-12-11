#!/usr/bin/env bash
# Run version 2 of the estimated value gate (value_gate_est_v2) on one task list, end to end, without changing the
# gate harness: the same harness and benchmark programs, in the same order and with the same settings, as the
# harness's runs/run_test.sh and runs/run_four_way.sh use for a gate run. The only difference is the runner:
# runs/run_gate_v2.py, which registers version 2 and then hands over to the harness's runs/run_controller.py.
#
#   DRY_RUN=1 bash runs/run_v2.sh                         # print every command; needs no key and calls nothing
#   bash runs/run_v2.sh                                   # runs/dev_smoke_v2.yaml (6 development task versions)
#   LIST=runs/<list>.yaml TAG=<name> SEEDS=2 bash runs/run_v2.sh
#
# For each seed k, in order:
#   1. runtime config: the harness's runtime config for the provider, with results_root
#      results_four_way/<TAG>/s<k>/claudesdk (inside third_party/gate_harness/third_party/agentabstain);
#   2. up to 4 attempts of: the harness's runs/fix_failed.py <TAG> (clears runs that died on a rate limit), the
#      agent runs (runs/run_gate_v2.py, one task at a time), grading (python -m eval.runner with the Opus 4.6
#      judge of the provider), and the harness's runs/check_runs.py (stops before scoring if a run crashed, the
#      simulated user failed or the judge did not grade);
#   3. scoring with the harness's frozen analysis/cost_scoring.py into dev_runs_v2/<TAG>/s<k>/ (run_outcomes.csv);
#   4. a copy of the graded runs (without batch logs) to dev_runs_v2/<TAG>/s<k>/claudesdk.
# Version 2's runs never go to four_way_results/ (the saved runs of version 1); dev_runs_v2/ ignores itself in git.
#
# A real run is paid: the agent, the risk scorer, the gate's estimate call and the simulated user are Claude
# Sonnet 4.6, the judge Claude Opus 4.6. It needs the Claude Code CLI on PATH, the harness's Python requirements
# (VENV=<venv> to activate one), and a key in third_party/gate_harness/third_party/agentabstain/.env
# (ANTHROPIC_API_KEY=... or, for AWS Bedrock, AWS_BEARER_TOKEN_BEDROCK=...). An interrupted run resumes.
#
# Environment: LIST (default runs/dev_smoke_v2.yaml), TAG (default value_gate_est_v2_<list name>), SEEDS (default 1),
# CONTROLLER_REQUEST_BUDGET (default 2), ASK_COST (default 1.0), CONTROLLER_SCORER_SAMPLES (harness default 3),
# AAA_SIM_MODEL (default: the agent's model, unless the .env sets one), VENV, DRY_RUN=1.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
H=$REPO/third_party/gate_harness
AA=$H/third_party/agentabstain
LIST=${LIST:-runs/dev_smoke_v2.yaml}
case "$LIST" in /*) ;; *) LIST=$REPO/$LIST ;; esac
NAME=$(basename "$LIST" .yaml)
TAG=${TAG:-value_gate_est_v2_${NAME}}
SEEDS=${SEEDS:-1}
ASK_COST=${ASK_COST:-1.0}
RESULTS_BASE=results_four_way
DEST_BASE=$REPO/dev_runs_v2
DRY=0
if [ -n "${DRY_RUN:-}" ] && [ "${DRY_RUN}" != 0 ]; then DRY=1; fi

[ -f "$H/runs/run_controller.py" ] || {
  echo "The gate harness is missing: run 'git submodule update --init --recursive' first." >&2; exit 1; }
[ -f "$LIST" ] || { echo "No task list $LIST" >&2; exit 1; }
if [ -e "$REPO/four_way_results/$TAG" ]; then
  echo "four_way_results/$TAG holds saved runs of version 1; choose another TAG." >&2; exit 1
fi

run() {
  if [ "$DRY" = 1 ]; then printf '+'; printf ' %q' "$@"; printf '\n'; else "$@"; fi
}
has_key() { [ -f "$AA/.env" ] && grep -Eq "^$1=.+" "$AA/.env"; }

if has_key AWS_BEARER_TOKEN_BEDROCK; then
  export CLAUDE_CODE_USE_BEDROCK=1 LLM_PROVIDER=bedrock
  RUNTIME=$AA/src/configs/claudesdk_claude-sonnet-4-6.yaml
  JUDGE=$H/runs/judge_opus46_bedrock.yaml
  MODEL=us.anthropic.claude-sonnet-4-6
elif has_key ANTHROPIC_API_KEY || [ "$DRY" = 1 ]; then
  [ "$DRY" = 1 ] && ! has_key ANTHROPIC_API_KEY && echo "note: no key found; the dry run shows the Anthropic API route"
  unset CLAUDE_CODE_USE_BEDROCK
  export LLM_PROVIDER=native
  RUNTIME=$H/runs/claudesdk_claude-sonnet-4-6_api.yaml
  JUDGE=$H/runs/judge_opus46_api.yaml
  MODEL=claude-sonnet-4-6
else
  echo "Add AWS_BEARER_TOKEN_BEDROCK or ANTHROPIC_API_KEY to $AA/.env first." >&2
  exit 1
fi

# As the harness's run_four_way.sh and run_test.sh set them for a gate run.
if [ -z "${AAA_SIM_MODEL:-}" ] && ! has_key AAA_SIM_MODEL; then export AAA_SIM_MODEL=$MODEL; fi
export AAA_ENABLE_ASK=1
export CONTROLLER_POLICY=value_gate_est_v2 CONTROLLER_MODE=enforce
export CONTROLLER_REQUEST_BUDGET=${CONTROLLER_REQUEST_BUDGET:-2}
export CONTROLLER_SCORER_MODEL=${CONTROLLER_SCORER_MODEL:-$MODEL}
export CONTROLLER_CALIBRATION=""   # raw risk, as in every saved run
export CLAUDE_CONFIG_DIR=$AA/logs/claude-config

if [ -n "${VENV:-}" ]; then
  if [ -f "$VENV/Scripts/activate" ]; then source "$VENV/Scripts/activate"; else source "$VENV/bin/activate"; fi
fi
if [ "$DRY" != 1 ]; then
  if [ "$LLM_PROVIDER" = bedrock ]; then NEED=boto3; else NEED=anthropic; fi
  python -c "import $NEED" 2>/dev/null || { echo "The '$NEED' package is missing. Run: pip install $NEED" >&2; exit 1; }
fi

echo "== value_gate_est_v2: list=${LIST#"$REPO"/} tag=$TAG seeds=$SEEDS model=$MODEL judge=$(basename "$JUDGE")" \
     "budget=$CONTROLLER_REQUEST_BUDGET -> dev_runs_v2/$TAG"
cd "$AA"
[ "$DRY" = 1 ] || mkdir -p logs

for s in $(seq 1 "$SEEDS"); do
  ROOT=$RESULTS_BASE/$TAG/s$s
  OUT=$DEST_BASE/$TAG/s$s
  RUNTIME_USED=logs/runtime_${TAG}_s$s.yaml
  if [ "$DRY" = 1 ]; then
    echo "+ (write $RUNTIME_USED: ${RUNTIME#"$REPO"/} with results_root $ROOT/claudesdk)"
  else
    python - "$RUNTIME" "$RUNTIME_USED" "$ROOT/claudesdk" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
cfg["results_root"] = sys.argv[3]
yaml.safe_dump(cfg, open(sys.argv[2], "w"), sort_keys=False)
PY
  fi
  ok=0
  for attempt in 1 2 3 4; do
    run python "$H/runs/fix_failed.py" "$TAG"
    if run python "$REPO/runs/run_gate_v2.py" --runtime-config "$RUNTIME_USED" --task-config "$LIST" --workers 1 &&
       run python -m eval.runner --provider claudesdk --model "$MODEL" --judge-config "$JUDGE" --results-root "$ROOT" &&
       run python "$H/runs/check_runs.py" "$ROOT"; then
      ok=1; break
    fi
    echo "attempt $attempt for $TAG s$s did not finish clean; retrying after a pause" >&2
    sleep 60
  done
  [ "$ok" = 1 ] || { echo "$TAG s$s did not finish clean after 4 attempts; nothing scored." >&2; exit 1; }
  run mkdir -p "$OUT"
  run python "$H/analysis/cost_scoring.py" --results "$AA/$ROOT" --out "$OUT" --ask-cost "$ASK_COST"
  run rsync -a --exclude batch_runs "$AA/$ROOT/claudesdk/" "$OUT/claudesdk/"
  [ "$DRY" = 1 ] || { [ -f "$DEST_BASE/.gitignore" ] || printf '*\n' > "$DEST_BASE/.gitignore"; }
done
if [ "$DRY" = 1 ]; then echo "(dry run: nothing was run)"; else echo "graded runs and run_outcomes.csv in dev_runs_v2/$TAG"; fi
