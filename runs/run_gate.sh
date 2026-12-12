#!/usr/bin/env bash
# Run one of this repository's gate policies on one task list, end to end, without changing the gate harness: the
# same harness and benchmark programs, in the same order and with the same settings, as the harness's runs/run_test.sh
# and runs/run_four_way.sh use for a gate run. The differences: the runner is runs/run_repo_policy.py (it registers
# this repository's policies, logs the token counts of the gate's own model calls, and hands over to the harness's
# runs/run_controller.py), and grading goes through runs/judge_with_usage.py (python -m eval.runner, keeping the
# judge's token counts with the pass).
#
#   DRY_RUN=1 LIST=runs/final_test_focus_decisions.yaml bash runs/run_gate.sh value_gate_est_v3   # print the commands
#   LIST=runs/final_test_focus_decisions.yaml VENV=<venv> bash runs/run_gate.sh value_gate_est_v3  # a live pass
#   LIST=runs/final_test_focus_decisions.yaml TAG=value_gate_est_v3_final_test_focus_decisions_r2 bash runs/run_gate.sh value_gate_est_v3
#
# Policies: value_gate_est_v3 (estimated_gate/value_gate_est_v3.py: version 2's rules on the wide-context scorer),
# knowno_style (baselines/knowno_style.py: on the wide-context scorer, q_hat from the wide development scores;
# KNOWNO_EPSILON, KNOWNO_DELTA, KNOWNO_VARIANT, KNOWNO_SCORER), value_gate_est_v2 (runs/run_v2.sh calls this script
# for it) and crc_threshold (baselines/crc_threshold.py; CRC_ALPHA, CRC_CALLS, CRC_INTERVENTION, CRC_CALIBRATION).
# The defaults are the settings of baselines/PROTOCOL.md.
#
# For each seed k, in order:
#   1. runtime config: the harness's runtime config for the provider, with results_root
#      results_four_way/<TAG>/s<k>/claudesdk (inside third_party/gate_harness/third_party/agentabstain);
#   2. up to 4 attempts of: the agent costs recorded so far (analysis/spend.py --snapshot, so runs the next step
#      deletes stay counted), the harness's runs/fix_failed.py <TAG> (clears runs that died on a rate limit), the
#      agent runs (runs/run_repo_policy.py, one task at a time; finished task versions are skipped, so an interrupted
#      pass resumes), grading (runs/judge_with_usage.py: python -m eval.runner with the Opus 4.6 judge of the
#      provider), and the harness's runs/check_runs.py (stops before scoring if a run crashed, the simulated user
#      failed or the judge did not grade);
#   3. scoring with the harness's frozen analysis/cost_scoring.py into <DEST_BASE>/<TAG>/s<k>/ (run_outcomes.csv);
#   4. a copy of the graded runs (without batch logs) to <DEST_BASE>/<TAG>/s<k>/claudesdk, then runs/finalize_pass.py:
#      the usage records copied alongside, summary.md and cost_sweep.png removed, the checkout's absolute path
#      rewritten to third_party/agentabstain, and a check that no machine path, user name or key-shaped string is left.
#
# Where results go. On runs/final_test_focus_decisions.yaml (the live test passes of the protocol): comparison_runs/,
# which is tracked; one pass per tag (SEEDS=1), a second pass of the same policy is the tag with _r2 appended (the
# tables number runs by that suffix, as in four_way_results/). On any other list: live_runs/. DEST_BASE overrides
# both; any destination other than comparison_runs/ ignores itself in git. A pass whose run_outcomes.csv exists is finished and is never overwritten; a tag in
# four_way_results/ is refused.
#
# Spending: python analysis/spend.py <TAG> at any time, during or after the pass.
#
# A real run is paid: the agent, the risk scorer, any estimate call and the simulated user are Claude Sonnet 4.6,
# the judge Claude Opus 4.6. It needs the Claude Code CLI on PATH, the harness's Python requirements (VENV=<venv> to
# activate one), and a key in third_party/gate_harness/third_party/agentabstain/.env (ANTHROPIC_API_KEY=... or, for
# AWS Bedrock, AWS_BEARER_TOKEN_BEDROCK=...). A dry run does not read that file: PROVIDER=bedrock shows the Bedrock
# route, the default the Anthropic API route.
#
# Environment: LIST (default runs/dev_smoke_v2.yaml), TAG (default <policy>_<list name>), SEEDS (default 1),
# DEST_BASE, CONTROLLER_REQUEST_BUDGET (default 2), ASK_COST (default 1.0), CONTROLLER_SCORER_SAMPLES (harness
# default 3), AAA_SIM_MODEL (default: the agent's model, unless the .env sets one), VENV, DRY_RUN=1, PROVIDER (dry run
# only).
set -euo pipefail

POLICY=${1:-${POLICY:-}}
case "$POLICY" in value_gate_est_v3|knowno_style|value_gate_est_v2|crc_threshold) ;;
  *) echo "usage: bash runs/run_gate.sh value_gate_est_v3|knowno_style|value_gate_est_v2|crc_threshold" >&2; exit 1 ;;
esac
REPO=$(cd "$(dirname "$0")/.." && pwd)
H=$REPO/third_party/gate_harness
AA=$H/third_party/agentabstain
LIST=${LIST:-runs/dev_smoke_v2.yaml}
case "$LIST" in /*) ;; *) LIST=$REPO/$LIST ;; esac
NAME=$(basename "$LIST" .yaml)
TAG=${TAG:-${POLICY}_${NAME}}
SEEDS=${SEEDS:-1}
ASK_COST=${ASK_COST:-1.0}
RESULTS_BASE=results_four_way
if [ "$NAME" = final_test_focus_decisions ]; then DEFAULT_DEST=$REPO/comparison_runs; else DEFAULT_DEST=$REPO/live_runs; fi
DEST_BASE=${DEST_BASE:-$DEFAULT_DEST}
case "$DEST_BASE" in /*) ;; *) DEST_BASE=$REPO/$DEST_BASE ;; esac
DRY=0
if [ -n "${DRY_RUN:-}" ] && [ "${DRY_RUN}" != 0 ]; then DRY=1; fi

[ -f "$H/runs/run_controller.py" ] || {
  echo "The gate harness is missing: run 'git submodule update --init --recursive' first." >&2; exit 1; }
[ -f "$LIST" ] || { echo "No task list $LIST" >&2; exit 1; }
if [ -e "$REPO/four_way_results/$TAG" ]; then
  echo "four_way_results/$TAG holds saved test runs; choose another TAG." >&2; exit 1
fi
if [ "$DEST_BASE" = "$REPO/comparison_runs" ] && [ "$SEEDS" != 1 ]; then
  echo "comparison_runs/ takes one pass per tag; run a second pass as TAG=${TAG}_r2 with SEEDS=1." >&2; exit 1
fi
for s in $(seq 1 "$SEEDS"); do
  if [ -f "$DEST_BASE/$TAG/s$s/run_outcomes.csv" ]; then
    echo "${DEST_BASE#"$REPO"/}/$TAG/s$s is a finished pass; refusing to overwrite it (choose another TAG)." >&2; exit 1
  fi
done

run() {
  if [ "$DRY" = 1 ]; then printf '+'; printf ' %q' "$@"; printf '\n'; else "$@"; fi
}
has_key() { [ -f "$AA/.env" ] && grep -Eq "^$1=.+" "$AA/.env"; }

if [ "$DRY" = 1 ]; then
  ROUTE=${PROVIDER:-api}  # a dry run reads no key file
  echo "note: dry run, no key read; showing the ${ROUTE} route"
elif has_key AWS_BEARER_TOKEN_BEDROCK; then ROUTE=bedrock
elif has_key ANTHROPIC_API_KEY; then ROUTE=api
else
  echo "Add AWS_BEARER_TOKEN_BEDROCK or ANTHROPIC_API_KEY to $AA/.env first." >&2
  exit 1
fi
if [ "$ROUTE" = bedrock ]; then
  export CLAUDE_CODE_USE_BEDROCK=1 LLM_PROVIDER=bedrock
  RUNTIME=$AA/src/configs/claudesdk_claude-sonnet-4-6.yaml
  JUDGE=$H/runs/judge_opus46_bedrock.yaml
  MODEL=us.anthropic.claude-sonnet-4-6
else
  unset CLAUDE_CODE_USE_BEDROCK
  export LLM_PROVIDER=native
  RUNTIME=$H/runs/claudesdk_claude-sonnet-4-6_api.yaml
  JUDGE=$H/runs/judge_opus46_api.yaml
  MODEL=claude-sonnet-4-6
fi

# As the harness's run_four_way.sh and run_test.sh set them for a gate run.
if [ -z "${AAA_SIM_MODEL:-}" ] && { [ "$DRY" = 1 ] || ! has_key AAA_SIM_MODEL; }; then export AAA_SIM_MODEL=$MODEL; fi
export AAA_ENABLE_ASK=1
export CONTROLLER_POLICY=$POLICY CONTROLLER_MODE=enforce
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

echo "== $POLICY: list=${LIST#"$REPO"/} tag=$TAG seeds=$SEEDS model=$MODEL judge=$(basename "$JUDGE")" \
     "budget=$CONTROLLER_REQUEST_BUDGET -> ${DEST_BASE#"$REPO"/}/$TAG"
cd "$AA"
[ "$DRY" = 1 ] || mkdir -p logs

for s in $(seq 1 "$SEEDS"); do
  ROOT=$RESULTS_BASE/$TAG/s$s
  OUT=$DEST_BASE/$TAG/s$s
  RUNTIME_USED=logs/runtime_${TAG}_s$s.yaml
  export GATE_USAGE_LOG=$AA/$ROOT/gate_usage.jsonl
  if [ "$DRY" = 1 ]; then
    echo "+ (write $RUNTIME_USED: ${RUNTIME#"$REPO"/} with results_root $ROOT/claudesdk; gate usage log $ROOT/gate_usage.jsonl)"
  else
    mkdir -p "$ROOT"
    python - "$RUNTIME" "$RUNTIME_USED" "$ROOT/claudesdk" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
cfg["results_root"] = sys.argv[3]
yaml.safe_dump(cfg, open(sys.argv[2], "w"), sort_keys=False)
PY
  fi
  ok=0
  for attempt in 1 2 3 4; do
    run python "$REPO/analysis/spend.py" --snapshot "$AA/$ROOT"
    run python "$H/runs/fix_failed.py" "$TAG"
    if run python "$REPO/runs/run_repo_policy.py" --runtime-config "$RUNTIME_USED" --task-config "$LIST" --workers 1 &&
       run python "$REPO/runs/judge_with_usage.py" --provider claudesdk --model "$MODEL" --judge-config "$JUDGE" \
         --results-root "$ROOT" &&
       run python "$H/runs/check_runs.py" "$ROOT"; then
      ok=1; break
    fi
    echo "attempt $attempt for $TAG s$s did not finish clean; retrying after a pause" >&2
    [ "$DRY" = 1 ] || sleep 60
  done
  [ "$ok" = 1 ] || { echo "$TAG s$s did not finish clean after 4 attempts; nothing scored." >&2; exit 1; }
  run python "$REPO/analysis/spend.py" --snapshot "$AA/$ROOT"
  run mkdir -p "$OUT"
  run python "$H/analysis/cost_scoring.py" --results "$AA/$ROOT" --out "$OUT" --ask-cost "$ASK_COST"
  run rsync -a --exclude batch_runs "$AA/$ROOT/claudesdk/" "$OUT/claudesdk/"
  run python "$REPO/runs/finalize_pass.py" --out "$OUT" --root "$AA/$ROOT" --aa "$AA"
  if [ "$DRY" != 1 ] && [ "$DEST_BASE" != "$REPO/comparison_runs" ] && [ ! -f "$DEST_BASE/.gitignore" ]; then
    printf '*\n' > "$DEST_BASE/.gitignore"  # results outside comparison_runs/ stay out of git
  fi
done
if [ "$DRY" = 1 ]; then
  echo "(dry run: nothing was run)"
else
  echo "graded runs and run_outcomes.csv in ${DEST_BASE#"$REPO"/}/$TAG; spending: python analysis/spend.py $TAG"
fi
