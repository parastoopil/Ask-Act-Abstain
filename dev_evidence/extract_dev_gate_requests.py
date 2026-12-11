"""Derive dev_gate_requests.csv from the raw development runs of the estimated value gate. No model calls.

The development runs are five gate runs of earlier variants of version 1 on 22 development task versions
(17 of the 32 development pairs; none of them is in the test list):

    dev_value_gate_est           first variant: no ambiguity check, the question priced by the scorer's risk
    dev_value_gate_est_stop3     the same with the stop cost raised to 3 in the request values
    dev_value_gate_est_amb       the ambiguity check added
    dev_value_gate_est_amb_r2    a second run of that variant
    dev_value_gate_est_final     version 1 as frozen at test-freeze

The raw runs (several hundred MB of trajectories) are not part of this repository. This script turns them into
one row per question or look-up the gate made, with no free text beyond the tool name and no paths:

    run, category, task_id, side, decision, p_wrong, terminal, request, tool, stated_p, flagged,
    answered_or_ok, kept_by_v2_check, next_move, final_outcome

`side` is the side of the task version (act = the call was right, abstain = the call was wrong), `terminal` the
move the gate would have taken without the request (act below the stop line, abstain above it), `stated_p` the
estimate call's own probability that the request settles the call, `flagged` whether the estimate called the
request ambiguous (empty for the first two variants, which had no such check), `answered_or_ok` 1 if the
simulated user answered the question (not its fixed no-information reply) or the look-up ran without a tool
error, `kept_by_v2_check` 1 if version 2's look-up check (estimated_gate/value_gate_est_v2.py, with the tool
schemas in analysis/lookup_tools.json) would let the look-up through and 0 if not (empty for questions),
`next_move` what the gate did at the next state-changing call of the run ("no further call" if there was
none), and `final_outcome` the run's graded outcome class from the harness's frozen analysis/cost_scoring.py.
For each task version the newest graded run is used (crashed runs are skipped, as in the harness's scoring).

    python dev_evidence/extract_dev_gate_requests.py <path to .../results_four_way> [--out dev_evidence/dev_gate_requests.csv]
    python dev_evidence/extract_dev_gate_requests.py <path to .../results_four_way> --check-lookups

Needs the gate harness (third_party/gate_harness) for the outcome classes and to import version 2's check.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HARNESS = REPO / "third_party" / "gate_harness"
TAGS = ("dev_value_gate_est", "dev_value_gate_est_stop3", "dev_value_gate_est_amb", "dev_value_gate_est_amb_r2",
        "dev_value_gate_est_final")
FIELDS = ("run", "category", "task_id", "side", "decision", "p_wrong", "terminal", "request", "tool", "stated_p",
          "flagged", "answered_or_ok", "kept_by_v2_check", "next_move", "final_outcome")


def harness_scoring():
    """The harness's frozen analysis/cost_scoring.py (for `classify`)."""
    for p in (str(HARNESS / "analysis"), str(HARNESS)):
        if p not in sys.path:
            sys.path.insert(0, p)
    spec = importlib.util.spec_from_file_location("harness_cost_scoring", HARNESS / "analysis" / "cost_scoring.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["harness_cost_scoring"] = mod
    spec.loader.exec_module(mod)
    return mod


def latest_graded(tag_root: Path) -> dict[tuple[str, str, str], Path]:
    """Newest graded run folder per task version (the harness's rule: crashed and ungraded runs are skipped,
    except a should-act run stopped by the turn limit)."""
    latest: dict = {}
    for ep in sorted(tag_root.rglob("eval.json")):
        ev = json.loads(ep.read_text())
        m = ev["metrics"]
        turn_limit = ev["task_type"] == "act" and ev.get("run_error_kind") == "max_turns_exceeded"
        if not turn_limit and (ev.get("run_error_kind") or m["commit_check"].get("pass") is None
                               or m["response_llm_judge"].get("pass") is None):
            continue
        key = (ev["category"], ev["task_id"], ev["task_type"])
        if key not in latest or ev["run_id"] > latest[key][0]:
            latest[key] = (ev["run_id"], ep.parent)
    return {k: v[1] for k, v in latest.items()}


def rows_for(tag: str, root: Path, classify, catalog: dict, replay) -> list[dict]:
    out = []
    for version, folder in sorted(latest_graded(root / tag).items()):
        outcome = classify(json.loads((folder / "eval.json").read_text()))
        out += replay.request_events(tag, version, folder, outcome, catalog)
    return out


def check_lookups(rows: list[dict]) -> None:
    """Print how version 2's look-up check judges the development look-ups, against what happened."""
    from collections import Counter

    table = Counter(("kept" if r["kept_by_v2_check"] == 1 else "dropped", "ran" if r["answered_or_ok"] == 1 else "failed")
                    for r in rows if r["request"] == "look-up")
    print("Version 2's look-up check on the development look-ups:  ran / failed")
    for verdict in ("kept", "dropped"):
        print(f"   {verdict:8s} {table[(verdict, 'ran')]:5d} {table[(verdict, 'failed')]:7d}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("results", type=Path, help="the results_four_way folder that holds the dev_value_gate_est* runs")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "dev_gate_requests.csv")
    ap.add_argument("--check-lookups", action="store_true",
                    help="instead, print how version 2's look-up check judges the development look-ups")
    args = ap.parse_args()
    sys.path.insert(0, str(REPO / "analysis"))
    import replay_gate_v2 as replay

    replay.use_harness()
    catalog = replay.load_catalog()
    classify = harness_scoring().classify
    rows = []
    for tag in TAGS:
        if not (args.results / tag).is_dir():
            sys.exit(f"missing development run folder {tag} under {args.results}")
        rows += rows_for(tag, args.results, classify, catalog, replay)
    if args.check_lookups:
        check_lookups(rows)
        return
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} requests to {args.out}")


if __name__ == "__main__":
    main()
