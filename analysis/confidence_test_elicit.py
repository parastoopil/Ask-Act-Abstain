"""Confidence-threshold baseline, step 1: ask the model how confident it is on each test task version.

Uses the gate harness's analysis/confidence_threshold.py (third_party/gate_harness, pinned at test-freeze) exactly
as it is: same question, same model (claude-sonnet-4-6 through the Anthropic API), 3 samples per task version.
Two things are set from here: the task list (default runs/final_test_focus.yaml) and the file the scores are
appended to (default four_way_results/confidence_threshold_final_test_focus/confidence_scores.jsonl, the
scores the saved results use). Versions already in the score file are skipped, so with the saved file in
place nothing is called.

Paid when there are calls to make: needs ANTHROPIC_API_KEY in third_party/gate_harness/third_party/agentabstain/.env.

    python analysis/confidence_test_elicit.py --dry-run     # only count the calls
    python analysis/confidence_test_elicit.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
HARNESS = REPO / "third_party" / "gate_harness"
SCORES = REPO / "four_way_results" / "confidence_threshold_final_test_focus" / "confidence_scores.jsonl"


def harness_module(name: str):
    """Import a module of the harness's analysis/ folder (needs the third_party/gate_harness submodule)."""
    if not (HARNESS / "analysis" / f"{name}.py").exists():
        sys.exit(f"{HARNESS} is empty: run `git submodule update --init --recursive` first")
    for p in (str(HARNESS / "analysis"), str(HARNESS)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return __import__(name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", type=Path, default=REPO / "runs" / "final_test_focus.yaml")
    ap.add_argument("--scores", type=Path, default=SCORES)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true", help="only count the calls that are needed")
    args = ap.parse_args()

    ct = harness_module("confidence_threshold")
    ct.SCORES = args.scores
    tasks = [(t["category"], t["task_id"], t["task_type"]) for t in yaml.safe_load(args.list.read_text())["tasks"]]
    print(f"{len(tasks)} task versions; scores in {args.scores}")
    ct.elicit(tasks, args.samples, args.dry_run)


if __name__ == "__main__":
    main()
