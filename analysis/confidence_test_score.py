"""Confidence-threshold baseline, step 2: score it on a run of the plain agent. No model calls.

Runs the gate harness's analysis/cost_scoring.py (third_party/gate_harness, pinned at test-freeze) exactly as it
is on one saved run of the plain agent. The only thing set from here is the stated-confidence file it reads
(the frozen script reads its own default file otherwise). Writes run_outcomes.csv with the columns
`confidence` and `threshold_outcome` (plus the frozen script's summary.md and cost_sweep.png) to --out.

The saved folders were made with:

    python analysis/confidence_test_score.py
    python analysis/confidence_test_score.py --results four_way_results/test_plain_final_test_focus_r2/s1 \\
        --out four_way_results/confidence_threshold_final_test_focus_r2
    python analysis/confidence_test_score.py --results four_way_results/test_plain_final_test_focus_r3/s1 \\
        --out four_way_results/confidence_threshold_final_test_focus_r3

The summary.md and cost_sweep.png the frozen script writes are not kept in the repository; RESULTS.md
(analysis/results_table.py) holds the numbers.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from confidence_test_elicit import harness_module

REPO = Path(__file__).resolve().parent.parent
BASELINE = REPO / "four_way_results" / "confidence_threshold_final_test_focus"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scores", type=Path, default=BASELINE / "confidence_scores.jsonl")
    ap.add_argument("--results", type=Path, default=REPO / "four_way_results" / "test_plain_final_test_focus" / "s1",
                    help="the plain agent's run (the folder that holds claudesdk/)")
    ap.add_argument("--out", type=Path, default=BASELINE)
    args = ap.parse_args()

    ct = harness_module("confidence_threshold")
    cost_scoring = harness_module("cost_scoring")
    cost_scoring.load_confidence = lambda: ct.load_confidence(args.scores)
    sys.argv = ["cost_scoring.py", "--results", str(args.results), "--out", str(args.out), "--ask-cost", "1.0"]
    cost_scoring.main()


if __name__ == "__main__":
    main()
