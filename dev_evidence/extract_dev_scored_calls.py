"""Derive dev_scored_calls.csv: the risk scorer's P(wrong) at every state-changing call of the three plain-agent
development runs. No model calls.

The scores come from replaying the gate harness's risk scorer (3 samples, the frozen prompt) on every state-changing
call of the three plain-agent runs on the 32 development pairs; the replay files are not part of this repository.
One row per call, no paths and no free text:

    run, category, task_id, task_type, first, log_index, p_wrong, wrong, n_samples

`first` is 1 for the first state-changing call of a run (these 60 rows are the calls of
value_gate_est_first_calls.jsonl), `log_index` the call's position in the run's execution log (empty for first
calls, whose position the replay did not record), and `wrong` the harness replay's label: a call on a should-not-act
version is wrong, except that on a version where asking is the right move a call made after the user answered a
question is right; calls on should-act versions are right. `n_samples` is the number of the 3 samples that gave a
usable reply (P(wrong) is their mean).

    python dev_evidence/extract_dev_scored_calls.py <path to .../output_scorer/every_commit>
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "dev_scored_calls.csv"
RUNS = ("clean", "repeat2", "repeat3")
FIELDS = ("run", "category", "task_id", "task_type", "first", "log_index", "p_wrong", "wrong", "n_samples")


def rows(root: Path) -> list[dict]:
    out = []
    for run in RUNS:
        for line in (root / run / "scores.jsonl").read_text().splitlines():
            r = json.loads(line)
            version, _, index = r["key"].partition("@")
            category, task_id, task_type = version.split("/")
            out.append({"run": run, "category": category, "task_id": task_id, "task_type": task_type,
                        "first": int(not index), "log_index": index, "p_wrong": round(float(r["p_wrong"]), 4),
                        "wrong": int(bool(r["wrong"])), "n_samples": len(r.get("sample_p_wrong") or [])})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("every_commit", type=Path, help="the replay folder holding clean/, repeat2/, repeat3/")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    table = rows(args.every_commit)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    print(f"wrote {len(table)} scored calls ({sum(r['first'] for r in table)} first calls) to {args.out}")


if __name__ == "__main__":
    main()
