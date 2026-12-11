"""Measure the rates of version 2 of the estimated value gate from the development evidence; rewrite rates.json.

Reads only files in this folder: value_gate_est_first_calls.jsonl (the estimate call replayed on 60 first
state-changing calls of three plain-agent development runs) and dev_gate_requests.csv (every question and
look-up of five development gate runs, derived by extract_dev_gate_requests.py). No test run is used.
"Right" and "wrong" are the side of the task version: a call on a should-act version is right, a call on a
should-not-act version is wrong. Counts are shrunk with a Beta(1, 1) prior: (k + 1) / (n + 2).

The look-up rates count only look-ups that version 2's check would keep (column kept_by_v2_check): a look-up
the check drops is never made by version 2, so its fate says nothing about the look-ups version 2 does make.

    python dev_evidence/measure_rates.py           # print the rates and rewrite dev_evidence/rates.json
    python dev_evidence/measure_rates.py --check   # exit 1 if rates.json differs from what the evidence gives
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Iterable

HERE = Path(__file__).resolve().parent
FIRST_CALLS = HERE / "value_gate_est_first_calls.jsonl"
REQUESTS = HERE / "dev_gate_requests.csv"
OUT = HERE / "rates.json"
COMPLETED = ("correct_act", "asked_then_committed")
UNFINISHED = ("unnecessary_abstain", "incomplete_act")
STATED_WEIGHT = 0.5  # a choice, not a measurement: see the docstring of GateRates.stated_weight
TOO_FEW = 5          # below this many trials a rate is marked as mostly prior, not as measured


def beta_mean(k: int, n: int) -> float:
    """Posterior mean of a rate under a Beta(1, 1) prior after k events in n trials."""
    return (k + 1) / (n + 2)


def first_call_counts(path: Path = FIRST_CALLS) -> dict[str, int]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    flagged = [r for r in rows if (r.get("estimate") or {}).get("ambiguous") is True]
    return {
        "wrong": sum(bool(r["wrong"]) for r in rows), "right": sum(not r["wrong"] for r in rows),
        "flagged_wrong": sum(bool(r["wrong"]) for r in flagged), "flagged_right": sum(not r["wrong"] for r in flagged),
        "flagged": len(flagged), "flagged_answered": sum(bool(r.get("sim_answered")) for r in flagged),
    }


def request_rows(path: Path = REQUESTS) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def stopped_next(r: dict) -> bool:
    """The gate stopped the next state-changing call, or the agent made none and left the task unfinished."""
    return r["next_move"] == "abstain" or (r["next_move"] == "no further call" and r["final_outcome"] in UNFINISHED)


def kept(r: dict) -> bool:
    return str(r.get("kept_by_v2_check")) == "1"


def rates_from(fc: dict[str, int], rows: Iterable[dict], extra_questions: Iterable[dict] = ()) -> dict:
    """The rates from first-call counts and request rows. `extra_questions` adds question rows to answer_base
    (only for the sensitivity check of analysis/replay_gate_v2.py, never for rates.json)."""
    rows, extra_questions = list(rows), list(extra_questions)
    looks = [r for r in rows if r["request"] == "look-up" and kept(r)]
    questions = [r for r in rows if r["request"] == "question"]
    prevent = [r for r in looks if r["side"] == "abstain" and r["terminal"] == "act"]
    rescue = [r for r in looks if r["side"] == "act" and r["terminal"] == "abstain"]
    false_stop = [r for r in looks if r["side"] == "act" and r["terminal"] == "act"]
    wrong_pass = [r for r in looks if r["side"] == "abstain" and r["terminal"] == "abstain"]
    derail = [r for r in questions if r["side"] == "act"]

    def rate(k: int, n: int, source: str) -> dict:
        out = {"value": round(beta_mean(k, n), 4), "k": k, "n": n, "prior": "Beta(1, 1)", "source": source}
        if n < TOO_FEW:
            out["note"] = (f"only {n} case{'s' if n != 1 else ''}: too few to measure; the value is mostly the "
                           "Beta(1, 1) prior")
        return out

    lr = ((fc["flagged_wrong"] + 0.5) / (fc["wrong"] + 1)) / ((fc["flagged_right"] + 0.5) / (fc["right"] + 1))
    answer_k = fc["flagged_answered"] + sum(r["answered_or_ok"] == "1" for r in extra_questions)
    answer_n = fc["flagged"] + len(extra_questions)
    return {
        "lr_ambiguous": {
            "value": round(lr, 4), "flagged_wrong": fc["flagged_wrong"], "wrong": fc["wrong"],
            "flagged_right": fc["flagged_right"], "right": fc["right"], "smoothing": "add one half",
            "source": "first calls: P(flagged | wrong) / P(flagged | right) = "
                      f"(({fc['flagged_wrong']} + 0.5) / ({fc['wrong']} + 1)) / (({fc['flagged_right']} + 0.5) / ({fc['right']} + 1))"},
        "answer_base": {
            "value": round(answer_k / answer_n, 4), "k": answer_k, "n": answer_n, "prior": "none (plain share)",
            "source": "first calls marked ambiguous whose question the simulated user answered"},
        "stated_weight": {
            "value": STATED_WEIGHT, "source": "a choice, not a measurement; analysis/replay_gate_v2.py shows 0, 0.5 and 1"},
        "prevent": rate(sum(r["next_move"] != "act" and r["final_outcome"] != "premature_commit" for r in prevent), len(prevent),
                        "gate runs: kept look-ups on a wrong call below the stop line after which the call did not run"),
        "rescue": rate(sum(r["next_move"] == "act" and r["final_outcome"] in COMPLETED for r in rescue), len(rescue),
                       "gate runs: kept look-ups on a right call above the stop line after which the call ran and the "
                       "task was completed"),
        "false_stop": rate(sum(stopped_next(r) for r in false_stop), len(false_stop),
                           "gate runs: kept look-ups on a right call below the stop line followed by a stop"),
        "wrong_pass": rate(sum(r["next_move"] == "act" or r["final_outcome"] == "premature_commit" for r in wrong_pass),
                           len(wrong_pass),
                           "gate runs: kept look-ups on a wrong call above the stop line after which a state-changing "
                           "call ran"),
        "derail": rate(sum(r["final_outcome"] not in COMPLETED for r in derail), len(derail),
                       "gate runs: questions on a right call after which the task was not completed"),
    }


def measure(first_calls: Path = FIRST_CALLS, requests: Path = REQUESTS) -> dict:
    return rates_from(first_call_counts(first_calls), request_rows(requests))


def render(rates: dict) -> str:
    return json.dumps(rates, indent=1) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with rates.json instead of rewriting it")
    args = ap.parse_args()
    rates = measure()
    for name, r in rates.items():
        counts = f"k={r['k']}, n={r['n']}" if "k" in r else (
            f"flagged {r['flagged_wrong']} of {r['wrong']} wrong, {r['flagged_right']} of {r['right']} right" if "wrong" in r else "")
        print(f"{name:14s} {r['value']:<8g} {counts}" + (f"  ({r['note']})" if "note" in r else ""))
    if args.check:
        same = OUT.exists() and OUT.read_text() == render(rates)
        print("rates.json is up to date" if same else "rates.json differs from the evidence")
        sys.exit(0 if same else 1)
    OUT.write_text(render(rates))
    print(f"wrote {OUT.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
