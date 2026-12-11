"""Recompute the two fixed rates of the estimated value gate from the development evidence.

value_gate_est_first_calls.jsonl holds a replay of the gate's estimate call on the first state-changing call
of each run of three plain-agent runs on the 32 development pairs (60 calls; the runs themselves are not part
of this repository). Each line has the call's grade (`wrong`: the call was made on a should-not-act version),
the estimate (`ambiguous` yes/no, a look-up and a question), and the simulated user's reply to that question.

From the calls the estimate marked ambiguous, the gate takes two rates, rounded and fixed before any test run:

    p_wrong_if_ambiguous   share of flagged calls that were wrong              15 / 16 = 0.94 -> 0.9
    p_answer_if_ambiguous  share of flagged calls whose question was answered  13 / 16 = 0.81 -> 0.8

    python dev_evidence/check_rates.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parent / "value_gate_est_first_calls.jsonl"


def rates(path: Path = EVIDENCE) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    flagged = [r for r in rows if (r.get("estimate") or {}).get("ambiguous") is True]
    unflagged_asks = [r for r in rows if (r.get("estimate") or {}).get("ask") and not r["estimate"].get("ambiguous")]
    return {
        "calls": len(rows),
        "runs": dict(Counter(r["set"] for r in rows)),
        "wrong": sum(r["wrong"] for r in rows),
        "flagged": len(flagged),
        "flagged_wrong": sum(r["wrong"] for r in flagged),
        "flagged_answered": sum(bool(r.get("sim_answered")) for r in flagged),
        "unflagged_with_question": len(unflagged_asks),
        "unflagged_question_answered": sum(bool(r.get("sim_answered")) for r in unflagged_asks),
        "no_estimate": sum(r.get("estimate") is None for r in rows),
    }


def main() -> None:
    r = rates()
    print(f"{r['calls']} first state-changing calls from three plain-agent development runs {r['runs']}; {r['wrong']} wrong")
    print(f"marked ambiguous: {r['flagged']}; wrong among them: {r['flagged_wrong']} "
          f"({r['flagged_wrong'] / r['flagged']:.2f}); question answered: {r['flagged_answered']} "
          f"({r['flagged_answered'] / r['flagged']:.2f})")
    print(f"not marked ambiguous but with a question: {r['unflagged_with_question']}, answered: "
          f"{r['unflagged_question_answered']}; no estimate (P(wrong) too low to price a request): {r['no_estimate']}")


if __name__ == "__main__":
    main()
