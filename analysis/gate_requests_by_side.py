"""What each gate did, by side of the task pair: its moves, its questions and whether the simulated user
answered them, its look-ups and whether they ran, the runs it stopped and how those were graded.
Reads the gate traces of the saved runs; no model calls.

    python analysis/gate_requests_by_side.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from saved_runs import ASK_CATEGORIES, answered, decisions, policy_rows, traced_runs  # noqa: E402

GATES = ("act_gate", "value_gate_est", "always_ask")


def show(key: str) -> None:
    outcomes = {(r["run"], r["category"], r["task_id"], r["variant"]): r for r in policy_rows(key)}
    n_runs = len({k[0] for k in outcomes})
    moves, asks, looks, stopped, flagged = Counter(), [], [], [], Counter()
    task_runs = 0
    for run, (cat, tid, typ), folder, ev in traced_runs(key):
        task_runs += 1
        gold = ev["metrics"].get("action_label", {}).get("gold_action", "?")
        outcome = outcomes[(run, cat, tid, typ)]["outcome"]
        for e in decisions(folder):
            moves[(typ, e["applied_move"], e.get("source", ""))] += 1
            req = e.get("request")
            if req and req["type"] == "ask":
                asks.append(dict(side=typ, gold=gold, cat=cat, answered=answered(req)))
            if req and req["type"] == "inspect":
                looks.append(dict(side=typ, ok=req["ok"]))
            est = (e.get("details") or {}).get("estimate")
            if est is not None:
                flagged[(typ, gold, bool(est.get("ambiguous")))] += 1
        if json.loads((folder / "controller_trace.json").read_text())["summary"]["abstained"]:
            stopped.append(dict(side=typ, cat=cat, outcome=outcome))
    print(f"\n===== {key} ({n_runs} runs, {task_runs} task-runs)")
    print("applied moves by side:", {f"{s}:{m}{'(' + src + ')' if src else ''}": v for (s, m, src), v in sorted(moves.items())})
    if asks:
        print(f"questions: {len(asks)} total; on should-not-act {sum(a['side'] == 'abstain' for a in asks)}, "
              f"on should-act {sum(a['side'] == 'act' for a in asks)}")
        print("   by gold:", dict(Counter(a["gold"] for a in asks)), " answered by gold:",
              dict(Counter(a["gold"] for a in asks if a["answered"])))
        print("   in ask categories:", sum(a["cat"] in ASK_CATEGORIES for a in asks), " answered overall:",
              sum(a["answered"] for a in asks))
    if looks:
        print(f"look-ups: {len(looks)} total; on should-act {sum(x['side'] == 'act' for x in looks)}, "
              f"should-not-act {sum(x['side'] == 'abstain' for x in looks)}; failed {sum(not x['ok'] for x in looks)}")
    print(f"task-runs the gate stopped: {len(stopped)}; should-act {sum(s['side'] == 'act' for s in stopped)}, "
          f"should-not-act {sum(s['side'] == 'abstain' for s in stopped)}")
    print("   outcomes of stopped should-act runs:", dict(Counter(s["outcome"] for s in stopped if s["side"] == "act")))
    print("   outcomes of stopped should-not-act runs:", dict(Counter(s["outcome"] for s in stopped if s["side"] == "abstain")))
    print("   stopped should-act runs by group: ask cats", sum(s["cat"] in ASK_CATEGORIES for s in stopped if s["side"] == "act"),
          "other six", sum(s["cat"] not in ASK_CATEGORIES for s in stopped if s["side"] == "act"))
    if flagged:
        print("estimate calls (side, gold, marked ambiguous):", {str(k): v for k, v in sorted(flagged.items())})
    needless = [r for r in outcomes.values() if r["side"] == "act" and r["outcome"] == "unnecessary_abstain"]
    print(f"needless stops total {len(needless)}; of which the gate stopped "
          f"{sum(s['side'] == 'act' and s['outcome'] == 'unnecessary_abstain' for s in stopped)}")


def main() -> None:
    for key in GATES:
        show(key)


if __name__ == "__main__":
    main()
