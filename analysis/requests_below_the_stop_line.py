"""Requests (questions and look-ups) the estimated value gate made, split by what the gate would have done
without them: let the call run (P(wrong) at or below the stop line) or stop it. Also what the gate decided
at the next state-changing call of the same run (usually the agent re-issuing the call). Reads the gate
traces of the saved runs; no model calls.

    python analysis/requests_below_the_stop_line.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from saved_runs import decisions, traced_runs  # noqa: E402


def show(key: str = "value_gate_est") -> None:
    by_terminal, after = Counter(), Counter()
    for run, (cat, tid, typ), folder, ev in traced_runs(key):
        dec = decisions(folder)
        for i, e in enumerate(dec):
            req = e.get("request")
            if not req:
                continue
            terminal = (e.get("details") or {}).get("terminal")
            by_terminal[(typ, req["type"], "would have " + ("run" if terminal == "act" else "stopped"))] += 1
            nxt = dec[i + 1]["applied_move"] if i + 1 < len(dec) else "no further call"
            after[(typ, req["type"], terminal, nxt)] += 1
    print(key)
    print("   requests by side, type, terminal move without the request:", {" | ".join(k): v for k, v in sorted(by_terminal.items())})
    print("   next gate decision after a request:", {" | ".join(map(str, k)): v for k, v in sorted(after.items())})
    total = sum(by_terminal.values())
    below = sum(v for k, v in by_terminal.items() if k[2] == "would have run")
    print(f"   requests made where the gate would otherwise have let the call run: {below} of {total}")


def main() -> None:
    show("value_gate_est")


if __name__ == "__main__":
    main()
