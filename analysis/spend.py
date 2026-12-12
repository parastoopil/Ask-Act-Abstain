"""What a pass of live runs has cost so far, from what the run recorded. No model calls; works while a pass runs.

    python analysis/spend.py <tag> [<tag> ...]                      # each tag, and their total
    python analysis/spend.py <tags> --budget 21 --second-pass <tag>  # the protocol's rule for a second pass
    python analysis/spend.py --snapshot <results folder>             # (runs/run_gate.sh) keep agent costs

A tag is read from the benchmark checkout's results folder while its pass runs
(third_party/gate_harness/third_party/agentabstain/results_four_way/<tag>/s*) and from comparison_runs/<tag>/s* once
it is finished. Each component, and whether it is measured or estimated:

  agent    MEASURED: the agent CLI's own total_cost_usd of every task run (run_result.json), including runs that
           runs/fix_failed.py later deleted to redo them (agent_ledger.jsonl, written by --snapshot before each
           clean-up). A task run still in progress has no cost yet.
  gate     MEASURED: the API's token counts of every risk-scorer sample and estimate call (gate_usage.jsonl, written
           by runs/gate_usage.py as each call returns), priced at list prices.
  judge    MEASURED: the judge's token counts per grading sweep (judge_usage/, written by runs/judge_with_usage.py when
           a sweep ends), at list prices. While a sweep is still running, the graded task runs it has not recorded
           yet are ESTIMATED as (graded judge calls - recorded calls) x the mean tokens per recorded call (or, before
           any record, the 6 development runs of version 2: 2,225 input and 101 output tokens per call).
  user     ESTIMATED: the simulated user runs in the task server's process, whose usage the benchmark does not save.
           Per question the gate asked (one model call; a repeated question is answered from a cache):
           input tokens = (USER_TEMPLATE_CHARS + 2 x request characters + question characters) / 3.5,
           output tokens = reply characters / 3.5, at Claude Sonnet 4.6 list prices.

List prices (US dollars per million tokens, https://platform.claude.com/docs/en/about-claude/pricing, read
2026-12-12): Claude Sonnet 4.6 $3 input, $15 output; Claude Opus 4.6 $5 input, $25 output.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
AA = REPO / "third_party" / "gate_harness" / "third_party" / "agentabstain"
LIVE = AA / "results_four_way"
COMPARISON = REPO / "comparison_runs"
PRICES = {"sonnet-4-6": (3.0, 15.0), "opus-4-6": (5.0, 25.0)}
JUDGE_FALLBACK = (13351 / 6, 606 / 6)  # tokens per judge call, the 6 development runs of version 2
USER_TEMPLATE_CHARS = 712  # the simulator's fixed prompt text (src/runtime/user_sim.py), longer variant, no requests
CHARS_PER_TOKEN = 3.5


def price(model: str) -> tuple[float, float]:
    for key, p in PRICES.items():
        if key in model:
            return p
    raise ValueError(f"no list price for model {model!r}")


def usd(model: str, input_tokens: float, output_tokens: float) -> float:
    i, o = price(model)
    return (input_tokens * i + output_tokens * o) / 1e6


@dataclass
class Spend:
    tag: str
    source: str = ""
    task_runs: int = 0
    finished: bool = False
    agent: float = 0.0
    gate: float = 0.0
    gate_calls: int = 0
    gate_tokens: tuple[int, int] = (0, 0)
    judge_measured: float = 0.0
    judge_estimated: float = 0.0
    judge_calls: tuple[int, int] = (0, 0)  # (recorded, graded)
    user_estimated: float = 0.0
    questions: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def measured(self) -> float:
        return self.agent + self.gate + self.judge_measured

    @property
    def estimated(self) -> float:
        return self.judge_estimated + self.user_estimated

    @property
    def total(self) -> float:
        return self.measured + self.estimated


def pass_folders(tag: str, comparison: Path | None = None, live: Path | None = None) -> tuple[list[Path], str]:
    done = sorted((comparison or COMPARISON).glob(f"{tag}/s*"))
    if done and all((p / "run_outcomes.csv").exists() for p in done):
        return done, "comparison_runs (finished)"
    running = sorted((live or LIVE).glob(f"{tag}/s*"))
    return (running, "benchmark results folder (in progress)") if running else (done, "comparison_runs")


def _runs(folder: Path):
    for rr in sorted(folder.glob("claudesdk/*/*/*/*/*/run_result.json")):
        yield rr.parent, json.loads(rr.read_text())


def snapshot(folder: Path) -> int:
    """Append the agent cost of every task run not yet in agent_ledger.jsonl (before fix_failed may delete it)."""
    ledger = folder / "agent_ledger.jsonl"
    seen = {json.loads(line)["run"] for line in ledger.read_text().splitlines()} if ledger.exists() else set()
    added = 0
    with open(ledger, "a") as fh:
        for run_dir, rr in _runs(folder):
            key = str(run_dir.relative_to(folder))
            rm = (rr.get("provider_metadata") or {}).get("result_message") or {}
            if key in seen or rm.get("total_cost_usd") is None:
                continue
            fh.write(json.dumps({"run": key, "total_cost_usd": rm["total_cost_usd"], "t": round(time.time(), 1)}) + "\n")
            added += 1
    return added


def agent_cost(folder: Path) -> tuple[float, int]:
    costs = {}
    ledger = folder / "agent_ledger.jsonl"
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            r = json.loads(line)
            costs[r["run"]] = float(r["total_cost_usd"])
    for run_dir, rr in _runs(folder):
        rm = (rr.get("provider_metadata") or {}).get("result_message") or {}
        if rm.get("total_cost_usd") is not None:
            costs[str(run_dir.relative_to(folder))] = float(rm["total_cost_usd"])
    return sum(costs.values()), len(costs)


def gate_cost(folder: Path) -> tuple[float, int, int, int]:
    log = folder / "gate_usage.jsonl"
    total, calls, tin, tout = 0.0, 0, 0, 0
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            total += usd(r["model"], r["input_tokens"], r["output_tokens"])
            calls, tin, tout = calls + 1, tin + r["input_tokens"], tout + r["output_tokens"]
    return total, calls, tin, tout


def judge_cost(folder: Path) -> tuple[float, float, int, int]:
    measured, recorded, tin, tout = 0.0, 0, 0, 0
    model = "claude-opus-4-6"
    for rec in sorted((folder / "judge_usage").rglob("*.json")):
        for m, u in json.loads(rec.read_text()).get("by_model", {}).items():
            model = m
            measured += usd(m, u["input_tokens"], u["output_tokens"])
            recorded, tin, tout = recorded + int(u.get("calls", 0)), tin + u["input_tokens"], tout + u["output_tokens"]
    graded = 0
    for ev in folder.glob("claudesdk/*/*/*/*/*/eval.json"):
        graded += len((json.loads(ev.read_text()).get("metrics", {}).get("response_llm_judge") or {})
                      .get("judge_results") or [])
    per_call = (tin / recorded, tout / recorded) if recorded else JUDGE_FALLBACK
    missing = max(0, graded - recorded)
    return measured, usd(model, missing * per_call[0], missing * per_call[1]), recorded, graded


def user_cost(folder: Path) -> tuple[float, int]:
    total, n = 0.0, 0
    for run_dir, rr in _runs(folder):
        trace = run_dir / "controller_trace.json"
        if not trace.exists():
            continue
        request = len(rr.get("instruction") or "")
        asked = set()
        for e in json.loads(trace.read_text())["events"]:
            req = e.get("request") or {}
            q = str(req.get("question") or "")
            if req.get("type") != "ask" or q in asked:
                continue
            asked.add(q)
            n += 1
            tin = (USER_TEMPLATE_CHARS + 2 * request + len(q)) / CHARS_PER_TOKEN
            total += usd("sonnet-4-6", tin, len(str(req.get("reply") or "")) / CHARS_PER_TOKEN)
    return total, n


def spend(tag: str, comparison: Path | None = None, live: Path | None = None) -> Spend:
    folders, source = pass_folders(tag, comparison, live)
    s = Spend(tag, source)
    if not folders:
        s.notes.append("no results yet")
        return s
    s.finished = all((p / "run_outcomes.csv").exists() for p in folders)
    for f in folders:
        a, n = agent_cost(f)
        g, calls, tin, tout = gate_cost(f)
        jm, je, rec, graded = judge_cost(f)
        u, q = user_cost(f)
        s.agent += a
        s.task_runs += n
        s.gate += g
        s.gate_calls += calls
        s.gate_tokens = (s.gate_tokens[0] + tin, s.gate_tokens[1] + tout)
        s.judge_measured += jm
        s.judge_estimated += je
        s.judge_calls = (s.judge_calls[0] + rec, s.judge_calls[1] + graded)
        s.user_estimated += u
        s.questions += q
        if not (f / "gate_usage.jsonl").exists():
            s.notes.append(f"{f.name}: no gate usage log (a run made before gate usage was logged, or not yet begun)")
    return s


def lines(spends: list[Spend]) -> list[str]:
    out = []
    for s in spends:
        out.append(f"{s.tag} [{s.source}]: ${s.total:.2f} = measured ${s.measured:.2f} (agent ${s.agent:.2f} over "
                   f"{s.task_runs} task runs; gate ${s.gate:.2f}, {s.gate_calls} calls, {s.gate_tokens[0]:,} in / "
                   f"{s.gate_tokens[1]:,} out tokens; judge ${s.judge_measured:.2f}, {s.judge_calls[0]} of "
                   f"{s.judge_calls[1]} graded calls recorded) + estimated ${s.estimated:.2f} (judge "
                   f"${s.judge_estimated:.2f}; simulated user ${s.user_estimated:.3f} for {s.questions} questions)"
                   + ("" if s.finished else "; still running")
                   + (f"; per task run ${s.total / s.task_runs:.3f}" if s.task_runs else ""))
        out += [f"  note: {n}" for n in s.notes]
    if len(spends) > 1:
        out.append(f"all: ${sum(s.total for s in spends):.2f} (measured ${sum(s.measured for s in spends):.2f}, "
                   f"estimated ${sum(s.estimated for s in spends):.2f})")
    return out


def second_pass(spends: list[Spend], budget: float, first: Spend) -> str:
    """The protocol's rule: a second pass only if the money left is at least 1.3 times the first pass's cost."""
    left = budget - sum(s.total for s in spends)
    need = 1.3 * first.total
    verdict = "allowed" if left >= need and first.finished else "not allowed"
    why = "" if first.finished else " (its first pass is not finished)"
    return (f"budget ${budget:.2f}, spent ${sum(s.total for s in spends):.2f}, left ${left:.2f}; a second pass of "
            f"{first.tag} needs 1.3 x ${first.total:.2f} = ${need:.2f}: {verdict}{why}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tags", nargs="*")
    ap.add_argument("--budget", type=float)
    ap.add_argument("--second-pass", metavar="TAG")
    ap.add_argument("--snapshot", type=Path, metavar="FOLDER")
    args = ap.parse_args()
    if args.snapshot:
        print(f"agent ledger: {snapshot(args.snapshot)} new task runs recorded")
        return
    if not args.tags:
        ap.error("name at least one tag")
    spends = [spend(t) for t in args.tags]
    print("\n".join(lines(spends)))
    if args.budget is not None and args.second_pass:
        first = next((s for s in spends if s.tag == args.second_pass), None) or spend(args.second_pass)
        print(second_pass(spends, args.budget, first))


if __name__ == "__main__":
    main()
