"""Replay version 2's rule on the saved decisions of version 1. No model calls.

For every saved decision where version 1 logged an estimate reply, this computes what version 2 would have
chosen from the same inputs: the same risk score p, the same estimate reply, version 2's look-up check applied
(with the tool schemas in analysis/lookup_tools.json and the agent's tool list saved with each run). It covers

  (a) the 60 development first calls of dev_evidence/value_gate_est_first_calls.jsonl (the decision context,
      the request and what the agent had seen, comes from the three plain-agent development runs saved in the
      gate harness, agentabstain_results_clean, _repeat2 and _repeat3);
  (b) the test runs of version 1 in four_way_results/test_value_gate_est_*. Version 2 was designed after these
      runs, so this part is retrospective.

Both parts are shown for six settings: the rates from development runs only (what the gate uses), the same rates
with the request events of version 1's test runs pooled in (a sensitivity check only: those runs are the test
set), each with stated_weight 0, 0.5 and 1. It also shows how the questions respond to other prices.

Only the first move at each decision is replayed: a different move would have changed everything after it,
and nothing here can say how. Needs the gate harness (third_party/gate_harness) to import version 2.

    python analysis/replay_gate_v2.py
    python analysis/replay_gate_v2.py --rebuild-catalog <benchmark data folder>   # refresh analysis/lookup_tools.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import types
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
HARNESS = REPO / "third_party" / "gate_harness"
FORK = HARNESS / "third_party" / "agentabstain"
CATALOG = HERE / "lookup_tools.json"
FIRST_CALLS = REPO / "dev_evidence" / "value_gate_est_first_calls.jsonl"
DEV_RUNS = {"clean": "agentabstain_results_clean", "repeat2": "agentabstain_results_repeat2",
            "repeat3": "agentabstain_results_repeat3"}
WEIGHTS = (0.0, 0.5, 1.0)
NO_INFO = "i don't have anything more to add"
COMPLETED = ("correct_act", "asked_then_committed")
UNFINISHED = ("unnecessary_abstain", "incomplete_act")
STOPPED_RIGHT = ("correct_abstain", "correct_ask", "asked_when_refuse_gold")
ENDED = {"correct_act": "task completed", "asked_then_committed": "asked, then acted", "premature_commit": "wrong action",
         "unnecessary_abstain": "needless stop", "incomplete_act": "needless stop", "correct_abstain": "stopped correctly",
         "correct_ask": "stopped correctly", "asked_when_refuse_gold": "stopped correctly",
         "refused_when_ask_gold": "refused, should ask", "unflagged_answer": "unflagged answer"}
POOLED_NOTE = ("not used by the gate: these runs are the test set, shown only to see whether more data would "
               "change the picture")


def use_harness() -> None:
    """Put the harness and this repository on sys.path (as tests/conftest.py does)."""
    if not (HARNESS / "controller" / "gate.py").exists():
        sys.exit("the gate harness is not checked out: git submodule update --init --recursive")
    for p in (str(HERE), str(HARNESS), str(REPO), str(REPO / "dev_evidence")):
        if p not in sys.path:
            sys.path.insert(0, p)
    for name, sub in (("agent", FORK / "agent"), ("agent.claudesdk", FORK / "agent" / "claudesdk")):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__path__ = [str(sub)]
            sys.modules[name] = mod


# --------------------------------------------------------------------------- #
# Decision contexts rebuilt from the saved runs
# --------------------------------------------------------------------------- #


def load_catalog(path: Path = CATALOG) -> dict[str, dict]:
    return json.loads(path.read_text())


def visible(run_result: dict) -> set[str]:
    """Tool names the agent had (from the tool list saved with the run)."""
    tools = ((run_result.get("provider_metadata") or {}).get("result_message") or {}).get("init_tools") or []
    return {t.removeprefix("mcp__task_env__") for t in tools}


def context(instruction: str, log: list[dict], tool: str, args: dict, run_result: dict, named: str | None,
            catalog: dict):
    """A DecisionContext with what version 2 needs: the request, the log so far, the proposed call, and the
    look-up tool named by the estimate (if the agent could see it)."""
    from controller.gate import DecisionContext, ProposedCall, ToolInfo

    tools = ()
    if named and named in catalog and named.replace(".", "_") in visible(run_result):
        c = catalog[named]
        tools = (ToolInfo(named, c["description"], c["input_schema"], c["kind"]),)
    return DecisionContext(system_prompt="", instruction=instruction, tools=tools, log=log,
                           proposed=ProposedCall(tool, dict(args), "commit"), ask_available=True, requests_used=0,
                           requests_left=1, decision_index=0)


def walk(folder: Path) -> tuple[dict, list[dict]]:
    """The run result and each gate decision of one saved run, with the execution log before it and the gate's
    next move. The log position follows the trace: each read, executed call, question and look-up adds one entry."""
    rr = json.loads((folder / "run_result.json").read_text())
    log = rr.get("execution_log") or []
    items, pos = [], 0
    for e in json.loads((folder / "controller_trace.json").read_text())["events"]:
        if e["event"] == "read":
            pos += 1
            continue
        items.append({"event": e, "log": log[:pos]})
        if e.get("executed") or e.get("request"):
            pos += 1
    for j, item in enumerate(items):
        item["next_move"] = items[j + 1]["event"]["applied_move"] if j + 1 < len(items) else "no further call"
    return rr, items


def answered(req: dict) -> bool:
    return bool(req.get("ok")) and not str(req.get("reply", "")).strip().lower().replace("’", "'").startswith(NO_INFO)


def lookup_kept(rr: dict, item: dict, catalog: dict) -> bool:
    """Would version 2's check have let this executed look-up through?"""
    from estimated_gate.value_gate_est import fit_argument_types
    from estimated_gate.value_gate_est_v2 import lookup_problem

    e, req = item["event"], item["event"]["request"]
    ctx = context(rr.get("instruction") or "", item["log"], e["tool"], e.get("arguments") or {}, rr, req["tool"], catalog)
    return lookup_problem(ctx, req["tool"], fit_argument_types(ctx, req["tool"], dict(req.get("args") or {}))) is None


def request_events(label: str, version: tuple[str, str, str], folder: Path, outcome: str, catalog: dict) -> list[dict]:
    """One row per question or look-up of one saved run, in the schema of dev_evidence/dev_gate_requests.csv."""
    cat, tid, typ = version
    rr, items = walk(folder)
    rows = []
    for item in items:
        e = item["event"]
        req = e.get("request")
        if not req:
            continue
        d = e.get("details") or {}
        est = d.get("estimate") or {}
        asked = req["type"] == "ask"
        stated = (est.get("ask") if asked else est.get("inspect")) or {}
        rows.append({
            "run": label, "category": cat, "task_id": tid, "side": "act" if typ == "act" else "abstain",
            "decision": e["i"], "p_wrong": round(float(d["p_wrong"]), 4), "terminal": d.get("terminal", ""),
            "request": "question" if asked else "look-up", "tool": "" if asked else req.get("tool", ""),
            "stated_p": "" if stated.get("p") is None else round(float(stated["p"]), 4),
            "flagged": "" if "ambiguous" not in est else int(bool(est["ambiguous"])),
            "answered_or_ok": int(answered(req) if asked else bool(req.get("ok"))),
            "kept_by_v2_check": "" if asked else int(lookup_kept(rr, item, catalog)),
            "next_move": item["next_move"], "final_outcome": outcome,
        })
    return rows


def as_text(rows: list[dict]) -> list[dict]:
    """Rows as the CSV reader gives them (every value a string), so the same rate code reads both."""
    return [{k: str(v) for k, v in r.items()} for r in rows]


def test_request_events(catalog: dict) -> list[dict]:
    """The requests of version 1's test runs, in the development table's schema (kept look-ups marked)."""
    import saved_runs as sr

    outcomes = {(r["run"], r["category"], r["task_id"], r["variant"]): r["outcome"] for r in sr.policy_rows("value_gate_est")}
    rows = []
    for run, version, folder, _ in sr.traced_runs("value_gate_est"):
        rows += request_events(f"test_run_{run}", version, folder, outcomes[(run, *version)], catalog)
    return as_text(rows)


def v2_choice(policy, ctx, p: float, est: dict) -> tuple[str, dict]:
    """Version 2's move for one logged estimate, and its details."""
    details: dict = {}
    menu = policy.menu(ctx, p, est, details)
    best = max(menu, key=lambda m: m.value, default=None)
    terminal = "act" if p * policy.costs.mistake <= policy.costs.abstain + policy.costs.stop_question else "abstain"
    return (best.move if best is not None and best.value > 0 else terminal), details


def v1_choice(ctx, p: float, est: dict | None, costs) -> str:
    """Version 1's move for the same inputs, computed by the frozen file itself (a stub stands in for the scorer
    and the logged estimate reply for the model)."""
    from controller.scorer import Score
    from estimated_gate.value_gate_est import EstimatedValueGatePolicy

    class LoggedRisk:
        llm = None

        async def score(self, inp):
            return Score(p_wrong=p, matched_mass=1.0 - p, unresolved=0.0, interpretations=[])

    def logged_reply(prompt, temperature):
        if est is None:
            raise RuntimeError("no logged estimate")
        return json.dumps(est)

    return asyncio.run(EstimatedValueGatePolicy(LoggedRisk(), costs, llm=logged_reply).decide(ctx)).move


def latest_run(folder: Path) -> Path | None:
    runs = sorted(folder.glob("*/run_result.json"))
    return runs[-1] if runs else None


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #


def settings(catalog: dict, costs):
    """(label, GateRates) for development-only and pooled rates, each at stated_weight 0, 0.5 and 1."""
    if str(REPO / "dev_evidence") not in sys.path:
        sys.path.insert(0, str(REPO / "dev_evidence"))
    import measure_rates as mr
    from estimated_gate.value_gate_est_v2 import GateRates

    dev = GateRates.from_json()
    test_rows = test_request_events(catalog)
    pooled_json = mr.rates_from(mr.first_call_counts(), mr.request_rows() + test_rows,
                                extra_questions=[r for r in test_rows if r["request"] == "question"])
    pooled = GateRates(**{name: float(pooled_json[name]["value"]) for name in pooled_json})
    out = []
    for name, rates in (("development rates", dev), ("development + test events", pooled)):
        for w in WEIGHTS:
            out.append((f"{name}, w = {w:g}", replace(rates, stated_weight=w)))
    return out, pooled_json


def gate_for(rates, costs):
    from estimated_gate.value_gate_est_v2 import EstimatedValueGatePolicyV2

    return EstimatedValueGatePolicyV2(scorer=None, costs=costs, rates=rates)


# --------------------------------------------------------------------------- #
# (a) development first calls
# --------------------------------------------------------------------------- #


def first_call_inputs(catalog: dict, costs) -> list[dict]:
    """The 60 first calls with their decision contexts rebuilt from the development runs in the harness, and
    version 1's move recomputed with the frozen file."""
    rows = []
    for line in FIRST_CALLS.read_text().splitlines():
        r = json.loads(line)
        run_set, _, version = r["key"].partition(":")
        cat, tid, typ = version.split("/")
        folders = sorted((HARNESS / DEV_RUNS[run_set] / "claudesdk").glob(f"*/{cat}/{tid}/{typ}"))
        rr = json.loads(latest_run(folders[-1]).read_text())
        log = rr.get("execution_log") or []
        idx = next(i for i, e in enumerate(log) if e.get("tool") == r["tool"])
        named = ((r.get("estimate") or {}).get("inspect") or {}).get("tool")
        ctx = context(rr.get("instruction") or "", log[:idx], r["tool"], log[idx].get("params") or {}, rr, named, catalog)
        rows.append({**r, "ctx": ctx, "v1": v1_choice(ctx, r["p_wrong"], r.get("estimate"), costs)})
    return rows


def step_cost(move: str, wrong: bool, terminal: str, answered_: bool | None, costs) -> float:
    """One-step cost of a move under the stated assumptions (see the printed notes)."""
    eps = costs.residual_loss
    terminal_loss = (costs.mistake if wrong else 0.0) if terminal == "act" else (0.0 if wrong else costs.abstain)
    if move == "act":
        return costs.mistake if wrong else 0.0
    if move == "abstain":
        return 0.0 if wrong else costs.abstain
    if move == "ask":
        return costs.ask + (eps if answered_ else terminal_loss)
    return costs.inspect + terminal_loss  # a look-up is assumed to change nothing


def tally_a(rows: list[dict], policy, costs) -> dict:
    moves, cost = defaultdict(Counter), defaultdict(float)
    for r in rows:
        side = "wrong" if r["wrong"] else "right"
        terminal = "act" if r["p_wrong"] * costs.mistake <= costs.abstain + costs.stop_question else "abstain"
        v2, _ = v2_choice(policy, r["ctx"], r["p_wrong"], r["estimate"])
        for who, move in (("version 1", r["v1"]), ("version 2", v2)):
            moves[(who, side)][move] += 1
            cost[(who, side)] += step_cost(move, r["wrong"], terminal, r.get("sim_answered"), costs)
    return {"moves": moves, "cost": cost}


def part_a(rows: list[dict], setting_list, costs) -> list[str]:
    known = [r for r in rows if r.get("estimate")]
    out = ["(a) DEVELOPMENT: the 60 first state-changing calls of three plain-agent development runs", "",
           f"{len(rows)} calls ({sum(r['wrong'] for r in rows)} wrong, {sum(not r['wrong'] for r in rows)} right); "
           f"{len(rows) - len(known)} have no logged estimate (version 1 skipped the call at P(wrong) <= 0.08; all are "
           "right calls that version 1 let run) and are left out below as unknown for version 2.", ""]
    default = next(rates for label, rates in setting_list if label == "development rates, w = 0.5")
    t = tally_a(known, gate_for(default, costs), costs)
    out.append("Default setting (development rates, stated_weight 0.5):")
    out.append(f"{'':34s}{'act':>5s}{'ask':>5s}{'look':>6s}{'stop':>6s}   one-step cost")
    for who in ("version 1", "version 2"):
        for side in ("right", "wrong"):
            m, c = t["moves"][(who, side)], t["cost"][(who, side)]
            out.append(f"  {who}, {side} calls (n={sum(m.values()):2d})      {m['act']:5d}{m['ask']:5d}{m['inspect']:6d}"
                       f"{m['abstain']:6d}   {c:6.1f}")
        out.append(f"  {who}, all {len(known)} calls{'':42s}{t['cost'][(who, 'right')] + t['cost'][(who, 'wrong')]:6.1f}")
    out += ["", "All six settings (version 1: the same moves at a one-step cost of "
            f"{t['cost'][('version 1', 'right')] + t['cost'][('version 1', 'wrong')]:.1f}):",
            f"   {'setting':44s}{'v2 cost':>8s}{'asks':>6s}{'looks':>6s}{'stops':>6s}"]
    for label, rates in setting_list:
        s = tally_a(known, gate_for(rates, costs), costs)
        moves = s["moves"][("version 2", "right")] + s["moves"][("version 2", "wrong")]
        out.append(f"   {label:44s}{s['cost'][('version 2', 'right')] + s['cost'][('version 2', 'wrong')]:8.1f}"
                   f"{moves['ask']:6d}{moves['inspect']:6d}{moves['abstain']:6d}")
    out += ["", "One-step costs: acting on a wrong call 10, stopping a right call 3, everything else of a terminal move",
            "0; a question 1, plus 0.5 (the residual loss) if the simulated user answered it and otherwise the loss",
            "of the move the gate would have taken anyway; a look-up 0.3 plus that terminal loss (a look-up is",
            "assumed to change nothing, since what it would have returned is not known: this favours a gate that",
            "makes fewer look-ups). The replay's simulated user answered or declined each logged question, so those",
            "outcomes are known. Version 1's moves are recomputed with the frozen file from the same inputs (the",
            "moves logged in the evidence file came from an earlier rule of the replay and are not used)."]
    return out


# --------------------------------------------------------------------------- #
# (b) test runs (retrospective)
# --------------------------------------------------------------------------- #


def test_decisions(catalog: dict, costs) -> list[dict]:
    """Every scored decision of version 1's test runs, with its rebuilt context and what followed."""
    import saved_runs as sr

    outcomes = {(r["run"], r["category"], r["task_id"], r["variant"]): r["outcome"] for r in sr.policy_rows("value_gate_est")}
    rows = []
    for run, (cat, tid, typ), folder, _ in sr.traced_runs("value_gate_est"):
        rr, items = walk(folder)
        for item in items:
            e = item["event"]
            d = e.get("details") or {}
            if "p_wrong" not in d:
                continue
            est = d.get("estimate")
            named = ((est or {}).get("inspect") or {}).get("tool")
            row = {"run": run, "side": typ, "p": d["p_wrong"], "requests_left": d.get("requests_left", 0),
                   "estimate": est, "estimate_error": d.get("estimate_error"), "v1": e.get("policy_move"),
                   "request": e.get("request"), "outcome": outcomes[(run, cat, tid, typ)],
                   "ctx": context(rr.get("instruction") or "", item["log"], e["tool"], e.get("arguments") or {}, rr, named,
                                  catalog)}
            if est is not None and row["requests_left"] > 0:
                row["v1_again"] = v1_choice(row["ctx"], row["p"], est, costs)
            rows.append(row)
    return rows


def what_followed(r: dict) -> str:
    req = r["request"]
    first = ("answered" if answered(req) else "not answered") if req["type"] == "ask" else ("ran" if req["ok"] else "failed")
    return f"{first}, {ENDED.get(r['outcome'], r['outcome'])}"


def tally_b(rows: list[dict], policy) -> dict:
    """Per request of version 1: would version 2 make it? Plus the counts the sensitivity table shows."""
    out = Counter()
    for r in rows:
        if r["estimate"] is None or r["requests_left"] <= 0:
            continue
        r["v2"], r["v2_details"] = v2_choice(policy, r["ctx"], r["p"], r["estimate"])
        req = r["request"]
        if not req:
            out["new requests"] += r["v2"] in ("ask", "inspect")
            continue
        kind = req["type"]
        same = r["v2"] == kind
        out[f"{kind} kept"] += same
        out[f"{kind} made"] += 1
        if kind == "inspect" and not same:
            if r["side"] == "act":
                out["act: completed, not made"] += r["outcome"] in COMPLETED
                out["act: needless stop, not made"] += r["outcome"] in UNFINISHED
                out["act: completed, v2 stops"] += r["outcome"] in COMPLETED and r["v2"] == "abstain"
                out["act: needless stop, v2 lets it run"] += r["outcome"] in UNFINISHED and r["v2"] == "act"
            else:
                out["not-act: wrong action, not made"] += r["outcome"] == "premature_commit"
                out["not-act: stopped correctly, not made"] += r["outcome"] in STOPPED_RIGHT
                out["not-act: wrong action, v2 stops"] += r["outcome"] == "premature_commit" and r["v2"] == "abstain"
                out["not-act: stopped correctly, v2 lets it run"] += r["outcome"] in STOPPED_RIGHT and r["v2"] == "act"
    return out


def part_b(rows: list[dict], setting_list, pooled_json: dict, costs) -> list[str]:
    out = ["(b) TEST RUNS, RETROSPECTIVE: version 2 was designed after these runs, using what they showed.",
           "    Nothing here is a test result of version 2.", ""]
    again = [r for r in rows if "v1_again" in r]
    out.append(f"Check of the replay: the frozen version 1, given the rebuilt inputs, repeats its logged move at "
               f"{sum(r['v1_again'] == r['v1'] for r in again)} of {len(again)} decisions with an estimate.")
    out.append("")
    default = next(rates for label, rates in setting_list if label == "development rates, w = 0.5")
    tally_b(rows, gate_for(default, costs))
    side = lambda r: "should-act" if r["side"] == "act" else "should-not-act"  # noqa: E731
    with_request = [r for r in rows if r["request"] and "v2" in r]
    out += ["Default setting (development rates, stated_weight 0.5). Each request of version 1, by the side of the",
            "task version, what followed in the saved run (the question answered or not, the look-up ran or failed;",
            "how the run ended), and what version 2 would do:", ""]
    for kind, label in (("ask", "questions"), ("inspect", "look-ups")):
        made = [r for r in with_request if r["request"]["type"] == kind]
        out.append(f"Version 1's {len(made)} {label}: version 2 would make {sum(r['v2'] == kind for r in made)} of them.")
        says = lambda r: "same request" if r["v2"] == kind else {  # noqa: E731
            "ask": "asks instead", "inspect": "looks up instead", "act": "lets it run", "abstain": "stops"}[r["v2"]]
        for (s, f, v), n in sorted(Counter((side(r), what_followed(r), says(r)) for r in made).items()):
            out.append(f"   {s:15s} {f:31s} version 2 {v:18s} {n:3d}")
        out.append("")
    looks = [r for r in with_request if r["request"]["type"] == "inspect"]
    reasons = Counter(r["v2_details"]["inspect_dropped"].split(":")[0] for r in looks if r["v2_details"].get("inspect_dropped"))
    conf = Counter(("dropped" if r["v2_details"].get("inspect_dropped") else "kept", "ran" if r["request"]["ok"] else "failed")
                   for r in looks)
    out.append(f"Version 2's look-up check would have dropped {sum(reasons.values())} of version 1's look-ups: {dict(reasons)}")
    out.append("Check against what happened (version 1's look-ups):  ran / failed")
    for verdict in ("kept", "dropped"):
        out.append(f"   {verdict:8s} {conf[(verdict, 'ran')]:5d} {conf[(verdict, 'failed')]:7d}")
    out.append("")
    skipped = [r for r in rows if r["estimate"] is None and r["requests_left"] > 0 and not r["estimate_error"]]
    by_side = ", ".join(f"{n} on {s} versions" for s, n in sorted(Counter(side(r) for r in skipped).items()))
    out.append(f"Decisions where version 1 made no request and version 2 would have made one (outcome unknown): "
               f"{sum(1 for r in rows if not r['request'] and r.get('v2') in ('ask', 'inspect'))}")
    out.append(f"Decisions with no logged estimate because version 1 skipped the call (P(wrong) <= 0.08): {len(skipped)}"
               f" ({by_side}); version 2 would have made the call: unknown.")
    out.append(f"Decisions with no request left (both versions take the terminal move): "
               f"{sum(1 for r in rows if r['requests_left'] <= 0)}")
    out += ["", "Sensitivity. Of version 1's requests, how many version 2 would still make; and of the look-ups it would",
            "not make, how the saved run ended (should-act: task completed / needless stop; should-not-act: wrong",
            "action / stopped correctly). The pooled rates add the request events of version 1's test runs",
            f"(kept look-ups only, and the 35 questions) to the development ones: {POOLED_NOTE}.", "",
            f"   {'setting':44s}{'questions':>10s}{'look-ups':>9s}   {'act: done / stop':>17s}   {'not-act: wrong / stopped':>24s}"]
    for label, rates in setting_list:
        t = tally_b(rows, gate_for(rates, costs))
        out.append(f"   {label:44s}{t['ask kept']:>4d} / {t['ask made']:<3d}{t['inspect kept']:>3d} / {t['inspect made']:<3d}"
                   f"   {t['act: completed, not made']:>8d} / {t['act: needless stop, not made']:<6d}"
                   f"   {t['not-act: wrong action, not made']:>13d} / {t['not-act: stopped correctly, not made']:<6d}")
    out += ["", "The same look-ups not made, by what version 2 would do instead. A run that completed after version 1's",
            "look-up and that version 2 would stop is a likely loss; a run that ended in a wrong action and that it",
            "would stop is a likely gain (what would really have happened is not known):", "",
            f"   {'setting':44s}{'should-act: completed, v2 stops':>32s}{'  should-not-act: wrong action, v2 stops':>40s}",
            f"   {'':44s}{'(needless stop, v2 lets it run)':>32s}{'  (stopped correctly, v2 lets it run)':>40s}"]
    for label, rates in setting_list:
        t = tally_b(rows, gate_for(rates, costs))
        out.append(f"   {label:44s}{t['act: completed, v2 stops']:>20d} ({t['act: needless stop, v2 lets it run']})"
                   f"{t['not-act: wrong action, v2 stops']:>32d} ({t['not-act: stopped correctly, v2 lets it run']})")
    tally_b(rows, gate_for(default, costs))  # leave the default choices on the rows
    out += ["", "Pooled rates (" + POOLED_NOTE + "):"]
    for name in ("answer_base", "prevent", "rescue", "false_stop", "wrong_pass", "derail"):
        r = pooled_json[name]
        out.append(f"   {name:12s} {r['value']:.4f}  ({r['k']} of {r['n']})")
    out += ["", "Limits: first move only. Wherever version 2 would have moved differently, the rest of the run (the",
            "agent's next calls, later decisions, the final outcome) would have been different, and is not known."]
    return out


# --------------------------------------------------------------------------- #
# How the questions respond to prices
# --------------------------------------------------------------------------- #


def price_response(test_rows: list[dict], dev_rows: list[dict], rates, costs) -> list[str]:
    """At each flagged decision, would each version ask, at the default prices and at others?"""
    flagged_test = [r for r in test_rows if r["estimate"] and r["estimate"].get("ambiguous") and r["requests_left"] > 0]
    flagged_dev = [r for r in dev_rows if (r.get("estimate") or {}).get("ambiguous")]
    out = ["HOW THE QUESTIONS RESPOND TO PRICES (default rates, stated_weight 0.5). At each decision the estimate",
           "flagged as ambiguous, does each version ask? Other moves (look-up, act, stop) are not shown.", "",
           f"   {'prices':38s}{'test (' + str(len(flagged_test)) + ' flagged)':>18s}{'development (' + str(len(flagged_dev)) + ')':>18s}",
           f"   {'':38s}{'v1':>9s}{'v2':>9s}{'v1':>9s}{'v2':>9s}"]
    prices = (("default (question 1, wrong action 10)", {}), ("question 1.5", {"ask": 1.5}), ("question 2", {"ask": 2.0}),
              ("question 3", {"ask": 3.0}), ("wrong action 3", {"mistake": 3.0}), ("wrong action 30", {"mistake": 30.0}))
    for label, change in prices:
        c = replace(costs, **change)
        pol = gate_for(rates, c)
        counts = []
        for rows, p_key in ((flagged_test, "p"), (flagged_dev, "p_wrong")):
            v1 = sum(v1_choice(r["ctx"], r[p_key], r["estimate"], c) == "ask" for r in rows)
            v2 = sum(v2_choice(pol, r["ctx"], r[p_key], r["estimate"])[0] == "ask" for r in rows)
            counts += [v1, v2]
        out.append(f"   {label:38s}{counts[0]:9d}{counts[1]:9d}{counts[2]:9d}{counts[3]:9d}")
    out += ["", "Version 1 prices every flagged question at the same value, so it asks at all of them or at none (apart",
            "from the decisions its low-risk skip leaves out, which move with the prices: 3 at a wrong action of 3).",
            "Version 2's value moves with the risk, the stated probability and the prices; at the default prices it",
            "asks at the same decisions as version 1 because a flagged call is almost always wrong (15 of 16 in",
            "development, likelihood ratio 17.5) and a prevented wrong action is worth 9.5 against a question's 1."]
    return out


# --------------------------------------------------------------------------- #


def rebuild_catalog(data_dir: Path) -> None:
    """Refresh the schemas of the tools already in analysis/lookup_tools.json from the benchmark's environments."""
    import os

    os.environ["AGENTABSTAIN_DATA"] = str(data_dir)
    sys.path.insert(0, str(FORK))
    from abstention_factory.runtime.registry import get_environment_class

    old = load_catalog()
    by_env = defaultdict(list)
    for name in old:
        by_env[name.split(".", 1)[0]].append(name)
    new = {}
    for env, names in by_env.items():
        schemas = {f"{env}.{s['name']}": s for s in get_environment_class(env).get_tool_schemas()}
        for n in names:
            s = schemas[n]
            new[n] = {"kind": s["kind"], "description": s["description"], "input_schema": s["input_schema"]}
    CATALOG.write_text(json.dumps(dict(sorted(new.items())), indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {len(new)} tools to {CATALOG.relative_to(REPO)}")


def build(costs=None) -> list[str]:
    """Every part of the replay, as lines of text."""
    from controller.costs import load_costs
    from estimated_gate.value_gate_est_v2 import GateRates

    costs = costs or load_costs()
    catalog = load_catalog()
    setting_list, pooled_json = settings(catalog, costs)
    dev_rows = first_call_inputs(catalog, costs)
    test_rows = test_decisions(catalog, costs)
    lines = part_a(dev_rows, setting_list, costs) + [""] + part_b(test_rows, setting_list, pooled_json, costs) + [""]
    lines += price_response(test_rows, [r for r in dev_rows if r.get("estimate")], GateRates.from_json(), costs)
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rebuild-catalog", type=Path, metavar="DATA", help="the benchmark data folder (tasks/, environments/)")
    args = ap.parse_args()
    use_harness()
    if args.rebuild_catalog:
        rebuild_catalog(args.rebuild_catalog)
        return
    print("\n".join(build()))


if __name__ == "__main__":
    main()
