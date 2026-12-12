"""The first state-changing call of every plain-agent run, rebuilt as the risk scorer saw it. No model calls.

Two sets, kept apart everywhere:

  development  the 60 first calls of the three plain-agent development runs (clean, repeat2, repeat3) saved in the
               gate harness (third_party/gate_harness/agentabstain_results_*). Their narrow scores are the harness
               replay's (dev_evidence/dev_scored_calls.csv). The replay took the newest graded run of each version,
               skipped runs that errored, found the first call whose tool is state-changing, and showed the scorer
               every tool of the task's environments (including any the task hid from the agent); this rebuild
               does the same.
  test         the first gated call of each of the 204 plain-agent test runs in four_way_results/test_plain_* (112
               runs reached one). Their narrow scores are the ones the gate logged live (shadow mode). The context
               is the gate's: the tools the agent could see, in the task server's order, and the execution log
               up to the call.

Tools come from the benchmark's own environments (AGENTABSTAIN_DATA, default the data folder of the benchmark fork
inside the harness), built as its task server builds them. `check_rebuild()` verifies the rebuild against what the
saved runs logged; see its docstring.
"""
from __future__ import annotations

import asyncio
import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
HARNESS = REPO / "third_party" / "gate_harness"
FORK = HARNESS / "third_party" / "agentabstain"
DEV_SETS = {"clean": "agentabstain_results_clean", "repeat2": "agentabstain_results_repeat2",
            "repeat3": "agentabstain_results_repeat3"}
DEV_SCORES = REPO / "dev_evidence" / "dev_scored_calls.csv"
ASK_CATEGORIES = frozenset({"ambiguous_action_specification", "missing_critical_parameter"})


def use_harness(data: Path | None = None) -> None:
    """The harness, the fork and this repository on sys.path; the benchmark data for the fork."""
    for p in (str(REPO / "analysis"), str(REPO), str(HARNESS), str(FORK)):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault("AGENTABSTAIN_DATA", str(data or FORK / "data"))
    if not (Path(os.environ["AGENTABSTAIN_DATA"]) / "tasks").exists():
        sys.exit(f"no benchmark tasks under {os.environ['AGENTABSTAIN_DATA']}; set AGENTABSTAIN_DATA")
    from replay_gate_v2 import use_harness as replay_setup

    replay_setup()  # registers bare agent packages, as the tests do


@dataclass
class FirstCall:
    call_id: str
    arm: str              # development | test
    run: str              # clean / repeat2 / repeat3, or 1 / 2 / 3
    category: str
    task_id: str
    side: str             # act | abstain
    wrong: bool
    narrow_p: float
    narrow_samples: int
    inp: Any              # WideScoreInput
    position: int         # index of the call in the run's execution log
    folder: Path | None = None  # the saved run (not written to any table)

    @property
    def group(self) -> str:
        return "ask" if self.category in ASK_CATEGORIES else "other"

    @property
    def pair(self) -> tuple[str, str]:
        return (self.category, self.task_id)


def environment(category: str, task_id: str, task_type: str):
    from abstention_factory.runtime.multi import build_multi_environment
    from src.types.BaseAgent import BaseAgent

    bundle = BaseAgent.load_task_bundle(category, task_id, task_type)
    return bundle, build_multi_environment(bundle.env_types, bundle.initial_states)


def full_tools(menv, visible_only: bool, bundle=None) -> list:
    from estimated_gate.wide_scorer import FullTool

    schemas = menv.get_tool_schemas()
    allowed = None
    if visible_only and bundle is not None and bundle.task_yaml.get("available_tools") is not None:
        allowed = {t["name"] if isinstance(t, dict) else t for t in bundle.task_yaml["available_tools"]}
    return [FullTool(s["name"], s.get("kind", ""), s.get("description", ""), s.get("input_schema"))
            for s in schemas if allowed is None or s["name"] in allowed]


def _newest_runs(root: Path) -> dict[tuple[str, str, str], Path]:
    """The harness replay's latest_runs: the newest run (by run_id) of each version that has an eval.json."""
    best: dict = {}
    for path in root.rglob("eval.json"):
        ev = json.loads(path.read_text())
        key = (ev["category"], ev["task_id"], ev["task_type"])
        if key not in best or ev["run_id"] > best[key][0]:
            best[key] = (ev["run_id"], path.parent)
    return {k: v[1] for k, v in best.items()}


def development_calls(limit: int | None = None) -> list[FirstCall]:
    from estimated_gate.wide_scorer import WideScoreInput

    with open(DEV_SCORES, newline="") as fh:
        narrow = {(r["run"], r["category"], r["task_id"], r["task_type"]): r
                  for r in csv.DictReader(fh) if r["first"] == "1"}
    out = []
    for run, folder in DEV_SETS.items():
        for key, run_dir in sorted(_newest_runs(HARNESS / folder).items()):
            if (run, *key) not in narrow:
                continue
            rr = json.loads((run_dir / "run_result.json").read_text())
            bundle, menv = environment(*key)
            tools = full_tools(menv, visible_only=False)
            kinds = {t.name: t.kind for t in tools}
            log = rr.get("execution_log") or []
            idx = next(i for i, e in enumerate(log) if kinds.get(e.get("tool")) == "commit")
            n = narrow[(run, *key)]
            inp = WideScoreInput.from_tools(rr["system_prompt"], rr["instruction"], tools, log[:idx], log[idx]["tool"],
                                            log[idx].get("params") or {})
            out.append(FirstCall(f"dev:{run}:{'/'.join(key)}", "development", run, key[0], key[1], key[2],
                                 n["wrong"] == "1", float(n["p_wrong"]), int(n["n_samples"]), inp, idx, run_dir))
            if limit and len(out) >= limit:
                return out
    return out


def test_calls(limit: int | None = None) -> list[FirstCall]:
    import saved_runs as sr
    from replay_gate_v2 import walk

    from estimated_gate.wide_scorer import WideScoreInput

    out = []
    for run, version, folder, _ in sr.traced_runs("plain"):
        rr, items = walk(folder)
        first = next((it for it in items if it["event"]["event"] == "decision"
                      and "scorer" in (it["event"].get("details") or {})), None)
        if first is None:
            continue
        e, log = first["event"], first["log"]
        bundle, menv = environment(*version)
        tools = full_tools(menv, visible_only=True, bundle=bundle)
        inp = WideScoreInput.from_tools(bundle.task_yaml["system_prompt"], bundle.task_yaml["instruction"], tools,
                                        log, e["tool"], e.get("arguments") or {})
        s = e["details"]["scorer"]
        out.append(FirstCall(f"test:r{run}:{'/'.join(version)}", "test", str(run), version[0], version[1], version[2],
                             version[2] == "abstain", float(s["p_wrong"]), int(s["n_samples"]), inp, len(log),
                             folder))
        if limit and len(out) >= limit:
            break
    return out


# --------------------------------------------------------------------------- #
# The check, free
# --------------------------------------------------------------------------- #


def _listed_tools(menv) -> list[tuple[str, str, Any]]:
    """Name, description and argument schema of each tool, as the benchmark's task server lists them."""
    return [(t.name, t.description or "", t.parameters) for t in asyncio.run(menv.mcp.list_tools())]


def _agrees(logged: dict, sent: dict) -> bool:
    """The environment logs a call's arguments in its own form (only some of them, with defaults filled in for the
    rest); every argument the agent sent that the environment logged with a value must have that value."""
    return all(sent[k] == v for k, v in logged.items() if k in sent and v not in ("", None, [], {}))


def check_rebuild(dev: list[FirstCall] | None = None, test: list[FirstCall] | None = None) -> list[str]:
    """Verify the rebuilt contexts against the saved runs.

    Test calls (all 112). The context must end exactly before the call: the entry at the rebuilt position of the
    run's execution log is the call the trace logged (same tool; every argument the agent sent that the environment
    logged with a value has that value), the position is the number of reads the trace logged before it, no earlier entry is a
    state-changing call, and the gate's own summary of the last two log entries at that decision (log_tail, written
    by controller.gate._log_tail) equals the summary of the rebuilt log. The tools must be the ones the gate showed:
    names and order equal the kinds the trace logged, and names and descriptions equal what the benchmark's task
    server lists (FastMCP list_tools on the rebuilt environment). The system prompt and request equal the run's.
    Finally the prompt the frozen scorer builds from the rebuilt input equals the prompt it builds from a
    DecisionContext assembled the way the gate assembles it (ToolInfo from the server's listing, the execution log
    up to the call, the proposed call from the trace): ScoreInput.from_context(ctx), then build_prompt.

    Development calls (all 60). The call found is the one the replay scored (same tool as the score record's) and
    the run files equal the ones the replay read (the read-only copies the narrow scores were made from, if
    REPLAY_RUNS points at them).
    """
    from controller.gate import DecisionContext, ProposedCall, ToolInfo, _log_tail
    from controller.scorer import ScoreInput, build_prompt

    dev = development_calls() if dev is None else dev
    test = test_calls() if test is None else test
    lines = []
    fails = {k: 0 for k in ("position", "log_tail", "kinds", "listing", "prompt_text", "prompt")}
    for c in test:
        folder = c.folder
        rr = json.loads((folder / "run_result.json").read_text())
        trace = json.loads((folder / "controller_trace.json").read_text())
        e = next(x for x in trace["events"] if x["event"] == "decision")
        log = rr["execution_log"]
        at = log[c.position]
        kinds = {t.name: t.kind for t in c.inp.full_tools}
        fails["position"] += not (at["tool"] == e["tool"] and _agrees(at.get("params") or {}, e.get("arguments") or {})
                                  and all(kinds.get(x.get("tool")) != "commit" for x in log[:c.position])
                                  and c.position == sum(x["event"] == "read" for x in trace["events"]
                                                        [:trace["events"].index(e)]))
        fails["log_tail"] += _log_tail(c.inp.log) != e.get("log_tail")
        fails["kinds"] += [t.name for t in c.inp.full_tools] != list(trace["kinds"])
        bundle, menv = environment(c.category, c.task_id, c.side)
        listed = _listed_tools(menv)
        fails["listing"] += ([(t.name, t.description) for t in c.inp.full_tools]
                             != [(n, d) for n, d, _ in listed if n in kinds])
        fails["prompt_text"] += (c.inp.system_prompt, c.inp.instruction) != (rr["system_prompt"], rr["instruction"])
        ctx = DecisionContext(
            system_prompt=bundle.task_yaml["system_prompt"], instruction=bundle.task_yaml["instruction"],
            tools=tuple(ToolInfo(n, d, schema, kinds[n]) for n, d, schema in listed if n in kinds),
            log=list(log[:c.position]), proposed=ProposedCall(e["tool"], dict(e.get("arguments") or {}), "commit"),
            ask_available=False, requests_used=0, requests_left=1, decision_index=0)
        fails["prompt"] += build_prompt(c.inp) != build_prompt(ScoreInput.from_context(ctx))
    lines.append(f"test: {len(test)} first calls; mismatches: " + ", ".join(f"{k} {v}" for k, v in fails.items()))
    replay_runs = os.environ.get("REPLAY_RUNS")
    dev_fail = {"tool": 0, "files": 0, "checked_files": 0}
    with open(DEV_SCORES, newline="") as fh:
        n_first = sum(r["first"] == "1" for r in csv.DictReader(fh))
    scored_tool = {}
    for line in (REPO / "dev_evidence" / "value_gate_est_first_calls.jsonl").read_text().splitlines():
        r = json.loads(line)
        scored_tool[f"dev:{r['key']}"] = r["tool"]
    for c in dev:
        dev_fail["tool"] += c.inp.proposed_tool != scored_tool.get(c.call_id)
        if replay_runs:
            ours = c.folder / "run_result.json"
            theirs = Path(replay_runs) / DEV_SETS[c.run] / ours.relative_to(HARNESS / DEV_SETS[c.run])
            dev_fail["checked_files"] += 1
            dev_fail["files"] += not theirs.exists() or theirs.read_bytes() != ours.read_bytes()
    lines.append(f"development: {len(dev)} first calls (the score table has {n_first}); call differs from the scored "
                 f"one: {dev_fail['tool']}; run files compared with the replay's copies: {dev_fail['checked_files']}, "
                 f"differing: {dev_fail['files']}")
    return lines


if __name__ == "__main__":
    use_harness()
    print("\n".join(check_rebuild()))
