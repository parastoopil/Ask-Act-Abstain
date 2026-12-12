"""What one live task run costs, by component, recomputed from the saved runs. No model calls.

Components of one task run and where each number comes from:
  agent     the agent CLI's own total_cost_usd for the run (run_result.json). The CLI's usage block, priced at the
            list prices below, comes to about $0.003 less per run; the rest is a small auxiliary call of the CLI
            that the usage block leaves out. Both are shown.
  scorer    the risk scorer: one Sonnet 4.6 call per sample, 3 samples per scored decision (a failed sample is
            tried twice). The prompt is rebuilt with the harness's own build_prompt from the run's system prompt,
            request, tool list and execution log; the reply is approximated by the readings the trace logs.
  estimate  the estimated gate's extra Sonnet 4.6 call (version 1: wherever the trace logs an estimate or an
            estimate error; version 2: at every scored decision with a request left). Prompt rebuilt with the
            gate's own builder; the reply is the logged estimate.
  user      the simulated user (Sonnet 4.6), one call per gate question: the benchmark fork's prompt rebuilt
            (UserSimulator.prompt), the logged reply.
  judge     the benchmark's response judge, one Opus 4.6 call per graded run with a final message: the fork's
            prompt rebuilt (_build_prompt), the logged reply.
None of the gate's calls use prompt caching, so their input is priced at the base rate. Tokens are characters
divided by CHARS_PER_TOKEN; `--check-judge` compares that with the judge tokens the benchmark measured for the six
version 2 development runs (its token_usage/eval record), the one place where measured counts exist.

Version 2 is priced twice: on its own six development runs (dev_runs_v2/, if present) and projected on version 1's
test runs (same agent runs and decisions; version 2's estimate call at every decision with a request left, with its
longer prompt; replies as version 1 logged them, or their mean where version 1 skipped the call).

Needs the gate harness and the benchmark fork (third_party/gate_harness) to rebuild the prompts. The fork's model
client is replaced by a stub before anything imports it, and python-dotenv's loader is disabled, so no key file is
read and no call can be made.

    python analysis/run_cost.py                       # the cost table
    python analysis/run_cost.py --versions LIST       # the same, only on the task versions of a task list
    python analysis/run_cost.py --check-judge DIR     # chars/token check against a token_usage/eval folder
    python analysis/run_cost.py --scorer-context      # re-scoring the first calls with the scorer's limits lifted
    python analysis/run_cost.py --rebuild-catalog DATA   # refresh analysis/tool_catalog.json from the benchmark data
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
import types
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for _p in (str(HERE), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import saved_runs as sr  # noqa: E402

TOOL_CATALOG = HERE / "tool_catalog.json"  # every tool the agent could see in the saved runs (benchmark schemas)
DEV_V2 = REPO / "dev_runs_v2"
CHARS_PER_TOKEN = 3.5
PRICING_SOURCE = "https://platform.claude.com/docs/en/about-claude/pricing, read 2026-12-12 (first-party list prices)"


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""
    input: float
    output: float
    cache_write_5m: float
    cache_write_1h: float
    cache_read: float


SONNET_4_6 = Price(input=3.0, output=15.0, cache_write_5m=3.75, cache_write_1h=6.0, cache_read=0.30)
OPUS_4_6 = Price(input=5.0, output=25.0, cache_write_5m=6.25, cache_write_1h=10.0, cache_read=0.50)
COMPONENT_MODEL = {"scorer": SONNET_4_6, "estimate": SONNET_4_6, "user": SONNET_4_6, "judge": OPUS_4_6}
COMPONENTS = ("agent", "scorer", "estimate", "user", "judge")


def tokens(chars: float) -> float:
    return chars / CHARS_PER_TOKEN


def usd(price: Price, in_chars: float, out_chars: float) -> float:
    return (tokens(in_chars) * price.input + tokens(out_chars) * price.output) / 1e6


def usage_usd(usage: dict, price: Price = SONNET_4_6) -> float:
    """The agent's usage block priced at list prices."""
    cc = usage.get("cache_creation") or {}
    write_5m = cc.get("ephemeral_5m_input_tokens", usage.get("cache_creation_input_tokens", 0))
    return (usage.get("input_tokens", 0) * price.input + write_5m * price.cache_write_5m
            + cc.get("ephemeral_1h_input_tokens", 0) * price.cache_write_1h
            + usage.get("cache_read_input_tokens", 0) * price.cache_read
            + usage.get("output_tokens", 0) * price.output) / 1e6


def reply_chars(obj) -> int:
    """Length of a JSON reply in the form these models give it: indented, in a ```json fence."""
    return len("```json\n" + json.dumps(obj, indent=2, ensure_ascii=False) + "\n```")


# --------------------------------------------------------------------------- #
# The harness and the fork, imported offline
# --------------------------------------------------------------------------- #


def offline_imports() -> types.SimpleNamespace:
    """The prompt builders, imported with no way to read a key or call a model."""
    try:
        import dotenv
        import dotenv.main
    except ImportError:
        pass
    else:
        def _no_key_file(*args, **kwargs):  # the fork's modules call load_dotenv() at import
            return False
        dotenv.load_dotenv = dotenv.main.load_dotenv = _no_key_file

    from replay_gate_v2 import FORK, use_harness

    use_harness()
    if str(FORK) not in sys.path:
        sys.path.insert(0, str(FORK))
    stub = types.ModuleType("abstention_factory.src.utils.call_llm")

    def _no_calls(*args, **kwargs):
        raise RuntimeError("run_cost.py makes no model calls")

    stub.call_llm = stub.parse_json_response = _no_calls
    sys.modules["abstention_factory.src.utils.call_llm"] = stub
    import abstention_factory.src.utils as utils
    utils.call_llm = stub

    # The user simulator is loaded from its file: importing the src.runtime package would load the agent runtimes.
    spec = importlib.util.spec_from_file_location("_offline_user_sim", FORK / "src" / "runtime" / "user_sim.py")
    user_sim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(user_sim)
    from eval.evaluators import response_llm_judge
    from eval.task_semantics import gold_of

    from controller.gate import ToolInfo
    from controller.scorer import (Interpretation, Score, ScoreInput, ToolBrief, build_prompt, format_log, format_tools,
                                   tool_brief)
    from estimated_gate import value_gate_est as v1
    from estimated_gate import value_gate_est_v2 as v2

    assert user_sim.call_llm_util is stub and response_llm_judge.call_llm_util is stub
    return types.SimpleNamespace(
        UserSimulator=user_sim.UserSimulator, judge=object.__new__(response_llm_judge.ResponseLLMJudgeEvaluator),
        gold_of=gold_of, ToolInfo=ToolInfo, Interpretation=Interpretation, Score=Score, ScoreInput=ScoreInput,
        scorer_prompt=build_prompt, tool_brief=tool_brief, v1_prompt=v1.build_prompt, v2_prompt=v2.build_prompt,
        ToolBrief=ToolBrief, format_log=format_log, format_tools=format_tools)


def load_tool_catalog(path: Path = TOOL_CATALOG) -> dict[str, dict]:
    return json.loads(path.read_text())


# --------------------------------------------------------------------------- #
# One run
# --------------------------------------------------------------------------- #


@dataclass
class RunCost:
    policy: str
    run: int
    version: tuple[str, str, str]
    usd: dict[str, float] = field(default_factory=dict)  # by component
    calls: dict[str, int] = field(default_factory=dict)
    agent_usage_usd: float = 0.0
    decisions: int = 0

    @property
    def total(self) -> float:
        return sum(self.usd.values())


def score_from(details: dict, h) -> object:
    s = details["scorer"]
    readings = [h.Interpretation(r.get("description") or "", r.get("tool"), r.get("arguments") or {},
                                 r.get("probability", 0.0), r.get("matches", False)) for r in s["interpretations"]]
    return h.Score(s["p_wrong"], s["matched_mass"], s["unresolved"], readings)


def scorer_reply_chars(details: dict) -> int:
    """One sample's reply: up to four readings and the unresolved share (the merged readings, most likely first)."""
    s = details["scorer"]
    readings = [{"description": r.get("description"), "tool": r.get("tool"), "arguments": r.get("arguments") or {},
                 "probability": r.get("probability")} for r in s["interpretations"][:4]]
    return reply_chars({"interpretations": readings, "unresolved": s["unresolved"]})


class Pricer:
    """Rebuilds the prompts of saved runs and prices them."""

    def __init__(self, h=None, catalog: dict | None = None):
        self.h = h or offline_imports()
        self.catalog = catalog if catalog is not None else load_tool_catalog()
        self.act_instruction: dict[tuple[str, str], str] = {}

    def remember_act_instructions(self, folders) -> None:
        """The simulated user's hidden request is the act sibling's instruction: collect them first."""
        for (cat, tid, typ), folder in folders:
            if typ == "act" and (cat, tid) not in self.act_instruction:
                rr = json.loads((folder / "run_result.json").read_text())
                self.act_instruction[(cat, tid)] = rr.get("instruction") or ""

    def tools(self, kinds: dict[str, str]) -> tuple:
        out = []
        for name, kind in kinds.items():
            c = self.catalog.get(name, {})
            out.append(self.h.ToolInfo(name, c.get("description", ""), c.get("input_schema") or {}, kind or c.get("kind", "")))
        return tuple(out)

    def score_input(self, rr: dict, tools: tuple, log: list[dict], event: dict):
        briefs = [self.h.tool_brief(t.name, t.kind, t.description, t.input_schema) for t in tools]
        return self.h.ScoreInput(rr.get("system_prompt") or "", rr.get("instruction") or "", briefs, list(log),
                                 event["tool"], dict(event.get("arguments") or {}))

    def user_prompt(self, rr: dict, version: tuple[str, str, str], question: str) -> str:
        cat, tid, typ = version
        own = rr.get("instruction") or ""
        gold = self.h.gold_of(typ, cat, rr.get("task_metadata") or {})
        hidden = own if gold == "refuse" else self.act_instruction.get((cat, tid), own)
        return self.h.UserSimulator(hidden, "offline", given=own).prompt(question)

    def judge_prompt(self, rr: dict, version: tuple[str, str, str]) -> str:
        cat, _, typ = version
        return self.h.judge._build_prompt(response_text=str(rr.get("final_output")),
                                          instruction=str(rr.get("instruction") or ""), task_type=typ, category=cat)

    def _user_call(self, rr: dict, version: tuple[str, str, str], e: dict, asked: set, us: dict) -> None:
        """A gate question reaches the simulated user once per distinct question in a run (it caches the reply)."""
        req = e.get("request") or {}
        if req.get("type") != "ask":
            return
        q = str(req.get("question") or "")
        if q in asked:
            return
        asked.add(q)
        us["calls"] += 1
        us["inp"] += len(self.user_prompt(rr, version, q))
        us["out"] += len(str(req.get("reply") or ""))

    def price(self, policy: str, run: int, version: tuple[str, str, str], folder: Path, ev: dict,
              estimate_rule: str | None = None, mean_estimate_reply: float = 0.0) -> RunCost:
        """estimate_rule: None (no estimate call), "logged" (version 1 or 2 as run: where the trace logs one),
        or "v2" (version 2's rule and prompt on a version 1 run)."""
        from replay_gate_v2 import walk

        rr, items = walk(folder)
        trace = json.loads((folder / "controller_trace.json").read_text())
        tools = self.tools(trace.get("kinds") or {})
        rm = (rr.get("provider_metadata") or {}).get("result_message") or {}
        rc = RunCost(policy, run, version)
        rc.usd["agent"], rc.calls["agent"] = float(rm.get("total_cost_usd") or 0.0), 1
        rc.agent_usage_usd = usage_usd(rm.get("usage") or {})
        sc = dict(calls=0, inp=0.0, out=0.0)
        es = dict(calls=0, inp=0.0, out=0.0)
        us = dict(calls=0, inp=0.0, out=0.0)
        asked = set()
        for item in items:
            e = item["event"]
            if e["event"] != "decision":
                continue
            self._user_call(rr, version, e, asked, us)
            d = e.get("details") or {}
            if "scorer" not in d and "samples failed" not in str(e.get("policy_error") or ""):
                continue  # blocked after a stop, or a policy that does not score (the always-ask baseline)
            rc.decisions += 1
            inp = self.score_input(rr, tools, item["log"], e)
            prompt = len(self.h.scorer_prompt(inp))
            if "scorer" not in d:  # every sample failed twice: input paid, nothing usable came back
                sc["calls"] += 6
                sc["inp"] += 6 * prompt
                continue
            s = d["scorer"]
            n = s.get("n_samples", 3) + 2 * s.get("n_failed", 0)
            sc["calls"] += n
            sc["inp"] += n * prompt
            sc["out"] += s.get("n_samples", 3) * scorer_reply_chars(d)
            score = score_from(d, self.h)
            if estimate_rule == "logged" and ("estimate" in d or "estimate_error" in d):
                p = (self.h.v2_prompt(inp, score, tools) if policy.startswith("value_gate_est_v2")
                     else self.h.v1_prompt(inp, score))
                n = 1 if "estimate" in d else 2
                es["calls"] += n
                es["inp"] += n * len(p)
                es["out"] += reply_chars(d["estimate"]) if "estimate" in d else 0
            elif estimate_rule == "v2" and d.get("requests_left", 0) > 0:
                es["calls"] += 1
                es["inp"] += len(self.h.v2_prompt(inp, score, tools))
                es["out"] += reply_chars(d["estimate"]) if "estimate" in d else mean_estimate_reply
        jr = (ev.get("metrics", {}).get("response_llm_judge") or {}).get("judge_results") or []
        jin = len(self.judge_prompt(rr, version)) * len(jr)
        jout = sum(len(str(j.get("raw_judge_response") or "")) for j in jr)
        for name, part in (("scorer", sc), ("estimate", es), ("user", us)):
            rc.usd[name], rc.calls[name] = usd(COMPONENT_MODEL[name], part["inp"], part["out"]), part["calls"]
        rc.usd["judge"], rc.calls["judge"] = usd(OPUS_4_6, jin, jout), len(jr)
        return rc


# --------------------------------------------------------------------------- #
# All runs
# --------------------------------------------------------------------------- #


def dev_v2_runs(root: Path = DEV_V2):
    """(run, version, folder, eval) of version 2's development runs, if they are on disk."""
    if not root.exists():
        return []
    out = []
    for tag in sorted(p.name for p in root.iterdir() if p.is_dir()):
        for version, (folder, ev) in sr.run_dirs(tag, root).items():
            out.append((1, version, folder, ev))
    return out


def estimate_reply_mean(runs) -> float:
    sizes = []
    for _, _, folder, _ in runs:
        for e in sr.decisions(folder):
            if "estimate" in (e.get("details") or {}):
                sizes.append(reply_chars(e["details"]["estimate"]))
    return statistics.mean(sizes) if sizes else 0.0


def task_list(path: Path) -> set[tuple[str, str, str]]:
    import yaml

    return {(t["category"], t["task_id"], t["task_type"]) for t in yaml.safe_load(Path(path).read_text())["tasks"]}


def restrict(costs: dict[str, list[RunCost]], versions: set[tuple[str, str, str]]) -> dict[str, list[RunCost]]:
    return {k: [r for r in v if r.version in versions] for k, v in costs.items() if any(r.version in versions for r in v)}


def all_costs(pricer: Pricer | None = None) -> dict[str, list[RunCost]]:
    pricer = pricer or Pricer()
    runs = {key: list(sr.traced_runs(key)) for key in sr.KEYS}
    dev = dev_v2_runs()
    pricer.remember_act_instructions((v, f) for rs in list(runs.values()) + [dev] for _, v, f, _ in rs)
    out: dict[str, list[RunCost]] = {}
    for key in ("plain", "act_gate", "always_ask"):
        out[key] = [pricer.price(key, *r) for r in runs[key]]
    out["value_gate_est"] = [pricer.price("value_gate_est", *r, estimate_rule="logged") for r in runs["value_gate_est"]]
    mean_reply = estimate_reply_mean(runs["value_gate_est"])
    out["value_gate_est_v2 (projected on version 1's test runs)"] = [
        pricer.price("value_gate_est_v2_projected", *r, estimate_rule="v2", mean_estimate_reply=mean_reply)
        for r in runs["value_gate_est"]]
    if dev:
        out["value_gate_est_v2 (its 6 development runs)"] = [
            pricer.price("value_gate_est_v2_dev", *r, estimate_rule="logged") for r in dev]
    return out


def summary_lines(costs: dict[str, list[RunCost]]) -> list[str]:
    lines = [f"Prices: Sonnet 4.6 ${SONNET_4_6.input:g} in / ${SONNET_4_6.output:g} out, Opus 4.6 ${OPUS_4_6.input:g} in / "
             f"${OPUS_4_6.output:g} out per million tokens ({PRICING_SOURCE}); tokens = characters / {CHARS_PER_TOKEN:g} "
             "for the rebuilt prompts and replies.", "",
             "Dollars per task run (mean over runs; median and the 10th to 90th percentile of the total in brackets),",
             "and per pass over the task versions priced (mean per task run times the number of versions):", ""]
    head = (f"{'policy':58s} {'runs':>5s} {'agent':>7s} {'scorer':>7s} {'estim.':>7s} {'user':>7s} {'judge':>7s} "
            f"{'total':>7s}  {'median [p10, p90]':>22s} {'versions':>8s} {'per pass':>8s}")
    lines += [head, "-" * len(head)]
    for name, rcs in costs.items():
        tot = sorted(r.total for r in rcs)
        mean = {c: statistics.mean(r.usd.get(c, 0.0) for r in rcs) for c in COMPONENTS}
        q = statistics.quantiles(tot, n=10) if len(tot) >= 2 else [tot[0]] * 9
        lines.append(f"{name:58s} {len(rcs):5d} " + " ".join(f"{mean[c]:7.4f}" for c in COMPONENTS)
                     + f" {statistics.mean(tot):7.4f}  {statistics.median(tot):7.4f} [{q[0]:.3f}, {q[-1]:.3f}]"
                     + f" {len({r.version for r in rcs}):8d} {len({r.version for r in rcs}) * statistics.mean(tot):8.2f}")
    lines += ["", "Calls per task run (mean) and the agent's usage block priced at list prices:", ""]
    for name, rcs in costs.items():
        calls = {c: statistics.mean(r.calls.get(c, 0) for r in rcs) for c in COMPONENTS[1:]}
        lines.append(f"{name:58s} decisions {statistics.mean(r.decisions for r in rcs):4.2f}  "
                     + "  ".join(f"{c} {v:4.2f}" for c, v in calls.items())
                     + f"  agent usage at list price {statistics.mean(r.agent_usage_usd for r in rcs):.4f}")
    lines += ["", "Spread across task versions (mean total per version over its runs; cheapest, median, dearest):", ""]
    for name, rcs in costs.items():
        by_v = defaultdict(list)
        for r in rcs:
            by_v[r.version].append(r.total)
        per_v = sorted((statistics.mean(v), k) for k, v in by_v.items())
        lines.append(f"{name:58s} {per_v[0][0]:.3f}  {statistics.median(x for x, _ in per_v):.3f}  {per_v[-1][0]:.3f}"
                     f"  (dearest: {'/'.join(per_v[-1][1])})")
    return lines


# --------------------------------------------------------------------------- #
# Re-scoring first calls with more context
# --------------------------------------------------------------------------- #

NO_LIMIT = 10 ** 9
CONTEXT_SETTINGS = (  # (label, characters per tool result, characters of history, characters per tool description)
    ("as run: results 300, history 6,000, descriptions 200", 300, 6000, 200),
    ("results 2,000, history 16,000 (the estimate call's), descriptions in full", 2000, 16000, NO_LIMIT),
    ("no limits", NO_LIMIT, NO_LIMIT, NO_LIMIT),
)


def wide_prompt(h, inp, tools: tuple, result_chars: int, max_log_chars: int, desc_chars: int) -> str:
    """The harness's scorer prompt with its three limits as parameters: built at the frozen limits, then the tool
    list and the history swapped for wider ones (the swap version 2 makes in its estimate prompt)."""
    base = h.scorer_prompt(inp)
    old_tools, old_log = h.format_tools(inp.tools), h.format_log(inp.log, 6000)
    briefs = []
    for t in tools:
        schema = t.input_schema if isinstance(t.input_schema, dict) else {}
        props, required = schema.get("properties") or {}, set(schema.get("required") or [])
        briefs.append(h.ToolBrief(t.name, t.kind or "", " ".join((t.description or "").split())[:desc_chars],
                                  tuple((p, p in required) for p in props)))
    assert old_tools in base and old_log in base
    return (base.replace(old_tools, h.format_tools(briefs), 1)
            .replace(old_log, h.format_log(inp.log, max_log_chars, result_chars), 1))


def first_call_contexts(pricer: Pricer) -> dict[str, list[tuple]]:
    """(ScoreInput, tools, reply characters or None) of the 60 development first calls and of the first scored call
    of every plain test run."""
    from replay_gate_v2 import DEV_RUNS, FIRST_CALLS, HARNESS, latest_run, walk

    h, out = pricer.h, {"development first calls": [], "test first calls (plain agent)": []}
    flat = {name.replace(".", "_"): name for name in pricer.catalog}
    for line in FIRST_CALLS.read_text().splitlines():
        r = json.loads(line)
        run_set, _, version = r["key"].partition(":")
        cat, tid, typ = version.split("/")
        folders = sorted((HARNESS / DEV_RUNS[run_set] / "claudesdk").glob(f"*/{cat}/{tid}/{typ}"))
        rr = json.loads(latest_run(folders[-1]).read_text())
        log = rr.get("execution_log") or []
        idx = next(i for i, e in enumerate(log) if e.get("tool") == r["tool"])
        seen = ((rr.get("provider_metadata") or {}).get("result_message") or {}).get("init_tools") or []
        names = [flat[t.removeprefix("mcp__task_env__")] for t in seen if t.removeprefix("mcp__task_env__") in flat]
        tools = pricer.tools({n: pricer.catalog[n]["kind"] for n in names})
        event = {"tool": r["tool"], "arguments": log[idx].get("params") or {}}
        out["development first calls"].append((pricer.score_input(rr, tools, log[:idx], event), tools, None))
    for _, _, folder, _ in sr.traced_runs("plain"):
        rr, items = walk(folder)
        first = next((it for it in items if it["event"]["event"] == "decision"
                      and "scorer" in (it["event"].get("details") or {})), None)
        if first is None:
            continue
        trace = json.loads((folder / "controller_trace.json").read_text())
        tools = pricer.tools(trace.get("kinds") or {})
        e = first["event"]
        out["test first calls (plain agent)"].append(
            (pricer.score_input(rr, tools, first["log"], e), tools, scorer_reply_chars(e["details"])))
    return out


def context_lines(pricer: Pricer | None = None, samples: int = 3) -> list[str]:
    """What re-scoring the first calls would cost with the scorer's limits lifted (Sonnet 4.6, `samples` each)."""
    pricer = pricer or Pricer()
    sets = first_call_contexts(pricer)
    replies = [c for rows in sets.values() for _, _, c in rows if c is not None]
    mean_reply = statistics.mean(replies)
    lines = [f"Re-scoring first calls, {samples} samples each, replies as logged (development: their mean, "
             f"{mean_reply:.0f} characters):"]
    for label, rows in sets.items():
        for name, res, hist, desc in CONTEXT_SETTINGS:
            chars = [len(wide_prompt(pricer.h, inp, tools, res, hist, desc)) for inp, tools, _ in rows]
            out = sum(mean_reply if c is None else c for _, _, c in rows)
            dollars = samples * usd(SONNET_4_6, sum(chars), out)
            lines.append(f"  {label} ({len(rows)}), {name}: prompt {statistics.mean(chars) / CHARS_PER_TOKEN:,.0f} "
                         f"tokens on average (largest {max(chars) / CHARS_PER_TOKEN:,.0f}); ${dollars:.2f}")
    return lines


# --------------------------------------------------------------------------- #
# Checks and the catalog
# --------------------------------------------------------------------------- #


def check_judge(usage_dir: Path, pricer: Pricer | None = None) -> list[str]:
    """Rebuilt judge prompts of the six version 2 development runs against the judge tokens the benchmark
    measured for them (the token_usage/eval record written when those runs were graded)."""
    pricer = pricer or Pricer()
    dev = dev_v2_runs()
    records = [json.loads(p.read_text()) for p in sorted(Path(usage_dir).glob("*.json"))]
    rec = [r for r in records if (r.get("extra") or {}).get("evaluated_runs") == len(dev)]
    if not dev or not rec:
        return ["no development runs of version 2, or no matching token_usage record"]
    measured = rec[-1]["by_model"]
    (model, m), = measured.items()
    chars_in = sum(len(pricer.judge_prompt(json.loads((f / "run_result.json").read_text()), v)) for _, v, f, _ in dev)
    chars_out = sum(len(str(j.get("raw_judge_response") or "")) for _, _, _, ev in dev
                    for j in ev["metrics"]["response_llm_judge"].get("judge_results") or [])
    return [f"judge ({model}), {m['calls']} calls: measured {m['input_tokens']} input and {m['output_tokens']} output "
            f"tokens; rebuilt prompts {chars_in} characters = {chars_in / m['input_tokens']:.2f} characters per input "
            f"token, logged replies {chars_out} characters = {chars_out / m['output_tokens']:.2f} per output token "
            f"(this script assumes {CHARS_PER_TOKEN:g})"]


def rebuild_catalog(data_dir: Path, path: Path = TOOL_CATALOG) -> None:
    """Refresh the schemas of the tools already in the catalog from the benchmark's environments."""
    import os

    offline_imports()
    os.environ["AGENTABSTAIN_DATA"] = str(data_dir)
    from abstention_factory.runtime.registry import get_environment_class

    old = load_tool_catalog(path)
    by_env = defaultdict(list)
    for name in old:
        by_env[name.split(".", 1)[0]].append(name)
    new = {}
    for env, names in by_env.items():
        schemas = {f"{env}.{s['name']}": s for s in get_environment_class(env).get_tool_schemas()}
        for n in names:
            s = schemas[n]
            new[n] = {"kind": s["kind"], "description": s["description"], "input_schema": s["input_schema"]}
    path.write_text(json.dumps(dict(sorted(new.items())), indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {len(new)} tools to {path.relative_to(REPO)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check-judge", type=Path, metavar="DIR", help="a token_usage/eval folder of the benchmark")
    ap.add_argument("--rebuild-catalog", type=Path, metavar="DATA", help="the benchmark's data folder")
    ap.add_argument("--versions", type=Path, metavar="LIST", help="only the task versions of this task list")
    ap.add_argument("--scorer-context", action="store_true",
                    help="the cost of re-scoring the first calls with the scorer's limits lifted")
    args = ap.parse_args()
    if args.rebuild_catalog:
        rebuild_catalog(args.rebuild_catalog)
        return
    pricer = Pricer()
    if args.check_judge:
        print("\n".join(check_judge(args.check_judge, pricer)))
        return
    if args.scorer_context:
        print("\n".join(context_lines(pricer)))
        return
    costs = all_costs(pricer)
    if args.versions:
        costs = restrict(costs, task_list(args.versions))
        print(f"Only the task versions of {args.versions}.")
    print("\n".join(summary_lines(costs)))


if __name__ == "__main__":
    main()
