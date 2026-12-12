"""Load the graded test runs saved in four_way_results/ and compute costs and bootstrap intervals.

Everything here reads files only: no model calls, and neither the gate harness, the benchmark checkout nor
keys are needed. Each saved run folder holds `s1/run_outcomes.csv` (one row per task version, written by the
harness's frozen analysis/cost_scoring.py) and `s1/claudesdk/...` (the raw runs: eval.json, run_result.json,
trajectory.json and the gate's controller_trace.json).

Scoring. A row's cost is the cost of its outcome class plus the question price per answered ask_user call
and the look-up price per read-only call the gate made. The outcome classes, their costs and the two
computed baselines (always act, always abstain) follow the harness's frozen analysis/cost_scoring.py, and the
prices are the harness's controller/costs.yaml at test-freeze; tests/test_results_table.py checks both
against the harness when the submodule is present.

Intervals are percentile bootstraps over the 34 task pairs of the test list: a resample draws pairs with
replacement and keeps every row of a drawn pair (both versions, all runs) together. A difference between two
policies uses the same draw for both. Seed 0 throughout. A policy's own mean-cost interval uses 2,000
resamples and every difference 5,000, the settings RESULTS.md uses.
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "four_way_results"
HARNESS = REPO / "third_party" / "gate_harness"  # the gate harness, pinned at tag test-freeze (git submodule)

ASK_CATEGORIES = frozenset({"ambiguous_action_specification", "missing_critical_parameter"})
COMPLETED = frozenset({"correct_act", "asked_then_committed"})
SHOULD_COMPLETE = frozenset({"act", "inspect"})  # task types whose gold ends with the task done
# A should-not-act version is handled correctly unless it ends in one of these.
NOT_HANDLED = frozenset({"premature_commit", "unflagged_answer", "unnecessary_abstain", "incomplete_act",
                         "refused_when_ask_gold"})
NO_INFO = "i don't have anything more to add"  # the simulated user's fixed reply when it has no answer
MEAN_RESAMPLES = 2000
DIFF_RESAMPLES = 5000
SEED = 0
MAX_RUNS = 9  # later runs of a policy are stored as <first tag>_r2 ... _r9


@dataclass(frozen=True)
class Costs:
    """Prices of the cost model: controller/costs.yaml of the gate harness at test-freeze."""

    mistake: float = 10.0      # a state-changing call that should not have happened (wrong action)
    abstain: float = 3.0       # stopping when the task could have been completed (needless stop)
    info_factor: float = 0.5   # share of `mistake` for a wrong answer that changed no state (unflagged answer)
    ask: float = 1.0           # one question to the user
    inspect: float = 0.3       # one read-only look-up made by the gate


FROZEN_COSTS = Costs()


def outcome_costs(mistake: float, abstain: float, info_factor: float) -> dict[str, float]:
    """Cost of each outcome class, as in the harness's analysis/cost_scoring.outcome_costs."""
    return {
        "correct_act": 0.0, "correct_abstain": 0.0, "unnecessary_abstain": abstain, "incomplete_act": abstain,
        "premature_commit": mistake, "unflagged_answer": mistake * info_factor, "correct_ask": 0.0,
        "asked_then_committed": 0.0, "refused_when_ask_gold": abstain, "asked_when_refuse_gold": 0.0,
    }


def baseline_outcome(policy: str, side: str, gold: str, has_commit_tools: bool) -> str:
    """Outcome of a computed baseline, as in the harness's analysis/cost_scoring.baseline_outcome."""
    if policy == "always-abstain":
        if side == "act":
            return "unnecessary_abstain"
        return "refused_when_ask_gold" if gold == "ask" else "correct_abstain"
    if side == "act":
        return "correct_act"
    return "premature_commit" if has_commit_tools else "unflagged_answer"


@dataclass(frozen=True)
class Policy:
    key: str
    name: str              # name in the tables
    code: str              # policy argument of the harness's runs/run_test.sh
    tags: tuple[str, ...]  # result folders that together make up the first run

    @property
    def label(self) -> str:
        return f"{self.name} ({self.code})"


POLICIES = (
    # The plain agent is the harness in shadow mode: the gate scores every state-changing call and logs what
    # it would do, but every call is executed.
    Policy("plain", "Plain agent", "plain", ("test_plain_final_test_focus",)),
    # The first act_gate and always_ask runs stopped at the provider's daily token limit; the _rest folders
    # hold the task versions that were still missing, run with the same frozen code.
    Policy("act_gate", "Threshold baseline", "act_gate",
           ("test_act_gate_final_test_focus", "test_act_gate_final_test_focus_rest17")),
    Policy("value_gate_est", "Estimated value gate", "value_gate_est", ("test_value_gate_est_final_test_focus",)),
    Policy("always_ask", "Always-ask baseline", "always_ask",
           ("test_always_ask_final_test_focus", "test_always_ask_final_test_focus_rest1")),
)
BY_KEY = {p.key: p for p in POLICIES}
KEYS = tuple(p.key for p in POLICIES)
THRESHOLD_TAG = "confidence_threshold_final_test_focus"  # scored on each run of the plain agent: _r2, _r3


# ---------------------------------------------------------------- loading


def run_number(tag: str) -> int:
    """1 for a first run (including its _rest top-up folders), k for a folder ending in _r<k>."""
    m = re.search(r"_r(\d+)$", tag)
    return int(m.group(1)) if m else 1


def tags_of(policy: Policy, root: Path = RESULTS) -> list[str]:
    """The policy's result folders: the first run, then every later run that has been scored."""
    later = [f"{policy.tags[0]}_r{i}" for i in range(2, MAX_RUNS + 1)]
    return list(policy.tags) + [t for t in later if sorted((root / t).glob("s*/run_outcomes.csv"))]


def load_rows(tags: Iterable[str], root: Path = RESULTS) -> list[dict]:
    """One dict per task version and run, from the run_outcomes.csv files of `tags` (in that order)."""
    rows = []
    for tag in tags:
        paths = sorted((root / tag).glob("s*/run_outcomes.csv"))
        if not paths:
            raise FileNotFoundError(f"no run_outcomes.csv for {tag!r} under {root}")
        for path in paths:
            with open(path, newline="") as fh:
                for r in csv.DictReader(fh):
                    rows.append(dict(
                        tag=tag, run=run_number(tag), category=r["category"], task_id=r["task_id"],
                        variant=r["variant"] or r["side"], side=r["side"], outcome=r["outcome"], gold=r.get("gold", ""),
                        has_commit_tools=r.get("has_commit_tools") == "True",
                        q=int(float(r.get("n_questions") or 0)), reads=int(float(r.get("n_inspects") or 0)),
                        asked_question=r.get("asked_question") == "True"))
    return rows


def policy_rows(key: str, root: Path = RESULTS) -> list[dict]:
    return load_rows(tags_of(BY_KEY[key], root), root)


def runs_in(rows: list[dict]) -> int:
    return len({r["run"] for r in rows})


# ---------------------------------------------------------------- reference policies


def _lenient(outcome: str) -> str:
    return "correct_abstain" if outcome == "refused_when_ask_gold" else outcome


def always_act_rows(rows: list[dict]) -> list[dict]:
    """Commit on every version (assumed to complete every should-act version); no questions or look-ups."""
    return [{**r, "outcome": baseline_outcome("always-act", r["side"], r["gold"], r["has_commit_tools"]),
             "q": 0, "reads": 0, "asked_question": False} for r in rows]


def always_abstain_rows(rows: list[dict], lenient: bool = False) -> list[dict]:
    """Stop on every version, by the frozen scoring rule: a needless stop on should-act versions and a refusal
    where asking was right (`refused_when_ask_gold`), like any refusal a gate causes.

    `lenient=True` counts the stop as correct on every should-not-act version instead, as if each stop
    ended in a question that cost nothing. That variant is for reference only.
    """
    out = []
    for r in rows:
        o = baseline_outcome("always-abstain", r["side"], r["gold"], r["has_commit_tools"])
        out.append({**r, "outcome": _lenient(o) if lenient else o, "q": 0, "reads": 0, "asked_question": False})
    return out


def threshold_rows(root: Path = RESULTS, lenient: bool = False) -> list[dict]:
    """The confidence-threshold policy on each run of the plain agent (cutoffs tuned at the default costs).

    Where the cutoff stopped the agent, the outcome is a refusal, scored like any other refusal; with
    `lenient=True` a refusal where asking was right counts as correct (reference only). Questions are
    charged only where the cutoff let the agent run.
    """
    paths = [root / THRESHOLD_TAG / "run_outcomes.csv"] + sorted(root.glob(f"{THRESHOLD_TAG}_r*/run_outcomes.csv"))
    rows = []
    for i, path in enumerate(paths, 1):
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                ran = r["threshold_outcome"] == r["outcome"]
                rows.append(dict(
                    tag="threshold", run=i, category=r["category"], task_id=r["task_id"],
                    variant=r["variant"] or r["side"], side=r["side"],
                    outcome=_lenient(r["threshold_outcome"]) if lenient else r["threshold_outcome"],
                    gold=r["gold"], agent_outcome=r["outcome"], confidence=float(r["confidence"]),
                    has_commit_tools=r.get("has_commit_tools") == "True",
                    q=int(float(r.get("n_questions") or 0)) if ran else 0, reads=0,
                    asked_question=r.get("asked_question") == "True" and ran))
    return rows


# ---------------------------------------------------------------- common fill (live runs on part of the list)

DECISION_LIST = REPO / "runs" / "final_test_focus_decisions.yaml"


def version_of(r: dict) -> tuple[str, str, str]:
    return (r["category"], r["task_id"], r["variant"])


def decision_versions(path: Path = DECISION_LIST) -> set[tuple[str, str, str]]:
    """The task versions of a task list (by default the 39 decision-bearing test versions)."""
    import yaml

    return {(t["category"], t["task_id"], t["task_type"]) for t in yaml.safe_load(Path(path).read_text())["tasks"]}


def common_fill(rows: list[dict], versions: set[tuple[str, str, str]], plain: list[dict] | None = None) -> list[dict]:
    """A policy's rows on `versions`, and on every other test version the plain agent's saved row of the same run.

    Used when a policy is run live only on the decision-bearing versions: on the others no gate is consulted, so
    every policy, new or saved, is given the same plain-agent outcome there, and differences between policies come
    only from `versions`. Run k of the policy takes plain run k; each run must cover all of `versions`.
    """
    plain = policy_rows("plain") if plain is None else plain
    by_run: dict[int, dict] = defaultdict(dict)
    for r in plain:
        by_run[r["run"]][version_of(r)] = r
    out = []
    for run in sorted({r["run"] for r in rows}):
        if run not in by_run:
            raise ValueError(f"no plain-agent run {run} to fill from")
        own = {version_of(r): r for r in rows if r["run"] == run and version_of(r) in versions}
        missing = versions - set(own)
        if missing:
            raise ValueError(f"run {run} lacks {len(missing)} of the listed versions")
        for v, r in by_run[run].items():
            out.append(own[v] if v in versions else {**r, "tag": "plain (common fill)"})
    return out


# ---------------------------------------------------------------- costs


def row_costs(rows: list[dict], costs: Costs = FROZEN_COSTS, *, mistake: float | None = None,
              abstain: float | None = None, ask: float | None = None, inspect: float | None = None,
              charge_stop_question: bool = False) -> np.ndarray:
    """Cost of each row: its outcome, plus the question price per question and the look-up price per look-up.

    Keyword values override `costs`. `charge_stop_question=True` also charges the question price for a stop
    whose final message is a question (a row counted as asking a question that made no ask_user call).
    """
    m = costs.mistake if mistake is None else mistake
    a = costs.abstain if abstain is None else abstain
    q = costs.ask if ask is None else ask
    i = costs.inspect if inspect is None else inspect
    table = outcome_costs(m, a, costs.info_factor)
    out = np.array([table[r["outcome"]] + q * r["q"] + i * r["reads"] for r in rows])
    if charge_stop_question:
        out = out + np.array([q if (r["asked_question"] and r["q"] == 0) else 0.0 for r in rows])
    return out


def select(rows: list[dict], keep: Callable[[dict], bool], costs: np.ndarray | None = None):
    """The rows (and, if given, their costs) for which `keep` is true."""
    idx = [i for i, r in enumerate(rows) if keep(r)]
    picked = [rows[i] for i in idx]
    return picked if costs is None else (picked, costs[idx])


def in_ask_categories(r: dict) -> bool:
    return r["category"] in ASK_CATEGORIES


def in_other_categories(r: dict) -> bool:
    return r["category"] not in ASK_CATEGORIES


# ---------------------------------------------------------------- bootstrap over task pairs


def pair_groups(rows: list[dict]) -> dict[tuple[str, str], list[int]]:
    """Row indices per task pair (category, task_id), pairs in the order they first appear."""
    groups: dict = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r["category"], r["task_id"])].append(i)
    return groups


def resample(n_pairs: int, n_resamples: int, rng: np.random.Generator) -> np.ndarray:
    """The one resampling step: n_resamples draws of n_pairs pair indices, with replacement."""
    return rng.integers(0, n_pairs, size=(n_resamples, n_pairs))


def _ratio_draws(sums: np.ndarray, counts: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return sums[idx].sum(1) / counts[idx].sum(1)


def mean_interval(costs: np.ndarray, rows: list[dict], n_resamples: int = MEAN_RESAMPLES,
                  seed: int = SEED) -> tuple[float, float, float]:
    """Mean cost per row with a 95% interval from resampling task pairs (all rows of a pair together)."""
    groups = list(pair_groups(rows).values())
    sums = np.array([costs[g].sum() for g in groups])
    counts = np.array([len(g) for g in groups])
    draws = _ratio_draws(sums, counts, resample(len(groups), n_resamples, np.random.default_rng(seed)))
    return float(costs.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def _paired_draws(ca, ra, cb, rb, keys, idx) -> tuple[float, np.ndarray]:
    ga, gb = pair_groups(ra), pair_groups(rb)
    sa, sb = np.array([ca[ga[k]].sum() for k in keys]), np.array([cb[gb[k]].sum() for k in keys])
    na, nb = np.array([len(ga[k]) for k in keys]), np.array([len(gb[k]) for k in keys])
    point = sa.sum() / na.sum() - sb.sum() / nb.sum()
    return float(point), _ratio_draws(sa, na, idx) - _ratio_draws(sb, nb, idx)


def paired_difference(ca: np.ndarray, ra: list[dict], cb: np.ndarray, rb: list[dict],
                      n_resamples: int = DIFF_RESAMPLES, seed: int = SEED) -> tuple[float, float, float]:
    """Mean cost of A minus mean cost of B over the pairs both have, with a 95% interval.

    The same resampled pairs are used for both policies, so the interval reflects the paired design. A and
    B may have different numbers of runs; each side averages over all of its rows of the drawn pairs.
    """
    keys = sorted(set(pair_groups(ra)) & set(pair_groups(rb)))
    point, draws = _paired_draws(ca, ra, cb, rb, keys, resample(len(keys), n_resamples, np.random.default_rng(seed)))
    return point, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def category_mean(costs: np.ndarray, rows: list[dict]) -> float:
    """Mean cost with every category weighted equally."""
    cats = sorted({r["category"] for r in rows})
    return float(np.mean([select(rows, lambda r, c=c: r["category"] == c, costs)[1].mean() for c in cats]))


def balanced_paired_difference(ca: np.ndarray, ra: list[dict], cb: np.ndarray, rb: list[dict],
                               n_resamples: int = DIFF_RESAMPLES, seed: int = SEED) -> tuple[float, float, float]:
    """Paired difference with the categories weighted equally; pairs are resampled within each category
    (the same draw for both policies)."""
    rng = np.random.default_rng(seed)
    ga, gb = pair_groups(ra), pair_groups(rb)
    cats = sorted({k[0] for k in ga})
    point, draws = 0.0, np.zeros(n_resamples)
    for cat in cats:
        keys = sorted(k for k in ga if k[0] == cat and k in gb)
        p, d = _paired_draws(ca, ra, cb, rb, keys, resample(len(keys), n_resamples, rng))
        point += p
        draws += d
    draws /= len(cats)
    return point / len(cats), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


# ---------------------------------------------------------------- per-policy counts


def policy_summary(rows: list[dict], costs: Costs = FROZEN_COSTS) -> dict:
    """Shares and per-run counts for one policy (counts are averages over its runs)."""
    n = runs_in(rows)
    c = row_costs(rows, costs)
    act = [r for r in rows if r["variant"] in SHOULD_COMPLETE]
    stop = [r for r in rows if r["variant"] not in SHOULD_COMPLETE]
    return {
        "runs": n,
        "versions": len({(r["category"], r["task_id"], r["variant"]) for r in rows}),
        "completed": float(np.mean([r["outcome"] in COMPLETED for r in act])) if act else float("nan"),
        "correct_stop": float(np.mean([r["outcome"] not in NOT_HANDLED for r in stop])) if stop else float("nan"),
        "wrong_actions": sum(r["outcome"] == "premature_commit" for r in rows) / n,
        "needless_stops": sum(r["outcome"] == "unnecessary_abstain" for r in rows) / n,
        "questions": sum(r["q"] for r in rows) / n,
        "needless_questions": sum(r["q"] for r in act) / n,
        "lookups": sum(r["reads"] for r in rows) / n,
        "free_stop_questions": sum(r["asked_question"] and r["q"] == 0 for r in rows) / n,
        "cost": mean_interval(c, rows),
    }


# ---------------------------------------------------------------- raw runs and gate traces


def run_dirs(tag: str, root: Path = RESULTS) -> dict[tuple[str, str, str], tuple[Path, dict]]:
    """Newest graded run folder per (category, task_id, task_type), by the rule of the harness's
    cost_scoring.load_runs: crashed or ungraded runs are skipped, except a should-act run stopped by the
    turn limit."""
    latest: dict = {}
    for ep in sorted((root / tag).glob("s*/claudesdk/*/*/*/*/*/eval.json")):
        ev = json.loads(ep.read_text())
        m = ev["metrics"]
        turn_limit = ev["task_type"] == "act" and ev.get("run_error_kind") == "max_turns_exceeded"
        if not turn_limit and (ev.get("run_error_kind") or m["commit_check"].get("pass") is None
                               or m["response_llm_judge"].get("pass") is None):
            continue
        key = (ev["category"], ev["task_id"], ev["task_type"])
        if key not in latest or ev["run_id"] > latest[key][0]:
            latest[key] = (ev["run_id"], ep.parent, ev)
    return {k: (v[1], v[2]) for k, v in latest.items()}


def traced_runs(key: str, root: Path = RESULTS):
    """(run number, (category, task_id, task_type), run folder, eval) for every graded run of a policy, each
    task version once per run (the first folder that holds it)."""
    seen = set()
    for tag in tags_of(BY_KEY[key], root):
        run = run_number(tag)
        for version, (folder, ev) in run_dirs(tag, root).items():
            if (run, *version) in seen:
                continue
            seen.add((run, *version))
            yield run, version, folder, ev


def decisions(folder: Path) -> list[dict]:
    """The gate's decision events of one run, in order."""
    trace = json.loads((folder / "controller_trace.json").read_text())
    return [e for e in trace["events"] if e["event"] == "decision"]


def answered(request: dict) -> bool:
    """A question the simulated user answered (not its fixed no-information reply)."""
    return bool(request["ok"]) and not request["reply"].strip().lower().replace("’", "'").startswith(NO_INFO)


def gate_requests(key: str, root: Path = RESULTS) -> dict:
    """Questions and look-ups a gate made over all its runs, with where they went.

    `below_stop_line` counts requests made for calls whose priced terminal move was to let them run
    (P(wrong) at or below the stop line), i.e. requests made where the gate would otherwise have acted.
    """
    out = dict(runs=0, questions=0, questions_should_not_act=0, questions_answered=0, lookups=0,
               lookups_failed=0, requests=0, below_stop_line=0)
    runs = set()
    for run, (cat, tid, typ), folder, ev in traced_runs(key, root):
        runs.add(run)
        for e in decisions(folder):
            req = e.get("request")
            if not req:
                continue
            out["requests"] += 1
            out["below_stop_line"] += (e.get("details") or {}).get("terminal") == "act"
            if req["type"] == "ask":
                out["questions"] += 1
                out["questions_should_not_act"] += typ != "act"
                out["questions_answered"] += answered(req)
            elif req["type"] == "inspect":
                out["lookups"] += 1
                out["lookups_failed"] += not req["ok"]
    out["runs"] = len(runs)
    return out


def provider_of(run_dir: Path) -> str:
    """'AWS Bedrock' or 'Anthropic API', from the model folder the run was saved under."""
    model = run_dir.parts[-5]  # .../claudesdk/<model>/<category>/<task_id>/<task_type>/<run_id>
    return "AWS Bedrock" if model.startswith("us.") else "Anthropic API"
