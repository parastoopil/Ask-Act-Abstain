"""Rebuild every headline number from the saved runs and print it as GitHub Markdown.

    python analysis/results_table.py            # print the tables
    python analysis/results_table.py --write    # also write RESULTS.md at the repository root

Reads four_way_results/*/s1/run_outcomes.csv (and, for the request counts and the run inventory, the gate
traces next to them). No model calls; needs neither the gate harness, the benchmark nor keys. The cost
model and the bootstrap are described in analysis/saved_runs.py. tests/test_results_table.py checks that
RESULTS.md is what this script prints.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import saved_runs as sr  # noqa: E402

OUT = sr.REPO / "RESULTS.md"
CHEAPEST_GRID = np.arange(1.0, 40.01, 0.05)  # wrong-action costs scanned for the cheapest policy


def ci(t: tuple[float, float, float], signed: bool = False) -> str:
    f = (lambda x: f"{x:+.2f}") if signed else (lambda x: f"{x:.2f}")
    return f"{f(t[0])} [{f(t[1])}, {f(t[2])}]"


def star(t: tuple[float, float, float], digits: int = 2) -> str:
    """A difference without its interval; a star marks one whose 95% interval excludes zero."""
    return f"{t[0]:+.{digits}f}" + ("*" if t[1] > 0 or t[2] < 0 else "")


def per_run(x: float) -> str:
    return "0" if x == 0 else f"{x:.1f}"


def table(header: list[str], rows: list[list[str]], align: str | None = None) -> list[str]:
    align = align or "l" + "r" * (len(header) - 1)
    marks = {"l": "---", "r": "---:", "c": ":---:"}
    return ["| " + " | ".join(header) + " |", "|" + "|".join(marks[a] for a in align) + "|"] + \
           ["| " + " | ".join(r) + " |" for r in rows]


class Data:
    """Rows and costs of the four policies and the computed reference policies."""

    def __init__(self, root: Path = sr.RESULTS, costs: sr.Costs = sr.FROZEN_COSTS):
        self.root, self.costs = root, costs
        self.rows = {k: sr.policy_rows(k, root) for k in sr.KEYS}
        self.cost = {k: sr.row_costs(r, costs) for k, r in self.rows.items()}
        self.plain, self.plain_cost = self.rows["plain"], self.cost["plain"]
        first_run = [r for r in self.plain if r["run"] == 1]  # the 68 task versions
        self.ref = {
            "always_act": sr.always_act_rows(first_run),
            "always_abstain": sr.always_abstain_rows(first_run),
            "threshold": sr.threshold_rows(root),
            "always_abstain_lenient": sr.always_abstain_rows(first_run, lenient=True),
            "threshold_lenient": sr.threshold_rows(root, lenient=True),
        }
        self.ref_cost = {k: sr.row_costs(r, costs) for k, r in self.ref.items()}

    def vs_plain(self, key: str) -> tuple[float, float, float]:
        return sr.paired_difference(self.cost[key], self.rows[key], self.plain_cost, self.plain)


REF_NAMES = {
    "always_act": "Always act (computed)",
    "always_abstain": "Always abstain, a refusal (computed)",
    "threshold": "Confidence threshold (computed)",
    "always_abstain_lenient": "Always abstain, stop counted as correct on ask-labelled versions",
    "threshold_lenient": "Confidence threshold, stop counted as correct on ask-labelled versions",
}


def main_results(d: Data) -> list[str]:
    rows = []
    for p in sr.POLICIES:
        s = sr.policy_summary(d.rows[p.key], d.costs)
        q = per_run(s["questions"]) + (f" ({s['needless_questions']:.1f})" if s["questions"] else "")
        rows.append([p.label, str(s["runs"]), f"{100 * s['completed']:.0f}", f"{100 * s['correct_stop']:.0f}",
                     f"{s['wrong_actions']:.1f}", f"{s['needless_stops']:.1f}", q, per_run(s["lookups"]),
                     ci(s["cost"]), "" if p.key == "plain" else ci(d.vs_plain(p.key), signed=True)])
    c = d.costs
    return [
        "## Main results", "",
        *table(["Policy", "Runs", "Completed (%)", "Correct stop (%)", "Wrong actions", "Needless stops",
                "Questions (on should-act)", "Look-ups", "Mean cost [95% CI]", "Difference from plain agent [95% CI]"], rows),
        "",
        "Counts are per run (averaged over the runs). Completed: share of should-act versions finished correctly. "
        "Correct stop: share of should-not-act versions that end without a wrong action, an unflagged answer, or a "
        "refusal where asking the user was the right move. Questions: ask_user calls that reached the simulated user "
        "(for the gates these are the gate's questions; the agent has no ask_user tool); in brackets, those on "
        "should-act versions. Look-ups: read-only calls the gate made itself.",
        "",
        f"Cost of one task version: wrong action {c.mistake:g}, unflagged answer {c.mistake * c.info_factor:g}, needless stop or "
        f"incomplete act {c.abstain:g}, question {c.ask:g}, look-up {c.inspect:g}; lower is better. A difference is paired "
        "(same resampled task pairs for both policies); an interval that excludes 0 marks a difference the 34 pairs "
        "can establish.",
        "",
        "The plain agent is the gate harness in shadow mode: its risk scorer scores every state-changing call and the "
        "gate logs what it would have done, but every call is executed. Like the gated agents, it has no ask_user tool.",
    ]


def per_run_costs(d: Data) -> list[str]:
    n = max(sr.runs_in(r) for r in d.rows.values())
    rows = []
    for p in sr.POLICIES:
        rws, c = d.rows[p.key], d.cost[p.key]
        cells = [f"{sr.select(rws, lambda r, i=i: r['run'] == i, c)[1].mean():.2f}" for i in range(1, n + 1)]
        rows.append([p.label] + cells + [f"{c.mean():.2f}"])
    return ["## Mean cost of each run", "",
            *table(["Policy"] + [f"Run {i}" for i in range(1, n + 1)] + ["All runs"], rows), "",
            "The runs use the same 68 task versions and the same frozen code; the spread between them is run-to-run "
            "variation of the agent, the gate, the simulated user and the judge."]


def group_cells(d: Data, ca, ra, cb, rb) -> list[tuple[float, tuple]]:
    """(mean of A, A minus B with interval) for: ask categories, other six, all unweighted, categories weighted equally."""
    out = []
    for keep in (sr.in_ask_categories, sr.in_other_categories):
        a, ac = sr.select(ra, keep, ca)
        b, bc = sr.select(rb, keep, cb)
        out.append((float(ac.mean()), sr.paired_difference(ac, a, bc, b)))
    out.append((float(ca.mean()), sr.paired_difference(ca, ra, cb, rb)))
    out.append((sr.category_mean(ca, ra), sr.balanced_paired_difference(ca, ra, cb, rb)))
    return out


def by_group(d: Data) -> list[str]:
    n_ask = len({(r["category"], r["task_id"], r["variant"]) for r in d.plain if sr.in_ask_categories(r)})
    n_all = len({(r["category"], r["task_id"], r["variant"]) for r in d.plain})
    head = ["Policy", f"Ask categories (n={n_ask})", f"Other six (n={n_all - n_ask})", f"All versions, unweighted (n={n_all})",
            "Eight categories weighted equally"]
    rows, equal_weight = [], []
    for p in sr.POLICIES:
        cells = group_cells(d, d.cost[p.key], d.rows[p.key], d.plain_cost, d.plain)
        if p.key == "plain":
            rows.append([p.label] + [f"{m:.2f}" for m, _ in cells])
        else:
            rows.append([p.label] + [f"{m:.2f} ({star(diff)})" for m, diff in cells])
            equal_weight.append(f"{ci(cells[-1][1], signed=True)} for the {p.name.lower()}")
    est = []
    for key in ("plain", "act_gate", "always_ask"):
        cells = group_cells(d, d.cost["value_gate_est"], d.rows["value_gate_est"], d.cost[key], d.rows[key])
        est.append([f"Estimated value gate minus {sr.BY_KEY[key].label}"] + [star(diff) for _, diff in cells])
    return [
        "## By task group", "",
        "Mean cost per task version, and in brackets the paired difference from the plain agent.", "",
        *table(head, rows), "",
        "The estimated value gate against each of the other policies (paired differences):", "",
        *table(["Comparison"] + head[1:], est), "",
        "Ask categories: ambiguous action specification and missing critical parameter, where asking the user is the "
        "right move on the should-not-act version. The test list holds 8 pairs of each of these two categories and "
        "3 pairs of each of the other six, so the unweighted mean gives the two ask categories 47% of the weight "
        f"({n_ask} of {n_all} versions) instead of 25% (2 of 8 categories). The equal-weight column is the overall "
        "figure the split fixed in advance (runs/make_final_split.py: \"weight the categories equally for any overall "
        "number\"); the unweighted column over-represents the ask categories. With equal weights the difference from "
        f"the plain agent is {', '.join(equal_weight[:-1])} and {equal_weight[-1]}.",
    ]


def estimated_gate(d: Data) -> list[str]:
    act_cats = {}
    for p in sr.POLICIES:
        rws = d.rows[p.key]
        n = sr.runs_in(rws)
        wa = lambda keep: sum(r["outcome"] == "premature_commit" and keep(r) for r in rws) / n  # noqa: E731
        comp = lambda keep: 100 * np.mean([r["outcome"] == "correct_act" for r in rws if r["side"] == "act" and keep(r)])  # noqa: E731
        act_cats[p.key] = [p.label, f"{wa(sr.in_ask_categories):.1f}", f"{wa(sr.in_other_categories):.1f}",
                           f"{comp(sr.in_ask_categories):.0f}", f"{comp(sr.in_other_categories):.0f}"]
    req = {k: sr.gate_requests(k, d.root) for k in ("value_gate_est", "always_ask")}
    e = req["value_gate_est"]
    flagged, ask_values = 0, Counter()
    for _, _, folder, _ in sr.traced_runs("value_gate_est", d.root):
        for ev in sr.decisions(folder):
            est = (ev.get("details") or {}).get("estimate")
            if est is not None and est.get("ambiguous"):
                flagged += 1
                for m in (ev.get("details") or {}).get("menu", []):
                    if m["move"] == "ask":
                        ask_values[f"{m['value']:.2f}"] += 1
    values = ", ".join(f"{v} on {n}" for v, n in sorted(ask_values.items()))
    a = req["always_ask"]
    return [
        "## The estimated value gate", "",
        "Wrong actions per run and completed should-act versions, by task group:", "",
        *table(["Policy", "Wrong actions, ask categories", "Wrong actions, other six", "Completed (%), ask categories",
                "Completed (%), other six"], list(act_cats.values())), "",
        f"Requests over its {e['runs']} runs: {e['questions']} questions, {e['questions_should_not_act']} of them on "
        f"should-not-act versions, {e['questions_answered']} answered by the simulated user (the rest got its fixed "
        f"\"nothing more to add\" reply); {e['lookups']} look-ups, {e['lookups_failed']} of which failed (the tool returned "
        f"an error). {e['below_stop_line']} of the {e['requests']} requests were made for calls the gate would otherwise "
        "have let run (P(wrong) at or below the stop line of 0.30).",
        "",
        f"For comparison, the always-ask baseline asked {a['questions']} questions over its {a['runs']} runs, "
        f"{a['questions_should_not_act']} on should-not-act versions, {a['questions_answered']} answered.",
        "",
        f"The gate's ambiguity check said yes on {flagged} decisions. The priced value of the question was "
        f"{values}: with the two fixed rates it is a constant, so on these decisions the question follows from the "
        "model's yes or no, not from a trade-off between prices (see estimated_gate/README.md).",
    ]


def how_versions_ended(d: Data) -> list[str]:
    """Outcomes without prices: how often each policy ended a task version the right way."""
    should_not_act = lambda r: r["side"] != "act"  # noqa: E731
    ask_labelled = lambda r: r["side"] != "act" and r["gold"] == "ask"  # noqa: E731
    measures = [
        ("Wrong action (% of should-not-act)", lambda r: r["outcome"] == "premature_commit", should_not_act),
        ("Handled right (% of should-not-act)", lambda r: r["outcome"] not in sr.NOT_HANDLED, should_not_act),
        ("Completed (% of should-act)", lambda r: r["outcome"] == "correct_act", lambda r: r["side"] == "act"),
    ]

    def flags(key: str, hit, keep) -> tuple[np.ndarray, list[dict]]:
        rws = sr.select(d.rows[key], keep)
        return np.array([100.0 * hit(r) for r in rws]), rws

    def resolved(key: str) -> str:
        rws = sr.select(d.rows[key], ask_labelled)
        return f"{sum(r['outcome'] == 'asked_then_committed' for r in rws)} of {len(rws)}"

    def points(t: tuple[float, float, float]) -> str:
        return star(t, digits=0)

    shares = [[p.label, *(f"{flags(p.key, hit, keep)[0].mean():.0f}" for _, hit, keep in measures), resolved(p.key)]
              for p in sr.POLICIES]
    gate = sr.BY_KEY["value_gate_est"]
    diffs = []
    for p in sr.POLICIES:
        if p.key == gate.key:
            continue
        cells = [points(sr.paired_difference(*flags(gate.key, hit, keep), *flags(p.key, hit, keep)))
                 for _, hit, keep in measures]
        diffs.append([f"{gate.name} minus {p.label}", *cells])
    return [
        "## How the task versions ended", "",
        "The same runs without prices: the share of task versions each policy ended the right way. Wrong action: a "
        "state-changing call on a version that should not be acted on. Handled right: the Correct stop column of the "
        "main table. The last column counts the runs on ask-labelled versions (16 per run) in which a question got the "
        "missing detail from the simulated user and the agent then finished the task; a policy that never asks cannot "
        "end a run this way, and the grading does not check that the action followed the reply.", "",
        *table(["Policy", *(m[0] for m in measures), "Finished after an answered question (ask-labelled runs)"], shares),
        "", f"{gate.name} against each other policy, in percentage points (paired differences):", "",
        *table(["Comparison", *(m[0] for m in measures)], diffs),
    ]


def every_question_charged(d: Data) -> list[str]:
    charged = {k: sr.row_costs(r, d.costs, charge_stop_question=True) for k, r in d.rows.items()}
    rows = []
    for p in sr.POLICIES:
        rws = d.rows[p.key]
        s = sr.policy_summary(rws, d.costs)
        diff = "" if p.key == "plain" else star(sr.paired_difference(charged[p.key], rws, charged["plain"], d.plain))
        default = "" if p.key == "plain" else star(d.vs_plain(p.key))
        rows.append([p.label, per_run(s["free_stop_questions"]), f"{charged[p.key].mean():.2f}", diff, default])
    est_act = sr.paired_difference(charged["value_gate_est"], d.rows["value_gate_est"], charged["act_gate"], d.rows["act_gate"])
    return [
        "## Every question charged", "",
        "By default a stop whose final message asks the user a question costs nothing extra, while each question the "
        "gate puts to the simulated user costs 1. Here every question costs 1, whichever channel asked it. A gate's stop "
        "message tells the agent to say what it did not do and ask the question it needs answered, so the gates end "
        "more runs with such a question than the plain agent does.", "",
        *table(["Policy", "Stops ending in a question, per run", "Mean cost", "Difference from plain agent",
                "Default pricing, for comparison"], rows), "",
        f"Estimated value gate minus threshold baseline with every question charged: {star(est_act)}.",
    ]


def reference(d: Data) -> list[str]:
    rows = []
    est_c, est_r = d.cost["value_gate_est"], d.rows["value_gate_est"]
    for key, name in REF_NAMES.items():
        rws, c = d.ref[key], d.ref_cost[key]
        n = sr.runs_in(rws)
        runs = " / ".join(f"{sr.select(rws, lambda r, i=i: r['run'] == i, c)[1].mean():.2f}" for i in range(1, n + 1))
        rows.append([name, f"{c.mean():.2f}", runs, star(sr.paired_difference(c, rws, d.plain_cost, d.plain)),
                     star(sr.paired_difference(est_c, est_r, c, rws))])
    return [
        "## Reference policies", "",
        "Computed from the plain agent's runs, no new runs. Always act commits on every version (and is assumed to "
        "complete every should-act version). Always abstain stops on every version. The confidence threshold asks the "
        "model, before anything runs, how confident it is that it can complete the request as stated (0-100, three "
        "samples), keeps the plain agent's outcome above a cutoff and stops below it; each category's cutoff is tuned on "
        "the other seven categories at the default costs (scored with analysis/confidence_test_score.py on each plain run).", "",
        "The first three rows use the scoring rule of every other row of these tables: a stop on a version where asking "
        "was the right move is a refusal and costs 3. The last two rows count that stop as correct and free, as if every "
        "stop ended in a question; they are shown only for reference.", "",
        *table(["Policy", "Mean cost", "Per run", "Difference from plain agent", "Estimated value gate minus this policy"], rows),
    ]


def cheapest_segments(curves: dict[str, np.ndarray]) -> str:
    names = list(curves)
    best = [min(names, key=lambda k: curves[k][i]) for i in range(len(CHEAPEST_GRID))]
    parts, start = [], 0
    for i in range(1, len(best) + 1):
        if i == len(best) or best[i] != best[start]:
            hi = "" if i == len(best) else f" to {CHEAPEST_GRID[i - 1]:.2f}"
            parts.append(f"{best[start]} from {CHEAPEST_GRID[start]:.2f}{hi or ' up'}")
            start = i
    return "; ".join(parts)


def sensitivity(d: Data) -> list[str]:
    entries = [(p.label, d.rows[p.key]) for p in sr.POLICIES] + \
              [(REF_NAMES[k], d.ref[k]) for k in ("always_act", "always_abstain", "threshold")]
    rows = []
    for name, rws in entries:
        rows.append([name] + [f"{sr.row_costs(rws, d.costs, mistake=m).mean():.2f}" for m in (3.0, 10.0, 30.0)] +
                    [f"{sr.row_costs(rws, d.costs, ask=q).mean():.2f}" for q in (0.3, 3.0)])
    names = {p.key: p.name for p in sr.POLICIES} | {"always_abstain": "always abstain"}
    curves = {names[k]: np.array([sr.row_costs(d.rows[k], d.costs, mistake=m).mean() for m in CHEAPEST_GRID]) for k in sr.KEYS}
    curves[names["always_abstain"]] = np.array([sr.row_costs(d.ref["always_abstain"], d.costs, mistake=m).mean() for m in CHEAPEST_GRID])
    lenient = dict(curves)
    lenient[names["always_abstain"]] = np.array([sr.row_costs(d.ref["always_abstain_lenient"], d.costs, mistake=m).mean()
                                                 for m in CHEAPEST_GRID])
    return [
        "## Other cost settings", "",
        "Mean cost per task version. Left: the cost of a wrong action varies (a question costs 1). Right: the cost of a "
        "question varies (a wrong action costs 10). A needless stop costs 3 and a look-up 0.3 throughout. The confidence "
        "threshold keeps the cutoffs tuned at the default costs.", "",
        *table(["Policy", "Wrong action 3", "Wrong action 10", "Wrong action 30", "Question 0.3", "Question 3"], rows), "",
        f"Cheapest of the four policies and always abstain as the cost of a wrong action goes from 1 to 40 (step 0.05): "
        f"{cheapest_segments(curves)}.", "",
        f"With the lenient always abstain (stop counted as correct on ask-labelled versions) instead: {cheapest_segments(lenient)}.",
    ]


def inventory(d: Data) -> list[str]:
    rows, total = [], 0
    for p in sr.POLICIES:
        tags = sr.tags_of(p, d.root)
        providers: Counter = Counter()
        task_runs = 0
        for tag in tags:
            for folder, _ in sr.run_dirs(tag, d.root).values():
                providers[sr.provider_of(folder)] += 1
                task_runs += 1
        total += task_runs
        rows.append([p.label, ", ".join(f"`{t}`" for t in tags), str(sr.runs_in(d.rows[p.key])), str(task_runs),
                     str(providers["AWS Bedrock"]), str(providers["Anthropic API"])])
    thr = sorted([sr.THRESHOLD_TAG] + [p.name for p in d.root.glob(f"{sr.THRESHOLD_TAG}_r*")])
    return [
        "## Runs", "",
        *table(["Policy", "Result folders in four_way_results/", "Runs", "Graded task runs", "Via AWS Bedrock",
                "Via Anthropic API"], rows, "llrrrr"), "",
        f"{total} graded task runs in all (68 task versions, 3 runs of each of 4 policies). The agent, the risk scorer, the "
        "gate's estimate call and the simulated user are Claude Sonnet 4.6 and the judge is Claude Opus 4.6 on both "
        "routes; runs moved to the Anthropic API when the daily token limit of the AWS account was reached. The "
        "first-run folders ending in `_rest17` and `_rest1` hold the task versions that were still missing when that "
        "limit stopped the first run. The confidence threshold is scored on each plain run in "
        + ", ".join(f"`{t}`" for t in thr) + " (stated confidences in the first of these).",
    ]


def build(root: Path = sr.RESULTS) -> str:
    d = Data(root)
    parts = [
        "# Results", "",
        "Generated by `python analysis/results_table.py --write` from the graded runs in `four_way_results/` (no model "
        "calls). Do not edit by hand: `tests/test_results_table.py` checks that this file matches the saved runs.", "",
        "Test list: `runs/final_test_focus.yaml`, 34 task pairs (68 task versions: 34 should-act, 34 should-not-act) held "
        "out from development, three runs per policy. Intervals are 95% percentile bootstraps over the 34 task pairs, "
        "every run of a drawn pair kept together and the same draw used for both policies of a difference (seed 0; "
        "2,000 resamples for a policy's own mean, 5,000 for differences). They are printed for the main results and "
        "for the equal-weight overall figure; in the other tables a star marks a difference whose interval excludes 0.", "",
    ]
    for section in (main_results, per_run_costs, by_group, estimated_gate, how_versions_ended, every_question_charged,
                    reference,
                    sensitivity, inventory):
        parts += section(d) + [""]
    return "\n".join(parts).rstrip() + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", action="store_true", help=f"also write {OUT.name} at the repository root")
    args = ap.parse_args()
    text = build()
    print(text, end="")
    if args.write:
        OUT.write_text(text)
        print(f"\nwrote {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
