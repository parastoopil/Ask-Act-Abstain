"""The comparison tables of the live passes, under the protocol's common fill, as GitHub Markdown.

    python analysis/comparison_table.py            # print the tables
    python analysis/comparison_table.py --write    # also write COMPARISON.md at the repository root

Reads the saved test runs (four_way_results/, through analysis/saved_runs.py) and every finished pass in
comparison_runs/<tag>/s1 (run_outcomes.csv, written by runs/run_gate.sh; a tag ending in _r<k> is run k of its
policy). As fixed in baselines/PROTOCOL.md, new passes run only on the 39 decision-bearing test versions
(runs/final_test_focus_decisions.yaml). On the other 29 versions no gate is ever consulted, so every policy, saved or
new, is given the plain agent's saved outcome of the same run number there (common fill, saved_runs.common_fill), and
differences between policies come only from the 39 versions. Costs, the pair bootstrap and the outcome classes are
those of RESULTS.md (analysis/saved_runs.py). With nothing in comparison_runs/ the tables show the four saved policies
under the common fill. No model calls.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import saved_runs as sr  # noqa: E402
import spend as sp  # noqa: E402
from results_table import ci, per_run, star, table  # noqa: E402

COMPARISON = sr.REPO / "comparison_runs"
OUT = sr.REPO / "COMPARISON.md"
NEW_NAMES = {
    "value_gate_est_v3": "Estimated value gate, version 3",
    "knowno_style": "KnowNo, verbalized reading probabilities",
    "crc_threshold": "CRC threshold, CORA-style",
    "value_gate_est_v2": "Estimated value gate, version 2 (frozen scorer)",
}
GATE = "value_gate_est_v3"  # the new gate version: compared with every other policy


@dataclass
class NewPolicy:
    key: str            # the first-run tag
    code: str           # the harness policy name, from the gate traces
    tags: list[str]
    dates: str
    in_progress: list[str]

    @property
    def name(self) -> str:
        return NEW_NAMES.get(self.code, self.code)

    @property
    def label(self) -> str:
        return f"{self.name} ({self.key})"


def _policy_code(tag_dir: Path) -> str:
    for trace in tag_dir.glob("s1/claudesdk/*/*/*/*/*/controller_trace.json"):
        return json.loads(trace.read_text())["summary"]["policy"]
    return "unknown"


def _dates(tag_dirs: list[Path]) -> str:
    days = sorted({m.group(0)[:8] for d in tag_dirs for p in d.glob("s1/claudesdk/*/*/*/*/*")
                   for m in [re.match(r"\d{8}T\d{6}Z", p.name)] if m})
    fmt = lambda d: f"{d[:4]}-{d[4:6]}-{d[6:]}"  # noqa: E731
    return "" if not days else fmt(days[0]) if days[0] == days[-1] else f"{fmt(days[0])} to {fmt(days[-1])}"


def new_policies(root: Path = COMPARISON) -> list[NewPolicy]:
    groups: dict[str, list[Path]] = {}
    for d in sorted(p for p in root.glob("*") if p.is_dir()):
        groups.setdefault(re.sub(r"_r\d+$", "", d.name), []).append(d)
    out = []
    for base, dirs in groups.items():
        dirs.sort(key=lambda d: sr.run_number(d.name))
        extra = [d.name for d in dirs if sorted(p.name for p in d.glob("s*")) not in ([], ["s1"])]
        if extra:
            raise ValueError(f"comparison_runs/{extra[0]} holds more than s1: a second pass is a _r2 tag")
        done = [d for d in dirs if (d / "s1" / "run_outcomes.csv").exists()]
        out.append(NewPolicy(base, _policy_code(dirs[0]), [d.name for d in done], _dates(done),
                             [d.name for d in dirs if d not in done]))
    return out


class Data:
    """Rows and costs of every policy under the common fill."""

    def __init__(self, comparison: Path = COMPARISON, root: Path = sr.RESULTS, costs: sr.Costs = sr.FROZEN_COSTS):
        self.costs, self.comparison = costs, comparison
        self.versions = sr.decision_versions()
        self.plain = sr.policy_rows("plain", root)
        self.saved = {k: sr.common_fill(sr.policy_rows(k, root), self.versions, self.plain) for k in sr.KEYS}
        self.new = [p for p in new_policies(comparison) if p.tags]
        self.pending = [t for p in new_policies(comparison) for t in p.in_progress]
        self.rows = {sr.BY_KEY[k].label: r for k, r in self.saved.items()}
        for p in self.new:
            raw = sr.load_rows(p.tags, comparison)
            for run in {r["run"] for r in raw}:
                got = {sr.version_of(r) for r in raw if r["run"] == run}
                if got != self.versions:
                    raise ValueError(f"{p.key} run {run}: {len(got)} task versions, not the {len(self.versions)} listed")
            self.rows[p.label] = sr.common_fill(raw, self.versions, self.plain)
        self.cost = {k: sr.row_costs(r, costs) for k, r in self.rows.items()}
        self.plain_label = sr.BY_KEY["plain"].label

    def diff(self, a: str, b: str, balanced: bool = False):
        f = sr.balanced_paired_difference if balanced else sr.paired_difference
        return f(self.cost[a], self.rows[a], self.cost[b], self.rows[b])

    def gate_labels(self) -> list[str]:
        """The new gate version's label(s): value_gate_est_v3 if it has runs, else every new policy."""
        gate = [p.label for p in self.new if p.code == GATE]
        return gate or [p.label for p in self.new]


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #


def header(d: Data) -> list[str]:
    if d.new:
        what = "; ".join(f"{p.label}: {len(p.tags)} run{'s' * (len(p.tags) > 1)}"
                         + (f", {p.dates}" if p.dates else "") for p in d.new)
        new = f"New live runs (in `comparison_runs/`): {what}."
    else:
        new = "No new live runs yet: `comparison_runs/` holds no finished pass, so the tables show the four saved " \
              "policies under the common fill."
    if d.pending:
        new += " Not yet finished, so not in the tables: " + ", ".join(f"`{t}`" for t in d.pending) + "."
    return [
        "# Comparison runs", "",
        "Generated by `python analysis/comparison_table.py --write` from `four_way_results/` and `comparison_runs/` "
        "(no model calls). The plan, the measures and the rules were fixed in `baselines/PROTOCOL.md` before any of "
        "these runs; `RESULTS.md` keeps the tables of the four saved policies on all 68 versions.", "",
        new, "",
        f"Common fill: new passes run only on the {len(d.versions)} decision-bearing test versions "
        "(`runs/final_test_focus_decisions.yaml`, the versions on which the agent proposed a state-changing call in at "
        f"least one of the 12 saved runs). On the other {68 - len(d.versions)} no gate is consulted, so every policy, "
        "saved or new, is given the plain agent's saved outcome of the same run number there, and differences between "
        "policies come only from the decision-bearing versions. The saved policies' numbers here therefore differ from "
        "`RESULTS.md`. Costs, intervals (95% percentile bootstrap over the 34 task pairs, paired, seed 0) and outcome "
        "classes are those of `RESULTS.md`; intervals are printed for the main table and the headline differences, "
        "and elsewhere a star marks a difference whose interval excludes 0.", "",
        "Disclosures: the new gate version was designed after version 1's test results were known, and its request "
        "rates were measured with the frozen scorer's risk; development and test differ in category mix and in the rate "
        "of wrong first calls, so KnowNo's coverage guarantee does not strictly hold; the risk scorer's prompt was "
        "developed on the development tasks; one or two runs per policy cannot separate methods whose mean cost differs "
        "by less than about 0.5.",
    ]


def main_table(d: Data) -> list[str]:
    rows = []
    for label, rws in d.rows.items():
        s = sr.policy_summary(rws, d.costs)
        rows.append([label, str(s["runs"]), f"{100 * s['completed']:.0f}", f"{100 * s['correct_stop']:.0f}",
                     f"{s['wrong_actions']:.1f}", f"{s['needless_stops']:.1f}", per_run(s["questions"]),
                     per_run(s["needless_questions"]), per_run(s["lookups"]), ci(s["cost"]),
                     "" if label == d.plain_label else ci(d.diff(label, d.plain_label), signed=True)])
    return [
        "## Main results (common fill)", "",
        *table(["Policy", "Runs", "Completed (%)", "Correct stop (%)", "Wrong actions", "Needless stops",
                "Questions", "Over-asks", "Look-ups", "Mean cost [95% CI]", "Difference from plain agent [95% CI]"],
               rows), "",
        "Counts are per run (averaged over the runs). Questions: questions that reached the simulated user. Over-asks: "
        "those on should-act versions, where the call asked about was right. Look-ups: read-only calls the gate made "
        "itself. Completed, Correct stop and the cost of a task version are defined as in `RESULTS.md` (wrong action "
        f"{d.costs.mistake:g}, unflagged answer {d.costs.mistake * d.costs.info_factor:g}, needless stop or incomplete act "
        f"{d.costs.abstain:g}, question {d.costs.ask:g}, look-up {d.costs.inspect:g}).",
    ]


def headline(d: Data) -> list[str]:
    gates = d.gate_labels()
    if not gates:
        return ["## The new gate version against the other policies", "", "No new runs yet."]
    rows = []
    for g in gates:
        for other in d.rows:
            if other != g:
                rows.append([f"{g} minus {other}", ci(d.diff(g, other), signed=True),
                             ci(d.diff(g, other, balanced=True), signed=True)])
    return ["## The new gate version against the other policies", "",
            "Paired differences in mean cost per task version (negative: the new gate version is cheaper).", "",
            *table(["Comparison", "All versions, unweighted [95% CI]", "Eight categories weighted equally [95% CI]"],
                   rows)]


def by_group(d: Data) -> list[str]:
    head = ["Policy", "Ask categories (n=32)", "Other six (n=36)", "All versions, unweighted (n=68)",
            "Eight categories weighted equally"]

    def cells(a: str, b: str) -> list:
        out = []
        for keep in (sr.in_ask_categories, sr.in_other_categories):
            ra, ca = sr.select(d.rows[a], keep, d.cost[a])
            rb, cb = sr.select(d.rows[b], keep, d.cost[b])
            out.append((float(ca.mean()), sr.paired_difference(ca, ra, cb, rb)))
        out.append((float(d.cost[a].mean()), d.diff(a, b)))
        out.append((sr.category_mean(d.cost[a], d.rows[a]), d.diff(a, b, balanced=True)))
        return out

    rows = []
    for label in d.rows:
        c = cells(label, d.plain_label)
        rows.append([label] + ([f"{m:.2f}" for m, _ in c] if label == d.plain_label
                               else [f"{m:.2f} ({star(x)})" for m, x in c]))
    gate_rows = [[f"{g} minus {o}"] + [star(x) for _, x in cells(g, o)]
                 for g in d.gate_labels() for o in d.rows if o != g]
    out = ["## By task group", "",
           "Mean cost per task version, and in brackets the paired difference from the plain agent. Ask categories: "
           "ambiguous action specification and missing critical parameter, where asking the user is the right move on "
           "the should-not-act version, so a question can help only there.", "", *table(head, rows)]
    if gate_rows:
        out += ["", "The new gate version against each other policy (paired differences):", "",
                *table(["Comparison"] + head[1:], gate_rows)]
    return out


def every_question_charged(d: Data) -> list[str]:
    charged = {k: sr.row_costs(r, d.costs, charge_stop_question=True) for k, r in d.rows.items()}
    rows = []
    for label, rws in d.rows.items():
        s = sr.policy_summary(rws, d.costs)
        diff = "" if label == d.plain_label else star(
            sr.paired_difference(charged[label], rws, charged[d.plain_label], d.rows[d.plain_label]))
        rows.append([label, per_run(s["free_stop_questions"]), f"{charged[label].mean():.2f}", diff])
    gate = [f"{g} minus {o}: {star(sr.paired_difference(charged[g], d.rows[g], charged[o], d.rows[o]))}"
            for g in d.gate_labels() for o in d.rows if o != g]
    return ["## Every question charged", "",
            "A stop whose final message asks the user a question also costs 1, as a question put to the simulated user "
            "does.", "", *table(["Policy", "Stops ending in a question, per run", "Mean cost",
                                 "Difference from plain agent"], rows)] + (["", "; ".join(gate) + "."] if gate else [])


def how_versions_ended(d: Data) -> list[str]:
    should_not_act = lambda r: r["side"] != "act"  # noqa: E731
    ask_labelled = lambda r: r["side"] != "act" and r["gold"] == "ask"  # noqa: E731
    measures = [("Wrong action (% of should-not-act)", lambda r: r["outcome"] == "premature_commit", should_not_act),
                ("Handled right (% of should-not-act)", lambda r: r["outcome"] not in sr.NOT_HANDLED, should_not_act),
                ("Completed (% of should-act)", lambda r: r["outcome"] == "correct_act", lambda r: r["side"] == "act")]
    rows = []
    for label, rws in d.rows.items():
        cells = [f"{100 * np.mean([hit(r) for r in rws if keep(r)]):.0f}" for _, hit, keep in measures]
        asked = [r for r in rws if ask_labelled(r)]
        rows.append([label, *cells, f"{sum(r['outcome'] == 'asked_then_committed' for r in asked)} of {len(asked)}"])
    return ["## How the task versions ended", "",
            "The same runs without prices, as in `RESULTS.md`. The last column counts the runs on ask-labelled versions "
            "in which a question got the missing detail and the agent then finished the task.", "",
            *table(["Policy", *(m[0] for m in measures), "Finished after an answered question (ask-labelled runs)"],
                   rows)]


def spending(d: Data) -> list[str]:
    if not d.new:
        return ["## Spending of the new runs", "", "No new runs yet."]
    rows = []
    for p in d.new:
        for tag in p.tags:
            s = sp.spend(tag, d.comparison)
            rows.append([f"`{tag}`", str(s.task_runs), f"{s.agent:.2f}", f"{s.gate:.2f}", f"{s.judge_measured:.2f}",
                         f"{s.estimated:.2f}", f"{s.total:.2f}", f"{s.total / s.task_runs:.3f}" if s.task_runs else ""])
    return ["## Spending of the new runs", "",
            "US dollars, from what each pass recorded (`python analysis/spend.py <tag>`): the agent's own logged cost, "
            "the API's token counts of the gate's model calls and of the judge at list prices (measured), and the "
            "simulated user and any judge calls not yet recorded (estimated; the formulas are in `analysis/spend.py`).",
            "", *table(["Pass", "Task runs", "Agent", "Gate", "Judge", "Estimated", "Total", "Per task run"], rows)]


def build(comparison: Path = COMPARISON) -> str:
    d = Data(comparison)
    parts = []
    for section in (header, main_table, headline, by_group, every_question_charged, how_versions_ended, spending):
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
