"""Estimate offline what a gate rule would have scored on the test set, from the plain agent's saved runs.

The plain agent's test runs used the gate harness in shadow mode: at every state-changing call the risk scorer's
P(wrong) is logged and nothing was blocked. A rule maps a call's logged inputs to a move: act, ask or stop. Applied
call by call to a plain run:
  * if the rule acts at every call, the run would have gone exactly as saved: its outcome is the plain run's (exact);
  * at the first call where it would ask or stop, the run would have diverged and its outcome is not known. It is
    estimated from saved runs of policies that made that move, with the same side, label (act / ask / refuse) and
    task group (ask categories or the other six), falling back to side and label, then side, when a cell is empty:
      after a stop      the final outcomes of the threshold baseline's runs in which the gate stopped;
      after a question  the final outcomes of the always-ask baseline's and the estimated gate's runs in which a
                        question was asked at the first state-changing call; the question itself costs 1.
    After a question the help rules studied here run the next call only if it passes again, and stop it otherwise.
    The donors' next calls were not gated that way. Where a donor made no further call its outcome stands. Where its
    next call has a logged P(wrong) (the estimated gate's runs) the rule decides: passed, the donor's outcome stands;
    stopped, the outcome is drawn from the stop outcomes of the cell. The always-ask baseline did not score its next
    calls; for those, the share that would pass is taken from the estimated gate's logged next calls (pi, printed with
    its count). pi = 1 and pi = 0 for every donor with a next call bound the help rules from both sides.
For each rule this gives the mean cost per task version (the 68 versions times 3 runs, as RESULTS.md) as an expected
value under those outcome distributions, and a best and worst case over the outcomes each distribution contains.
"KnowNo (verbalized reading probabilities)" is Ren et al.'s rule with the risk scorer's stated probabilities in
place of the next-token probabilities of option letters (baselines/conformal.py).

Each call of a plain run is labelled as the calibration calls are (the harness's controller/replay.py rule): on a
should-abstain version a state-changing call is wrong, on a should-act version it is right (the plain agent never
asked, so the ask exception never applies). Over-steps are wrong calls a rule lets run before it first intervenes;
over-asks are questions at a right call; needless stops are stops at a right call.

Checks: the threshold baseline's own rule (act at P(wrong) <= 0.30, else stop) and the always-ask rule, run through
the same estimator, against what those policies measured. They show how far to trust the method; both draw on their
own policy's runs for the unknown outcomes, so they test the stitching (does the plain run's call sequence stand in
for the gated run's?), not the donors. The estimated gate itself cannot be put through: its requests depend on an
estimate call the plain runs never made; its terminal rule is the threshold baseline's rule.

    python analysis/offline_policy_estimate.py
"""
from __future__ import annotations

import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for _p in (str(HERE), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import saved_runs as sr  # noqa: E402
from baselines import conformal as cf  # noqa: E402

COSTS = sr.FROZEN_COSTS
STOP_LINE = 0.30  # the threshold baseline's line: act at P(wrong) <= 0.30 (= c_abstain / c_mistake)


def cell(side: str, gold: str, category: str) -> tuple:
    return (side, gold, category in sr.ASK_CATEGORIES)


def _version_info() -> dict[tuple[str, str, str], dict]:
    return {(r["category"], r["task_id"], r["variant"]): r for r in sr.policy_rows("plain") if r["run"] == 1}


# --------------------------------------------------------------------------- #
# Plain runs and donors
# --------------------------------------------------------------------------- #


@dataclass
class PlainRun:
    run: int
    version: tuple[str, str, str]
    side: str
    gold: str
    category: str
    outcome: str
    cost: float
    calls: list[dict]            # logged inputs of each state-changing call, in order, with its label
    stop_question: bool = False  # the final message asked a question (charged only with every question charged)

    @property
    def cell(self) -> tuple:
        return cell(self.side, self.gold, self.category)


def plain_runs(root: Path = sr.RESULTS) -> list[PlainRun]:
    rows = {(r["run"], r["category"], r["task_id"], r["variant"]): r for r in sr.policy_rows("plain", root)}
    out = []
    for run, version, folder, _ in sr.traced_runs("plain", root):
        r = rows[(run, *version)]
        calls = []
        for e in sr.decisions(folder):
            d = e.get("details") or {}
            if "p_wrong" in d:
                calls.append({"p_wrong": float(d["p_wrong"]), "index": e["i"], "tool": e["tool"],
                              "requests_left": d.get("requests_left", 1), "wrong": r["side"] == "abstain"})
        out.append(PlainRun(run, version, r["side"], r["gold"], r["category"], r["outcome"],
                            float(sr.row_costs([r])[0]), calls, r["asked_question"] and r["q"] == 0))
    return out


@dataclass(frozen=True)
class AskDonor:
    cell: tuple
    outcome: tuple            # (outcome class, final message asked a question without an ask_user call)
    next_p: float | None      # P(wrong) of the next gated call, if logged
    has_next: bool            # the agent made another state-changing call after the question


@dataclass
class Donors:
    stop: dict[tuple, Counter] = field(default_factory=lambda: defaultdict(Counter))
    ask: list[AskDonor] = field(default_factory=list)


def donors(root: Path = sr.RESULTS) -> Donors:
    """Final outcomes after a stop (threshold baseline) and after a first-call question (always ask, estimated gate)."""
    import json

    info = _version_info()
    outcomes = {}
    for key in ("act_gate", "always_ask", "value_gate_est"):
        for r in sr.policy_rows(key, root):
            outcomes[(key, r["run"], r["category"], r["task_id"], r["variant"])] = (
                r["outcome"], r["asked_question"] and r["q"] == 0)
    out = Donors()
    for run, version, folder, _ in sr.traced_runs("act_gate", root):
        if json.loads((folder / "controller_trace.json").read_text())["summary"]["abstained"]:
            v = info[version]
            out.stop[cell(v["side"], v["gold"], v["category"])][outcomes[("act_gate", run, *version)]] += 1
    for key in ("always_ask", "value_gate_est"):
        for run, version, folder, _ in sr.traced_runs(key, root):
            dec = sr.decisions(folder)
            if not dec or dec[0].get("applied_move") != "ask":
                continue
            v = info[version]
            nxt = dec[1] if len(dec) > 1 else None
            p = (nxt.get("details") or {}).get("p_wrong") if nxt else None
            out.ask.append(AskDonor(cell(v["side"], v["gold"], v["category"]), outcomes[(key, run, *version)],
                                    None if p is None else float(p), nxt is not None))
    return out


def outcome_cost(outcome, charge_stop_question: bool = False) -> float:
    """Cost of a donor outcome (outcome, stop_question); the stop question is charged only on request."""
    name, stop_question = outcome if isinstance(outcome, tuple) else (outcome, False)
    base = sr.outcome_costs(COSTS.mistake, COSTS.abstain, COSTS.info_factor)[name]
    return base + (COSTS.ask if charge_stop_question and stop_question else 0.0)


def _fallback(keys, c: tuple):
    """The keys of cell c, else those with its side and label, else those with its side; and which level was used."""
    for level, match in (("cell", lambda k: k == c), ("side and label", lambda k: k[:2] == c[:2]),
                         ("side", lambda k: k[0] == c[0])):
        hit = [k for k in keys if match(k)]
        if hit:
            return hit, level
    return [], "none"


def stop_distribution(d: Donors, c: tuple) -> tuple[Counter, str]:
    keys, level = _fallback([k for k, v in d.stop.items() if sum(v.values())], c)
    dist = Counter()
    for k in keys:
        dist += d.stop[k]
    return dist, level


# --------------------------------------------------------------------------- #
# Rules
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Rule:
    name: str
    params: str
    move: Callable[[dict], str]                      # a call's logged inputs -> "act" | "ask" | "abstain"
    passes_after_question: Callable[[float], bool] = lambda p: True  # does the call after a question run?


def threshold_rule(line: float = STOP_LINE) -> Callable[[dict], str]:
    return lambda call: "act" if call["p_wrong"] <= line else "abstain"


def knowno(q: float, direct_block: bool = False, name: str = "KnowNo (verbalized reading probabilities)",
           params: str = "") -> Rule:
    return Rule(name, params,
                lambda c: cf.knowno_move(c["p_wrong"], q, request_left=c["requests_left"] > 0, direct_block=direct_block),
                lambda p: cf.prediction_set(p, q) == {cf.OK})


def crc(tau: float, ask_first: bool, params: str) -> Rule:
    name = "CRC threshold (CORA-style), (ii) ask, stop" if ask_first else "CRC threshold (CORA-style), (i) stop"
    return Rule(name, params, lambda c: cf.crc_move(c["p_wrong"], tau, ask_first, request_left=c["requests_left"] > 0),
                lambda p: p <= tau)


def _q(q: float) -> str:
    return "inf" if math.isinf(q) else f"{q:.3f}"


def rules() -> list[Rule]:
    """The checks, then the pre-specified settings, then the sweeps and sensitivities."""
    first = cf.load_calls(first_only=True)
    every = cf.load_calls()
    out = [Rule("check: threshold baseline", f"act at P(wrong) <= {STOP_LINE:.2f}, else stop", threshold_rule()),
           Rule("check: always ask", "ask at the first call, then act", lambda c: "ask" if c["requests_left"] > 0 else "act")]
    q15 = cf.q_hat(first, 0.15)
    out += [knowno(q15, False, params=f"eps 0.15, q_hat {_q(q15)}, 60 first calls  [pre-specified]"),
            knowno(q15, True, "KnowNo + direct block (B)", f"eps 0.15, q_hat {_q(q15)}, 60 first calls  [pre-specified]")]
    tau05 = cf.crc_threshold(every, 0.05)
    out += [crc(tau05, False, f"alpha 0.05, tau {tau05:.3f}, 141 calls  [pre-specified]"),
            crc(tau05, True, f"alpha 0.05, tau {tau05:.3f}, 141 calls  [pre-specified]")]
    for eps in (0.10, 0.20, 0.25):
        q = cf.q_hat(first, eps)
        out += [knowno(q, False, params=f"eps {eps:.2f}, q_hat {_q(q)}, 60 first calls  [sweep]"),
                knowno(q, True, "KnowNo + direct block (B)", f"eps {eps:.2f}, q_hat {_q(q)}, 60 first calls  [sweep]")]
    qd = cf.q_hat(first, 0.15, delta=0.01)
    qp = cf.q_hat(cf.pair_max_scores(first), 0.15)
    out += [knowno(qd, False, params=f"eps 0.15, delta 0.01, q_hat {_q(qd)}, 60 first calls  [sensitivity]"),
            knowno(qp, False, params=f"eps 0.15, q_hat {_q(qp)}, {len(cf.pair_max_scores(first))} pairs (max)  [sensitivity]")]
    for alpha in (0.10, 0.15):
        tau = cf.crc_threshold(every, alpha)
        out += [crc(tau, False, f"alpha {alpha:.2f}, tau {tau:.3f}, 141 calls  [sweep]"),
                crc(tau, True, f"alpha {alpha:.2f}, tau {tau:.3f}, 141 calls  [sweep]")]
    tau_f = cf.crc_threshold(first, 0.05)
    out += [crc(tau_f, False, f"alpha 0.05, tau {tau_f:.3f}, 60 first calls  [sensitivity]"),
            crc(tau_f, True, f"alpha 0.05, tau {tau_f:.3f}, 60 first calls  [sensitivity]")]
    return out


# --------------------------------------------------------------------------- #
# The estimate
# --------------------------------------------------------------------------- #


def pass_share(rule: Rule, d: Donors) -> tuple[float, int]:
    """pi: the share of the estimated gate's logged next calls (after a first-call question) the rule would run."""
    ps = [a.next_p for a in d.ask if a.next_p is not None]
    return (sum(rule.passes_after_question(p) for p in ps) / len(ps) if ps else 1.0), len(ps)


def ask_distribution(rule: Rule, d: Donors, c: tuple, pi: float) -> tuple[Counter, str]:
    """Weighted outcomes after a first-call question in cell c, with the rule's check of the next call."""
    keys, level = _fallback({a.cell for a in d.ask}, c)
    stop, _ = stop_distribution(d, c)
    n_stop = sum(stop.values())
    dist: Counter = Counter()
    for a in (a for a in d.ask if a.cell in keys):
        if not a.has_next:
            run_share = 1.0
        elif a.next_p is not None:
            run_share = 1.0 if rule.passes_after_question(a.next_p) else 0.0
        else:
            run_share = pi
        dist[a.outcome] += run_share
        for o, k in stop.items():
            dist[o] += (1.0 - run_share) * k / n_stop
    return dist, level


@dataclass
class Estimate:
    expected: float
    best: float
    worst: float
    moves: Counter            # per task run: "all act", "ask", "abstain"
    fallbacks: Counter
    over_step: int = 0        # wrong calls run before the first intervention
    over_ask: int = 0         # questions at a right call
    needless_stop: int = 0    # stops at a right call
    by_group: dict = field(default_factory=dict)  # ask categories (True) / other six (False): (mean cost, asks, runs)


def estimate(rule: Rule, runs: list[PlainRun], d: Donors, charge_stop_question: bool = False,
             pi: float | None = None) -> Estimate:
    """Mean cost per task run of `rule`. pi: the share of donors' next calls that run (None: pass_share's)."""
    if pi is None:
        pi = pass_share(rule, d)[0]
    exp = best = worst = 0.0
    e = Estimate(0, 0, 0, Counter(), Counter())
    group = defaultdict(lambda: [0.0, 0, 0])
    for pr in runs:
        first, at = "act", None
        for c in pr.calls:
            m = rule.move(c)
            if m != "act":
                first, at = m, c
                break
            e.over_step += c["wrong"]
        e.moves["all act" if first == "act" else first] += 1
        g = group[pr.category in sr.ASK_CATEGORIES]
        g[2] += 1
        if first == "act":
            cost = pr.cost + (COSTS.ask if charge_stop_question and pr.stop_question else 0.0)
            exp, best, worst = exp + cost, best + cost, worst + cost
            g[0] += cost
            continue
        e.over_ask += first == "ask" and not at["wrong"]
        e.needless_stop += first == "abstain" and not at["wrong"]
        g[1] += first == "ask"
        dist, level = (ask_distribution(rule, d, pr.cell, pi) if first == "ask" else stop_distribution(d, pr.cell))
        e.fallbacks[level] += 1
        extra = COSTS.ask if first == "ask" else 0.0
        costs = {o: outcome_cost(o, charge_stop_question) + extra for o, w in dist.items() if w > 0}
        total = sum(w for o, w in dist.items() if w > 0)
        mean = sum(costs[o] * dist[o] for o in costs) / total
        exp, best, worst = exp + mean, best + min(costs.values()), worst + max(costs.values())
        g[0] += mean
    n = len(runs)
    e.expected, e.best, e.worst = exp / n, best / n, worst / n
    e.by_group = {k: (v[0] / v[2], v[1], v[2]) for k, v in group.items()}
    return e


def measured(key: str, charge_stop_question: bool = False) -> float:
    return float(sr.row_costs(sr.policy_rows(key), charge_stop_question=charge_stop_question).mean())


# --------------------------------------------------------------------------- #
# Diagnostics of the KnowNo set on the test calls, and development against test
# --------------------------------------------------------------------------- #


def set_diagnostics(q: float, runs: list[PlainRun], epsilon: float) -> list[str]:
    """Pre-help coverage and the share of each set on the plain agent's test calls, and where the rule first
    intervenes, call by call."""
    lines = []
    for label, calls in (("first calls", [pr.calls[0] for pr in runs if pr.calls]),
                         ("all calls", [c for pr in runs for c in pr.calls])):
        sets = Counter(cf.set_name(cf.prediction_set(c["p_wrong"], q)) for c in calls)
        cov = sum((cf.NOT if c["wrong"] else cf.OK) in cf.prediction_set(c["p_wrong"], q) for c in calls) / len(calls)
        lines.append(f"  test {label} (n={len(calls)}): coverage {cov:.3f} against the target {1 - epsilon:.2f}; sets "
                     + ", ".join(f"{k} {v / len(calls):.2f}" for k, v in sorted(sets.items())))
    where = Counter()
    for pr in runs:
        if not pr.calls:
            where["no state-changing call"] += 1
            continue
        for i, c in enumerate(pr.calls, 1):
            s = cf.prediction_set(c["p_wrong"], q)
            if s != {cf.OK}:
                where[f"call {i}: set {cf.set_name(s)} ({'wrong' if c['wrong'] else 'right'} call)"] += 1
                break
        else:
            where["runs every call (set {OK} each time)"] += 1
    lines.append("  first call that is not {OK}, call by call (204 plain task runs):")
    lines += [f"    {k}: {v}" for k, v in sorted(where.items())]
    return lines


def dev_vs_test(runs: list[PlainRun]) -> list[str]:
    dev = cf.load_calls(first_only=True)
    import csv

    with open(cf.ALL_CALLS, newline="") as fh:
        dev_rows = [r for r in csv.DictReader(fh) if r["first"] == "1"]
    test = [(pr.category, pr.calls[0]["wrong"]) for pr in runs if pr.calls]
    dev_cat = Counter(r["category"] for r in dev_rows)
    test_cat = Counter(c for c, _ in test)
    lines = [f"  first calls that are wrong: development {sum(c.wrong for c in dev)}/{len(dev)} = "
             f"{sum(c.wrong for c in dev) / len(dev):.3f}, test {sum(w for _, w in test)}/{len(test)} = "
             f"{sum(w for _, w in test) / len(test):.3f}",
             f"  first calls in the two ask categories: development {sum(dev_cat[c] for c in sr.ASK_CATEGORIES)}/{len(dev)}, "
             f"test {sum(test_cat[c] for c in sr.ASK_CATEGORIES)}/{len(test)}",
             "  first calls by category (development / test):"]
    for c in sorted(set(dev_cat) | set(test_cat)):
        lines.append(f"    {c:34s} {dev_cat[c]:3d} ({dev_cat[c] / len(dev):.2f})   {test_cat[c]:3d} ({test_cat[c] / len(test):.2f})")
    return lines


def main() -> None:
    runs = plain_runs()
    d = donors()
    n_runs = len({pr.run for pr in runs})
    print(f"{len(runs)} plain task runs ({n_runs} runs of {len(runs) // n_runs} task versions); "
          f"{sum(not pr.calls for pr in runs)} reached no state-changing call.")
    print("\nDonor outcomes (counts) by cell (side, label, ask category):")
    print("  after a stop:")
    for c in sorted(d.stop):
        merged = Counter()
        for (o, _), k in d.stop[c].items():
            merged[o] += k
        print(f"    {c}: {dict(merged)}")
    print("  after a first-call question (next call: none / logged P(wrong) / not scored):")
    for c in sorted({a.cell for a in d.ask}):
        here = [a for a in d.ask if a.cell == c]
        merged = Counter(a.outcome[0] for a in here)
        nxt = (sum(not a.has_next for a in here), sum(a.next_p is not None for a in here),
               sum(a.has_next and a.next_p is None for a in here))
        print(f"    {c}: {dict(merged)}; next call {nxt[0]} / {nxt[1]} / {nxt[2]}")

    print("\nPer 68-version run: versions on which the rule runs every call / asks first / stops first; questions per task")
    print("run; over-steps, over-asks and needless stops (per 68-version run, up to the first intervention). Expected cost")
    print("with pi from the logged next calls, best and worst case, the expected cost at pi = 0 and pi = 1, and the")
    print("expected cost with every question charged (a stop whose final message asks costs 1).")
    head = (f"{'rule':42s} {'parameters':66s} {'act':>5s} {'ask':>5s} {'stop':>5s} {'q/run':>6s} {'o-step':>6s} "
            f"{'o-ask':>6s} {'n-stop':>6s} {'exp.':>6s} {'best':>6s} {'worst':>6s} {'pi':>9s} {'pi=0':>6s} {'pi=1':>6s} "
            f"{'charged':>7s}")
    print(head)
    print("-" * len(head))
    results = []
    for rule in rules():
        e = estimate(rule, runs, d)
        pi, n_pi = pass_share(rule, d)
        lo, hi = estimate(rule, runs, d, pi=0.0), estimate(rule, runs, d, pi=1.0)
        charged = estimate(rule, runs, d, charge_stop_question=True)
        m = {k: v / n_runs for k, v in e.moves.items()}
        asks = e.moves.get("ask", 0)
        gated = asks and not rule.name.startswith("check")  # the always-ask check runs every call after its question
        pi_text = f"{pi:.2f} ({n_pi})" if gated else "-"
        bounds = f"{lo.expected:6.2f} {hi.expected:6.2f}" if gated else f"{'-':>6s} {'-':>6s}"
        print(f"{rule.name:42s} {rule.params:66s} {m.get('all act', 0):5.1f} {m.get('ask', 0):5.1f} "
              f"{m.get('abstain', 0):5.1f} {asks / len(runs):6.2f} {e.over_step / n_runs:6.1f} {e.over_ask / n_runs:6.1f} "
              f"{e.needless_stop / n_runs:6.1f} {e.expected:6.2f} {e.best:6.2f} {e.worst:6.2f} {pi_text:>9s} "
              f"{bounds} {charged.expected:7.2f}")
        results.append((rule, e))
    print("\nBy task group: expected cost per task run and questions per task run, in the two ask categories (where the")
    print("missing information is with the user) and in the other six:")
    for rule, e in results:
        a, o = e.by_group.get(True, (0, 0, 1)), e.by_group.get(False, (0, 0, 1))
        print(f"  {rule.name:42s} {rule.params:66s} ask categories {a[0]:5.2f} (q/run {a[1] / a[2]:.2f})   "
              f"other six {o[0]:5.2f} (q/run {o[1] / o[2]:.2f})")
    print("\nMeasured on the test set: plain agent", f"{measured('plain'):.2f}, threshold baseline {measured('act_gate'):.2f},",
          f"always-ask baseline {measured('always_ask'):.2f}, estimated value gate {measured('value_gate_est'):.2f};",
          "with every question charged: " + ", ".join(f"{measured(k, True):.2f}" for k in
                                                      ("plain", "act_gate", "always_ask", "value_gate_est")) + ".")
    print("Measured by group (ask categories / other six):", ", ".join(
        f"{k} {sr.row_costs([r for r in sr.policy_rows(k) if r['category'] in sr.ASK_CATEGORIES]).mean():.2f} / "
        f"{sr.row_costs([r for r in sr.policy_rows(k) if r['category'] not in sr.ASK_CATEGORIES]).mean():.2f}"
        for k in sr.KEYS) + ".")

    q15 = cf.q_hat(cf.load_calls(first_only=True), 0.15)
    print(f"\nKnowNo set on the plain agent's test calls (eps 0.15, q_hat {_q(q15)}, 60 development first calls):")
    print("\n".join(set_diagnostics(q15, runs, 0.15)))
    print("\nDevelopment (calibration) against test, first state-changing calls:")
    print("\n".join(dev_vs_test(runs)))


if __name__ == "__main__":
    main()
