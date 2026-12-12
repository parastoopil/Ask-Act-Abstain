"""Every number of the re-scoring experiment, from the per-call tables. No model calls.

Reads dev_evidence/rescoring_development.csv and rescoring/rescoring_test.csv (written by rescoring/run_wide.py: one
row per first call, the narrow and the wide P(wrong)). Development and test are never pooled. For each set:

  * AUROC of P(wrong) for wrong against right calls, overall and by group (ask categories / other six);
  * at the 0.30 line (and 0.23, secondary): right calls above it (false alarms), wrong calls at or below it (misses),
    and the one-step cost of the act-or-stop rule, 10 per miss and 3 per false alarm;
  * a 5-bin reliability table, and the correlation of the two arms.
Intervals: 95% percentile bootstrap over task pairs (all calls of a drawn pair kept together, the same draw for both
arms, so differences are paired), 5,000 resamples, seed 0. Draws without both a wrong and a right call are dropped
for AUROC (their number is printed).

Then decision rule (b) of baselines/PROTOCOL.md on the development table, and, if the test table holds wide scores,
the offline estimate (analysis/offline_policy_estimate.py) of the mean test cost of the threshold rule, the CRC rule
and KnowNo fed the wide first-call scores, recalibrated on the wide development first calls where the rule has a
calibration step. Later calls of a test run keep their narrow scores.

    python rescoring/analyze.py
"""
from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for _p in (str(REPO / "analysis"), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TABLES = {"development": REPO / "dev_evidence" / "rescoring_development.csv", "test": HERE / "rescoring_test.csv"}
ARMS = ("narrow", "wide")
LINE, SECOND_LINE = 0.30, 0.23
MISS, FALSE_ALARM = 10.0, 3.0
RESAMPLES, SEED = 5000, 0
BINS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def load(path: Path) -> list[dict]:
    """Rows with both arms scored."""
    if not Path(path).exists():
        return []
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        if r["wide_p_wrong"] == "":
            continue
        out.append({**r, "wrong": r["wrong"] == "1", "narrow": float(r["narrow_p_wrong"]),
                    "wide": float(r["wide_p_wrong"]), "pair": (r["category"], r["task_id"])})
    return out


def auroc(p: np.ndarray, wrong: np.ndarray) -> float:
    pos, neg = p[wrong], p[~wrong]
    if len(pos) == 0 or len(neg) == 0:
        return math.nan
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum())
                 / (len(pos) * len(neg)))


def at_line(p: np.ndarray, wrong: np.ndarray, line: float) -> dict[str, float]:
    misses = int((wrong & (p <= line)).sum())
    alarms = int((~wrong & (p > line)).sum())
    return {"misses": misses, "false_alarms": alarms, "cost": MISS * misses + FALSE_ALARM * alarms,
            "miss_share": misses / max(1, int(wrong.sum())), "alarm_share": alarms / max(1, int((~wrong).sum()))}


def _pairs(rows: list[dict]) -> list[list[int]]:
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["pair"]].append(i)
    return list(groups.values())


def bootstrap(rows: list[dict], stat, resamples: int = RESAMPLES, seed: int = SEED) -> dict[str, tuple]:
    """stat(rows-as-arrays) -> {name: value}; returns {name: (value, low, high, dropped draws)}."""
    arrays = _arrays(rows)
    point = stat(*arrays)
    groups = _pairs(rows)
    rng = np.random.default_rng(seed)
    draws = defaultdict(list)
    for _ in range(resamples):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        for k, v in stat(*(a[idx] for a in arrays)).items():
            draws[k].append(v)
    out = {}
    for k, v in point.items():
        d = np.array(draws[k], dtype=float)
        ok = d[~np.isnan(d)]
        lo, hi = (np.percentile(ok, [2.5, 97.5]) if len(ok) else (math.nan, math.nan))
        out[k] = (v, float(lo), float(hi), int(np.isnan(d).sum()))
    return out


def _arrays(rows):
    return (np.array([r["narrow"] for r in rows]), np.array([r["wide"] for r in rows]),
            np.array([r["wrong"] for r in rows], dtype=bool))


def separation(narrow, wide, wrong) -> dict[str, float]:
    a, b = auroc(narrow, wrong), auroc(wide, wrong)
    out = {"auroc_narrow": a, "auroc_wide": b, "auroc_diff": b - a}
    for line, tag in ((LINE, "30"), (SECOND_LINE, "23")):
        n, w = at_line(narrow, wrong, line), at_line(wide, wrong, line)
        out[f"cost{tag}_narrow"], out[f"cost{tag}_wide"] = n["cost"] / len(wrong), w["cost"] / len(wrong)
        out[f"cost{tag}_diff"] = (w["cost"] - n["cost"]) / len(wrong)
    return out


def reliability(p: np.ndarray, wrong: np.ndarray) -> list[tuple]:
    out = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1.0 else (p <= hi))
        out.append((lo, hi, int(m.sum()), float(p[m].mean()) if m.any() else math.nan,
                    float(wrong[m].mean()) if m.any() else math.nan))
    return out


def adopt(rows: list[dict]) -> tuple[bool, float, float]:
    """Decision rule (b): adopt the wide scorer unless its one-step cost at 0.30 on development is higher."""
    narrow, wide, wrong = _arrays(rows)
    n, w = at_line(narrow, wrong, LINE)["cost"], at_line(wide, wrong, LINE)["cost"]
    return w <= n, n, w


def _ci(v) -> str:
    return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"


def set_lines(name: str, rows: list[dict]) -> list[str]:
    narrow, wide, wrong = _arrays(rows)
    lines = [f"## {name}: {len(rows)} first calls, {int(wrong.sum())} wrong, {len(_pairs(rows))} task pairs"]
    for label, keep in (("all", lambda r: True), ("ask categories", lambda r: r["group"] == "ask"),
                        ("other six", lambda r: r["group"] == "other")):
        sub = [r for r in rows if keep(r)]
        if not sub:
            continue
        b = bootstrap(sub, separation)
        n_w = sum(r["wrong"] for r in sub)
        lines.append(f"  {label} (n={len(sub)}, {n_w} wrong): AUROC narrow {_ci(b['auroc_narrow'])}, wide "
                     f"{_ci(b['auroc_wide'])}, wide minus narrow {_ci(b['auroc_diff'])}"
                     + (f" ({b['auroc_diff'][3]} draws without both kinds dropped)" if b['auroc_diff'][3] else ""))
        lines.append(f"    one-step cost per call at 0.30: narrow {_ci(b['cost30_narrow'])}, wide {_ci(b['cost30_wide'])}, "
                     f"difference {_ci(b['cost30_diff'])}; at 0.23: narrow {b['cost23_narrow'][0]:.3f}, wide "
                     f"{b['cost23_wide'][0]:.3f}, difference {_ci(b['cost23_diff'])}")
        for line in (LINE, SECOND_LINE):
            sn, sw = at_line(*_arrays(sub)[::2], line), at_line(*_arrays(sub)[1:], line)
            lines.append(f"    at {line:.2f}: misses narrow {sn['misses']} ({sn['miss_share']:.2f}) wide {sw['misses']} "
                         f"({sw['miss_share']:.2f}); false alarms narrow {sn['false_alarms']} ({sn['alarm_share']:.2f}) "
                         f"wide {sw['false_alarms']} ({sw['alarm_share']:.2f})")
    lines.append(f"  correlation of narrow and wide P(wrong): Pearson {np.corrcoef(narrow, wide)[0, 1]:.3f}, "
                 f"Spearman {_spearman(narrow, wide):.3f}; mean P(wrong) narrow {narrow.mean():.3f}, wide {wide.mean():.3f}")
    lines.append("  reliability (bin of P(wrong): calls, mean P(wrong), share wrong) narrow | wide:")
    for (lo, hi, n1, m1, w1), (_, _, n2, m2, w2) in zip(reliability(narrow, wrong), reliability(wide, wrong)):
        lines.append(f"    [{lo:.1f}, {hi:.1f}{']' if hi == 1.0 else ')'}: {n1:3d} {m1:5.2f} {w1:5.2f} | "
                     f"{n2:3d} {m2:5.2f} {w2:5.2f}")
    return lines


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    def ranks(x):
        order = x.argsort()
        r = np.empty(len(x))
        r[order] = np.arange(len(x))
        for v in np.unique(x):  # average ranks for ties
            m = x == v
            r[m] = r[m].mean()
        return r
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


# --------------------------------------------------------------------------- #
# Offline estimates on the test set with wide first-call scores
# --------------------------------------------------------------------------- #


def wide_calibration(dev: list[dict]):
    """Calibration calls with wide scores: the 60 first calls, and the 141 calls with the first calls wide."""
    from baselines import conformal as cf

    wide = {(r["run"], r["category"], r["task_id"], r["side"]): r["wide"] for r in dev}
    first = [cf.Call(r["wide"], r["wrong"], r["pair"]) for r in dev]
    every = []
    with open(cf.ALL_CALLS, newline="") as fh:
        for r in csv.DictReader(fh):
            key = (r["run"], r["category"], r["task_id"], r["task_type"])
            p = wide[key] if r["first"] == "1" and key in wide else float(r["p_wrong"])
            every.append(cf.Call(p, r["wrong"] == "1", (r["category"], r["task_id"]), r["first"] == "1"))
    return first, every


def estimate_lines(dev: list[dict], test: list[dict]) -> list[str]:
    import offline_policy_estimate as ope
    from baselines import conformal as cf

    runs, donors = ope.plain_runs(), ope.donors()
    wide_first = {r["call_id"]: r["wide"] for r in test}
    wide_runs = []
    for pr in runs:
        key = f"test:r{pr.run}:{'/'.join(pr.version)}"
        calls = [dict(c) for c in pr.calls]
        if calls and key in wide_first:
            calls[0]["p_wrong"] = wide_first[key]
        wide_runs.append(ope.PlainRun(pr.run, pr.version, pr.side, pr.gold, pr.category, pr.outcome, pr.cost, calls,
                                      pr.stop_question))
    first_w, every_w = wide_calibration(dev)
    first_n, every_n = cf.load_calls(first_only=True), cf.load_calls()
    q_w, q_n = cf.q_hat(first_w, 0.15), cf.q_hat(first_n, 0.15)
    t_n = cf.crc_threshold(every_n, 0.05)
    t_w_first, t_w_every = cf.crc_threshold(first_w, 0.05), cf.crc_threshold(every_w, 0.05)
    rules = [
        ("threshold rule at 0.30", ope.Rule("threshold", "", ope.threshold_rule(0.30)), "narrow", runs),
        ("threshold rule at 0.30", ope.Rule("threshold", "", ope.threshold_rule(0.30)), "wide", wide_runs),
        (f"CRC (i) alpha 0.05, tau {t_n:.3f} (141 narrow calls)", ope.crc(t_n, False, ""), "narrow", runs),
        (f"CRC (i) alpha 0.05, tau {t_w_first:.3f} (60 wide first calls)", ope.crc(t_w_first, False, ""), "wide",
         wide_runs),
        (f"CRC (i) alpha 0.05, tau {t_w_every:.3f} (141 calls, first calls wide)", ope.crc(t_w_every, False, ""), "wide",
         wide_runs),
        (f"KnowNo eps 0.15, q_hat {q_n:.3f} (60 narrow first calls)", ope.knowno(q_n), "narrow", runs),
        (f"KnowNo eps 0.15, q_hat {q_w:.3f} (60 wide first calls)", ope.knowno(q_w), "wide", wide_runs),
    ]
    lines = ["## Offline estimate of the mean test cost per task version (the estimator of "
             "analysis/offline_policy_estimate.py; it reads 0.10 high for stop rules)",
             f"  {len(wide_first)} test first calls take the wide score; later calls keep the narrow score."]
    for name, rule, arm, rs in rules:
        e = ope.estimate(rule, rs, donors)
        m = {k: v / 3 for k, v in e.moves.items()}
        lines.append(f"  {arm:6s} {name:58s} act {m.get('all act', 0):5.1f} ask {m.get('ask', 0):5.1f} "
                     f"stop {m.get('abstain', 0):5.1f}  expected {e.expected:.2f} [best {e.best:.2f}, worst {e.worst:.2f}]")
    return lines


def main() -> None:
    dev, test = load(TABLES["development"]), load(TABLES["test"])
    if not dev:
        sys.exit("no development table with wide scores yet")
    print("\n".join(set_lines("Development", dev)))
    ok, n, w = adopt(dev)
    print(f"\nDecision rule (b): one-step cost at 0.30 on the {len(dev)} development calls, narrow {n:.0f}, wide {w:.0f}: "
          + ("the wide scorer is adopted." if ok else "the wide scorer is worse: not adopted."))
    if test:
        print()
        print("\n".join(set_lines("Test", test)))
        print()
        print("\n".join(estimate_lines(dev, test)))


if __name__ == "__main__":
    main()
