"""Calibration of the two conformal baselines on the development calls (baselines/conformal.py). No model calls.

KnowNo (verbalized reading probabilities): q_hat and the P(wrong) bands of each prediction set for a sweep of epsilon
(0.15 is the pre-specified level), on the 60 development first calls (the calibration set the policy uses), with three
variants of q_hat for comparison: the released KnowNo code's numpy quantile, Ren et al.'s calibration-conditional
version (delta = 0.01) and the task pair as the unit (each pair scored by the largest score of its first calls). For
each: the share of calibration calls with each set (in sample) and the coverage when each task pair is held out and
q_hat is computed from the other pairs.

CRC threshold (CORA-style): tau_hat for alpha 0.05 (pre-specified), 0.10 and 0.15, on all 141 scored development calls
(as CORA pools all steps) and on the 60 first calls, with the in-sample rate of wrong calls let through and of
stops at right calls.

    python analysis/conformal_calibration.py
"""
from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from baselines import conformal as cf  # noqa: E402

EPSILONS = (0.10, 0.15, 0.20, 0.25)
ALPHAS = (0.05, 0.10, 0.15)


def _q(q: float) -> str:
    return "inf" if math.isinf(q) else f"{q:.3f}"


def knowno_lines(calls: list[cf.Call]) -> list[str]:
    n = len(calls)
    pair_scores = cf.pair_max_scores(calls)
    lines = [f"KnowNo, {n} development first calls ({sum(c.wrong for c in calls)} wrong) from "
             f"{len({c.pair for c in calls})} task pairs:",
             f"  {'eps':>5s} {'k':>3s} {'q_hat':>6s} {'numpy':>6s} {'k(d)':>4s} {'q(d)':>6s} {'pairs':>6s}  bands of the "
             f"q_hat set; in-sample shares; leave-one-pair-out coverage"]
    for eps in EPSILONS:
        q = cf.q_hat(calls, eps)
        sets = Counter(cf.set_name(cf.prediction_set(c.p_wrong, q)) for c in calls)
        lopo = cf.leave_one_pair_out(calls, eps)
        lines.append(
            f"  {eps:5.2f} {cf.rank(n, eps):3d} {_q(q):>6s} {_q(cf.q_hat_numpy(calls, eps)):>6s} "
            f"{cf.rank_delta(n, eps, 0.01):4d} {_q(cf.q_hat(calls, eps, delta=0.01)):>6s} "
            f"{_q(cf.q_hat(pair_scores, eps)):>6s}  " + "; ".join(f"{k} {v}" for k, v in cf.bands(q).items())
            + "; in sample " + ", ".join(f"{k} {v / n:.2f}" for k, v in sorted(sets.items()))
            + f"; coverage {lopo['coverage']:.3f} (target {1 - eps:.2f})")
    lines.append("  k: rank of q_hat, ceil((N + 1)(1 - eps)); numpy: the released code's quantile (one rank higher when"
                 " k < N); k(d), q(d): delta = 0.01; pairs: one score per pair (its largest), N = "
                 f"{len(pair_scores)}")
    return lines


def crc_lines(label: str, calls: list[cf.Call]) -> list[str]:
    n, wrong = len(calls), sum(c.wrong for c in calls)
    lines = [f"CRC threshold, {label} ({n} calls, {wrong} wrong):"]
    for alpha in ALPHAS:
        tau = cf.crc_threshold(calls, alpha)
        through = sum(c.wrong and c.p_wrong <= tau for c in calls)
        stops = sum(not c.wrong and c.p_wrong > tau for c in calls)
        lines.append(f"  alpha {alpha:.2f}: tau_hat {tau:.3f} (allowed wrong-and-run calls "
                     f"{math.floor(round(alpha * (n + 1), 9)) - 1}); in sample: wrong and run {through}/{n} = "
                     f"{through / n:.3f}, right and stopped {stops}/{n - wrong} = {stops / (n - wrong):.3f}")
    return lines


def main() -> None:
    first = cf.load_calls(first_only=True)
    print("\n".join(knowno_lines(first)))
    print()
    print("\n".join(crc_lines("all scored development calls", cf.load_calls())))
    print("\n".join(crc_lines("development first calls", first)))


if __name__ == "__main__":
    main()
