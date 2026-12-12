"""Conformal pieces of the two ask-for-help baselines. Pure functions: no model calls, no gate harness, no benchmark.

KnowNo (verbalized reading probabilities), after Ren et al., "Robots That Ask For Help" (2023), for one
state-changing call. Ren et al. score their options with the next-token probabilities of option letters; here the
score is the risk scorer's stated probabilities (P(wrong) is one minus the probability of the readings that match
the proposed call):

    options        OK (the proposed call is what the user wants) and NOT
    scores         f(OK) = 1 - P(wrong),  f(NOT) = P(wrong)
    nonconformity  s = 1 - f(true option) on calibration calls with known labels
    q_hat          the k-th smallest of the N calibration scores, k = ceil((N + 1)(1 - epsilon)); infinity when
                   k > N (the set then holds both options at every call, so the policy always asks)
    set            C = {y : f(y) >= 1 - q_hat}:  OK in C iff P(wrong) <= q_hat,  NOT in C iff P(wrong) >= 1 - q_hat

With q_hat >= 0.5 the two conditions overlap (both options in the set for 1 - q_hat <= P(wrong) <= q_hat); with
q_hat < 0.5 there is a middle band where the set is empty. Under exchangeability of the calibration calls and the
test call, the set holds the true option with probability at least 1 - epsilon (marginal coverage). Ren et al. also
give a version that holds with probability 1 - delta over the draw of the calibration set (their eq. 2): the coverage
of the k-th order statistic is Beta(k, N + 1 - k), and k is the smallest rank with P(coverage < 1 - epsilon) <= delta,
i.e. P(Binomial(N, 1 - epsilon) >= k) <= delta (`rank_delta`).

Their released code takes numpy.quantile(scores, k / N, method="higher"); for k < N that is the (k + 1)-th
smallest score, one rank above the k-th order statistic of the theory. `q_hat` follows the theory; `q_hat_numpy` gives
the released code's value, for comparison.

Conformal risk control (Angelopoulos et al., "Conformal Risk Control", 2022), as CORA uses it for agent steps: with
score s = P(wrong) and loss L(tau) = 1{call wrong} * 1{s <= tau} (a wrong call let through), tau_hat is the largest t
among minus infinity and the distinct calibration scores with #{wrong calls with s <= t} <= floor(alpha (n + 1)) - 1,
equivalently (#{...} + 1) / (n + 1) <= alpha. Then the expected share of decisions that are wrong and let through
is at most alpha (marginally, under exchangeability). Needless stops carry no loss here, so the guarantee says nothing
about them. If only minus infinity qualifies, the line is minus infinity: every call is stopped.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

REPO = Path(__file__).resolve().parent.parent
ALL_CALLS = REPO / "dev_evidence" / "dev_scored_calls.csv"
RESCORED_FIRST_CALLS = REPO / "dev_evidence" / "rescoring_development.csv"  # the 60 first calls, narrow and wide
OK, NOT = "OK", "NOT"


@dataclass(frozen=True)
class Call:
    """One calibration call: its risk score, whether it was wrong, the task pair it came from, and whether it was
    the run's first state-changing call."""

    p_wrong: float
    wrong: bool
    pair: tuple[str, str]
    first: bool = True


def load_calls(path: Path | str = ALL_CALLS, first_only: bool = False) -> list[Call]:
    """Calibration calls from dev_evidence/dev_scored_calls.csv (or any CSV with the same columns)."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    calls = [Call(float(r["p_wrong"]), r["wrong"] == "1", (r["category"], r["task_id"]), r.get("first", "1") == "1")
             for r in rows]
    return [c for c in calls if c.first] if first_only else calls


def load_rescored_calls(path: Path | str = RESCORED_FIRST_CALLS, arm: str = "wide") -> list[Call]:
    """The development first calls of the re-scoring table, with the `arm` ("wide" or "narrow") P(wrong)."""
    if arm not in ("wide", "narrow"):
        raise ValueError(f"arm must be wide or narrow, not {arm!r}")
    with open(path, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r[f"{arm}_p_wrong"] != ""]
    if not rows:
        raise ValueError(f"no {arm} scores in {path}")
    return [Call(float(r[f"{arm}_p_wrong"]), r["wrong"] == "1", (r["category"], r["task_id"])) for r in rows]


def load_first_calls_jsonl(path: Path | str) -> list[Call]:
    """The first calls of dev_evidence/value_gate_est_first_calls.jsonl, as calibration calls."""
    out = []
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        out.append(Call(float(r["p_wrong"]), bool(r["wrong"]), (r["category"], r["task_id"])))
    return out


def _ceil(x: float) -> int:
    return math.ceil(round(x, 9))  # (N + 1)(1 - epsilon) can land a hair above an integer in floating point


def _floor(x: float) -> int:
    return math.floor(round(x, 9))


# --------------------------------------------------------------------------- #
# KnowNo prediction set
# --------------------------------------------------------------------------- #


def nonconformity(call: Call) -> float:
    """1 - f(true option): P(wrong) for a right call, 1 - P(wrong) for a wrong one."""
    return 1.0 - call.p_wrong if call.wrong else call.p_wrong


def pair_max_scores(calls: Iterable[Call]) -> list[float]:
    """One score per task pair, the largest nonconformity score of its calls (a pair is then the exchangeable unit)."""
    by_pair: dict[tuple[str, str], float] = {}
    for c in calls:
        by_pair[c.pair] = max(by_pair.get(c.pair, 0.0), nonconformity(c))
    return list(by_pair.values())


def rank(n: int, epsilon: float) -> int:
    """k = ceil((n + 1)(1 - epsilon)), the rank of q_hat among n calibration scores (k > n: no finite q_hat)."""
    return _ceil((n + 1) * (1.0 - epsilon))


def rank_delta(n: int, epsilon: float, delta: float) -> int:
    """The smallest rank k with P(Binomial(n, 1 - epsilon) >= k) <= delta (n + 1 if no rank is high enough)."""
    p = 1.0 - epsilon
    tail = 0.0  # P(Binomial >= k), summed from k = n downwards
    k_ok = n + 1
    for k in range(n, 0, -1):
        tail += math.comb(n, k) * p ** k * (1 - p) ** (n - k)
        if tail > delta:
            break
        k_ok = k
    return k_ok


def _scores(calls_or_scores: Iterable[Call] | Iterable[float]) -> list[float]:
    return sorted(nonconformity(x) if isinstance(x, Call) else float(x) for x in calls_or_scores)


def q_hat(calls_or_scores: Iterable[Call] | Iterable[float], epsilon: float, delta: float | None = None) -> float:
    """The k-th smallest nonconformity score (k from `rank`, or from `rank_delta` when delta is given); infinity
    when k exceeds the number of scores."""
    scores = _scores(calls_or_scores)
    n = len(scores)
    if n == 0:
        raise ValueError("no calibration scores")
    k = rank(n, epsilon) if delta is None else rank_delta(n, epsilon, delta)
    return math.inf if k > n else scores[k - 1]


def q_hat_numpy(calls_or_scores: Iterable[Call] | Iterable[float], epsilon: float) -> float:
    """The released KnowNo code's value: numpy.quantile(scores, k / N, method="higher") (infinity when k > N)."""
    import numpy as np

    scores = _scores(calls_or_scores)
    n = len(scores)
    k = rank(n, epsilon)
    return math.inf if k > n else float(np.quantile(scores, k / n, method="higher"))


def prediction_set(p_wrong: float, qhat: float) -> frozenset[str]:
    """C = {y : f(y) >= 1 - q_hat} over {OK, NOT}."""
    out = set()
    if 1.0 - p_wrong >= 1.0 - qhat:
        out.add(OK)
    if p_wrong >= 1.0 - qhat:
        out.add(NOT)
    return frozenset(out)


def set_name(s: frozenset[str]) -> str:
    return {frozenset({OK}): "{OK}", frozenset({NOT}): "{NOT}", frozenset({OK, NOT}): "both"}.get(s, "empty")


def knowno_move(p_wrong: float, qhat: float, request_left: bool = True, after_question: bool = False,
                direct_block: bool = False) -> str:
    """The help rule: run only when C = {OK}. Otherwise ask one question while a request is left, else stop. On the
    call after a question there is no second question: run if C = {OK}, else stop. direct_block (variant B):
    C = {NOT} stops at once instead of asking."""
    s = prediction_set(p_wrong, qhat)
    if s == {OK}:
        return "act"
    if after_question or not request_left or (direct_block and s == {NOT}):
        return "abstain"
    return "ask"


def bands(qhat: float) -> dict[str, str]:
    """The P(wrong) ranges of each prediction set, as text."""
    if math.isinf(qhat):
        return {"both": "every P(wrong) (q_hat is infinite: too few calibration calls for this epsilon)"}
    lo, hi = min(qhat, 1.0 - qhat), max(qhat, 1.0 - qhat)
    if qhat >= 0.5:
        return {"{OK}": f"P(wrong) < {lo:.3f}", "both": f"{lo:.3f} <= P(wrong) <= {hi:.3f}",
                "{NOT}": f"P(wrong) > {hi:.3f}"}
    return {"{OK}": f"P(wrong) <= {lo:.3f}", "empty": f"{lo:.3f} < P(wrong) < {hi:.3f}",
            "{NOT}": f"P(wrong) >= {hi:.3f}"}


def covered(call: Call, qhat: float) -> bool:
    return (NOT if call.wrong else OK) in prediction_set(call.p_wrong, qhat)


def leave_one_pair_out(calls: Sequence[Call], epsilon: float) -> dict[str, float]:
    """Coverage and set sizes when each task pair is held out and q_hat is computed on the other pairs' calls."""
    by_pair = defaultdict(list)
    for c in calls:
        by_pair[c.pair].append(c)
    hits = n = singles = 0
    for pair, held in by_pair.items():
        q = q_hat([c for c in calls if c.pair != pair], epsilon)
        for c in held:
            n += 1
            hits += covered(c, q)
            singles += len(prediction_set(c.p_wrong, q)) == 1
    return {"coverage": hits / n, "singleton": singles / n, "n": n, "pairs": len(by_pair)}


# --------------------------------------------------------------------------- #
# Conformal risk control
# --------------------------------------------------------------------------- #


def crc_loss(calls: Sequence[Call], tau: float) -> float:
    """(k + 1) / (n + 1): k wrong calls with P(wrong) <= tau among n calibration calls."""
    k = sum(c.wrong and c.p_wrong <= tau for c in calls)
    return (k + 1) / (len(calls) + 1)


def crc_threshold(calls: Sequence[Call], alpha: float) -> float:
    """tau_hat: the largest t in {-inf} and the distinct calibration scores with
    #{wrong calls with P(wrong) <= t} <= floor(alpha (n + 1)) - 1; -inf means stop at every call."""
    allowed = _floor(alpha * (len(calls) + 1)) - 1
    best = -math.inf
    for t in sorted({c.p_wrong for c in calls}):
        if sum(c.wrong and c.p_wrong <= t for c in calls) <= allowed:
            best = t
    return best


def crc_move(p_wrong: float, tau: float, ask_first: bool = False, request_left: bool = True,
             after_question: bool = False) -> str:
    """Run at P(wrong) <= tau_hat. Above it: (i) stop; (ii) with ask_first, ask once while a request is left, and
    stop if the call after the question is still above the line."""
    if p_wrong <= tau:
        return "act"
    if ask_first and request_left and not after_question:
        return "ask"
    return "abstain"
