"""KnowNo (verbalized reading probabilities) as a gate harness policy (policy name `knowno_style`). Not yet run.

After Ren et al., "Robots That Ask For Help" (2023). They score their options with the next-token probabilities
of option letters; here they are the risk scorer's stated probabilities. At each state-changing call the scorer gives
P(wrong); the options OK and NOT score 1 - P(wrong) and P(wrong), and the conformal quantile q_hat
(baselines/conformal.py) turns them into a prediction set C. The help rule is theirs: act alone only on a
singleton,

    C = {OK}                      run the call
    anything else                 ask the user one question (baselines/asking.py: the proposed call, the strongest
    (both, empty, or {NOT})       other reading, "something else, or don't do it") if the harness allows a request
                                  for this call; otherwise stop
    the call after a question     run if C = {OK}, otherwise stop (no second question for it)

Variant B, "KnowNo + direct block" (KNOWNO_VARIANT=direct_block), stops at once when C = {NOT}. No look-ups. The
request budget is the harness's: one per distinct call, two per run, as for the estimated gate.

Scorer and calibration (fixed in the factory, build_policy; amendment 1 of baselines/PROTOCOL.md): the wide-context
scorer (estimated_gate/wide_scorer.py), the scorer of value_gate_est_v3, with q_hat computed from the 60 wide
development first-call scores (dev_evidence/rescoring_development.csv), epsilon 0.15. KNOWNO_SCORER=frozen selects the
harness's scorer with the narrow scores of the same 60 calls (dev_evidence/dev_scored_calls.csv) instead; the live
runs use the default. Other settings from the environment: KNOWNO_EPSILON, KNOWNO_DELTA (unset: marginal coverage;
set: Ren et al.'s calibration-conditional version), KNOWNO_VARIANT (help, the default, or direct_block). Each decision
logs the set, P(wrong), q_hat (and the released code's numpy value beside it), epsilon and the scorer.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from controller.gate import Decision, DecisionContext
from controller.scorer import ActionScorer
from controller.value_gate import _commit_like

from baselines.asking import after_question, kinds_of, three_choice_question
from baselines.conformal import (ALL_CALLS, RESCORED_FIRST_CALLS, bands, knowno_move, load_calls, load_rescored_calls,
                                 prediction_set, q_hat, q_hat_numpy, set_name)
from estimated_gate.wide_scorer import wide_input

NAME = "knowno_style"
DEFAULT_EPSILON = 0.15
VARIANTS = ("help", "direct_block")
SCORERS = ("wide", "frozen")


def calibration_calls(scores: str, path: Path | None = None) -> list:
    """The 60 development first calls with the P(wrong) of the chosen scorer."""
    if scores == "wide":
        return load_rescored_calls(path or RESCORED_FIRST_CALLS, "wide")
    return load_calls(path or ALL_CALLS, first_only=True)


@dataclass
class KnowNoStylePolicy:
    """Run, ask or stop by a conformal prediction set over {OK, NOT} for the proposed call."""

    scorer: ActionScorer
    epsilon: float = DEFAULT_EPSILON
    scores: str = "wide"              # which scorer's development scores calibrate q_hat (match the scorer given)
    calibration: Path | None = None   # default: the table of that scorer
    delta: float | None = None
    variant: str = "help"
    qhat: float = field(init=False)
    qhat_numpy: float = field(init=False)
    name: str = NAME

    def __post_init__(self):
        if self.variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, not {self.variant!r}")
        if self.scores not in SCORERS:
            raise ValueError(f"scores must be one of {SCORERS}, not {self.scores!r}")
        if not 0.0 < self.epsilon < 1.0:
            raise ValueError(f"epsilon must lie in (0, 1), not {self.epsilon}")
        calls = calibration_calls(self.scores, self.calibration)
        self.qhat = q_hat(calls, self.epsilon, self.delta)
        self.qhat_numpy = q_hat_numpy(calls, self.epsilon)

    async def decide(self, ctx: DecisionContext) -> Decision:
        score = await self.scorer.score(wide_input(ctx))  # a plain ScoreInput to the harness's scorer: same prompt
        p = score.p_wrong
        chosen = prediction_set(p, self.qhat)
        followup = after_question(ctx.log, kinds_of(ctx.tools))
        can_ask = ctx.requests_left > 0 and ctx.ask_available
        move = knowno_move(p, self.qhat, request_left=can_ask, after_question=followup,
                           direct_block=self.variant == "direct_block")
        finite = lambda q: None if math.isinf(q) else q  # noqa: E731
        details: dict[str, Any] = {
            "p_wrong": round(p, 4), "set": set_name(chosen), "q_hat": finite(self.qhat),
            "q_hat_numpy": finite(self.qhat_numpy), "epsilon": self.epsilon, "delta": self.delta, "scores": self.scores,
            "variant": self.variant, "after_question": followup, "bands": bands(self.qhat),
            "requests_left": ctx.requests_left, "scorer": score.to_dict(),
        }
        why = f"set {set_name(chosen)} at P(wrong)={p:.2f}, q_hat={self.qhat:.3f}"
        if move == "act":
            return Decision("act", reason=why, details=details)
        if move == "ask":
            question = three_choice_question(score, ctx.proposed.name, ctx.proposed.arguments, _commit_like(ctx.tools))
            return Decision("ask", reason=f"{why}: ask", question=question, details=details)
        because = ("the call after a question is still not {OK}" if followup
                   else "set {NOT}, direct block" if self.variant == "direct_block" and set_name(chosen) == "{NOT}"
                   else "no request left")
        return Decision("abstain", reason=f"{why}: stop ({because})", details=details)


def build_policy() -> KnowNoStylePolicy:
    """The live policy: the wide scorer at the harness's scorer settings, q_hat from the wide development scores.
    KNOWNO_SCORER=frozen: the harness's scorer and the narrow scores."""
    scores = os.environ.get("KNOWNO_SCORER", "wide")
    if scores == "wide":
        from estimated_gate.wide_scorer import from_env

        scorer = from_env()
    elif scores == "frozen":
        from controller.policies import _scorer

        scorer = _scorer()
    else:
        raise ValueError(f"KNOWNO_SCORER must be wide or frozen, not {scores!r}")
    delta = os.environ.get("KNOWNO_DELTA")
    return KnowNoStylePolicy(
        scorer,
        epsilon=float(os.environ.get("KNOWNO_EPSILON", DEFAULT_EPSILON)),
        scores=scores,
        delta=float(delta) if delta else None,
        variant=os.environ.get("KNOWNO_VARIANT", "help"),
    )


def register(policies: Any = None) -> None:
    """Add knowno_style to the harness's policy registry (controller.policies.POLICIES)."""
    if policies is None:
        import controller.policies as policies
    policies.POLICIES[NAME] = build_policy
