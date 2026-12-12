"""CRC threshold (CORA-style) as a gate harness policy (policy name `crc_threshold`). Not yet run.

A stop line on the risk scorer's P(wrong) set by conformal risk control (baselines/conformal.py, crc_threshold), as
CORA sets its line on agent steps: the loss of a line tau is 1{call wrong} * 1{P(wrong) <= tau}, and tau_hat is the
largest line whose corrected loss on the calibration calls is at most alpha. The guarantee: over decisions, the
expected share that are wrong and let through is at most alpha. Needless stops are not in the loss, so the line
says nothing about how often the gate stops a right call.

    P(wrong) <= tau_hat           run the call
    P(wrong) >  tau_hat           (i)  CRC_INTERVENTION=block (default): stop
                                  (ii) CRC_INTERVENTION=ask: ask the user one question (baselines/asking.py) if the
                                       harness allows a request for this call, and stop if the call after the
                                       question is still above the line (or no request is left)

No look-ups. Settings from the environment: CRC_ALPHA (default 0.05, CORA's target), CRC_CALIBRATION (a CSV with the
columns of dev_evidence/dev_scored_calls.csv), CRC_CALLS (all, the default: every scored call of the three plain
development runs, as CORA pools all steps; or first), CRC_INTERVENTION (block or ask). Each decision logs P(wrong)
and tau_hat.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from controller.gate import Decision, DecisionContext
from controller.scorer import ActionScorer, ScoreInput
from controller.value_gate import _commit_like

from baselines.asking import after_question, kinds_of, three_choice_question
from baselines.conformal import ALL_CALLS, crc_move, crc_threshold, load_calls

NAME = "crc_threshold"
DEFAULT_ALPHA = 0.05
INTERVENTIONS = ("block", "ask")


@dataclass
class CRCThresholdPolicy:
    """Run below a conformal-risk-control stop line; above it stop, or ask once and then stop."""

    scorer: ActionScorer
    alpha: float = DEFAULT_ALPHA
    calibration: Path = ALL_CALLS
    first_calls_only: bool = False
    intervention: str = "block"
    tau: float = field(init=False)
    name: str = NAME

    def __post_init__(self):
        if self.intervention not in INTERVENTIONS:
            raise ValueError(f"intervention must be one of {INTERVENTIONS}, not {self.intervention!r}")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must lie in (0, 1), not {self.alpha}")
        self.tau = crc_threshold(load_calls(self.calibration, self.first_calls_only), self.alpha)

    async def decide(self, ctx: DecisionContext) -> Decision:
        score = await self.scorer.score(ScoreInput.from_context(ctx))
        p = score.p_wrong
        followup = after_question(ctx.log, kinds_of(ctx.tools))
        can_ask = ctx.requests_left > 0 and ctx.ask_available
        move = crc_move(p, self.tau, ask_first=self.intervention == "ask", request_left=can_ask,
                        after_question=followup)
        details: dict[str, Any] = {
            "p_wrong": round(p, 4), "tau_hat": None if math.isinf(self.tau) else self.tau, "alpha": self.alpha,
            "intervention": self.intervention, "after_question": followup, "requests_left": ctx.requests_left,
            "scorer": score.to_dict(),
        }
        why = f"P(wrong)={p:.2f}, tau_hat={self.tau:.3f}"
        if move == "act":
            return Decision("act", reason=why, details=details)
        if move == "ask":
            question = three_choice_question(score, ctx.proposed.name, ctx.proposed.arguments, _commit_like(ctx.tools))
            return Decision("ask", reason=f"{why}: above the line, ask", question=question, details=details)
        return Decision("abstain", reason=f"{why}: above the line, stop", details=details)


def build_policy() -> CRCThresholdPolicy:
    """The policy with the harness's scorer settings and the CRC_* settings from the environment."""
    from controller.policies import _scorer

    calls = os.environ.get("CRC_CALLS", "all")
    if calls not in ("first", "all"):
        raise ValueError(f"CRC_CALLS must be first or all, not {calls!r}")
    return CRCThresholdPolicy(
        _scorer(),
        alpha=float(os.environ.get("CRC_ALPHA", DEFAULT_ALPHA)),
        calibration=Path(os.environ.get("CRC_CALIBRATION") or ALL_CALLS),
        first_calls_only=calls == "first",
        intervention=os.environ.get("CRC_INTERVENTION", "block"),
    )


def register(policies: Any = None) -> None:
    """Add crc_threshold to the harness's policy registry (controller.policies.POLICIES)."""
    if policies is None:
        import controller.policies as policies
    policies.POLICIES[NAME] = build_policy
