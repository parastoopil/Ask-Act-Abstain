"""Version 3 of the estimated value gate (policy name `value_gate_est_v3`): version 2's decision rules, with the risk
P(wrong) from the wide-context scorer. Not yet run.

Everything that decides is version 2's (value_gate_est_v2.py): the stop line (act at P(wrong) <= 0.30), the estimate
call and its prompt, the request values, the look-up checks, and the request rates of dev_evidence/rates.json. Only
the risk score changes: WideContextScorer (wide_scorer.py) shows the model tool results up to 2,000 characters, up to
16,000 characters of history and full tool descriptions with their argument details, where the harness's scorer
shows 300, 6,000 and 200. It was adopted under rule (b) of baselines/PROTOCOL.md after the re-scoring experiment
(rescoring/). Disclosed limitation: the request rates were measured with the frozen scorer's P(wrong).

A separate policy name keeps these runs apart from version 2 on the frozen scorer.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from controller.costs import load_costs
from controller.gate import DecisionContext
from controller.scorer import Score, ScoreInput

from estimated_gate.call_purpose import purpose
from estimated_gate.value_gate_est_v2 import EstimatedValueGatePolicyV2
from estimated_gate.wide_scorer import from_env, wide_input

NAME = "value_gate_est_v3"


@dataclass
class EstimatedValueGatePolicyV3(EstimatedValueGatePolicyV2):
    """Version 2 with the scorer given the uncut tools; pass it a WideContextScorer (build_policy does)."""

    name: str = NAME

    def score_input(self, ctx: DecisionContext) -> ScoreInput:
        return wide_input(ctx)

    async def _estimate(self, ctx: DecisionContext, score: Score) -> dict[str, Any]:
        with purpose("estimate"):  # labels the call in a live run's usage log
            return await super()._estimate(ctx, score)


def build_policy() -> EstimatedValueGatePolicyV3:
    """The policy with the wide scorer at the harness's scorer settings, the cost file and version 2's rates."""
    return EstimatedValueGatePolicyV3(from_env(), load_costs())


def register(policies: Any = None) -> None:
    """Add value_gate_est_v3 to the harness's policy registry (controller.policies.POLICIES)."""
    if policies is None:
        import controller.policies as policies
    policies.POLICIES[NAME] = build_policy
