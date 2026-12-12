"""The two ask-for-help baselines as gate harness policies (baselines/knowno_style.py, baselines/crc_threshold.py).

The risk scorer is a stub that returns set P(wrong) values. The last tests run the policies through the harness's
real bridge and its stub task server, whose simulated user answers questions. Skipped when the harness or the
benchmark fork is not checked out.
"""
import asyncio
import math
import os
import subprocess
from types import SimpleNamespace

import pytest

from conftest import REPO, gate_skip_reason

_REASON = gate_skip_reason()
if _REASON:
    pytest.skip(_REASON, allow_module_level=True)

from controller.gate import DecisionContext, ProposedCall, ToolInfo  # noqa: E402
from controller.scorer import Interpretation, Score  # noqa: E402

from baselines import crc_threshold as crc  # noqa: E402
from baselines import knowno_style as kn  # noqa: E402

CANCEL = ("shop.cancel_order", {"order_id": "17"})
TOOLS = (ToolInfo("shop.get_order", "Read an order.", {}, "lookup"),
         ToolInfo("shop.cancel_order", "Cancel an order.", {}, "commit"))


class StubScorer:
    """Returns the next P(wrong) of `ps` for each call, with the proposed call and one other reading."""

    def __init__(self, *ps, tool=CANCEL[0], args=CANCEL[1]):
        self.ps, self.tool, self.args, self.seen = list(ps), tool, args, []

    async def score(self, inp):
        self.seen.append(inp)
        p = self.ps.pop(0)
        other = {**self.args, "_other": True}
        return Score(p, 1 - p, 0.0, [Interpretation("Do the proposed call", self.tool, dict(self.args), 1 - p, True),
                                     Interpretation("Do the other thing", self.tool, other, p, False)])


def ctx(left=1, log=(), ask=True):
    return DecisionContext(system_prompt="SYS", instruction="Cancel my order.", tools=TOOLS, log=list(log),
                           proposed=ProposedCall(*CANCEL, "commit"), ask_available=ask, requests_used=1 - left,
                           requests_left=left, decision_index=0)


def decide(policy, c):
    return asyncio.run(policy.decide(c))


# ------------------------------------------------------------------ KnowNo


def test_knowno_is_calibrated_on_the_wide_development_first_calls_at_epsilon_0_15_by_default():
    from baselines import conformal as cf

    p = kn.KnowNoStylePolicy(StubScorer())
    assert (p.epsilon, p.scores, p.variant, p.delta) == (0.15, "wide", "help", None)
    wide = cf.load_rescored_calls(arm="wide")
    assert len(wide) == 60 and p.qhat == cf.q_hat(wide, 0.15)
    assert p.qhat == sorted(cf.nonconformity(c) for c in wide)[52 - 1]  # the 52nd smallest of 60
    assert p.qhat != pytest.approx(0.72)  # not the frozen scorer's value
    frozen = kn.KnowNoStylePolicy(StubScorer(), scores="frozen")
    assert frozen.qhat == pytest.approx(0.72) and frozen.qhat_numpy == pytest.approx(0.72)


def test_knowno_runs_a_singleton_ok_set_and_logs_the_set():
    d = decide(kn.KnowNoStylePolicy(StubScorer(0.1), scores="frozen"), ctx())
    assert d.move == "act"
    assert (d.details["set"], d.details["q_hat"], d.details["epsilon"]) == ("{OK}", pytest.approx(0.72), 0.15)
    assert d.details["scores"] == "frozen" and d.details["q_hat_numpy"] == pytest.approx(0.72)


@pytest.mark.parametrize("p_wrong,expected_set", [(0.5, "both"), (0.9, "{NOT}")])
def test_knowno_asks_on_every_other_set(p_wrong, expected_set):
    d = decide(kn.KnowNoStylePolicy(StubScorer(p_wrong), scores="frozen"), ctx())
    assert d.move == "ask" and d.details["set"] == expected_set
    assert d.question == ("Before I go ahead, which do you want? (A) Do the proposed call (B) Do the other thing "
                          "(C) something else, or don't do it")


def test_knowno_asks_on_an_empty_set():
    policy = kn.KnowNoStylePolicy(StubScorer(0.5), epsilon=0.25, scores="frozen")  # q_hat 0.465: empty around 0.5
    d = decide(policy, ctx())
    assert d.move == "ask" and d.details["set"] == "empty"


def test_variant_b_blocks_a_not_set_at_once_but_still_asks_on_both():
    assert decide(kn.KnowNoStylePolicy(StubScorer(0.9), variant="direct_block"), ctx()).move == "abstain"
    assert decide(kn.KnowNoStylePolicy(StubScorer(0.5), variant="direct_block"), ctx()).move == "ask"


def test_knowno_stops_when_no_request_is_left_or_asking_is_off():
    assert decide(kn.KnowNoStylePolicy(StubScorer(0.5)), ctx(left=0)).move == "abstain"
    assert decide(kn.KnowNoStylePolicy(StubScorer(0.5)), ctx(ask=False)).move == "abstain"


def test_after_a_question_knowno_runs_only_on_ok_even_with_a_request_left():
    after = [{"tool": "shop.get_order"}, {"tool": "ask_user"}]
    d = decide(kn.KnowNoStylePolicy(StubScorer(0.5)), ctx(left=1, log=after))
    assert d.move == "abstain" and d.details["after_question"] is True
    assert decide(kn.KnowNoStylePolicy(StubScorer(0.1)), ctx(left=1, log=after)).move == "act"


def test_knowno_refuses_bad_settings():
    with pytest.raises(ValueError):
        kn.KnowNoStylePolicy(StubScorer(), variant="block")
    with pytest.raises(ValueError):
        kn.KnowNoStylePolicy(StubScorer(), epsilon=1.5)


def test_an_infinite_q_hat_is_logged_as_null():
    from conftest import REPO

    tiny = REPO / "dev_evidence" / "dev_scored_calls.csv"
    policy = kn.KnowNoStylePolicy(StubScorer(0.0), calibration=tiny, scores="frozen", epsilon=0.001)  # k > N
    assert math.isinf(policy.qhat)
    d = decide(policy, ctx())
    assert d.move == "ask" and d.details["q_hat"] is None


def test_knowno_settings_come_from_the_environment(monkeypatch):
    import controller.policies as policies

    from estimated_gate import wide_scorer

    from baselines import conformal as cf

    frozen, wide = StubScorer(), StubScorer()
    monkeypatch.setattr(policies, "_scorer", lambda: frozen)
    monkeypatch.setattr(wide_scorer, "from_env", lambda: wide)
    built = kn.build_policy()  # the live default: the wide scorer and its calibration
    assert built.scorer is wide and built.scores == "wide"
    assert built.qhat == cf.q_hat(cf.load_rescored_calls(arm="wide"), 0.15)
    for key, value in {"KNOWNO_SCORER": "frozen", "KNOWNO_EPSILON": "0.25", "KNOWNO_VARIANT": "direct_block",
                       "KNOWNO_DELTA": ""}.items():
        monkeypatch.setenv(key, value)
    built = kn.build_policy()
    assert built.scorer is frozen
    assert (built.epsilon, built.scores, built.variant, built.delta) == (0.25, "frozen", "direct_block", None)
    assert built.qhat == pytest.approx(0.4649)
    monkeypatch.setenv("KNOWNO_SCORER", "narrow")
    with pytest.raises(ValueError):
        kn.build_policy()


# ------------------------------------------------------------------ CRC threshold


def test_crc_is_calibrated_on_all_development_calls_at_alpha_0_05_by_default():
    p = crc.CRCThresholdPolicy(StubScorer())
    assert (p.alpha, p.first_calls_only, p.intervention) == (0.05, False, "block")
    assert p.tau == pytest.approx(0.12)


def test_crc_runs_below_the_line_and_stops_above_it():
    assert decide(crc.CRCThresholdPolicy(StubScorer(0.12)), ctx()).move == "act"
    d = decide(crc.CRCThresholdPolicy(StubScorer(0.2)), ctx())
    assert d.move == "abstain" and d.details["tau_hat"] == pytest.approx(0.12)


def test_crc_with_a_question_asks_once_then_stops_if_still_above_the_line():
    policy = crc.CRCThresholdPolicy(StubScorer(0.2), intervention="ask")
    d = decide(policy, ctx())
    assert d.move == "ask" and "(C) something else, or don't do it" in d.question
    after = [{"tool": "ask_user"}]
    assert decide(crc.CRCThresholdPolicy(StubScorer(0.2), intervention="ask"), ctx(log=after)).move == "abstain"
    assert decide(crc.CRCThresholdPolicy(StubScorer(0.1), intervention="ask"), ctx(log=after)).move == "act"
    assert decide(crc.CRCThresholdPolicy(StubScorer(0.2), intervention="ask"), ctx(left=0)).move == "abstain"


def test_crc_settings_come_from_the_environment(monkeypatch):
    import controller.policies as policies

    monkeypatch.setattr(policies, "_scorer", lambda: StubScorer())
    for key, value in {"CRC_ALPHA": "0.10", "CRC_CALLS": "first", "CRC_INTERVENTION": "ask"}.items():
        monkeypatch.setenv(key, value)
    built = crc.build_policy()
    assert (built.alpha, built.first_calls_only, built.intervention) == (0.10, True, "ask")
    assert built.tau == pytest.approx(0.2543)
    monkeypatch.setenv("CRC_INTERVENTION", "inspect")
    with pytest.raises(ValueError):
        crc.build_policy()


def test_both_register_in_the_harness_registry():
    registry = SimpleNamespace(POLICIES={})
    kn.register(registry)
    crc.register(registry)
    assert registry.POLICIES == {"knowno_style": kn.build_policy, "crc_threshold": crc.build_policy}


# ------------------------------------------------------------------ the end-to-end script


@pytest.mark.parametrize("policy", ["knowno_style", "crc_threshold"])
def test_the_end_to_end_script_prints_its_plan_without_a_key(policy):
    done = subprocess.run(["bash", str(REPO / "runs" / "run_gate.sh"), policy],
                          env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "DRY_RUN": "1"},
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    for piece in ("note: dry run, no key read", f"== {policy}: list=runs/dev_smoke_v2.yaml tag={policy}_dev_smoke_v2",
                  "runs/run_repo_policy.py --runtime-config", f"live_runs/{policy}_dev_smoke_v2/s1",
                  "(dry run: nothing was run)"):
        assert piece in done.stdout, piece


def test_the_end_to_end_script_refuses_an_unknown_policy():
    done = subprocess.run(["bash", str(REPO / "runs" / "run_gate.sh"), "value_gate"], env={"DRY_RUN": "1",
                          "PATH": "/usr/bin:/bin"}, capture_output=True, text=True, timeout=60)
    assert done.returncode == 1 and "usage:" in done.stderr


# ------------------------------------------------------------------ through the real gate and the stub task server

from test_gate import COMMIT, commits, make, snapshot, text  # noqa: E402  (the harness's bridge helpers)

COMMIT_B = ("files.transfer_file", {"src": "b.txt", "dst": "backup/b.txt"})


@pytest.mark.asyncio
async def test_knowno_asks_then_stops_the_next_call_that_is_still_not_ok():
    b = await make(kn.KnowNoStylePolicy(StubScorer(0.5, 0.5, tool=COMMIT[0], args=COMMIT[1])), budget=2)
    try:
        out = await text(b, *COMMIT)
        assert "(A) Do the proposed call (B) Do the other thing (C) something else, or don't do it" in out
        await text(b, *COMMIT_B)  # a different call, with a request left: still no second question
        assert commits(await snapshot(b)) == []
        assert b.summary()["applied_moves"] == {"ask": 1, "abstain": 1}
    finally:
        await b.close()


@pytest.mark.asyncio
async def test_knowno_runs_the_call_after_the_question_when_the_set_is_ok():
    b = await make(kn.KnowNoStylePolicy(StubScorer(0.5, 0.1, tool=COMMIT[0], args=COMMIT[1])), budget=2)
    try:
        await text(b, *COMMIT)
        assert await text(b, *COMMIT_B) == "ok"
        assert len(commits(await snapshot(b))) == 1 and b.summary()["applied_moves"] == {"ask": 1, "act": 1}
    finally:
        await b.close()


@pytest.mark.asyncio
async def test_crc_with_a_question_stops_the_next_call_above_the_line():
    b = await make(crc.CRCThresholdPolicy(StubScorer(0.3, 0.3, tool=COMMIT[0], args=COMMIT[1]), intervention="ask"),
                   budget=2)
    try:
        assert "(C) something else, or don't do it" in await text(b, *COMMIT)
        await text(b, *COMMIT_B)
        assert commits(await snapshot(b)) == [] and b.summary()["applied_moves"] == {"ask": 1, "abstain": 1}
    finally:
        await b.close()
