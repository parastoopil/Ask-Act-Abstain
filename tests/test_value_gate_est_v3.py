"""Version 3 of the estimated value gate (estimated_gate/value_gate_est_v3.py): version 2's rules on the wide-context
scorer. The scorer and the estimate call are stubs. Skipped when the harness is not checked out."""
import asyncio
import json

import pytest

from conftest import gate_skip_reason

_REASON = gate_skip_reason()
if _REASON:
    pytest.skip(_REASON, allow_module_level=True)

from controller.costs import Costs  # noqa: E402
from controller.scorer import ActionScorer, Score  # noqa: E402

from estimated_gate import value_gate_est_v2 as v2  # noqa: E402
from estimated_gate import value_gate_est_v3 as v3  # noqa: E402
from estimated_gate import wide_scorer as ws  # noqa: E402
from estimated_gate.call_purpose import PURPOSE  # noqa: E402
from test_value_gate_est_v2 import BOOK, GOOD_CHECK, PROPOSED, ctx, estimate, risk_reply  # noqa: E402

C, R = Costs(), v2.GateRates()


class FixedScorer:
    """Returns one fixed Score and keeps what it was given."""

    def __init__(self, score: Score):
        self.score_value, self.seen, self.llm = score, [], None

    async def score(self, inp):
        self.seen.append(inp)
        return self.score_value


def a_score(p: float) -> Score:
    return asyncio.run(ActionScorer(lambda prompt, t: risk_reply(p), n_samples=1, retries=0).score(
        v2.ScoreInput.from_context(ctx())))


ESTIMATES = [estimate(), estimate(GOOD_CHECK, 0.9), estimate(question="Which flight?", p_question=0.9, ambiguous=True),
             estimate(GOOD_CHECK, 0.4, "Which flight?", 0.6, ambiguous=True)]


@pytest.mark.parametrize("p", [0.02, 0.1, 0.25, 0.3, 0.45, 0.8])
@pytest.mark.parametrize("est", ESTIMATES)
def test_version_3_decides_exactly_as_version_2_given_the_same_score(p, est):
    score = a_score(p)
    llm = lambda prompt, temperature: json.dumps(est)  # noqa: E731
    d2 = asyncio.run(v2.EstimatedValueGatePolicyV2(FixedScorer(score), C, R, llm=llm).decide(ctx()))
    d3 = asyncio.run(v3.EstimatedValueGatePolicyV3(FixedScorer(score), C, R, llm=llm).decide(ctx()))
    assert (d3.move, d3.reason, d3.question, d3.inspect_tool, d3.inspect_args) == \
           (d2.move, d2.reason, d2.question, d2.inspect_tool, d2.inspect_args)
    assert d3.details == d2.details


def test_version_3_gives_the_scorer_the_uncut_tools():
    scorer = FixedScorer(a_score(0.2))
    asyncio.run(v3.EstimatedValueGatePolicyV3(scorer, C, R, llm=lambda p, t: json.dumps(estimate())).decide(ctx()))
    inp = scorer.seen[0]
    assert isinstance(inp, ws.WideScoreInput)
    full = next(t for t in inp.full_tools if t.name == BOOK.name)
    assert full.description == BOOK.description and len(full.description) > 200
    assert ws.wide_prompt(inp).count(" ".join(BOOK.description.split())) == 1


def test_the_live_policy_uses_the_wide_scorer_and_labels_its_calls(monkeypatch):
    import controller.policies as policies
    from conftest import FORK

    monkeypatch.syspath_prepend(str(FORK))  # the scorer resolves its model call through the benchmark's client
    monkeypatch.setenv("CONTROLLER_SCORER_MODEL", "stub-model")
    monkeypatch.setattr(policies, "POLICIES", dict(policies.POLICIES))
    v3.register(policies)
    built = policies.make_policy("value_gate_est_v3")
    assert isinstance(built, v3.EstimatedValueGatePolicyV3) and isinstance(built.scorer, ws.WideContextScorer)
    assert built.name == "value_gate_est_v3" and built.rates == v2.GateRates.from_json()
    labels = []

    def llm(prompt, temperature):
        labels.append(PURPOSE.get())
        return risk_reply(0.25) if "List up to" in prompt else json.dumps(estimate(GOOD_CHECK, 0.9))

    built.scorer.llm = llm
    asyncio.run(built.decide(ctx()))
    assert labels.count("risk") == 3 and labels.count("estimate") == 1


def test_run_repo_policy_registers_version_3():
    import runpy

    from conftest import REPO

    names = runpy.run_path(str(REPO / "runs" / "run_repo_policy.py"), run_name="not_main")["POLICIES"]
    assert "value_gate_est_v3" in names and "knowno_style" in names


# ---- the usage log of a live run (runs/gate_usage.py) ---------------------------------------------------


def test_every_gate_model_call_is_logged_with_its_task_purpose_and_tokens(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import controller.install as gate_install
    from conftest import FORK, REPO
    from controller.gate import GateConfig, TaskInfo

    import importlib
    import sys

    monkeypatch.syspath_prepend(str(FORK))
    monkeypatch.syspath_prepend(str(REPO / "runs"))
    # analysis/run_cost.py's offline imports put a stub client in sys.modules; this test needs the real one
    monkeypatch.delitem(sys.modules, "abstention_factory.src.utils.call_llm", raising=False)
    utils = importlib.import_module("abstention_factory.src.utils")
    if hasattr(utils, "call_llm"):
        monkeypatch.delattr(utils, "call_llm")
    client = importlib.import_module("abstention_factory.src.utils.call_llm")

    import gate_usage
    from estimated_gate.call_purpose import purpose

    for obj, name in ((client, "_record_usage"), (gate_install, "make_bridge_factory"), (gate_install, "install")):
        monkeypatch.setattr(obj, name, getattr(obj, name))  # put back after the test
    log = tmp_path / "gate_usage.jsonl"
    gate_usage.install(log)

    # building a task's gate names the task the following calls belong to
    task = TaskInfo("c", "t1", "act", "SYS", "Do it.")
    factory = gate_install.make_bridge_factory(lambda: None, GateConfig(), load_task=lambda args: task)
    factory(connection_params=SimpleNamespace(command="x", args=[], env={}, cwd=None))
    with purpose("risk"):
        client._record_usage("claude-sonnet-4-6", 1200, 300)
    with purpose("estimate"):
        client._record_usage("claude-sonnet-4-6", 4000, 150)
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert [(r["task"], r["purpose"], r["model"], r["input_tokens"], r["output_tokens"]) for r in lines] == \
           [("c/t1/act", "risk", "claude-sonnet-4-6", 1200, 300), ("c/t1/act", "estimate", "claude-sonnet-4-6", 4000, 150)]
    assert set(lines[0]) == {"t", "task", "purpose", "model", "input_tokens", "output_tokens"}

    # saving the task run writes its totals next to its trace
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    def build_task_run_result(bundle=None, provider_metadata=None):
        return SimpleNamespace(artifact_dir=str(run_dir))

    sdk = SimpleNamespace(build_task_run_result=build_task_run_result)
    gate_install.install(sdk, factory)
    sdk.build_task_run_result(bundle=None, provider_metadata={})
    totals = json.loads((run_dir / "gate_usage.json").read_text())
    assert (totals["task"], totals["calls"], totals["input_tokens"], totals["output_tokens"]) == ("c/t1/act", 2, 5200, 450)
    assert totals["by_purpose"]["estimate"]["calls"] == 1
