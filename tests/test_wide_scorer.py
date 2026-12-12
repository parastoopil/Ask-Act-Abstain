"""The wide-context risk scorer (estimated_gate/wide_scorer.py) and the re-scoring runner's bookkeeping
(rescoring/run_wide.py). The model is a stub. Skipped when the harness is not checked out."""
import asyncio
import json
import sys

import pytest

from conftest import REPO, gate_skip_reason

_REASON = gate_skip_reason()
if _REASON:
    pytest.skip(_REASON, allow_module_level=True)

from controller.gate import DecisionContext, ProposedCall, ToolInfo  # noqa: E402
from controller.scorer import ActionScorer, ScoreInput, build_prompt  # noqa: E402

from estimated_gate import wide_scorer as ws  # noqa: E402

CALL = ("shop.cancel_order", {"order_id": "17"})
LONG_RESULT = {"orders": "x" * 1500}
LONG_DESC = "Cancel an order. " + "Refunds go to the original card unless a store credit is asked for. " * 6


def tools(desc="Cancel an order.", schema=None):
    return (ws.FullTool("shop.get_order", "lookup", "Read an order.", {"properties": {"order_id": {}}}),
            ws.FullTool("shop.cancel_order", "commit", desc, schema or {"properties": {"order_id": {}},
                                                                         "required": ["order_id"]}))


def wide_input(log=(), **kw):
    return ws.WideScoreInput.from_tools("SYS", "Cancel order 17.", tools(**kw), list(log), *CALL)


def reply(p_match, other=0.0, unresolved=0.0):
    readings = [{"description": "cancel 17", "tool": CALL[0], "arguments": CALL[1], "probability": p_match}]
    if other:
        readings.append({"description": "cancel 71", "tool": CALL[0], "arguments": {"order_id": "71"},
                         "probability": other})
    return json.dumps({"interpretations": readings, "unresolved": unresolved})


def test_with_short_inputs_the_prompt_is_the_harness_prompt():
    log = [{"tool": "shop.get_order", "params": {"order_id": "17"}, "result": {"status": "open"}, "success": True}]
    inp = wide_input(log)
    assert ws.wide_prompt(inp) == build_prompt(inp)
    assert ws.WideContextScorer(lambda p, t: "").prompt(inp) == ActionScorer(lambda p, t: "").prompt(inp)


def test_a_long_result_and_a_long_description_reach_the_model_uncut():
    log = [{"tool": "shop.get_order", "params": {"order_id": "17"}, "result": LONG_RESULT, "success": True}]
    inp = wide_input(log, desc=LONG_DESC)
    assert len(LONG_DESC) > 400 and len(json.dumps(LONG_RESULT)) > 1500
    narrow, wide = build_prompt(inp), ws.wide_prompt(inp)
    assert json.dumps(LONG_RESULT) in wide and json.dumps(LONG_RESULT) not in narrow
    assert " ".join(LONG_DESC.split()) in wide and " ".join(LONG_DESC.split()) not in narrow


def test_results_are_cut_at_2000_characters_and_the_history_at_16000():
    big = {"text": "y" * 5000}
    log = [{"tool": "shop.get_order", "params": {"order_id": str(i)}, "result": big, "success": True} for i in range(12)]
    wide = ws.wide_prompt(wide_input(log))
    lines = [line for line in wide.split("\n") if line.startswith(tuple(f"{i}. shop.get_order" for i in range(1, 13)))]
    assert all(len(line) < 2000 + 100 for line in lines) and any(len(line) > 1900 for line in lines)
    assert "earlier calls omitted]" in wide and sum(len(line) for line in lines) <= 16000


def test_argument_details_are_listed_under_each_tool():
    schema = {"properties": {"order_id": {"type": "string", "description": "The order to cancel."},
                             "reason": {"type": "string", "enum": ["late", "damaged"]}}, "required": ["order_id"]}
    wide = ws.wide_prompt(wide_input(schema=schema))
    assert "    order_id (string; required): The order to cancel." in wide
    assert "    reason (string; optional; allowed: late, damaged)" in wide
    assert "- shop.cancel_order [commit]: Cancel an order. (arguments: order_id*, reason; * = required)" in wide


def test_p_wrong_from_a_reply_is_the_harness_value():
    inp = wide_input()
    for text in (reply(0.7, 0.2, 0.1), reply(0.3, 0.6, 0.1), reply(1.0)):
        wide = asyncio.run(ws.WideContextScorer(lambda p, t, r=text: r, n_samples=1).score(inp))
        frozen = asyncio.run(ActionScorer(lambda p, t, r=text: r, n_samples=1).score(ScoreInput(
            inp.system_prompt, inp.instruction, inp.tools, inp.log, inp.proposed_tool, inp.proposed_args)))
        assert wide.p_wrong == pytest.approx(frozen.p_wrong) and wide.matched_mass == pytest.approx(frozen.matched_mass)


def test_the_samples_temperature_and_retry_are_the_harness_defaults():
    seen = []
    replies = iter(["not json", reply(0.8, 0.2), reply(0.6, 0.4), reply(0.9, 0.1)])
    scorer = ws.WideContextScorer(lambda p, t: (seen.append(t), next(replies))[1], threads=False)
    s = asyncio.run(scorer.score(wide_input()))
    assert (scorer.n_samples, scorer.retries) == (3, 1) and set(seen) == {0.7}
    assert len(s.samples) == 3 and s.p_wrong == pytest.approx((0.2 + 0.4 + 0.1) / 3)


def test_the_gate_context_keeps_full_descriptions():
    ctx = DecisionContext(system_prompt="SYS", instruction="Cancel order 17.",
                          tools=(ToolInfo("shop.cancel_order", LONG_DESC, {}, "commit"),), log=[],
                          proposed=ProposedCall(*CALL, "commit"), ask_available=True, requests_used=0,
                          requests_left=1, decision_index=0)
    inp = ws.wide_input(ctx)
    assert inp.full_tools[0].description == LONG_DESC and len(inp.tools[0].description) == 200


# ------------------------------------------------------------------ the runner's bookkeeping


@pytest.fixture
def runner(tmp_path, monkeypatch):
    sys.path.insert(0, str(REPO / "rescoring"))
    import run_wide

    monkeypatch.setattr(run_wide, "RAW", tmp_path / "raw")
    return run_wide


def test_the_ledger_stops_at_the_cap_and_when_spending_runs_high(runner):
    ledger = runner.Ledger("development", cap=3)
    for _ in range(3):
        ledger.admit()
    with pytest.raises(runner.Stop):
        ledger.admit()
    ledger = runner.Ledger("development", cap=200)
    for _ in range(runner.SPEND_CHECK_AFTER):
        ledger.admit()
        ledger.add((5000, 400))  # $0.021 a call against $2.83 / 180 = $0.0157 planned: 1.34 times
    ledger.admit()
    for _ in range(10):
        ledger.add((20000, 400))  # now well above 1.5 times
    with pytest.raises(runner.Stop, match="planned"):
        ledger.admit()


def test_saved_replies_are_served_before_any_new_call_and_new_ones_are_saved(runner):
    store = runner.ReplyStore("development")
    paid = []
    client = type("C", (), {"_last_usage": type("L", (), {"usage": (10, 2)})()})
    llm = store.llm("dev:x", live=lambda p, t: (paid.append(p), "fresh")[1], model="m", client=client)
    assert llm("prompt", 0.7) == "fresh" and paid == ["prompt"]
    again = runner.ReplyStore("development").llm("dev:x", live=lambda p, t: (paid.append(p), "new")[1], model="m",
                                                 client=client)
    assert again("prompt", 0.7) == "fresh" and len(paid) == 1  # served from the file, not paid twice
    saved = [json.loads(line) for line in store.path.read_text().splitlines()]
    assert saved[0]["input_tokens"] == 10 and saved[0]["call_id"] == "dev:x"
    offline = runner.ReplyStore("development").llm("dev:y")
    with pytest.raises(RuntimeError, match="offline"):
        offline("prompt", 0.7)
