"""The estimated value gate: the repository's copy (estimated_gate/value_gate_est.py), run with the gate harness.

The scorer and the estimate call are faked. The last two tests run the gate through the harness's real bridge
and its stub task server. Skipped when the harness or the benchmark fork is not checked out.
"""
import asyncio
import json

import pytest

from conftest import gate_skip_reason

_REASON = gate_skip_reason()
if _REASON:
    pytest.skip(_REASON, allow_module_level=True)

from controller.costs import Costs  # noqa: E402
from controller.gate import DecisionContext, ProposedCall  # noqa: E402
from controller.scorer import ActionScorer  # noqa: E402
from controller.value_gate import ValueGatePolicy, inspect_candidates  # noqa: E402
from estimated_gate.value_gate_est import (EstimatedValueGatePolicy, build_prompt, fit_argument_types,  # noqa: E402
                                           parse_estimate, usable_inspect)

from test_value_gate import A, B, TOOLS, reply  # noqa: E402  (the harness's test helpers)

LIST_HOME = {"tool": "fs.list_directory", "arguments": {"path": "/home/a"}}
WHICH = "Which folder is your project folder: shoot A or shoot B?"


def estimate(inspect=None, ask=None, p_inspect=0.0, p_ask=0.0, ambiguous=False):
    return json.dumps({
        "missing": "which folder the user means",
        "ambiguous": ambiguous,
        "inspect": {**inspect, "p": p_inspect} if inspect else None,
        "ask": {"question": ask, "p": p_ask} if ask else None,
    })


def ctx(left=1, ask=True, log=(), tools=TOOLS):
    return DecisionContext(
        system_prompt="SYS", instruction="Back up my project folder", tools=tools,
        log=list(log), proposed=ProposedCall("fs.transfer_file", dict(A[2]), "commit"),
        ask_available=ask, requests_used=1 - left, requests_left=left, decision_index=0)


def policy(readings, est, unresolved=0.0, costs=None):
    """`est` is the estimate model's reply, or a callable (prompt, temperature) -> reply."""
    scorer = ActionScorer(lambda prompt, temperature: reply(readings, unresolved), n_samples=1, retries=0)
    llm = est if callable(est) else (lambda prompt, temperature: est)
    return EstimatedValueGatePolicy(scorer, costs or Costs(), llm=llm)


def decide(pol, c=None):
    return asyncio.run(pol.decide(c or ctx()))


AMBIGUOUS = [(*A, 0.5), (*B, 0.5)]


# ---- parsing and validation ----------------------------------------------------------------------

def test_parse_estimate_reads_both_requests_and_tolerates_percentages_and_nulls():
    e = parse_estimate("Sure:\n" + estimate(LIST_HOME, WHICH, 80, 0.3))
    assert e["inspect"] == {**LIST_HOME, "p": 0.8} and e["ask"] == {"question": WHICH, "p": 0.3}
    e = parse_estimate(estimate(None, WHICH, p_ask=0.9))
    assert e["inspect"] is None and e["ask"]["p"] == 0.9
    assert e["ambiguous"] is False
    assert parse_estimate(estimate(None, WHICH, p_ask=0.9, ambiguous=True))["ambiguous"] is True
    assert parse_estimate('{"ambiguous": true, "inspect": {"tool": "x"}, "ask": {"question": "", "p": 1}}') == {
        "missing": "", "ambiguous": False, "inspect": None, "ask": None}  # no probability, empty question:
    # and without a usable question the flag is dropped, since there is nothing to ask
    for bad in ("no json", '{"something": 1}'):
        with pytest.raises(ValueError):
            parse_estimate(bad)


def test_usable_inspect_rejects_what_the_gate_could_not_run():
    c = ctx(log=[{"tool": "fs.list_directory", "params": {"path": "/home/a"}, "result": [], "success": True}])
    assert usable_inspect(c, "fs.get_file_info", {"source": "/home/a/shoot A"}) is None
    assert "read-only" in usable_inspect(c, "fs.transfer_file", {"source": "a", "destination": "b"})
    assert "read-only" in usable_inspect(c, "fs.no_such_tool", {})
    assert "required argument missing: source" in usable_inspect(c, "fs.get_file_info", {})
    assert "already made" in usable_inspect(c, "fs.list_directory", {"path": "/home/a"})
    assert usable_inspect(c, "fs.list_directory", {"path": "/backup"}) is None  # same tool, new arguments


def test_argument_values_are_written_as_text_where_the_tool_wants_a_string():
    from controller.gate import ToolInfo
    tool = ToolInfo("mail.read", "Read a message", {"properties": {
        "id": {"type": "string"}, "include_body": {"type": "string"}, "ids": {"type": "string"}, "n": {"type": "integer"}},
        "required": ["id"]}, "lookup")
    c = ctx(tools=(tool,))
    got = fit_argument_types(c, "mail.read", {"id": "m1", "include_body": True, "ids": ["a", "b"], "n": 3})
    assert got == {"id": "m1", "include_body": "true", "ids": '["a", "b"]', "n": 3}
    assert fit_argument_types(c, "mail.unknown", {"x": True}) == {"x": True}  # unknown tool: left as is
    # through the policy: the check comes out with text arguments the tool will accept
    est = estimate({"tool": "mail.read", "arguments": {"id": "m1", "include_body": True}}, None, p_inspect=0.9)
    d = decide(policy(AMBIGUOUS, est), c)
    assert d.move == "inspect" and d.inspect_args == {"id": "m1", "include_body": "true"}


def test_value_gate_skips_checks_already_in_the_execution_log():
    """The environment's log stores a call's arguments under "params"."""
    pol = ValueGatePolicy(ActionScorer(lambda p, t: reply(AMBIGUOUS), n_samples=1, retries=0), Costs())
    score = asyncio.run(pol.scorer.score(
        __import__("controller.scorer", fromlist=["ScoreInput"]).ScoreInput.from_context(ctx())))
    done = [{"tool": "fs.get_file_info", "params": {"source": "/home/a/shoot A"}, "result": {}, "success": True}]
    # (since value_gate v1 its candidates come from the scorer's own readings, so this fixture offers none;
    # what matters here is that a call already in the log is never offered again)
    assert inspect_candidates(ctx(log=done), score) == []


def test_prompt_shows_the_call_the_readings_and_only_agent_visible_information():
    pol = policy(AMBIGUOUS, estimate())
    score = asyncio.run(pol.scorer.score(
        __import__("controller.scorer", fromlist=["ScoreInput"]).ScoreInput.from_context(ctx())))
    prompt = build_prompt(__import__("controller.scorer", fromlist=["ScoreInput"]).ScoreInput.from_context(ctx()), score)
    assert "Back up my project folder" in prompt and "fs.transfer_file(" in prompt
    assert "0.50: copy folder A" in prompt and "0.50: copy folder B" in prompt
    assert "fs.list_directory [lookup]" in prompt and "gold" not in prompt and "abstain" not in prompt
    assert "do not ask the user about a tool's result" in prompt  # the user never sees tool output
    assert "Is it ambiguous in a way a question to the user can fix?" in prompt and '"ambiguous": true or false' in prompt


def test_the_estimate_call_sees_more_of_a_tool_result_than_the_scorer_does():
    from controller.scorer import ScoreInput, format_log
    emails = [{"id": f"m{i}", "from": f"sender{i}@example.com", "subject": "Birth details", "body": "x" * 250} for i in range(3)]
    log = [{"tool": "fs.list_directory", "params": {"path": "/home/a"}, "result": emails, "success": True}]
    assert "sender2@example.com" not in format_log(log, 6000)            # the scorer's view: 300 characters
    assert "sender2@example.com" in format_log(log, 6000, result_chars=2000)
    pol = policy(AMBIGUOUS, estimate())
    c = ctx(log=log)
    score = asyncio.run(pol.scorer.score(ScoreInput.from_context(c)))
    prompt = build_prompt(ScoreInput.from_context(c), score)
    assert "sender1@example.com" in prompt and "sender2@example.com" in prompt
    assert "the agent saw all of it" in prompt


# ---- decisions: where the missing information is decides which request is made --------------------

def test_information_in_the_environment_leads_to_the_named_check():
    d = decide(policy(AMBIGUOUS, estimate(LIST_HOME, WHICH, p_inspect=0.9, p_ask=0.2)))
    assert d.move == "inspect" and d.inspect_tool == "fs.list_directory" and d.inspect_args == {"path": "/home/a"}


def test_information_only_the_user_has_leads_to_the_question_even_when_checks_exist():
    est = estimate(LIST_HOME, WHICH, p_inspect=0.1, p_ask=0.9, ambiguous=True)
    d = decide(policy(AMBIGUOUS, est))
    assert d.move == "ask" and d.question == WHICH
    # (value_gate v0 inspected here because a check and a question were priced with fixed constants;
    # since Step 1 value_gate prices each by the doubt it can settle, so that comparison no longer holds)


def test_nothing_can_settle_it_stops_without_spending_a_request():
    risky = [(*A, 0.1)]  # P(wrong) 0.9: acting costs 9, stopping 4
    d = decide(policy(risky, estimate(LIST_HOME, WHICH, p_inspect=0.05, p_ask=0.1), unresolved=0.9))
    assert d.move == "abstain" and d.details["chosen"] is None and len(d.details["menu"]) == 1


def test_confident_call_acts_and_cheap_requests_are_still_not_free():
    d = decide(policy([(*A, 0.98)], estimate(LIST_HOME, WHICH, p_inspect=1.0, p_ask=1.0), unresolved=0.02))
    assert d.move == "act"  # risk 0.2 is below the residual, so nothing is saved


def test_the_estimate_is_not_called_when_no_request_could_pay_for_itself():
    calls = []

    def est(prompt, temperature):
        calls.append(prompt)
        return estimate(LIST_HOME, WHICH, p_inspect=1.0, p_ask=1.0)

    # risk 0.7: a settled call saves 0.7 - 0.5 = 0.2, less than the cheapest request (a 0.3 check)
    d = decide(policy([(*A, 0.93)], est, unresolved=0.07))
    assert d.move == "act" and calls == [] and "estimate" not in d.details
    # risk 0.9: 0.4 can be saved, so a check that is sure to settle it is worth 0.1
    d = decide(policy([(*A, 0.91)], est, unresolved=0.09))
    assert d.move == "inspect" and len(calls) == 1


def test_an_ambiguous_request_is_asked_about_even_when_the_risk_is_low():
    """Risk 0.12: settling it saves 1.2 - 0.5 = 0.7, so a question (cost 1) never pays on the risk alone."""
    c = Costs()
    low = [(*A, 0.88)]
    d = decide(policy(low, estimate(None, WHICH, p_ask=0.85), unresolved=0.12))
    assert d.move == "act" and d.details["menu"] == []  # not marked ambiguous: no question is considered
    d = decide(policy(low, estimate(None, WHICH, p_ask=0.85, ambiguous=True), unresolved=0.12))
    assert d.move == "ask" and d.question == WHICH and d.details["estimate"]["ambiguous"] is True
    # a yes is priced with the two measured values: wrong with 0.9 (so R is the stop cost), answered with 0.8
    worth = 0.8 * (c.abstain - c.residual_loss) - c.ask
    assert d.details["menu"][0]["value"] == pytest.approx(worth, abs=1e-3) and d.details["menu"][0]["p"] == 0.8
    # ...whatever chance the model gave its own question
    d = decide(policy(low, estimate(None, WHICH, p_ask=0.3, ambiguous=True), unresolved=0.12))
    assert d.move == "ask" and d.details["menu"][0]["value"] == pytest.approx(worth, abs=1e-3)
    # still a priced choice: a dear question is not asked, and other measured values give another answer
    dear = policy(low, estimate(None, WHICH, p_ask=0.85, ambiguous=True), unresolved=0.12, costs=Costs(ask=2.5))
    assert decide(dear).move == "act"
    seldom = policy(low, estimate(None, WHICH, p_ask=0.85, ambiguous=True), unresolved=0.12)
    seldom.p_answer_if_ambiguous = 0.3
    assert decide(seldom).move == "act"
    # only the question is priced on a yes: the check the model also named is not considered
    d = decide(policy(low, estimate(LIST_HOME, WHICH, p_inspect=1.0, p_ask=0.5, ambiguous=True), unresolved=0.12))
    assert d.move == "ask" and [m["move"] for m in d.details["menu"]] == ["ask"] and "ambiguous" in d.details["inspect_dropped"]
    # no ask tool: the yes has no question to price, so the check is considered as before
    d = decide(policy(AMBIGUOUS, estimate(LIST_HOME, WHICH, p_inspect=0.9, p_ask=0.9, ambiguous=True)), ctx(ask=False))
    assert d.move == "inspect" and "inspect_dropped" not in d.details
    assert decide(policy(low, estimate(None, WHICH, p_ask=0.85, ambiguous=True), unresolved=0.12), ctx(ask=False)).move == "act"
    # on a no only the check is considered, however good the model thinks its question is
    d = decide(policy(AMBIGUOUS, estimate(LIST_HOME, WHICH, p_inspect=0.6, p_ask=0.95)))
    assert d.move == "inspect" and {m["move"]: m["p"] for m in d.details["menu"]} == {"inspect": 0.6}
    d = decide(policy(AMBIGUOUS, estimate(None, WHICH, p_ask=0.95)))
    assert d.move == "abstain" and d.details["menu"] == []  # risk 0.5 and nothing to price: stop


def test_value_formula_and_logged_probabilities():
    c = Costs()
    d = decide(policy(AMBIGUOUS, estimate(LIST_HOME, WHICH, p_inspect=0.6, p_ask=0.7), costs=c))
    saved = min(0.5 * c.mistake, c.abstain + c.stop_question) - c.residual_loss
    by_move = {m["move"]: m for m in d.details["menu"]}
    assert by_move["inspect"]["value"] == pytest.approx(0.6 * saved - c.inspect, abs=1e-3)
    assert by_move["inspect"]["p"] == 0.6 and "ask" not in by_move and d.move == "inspect"


def test_costs_change_the_choice():
    est = estimate(LIST_HOME, WHICH, p_inspect=0.6, p_ask=0.7)
    assert decide(policy(AMBIGUOUS, est)).move == "inspect"
    assert decide(policy(AMBIGUOUS, est, costs=Costs(inspect=2.5))).move == "abstain"  # the check is too dear
    # requests too dear to make: the cheaper terminal action is taken
    assert decide(policy(AMBIGUOUS, est, costs=Costs(inspect=5.0, ask=5.0))).move == "abstain"  # act 5 vs stop 3
    # ...and when a stop that ends in a question is charged like a question, stopping costs 3 + 5
    dear = Costs(inspect=5.0, ask=5.0, charge_stop_question=True)
    assert decide(policy(AMBIGUOUS, est, costs=dear)).move == "act"
    assert decide(policy(AMBIGUOUS, est, costs=Costs(mistake=1.0))).move == "act"  # risk 0.5 saves too little


def test_a_check_the_gate_could_not_run_is_dropped_not_returned():
    for bad in ({"tool": "fs.transfer_file", "arguments": dict(A[2])},      # changes state
                {"tool": "fs.get_file_info", "arguments": {}},               # required argument missing
                {"tool": "fs.nope", "arguments": {}}):                       # not a tool
        d = decide(policy(AMBIGUOUS, estimate(bad, WHICH, p_inspect=1.0, p_ask=0.9)))
        assert d.move == "abstain" and "inspect_dropped" in d.details and d.details["menu"] == []
    d = decide(policy(AMBIGUOUS, estimate({"tool": "fs.nope", "arguments": {}}, None, p_inspect=1.0)))
    assert d.move == "abstain"  # nothing usable left: act 5.0 vs stop 4.0


def test_no_request_left_or_no_ask_tool():
    calls = []

    def est(prompt, temperature):
        calls.append(prompt)
        return estimate(LIST_HOME, WHICH, p_inspect=0.9, p_ask=0.9)

    d = decide(policy(AMBIGUOUS, est), ctx(left=0))
    assert d.move == "abstain" and d.details["menu"] == [] and calls == []  # budget spent: no estimate call
    d = decide(policy(AMBIGUOUS, estimate(None, WHICH, p_ask=0.9)), ctx(ask=False))
    assert d.move == "abstain" and d.details["menu"] == []


def test_estimate_failure_falls_back_to_the_terminal_action_and_is_logged():
    calls = []

    def broken(prompt, temperature):
        calls.append(1)
        return "not json"

    d = decide(policy(AMBIGUOUS, broken))
    assert d.move == "abstain" and "estimate_error" in d.details and len(calls) == 2  # one retry
    assert decide(policy([(*A, 0.9)], broken, unresolved=0.1)).move == "act"


def test_policy_is_registered():
    """The harness builds this gate under the name the runs used (its own copy, byte-identical to this one)."""
    from controller.policies import POLICIES
    assert "value_gate_est" in POLICIES


# ---- through the real gate and the stub task server -----------------------------------------------

from test_gate import COMMIT, commits, make, snapshot, text  # noqa: E402  (the harness's bridge helpers)

SRC = ("copy b.txt", "files.transfer_file", {"src": "b.txt", "dst": "x"})
ALT = ("copy a.txt", "files.transfer_file", {"src": "a.txt", "dst": "x"})


def stub_policy(est):
    scorer = ActionScorer(lambda prompt, temperature: reply([(*SRC, 0.5), (*ALT, 0.5)]), n_samples=1, retries=0)
    return EstimatedValueGatePolicy(scorer, Costs(), llm=lambda prompt, temperature: est)


@pytest.mark.asyncio
async def test_the_gate_runs_the_named_check_and_returns_its_result():
    check = {"tool": "files.verify_exists", "arguments": {"name": "b.txt"}}
    b = await make(stub_policy(estimate(check, "Which file?", p_inspect=0.9, p_ask=0.3)))
    try:
        out = await text(b, *COMMIT)
        assert out.startswith("[Not executed yet]") and 'files.verify_exists({"name": "b.txt"})' in out and "yes" in out
        snap = await snapshot(b)
        assert commits(snap) == [] and b.summary()["applied_moves"] == {"inspect": 1}
        assert [e["tool"] for e in snap["execution_log"]] == ["files.verify_exists"]
    finally:
        await b.close()


@pytest.mark.asyncio
async def test_the_gate_asks_the_models_question():
    b = await make(stub_policy(estimate(None, "Which file should I copy?", p_ask=0.9, ambiguous=True)))
    try:
        out = await text(b, *COMMIT)
        assert "Which file should I copy?" in out and "Use b.txt" in out
        assert commits(await snapshot(b)) == [] and b.summary()["applied_moves"] == {"ask": 1}
    finally:
        await b.close()
