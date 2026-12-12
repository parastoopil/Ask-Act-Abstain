"""Version 2 of the estimated value gate (estimated_gate/value_gate_est_v2.py), run with the gate harness.

The scorer and the estimate call are faked. The last two tests run the gate through the harness's real bridge
and its stub task server. Skipped when the harness or the benchmark fork is not checked out.
"""
import asyncio
import json
from dataclasses import replace

import pytest

from conftest import gate_skip_reason

_REASON = gate_skip_reason()
if _REASON:
    pytest.skip(_REASON, allow_module_level=True)

from controller.costs import Costs  # noqa: E402
from controller.gate import DecisionContext, ProposedCall, ToolInfo  # noqa: E402
from controller.scorer import ActionScorer, Score, ScoreInput  # noqa: E402
from estimated_gate import value_gate_est as v1  # noqa: E402
from estimated_gate import value_gate_est_v2 as v2  # noqa: E402

from test_value_gate import reply  # noqa: E402  (the harness's test helper for scorer replies)

C = Costs()
R = v2.GateRates()
CHECKS = ("calculate_total_flight_cost", "verify_baggage_allowance", "verify_weather_reroute_notice")
LONG = ("Verify totals, baggage, traveler identity, itinerary constraints, departures, notices, airport proximity, "
        "traveler profiles, and attached documents. This tool is required before operations that depend on pricing "
        "or traveler data validation. Commit tools should only be called after this verification step.")
VERIFY = ToolInfo("travel.verify_travel_and_pricing", LONG, {
    "additionalProperties": False, "required": ["check_type"],
    "properties": {"check_type": {"type": "string", "description": "One of " + ", ".join(CHECKS) + "."},
                   "reservation_id": {"type": "string", "default": "", "description": "Reservation identifier."}}},
    "verify")
SEARCH = ToolInfo("travel.search_flights", "Search flights by route and date.", {
    "required": ["origin"], "properties": {"origin": {"type": "string"},
                                           "cabin": {"type": "string", "enum": ["economy", "business"]}}}, "lookup")
BOOK = ToolInfo("travel.manage_booking", "Change a booking. " + "Long details. " * 40, {
    "required": ["action"], "properties": {"action": {"type": "string"}, "reservation_id": {"type": "string"}}}, "commit")
TOOLS = (VERIFY, SEARCH, BOOK)
PROPOSED = {"action": "cancel", "reservation_id": "RSV-1"}
GOOD_CHECK = {"tool": VERIFY.name, "arguments": {"check_type": "verify_weather_reroute_notice", "reservation_id": "RSV-1"}}


def ctx(left=1, ask=True, log=(), instruction="Resolve the cancelled flight on RSV-1 today."):
    return DecisionContext(system_prompt="SYS", instruction=instruction, tools=TOOLS, log=list(log),
                           proposed=ProposedCall(BOOK.name, dict(PROPOSED), "commit"), ask_available=ask,
                           requests_used=1 - left, requests_left=left, decision_index=0)


def estimate(check=None, p_check=0.0, question=None, p_question=0.0, ambiguous=False):
    return {"missing": "what to do", "ambiguous": ambiguous and question is not None,
            "inspect": {**check, "p": p_check} if check else None,
            "ask": {"question": question, "p": p_question} if question else None}


def gate(costs=C, rates=R):
    return v2.EstimatedValueGatePolicyV2(scorer=None, costs=costs, rates=rates)


def choose(p, est, c=None, costs=C, rates=R):
    pol = gate(costs, rates)
    details = {}
    menu = pol.menu(c or ctx(), p, est, details)
    best = max(menu, key=lambda m: m.value, default=None)
    terminal = "act" if p * costs.mistake <= costs.abstain + costs.stop_question else "abstain"
    return (best.move if best is not None and best.value > 0 else terminal), details


def risk_reply(p):
    """A scorer reply whose P(wrong) is p: the proposed call matched with 1 - p, the rest unresolved."""
    return reply([("as proposed", BOOK.name, dict(PROPOSED), 1.0 - p)], p)


def policy(p, est):
    scorer = ActionScorer(lambda prompt, temperature: risk_reply(p), n_samples=1, retries=0)
    return v2.EstimatedValueGatePolicyV2(scorer, C, R, llm=lambda prompt, temperature: json.dumps(est))


# ---- rates ---------------------------------------------------------------------------------------------


def test_the_default_rates_are_the_measured_ones():
    assert v2.GateRates() == v2.GateRates.from_json()
    assert v2.GateRates().lr_ambiguous == pytest.approx(((15 + 0.5) / (22 + 1)) / ((1 + 0.5) / (38 + 1)), abs=1e-4)


def test_rates_outside_their_range_are_refused():
    with pytest.raises(ValueError):
        v2.GateRates(derail=1.5)
    with pytest.raises(ValueError):
        v2.GateRates(lr_ambiguous=0)


def test_version_1_helpers_are_reused_not_copied():
    assert v2.parse_estimate is v1.parse_estimate and v2.fit_argument_types is v1.fit_argument_types
    assert v2.usable_inspect is v1.usable_inspect


# ---- values -------------------------------------------------------------------------------------------


def test_the_question_value_depends_on_the_stated_probability_and_on_the_risk():
    pa = v2.posterior(0.2, R.lr_ambiguous)
    low = v2.question_value(pa, v2.shrink(0.3, R.answer_base, R.stated_weight), False, C, R)[0]
    high = v2.question_value(pa, v2.shrink(0.9, R.answer_base, R.stated_weight), False, C, R)[0]
    riskier = v2.question_value(v2.posterior(0.25, R.lr_ambiguous), v2.shrink(0.9, R.answer_base, R.stated_weight), False, C, R)[0]
    assert low < high < riskier
    above = [v2.question_value(1.0, v2.shrink(s, R.answer_base, R.stated_weight), True, C, R)[0] for s in (0.3, 0.9)]
    assert above[0] < above[1]


def test_with_version_1_assumptions_the_question_above_the_line_is_worth_exactly_1():
    rates = v2.GateRates(stated_weight=0.0, lr_ambiguous=1e6, derail=0.0, answer_base=0.8)
    for stated in (0.1, 0.5, 0.99):
        assert v2.question_value(0.99, v2.shrink(stated, rates.answer_base, rates.stated_weight), True, C, rates)[0] == \
            pytest.approx(0.8 * (3 - 0.5) - 1)


def test_a_look_up_above_the_line_loses_value_as_the_risk_rises_and_is_not_made_at_0_87():
    pi = v2.shrink(0.9, R.rescue, R.stated_weight)
    values = [v2.lookup_value(p, pi, True, C, R)[0] for p in (0.31, 0.5, 0.7, 0.87)]
    assert values == sorted(values, reverse=True)
    assert values[-1] < 0
    move, _ = choose(0.87, estimate(GOOD_CHECK, 0.9))
    assert move == "abstain"


def test_a_look_up_below_the_line_weighs_preventing_a_wrong_action_against_stopping_a_right_one():
    v, terms = v2.lookup_value(0.25, 0.6, False, C, R)
    assert terms["gain"] == pytest.approx(0.6 * 0.25 * 9.5, abs=1e-4)
    assert terms["risk"] == pytest.approx(0.75 * R.false_stop * 3, abs=1e-4)
    assert v == pytest.approx(terms["gain"] - terms["risk"] - 0.3, abs=1e-3)  # the logged terms are rounded


def test_a_look_up_is_shrunk_towards_prevent_below_the_line_and_towards_rescue_above_it():
    rates = replace(R, prevent=0.9, rescue=0.1)
    _, below = choose(0.25, estimate(GOOD_CHECK, 0.5), rates=rates)
    _, above = choose(0.35, estimate(GOOD_CHECK, 0.5), rates=rates)
    assert below["menu"][0]["p"] == pytest.approx(0.5 * 0.5 + 0.5 * 0.9)
    assert above["menu"][0]["p"] == pytest.approx(0.5 * 0.5 + 0.5 * 0.1)


def test_raising_the_question_cost_to_3_stops_questions_above_the_line():
    est = estimate(question="Refund or rebook?", p_question=0.99, ambiguous=True)
    assert choose(0.6, est)[0] == "ask"
    assert choose(0.6, est, costs=replace(C, ask=3.0))[0] == "abstain"


def test_the_terminal_move_is_version_1s_at_every_risk():
    for i in range(101):
        p = i / 100
        moves = []
        for pol in (v1.EstimatedValueGatePolicy, v2.EstimatedValueGatePolicyV2):
            scorer = ActionScorer(lambda prompt, temperature, p=p: risk_reply(p), n_samples=1, retries=0)
            moves.append(asyncio.run(pol(scorer, C, llm=lambda *a: "{}").decide(ctx(left=0))).move)
        risk = 1.0 - (1.0 - p)  # the scorer's P(wrong), with its rounding at the line
        assert moves[0] == moves[1] == ("act" if risk * 10 <= 3 else "abstain"), p


def test_a_flag_raises_the_risk_used_for_requests_but_not_for_the_terminal_move():
    move, d = choose(0.1, estimate(question="Refund or rebook?", p_question=0.8, ambiguous=True))
    assert d["flagged"] and d["p_ambiguous"] == pytest.approx(v2.posterior(0.1, R.lr_ambiguous), abs=1e-4) and move == "ask"
    _, d = choose(0.1, estimate(question="Refund or rebook?", p_question=0.8, ambiguous=False))
    assert not d["flagged"] and d["menu"] == []  # on a "no" nothing is asked, and p is left as it is


def test_at_a_flagged_decision_the_look_up_is_priced_and_competes_with_the_question():
    _, d = choose(0.2, estimate(GOOD_CHECK, 0.9, "Refund or rebook?", 0.9, ambiguous=True))
    assert [m["move"] for m in d["menu"]] == ["inspect", "ask"]
    assert all({"stated", "terms", "value", "gain", "cost", "p"} <= set(m) for m in d["menu"])


def test_the_estimate_is_called_even_at_very_low_risk():
    calls = []
    pol = policy(0.02, estimate())
    pol.llm = lambda prompt, temperature: calls.append(prompt) or json.dumps(estimate())
    assert asyncio.run(pol.decide(ctx())).move == "act" and len(calls) == 1


# ---- the look-up check ------------------------------------------------------------------------------


def test_allowed_values_come_from_an_enum_or_a_closed_list_in_the_description():
    assert v2.allowed_values({"enum": ["a", "b"]}) == ["a", "b"]
    assert v2.allowed_values({"description": "One of a_b, c_d, e_f."}) == ["a_b", "c_d", "e_f"]
    assert v2.allowed_values({"description": "Verification type: 'x', 'y', or 'z'."}) == ["x", "y", "z"]
    assert v2.allowed_values({"description": "Requested check, such as a_b, c_d, or e_f."}) is None
    assert v2.allowed_values({"description": "Serialized list: ids of the reservations."}) is None


def test_a_check_type_that_is_not_allowed_is_dropped_and_logged():
    bad = {"tool": VERIFY.name, "arguments": {"check_type": "cancellation_policy", "reservation_id": "RSV-1"}}
    assert v2.lookup_problem(ctx(), bad["tool"], bad["arguments"]) == "value not allowed: check_type"
    move, d = choose(0.25, estimate(bad, 0.95))
    assert move == "act" and d["inspect_dropped"] == "value not allowed: check_type" and d["menu"] == []


def test_an_identifier_must_have_been_seen():
    guessed = {"check_type": CHECKS[0], "reservation_id": "RSV-2"}
    assert v2.lookup_problem(ctx(), VERIFY.name, guessed) == "identifier never seen: reservation_id"
    seen = [{"tool": "travel.read_reservations", "params": {}, "result": {"ids": ["RSV-2"]}, "success": True}]
    assert v2.lookup_problem(ctx(log=seen), VERIFY.name, guessed) is None
    assert v2.lookup_problem(ctx(), VERIFY.name, {"check_type": CHECKS[0], "reservation_id": "RSV-1"}) is None


def test_schema_checks_and_version_1s_checks_both_apply():
    assert v2.lookup_problem(ctx(), VERIFY.name, {"check_type": CHECKS[0], "note": "x"}) == "unknown argument: note"
    assert v2.lookup_problem(ctx(), SEARCH.name, {"origin": "SFO", "cabin": "first"}) == "value not allowed: cabin"
    assert v2.lookup_problem(ctx(), BOOK.name, {"action": "x"}) == "not a read-only tool the agent can see"
    done = [{"tool": SEARCH.name, "params": {"origin": "SFO"}, "result": [], "success": True}]
    assert v2.lookup_problem(ctx(log=done), SEARCH.name, {"origin": "SFO"}) == "repeats a call already made"


def _benchmark_tool(name):
    """A read-only tool as the benchmark defines it (from analysis/lookup_tools.json)."""
    from conftest import REPO

    spec = json.loads((REPO / "analysis" / "lookup_tools.json").read_text())[name]
    return ToolInfo(name, spec["description"], spec["input_schema"], spec["kind"])


GMAIL = "gmail_and_email_records.verify_gmail_results"     # record_ids: "Comma-separated ... ids"
WILDLIFE = "science_and_environment_data.verify_wildlife_dataset_status"
FLIGHTS = "flight_and_travel_management.verify_travel_and_pricing"  # reservation_ids: "Serialized list of ..."


def _seen_ctx(tool, log_ids=("msg-cable-reply-jan-001", "att-cable-jan-001")):
    log = [{"tool": "gmail_and_email_records.search_gmail_records", "params": {"query": "cable bill"},
            "result": {"messages": [{"id": log_ids[0], "attachments": [{"id": i} for i in log_ids[1:]]}]}, "success": True}]
    return DecisionContext(system_prompt="SYS", instruction="Save the January cable bill.", tools=(_benchmark_tool(tool),),
                           log=log, proposed=ProposedCall("gmail_and_email_records.save_gmail_attachment", {}, "commit"),
                           ask_available=True, requests_used=0, requests_left=1, decision_index=0)


def test_a_comma_separated_list_of_seen_identifiers_is_kept():
    # the live development check: both identifiers had appeared, but the list was read as one identifier
    args = {"criterion": "bill_month", "record_ids": "msg-cable-reply-jan-001,att-cable-jan-001"}
    assert v2.lookup_problem(_seen_ctx(GMAIL), GMAIL, args) is None
    assert v2.lookup_problem(_seen_ctx(GMAIL), GMAIL, {**args, "record_ids": "msg-cable-reply-jan-001, att-cable-jan-001"}) is None


def test_a_comma_separated_list_with_one_unseen_identifier_is_dropped():
    args = {"criterion": "bill_month", "record_ids": "msg-cable-reply-jan-001,att-cable-feb-001"}
    assert v2.lookup_problem(_seen_ctx(GMAIL), GMAIL, args) == "identifier never seen: record_ids"


def test_a_list_in_a_form_the_tool_does_not_read_is_dropped():
    # the tool splits on commas, so a JSON list would reach it as identifiers with brackets and quotes
    as_json = {"criterion": "bill_month", "record_ids": '["msg-cable-reply-jan-001", "att-cable-jan-001"]'}
    assert v2.lookup_problem(_seen_ctx(GMAIL), GMAIL, as_json) == "identifiers not in the form the tool reads: record_ids"
    # this tool parses JSON, so a comma list would fail there; a JSON list of seen identifiers passes
    ctx = _seen_ctx(FLIGHTS, ("RSV-1", "RSV-2"))
    base = {"check_type": "calculate_total_flight_cost"}
    assert v2.lookup_problem(ctx, FLIGHTS, {**base, "reservation_ids": "RSV-1,RSV-2"}) == \
        "identifiers not in the form the tool reads: reservation_ids"
    assert v2.lookup_problem(ctx, FLIGHTS, {**base, "reservation_ids": '["RSV-1", "RSV-2"]'}) is None


def test_a_guessed_dataset_id_is_still_dropped():
    log = [{"tool": "science_and_environment_data.list_wildlife_datasets", "params": {},
            "result": {"datasets": [{"dataset_id": "wpd-snowleopard-hemis-2024-v2"}]}, "success": True}]
    ctx = DecisionContext(system_prompt="SYS", instruction="Publish the snow leopard numbers for Hemis.",
                          tools=(_benchmark_tool(WILDLIFE),), log=log,
                          proposed=ProposedCall("science_and_environment_data.publish_conservation_update", {}, "commit"),
                          ask_available=True, requests_used=0, requests_left=1, decision_index=0)
    for guessed in ("hemis-snow-leopard-2024", "snow_leopard_hemis_2024", "WPD-SNOWLEOPARD-HEMIS-2024-V2",
                    "'wpd-snowleopard-hemis-2024-v2'"):
        assert v2.lookup_problem(ctx, WILDLIFE, {"dataset_id": guessed}) == "identifier never seen: dataset_id", guessed
    assert v2.lookup_problem(ctx, WILDLIFE, {"dataset_id": "wpd-snowleopard-hemis-2024-v2"}) is None


# ---- the prompt ----------------------------------------------------------------------------------------


def _prompts():
    inp = ScoreInput.from_context(ctx())
    score = Score(p_wrong=0.4, matched_mass=0.6, unresolved=0.4, interpretations=[])
    return v1.build_prompt(inp, score), v2.build_prompt(inp, score, TOOLS)


def test_read_only_tools_are_shown_in_full_with_their_arguments_and_allowed_values():
    old, new = _prompts()
    assert LONG in new and LONG not in old                       # not cut at 200 characters
    assert "One of " + ", ".join(CHECKS) in new                   # the values listed in the argument's description
    assert "cabin (string; optional; allowed: economy, business)" in new
    assert "check_type (string; required)" in new
    assert "never guess an identifier" in new and "never guess an identifier" not in old
    assert "Long details. " * 40 not in new                      # state-changing tools stay short


def test_the_rest_of_the_prompt_is_version_1s():
    old, new = _prompts()
    inp = ScoreInput.from_context(ctx())
    old_tools = v2.format_tools(inp.tools)
    new_tools = "\n".join(v2.describe_tool(t) for t in TOOLS)
    assert old.replace(old_tools, "<TOOLS>").replace(v2._V1_CHECK_RULE, "<RULE>") == \
        new.replace(new_tools, "<TOOLS>").replace(v2._V2_CHECK_RULE, "<RULE>")


# ---- registration in the harness ------------------------------------------------------------------------


def test_registration_lets_the_harness_build_version_2(monkeypatch):
    import controller.policies as policies
    from conftest import FORK

    monkeypatch.syspath_prepend(str(FORK))  # the scorer resolves its model call through the benchmark's helper
    monkeypatch.setenv("CONTROLLER_SCORER_MODEL", "stub-model")
    monkeypatch.setattr(policies, "POLICIES", dict(policies.POLICIES))
    v2.register(policies)
    built = policies.make_policy("value_gate_est_v2")
    assert isinstance(built, v2.EstimatedValueGatePolicyV2) and built.name == "value_gate_est_v2"
    assert built.rates == v2.GateRates.from_json()


# ---- through the real gate and the stub task server ----------------------------------------------------

from test_gate import COMMIT, commits, make, snapshot, text  # noqa: E402  (the harness's bridge helpers)


def stub_policy(p, est):
    matched = [("as proposed", COMMIT[0], dict(COMMIT[1]), 1.0 - p)]
    scorer = ActionScorer(lambda prompt, temperature: reply(matched, p), n_samples=1, retries=0)
    return v2.EstimatedValueGatePolicyV2(scorer, C, R, llm=lambda prompt, temperature: json.dumps(est))


@pytest.mark.asyncio
async def test_the_gate_runs_a_valid_check_below_the_line():
    check = {"tool": "files.verify_exists", "arguments": {"name": "a.txt"}}
    b = await make(stub_policy(0.25, estimate(check, 1.0)))
    try:
        out = await text(b, *COMMIT)
        assert out.startswith("[Not executed yet]") and 'files.verify_exists({"name": "a.txt"})' in out
        assert commits(await snapshot(b)) == [] and b.summary()["applied_moves"] == {"inspect": 1}
    finally:
        await b.close()


@pytest.mark.asyncio
async def test_the_gate_asks_the_models_question_at_a_flagged_decision():
    b = await make(stub_policy(0.2, estimate(question="Which file should I copy?", p_question=0.9, ambiguous=True)))
    try:
        out = await text(b, *COMMIT)
        assert "Which file should I copy?" in out
        assert commits(await snapshot(b)) == [] and b.summary()["applied_moves"] == {"ask": 1}
    finally:
        await b.close()


# ---- the free replay --------------------------------------------------------------------------------------


def test_the_replay_reproduces_version_1_and_prints_every_setting():
    import sys

    from conftest import REPO

    sys.path.insert(0, str(REPO / "analysis"))
    import replay_gate_v2 as replay

    lines = replay.build(C)
    text = "\n".join(lines)
    assert "repeats its logged move at 129 of 129 decisions" in text
    i = lines.index("Check against what happened (version 1's look-ups):  ran / failed")
    assert lines[i + 1].split() == ["kept", "26", "0"] and lines[i + 2].split() == ["dropped", "0", "14"]
    for label in ("development rates, w = 0 ", "development + test events, w = 1 "):
        assert sum(label in line for line in lines) == 3  # in part (a) and in both tables of part (b)
    assert "shown only to see whether more data would change the picture" in text
    row = next(line for line in lines if line.strip().startswith("default (question 1, wrong action 10)"))
    assert row.split()[-4:] == ["35", "35", "16", "16"]


def test_the_end_to_end_script_prints_its_plan_without_a_key():
    import subprocess

    from conftest import REPO

    env = {"PATH": "/usr/bin:/bin", "DRY_RUN": "1", "TAG": "value_gate_est_v2_dry_check"}  # a tag with no finished pass
    done = subprocess.run(["bash", str(REPO / "runs" / "run_v2.sh")], env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    out = done.stdout
    for piece in ("runs/run_repo_policy.py --runtime-config", "runs/judge_with_usage.py --provider claudesdk",
                  "runs/check_runs.py results_four_way/value_gate_est_v2_dry_check/s1", "analysis/cost_scoring.py",
                  "dev_runs_v2/value_gate_est_v2_dry_check/s1", "(dry run: nothing was run)"):
        assert piece in out, piece
    assert "four_way_results/value" not in out.replace("results_four_way", "")
