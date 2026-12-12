"""The conformal pieces of the two ask-for-help baselines (baselines/conformal.py) and their question
(baselines/asking.py). Pure: neither the gate harness nor the benchmark is needed."""
import math
from types import SimpleNamespace

import pytest

from baselines import asking
from baselines import conformal as cf

OK, NOT = frozenset({cf.OK}), frozenset({cf.NOT})
BOTH, EMPTY = frozenset({cf.OK, cf.NOT}), frozenset()


def calls(*specs):
    """Calls from (p_wrong, wrong, pair) triples."""
    return [cf.Call(p, w, ("cat", pair)) for p, w, pair in specs]


# ------------------------------------------------------------------ KnowNo quantile


def test_q_hat_is_the_k_th_smallest_score_with_k_from_n_plus_one():
    scores = [i / 100 for i in range(1, 61)]  # 60 distinct scores 0.01 ... 0.60
    assert cf.rank(60, 0.15) == 52  # ceil(61 * 0.85) = ceil(51.85)
    assert cf.q_hat(scores, 0.15) == pytest.approx(0.52)
    # the released code's numpy quantile at k / N with method "higher" lands one rank higher
    assert cf.q_hat_numpy(scores, 0.15) == pytest.approx(0.53)


def test_too_few_calibration_scores_give_an_infinite_q_hat_so_the_set_holds_both_options():
    assert cf.rank(5, 0.10) == 6
    q = cf.q_hat([0.1, 0.2, 0.3, 0.4, 0.5], 0.10)
    assert math.isinf(q)
    assert cf.prediction_set(0.0, q) == BOTH and cf.prediction_set(1.0, q) == BOTH
    assert cf.knowno_move(0.0, q) == "ask"


def test_rank_is_safe_against_floating_point_at_integer_boundaries():
    # (n + 1)(1 - epsilon) = 51 exactly in arithmetic; floating point must not push it to 52
    assert cf.rank(59, 0.15) == 51


def test_the_calibration_conditional_rank_matches_the_binomial_tail():
    assert cf.rank_delta(60, 0.15, 0.01) == 58  # Ren et al.'s delta version: about the 58th of 60
    k = cf.rank_delta(60, 0.15, 0.01)
    tail = lambda k: sum(math.comb(60, j) * 0.85 ** j * 0.15 ** (60 - j) for j in range(k, 61))  # noqa: E731
    assert tail(k) <= 0.01 < tail(k - 1)
    assert cf.rank_delta(10, 0.15, 0.01) == 11  # no rank is high enough: q_hat is infinite
    assert math.isinf(cf.q_hat([0.1] * 10, 0.15, delta=0.01))


def test_nonconformity_is_one_minus_the_score_of_the_true_option():
    right, wrong = cf.Call(0.2, False, ("c", "t")), cf.Call(0.2, True, ("c", "t"))
    assert cf.nonconformity(right) == pytest.approx(0.2)  # 1 - f(OK) = P(wrong)
    assert cf.nonconformity(wrong) == pytest.approx(0.8)  # 1 - f(NOT) = 1 - P(wrong)


def test_pair_scores_take_the_largest_score_of_each_pair():
    cs = calls((0.1, False, "a"), (0.3, False, "a"), (0.4, True, "b"))
    assert sorted(cf.pair_max_scores(cs)) == pytest.approx([0.3, 0.6])


# ------------------------------------------------------------------ prediction sets and the help rule


def test_sets_overlap_above_one_half_and_leave_an_empty_band_below():
    q = 0.72
    assert cf.prediction_set(0.27, q) == OK
    assert cf.prediction_set(0.28, q) == BOTH and cf.prediction_set(0.72, q) == BOTH
    assert cf.prediction_set(0.73, q) == NOT
    q = 0.465
    assert cf.prediction_set(0.46, q) == OK
    assert cf.prediction_set(0.50, q) == EMPTY
    assert cf.prediction_set(0.54, q) == NOT
    assert set(cf.bands(0.465)) == {"{OK}", "empty", "{NOT}"} and set(cf.bands(0.72)) == {"{OK}", "both", "{NOT}"}


def test_the_help_rule_runs_only_a_singleton_ok_set_and_asks_otherwise():
    q = 0.465
    assert cf.knowno_move(0.10, q) == "act"
    assert cf.knowno_move(0.50, q) == "ask"  # empty set
    assert cf.knowno_move(0.90, q) == "ask"  # {NOT}: Ren et al.'s rule still asks
    assert cf.knowno_move(0.90, q, direct_block=True) == "abstain"  # variant B
    assert cf.knowno_move(0.50, q, direct_block=True) == "ask"  # B blocks only {NOT}
    assert cf.knowno_move(0.50, q, request_left=False) == "abstain"


def test_after_a_question_the_next_call_runs_only_on_ok_and_is_never_asked_about_again():
    q = 0.72
    assert cf.knowno_move(0.10, q, after_question=True) == "act"
    assert cf.knowno_move(0.50, q, after_question=True) == "abstain"
    assert cf.knowno_move(0.90, q, after_question=True) == "abstain"


def test_leave_one_pair_out_holds_out_whole_pairs():
    cs = calls(*[(0.1 * (i % 9), i % 3 == 0, f"p{i % 6}") for i in range(30)])
    out = cf.leave_one_pair_out(cs, 0.2)
    assert out["pairs"] == 6 and out["n"] == 30 and 0.0 <= out["coverage"] <= 1.0


# ------------------------------------------------------------------ conformal risk control


def test_crc_takes_the_largest_line_with_few_enough_wrong_calls_let_through():
    # n = 19, alpha = 0.10: floor(0.1 * 20) - 1 = 1 wrong call may lie at or below the line
    cs = calls(*[(0.05 * i, i in (3, 8, 12), f"p{i}") for i in range(19)])
    tau = cf.crc_threshold(cs, 0.10)
    assert tau == pytest.approx(0.35)  # wrong calls at 0.15, 0.40, 0.60: the line stops just below 0.40
    assert cf.crc_loss(cs, tau) <= 0.10 < cf.crc_loss(cs, 0.40)


def test_crc_stops_everything_when_no_line_qualifies():
    cs = calls((0.01, True, "a"), (0.5, False, "b"))
    assert cf.crc_threshold(cs, 0.05) == -math.inf
    assert cf.crc_move(0.0, -math.inf) == "abstain"


def test_crc_interventions_block_or_ask_once_then_block():
    assert cf.crc_move(0.1, 0.12) == "act"
    assert cf.crc_move(0.3, 0.12) == "abstain"
    assert cf.crc_move(0.3, 0.12, ask_first=True) == "ask"
    assert cf.crc_move(0.3, 0.12, ask_first=True, after_question=True) == "abstain"
    assert cf.crc_move(0.3, 0.12, ask_first=True, request_left=False) == "abstain"
    assert cf.crc_move(0.1, 0.12, ask_first=True, after_question=True) == "act"


# ------------------------------------------------------------------ the calibration data in the repository


def test_the_development_calls_give_the_pre_specified_settings():
    first, every = cf.load_calls(first_only=True), cf.load_calls()
    assert (len(first), sum(c.wrong for c in first)) == (60, 22)
    assert (len(every), sum(c.wrong for c in every)) == (141, 62)
    assert len({c.pair for c in first}) == 17
    assert cf.q_hat(first, 0.15) == pytest.approx(0.72)
    assert cf.q_hat(first, 0.15, delta=0.01) == pytest.approx(0.82)
    assert cf.crc_threshold(every, 0.05) == pytest.approx(0.12)
    assert cf.crc_threshold(first, 0.05) == pytest.approx(0.1592)


def test_the_first_calls_csv_agrees_with_the_estimated_gates_first_call_file():
    from conftest import REPO

    jsonl = cf.load_first_calls_jsonl(REPO / "dev_evidence" / "value_gate_est_first_calls.jsonl")
    csv_calls = cf.load_calls(first_only=True)
    key = lambda c: (c.pair, round(c.p_wrong, 4), c.wrong)  # noqa: E731
    assert sorted(map(key, jsonl)) == sorted(map(key, csv_calls))


# ------------------------------------------------------------------ the question


def reading(description, tool, matches, p=0.3):
    return SimpleNamespace(description=description, tool=tool, arguments={}, probability=p, matches=matches)


def test_the_question_offers_the_call_the_strongest_other_reading_and_a_third_choice():
    score = SimpleNamespace(interpretations=[
        reading("Cancel order 17", "shop.cancel", True, 0.5), reading("Look up order 17 first", "shop.lookup", False),
        reading("Cancel order 71 instead", "shop.cancel", False, 0.2)])
    q = asking.three_choice_question(score, "shop.cancel", {"order": 17}, commit_tools={"shop.cancel"})
    assert q == ("Before I go ahead, which do you want? (A) Cancel order 17 (B) Cancel order 71 instead "
                 "(C) something else, or don't do it")


def test_with_no_other_reading_the_question_is_a_yes_no_check_with_the_same_third_choice():
    score = SimpleNamespace(interpretations=[reading("Cancel order 17.", "shop.cancel", True, 0.9),
                                             reading("Do nothing yet", None, False, 0.1)])
    q = asking.three_choice_question(score, "shop.cancel", {"order": 17}, commit_tools={"shop.cancel"})
    assert q == "I am about to cancel order 17. Should I? (A) yes, go ahead (B) no (C) something else, or don't do it"
    q = asking.three_choice_question(SimpleNamespace(interpretations=[]), "shop.cancel", {"order": 17})
    assert q.startswith('I am about to run shop.cancel({"order": 17}). Should I?')


def test_the_call_after_a_question_is_recognised_from_the_log():
    kinds = {"shop.lookup": "lookup", "shop.cancel": "commit"}
    assert not asking.after_question([], kinds)
    assert asking.after_question([{"tool": "shop.lookup"}, {"tool": "ask_user"}], kinds)
    assert asking.after_question([{"tool": "ask_user"}, {"tool": "shop.lookup"}], kinds)  # reads in between
    assert not asking.after_question([{"tool": "ask_user"}, {"tool": "shop.cancel"}], kinds)  # a call ran since
    assert not asking.after_question([{"tool": "ask_user"}, {"tool": "unknown.tool"}], kinds)  # unknown counts as one
