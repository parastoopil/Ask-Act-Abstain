"""The re-scoring experiment's analysis (rescoring/analyze.py), its context rebuild (rescoring/contexts.py), and the
common fill for live runs on part of the test list (analysis/saved_runs.py). No model calls."""
import csv
import os
import sys

import numpy as np
import pytest

from conftest import REPO, gate_skip_reason

sys.path.insert(0, str(REPO / "analysis"))
sys.path.insert(0, str(REPO / "rescoring"))

import analyze  # noqa: E402
import saved_runs as sr  # noqa: E402


# ------------------------------------------------------------------ the analysis


def rows(specs):
    """Rows from (pair, wrong, narrow, wide, group)."""
    return [{"pair": ("c", p), "wrong": w, "narrow": n, "wide": x, "group": g, "run": "1", "category": "c",
             "task_id": p, "side": "abstain" if w else "act"} for p, w, n, x, g in specs]


def test_auroc_counts_ties_as_half():
    p = np.array([0.9, 0.5, 0.5, 0.1])
    wrong = np.array([True, True, False, False])
    assert analyze.auroc(p, wrong) == pytest.approx((2 + 1 + 0.5) / 4)
    assert np.isnan(analyze.auroc(p, np.zeros(4, dtype=bool)))


def test_misses_false_alarms_and_the_one_step_cost():
    p = np.array([0.30, 0.31, 0.10, 0.50])
    wrong = np.array([True, True, False, False])
    out = analyze.at_line(p, wrong, 0.30)
    assert (out["misses"], out["false_alarms"], out["cost"]) == (1, 1, 13.0)


def test_the_decision_rule_adopts_unless_the_wide_cost_is_higher():
    tie = rows([("a", True, 0.5, 0.5, "ask"), ("b", False, 0.1, 0.1, "other")])
    assert analyze.adopt(tie)[0]
    worse = rows([("a", True, 0.5, 0.2, "ask"), ("b", False, 0.1, 0.1, "other")])
    assert analyze.adopt(worse) == (False, 0.0, 10.0)


def test_the_bootstrap_resamples_whole_pairs_and_pairs_the_arms():
    data = rows([(f"p{i}", i % 2 == 0, 0.2 + 0.05 * i, 0.2 + 0.05 * i, "ask") for i in range(10)])
    b = analyze.bootstrap(data, analyze.separation, resamples=200)
    assert b["auroc_diff"][:3] == (0.0, 0.0, 0.0)  # identical arms: every paired difference is 0
    assert b["auroc_narrow"][1] <= b["auroc_narrow"][0] <= b["auroc_narrow"][2]


def test_reliability_bins_cover_every_call():
    p = np.array([0.0, 0.19, 0.2, 0.55, 0.8, 1.0])
    table = analyze.reliability(p, np.array([False] * 6))
    assert [n for _, _, n, _, _ in table] == [2, 1, 1, 0, 2]


def test_the_tables_hold_no_paths_or_free_text():
    for path in analyze.TABLES.values():
        if not path.exists():
            continue
        with open(path, newline="") as fh:
            table = list(csv.DictReader(fh))
        assert list(table[0]) == ["call_id", "run", "category", "task_id", "side", "group", "wrong", "narrow_p_wrong",
                                  "wide_p_wrong", "narrow_samples", "wide_samples"]
        assert not any("/export" in v or "\\" in v for r in table for v in r.values())


def test_the_development_table_has_the_sixty_first_calls():
    path = analyze.TABLES["development"]
    if not path.exists():
        pytest.skip("the development arm has not been scored")
    with open(path, newline="") as fh:
        table = list(csv.DictReader(fh))
    assert len(table) == 60 and sum(r["wrong"] == "1" for r in table) == 22
    from baselines import conformal as cf

    narrow = sorted((r["category"], r["task_id"], float(r["narrow_p_wrong"])) for r in table)
    assert narrow == sorted((c.pair[0], c.pair[1], round(c.p_wrong, 4)) for c in cf.load_calls(first_only=True))


# ------------------------------------------------------------------ common fill


def test_common_fill_gives_every_policy_the_plain_outcome_off_the_list():
    versions = sr.decision_versions()
    assert len(versions) == 39
    plain = sr.policy_rows("plain")
    filled_plain = sr.common_fill(plain, versions, plain)
    assert sorted(map(sr.version_of, filled_plain)) == sorted(map(sr.version_of, plain))
    gate = sr.common_fill(sr.policy_rows("act_gate"), versions, plain)
    assert len(gate) == 204
    by_key = {(r["run"], *sr.version_of(r)): r["outcome"] for r in plain}
    off = [r for r in gate if sr.version_of(r) not in versions]
    assert len(off) == 87 and all(r["outcome"] == by_key[(r["run"], *sr.version_of(r))] for r in off)
    on = [r for r in gate if sr.version_of(r) in versions]
    assert all(r["tag"].startswith("test_act_gate") for r in on)


def test_under_common_fill_a_difference_comes_only_from_the_listed_versions():
    versions = sr.decision_versions()
    plain = sr.policy_rows("plain")
    a = sr.common_fill(sr.policy_rows("act_gate"), versions, plain)
    b = sr.common_fill(sr.policy_rows("value_gate_est"), versions, plain)
    diff_all = sr.row_costs(b).mean() - sr.row_costs(a).mean()
    on = lambda rs: [r for r in rs if sr.version_of(r) in versions]  # noqa: E731
    diff_on = sr.row_costs(on(b)).mean() - sr.row_costs(on(a)).mean()
    assert diff_all == pytest.approx(diff_on * 39 / 68)


def test_common_fill_needs_every_listed_version_in_each_run():
    versions = sr.decision_versions()
    rows_ = [r for r in sr.policy_rows("act_gate") if r["run"] == 1][:10]
    with pytest.raises(ValueError, match="lacks"):
        sr.common_fill(rows_, versions)


# ------------------------------------------------------------------ the context rebuild


@pytest.fixture(scope="module")
def harness_and_data():
    reason = gate_skip_reason()
    if reason:
        pytest.skip(reason)
    import contexts

    data = os.environ.get("AGENTABSTAIN_DATA") or str(contexts.FORK / "data")
    if not (contexts.Path(data) / "tasks").exists():
        pytest.skip("the benchmark data is not downloaded")
    contexts.use_harness()
    return contexts


def test_the_rebuilt_first_calls_match_what_the_runs_logged(harness_and_data):
    contexts = harness_and_data
    dev, test = contexts.development_calls(limit=5), contexts.test_calls(limit=10)
    lines = contexts.check_rebuild(dev, test)
    assert lines[0] == ("test: 10 first calls; mismatches: position 0, log_tail 0, kinds 0, listing 0, "
                        "prompt_text 0, prompt 0")
    assert "call differs from the scored one: 0" in lines[1]


def test_the_saved_replies_give_the_wide_scores_in_the_table(harness_and_data):
    import asyncio

    import run_wide

    from estimated_gate.wide_scorer import WideContextScorer

    if not (run_wide.RAW / "development_replies.jsonl").exists():
        pytest.skip("the raw replies are not in this checkout (they are not tracked)")
    with open(analyze.TABLES["development"], newline="") as fh:
        table = {r["call_id"]: r for r in csv.DictReader(fh)}
    store = run_wide.ReplyStore("development")
    for c in harness_and_data.development_calls(limit=6):
        s = asyncio.run(WideContextScorer(store.llm(c.call_id), threads=False).score(c.inp))
        assert round(s.p_wrong, 4) == float(table[c.call_id]["wide_p_wrong"])
        assert len(s.samples) == int(table[c.call_id]["wide_samples"])
