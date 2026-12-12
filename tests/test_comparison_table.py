"""The comparison tables under the common fill (analysis/comparison_table.py), the spend totals (analysis/spend.py)
and the clean-up of a finished pass (runs/finalize_pass.py). No model calls; neither the harness nor the benchmark
is needed."""
import csv
import json
import shutil
import sys

import pytest

from conftest import REPO

sys.path.insert(0, str(REPO / "analysis"))
sys.path.insert(0, str(REPO / "runs"))

import comparison_table as ct  # noqa: E402
import saved_runs as sr  # noqa: E402
import spend as sp  # noqa: E402

V1 = sr.RESULTS / "test_value_gate_est_final_test_focus" / "s1"
AS_NEW = "value_gate_est_as_new_final_test_focus_decisions"


def present_v1_as_new(root, tag=AS_NEW):
    """Run 1 of version 1, cut to the 39 decision-bearing versions, laid out as a finished comparison pass."""
    versions = sr.decision_versions()
    out = root / tag / "s1"
    out.mkdir(parents=True)
    with open(V1 / "run_outcomes.csv", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = [r for r in reader if (r["category"], r["task_id"], r["variant"] or r["side"]) in versions]
        fields = reader.fieldnames
    with open(out / "run_outcomes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (out / "claudesdk").symlink_to(V1 / "claudesdk")
    return out


def test_with_no_new_runs_the_tables_show_the_saved_policies_under_the_common_fill(tmp_path):
    text = ct.build(tmp_path)
    assert "No new live runs yet" in text and text.count("No new runs yet.") == 2
    d = ct.Data(tmp_path)
    assert list(d.rows) == [p.label for p in sr.POLICIES]
    strip = lambda rows: sorted(tuple(sorted((k, v) for k, v in r.items() if k != "tag")) for r in rows)  # noqa: E731
    assert strip(d.rows[d.plain_label]) == strip(d.plain)  # the plain agent fills from itself


def test_a_saved_run_presented_as_new_reproduces_that_policys_own_numbers(tmp_path):
    present_v1_as_new(tmp_path)
    d = ct.Data(tmp_path)
    label = next(k for k in d.rows if AS_NEW in k)
    v1_run1 = [r for r in sr.policy_rows("value_gate_est") if r["run"] == 1]
    expected = sr.common_fill(v1_run1, d.versions, d.plain)
    key = lambda r: (r["run"], *sr.version_of(r))  # noqa: E731
    got = {key(r): (r["outcome"], r["q"], r["reads"]) for r in d.rows[label]}
    assert got == {key(r): (r["outcome"], r["q"], r["reads"]) for r in expected}
    own = sr.row_costs(expected).mean()
    assert d.cost[label].mean() == pytest.approx(own)
    text = ct.build(tmp_path)
    row = next(line for line in text.splitlines() if line.startswith(f"| value_gate_est ({AS_NEW})"))
    assert f"| {own:.2f} [" in row
    assert f"value_gate_est ({AS_NEW}) minus Plain agent (plain)" in text
    assert "2026-12-09" in text and "`value_gate_est_as_new_final_test_focus_decisions`" in text


def test_a_second_pass_is_run_2_and_an_unfinished_pass_is_listed_not_counted(tmp_path):
    present_v1_as_new(tmp_path)
    present_v1_as_new(tmp_path, AS_NEW + "_r2")
    (tmp_path / "knowno_style_final_test_focus_decisions" / "s1").mkdir(parents=True)
    d = ct.Data(tmp_path)
    label = next(k for k in d.rows if AS_NEW in k)
    assert sr.runs_in(d.rows[label]) == 2
    assert d.pending == ["knowno_style_final_test_focus_decisions"]
    assert "Not yet finished" in ct.build(tmp_path)


def test_a_pass_must_cover_the_listed_versions_and_hold_only_s1(tmp_path):
    out = present_v1_as_new(tmp_path)
    (out.parent / "s2").mkdir()
    with pytest.raises(ValueError, match="_r2"):
        ct.Data(tmp_path)
    shutil.rmtree(out.parent / "s2")
    lines = (out / "run_outcomes.csv").read_text().splitlines()
    (out / "run_outcomes.csv").write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(ValueError, match="task versions"):
        ct.Data(tmp_path)


# ------------------------------------------------------------------ spending


def write_pass(folder, gate=(), judge=None, ledger=()):
    folder.mkdir(parents=True, exist_ok=True)
    if gate:
        (folder / "gate_usage.jsonl").write_text("".join(json.dumps(g) + "\n" for g in gate))
    if judge:
        (folder / "judge_usage" / "eval").mkdir(parents=True)
        (folder / "judge_usage" / "eval" / "judge_x.json").write_text(json.dumps(judge))
    if ledger:
        (folder / "agent_ledger.jsonl").write_text("".join(json.dumps(x) + "\n" for x in ledger))


def test_spend_measures_gate_judge_and_deleted_agent_runs_and_estimates_the_rest(tmp_path):
    folder = tmp_path / "t" / "s1"
    write_pass(folder,
               gate=[{"model": "claude-sonnet-4-6", "input_tokens": 1_000_000, "output_tokens": 0, "purpose": "risk"},
                     {"model": "claude-sonnet-4-6", "input_tokens": 0, "output_tokens": 100_000, "purpose": "estimate"}],
               judge={"by_model": {"claude-opus-4-6": {"input_tokens": 200_000, "output_tokens": 0, "calls": 1}}},
               ledger=[{"run": "claudesdk/m/c/t/act/1", "total_cost_usd": 0.25}])
    s = sp.spend("t", comparison=tmp_path, live=tmp_path / "none")
    assert s.gate == pytest.approx(3.0 + 1.5) and s.gate_calls == 2
    assert s.judge_measured == pytest.approx(1.0)
    assert s.agent == pytest.approx(0.25) and s.task_runs == 1  # a deleted run stays counted
    assert s.estimated == 0.0 and not s.finished


def test_spend_on_a_saved_pass_counts_every_agent_run_and_estimates_the_judge(tmp_path):
    out = present_v1_as_new(tmp_path)
    s = sp.spend(AS_NEW, comparison=tmp_path)
    assert s.finished and s.task_runs == 68  # the symlinked folder holds all 68 runs of version 1
    expected = sum(json.loads(p.read_text())["provider_metadata"]["result_message"]["total_cost_usd"]
                   for p in (out / "claudesdk").glob("*/*/*/*/*/run_result.json"))
    assert s.agent == pytest.approx(expected)
    assert s.judge_calls == (0, 68) and s.judge_estimated > 0 and s.questions == 12


def test_the_second_pass_rule(tmp_path):
    first = sp.Spend("a", finished=True, agent=5.0)
    assert sp.second_pass([first], 21.0, first).endswith("allowed")  # 16 left >= 6.5
    big = sp.Spend("a", finished=True, agent=10.0)
    assert sp.second_pass([big, sp.Spend("b", agent=4.0)], 21.0, big).endswith("not allowed")  # 7 left < 13


def test_the_snapshot_keeps_each_run_once(tmp_path):
    run = tmp_path / "claudesdk" / "m" / "c" / "t" / "act" / "20261212T000000Z"
    run.mkdir(parents=True)
    (run / "run_result.json").write_text(json.dumps({"provider_metadata": {"result_message": {"total_cost_usd": 0.1}}}))
    assert sp.snapshot(tmp_path) == 1 and sp.snapshot(tmp_path) == 0
    shutil.rmtree(run)  # fix_failed deleted it
    assert sp.agent_cost(tmp_path) == (pytest.approx(0.1), 1)


# ------------------------------------------------------------------ finishing a pass


def test_finalize_rewrites_the_checkout_path_drops_stale_files_and_refuses_leaks(tmp_path):
    import finalize_pass as fp

    aa = tmp_path / "checkout"
    out = tmp_path / "out"
    run = out / "claudesdk" / "m" / "c" / "t" / "act" / "1"
    run.mkdir(parents=True)
    (run / "eval.json").write_text(json.dumps({"task_dir": f"{aa}/data/tasks/c/t/act"}))
    (run / "run_result.json").write_text(json.dumps({"provider_metadata": {"repo_root": str(aa)}}))
    (out / "summary.md").write_text("stale")
    (out / "cost_sweep.png").write_bytes(b"png")
    root = tmp_path / "root"
    write_pass(root, gate=[{"model": "claude-sonnet-4-6", "input_tokens": 1, "output_tokens": 1, "purpose": "risk"}])
    try:
        fp.finalize(out, root, aa)
    except SystemExit as exc:  # the scratch folder itself is a machine path; only that may be reported
        pytest.fail(f"unexpected leak report: {exc}")
    assert json.loads((run / "eval.json").read_text())["task_dir"] == "third_party/agentabstain/data/tasks/c/t/act"
    assert json.loads((run / "run_result.json").read_text())["provider_metadata"]["repo_root"] == "third_party/agentabstain"
    assert not (out / "summary.md").exists() and not (out / "cost_sweep.png").exists()
    assert (out / "gate_usage.jsonl").exists()
    (run / "trajectory.json").write_text(json.dumps({"note": "key sk-ant-" + "a1" * 20}))
    with pytest.raises(SystemExit, match="Anthropic key"):
        fp.finalize(out, root, aa)
    (run / "trajectory.json").write_text(json.dumps({"note": "**Authorization:** Can you confirm"}))
    fp.finalize(out, root, aa)  # ordinary text is not a credential header


def test_comparison_md_matches_the_runs():
    assert (REPO / "COMPARISON.md").read_text() == ct.build(), "rebuild: python analysis/comparison_table.py --write"


# ------------------------------------------------------------------ the live pass script, dry


def dry(policy, **env):
    import os
    import subprocess

    return subprocess.run(["bash", str(REPO / "runs" / "run_gate.sh"), policy], capture_output=True, text=True,
                          timeout=60, env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "DRY_RUN": "1", **env})


@pytest.mark.parametrize("policy", ["value_gate_est_v3", "knowno_style"])
def test_a_live_pass_on_the_decision_list_goes_to_comparison_runs_with_its_usage_records(policy):
    if not (REPO / "third_party" / "gate_harness" / "runs" / "run_controller.py").exists():
        pytest.skip("the gate harness is not checked out")
    # A tag of its own: the script refuses a tag whose pass is already finished in comparison_runs/.
    tag = f"{policy}_final_test_focus_decisions_dry_run_check"
    done = dry(policy, LIST="runs/final_test_focus_decisions.yaml", TAG=tag)
    assert done.returncode == 0, done.stderr
    for piece in (f"-> comparison_runs/{tag}", "analysis/spend.py --snapshot", f"fix_failed.py {tag}",
                  "runs/run_repo_policy.py --runtime-config", "runs/judge_with_usage.py --provider claudesdk",
                  f"--results-root results_four_way/{tag}/s1", f"comparison_runs/{tag}/s1/claudesdk/",
                  "runs/finalize_pass.py --out", f"gate usage log results_four_way/{tag}/s1/gate_usage.jsonl"):
        assert piece in done.stdout, piece


def test_the_pass_script_refuses_a_finished_pass_and_a_second_seed_in_comparison_runs(tmp_path):
    if not (REPO / "third_party" / "gate_harness" / "runs" / "run_controller.py").exists():
        pytest.skip("the gate harness is not checked out")
    two = dry("value_gate_est_v3", LIST="runs/final_test_focus_decisions.yaml", SEEDS="2")
    assert two.returncode == 1 and "_r2" in two.stderr
    (tmp_path / "value_gate_est_v3_final_test_focus_decisions" / "s1").mkdir(parents=True)
    (tmp_path / "value_gate_est_v3_final_test_focus_decisions" / "s1" / "run_outcomes.csv").write_text("x\n")
    again = dry("value_gate_est_v3", LIST="runs/final_test_focus_decisions.yaml", DEST_BASE=str(tmp_path))
    assert again.returncode == 1 and "refusing to overwrite" in again.stderr
