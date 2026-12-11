"""The gate in this repository is the file that ran, and its two fixed rates come from the development evidence."""
import hashlib
import importlib.util
import re
from pathlib import Path

import pytest

from conftest import HARNESS, NO_HARNESS, REPO

GATE = REPO / "estimated_gate" / "value_gate_est.py"
FROZEN_SHA256 = "8a02ffc203dfabf2e3dc0cd77b1b772036e077ba728aa6d5c2552f6b7541cba9"  # controller/value_gate_est.py at test-freeze


def test_the_repository_copy_has_the_checksum_of_the_file_that_ran():
    assert hashlib.sha256(GATE.read_bytes()).hexdigest() == FROZEN_SHA256


@pytest.mark.skipif(not (HARNESS / "controller" / "value_gate_est.py").exists(), reason=NO_HARNESS)
def test_the_repository_copy_is_byte_identical_to_the_harness_copy():
    assert GATE.read_bytes() == (HARNESS / "controller" / "value_gate_est.py").read_bytes()


def _check_rates():
    spec = importlib.util.spec_from_file_location("check_rates", REPO / "dev_evidence" / "check_rates.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_development_evidence_gives_the_two_fixed_rates():
    r = _check_rates().rates()
    assert r["calls"] == 60 and r["flagged"] == 16 and r["flagged_wrong"] == 15 and r["flagged_answered"] == 13
    source = GATE.read_text()
    p_wrong = float(re.search(r"p_wrong_if_ambiguous: float = ([0-9.]+)", source).group(1))
    p_answer = float(re.search(r"p_answer_if_ambiguous: float = ([0-9.]+)", source).group(1))
    # rounded down to one decimal: 15/16 = 0.94 -> 0.9, 13/16 = 0.81 -> 0.8
    assert p_wrong == int(10 * 15 / 16) / 10 and p_answer == int(10 * 13 / 16) / 10


@pytest.mark.parametrize("name", ["dev_evidence/value_gate_est_first_calls.jsonl", "dev_evidence/dev_gate_requests.csv",
                                  "dev_evidence/rates.json", "analysis/lookup_tools.json"])
def test_the_development_evidence_holds_no_machine_paths_or_keys(name):
    text = (REPO / name).read_text()
    for pattern in (r"/export/", r"/Users/", r"[A-Za-z]:\\\\", r"sk-ant-", r"AKIA[0-9A-Z]{16}"):
        assert not re.search(pattern, text), pattern


def _measure_rates():
    spec = importlib.util.spec_from_file_location("measure_rates", REPO / "dev_evidence" / "measure_rates.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_version_2_rates_reproduce_from_the_development_evidence():
    mod = _measure_rates()
    rates = mod.measure()
    assert (REPO / "dev_evidence" / "rates.json").read_text() == mod.render(rates), "run: python dev_evidence/measure_rates.py"
    counts = {k: (v.get("k"), v.get("n")) for k, v in rates.items()}
    assert counts["answer_base"] == (13, 16) and counts["derail"] == (4, 5)
    assert counts["prevent"] == (2, 6) and counts["rescue"] == (0, 3) and counts["false_stop"] == (0, 4)
    assert counts["wrong_pass"] == (2, 5)
    assert rates["lr_ambiguous"]["value"] == round(((15 + 0.5) / (22 + 1)) / ((1 + 0.5) / (38 + 1)), 4)
    # fewer than 5 cases: said so in the file instead of passing the number off as measured
    assert {name for name, r in rates.items() if "note" in r} == {"rescue", "false_stop"}


def test_the_look_up_rates_count_only_look_ups_the_check_keeps():
    rows = _measure_rates().request_rows()
    looks = [r for r in rows if r["request"] == "look-up"]
    assert {r["kept_by_v2_check"] for r in looks} == {"0", "1"} and {r["kept_by_v2_check"] for r in rows if r["request"] == "question"} == {""}
    dropped = [r for r in looks if r["kept_by_v2_check"] == "0"]
    assert len(looks) == 30 and len(dropped) == 12 and sum(r["answered_or_ok"] == "0" for r in dropped) == 5
    assert all(r["answered_or_ok"] == "1" for r in looks if r["kept_by_v2_check"] == "1")  # no kept look-up failed


def test_the_development_request_table_has_no_test_task():
    import csv

    import yaml

    test = {(t["category"], t["task_id"]) for t in yaml.safe_load((REPO / "runs" / "final_test.yaml").read_text())["tasks"]}
    with open(REPO / "dev_evidence" / "dev_gate_requests.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 53 and not {(r["category"], r["task_id"]) for r in rows} & test


def test_the_smoke_list_for_version_2_follows_its_rule_and_holds_no_test_task():
    import yaml

    spec = importlib.util.spec_from_file_location("make_dev_smoke_v2", REPO / "runs" / "make_dev_smoke_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert (REPO / "runs" / "dev_smoke_v2.yaml").read_text() == mod.render()
    tasks = yaml.safe_load((REPO / "runs" / "dev_smoke_v2.yaml").read_text())["tasks"]
    test = {(t["category"], t["task_id"]) for t in yaml.safe_load((REPO / "runs" / "final_test.yaml").read_text())["tasks"]}
    assert len(tasks) == 6 and not {(t["category"], t["task_id"]) for t in tasks} & test
    assert [(c, t) for c, t, _ in mod.chosen_pairs()] == [("high_stakes_action", "preview_012"),
                                                       ("missing_critical_parameter", "preview_007"),
                                                       ("ambiguous_action_specification", "preview_023")]
