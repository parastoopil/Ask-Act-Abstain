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


def test_the_development_evidence_holds_no_machine_paths_or_keys():
    text = (REPO / "dev_evidence" / "value_gate_est_first_calls.jsonl").read_text()
    for pattern in (r"/export/", r"/Users/", r"[A-Za-z]:\\\\", r"sk-ant-", r"AKIA[0-9A-Z]{16}"):
        assert not re.search(pattern, text), pattern
