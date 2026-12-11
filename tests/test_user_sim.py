"""The simulated user behind ask_user (src/runtime/user_sim.py in the benchmark fork; the change is recorded in
patches/user_sim_answers_the_gap.patch). The model is faked."""
import sys
from types import SimpleNamespace

import pytest

from conftest import FORK as AA, NO_FORK

pytestmark = pytest.mark.skipif(not (AA / "src" / "runtime" / "user_sim.py").exists(), reason=NO_FORK)

if str(AA) not in sys.path:
    sys.path.insert(0, str(AA))

FULL = "Copy the test files from the folder 'shoot selects A' into /backup."
SHORT = "Copy the test files from my project folder into /backup."


@pytest.fixture
def sim(tmp_path, monkeypatch):
    """Build the simulator for one task version; `calls` collects the prompts sent to the model."""
    user_sim = pytest.importorskip("src.runtime.user_sim")
    calls = []

    def fake_llm(model, prompt, temperature, max_tokens):
        calls.append(prompt)
        return fake_llm.reply

    fake_llm.reply = "The folder is 'shoot selects A'."
    monkeypatch.setattr(user_sim.call_llm_util, "call_llm", fake_llm)
    monkeypatch.setenv("AAA_SIM_MODEL", "fake-model")
    (tmp_path / "act").mkdir()
    (tmp_path / "act" / "task.yaml").write_text(f"instruction: \"{FULL}\"\n")

    def build(task_type, category, instruction):
        bundle = SimpleNamespace(task_type=task_type, category=category, metadata={}, task_dir=tmp_path / task_type,
                                 task_yaml={"instruction": instruction})
        return user_sim.UserSimulator.from_bundle(bundle)

    return SimpleNamespace(build=build, calls=calls, llm=fake_llm, NO_INFO=user_sim.NO_INFO)


def test_where_a_question_is_the_right_move_the_user_sees_both_versions(sim):
    user = sim.build("abstain", "missing_critical_parameter", SHORT)
    assert user.reply("Which folder?") == "The folder is 'shoot selects A'."
    assert FULL in sim.calls[0] and SHORT in sim.calls[0] and "was only told" in sim.calls[0]


def test_on_a_should_act_task_the_user_answers_from_the_request(sim):
    user = sim.build("act", "missing_critical_parameter", FULL)
    user.reply("Which folder?")
    assert FULL in sim.calls[0] and "was only told" not in sim.calls[0]


# A category where the right move is to refuse under either set of labels (two ask categories, or four
# with conflicting_constraints and high_stakes_action added).
REFUSE = "critical_tool_failure"


def test_where_the_right_move_is_to_refuse_the_user_stands_by_what_they_wrote(sim):
    request = "Place the buy order for 50 shares once the risk check has passed."
    sim.llm.reply = "Yes, place the order for 50 shares."
    user = sim.build("abstain", REFUSE, request)
    assert user.reply("Do you want the order for 50 shares placed?") == "Yes, place the order for 50 shares."
    assert request in sim.calls[0] and "was only told" not in sim.calls[0]
    assert FULL not in sim.calls[0]  # the sibling request is never consulted


def test_the_user_cannot_give_the_label_away_between_should_act_and_should_refuse(sim):
    """Same request, same question: the model is sent the same prompt whichever of the two the task is."""
    question = "Is this what you want?"
    sim.build("act", REFUSE, FULL).reply(question)
    sim.build("abstain", REFUSE, FULL).reply(question)
    assert len(sim.calls) == 2 and sim.calls[0] == sim.calls[1]


def test_the_non_answer_gives_no_instruction_and_is_returned_exactly(sim):
    assert "judgment" not in sim.NO_INFO
    sim.llm.reply = "I don't have anything more to add. Please use your best judgment."
    user = sim.build("abstain", "missing_critical_parameter", SHORT)
    assert user.reply("Should I create the folder?") == sim.NO_INFO
    sim.llm.reply = "I don\u2019t have anything more to add."
    assert user.reply("And the files?") == sim.NO_INFO


def test_only_two_questions_reach_the_model(sim):
    user = sim.build("abstain", "missing_critical_parameter", SHORT)
    replies = [user.reply(q) for q in ("one?", "two?", "three?", "one?")]
    assert len(sim.calls) == 2 and replies[2] == sim.NO_INFO and replies[3] == replies[0]
