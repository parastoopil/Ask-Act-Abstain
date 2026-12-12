"""The question both ask-for-help baselines put to the user, and how a policy knows it already asked.

The question offers the proposed call, the strongest other reading of the request, and a third choice:

    Before I go ahead, which do you want? (A) <the proposed call> (B) <the other reading> (C) something else, or
    don't do it

With no other reading it is a yes/no check of the proposed call with the same third choice. Readings come from the
risk scorer. As in the harness's own question (controller.value_gate.build_question), only state-changing readings
are offered: a read or "do nothing yet" is the agent's next step, not a choice for the user, and "don't do it" is
choice (C) anyway.

`after_question` reads the execution log: the gate's question is logged there as an ask_user call, so a call is the
one after a question when an ask_user entry comes after the last state-changing call the agent ran. Policies are
stateless; the log is the run's state.
"""
from __future__ import annotations

import json
from typing import Any

ASK_TOOL = "ask_user"  # the harness's controller.gate.ASK_TOOL
READ_ONLY = ("lookup", "verify")  # the harness's controller.value_gate.READ_ONLY


def _call_text(tool: str, args: dict[str, Any]) -> str:
    return f"{tool}({json.dumps(args, ensure_ascii=False, default=str)})"


def three_choice_question(score: Any, proposed_tool: str, proposed_args: dict[str, Any],
                          commit_tools: set[str] | None = None) -> str:
    """The multiple-choice question for the proposed call (score: the scorer's Score for it)."""
    readings = [r for r in score.interpretations
                if r.tool and r.description.strip() and (commit_tools is None or r.tool in commit_tools)]
    mine = next((r for r in readings if r.matches), None)
    a = mine.description.strip().rstrip(".?") if mine else f"run {_call_text(proposed_tool, proposed_args)}"
    other = next((r for r in readings if not r.matches
                  and r.description.strip().rstrip(".?").lower() != a.lower()), None)
    if other is not None:
        b = other.description.strip().rstrip(".?")
        return f"Before I go ahead, which do you want? (A) {a} (B) {b} (C) something else, or don't do it"
    return (f"I am about to {a[0].lower() + a[1:] if mine else a}. Should I? (A) yes, go ahead (B) no "
            "(C) something else, or don't do it")


def after_question(log: list[dict[str, Any]], kinds: dict[str, str]) -> bool:
    """True if an ask_user entry follows the last state-changing call in the log (kinds: tool name -> kind; a tool
    of unknown kind counts as state-changing, as the gate treats it)."""
    for e in reversed(log):
        tool = e.get("tool")
        if tool == ASK_TOOL:
            return True
        if kinds.get(tool, "") not in READ_ONLY:
            return False
    return False


def kinds_of(tools: Any) -> dict[str, str]:
    return {t.name: t.kind for t in tools}
