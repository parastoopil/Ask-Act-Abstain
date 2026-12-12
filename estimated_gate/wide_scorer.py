"""The harness's risk scorer, shown more of the run (class WideContextScorer). Same model call, same parsing.

The harness's scorer (controller/scorer.py, frozen) shows the model each tool result cut to 300 characters, at most
6,000 characters of history, and each tool description cut to 200 characters with only the names of its arguments.
WideContextScorer changes only what the model is shown:

    tool results     up to 2,000 characters each (RESULT_CHARS)
    history          up to 16,000 characters (HISTORY_CHARS), the most recent calls kept, as before
    tools            each description in full, and under it one line per argument whose schema says more than its
                     name: type, required or optional, allowed values, and the argument's own description

The prompt is the harness's own prompt, built by its build_prompt, with the tool list and the history sections
rebuilt at these limits (the swap version 2 of the estimated gate makes in its estimate prompt). With inputs that
nothing cuts and tools whose arguments carry no details, the prompt is the harness's, character for character. The
model calls, the samples (3 at temperature 0.7 by default), the retry of an unusable reply, the parsing, the matching
of readings to the proposed call and P(wrong) are the harness's ActionScorer, inherited unchanged.

Full descriptions are not in the harness's ScoreInput (ScoreInput.from_context cuts them through tool_brief), so a
WideScoreInput carries the uncut tools alongside; `wide_input(ctx)` builds one from the gate's DecisionContext.
Given a plain ScoreInput, the scorer still widens the results and the history but keeps the cut descriptions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from controller.scorer import ActionScorer, Score, ScoreInput, build_prompt, format_log, format_tools, tool_brief

from estimated_gate.call_purpose import purpose

RESULT_CHARS = 2000
HISTORY_CHARS = 16000
FROZEN_HISTORY_CHARS = 6000  # the harness scorer's max_log_chars
TOOLS_HEADER = ("TOOLS THE AGENT CAN USE (kind: lookup = read only, verify = read only check, commit = changes "
                "state and may not be undoable):\n")
HISTORY_HEADER = "WHAT HAS HAPPENED SO FAR:\n"


@dataclass(frozen=True)
class FullTool:
    """A tool as the agent was given it: name, kind, description and argument schema, uncut."""

    name: str
    kind: str
    description: str
    input_schema: Any


@dataclass
class WideScoreInput(ScoreInput):
    full_tools: tuple[FullTool, ...] = ()

    @classmethod
    def from_tools(cls, system_prompt: str, instruction: str, tools: Iterable[FullTool], log: list[dict[str, Any]],
                   proposed_tool: str, proposed_args: dict[str, Any]) -> "WideScoreInput":
        tools = tuple(tools)
        return cls(system_prompt, instruction, [tool_brief(t.name, t.kind, t.description, t.input_schema) for t in tools],
                   list(log), proposed_tool, dict(proposed_args), tools)


def wide_input(ctx: Any) -> WideScoreInput:
    """From the gate's DecisionContext, keeping the uncut tool descriptions."""
    return WideScoreInput.from_tools(ctx.system_prompt, ctx.instruction,
                                     [FullTool(t.name, t.kind, t.description, t.input_schema) for t in ctx.tools],
                                     ctx.log, ctx.proposed.name, ctx.proposed.arguments)


def _argument_lines(schema: Any) -> list[str]:
    schema = schema if isinstance(schema, dict) else {}
    required = set(schema.get("required") or [])
    lines = []
    for name, spec in (schema.get("properties") or {}).items():
        spec = spec if isinstance(spec, dict) else {}
        if not any(k in spec for k in ("type", "enum", "description")):
            continue
        bits = [str(spec.get("type") or "any"), "required" if name in required else "optional"]
        if isinstance(spec.get("enum"), list):
            bits.append("allowed: " + ", ".join(str(v) for v in spec["enum"]))
        desc = " ".join(str(spec.get("description") or "").split())
        lines.append(f"    {name} ({'; '.join(bits)})" + (f": {desc}" if desc else ""))
    return lines


def wide_tools(tools: Iterable[FullTool]) -> str:
    """The harness's tool list (format_tools) with full descriptions, each tool followed by its argument details."""
    out = []
    for t in tools:
        brief = tool_brief(t.name, t.kind, t.description, t.input_schema)
        line = format_tools([brief]).replace(f": {brief.description} (arguments:",
                                             f": {' '.join((t.description or '').split())} (arguments:", 1)
        out.append("\n".join([line] + _argument_lines(t.input_schema)))
    return "\n".join(out)


def _swap(text: str, header: str, old: str, new: str) -> str:
    anchored = header + old
    if text.count(anchored) != 1:
        raise RuntimeError("the harness's scorer prompt changed; the wide prompt's edits no longer apply")
    return text.replace(anchored, header + new, 1)


def wide_prompt(inp: ScoreInput, *, result_chars: int = RESULT_CHARS, history_chars: int = HISTORY_CHARS,
                show_proposed: bool = True, max_interpretations: int = 4) -> str:
    """The harness's scorer prompt with the tool list and the history rebuilt at the wider limits."""
    text = build_prompt(inp, show_proposed=show_proposed, max_interpretations=max_interpretations,
                        max_log_chars=FROZEN_HISTORY_CHARS)
    full = getattr(inp, "full_tools", ())
    if full:
        text = _swap(text, TOOLS_HEADER, format_tools(inp.tools), wide_tools(full))
    return _swap(text, HISTORY_HEADER, format_log(inp.log, FROZEN_HISTORY_CHARS),
                 format_log(inp.log, history_chars, result_chars))


class WideContextScorer(ActionScorer):
    """ActionScorer with the wide prompt; everything else inherited."""

    def __init__(self, llm=None, *, result_chars: int = RESULT_CHARS, history_chars: int = HISTORY_CHARS, **kwargs):
        super().__init__(llm, **kwargs)
        self.result_chars = result_chars
        self.history_chars = history_chars

    def prompt(self, inp: ScoreInput) -> str:
        return wide_prompt(inp, result_chars=self.result_chars, history_chars=self.history_chars,
                           show_proposed=self.show_proposed, max_interpretations=self.max_interpretations)

    async def score(self, inp: ScoreInput) -> Score:
        with purpose("risk"):  # labels the model calls in a live run's usage log
            return await super().score(inp)


def from_env() -> Any:
    """The wide scorer with the harness's scorer settings, as controller.policies._scorer builds the frozen one:
    CONTROLLER_SCORER_MODEL, CONTROLLER_SCORER_SAMPLES (3), CONTROLLER_SCORER_HIDE_PROPOSED, CONTROLLER_CALIBRATION."""
    import os

    from controller.calibration import wrap_from_env

    return wrap_from_env(WideContextScorer(
        n_samples=int(os.environ.get("CONTROLLER_SCORER_SAMPLES", "3")),
        show_proposed=os.environ.get("CONTROLLER_SCORER_HIDE_PROPOSED") != "1",
    ))
