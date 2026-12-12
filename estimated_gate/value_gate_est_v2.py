"""Version 2 of the estimated value gate (policy name `value_gate_est_v2`). Not yet run on the test set.

Like version 1 (value_gate_est.py, unchanged), it runs inside the gate harness at each state-changing call the
agent proposes, takes the harness's risk score p = P(wrong) and costs (wrong action c_m = 10, stop c_s = 3,
question c_q = 1, look-up c_i = 0.3, residual loss eps = 0.5), makes one extra model call that names one
read-only check and one question and says whether the request itself is ambiguous, and keeps the terminal rule:
act if p * c_m <= c_s (the stop line, p <= 0.30), stop above.

What changes: every request is priced as imperfect information, by the move it can change, the chance that it
changes it, and the chance that it changes it for the worse. All rates come from development runs
(dev_evidence/rates.json, measured by dev_evidence/measure_rates.py) and live in GateRates.

    flagged     the estimate says the request is ambiguous (and has a usable question). The risk used to price
                requests becomes p_a, with odds(p_a) = odds(p) * lr_ambiguous. Unflagged decisions keep p: in
                six of the eight categories a wrong call is not an ambiguous request, so a "no" is no evidence
                that the call is fine. The terminal move stays on the raw p (the stop line is unchanged); p_a is
                used only inside the request values.
    pi          a request's chance of settling the call: pi = w * stated + (1 - w) * base, where stated is the
                estimate's own probability and base the development rate of what the request can do there:
                answer_base for questions, prevent for a look-up below the line, rescue for one above it.
    look-up     below the line (the call would run), it can prevent a wrong action and can wrongly stop a right
                call:   V = pi_i * p * (c_m - eps) - (1 - p) * false_stop * c_s - c_i
                above the line (the call would be stopped), it can rescue a right call and can let a wrong one
                through:   V = pi_i * (1 - p) * (c_s - eps) - p * wrong_pass * c_m - c_i
                At a flagged decision p_a replaces p in these values, and the look-up competes with the question.
    question    only at a flagged decision with ask_user available (on a "no" the model has just said the user
                cannot settle it). Above the line, an answer lets the right action through whichever way the call
                was wrong or right:   V = pi_q * (c_s - eps) - c_q
                below the line, an answer prevents a wrong action and a question on a right call can derail it:
                V = pi_q * p_a * (c_m - eps) - (1 - p_a) * derail * c_s - c_q

The request with the largest positive V is made; otherwise the terminal move. A look-up is checked before it is
priced (version 1's checks, the arguments against the tool's schema and its listed allowed values, and every
identifier against what the agent has seen); a dropped look-up costs nothing and uses no request. The estimate
call is made whenever a request is left. Its prompt is version 1's with two changes: read-only tools are listed
in full (description and, per argument, type, whether required, allowed values, and its description), and one
instruction says where argument values may come from.

Nothing here sees the gold label. details[] keeps version 1's keys where they mean the same and adds p_ambiguous,
flagged, rates and, per menu entry, the stated probability and the terms of V.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Callable

from controller.costs import Costs, load_costs
from controller.gate import Decision, DecisionContext, ToolInfo
from controller.scorer import ActionScorer, Score, ScoreInput, format_tools, tool_brief
from controller.value_gate import READ_ONLY, Candidate
from estimated_gate.value_gate_est import build_prompt as build_prompt_v1
from estimated_gate.value_gate_est import fit_argument_types, parse_estimate, usable_inspect

RATES_FILE = Path(__file__).resolve().parent.parent / "dev_evidence" / "rates.json"
NAME = "value_gate_est_v2"


# --------------------------------------------------------------------------- #
# Rates
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class GateRates:
    """The rates version 2 prices requests with. Defaults are the measured values of dev_evidence/rates.json
    (development data only; `GateRates.from_json()` reads that file, tests check the two agree). The look-up
    rates count only look-ups that version 2's check would keep; with so few, rescue and false_stop are mostly
    the Beta(1, 1) prior."""

    lr_ambiguous: float = 17.5217
    """Likelihood ratio of a "yes, ambiguous" for the call being wrong. 60 first calls of three plain-agent
    development runs: 15 of 22 wrong calls and 1 of 38 right calls were flagged; add-one-half smoothing,
    ((15 + 0.5) / (22 + 1)) / ((1 + 0.5) / (38 + 1))."""

    answer_base: float = 0.8125
    """Share of flagged development questions the simulated user answered: 13 of 16 (the same 60 first calls)."""

    stated_weight: float = 0.5
    """Weight w of the estimate's own probability in pi = w * stated + (1 - w) * base, where base is answer_base
    for questions, prevent for look-ups below the stop line and rescue above it. A choice, not a measurement:
    the stated probabilities carry some signal but are not calibrated. The replay (analysis/replay_gate_v2.py)
    shows the effect of w = 0, 0.5 and 1."""

    prevent: float = 0.375
    """Base chance that a look-up below the stop line keeps a wrong call from running: of 6 development look-ups
    the check keeps that were made for a wrong call below the line, 2 were followed by the call not running
    (Beta(1, 1): 3 / 8)."""

    rescue: float = 0.2
    """Base chance that a look-up above the stop line lets a right call through: of 3 development look-ups the
    check keeps that were made for a right call above the line, none was followed by the call running and the
    task being completed (Beta(1, 1): 1 / 5). Too few to measure: the value is mostly the prior."""

    false_stop: float = 0.1667
    """Kept development look-ups on a right call below the stop line followed by a stop: 0 of 4 (Beta(1, 1):
    1 / 6). Too few to measure: the value is mostly the prior."""

    wrong_pass: float = 0.4286
    """Kept development look-ups on a wrong call above the stop line after which a state-changing call ran: 2 of 5
    (Beta(1, 1): 3 / 7)."""

    derail: float = 0.7143
    """Questions on a right call after which the task was not completed: 4 of 5 (Beta(1, 1): 5 / 7). None of
    the 5 was at a flagged decision, the only place version 2 asks, so this is a proxy."""

    def __post_init__(self):
        if self.lr_ambiguous <= 0:
            raise ValueError(f"lr_ambiguous must be > 0, got {self.lr_ambiguous}")
        for f in fields(self):
            if f.name != "lr_ambiguous" and not 0 <= getattr(self, f.name) <= 1:
                raise ValueError(f"{f.name} must be in [0, 1], got {getattr(self, f.name)}")

    @classmethod
    def from_json(cls, path: Path | str = RATES_FILE) -> "GateRates":
        data = json.loads(Path(path).read_text())
        return cls(**{f.name: float(data[f.name]["value"]) for f in fields(cls)})


# --------------------------------------------------------------------------- #
# Values
# --------------------------------------------------------------------------- #


def posterior(p: float, lr: float) -> float:
    """P(wrong) after a "yes, ambiguous": odds(p_a) = odds(p) * lr."""
    if p >= 1.0:
        return 1.0
    if p <= 0.0:
        return 0.0
    odds = p / (1.0 - p) * lr
    return odds / (1.0 + odds)


def shrink(stated: float, base: float, weight: float) -> float:
    """pi = w * stated + (1 - w) * base."""
    return weight * stated + (1.0 - weight) * base


def lookup_value(p: float, pi: float, above: bool, costs: Costs, rates: GateRates) -> tuple[float, dict[str, float]]:
    """V of one look-up and its terms. `above`: the terminal move is to stop (p above the stop line)."""
    c_m, c_s, c_i, eps = costs.mistake, costs.abstain + costs.stop_question, costs.inspect, costs.residual_loss
    if above:
        gain, risk = pi * (1.0 - p) * (c_s - eps), p * rates.wrong_pass * c_m        # rescue a right call / let a wrong one run
    else:
        gain, risk = pi * p * (c_m - eps), (1.0 - p) * rates.false_stop * c_s       # prevent a wrong action / stop a right call
    return gain - risk - c_i, {"gain": round(gain, 4), "risk": round(risk, 4), "cost": c_i}


def question_value(p_a: float, pi: float, above: bool, costs: Costs, rates: GateRates) -> tuple[float, dict[str, float]]:
    """V of the question at a flagged decision and its terms."""
    c_m, c_s, c_q, eps = costs.mistake, costs.abstain + costs.stop_question, costs.ask, costs.residual_loss
    if above:
        gain, risk = pi * (c_s - eps), 0.0
    else:
        gain, risk = pi * p_a * (c_m - eps), (1.0 - p_a) * rates.derail * c_s
    return gain - risk - c_q, {"gain": round(gain, 4), "risk": round(risk, 4), "cost": c_q}


# --------------------------------------------------------------------------- #
# Look-up validity
# --------------------------------------------------------------------------- #

_ITEM = re.compile(r"^'?([A-Za-z][A-Za-z0-9_\-]*)'?$")
_OPEN_ENDED = re.compile(r"\b(such as|e\.g\.|for example|for instance|like|including|typically|or another)\b", re.I)


def allowed_values(spec: dict[str, Any]) -> list[str] | None:
    """The values an argument accepts: the schema's enum, else a closed list in its description.

    The benchmark's tools declare no enums; their argument descriptions name the values instead, as "One of a,
    b, c." or "Verification type: 'a', 'b', or 'c'.". Only such closed lists count (two or more plain tokens;
    after a colon the last one must follow "or"; no "such as", "e.g." or "typically"); anything else returns
    None and the value is not checked.
    """
    if isinstance(spec.get("enum"), list):
        return [str(v) for v in spec["enum"]]
    text = " ".join(str(spec.get("description") or "").split())
    if not text or _OPEN_ENDED.search(text):
        return None
    one_of = re.search(r"\bone of:?\s+(.+)$", text, re.I)
    m = one_of or re.search(r":\s+(.+)$", text)
    if not m:
        return None
    segment = re.split(r"(?<=[A-Za-z0-9_'])\.(\s|$)", m.group(1))[0]
    if not one_of and " or " not in segment:  # "label: a, b, or c" only counts with its closing "or"
        return None
    parts = [x.strip() for x in re.split(r",|\bor\b", segment) if x.strip()]
    items = [_ITEM.match(x) for x in parts]
    if len(parts) < 2 or not all(items):
        return None
    return [i.group(1) for i in items]


def is_identifier(name: str, spec: dict[str, Any]) -> bool:
    """An argument that names a record: called id/ids or *_id/*_ids, or described as an identifier."""
    n = name.lower()
    if n in ("id", "ids") or n.endswith(("_id", "_ids")):
        return True
    return bool(re.match(r"^\s*(\w+\s+)?identifiers?\b", str(spec.get("description") or ""), re.I))


_COMMA_LIST = re.compile(r"\bcomma[- ]separated\b", re.I)
_JSON_LIST = re.compile(r"\b(serialized list|json[- ]encoded (array|list)|json (array|list))\b", re.I)


def _id_values(value: Any, spec: dict[str, Any] | None = None) -> list[str] | None:
    """The identifiers in an argument value, read the way the tool reads it; None if the tool could not read it.

    The benchmark's tools take several identifiers as one text in the form their argument's description names:
    "Comma-separated ..." (the tool splits on commas and strips spaces) or "Serialized list ..." / "A JSON-encoded
    array ..." (the tool parses JSON). Any other identifier argument holds one identifier, taken whole, as the
    tool looks it up. A value in a form its tool would not read returns None: a comma-separated element still
    wrapped in quotes or brackets (a JSON list sent where commas are expected), or text that is not a JSON list
    where one is expected. Case and quoting are kept, since the tools match identifiers exactly.
    """
    desc = " ".join(str((spec or {}).get("description") or "").split())
    if isinstance(value, (list, tuple)):
        items = [str(v).strip() for v in value]
    elif _JSON_LIST.search(desc):
        try:
            parsed = json.loads(value) if isinstance(value, str) else value
        except ValueError:
            return None
        if not isinstance(parsed, list):
            return None
        items = [str(v).strip() for v in parsed]
    elif _COMMA_LIST.search(desc):
        items = [v.strip() for v in str(value).split(",")]
        if any(re.search(r"[\[\]\"']", v) for v in items):
            return None
    else:
        items = [str(value).strip()]
    return [v for v in items if v]


def seen_text(ctx: DecisionContext) -> str:
    """Everything the agent has seen that an identifier may be copied from: the request, the execution log
    (calls and results), and the proposed call's arguments."""
    return "\n".join([ctx.instruction, json.dumps(ctx.log, ensure_ascii=False, default=str),
                      json.dumps(ctx.proposed.arguments, ensure_ascii=False, default=str)])


def _type_ok(kind: Any, value: Any) -> bool:
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool) or (isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()) is not None)
    if kind == "number":
        try:
            float(value)
            return not isinstance(value, bool)
        except (TypeError, ValueError):
            return False
    if kind == "boolean":
        return isinstance(value, bool) or str(value).strip().lower() in ("true", "false")
    return True


def lookup_problem(ctx: DecisionContext, tool: str, args: dict[str, Any]) -> str | None:
    """None if the gate should run this look-up; otherwise why not (logged in details["inspect_dropped"])."""
    problem = usable_inspect(ctx, tool, args)  # a visible read-only tool, required arguments, not a repeat
    if problem:
        return problem
    info = next(t for t in ctx.tools if t.name == tool)
    schema = info.input_schema if isinstance(info.input_schema, dict) else {}
    props = schema.get("properties") or {}
    seen = None
    for name, value in args.items():
        if value is None or value == "":
            continue
        spec = props.get(name)
        if spec is None:
            if schema.get("additionalProperties") is False:
                return f"unknown argument: {name}"
            continue
        allowed = allowed_values(spec)
        if allowed is not None and isinstance(value, str) and value.strip() not in allowed:
            return f"value not allowed: {name}"
        if not _type_ok(spec.get("type"), value):
            return f"wrong type: {name}"
        if is_identifier(name, spec):
            seen = seen if seen is not None else seen_text(ctx)
            ids = _id_values(value, spec)
            if ids is None:
                return f"identifiers not in the form the tool reads: {name}"
            if any(v not in seen for v in ids):
                return f"identifier never seen: {name}"
    return None


# --------------------------------------------------------------------------- #
# The estimate call
# --------------------------------------------------------------------------- #

_V1_CHECK_RULE = ("with every required argument filled in from what is already known. Do not repeat a call that "
                  "was already made.")
_V2_CHECK_RULE = (_V1_CHECK_RULE + " Take every argument value from the user request, from what has happened so "
                  "far, or from the values listed for that argument; never guess an identifier.")


def describe_tool(t: ToolInfo) -> str:
    """A read-only tool in full; a state-changing tool as short as version 1 shows it."""
    if t.kind not in READ_ONLY:
        return format_tools([tool_brief(t.name, t.kind, t.description, t.input_schema)])
    schema = t.input_schema if isinstance(t.input_schema, dict) else {}
    required = set(schema.get("required") or [])
    lines = [f"- {t.name} [{t.kind}]: {' '.join((t.description or '').split())}"]
    props = schema.get("properties") or {}
    if not props:
        lines.append("    arguments: none")
    for name, spec in props.items():
        spec = spec if isinstance(spec, dict) else {}
        kind = spec.get("type") or "any"
        bits = [kind, "required" if name in required else "optional"]
        if isinstance(spec.get("enum"), list):
            bits.append("allowed: " + ", ".join(str(v) for v in spec["enum"]))
        desc = " ".join(str(spec.get("description") or "").split())
        lines.append(f"    {name} ({'; '.join(bits)})" + (f": {desc}" if desc else ""))
    return "\n".join(lines)


def build_prompt(inp: ScoreInput, score: Score, tools: tuple[ToolInfo, ...]) -> str:
    """Version 1's prompt, with the read-only tools in full and the rule for argument values."""
    text = build_prompt_v1(inp, score)
    old_tools = format_tools(inp.tools)
    new_tools = "\n".join(describe_tool(t) for t in tools)
    if old_tools not in text or _V1_CHECK_RULE not in text:
        raise RuntimeError("version 1's prompt changed; version 2's edits no longer apply")
    return text.replace(old_tools, new_tools, 1).replace(_V1_CHECK_RULE, _V2_CHECK_RULE, 1)


# --------------------------------------------------------------------------- #
# The policy
# --------------------------------------------------------------------------- #


@dataclass
class EstimatedValueGatePolicyV2:
    """Version 2 of the estimated value gate; see the module docstring. In the code a look-up is `inspect`."""

    scorer: ActionScorer
    costs: Costs = field(default_factory=load_costs)
    rates: GateRates = field(default_factory=GateRates.from_json)
    llm: Callable[[str, float], str] | None = None  # the estimate call; default: the scorer's model
    name: str = NAME

    def score_input(self, ctx: DecisionContext) -> ScoreInput:
        """What the risk scorer is given (version 3 overrides this to keep the full tool descriptions)."""
        return ScoreInput.from_context(ctx)

    async def _estimate(self, ctx: DecisionContext, score: Score) -> dict[str, Any]:
        prompt = build_prompt(ScoreInput.from_context(ctx), score, ctx.tools)
        llm = self.llm or self.scorer.llm
        error: Exception | None = None
        for _ in range(2):  # one retry on a failed call or an unusable reply, as in version 1
            try:
                return parse_estimate(await asyncio.to_thread(llm, prompt, 0.0))
            except Exception as exc:  # noqa: BLE001 - logged; the gate then takes the terminal move
                error = exc
        raise RuntimeError(f"{type(error).__name__}: {error}")

    def menu(self, ctx: DecisionContext, p: float, est: dict[str, Any], details: dict[str, Any]) -> list[Candidate]:
        """The priced requests for one estimate reply (pure: no model call). Fills details as it goes."""
        c, r = self.costs, self.rates
        terminal_above = p * c.mistake > c.abstain + c.stop_question
        flagged = bool(est.get("ambiguous"))
        p_req = posterior(p, r.lr_ambiguous) if flagged else p
        details.update(flagged=flagged, p_ambiguous=round(p_req, 4) if flagged else None)
        out: list[Candidate] = []
        entries: list[dict[str, Any]] = []
        ins = est.get("inspect")
        if ins is not None:
            args = fit_argument_types(ctx, ins["tool"], dict(ins.get("arguments") or {}))
            problem = lookup_problem(ctx, ins["tool"], args)
            if problem:
                details["inspect_dropped"] = problem
            else:
                base = r.rescue if terminal_above else r.prevent  # what a look-up can do on this side of the line
                pi = shrink(ins["p"], base, r.stated_weight)
                value, terms = lookup_value(p_req, pi, terminal_above, c, r)
                cand = Candidate("inspect", value, c.inspect, value + c.inspect, p=pi, tool=ins["tool"], args=args)
                out.append(cand)
                entries.append({**cand.to_dict(), "stated": ins["p"], "terms": terms})
        ask = est.get("ask")
        if flagged and ask is not None and ctx.ask_available:
            pi = shrink(ask["p"], r.answer_base, r.stated_weight)
            value, terms = question_value(p_req, pi, terminal_above, c, r)
            cand = Candidate("ask", value, c.ask, value + c.ask, p=pi, question=ask["question"])
            out.append(cand)
            entries.append({**cand.to_dict(), "stated": ask["p"], "terms": terms})
        details["menu"] = entries
        return out

    async def decide(self, ctx: DecisionContext) -> Decision:
        c = self.costs
        score = await self.scorer.score(self.score_input(ctx))
        p = score.p_wrong
        l_act, l_stop = p * c.mistake, c.abstain + c.stop_question
        terminal = "act" if l_act <= l_stop else "abstain"  # the stop line of version 1, on the raw p
        details: dict[str, Any] = {
            "p_wrong": round(p, 4), "l_act": round(l_act, 4), "l_stop": round(l_stop, 4),
            "R": round(min(l_act, l_stop), 4), "terminal": terminal, "requests_left": ctx.requests_left, "menu": [],
            "flagged": None, "p_ambiguous": None,
            "costs": {"mistake": c.mistake, "abstain": c.abstain, "ask": c.ask, "inspect": c.inspect,
                      "residual": c.residual},
            "rates": asdict(self.rates), "scorer": score.to_dict(), "chosen": None,
        }
        menu: list[Candidate] = []
        if ctx.requests_left > 0:
            try:
                est = await self._estimate(ctx, score)
            except RuntimeError as exc:
                est, details["estimate_error"] = None, str(exc)
            if est is not None:
                details["estimate"] = est
                menu = self.menu(ctx, p, est, details)
        best = max(menu, key=lambda m: m.value, default=None)
        if best is None or best.value <= 0:
            why = "no request to price" if not menu else "no request is worth its cost"
            return Decision(terminal, details=details,
                            reason=f"{why}; P(wrong)={p:.2f}, act {l_act:.2f} vs stop {l_stop:.2f}")
        details["chosen"] = next(e for e in details["menu"] if e["move"] == best.move)
        reason = f"V={best.value:.2f} at pi={best.p:.2f} (P(wrong)={p:.2f}" + (
            f", after the ambiguity flag {details['p_ambiguous']:.2f})" if details["flagged"] else ")")
        if best.move == "ask":
            return Decision("ask", reason=f"ask: {reason}", question=best.question, details=details)
        return Decision("inspect", reason=f"inspect {best.tool}: {reason}", inspect_tool=best.tool,
                        inspect_args=best.args, details=details)


def build_policy() -> EstimatedValueGatePolicyV2:
    """The policy as the harness builds its others: its scorer settings (CONTROLLER_SCORER_*) and cost file."""
    from controller.policies import _scorer

    return EstimatedValueGatePolicyV2(_scorer(), load_costs())


def register(policies: Any = None) -> None:
    """Add value_gate_est_v2 to the harness's policy registry (controller.policies.POLICIES)."""
    if policies is None:
        import controller.policies as policies
    policies.POLICIES[NAME] = build_policy
