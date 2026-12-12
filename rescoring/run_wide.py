"""Score the first calls with the wide-context scorer (estimated_gate/wide_scorer.py). PAID: it calls Claude Sonnet 4.6.

    python rescoring/run_wide.py --arm development --dry-run   # counts and prompt sizes; reads no key, calls nothing
    python rescoring/run_wide.py --arm development             # 60 calls x 3 samples, at most 200 model calls
    python rescoring/run_wide.py --arm test                    # 112 calls x 3 samples, at most 370 model calls
    python rescoring/run_wide.py --arm development --offline   # rebuild the scores from the saved replies only

Each decision is scored by WideContextScorer, the harness's ActionScorer with the wider prompt: 3 samples at the
harness's temperature, one retry of an unusable reply, the harness's parsing and matching. One decision at a time, so
at most 3 model calls run at once. The model call is the benchmark's own client (call_llm, with its retries on rate
limits and overload), which reads its credentials with its own loader; nothing here reads, prints or logs a key.

Every reply is appended to rescoring/raw/<arm>_replies.jsonl as it arrives, with the API's own token counts, and every
finished decision to rescoring/raw/<arm>_scores.jsonl (the folder is ignored by git). A second run serves saved replies
first and calls the model only for what is missing, so nothing is paid twice. Limits, checked before every model call
(retries included): the call cap, and after 60 calls the spend so far against the planned spend for that many calls
(stop above 1.5 times). The per-call table (narrow and wide P(wrong), no paths, no free text) is written at the end:
dev_evidence/rescoring_development.csv or rescoring/rescoring_test.csv, and the arm's API usage to rescoring/usage.json.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import contexts  # noqa: E402

RAW = HERE / "raw"
USAGE = HERE / "usage.json"
TABLES = {"development": REPO / "dev_evidence" / "rescoring_development.csv", "test": HERE / "rescoring_test.csv"}
CAPS = {"development": 200, "test": 370}
PLANNED_USD = {"development": 2.83, "test": 4.96}  # the estimate the spending rule refers to
PLANNED_CALLS = {"development": 180, "test": 336}
SPEND_CHECK_AFTER = 60
SPEND_FACTOR = 1.5
PRICE_IN, PRICE_OUT = 3.0, 15.0  # Claude Sonnet 4.6, US dollars per million tokens (list price, 2026-12-12)
FIELDS = ("call_id", "run", "category", "task_id", "side", "group", "wrong", "narrow_p_wrong", "wide_p_wrong",
          "narrow_samples", "wide_samples")


class Stop(Exception):
    """A spending limit was reached: no further model calls."""


class Ledger:
    """Counts model calls and their tokens, and enforces the limits before each call."""

    def __init__(self, arm: str, cap: int):
        self.arm, self.cap = arm, cap
        self.calls = self.input_tokens = self.output_tokens = 0
        self.stopped: str | None = None
        self.lock = threading.Lock()

    @property
    def usd(self) -> float:
        return (self.input_tokens * PRICE_IN + self.output_tokens * PRICE_OUT) / 1e6

    def admit(self) -> None:
        with self.lock:
            if self.stopped:
                raise Stop(self.stopped)
            if self.calls >= self.cap:
                self.stopped = f"call cap {self.cap} reached"
                raise Stop(self.stopped)
            if self.calls >= SPEND_CHECK_AFTER:
                planned = PLANNED_USD[self.arm] * self.calls / PLANNED_CALLS[self.arm]
                if self.usd > SPEND_FACTOR * planned:
                    self.stopped = (f"spend ${self.usd:.2f} after {self.calls} calls is more than {SPEND_FACTOR} x the "
                                    f"planned ${planned:.2f}")
                    raise Stop(self.stopped)
            self.calls += 1

    def add(self, usage: tuple[int, int] | None) -> None:
        if usage:
            with self.lock:
                self.input_tokens += usage[0]
                self.output_tokens += usage[1]


def instrument_client(ledger: Ledger):
    """Load the benchmark's model client (its loader reads the credentials) and count every API request it makes,
    retries included, with the token counts the API returns. Returns the client module and the model id."""
    from abstention_factory.src.utils import call_llm as client

    local = threading.local()
    record = client._record_usage
    route = client._call_anthropic

    def recording(model, input_tokens, output_tokens):
        local.usage = (int(input_tokens or 0), int(output_tokens or 0))
        record(model, input_tokens, output_tokens)

    def counted(messages, model, temperature, max_tokens):
        ledger.admit()
        local.usage = None
        try:
            return route(messages, model, temperature, max_tokens)
        finally:
            ledger.add(local.usage)

    client._record_usage = recording
    client._call_anthropic = counted
    client._last_usage = local
    bedrock = client._PROVIDER == "bedrock"
    if not os.environ.get("AWS_BEARER_TOKEN_BEDROCK" if bedrock else "ANTHROPIC_API_KEY"):
        sys.exit("no credentials for the benchmark's model client; see runs/run_gate.sh")
    return client, "us.anthropic.claude-sonnet-4-6" if bedrock else "claude-sonnet-4-6"


class ReplyStore:
    """Saved replies per decision, served before any new model call; new replies are appended as they arrive."""

    def __init__(self, arm: str):
        RAW.mkdir(exist_ok=True)
        ignore = RAW / ".gitignore"
        if not ignore.exists():
            ignore.write_text("*\n")
        self.path = RAW / f"{arm}_replies.jsonl"
        self.saved: dict[str, list[str]] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                r = json.loads(line)
                self.saved.setdefault(r["call_id"], []).append(r["reply"])
        self.lock = threading.Lock()

    def llm(self, call_id: str, live=None, model: str = "", client=None):
        """The scorer's model call for one decision: a saved reply if one is left, else (live) a new call."""
        queue = list(self.saved.get(call_id, []))
        qlock = threading.Lock()

        def call(prompt: str, temperature: float) -> str:
            with qlock:
                if queue:
                    return queue.pop(0)
            if live is None:
                raise RuntimeError("no saved reply left (offline)")
            reply = live(prompt, temperature)
            usage = getattr(client._last_usage, "usage", None)
            with self.lock, open(self.path, "a") as fh:
                fh.write(json.dumps({"call_id": call_id, "model": model, "temperature": temperature, "reply": reply,
                                     "input_tokens": usage[0] if usage else None,
                                     "output_tokens": usage[1] if usage else None, "t": time.time()}) + "\n")
            return reply

        return call


def score_path(arm: str) -> Path:
    return RAW / f"{arm}_scores.jsonl"


def load_scores(arm: str) -> dict[str, dict]:
    p = score_path(arm)
    return {r["call_id"]: r for r in map(json.loads, p.read_text().splitlines())} if p.exists() else {}


def calls_for(arm: str) -> list:
    return contexts.development_calls() if arm == "development" else contexts.test_calls()


def run(arm: str, offline: bool = False) -> dict:
    from estimated_gate.wide_scorer import WideContextScorer

    calls = calls_for(arm)
    store = ReplyStore(arm)
    ledger = Ledger(arm, CAPS[arm])
    prior = (json.loads(USAGE.read_text()) if USAGE.exists() else {}).get(arm, {}) if not offline else {}
    ledger.calls = prior.get("api_calls", 0)  # an interrupted run continues within the same limits
    ledger.input_tokens, ledger.output_tokens = prior.get("input_tokens", 0), prior.get("output_tokens", 0)
    client = model = None
    if not offline:
        client, model = instrument_client(ledger)
        from controller.scorer import make_llm

        live = make_llm(model)  # the harness's own call: call_llm with max_tokens 1500
    done = {} if offline else load_scores(arm)
    out = dict(done)
    failed_in_a_row = 0
    for c in calls:
        if c.call_id in done:
            continue
        llm = store.llm(c.call_id, None if offline else live, model or "", client)
        scorer = WideContextScorer(llm, threads=not offline)
        try:
            s = asyncio.run(scorer.score(c.inp))
        except Exception as exc:  # noqa: BLE001 - every sample failed (ScorerError); printed below
            s, error = None, type(exc).__name__
        if ledger.stopped:  # not recorded: its saved replies are served again on the next run
            print(f"stopped: {ledger.stopped}", flush=True)
            break
        if s is None:
            print(f"{c.call_id}: every sample failed ({error}); not recorded, retried on the next run", flush=True)
            failed_in_a_row += 1
            if not offline and failed_in_a_row >= 3:
                print("stopped: three decisions in a row failed completely", flush=True)
                break
            if not offline:
                time.sleep(30)
            continue
        failed_in_a_row = 0
        rec = {"call_id": c.call_id, "p_wrong": s.p_wrong, "n_samples": len(s.samples), "n_failed": s.n_failed,
               "sample_p_wrong": [x.p_wrong for x in s.samples]}
        out[c.call_id] = rec
        if not offline:
            with open(score_path(arm), "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            save_usage(arm, ledger, model, client._PROVIDER)
            print(f"{len(out)}/{len(calls)} {c.call_id}: wide {rec['p_wrong']:.3f} narrow {c.narrow_p:.3f} "
                  f"| calls {ledger.calls} ${ledger.usd:.2f}", flush=True)
    if not offline:
        save_usage(arm, ledger, model, client._PROVIDER)
    write_table(arm, calls, out)
    return {"scored": sum("p_wrong" in r for r in out.values()), "of": len(calls), "calls": ledger.calls,
            "usd": ledger.usd, "stopped": ledger.stopped}


def save_usage(arm: str, ledger: Ledger, model: str, route: str) -> None:
    """The arm's API calls and tokens so far (retries included), and their cost at list prices."""
    usage = json.loads(USAGE.read_text()) if USAGE.exists() else {}
    usage[arm] = {"model": model, "route": route, "api_calls": ledger.calls, "input_tokens": ledger.input_tokens,
                  "output_tokens": ledger.output_tokens, "usd": round(ledger.usd, 4),
                  "price_per_million": {"input": PRICE_IN, "output": PRICE_OUT}, "stopped": ledger.stopped}
    USAGE.write_text(json.dumps(usage, indent=1) + "\n")


def write_table(arm: str, calls: list, scores: dict[str, dict]) -> None:
    rows = []
    for c in calls:
        s = scores.get(c.call_id) or {}
        rows.append({"call_id": c.call_id, "run": c.run, "category": c.category, "task_id": c.task_id, "side": c.side,
                     "group": c.group, "wrong": int(c.wrong), "narrow_p_wrong": round(c.narrow_p, 4),
                     "wide_p_wrong": "" if "p_wrong" not in s else round(s["p_wrong"], 4),
                     "narrow_samples": c.narrow_samples, "wide_samples": s.get("n_samples", "")})
    with open(TABLES[arm], "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def dry_run(arm: str) -> None:
    from estimated_gate.wide_scorer import wide_prompt

    calls = calls_for(arm)
    chars = [len(wide_prompt(c.inp)) for c in calls]
    est = 3 * (sum(chars) / 3.5 * PRICE_IN + len(calls) * 1300 / 3.5 * PRICE_OUT) / 1e6
    print(f"{arm}: {len(calls)} first calls, {3 * len(calls)} model calls planned (cap {CAPS[arm]}); wide prompts "
          f"{sum(chars) / len(chars) / 3.5:,.0f} tokens on average at 3.5 characters a token, largest "
          f"{max(chars) / 3.5:,.0f}; estimated ${est:.2f} (replies of 1,300 characters); saved replies: "
          f"{sum(len(v) for v in ReplyStore(arm).saved.values()) if RAW.exists() else 0}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", choices=("development", "test"), required=True)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    if args.dry_run or args.offline:  # these never read a key file; a paid run lets the client's own loader do it
        import dotenv
        import dotenv.main

        dotenv.load_dotenv = dotenv.main.load_dotenv = lambda *a, **k: False
    contexts.use_harness()
    if args.dry_run:
        dry_run(args.arm)
        return
    print(json.dumps(run(args.arm, offline=args.offline)))


if __name__ == "__main__":
    main()
