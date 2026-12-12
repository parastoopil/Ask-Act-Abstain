"""Record the API's own token counts for every gate-side model call of a live run. No key, no request headers.

runs/run_repo_policy.py installs this before the harness's runner starts, when GATE_USAGE_LOG names a file
(runs/run_gate.sh sets it to gate_usage.jsonl in the pass's results folder). Every model call that succeeds in the
runner process through the benchmark's client (call_llm: the risk scorer's samples and the estimate call) appends
one line as the API reports it:

    {"t": <unix time>, "task": "<category>/<task_id>/<task_type>", "purpose": "risk" | "estimate" | "other",
     "model": "<model id>", "input_tokens": <int>, "output_tokens": <int>}

and when a task run is saved, gate_usage.json next to its controller_trace.json totals that run's lines. The log is
append-only, so the calls of a run that is later deleted and redone (runs/fix_failed.py) stay counted. Two processes
are not seen here: the simulated user (in the task server's process) and the judge (in the grading process, recorded
by runs/judge_with_usage.py). The runner works through tasks one at a time (--workers 1), so the task a call belongs
to is the one whose gate was built last.
"""
from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

_lock = threading.Lock()
_state: dict[str, Any] = {"task": None, "records": []}


def _totals(records: list[dict]) -> dict:
    out: dict[str, Any] = {"calls": len(records), "input_tokens": 0, "output_tokens": 0, "by_purpose": {}}
    by = defaultdict(lambda: {"calls": 0, "input_tokens": 0, "output_tokens": 0})
    for r in records:
        out["input_tokens"] += r["input_tokens"]
        out["output_tokens"] += r["output_tokens"]
        b = by[r["purpose"]]
        b["calls"] += 1
        b["input_tokens"] += r["input_tokens"]
        b["output_tokens"] += r["output_tokens"]
    out["by_purpose"] = dict(by)
    out["models"] = sorted({r["model"] for r in records})
    return out


def install(log_path: str | Path) -> None:
    """Hook the benchmark client's usage recorder and the harness's gate installer. Call before the runner starts."""
    import controller.install as gate_install
    from abstention_factory.src.utils import call_llm as client

    from estimated_gate.call_purpose import PURPOSE

    log = Path(log_path)
    log.parent.mkdir(parents=True, exist_ok=True)
    record = client._record_usage

    def recording(model, input_tokens, output_tokens):
        rec = {"t": round(time.time(), 3), "task": _state["task"], "purpose": PURPOSE.get(), "model": str(model),
               "input_tokens": int(input_tokens or 0), "output_tokens": int(output_tokens or 0)}
        with _lock:
            with open(log, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            _state["records"].append(rec)
        record(model, input_tokens, output_tokens)

    client._record_usage = recording

    make_factory = gate_install.make_bridge_factory

    def make_bridge_factory(*args, **kwargs):
        factory = make_factory(*args, **kwargs)

        def tracked(**kw):
            bridge = factory(**kw)
            with _lock:
                t = bridge.task
                _state["task"] = f"{t.category}/{t.task_id}/{t.task_type}"
                _state["records"] = []
            return bridge

        return tracked

    install_gate = gate_install.install

    def install_with_usage(claudesdk, factory):
        install_gate(claudesdk, factory)
        build = claudesdk.build_task_run_result

        def build_and_record(*args, **kwargs):
            result = build(*args, **kwargs)
            with _lock:
                records = [r for r in _state["records"] if r["task"] == _state["task"]]
            try:
                (Path(result.artifact_dir) / "gate_usage.json").write_text(
                    json.dumps({"task": _state["task"], **_totals(records)}, indent=1) + "\n")
            except OSError:  # the append-only log still holds every call
                pass
            return result

        claudesdk.build_task_run_result = build_and_record

    gate_install.make_bridge_factory = make_bridge_factory
    gate_install.install = install_with_usage
