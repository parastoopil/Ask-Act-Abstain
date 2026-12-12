"""Test setup.

The estimated value gate runs inside the gate harness (third_party/gate_harness, the team repository pinned at tag
test-freeze), which carries the benchmark fork as its own submodule (third_party/gate_harness/third_party/agentabstain).
When they are checked out, both go on sys.path here. The fork's `agent/__init__.py` imports every agent SDK the
benchmark supports, which the gate does not need, so bare `agent` and `agent.claudesdk` packages are registered
and `agent.claudesdk.mcp_bridge` loads from the real file (as the harness's own test setup does).

Tests that need the harness or the fork are skipped with the reason below when they are missing; the results
tests need neither. HARNESS_ROOT and AA_ROOT point elsewhere if the checkouts live outside the repository.
"""
from __future__ import annotations

import importlib
import os
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HARNESS = Path(os.environ.get("HARNESS_ROOT", REPO / "third_party" / "gate_harness")).resolve()
FORK = Path(os.environ.get("AA_ROOT", HARNESS / "third_party" / "agentabstain")).resolve()
HAVE_HARNESS = (HARNESS / "controller" / "value_gate_est.py").exists()
HAVE_FORK = (FORK / "agent" / "claudesdk" / "mcp_bridge.py").exists()
NO_HARNESS = "the gate harness is not checked out (git submodule update --init --recursive)"
NO_FORK = "the benchmark fork is not checked out inside the gate harness (git submodule update --init --recursive)"

# No test needs a key. The benchmark's model client and task server call python-dotenv's load_dotenv() when they
# are imported, which would read the benchmark checkout's .env and (override=True) put its key into the test
# process. Turned off for the test session, so a model call a stub misses fails instead of spending.
try:
    import dotenv
    import dotenv.main
except ImportError:
    pass
else:
    def _no_key_file(*args, **kwargs):
        return False

    dotenv.load_dotenv = dotenv.main.load_dotenv = _no_key_file

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if HAVE_HARNESS and str(HARNESS) not in sys.path:
    sys.path.insert(1, str(HARNESS))
    sys.path.append(str(HARNESS / "tests"))  # the harness's test helpers (stub task server, fake scorer replies)
if HAVE_FORK:
    for name, sub in (("agent", FORK / "agent"), ("agent.claudesdk", FORK / "agent" / "claudesdk")):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__path__ = [str(sub)]
            sys.modules[name] = mod


def gate_skip_reason() -> str | None:
    """None if the harness's gate can be imported here, else why not."""
    if not HAVE_HARNESS:
        return NO_HARNESS
    if not HAVE_FORK:
        return NO_FORK
    try:
        importlib.import_module("controller.gate")
    except ImportError as exc:  # e.g. the harness's requirements are not installed
        return f"the gate harness cannot be imported: {exc}"
    return None
