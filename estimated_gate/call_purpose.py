"""What a gate-side model call is for ("risk", "estimate"), for the usage log of a live run (runs/gate_usage.py).

A ContextVar: asyncio tasks and asyncio.to_thread copy it into the threads that make the model calls, so a label set
around `await scorer.score(...)` reaches every sample's call.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

PURPOSE: ContextVar[str] = ContextVar("gate_call_purpose", default="other")


@contextmanager
def purpose(name: str) -> Iterator[None]:
    token = PURPOSE.set(name)
    try:
        yield
    finally:
        PURPOSE.reset(token)
