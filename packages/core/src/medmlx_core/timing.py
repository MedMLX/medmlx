"""Per-run wall-clock measurements at provider-owned stage boundaries."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter
from typing import Literal

type Stage = Literal["loading", "preprocessing", "inference", "writing"]
_totals = ContextVar[dict[str, float] | None]("medmlx_stage_seconds", default=None)
_active = ContextVar[Stage | None]("medmlx_active_stage", default=None)


@contextmanager
def collect_stages() -> Generator[dict[str, float]]:
    """Isolate one case's seconds. Unreported stages are absent."""
    seconds: dict[str, float] = {}
    token = _totals.set(seconds)
    active = _active.set(None)
    try:
        yield seconds
    finally:
        _active.reset(active)
        _totals.reset(token)


def record_seconds(stage: Stage, elapsed: float) -> None:
    """Add a provider's existing wall-clock measurement to the current run."""
    totals = _totals.get()
    if totals is not None:
        totals[stage] = totals.get(stage, 0.0) + elapsed


@contextmanager
def measure_stage(stage: Stage) -> Generator[None]:
    """Time host work through its completion boundary, excluding nested stages."""
    totals = _totals.get()
    if totals is None:
        yield
        return
    parent = _active.get()
    token = _active.set(stage)
    started = perf_counter()
    try:
        yield
    finally:
        elapsed = perf_counter() - started
        _active.reset(token)
        if parent is not None:
            totals[parent] = totals.get(parent, 0.0) - elapsed
        record_seconds(stage, elapsed)
