"""Per-run wall-clock measurements at provider-owned stage boundaries."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter
from typing import Literal

from medmlx_core.progress import (
    current_last_stage,
    emit_progress,
    has_progress_sink,
    reset_last_stage,
    set_last_stage,
)

type Stage = Literal["loading", "preprocessing", "inference", "writing"]
_totals = ContextVar[dict[str, float] | None]("medmlx_stage_seconds", default=None)
_active = ContextVar[Stage | None]("medmlx_active_stage", default=None)
_STAGE_MESSAGES: dict[Stage, str] = {
    "loading": "Loading model weights…",
    "preprocessing": "Preprocessing inputs…",
    "inference": "Running inference…",
    "writing": "Writing outputs…",
}


@contextmanager
def collect_stages() -> Generator[dict[str, float]]:
    """Isolate one case's seconds. Unreported stages are absent."""
    seconds: dict[str, float] = {}
    token = _totals.set(seconds)
    active = _active.set(None)
    reported = set_last_stage(None)
    try:
        yield seconds
    finally:
        reset_last_stage(reported)
        _active.reset(active)
        _totals.reset(token)


def record_seconds(stage: Stage, elapsed: float) -> None:
    """Add a provider's existing wall-clock measurement to the current run."""
    totals = _totals.get()
    if totals is not None:
        totals[stage] = totals.get(stage, 0.0) + elapsed


def _maybe_report_stage(stage: Stage, parent: Stage | None) -> None:
    if parent is None and has_progress_sink() and current_last_stage() != stage:
        set_last_stage(stage)
        emit_progress({"stage": stage, "message": _STAGE_MESSAGES[stage]})


@contextmanager
def measure_stage(stage: Stage) -> Generator[None]:
    """Time host work through its completion boundary, excluding nested stages."""
    totals = _totals.get()
    parent = _active.get()
    if totals is None and not has_progress_sink():
        yield
        return
    _maybe_report_stage(stage, parent)
    token = _active.set(stage)
    started = perf_counter()
    try:
        yield
    finally:
        elapsed = perf_counter() - started
        _active.reset(token)
        if totals is not None and parent is not None:
            totals[parent] = totals.get(parent, 0.0) - elapsed
        record_seconds(stage, elapsed)
