"""Lightweight JSONL progress reporting shared across runtimes and CLI."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager, suppress
from contextvars import ContextVar, Token
from pathlib import Path
from threading import RLock
from typing import TypedDict

PROGRESS_FILE_ENV = "MEDMLX_PROGRESS_FILE"


class ProgressEvent(TypedDict, total=False):
    """Structured progress update emitted during downloads, stages, or inference."""

    stage: str
    message: str
    model_id: str
    bytes: int
    total_bytes: int | None
    completed: int | float
    total: int | float | None
    percent: float
    elapsed_seconds: float


type ProgressSink = Callable[[ProgressEvent], None]

_sink = ContextVar[ProgressSink | None]("medmlx_progress_sink", default=None)
_last_stage = ContextVar[str | None]("medmlx_last_reported_stage", default=None)
_file_lock = RLock()


def current_last_stage() -> str | None:
    """Return the last stage reported in the active progress scope."""
    return _last_stage.get()


def set_last_stage(stage: str | None) -> Token[str | None]:
    """Update the last stage reported in the active progress scope."""
    return _last_stage.set(stage)


def reset_last_stage(token: Token[str | None]) -> None:
    """Restore the stage tracker to ``token``."""
    _last_stage.reset(token)


def current_progress_sink() -> ProgressSink | None:
    """Return the active thread-local sink or an env-configured JSONL writer, if any."""
    sink = _sink.get()
    if sink is not None:
        return sink
    raw_path = os.environ.get(PROGRESS_FILE_ENV, "").strip()
    if not raw_path:
        return None
    target = Path(raw_path)

    def write_to_env_file(event: ProgressEvent) -> None:
        _append_jsonl(target, event)

    return write_to_env_file


def has_progress_sink() -> bool:
    """Return whether a progress consumer is currently registered."""
    return current_progress_sink() is not None


def emit_progress(event: Mapping[str, object] | ProgressEvent) -> None:
    """Send ``event`` to the active progress sink, ignoring missing, unwritable or closed sinks."""
    sink = current_progress_sink()
    if sink is None:
        return
    sanitized = _sanitize_event(event)
    if sanitized:
        # Writing to a closed file raises ValueError, and progress must never stop a run.
        with suppress(OSError, ValueError):
            sink(sanitized)


@contextmanager
def progress_context(callback: ProgressSink) -> Generator[None]:
    """Route progress events emitted on this context to ``callback``."""
    token = _sink.set(callback)
    stage_token = _last_stage.set(None)
    try:
        yield
    finally:
        _last_stage.reset(stage_token)
        _sink.reset(token)


@contextmanager
def progress_to_file(path: str | Path, *, bind_env: bool = False) -> Generator[Path]:
    """Append JSON-lines progress events to ``path`` while this context is active."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    previous_env: str | None = None
    with target.open("a", encoding="utf-8") as stream:
        def write_event(event: ProgressEvent) -> None:
            line = json.dumps(event, allow_nan=False) + "\n"
            with _file_lock:
                stream.write(line)
                stream.flush()

        if bind_env:
            with _file_lock:
                previous_env = os.environ.get(PROGRESS_FILE_ENV)
                os.environ[PROGRESS_FILE_ENV] = str(target)
        token = _sink.set(write_event)
        stage_token = _last_stage.set(None)
        try:
            yield target
        finally:
            _last_stage.reset(stage_token)
            _sink.reset(token)
            if bind_env:
                with _file_lock:
                    if previous_env is None:
                        os.environ.pop(PROGRESS_FILE_ENV, None)
                    else:
                        os.environ[PROGRESS_FILE_ENV] = previous_env


def _append_jsonl(target: Path, event: ProgressEvent) -> None:
    line = json.dumps(event, allow_nan=False) + "\n"
    with _file_lock:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as stream:
            stream.write(line)
            stream.flush()


def _sanitize_event(event: Mapping[str, object]) -> ProgressEvent:
    clean: ProgressEvent = {}
    for key in ("stage", "message", "model_id"):
        value = event.get(key)
        if isinstance(value, str) and value:
            if key == "stage":
                clean["stage"] = value
            elif key == "message":
                clean["message"] = value
            else:
                clean["model_id"] = value
    for key in ("completed", "total", "percent", "elapsed_seconds"):
        value = event.get(key)
        if isinstance(value, bool) or not isinstance(value, int | float):
            continue
        if key in ("completed", "total") and isinstance(value, int):
            if key == "completed":
                clean["completed"] = value
            else:
                clean["total"] = value
            continue
        try:
            number = float(value)
        except OverflowError:
            continue
        if not math.isfinite(number):
            continue
        if key == "completed":
            clean["completed"] = number
        elif key == "total":
            clean["total"] = number
        elif key == "percent":
            clean["percent"] = number
        else:
            clean["elapsed_seconds"] = number
    if "total" in event and event["total"] is None and "completed" in clean:
        clean["total"] = None
    byte_value = event.get("bytes")
    if not isinstance(byte_value, bool) and isinstance(byte_value, int) and byte_value >= 0:
        clean["bytes"] = byte_value
        total_byte_value = event.get("total_bytes")
        if (
            not isinstance(total_byte_value, bool)
            and isinstance(total_byte_value, int)
            and total_byte_value >= 0
        ):
            clean["total_bytes"] = total_byte_value
        elif total_byte_value is None:
            clean["total_bytes"] = None
    return clean


__all__ = [
    "PROGRESS_FILE_ENV",
    "ProgressEvent",
    "ProgressSink",
    "current_progress_sink",
    "emit_progress",
    "has_progress_sink",
    "progress_context",
    "progress_to_file",
]
