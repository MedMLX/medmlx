"""Manage a resident model worker and its session channel."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from multiprocessing.connection import Connection, Pipe
from pathlib import Path
from threading import Lock, Timer
from typing import Self, cast

from medmlx import cohort, registry
from medmlx.execution import prepared_arguments
from medmlx.jobs import Jobs
from medmlx.payloads import JsonValue
from medmlx.results import CaseResult, ModelRunError
from medmlx.validation import root_directory


class ModelSession:
    """One resident worker supporting named session methods and optional idle auto-unload."""

    def __init__(
        self,
        jobs: Jobs,
        job_id: str,
        channel: Connection,
        load_seconds: float,
        *,
        model_id: str = "",
        default_method: str = "run",
        methods: Sequence[str] = ("run",),
        idle_timeout_seconds: float | None = None,
        owns_jobs: bool = True,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        self._jobs = jobs
        self._job_id = job_id
        self._channel = channel
        self._lock = Lock()
        self._default_method = default_method
        self._allowed_methods = cohort.SESSION_METHODS | {default_method}
        self._idle_timeout = idle_timeout_seconds
        self._idle_timer: Timer | None = None
        self._in_flight = False
        self._owns_jobs = owns_jobs
        self._on_close = on_close
        self._notified = False
        self._closed = False
        self.model_id = model_id
        self.job_id = job_id
        self.load_seconds = load_seconds
        self.methods = tuple(methods)
        self.idle_timeout_seconds = idle_timeout_seconds
        self.closed_reason: str | None = None
        with self._lock:
            self._arm_idle_timer()

    @property
    def closed(self) -> bool:
        """Whether this session has finished unloading and releasing GPU memory."""
        return self._closed

    def _cancel_idle_timer(self) -> None:
        timer = self._idle_timer
        if timer is not None:
            timer.cancel()
            self._idle_timer = None

    def _arm_idle_timer(self) -> None:
        self._cancel_idle_timer()
        if self._idle_timeout is None or self._channel.closed or self._in_flight:
            return
        timer = Timer(self._idle_timeout, lambda: self._on_idle_timeout(timer))
        timer.daemon = True
        self._idle_timer = timer
        timer.start()

    def _notify_closed(self) -> None:
        callback = self._on_close
        if callback is not None and not self._notified:
            self._notified = True
            with suppress(Exception):
                callback()

    def _on_idle_timeout(self, timer: Timer) -> None:
        with self._lock:
            # A canceled callback may already be waiting for step() to release
            # the lock. Only the timer for the current idle period may unload.
            if timer is not self._idle_timer or self._in_flight or self._channel.closed:
                return
            self._idle_timer = None
            self.closed_reason = "idle timeout"
            self._channel.close()
            try:
                with suppress(Exception):
                    self._jobs.get(self._job_id, wait_seconds=None)
            finally:
                if self._owns_jobs:
                    with suppress(Exception):
                        self._jobs.close()
                self._closed = True
                self._notify_closed()

    def step(self, method: str = "run", **arguments: JsonValue) -> CaseResult:
        """Invoke one named session method on the resident model."""
        if not isinstance(cast(object, method), str) or method not in self._allowed_methods:
            allowed = ", ".join(sorted(self._allowed_methods))
            raise ValueError(f"Unsupported session method {method!r}; allowed: {allowed}")
        envelope: dict[str, JsonValue] = {
            "__medmlx_step__": True,
            "method": method,
            "arguments": dict(arguments),
        }
        packet = json.dumps(envelope, allow_nan=False).encode()
        with self._lock:
            if self._channel.closed or self._closed:
                suffix = f" ({self.closed_reason})" if self.closed_reason else ""
                raise RuntimeError(f"Model session is closed{suffix}")
            self._cancel_idle_timer()
            self._in_flight = True
            try:
                self._channel.send_bytes(packet)
                entry = json.loads(self._channel.recv_bytes())
            except (EOFError, ConnectionError) as error:
                self._channel.close()
                try:
                    job = self._jobs.get(self._job_id, wait_seconds=None)
                    raise ModelRunError(job.to_payload()) from error
                finally:
                    if self._owns_jobs:
                        self._jobs.close()
                    self._closed = True
                    self._notify_closed()
            except BaseException:
                # An interrupted exchange cannot be paired with a subsequent request.
                self._channel.close()
                if self._owns_jobs:
                    self._jobs.close()
                else:
                    with suppress(Exception):
                        self._jobs.cancel(self._job_id)
                self._closed = True
                self._notify_closed()
                raise
            finally:
                self._in_flight = False
                if not self._channel.closed:
                    self._arm_idle_timer()
            return CaseResult.from_entry(entry, self._jobs.root, model_id=self.model_id or None)

    def submit(self, **case: JsonValue) -> CaseResult:
        """Run one case. Provider errors are returned in the case and leave the model usable."""
        return self.step(self._default_method, **case)

    def close(self) -> None:
        """Finish any current submission, close the provider and wait for GPU memory release."""
        with self._lock:
            self._cancel_idle_timer()
            if self._channel.closed:
                self._closed = True
                return
            self._channel.close()
            try:
                job = self._jobs.get(self._job_id, wait_seconds=None)
                if job.state != "completed":
                    raise ModelRunError(job.to_payload())
            finally:
                if self._owns_jobs:
                    self._jobs.close()
                self._closed = True
                self._notify_closed()

    def cancel(self) -> None:
        """Stop an active submission from another thread and release the worker."""
        self._jobs.cancel(self._job_id)
        with self._lock:
            self._cancel_idle_timer()
            if not self._channel.closed:
                self._channel.close()
                if self._owns_jobs:
                    self._jobs.close()
                self._closed = True
                self._notify_closed()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _validate_idle_timeout(idle_timeout_seconds: object) -> float | None:
    if idle_timeout_seconds is None:
        return None
    if (
        isinstance(idle_timeout_seconds, bool)
        or not isinstance(idle_timeout_seconds, int | float)
        or not math.isfinite(float(idle_timeout_seconds))
        or float(idle_timeout_seconds) <= 0
    ):
        raise ValueError("idle_timeout_seconds must be a finite positive number or None")
    return float(idle_timeout_seconds)


def open_session_in_jobs(
    jobs: Jobs,
    model_id: str,
    *,
    preparation: Mapping[str, JsonValue] | None = None,
    idle_timeout_seconds: float | None = 300.0,
    owns_jobs: bool = False,
    on_close: Callable[[], None] | None = None,
) -> ModelSession:
    """Start a resident model session inside an existing ``Jobs`` supervisor."""
    timeout = _validate_idle_timeout(idle_timeout_seconds)
    spec, arguments = prepared_arguments(model_id, preparation or {})
    default_method = registry.operation(spec)
    parent, child = Pipe()
    job_id: str | None = None
    try:
        with child:
            arguments["channel_fd"] = child.fileno()
            arguments["model_id"] = spec.id
            job = jobs.start(
                model_id, "medmlx.cohort:serve", arguments, channel_fd=child.fileno(),
                peak_memory_gb=spec.peak_memory_gb, version=spec.version,
            )
            job_id = job.job_id
        try:
            handshake: object = json.loads(parent.recv_bytes())
        except (EOFError, ConnectionError) as error:
            failed = jobs.get(job_id, wait_seconds=None)
            raise ModelRunError(failed.to_payload()) from error
        if isinstance(handshake, dict):
            raw_handshake = cast(dict[str, object], handshake)
            load_seconds = float(cast(int | float, raw_handshake["load_seconds"]))
            raw_methods = cast(list[str], raw_handshake.get("methods", [default_method]))
            methods = tuple(raw_methods)
        else:
            load_seconds = float(cast(int | float, handshake))
            methods = (default_method,)
        return ModelSession(
            jobs,
            job_id,
            parent,
            load_seconds,
            model_id=spec.id,
            default_method=default_method,
            methods=methods,
            idle_timeout_seconds=timeout,
            owns_jobs=owns_jobs,
            on_close=on_close,
        )
    except BaseException:
        parent.close()
        if owns_jobs:
            jobs.close()
        elif job_id is not None:
            with suppress(Exception):
                jobs.cancel(job_id)
        raise


def open_session(
    model_id: str, *, preparation: Mapping[str, JsonValue] | None = None,
    root: str | Path | None = None, idle_timeout_seconds: float | None = None,
) -> ModelSession:
    """Load a cohort-capable model once and accept named steps until close or idle timeout.

    The loader runs in the supervised worker with its memory reservation. Opening waits
    for preparation. The returned session's ``load_seconds`` measures the provider loader
    and ``methods`` lists the supported session methods (such as ``run``, ``refine``,
    ``set_image``, ``add_prompt``, ``propagate``, ``chat`` and ``reset``).
    """
    _validate_idle_timeout(idle_timeout_seconds)
    jobs = Jobs(root_directory(root))
    return open_session_in_jobs(
        jobs,
        model_id,
        preparation=preparation,
        idle_timeout_seconds=idle_timeout_seconds,
        owns_jobs=True,
    )
