"""Worker allocation counters and bounded process-residency sampling."""

from __future__ import annotations

import math
import resource
import sys
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from typing import cast

import psutil

from medmlx.payloads import RunMemory

_SAMPLE_INTERVAL_SECONDS = 0.1


def _mlx_memory_bytes(name: str) -> int | None:
    """Read an available MLX counter without importing MLX or resetting its peak."""
    reader = getattr(sys.modules.get("mlx.core"), name, None)
    if not callable(reader):
        return None
    try:
        value = cast(Callable[[], object], reader)()
        if isinstance(value, bool) or not isinstance(value, int | float):
            return None
        return int(value) if math.isfinite(value) and value >= 0 else None
    except (RuntimeError, TypeError, ValueError, OverflowError):
        # A failed optional counter must not replace a model's result.
        return None


def _max_optional(first: int | None, second: int | None) -> int | None:
    if first is None:
        return second
    if second is None:
        return first
    return max(first, second)


class _PeakTracker:
    """Process-scoped MLX peak high-water mark bound to the active WorkerMemory."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._owner: WorkerMemory | None = None
        self._peak_bytes: int | None = None

    def attach(self, owner: WorkerMemory) -> None:
        with self._lock:
            self._owner = owner
            self._peak_bytes = None

    def observe(self, peak_bytes: int) -> None:
        with self._lock:
            if self._owner is None:
                return
            if self._peak_bytes is None or peak_bytes > self._peak_bytes:
                self._peak_bytes = peak_bytes

    def detach(self, owner: WorkerMemory) -> int | None:
        with self._lock:
            if self._owner is not owner:
                return None
            peak = self._peak_bytes
            self._owner = None
            self._peak_bytes = None
            return peak


_PEAK_TRACKER = _PeakTracker()


def capture_case_peak() -> int | None:
    """Fold the current MLX peak into the active worker's high-water mark.

    Providers commonly call ``mx.reset_peak_memory()`` per case, so cohort and
    session runners call this after loading a model and in each case's
    ``finally`` block to retain earlier peaks without importing or patching MLX.
    Returns the observed peak in bytes, or ``None`` when MLX is not loaded or
    its peak counter is unavailable.
    """
    peak = _mlx_memory_bytes("get_peak_memory")
    if peak is not None:
        _PEAK_TRACKER.observe(peak)
    return peak


def run_provider(
    model_id: str, runner: Callable[..., object], arguments: Mapping[str, object],
) -> object:
    """Observe pre-reset peaks even if a later stage raises and returns no metrics."""
    module = sys.modules.get(getattr(runner, "__module__", ""))
    observe = cast(object, getattr(module, "observe_memory_resets", None))
    if callable(observe):
        with cast(AbstractContextManager[None], observe(capture_case_peak)):
            return runner(**arguments)
    result = runner(**arguments)
    if model_id == "siam-v4":
        _capture_siam_peak(result)
    return result


def _capture_siam_peak(result: object) -> None:
    """Recover SIAM's MLX allocation maximum across per-stage counter resets.

    Only this provider defines the metric as the maximum of these stage bytes.
    Never infer allocations from arbitrary result fields, estimates or RSS.
    """
    if not isinstance(result, Mapping):
        return
    details = cast(Mapping[str, object], result).get("details")
    if not isinstance(details, Mapping):
        return
    info = cast(Mapping[str, object], details)
    stages, metrics = info.get("stages"), info.get("metrics")
    if not isinstance(stages, list) or not stages or not isinstance(metrics, Mapping):
        return
    maximum = cast(Mapping[str, object], metrics).get("peak_memory_bytes")
    if type(maximum) is not int or not 0 <= maximum <= sys.maxsize:
        return
    observed = 0
    for stage in cast(list[object], stages):
        if not isinstance(stage, Mapping):
            return
        peak = cast(Mapping[str, object], stage).get("peak_memory_bytes")
        if type(peak) is not int or peak < 0:
            return
        observed = max(observed, peak)
    if maximum == observed:
        _PEAK_TRACKER.observe(maximum)


class WorkerMemory:
    """Keep only RSS maxima while sampling this worker and recursive descendants."""

    def __init__(self) -> None:
        self._process = psutil.Process()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._started_at = time.monotonic()
        self._samples = 0
        self._errors = 0
        self._worker_peak: int | None = None
        self._descendants_peak: int | None = None
        self._process_count_peak = 0

    def start(self) -> None:
        """Sample before importing the runner, then periodically until return."""
        self._started_at = time.monotonic()
        self._sample()
        self._thread.start()
        _PEAK_TRACKER.attach(self)

    def finish(self) -> RunMemory:
        """Stop the sampler and return independent RSS and MLX counters."""
        try:
            self._stop.set()
            self._thread.join()
            self._sample()
        finally:
            captured_peak = _PEAK_TRACKER.detach(self)
        # Darwin's ru_maxrss is bytes; Linux reports KiB. The shipped target is
        # macOS, with Linux retained for portable host-side validation.
        peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform != "darwin":
            peak_rss *= 1024
        metrics: RunMemory = {
            "scope": "runner_import_through_return",
            "worker_peak_rss_bytes": peak_rss,
            "sample_interval_seconds": _SAMPLE_INTERVAL_SECONDS,
            "sampling_duration_seconds": time.monotonic() - self._started_at,
            "sample_count": self._samples,
            "sampling_errors": self._errors,
            "sampled_worker_rss_peak_bytes": self._worker_peak,
            "sampled_descendants_rss_sum_peak_bytes": self._descendants_peak,
            "sampled_process_count_peak": self._process_count_peak,
        }
        active = _mlx_memory_bytes("get_active_memory")
        peak = _max_optional(captured_peak, _mlx_memory_bytes("get_peak_memory"))
        cache = _mlx_memory_bytes("get_cache_memory")
        if active is not None:
            metrics["mlx_active_bytes"] = active
        if peak is not None:
            metrics["mlx_peak_bytes"] = peak
        if cache is not None:
            metrics["mlx_cache_bytes"] = cache
        return metrics

    def _run(self) -> None:
        while not self._stop.wait(_SAMPLE_INTERVAL_SECONDS):
            self._sample()

    def _sample(self) -> None:
        self._samples += 1
        try:
            worker_rss = self._process.memory_info().rss
            self._worker_peak = max(self._worker_peak or 0, worker_rss)
            children = self._process.children(recursive=True)
        except psutil.Error:
            self._errors += 1
            return
        rss = 0
        process_count = 1
        for child in children:
            try:
                rss += child.memory_info().rss
                process_count += 1
            except psutil.Error:
                # Processes can exit between traversal and their RSS reading.
                self._errors += 1
        self._descendants_peak = max(self._descendants_peak or 0, rss)
        self._process_count_peak = max(self._process_count_peak, process_count)
