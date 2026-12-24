"""Child-process entry point for one model run."""

from __future__ import annotations

import faulthandler
import json
import os
import signal
import sys
import threading
import traceback
from contextlib import nullcontext
from pathlib import Path
from types import FrameType
from typing import NoReturn, cast

from medmlx_core.files import write_atomic
from medmlx_core.progress import progress_to_file
from medmlx_core.timing import collect_stages

from medmlx._json import require_string_keys, worker_error
from medmlx._worker_memory import WorkerMemory
from medmlx.dicom_run import SeriesUid, run_with_dicom
from medmlx.payloads import JsonValue
from medmlx.registry import resolve


def _stop_with_supervisor() -> None:
    """Kill this worker's process group once the supervisor's lifeline pipe reaches EOF.

    ``Jobs`` passes the read end in ``MEDMLX_WORKER_LIFELINE_FD`` and keeps the
    only write end, which it never writes to. The read therefore returns only at
    EOF: when the supervisor finalizes the job or dies by any signal, SIGKILL
    included. Popping the variable keeps descendants from reading a descriptor
    number they do not own. A worker started by hand has no lifeline.
    """
    raw = os.environ.pop("MEDMLX_WORKER_LIFELINE_FD", None)
    if raw is None:
        return
    descriptor = int(raw)

    def watch() -> None:
        os.read(descriptor, 1)
        os.killpg(os.getpgrp(), signal.SIGKILL)

    threading.Thread(target=watch, name="medmlx-supervisor-lifeline", daemon=True).start()


def _terminate(signum: int, _frame: FrameType | None) -> NoReturn:
    """Convert SIGTERM into SystemExit so context managers and finally blocks run."""
    raise SystemExit(128 + signum)


def main(argv: list[str] | None = None) -> int:
    """Run one request and write its JSON-object result or execution error.

    ``REQUEST_JSON`` holds ``{"run": "module:callable", "arguments": {...}}``.
    ``RESPONSE_JSON`` receives ``{"ok": true, "result": {...}}`` with an
    optional ``measured_peak_memory_gb`` (MLX allocations only) and separate
    ``memory_metrics`` allocation/RSS counters, or
    ``{"ok": false, "error": {"type", "message"}}``; the traceback goes to
    stderr, which the supervisor captures in the job log. Returns 0 on success,
    1 when the run raised or returned something other than a finite JSON
    object, and 2 on a usage error. An unreadable or invalid-JSON request raises
    before any response is written; errors in a parsed request are reported in
    the response packet.
    """

    arguments = sys.argv[1:] if argv is None else argv
    if len(arguments) != 2:
        print("usage: python -m medmlx.worker REQUEST_JSON RESPONSE_JSON", file=sys.stderr)
        return 2
    _stop_with_supervisor()
    # Unwind staging folders and rollback blocks on cancel; this runs only once
    # control returns to Python, so a native MLX call past the grace period still
    # ends with SIGKILL.
    signal.signal(signal.SIGTERM, _terminate)
    request_path, response_path = map(Path, arguments)
    request = json.loads(request_path.read_text(encoding="utf-8"))
    measurements = WorkerMemory()
    measurements.start()
    try:
        try:
            control_dir = os.environ.get("MEDMLX_WORKER_CONTROL_DIR")
            run_target = request["run"]
            progress_cm = (
                progress_to_file(Path(control_dir) / "progress.jsonl", bind_env=True)
                if control_dir and run_target not in ("medmlx.training:run", "medmlx.cohort:run")
                else nullcontext()
            )
            with progress_cm, collect_stages() as stages:
                target = resolve(run_target)
                if request.get("dicom_wrap"):
                    result = run_with_dicom(
                        target,
                        cast(dict[str, JsonValue], request["arguments"]),
                        model_id=cast(str, request.get("model_id", "")),
                        series_uid=cast(SeriesUid, request.get("series_uid")),
                    )
                else:
                    result = target(**request["arguments"])
            if not isinstance(result, dict):
                raise TypeError("Model run must return a JSON object")
            require_string_keys(cast(dict[object, object], result))
        finally:
            # The sampler belongs to the worker even when the runner fails.
            metrics = measurements.finish()
        response: dict[str, object] = {"ok": True, "result": result}
        if stages:
            response["stage_seconds"] = stages
        response["memory_metrics"] = metrics
        peak = metrics.get("mlx_peak_bytes")
        if peak is not None:
            response["measured_peak_memory_gb"] = peak / 1e9
        text = json.dumps(response, allow_nan=False)
        exit_code = 0
    except Exception as error:
        traceback.print_exc()
        text = json.dumps({"ok": False, "error": worker_error(error)})
        exit_code = 1
    # Replace atomically so the supervisor never reads a partially written response.
    write_atomic(response_path, lambda tmp: tmp.write_text(text, encoding="utf-8"))
    return exit_code


if __name__ == "__main__":
    # A frozen application starts without Python's -X faulthandler flag.
    if not faulthandler.is_enabled() and sys.stderr is not None:
        faulthandler.enable()
    raise SystemExit(main())
