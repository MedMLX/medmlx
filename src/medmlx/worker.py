"""Child-process entry point for one model run."""

from __future__ import annotations

import faulthandler
import json
import sys
import traceback
from pathlib import Path
from typing import cast

from medmlx_core.files import write_atomic
from medmlx_core.timing import collect_stages

from medmlx._json import require_string_keys, worker_error
from medmlx._worker_memory import WorkerMemory
from medmlx.dicom_run import SeriesUid, run_with_dicom
from medmlx.payloads import JsonValue
from medmlx.registry import resolve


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
    request_path, response_path = map(Path, arguments)
    request = json.loads(request_path.read_text(encoding="utf-8"))
    measurements = WorkerMemory()
    measurements.start()
    try:
        try:
            with collect_stages() as stages:
                target = resolve(request["run"])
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
