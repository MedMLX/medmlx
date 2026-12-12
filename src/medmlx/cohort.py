"""Finite, explicitly prepared cohorts inside one supervised model worker."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Generator
from contextlib import contextmanager
from multiprocessing.connection import Connection
from time import perf_counter
from typing import cast

from medmlx_core.outputs import validate_outputs
from medmlx_core.timing import collect_stages, measure_stage

from medmlx._json import require_string_keys
from medmlx.payloads import JsonValue
from medmlx.registry import resolve
from medmlx.worker import worker_error

MAX_CASES = 256


def run(
    *, prepare: str, operation: str, preparation: dict[str, JsonValue],
    cases: list[dict[str, JsonValue]],
) -> dict[str, JsonValue]:
    """Prepare once, run up to 256 cases in order, and close before returning.

    ``prepare`` names the package's ``load_model``; the model it returns runs
    each case with its ``operation`` method (``run(**case)``) and is
    released with ``close()``.
    Preparation fixes the model's weights/configuration for this cohort. All
    cases are queued before launch, so no idle worker waits for more work.
    Ordinary case failures are reported individually; a worker crash or
    cancellation terminates the cohort through the supervisor's process group.
    Only finite JSON results survive a case; providers must release their
    per-case tensors before returning and release model state in ``close``.
    """
    if not 1 <= len(cases) <= MAX_CASES:
        raise ValueError(f"A cohort requires 1..{MAX_CASES} cases")
    with _prepared(prepare, operation, preparation) as call:
        # Reject configuration arguments or a malformed case before any case
        # publishes output. Value/geometry validation still belongs to the provider.
        signature = inspect.signature(call)
        for case in cases:
            signature.bind(**case)
        results: list[JsonValue] = []
        failed = 0
        for index, case in enumerate(cases):
            item = _run_case(index, call, case)
            results.append(item)
            if item["ok"] is False:
                failed += 1
        return {"cases": results, "succeeded": len(results) - failed, "failed": failed}


@contextmanager
def _prepared(
    prepare: str, operation: str, preparation: dict[str, JsonValue],
) -> Generator[Callable[..., object]]:
    """Own exactly one provider model until its last case leaves scope."""
    with measure_stage("loading"):
        prepared = resolve(prepare)(**preparation)
    close = cast(object, getattr(prepared, "close", None))
    if not callable(close):
        raise TypeError("Cohort preparation must return an object with close()")
    try:
        runner = cast(object, getattr(prepared, operation, None))
        if not callable(runner):
            raise TypeError(f"load_model must return an object with {operation}(**case)")
        yield runner
    finally:
        close()


def serve(
    *, prepare: str, operation: str, preparation: dict[str, JsonValue], channel_fd: int,
) -> dict[str, JsonValue]:
    """Serve serial cases over a private socket until the owning client disconnects."""
    with Connection(channel_fd) as channel:
        started = perf_counter()
        with _prepared(prepare, operation, preparation) as runner:
            channel.send_bytes(json.dumps(perf_counter() - started).encode())
            index = 0
            while True:
                try:
                    packet = channel.recv_bytes()
                except EOFError:
                    break
                case = json.loads(packet)
                result = _run_case(index, runner, case)
                channel.send_bytes(json.dumps(result, allow_nan=False).encode())
                index += 1
    return {"submitted": index}


def _run_case(
    index: int, runner: Callable[..., object], case: dict[str, JsonValue],
) -> dict[str, JsonValue]:
    """Return detached JSON, letting failed-case arrays and tracebacks leave scope."""
    try:
        with collect_stages() as stages:
            result = runner(**case)
        if not isinstance(result, dict):
            raise TypeError("Model run must return a JSON object")
        require_string_keys(cast(dict[object, object], result))
        # Detach provider-owned mutable data and reject nonfinite values.
        value = cast(dict[str, JsonValue], json.loads(json.dumps(result, allow_nan=False)))
        item: dict[str, JsonValue] = {"index": index, "ok": True, "result": value}
        if stages:
            item["stage_seconds"] = dict(stages)
        try:
            validate_outputs(value)
        except ValueError as error:
            item["outputs_error"] = str(error)
        return item
    except Exception as error:
        return {"index": index, "ok": False, "error": cast(JsonValue, worker_error(error))}
