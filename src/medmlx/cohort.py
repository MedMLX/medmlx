"""Finite, explicitly prepared cohorts inside one supervised model worker."""

from __future__ import annotations

import inspect
import json
import os
from collections.abc import Callable, Generator
from contextlib import contextmanager
from itertools import batched
from multiprocessing.connection import Connection
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import cast

from medmlx_core.outputs import validate_outputs
from medmlx_core.timing import collect_stages, measure_stage

from medmlx import registry
from medmlx._json import require_string_keys, worker_error
from medmlx._worker_memory import capture_case_peak
from medmlx.cohort_files import (
    Checkpoints,
    Record,
    Row,
    check_table,
    export_csv,
    input_state,
    measure_recovery,
    restore_measurement,
    validate_destinations,
)
from medmlx.dicom_run import extract_series_uid, run_with_dicom, validate_case_acquisitions
from medmlx.payloads import MAX_COHORT_BATCH_SIZE, CohortProgress, JsonValue
from medmlx.registry import case_arguments, operation_signature, resolve
from medmlx.restricted import relative_values

SESSION_METHODS = frozenset({
    "run", "refine", "set_image", "add_prompt", "propagate", "chat", "reset",
})


def _destination(text: str | None, restricted: bool) -> Path | None:
    if text is None:
        return None
    path = Path(text)
    # Never persist the private, job-specific MCP mirror in a receipt or report.
    return path.relative_to(Path.cwd()) if restricted else path.expanduser()


def _attempt(
    index: int, call: Callable[..., object], case: Row, previous: Record | None,
    store: Checkpoints | None, *, portable: bool, model_id: str = "",
    preparation: Row | None = None,
) -> Record:
    """Include failed and missing-output attempts in this case's cumulative time."""
    def run_case(arguments: Row) -> Row:
        return _run_case(
            index, call, arguments, model_id=model_id, preparation=preparation, validated=True,
        )

    recovery = model_id == "measure" and previous is not None and previous.missing_output
    inputs: list[JsonValue] = []
    elapsed = 0.0
    try:
        if store is not None:
            inputs = input_state(case)
    except OSError as error:
        entry: Row = {"index": index, "ok": False, "error": cast(JsonValue, worker_error(error))}
    else:
        before = perf_counter()
        if recovery and previous is not None:
            try:
                folder = Path(str(case["output_dir"])).expanduser().absolute()
                if not folder.exists() and not folder.is_symlink():
                    entry = run_case(case)
                else:
                    missing = measure_recovery(case, previous)
                    with TemporaryDirectory(dir=folder.parent, prefix=".recover-") as temp:
                        stage = Path(temp).resolve() / "output"
                        staged: Row = {**case, "output_dir": str(stage)}
                        entry = run_case(staged)
                        if entry["ok"]:
                            restore_measurement(case, previous, missing, stage, entry)
                            entry = previous.entry
            except (OSError, ValueError) as error:
                entry = {"index": index, "ok": False, "error": cast(JsonValue, worker_error(error))}
        else:
            entry = run_case(case)
        elapsed = perf_counter() - before
    if portable:
        entry = relative_values(entry)
    record = Record(entry, 1 + (previous.attempts if previous else 0),
                    elapsed + (previous.seconds if previous else 0))
    if store is not None and (not recovery or entry["ok"]):
        store.save(index, case, inputs, record)
    return record


def run(
    *, prepare: str, operation: str, preparation: Row, cases: list[Row],
    model_id: str = "", version: str | None = None, batch_size: int = MAX_COHORT_BATCH_SIZE,
    output_checkpoint_dir: str | None = None, output_csv_path: str | None = None,
    resume: bool = False, retry_failed: bool = False, restricted: bool = False,
) -> Row:
    """Run bounded batches with one admission claim and globally ordered case results."""
    if not cases or not 1 <= batch_size <= MAX_COHORT_BATCH_SIZE:
        raise ValueError(f"Supply cases and a batch size between 1 and {MAX_COHORT_BATCH_SIZE}")
    directory = _destination(output_checkpoint_dir, restricted)
    table = _destination(output_csv_path, restricted)
    ids = [str(case.get("case_id", i)) for i, case in enumerate(cases)]
    # Validate per-case signatures before touching checkpoints or loading weights.
    inferred_sig = operation_signature(prepare, operation)
    inferred_params = None if inferred_sig is None else inferred_sig.parameters
    inputs = [case_arguments(case, inferred_params) for case in cases]
    for index, case in enumerate(inputs):
        runner_case, case_uid = extract_series_uid(case, declared_params=inferred_params)
        if inferred_sig is not None:
            try:
                inferred_sig.bind(**runner_case)
            except TypeError as error:
                raise ValueError(f"Invalid arguments for case {index}: {error}") from error
        validate_case_acquisitions(model_id, runner_case, preparation, series_uid=case_uid)
    validate_destinations(inputs, preparation, directory, table)
    replace = check_table(table, directory, resume) if table else False
    store = None
    if directory is not None:
        store = Checkpoints(
            directory, model=model_id, version=version, prepare=prepare, operation=operation,
            preparation=relative_values(preparation) if restricted else preparation,
            cases=[relative_values(case) for case in inputs] if restricted else inputs,
            ids=ids, resume=resume,
        )
    records = [
        store.load(i, case) if store is not None and resume else None
        for i, case in enumerate(inputs)
    ]
    pending = [
        i for i, record in enumerate(records)
        if record is None or record.missing_output or (retry_failed and not record.entry["ok"])
    ]
    total = len(cases)
    skipped = total - len(pending)
    succeeded = sum(
        1 for record in records if record and not record.missing_output and record.entry["ok"]
    )
    failed = skipped - succeeded
    batches = (len(pending) + batch_size - 1) // batch_size
    control = Path(os.environ["MEDMLX_WORKER_CONTROL_DIR"])
    started = perf_counter()
    with (control / "cohort.jsonl").open("w", encoding="utf-8") as stream:
        def report(batch: int, index: int | None, ok: bool | None) -> None:
            completed = succeeded + failed
            elapsed = perf_counter() - started
            processed = completed - skipped
            eta = (total - completed) * elapsed / processed if processed else None
            event: CohortProgress = {
                "index": index, "ok": ok, "total": total, "completed": completed,
                "succeeded": succeeded, "failed": failed, "skipped": skipped,
                "percent": 100 * completed / total, "batch": batch, "batches": batches,
                "elapsed_seconds": elapsed, "eta_seconds": 0.0 if completed == total else eta,
            }
            stream.write(json.dumps(event, allow_nan=False) + "\n")
            stream.flush()

        report(0, None, None)
        for batch, indices in enumerate(batched(pending, batch_size, strict=False), 1):
            with prepared_runner(prepare, operation, preparation) as call:
                if batch == 1:
                    # A malformed later batch must not leave partial provider outputs.
                    signature = inspect.signature(call)
                    # Use the actual bound method even for untyped loaders. Keep IDs
                    # separate in the checkpoint identity and only inject supplied IDs.
                    inputs = [case_arguments(case, signature.parameters) for case in cases]
                    for case in inputs:
                        runner_case, _ = extract_series_uid(
                            case, declared_params=signature.parameters,
                        )
                        signature.bind(**runner_case)
                    if store is not None and not resume:
                        store.initialize()
                for i in indices:
                    record = _attempt(
                        i, call, inputs[i], records[i], store,
                        portable=restricted and (store is not None or table is not None),
                        model_id=model_id, preparation=preparation,
                    )
                    records[i] = record
                    if record.entry["ok"]:
                        succeeded += 1
                    else:
                        failed += 1
                    report(batch, i, record.entry["ok"] is True)
            # Drop the bound method before the next load, even if close() kept weights.
            del call

    completed_records = [record for record in records if record is not None]
    for i, record in enumerate(completed_records):
        if "case_id" in cases[i]:
            record.entry["case_id"] = ids[i]
    result: Row = {
        "succeeded": succeeded, "failed": failed,
        "cases": [record.entry for record in completed_records],
    }
    if table is not None:
        export_csv(table, model_id, ids, completed_records, directory=directory, replace=replace)
        result["csv_path"] = str(table)
    if directory is not None:
        result["checkpoint_dir"] = str(directory)
    return result


@contextmanager
def _prepared_model(
    prepare: str, operation: str, preparation: dict[str, JsonValue],
) -> Generator[object]:
    """Own one loaded provider model until its session or batch leaves scope."""
    with measure_stage("loading"):
        prepared = resolve(prepare)(**preparation)
        capture_case_peak()
    close = cast(object, getattr(prepared, "close", None))
    if not callable(close):
        raise TypeError("Cohort preparation must return an object with close()")
    try:
        runner = cast(object, getattr(prepared, operation, None))
        if not callable(runner):
            raise TypeError(f"load_model must return an object with {operation}(**case)")
        yield prepared
    finally:
        close()


@contextmanager
def prepared_runner(
    prepare: str, operation: str, preparation: dict[str, JsonValue],
) -> Generator[Callable[..., object]]:
    """Own exactly one provider model until its last case leaves scope."""
    with _prepared_model(prepare, operation, preparation) as prepared:
        yield cast(Callable[..., object], getattr(prepared, operation))


def serve(
    *, prepare: str, operation: str, preparation: dict[str, JsonValue], channel_fd: int,
    model_id: str = "",
) -> dict[str, JsonValue]:
    """Serve named session method calls over a private socket until closed."""
    with Connection(channel_fd) as channel:
        started = perf_counter()
        with _prepared_model(prepare, operation, preparation) as model:
            allowed = SESSION_METHODS | {operation}
            methods = sorted(name for name in allowed if callable(getattr(model, name, None)))
            handshake: dict[str, JsonValue] = {
                "load_seconds": perf_counter() - started,
                "methods": cast(list[JsonValue], methods),
            }
            channel.send_bytes(json.dumps(handshake, allow_nan=False).encode())
            index = 0
            while True:
                try:
                    packet = channel.recv_bytes()
                except EOFError:
                    break
                payload: object = json.loads(packet)
                method: object = operation
                raw_args: object = payload
                if isinstance(payload, dict):
                    envelope = cast(dict[str, object], payload)
                    if envelope.get("__medmlx_step__") is True:
                        method = envelope.get("method")
                        raw_args = envelope.get("arguments", {})
                if not isinstance(method, str) or method not in allowed:
                    result: dict[str, JsonValue] = {
                        "index": index,
                        "ok": False,
                        "error": {
                            "type": "ValueError",
                            "message": (
                                f"Unsupported session method {method!r}; "
                                f"allowed: {', '.join(sorted(allowed))}"
                            ),
                        },
                    }
                elif not isinstance(raw_args, dict):
                    result = {
                        "index": index,
                        "ok": False,
                        "error": {
                            "type": "ValueError",
                            "message": "Session step arguments must be a JSON object",
                        },
                    }
                else:
                    target = cast(object, getattr(model, method, None))
                    if not callable(target):
                        result = {
                            "index": index,
                            "ok": False,
                            "error": {
                                "type": "ValueError",
                                "message": (
                                    f"Model does not support session method {method!r}; "
                                    f"available: {', '.join(methods)}"
                                ),
                            },
                        }
                    else:
                        result = _run_case(
                            index, target, cast(dict[str, JsonValue], raw_args),
                            allow_none=(method != operation),
                            preparation=preparation if method == operation else None,
                            model_id=model_id,
                        )
                channel.send_bytes(json.dumps(result, allow_nan=False).encode())
                index += 1
    return {"submitted": index}


def _run_case(
    index: int, runner: Callable[..., object], case: dict[str, JsonValue],
    *, allow_none: bool = False, model_id: str = "", preparation: Row | None = None,
    validated: bool = False,
) -> dict[str, JsonValue]:
    """Return detached JSON, letting failed-case arrays and tracebacks leave scope."""
    try:
        try:
            declared_params = inspect.signature(runner).parameters
        except (TypeError, ValueError):
            declared_params = None
        runner_case, case_series_uid = extract_series_uid(
            case, declared_params=declared_params,
        )
        # Cohort submissions validate every case before starting the worker.
        if not validated and preparation is not None and model_id:
            registry.validate_prepared(registry.get_model(model_id), preparation, runner_case)
        with collect_stages() as stages:
            result = run_with_dicom(
                runner, runner_case, model_id=model_id, series_uid=case_series_uid,
                preparation=preparation,
            )
        if result is None and allow_none:
            result = {}
        if not isinstance(result, dict):
            raise TypeError("Model run must return a JSON object")
        require_string_keys(cast(dict[object, object], result))
        # Detach provider-owned mutable data and reject nonfinite values.
        value = cast(dict[str, JsonValue], json.loads(json.dumps(result, allow_nan=False)))
        item: dict[str, JsonValue] = {"index": index, "ok": True, "result": value}
        if stages:
            item["stage_seconds"] = dict(stages)
        try:
            paths, _ = validate_outputs(value)
            if not allow_none:
                for role, raw_path in paths.items():
                    path = Path(raw_path).expanduser()
                    if not path.is_file():
                        raise ValueError(f"Cohort output is missing or not a file: {role} ({path})")
        except ValueError as error:
            item["ok"] = False
            item["outputs_error"] = str(error)
            item["error"] = {"type": "InvalidOutput", "message": str(error)}
            del item["result"]
        return item
    except Exception as error:
        return {"index": index, "ok": False, "error": cast(JsonValue, worker_error(error))}
    finally:
        capture_case_peak()
