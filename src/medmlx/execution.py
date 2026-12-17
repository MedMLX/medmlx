"""Launch supervised setup, model, training and cohort jobs."""

from __future__ import annotations

import inspect
import json
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Self, cast

from medmlx import dicom_run, registry
from medmlx.jobs import Jobs
from medmlx.payloads import MAX_COHORT_BATCH_SIZE, CohortProgress, JobPayload, JsonValue
from medmlx.probe import runtime_info
from medmlx.results import ModelRunError, RunResult
from medmlx.setup import setup_plan
from medmlx.validation import MLX_HINT, root_directory


def start_setup(jobs: Jobs, model_id: str) -> JobPayload:
    """Start a supervised job that pre-downloads one model's weights.

    The job's result is the model's ``SetupResult``; its log tail shows download
    status lines and JSON byte events. Downloads share the managed cache and
    resume after interruption.

    Raises:
        LookupError: ``model_id`` is not a discovered model.
        ValueError: The model needs manual assets and cannot be prepared automatically.
    """
    plan = setup_plan(model_id)
    if not plan["supported"]:
        raise ValueError(f"{model_id} does not support automatic setup: {plan['message']}")
    # Downloads do not load a model, so they do not claim memory.
    return jobs.start(
        model_id, "medmlx.setup:prepare", {"model_id": model_id}, holds_memory=False,
    ).to_payload()


def start_model(
    jobs: Jobs,
    model_id: str,
    arguments: dict[str, JsonValue],
    *,
    series_uid: dicom_run.SeriesUidInput = None,
) -> JobPayload:
    """Bind a runner's arguments and check Metal before starting a worker.

    Apply the same pure provider option checks as preflight. The worker checks
    mutable files and runtime resources again during execution. Any image
    argument pointing to a DICOM series folder is converted in a worker-owned
    temporary directory and, when the run produces a 3D NIfTI mask, exported as
    ``seg.dcm`` beside it.

    Returns:
        The job payload, which may already be finished; poll ``jobs`` for completion.

    Raises:
        LookupError: ``model_id`` is not a discovered model.
        ValueError: ``arguments`` do not match the runner's signature or
            ``series_uid`` is invalid.
        RuntimeError: MLX Metal is not usable on this host.
    """
    spec = registry.get_model(model_id)
    runner = registry.resolve(spec.run)
    declared_params = inspect.signature(runner).parameters
    runner_args, resolved_series_uid = dicom_run.extract_series_uid(
        arguments, series_uid, declared_params=declared_params,
    )
    bound_args = registry.bound_arguments(spec, runner, runner_args)
    try:
        if spec.validate_arguments:
            registry.ProviderCall.bind(spec, runner, bound_args)
        else:
            inspect.signature(runner).bind(**bound_args)
    except TypeError as error:
        raise ValueError(f"Invalid arguments for {model_id}: {error}") from error
    mlx = runtime_info()["mlx"]
    if not mlx["usable"]:
        raise RuntimeError(f"MLX is not usable: {mlx.get('reason')}. {MLX_HINT}")
    job = jobs.start(
        model_id, spec.run, bound_args, peak_memory_gb=spec.peak_memory_gb, version=spec.version,
        series_uid=resolved_series_uid, dicom_wrap=True,
    )
    return job.to_payload()


class ModelRun:
    """A model run started in the background by ``start``.

    The run owns its worker session. ``wait`` returns the completed
    ``RunResult``, or raises with the provider's error, and releases the session;
    so do ``cancel`` and ``close``. Use it as a context manager to cancel an unfinished run on exit.
    """

    def __init__(self, jobs: Jobs, job_id: str) -> None:
        """Track job ``job_id`` in ``jobs``; ``start`` creates runs."""
        self._jobs = jobs
        self.job_id = job_id

    def status(self) -> JobPayload:
        """Return the job's current state, log tail and, once finished, result or error."""
        return self._jobs.get(self.job_id).to_payload()

    def wait(self, timeout: float | None = None) -> RunResult:
        """Block until the run finishes and return its ``RunResult``.

        A cohort's ``RunResult`` carries one ``CaseResult`` per case in ``cases``.

        The run keeps going after a timeout.

        Raises:
            TimeoutError: The run is still going after ``timeout`` seconds.
            ModelRunError: The worker failed or was cancelled; it carries the
                provider's reported error, category and hint, or the exit code.
        """
        job = self._jobs.get(self.job_id, wait_seconds=timeout)
        if job.state == "running":
            raise TimeoutError(f"{job.model_id} is still running ({self.job_id})")
        payload = job.to_payload()
        self.close()
        if payload["state"] != "completed":
            raise ModelRunError(payload)
        return RunResult.from_job(payload, self._jobs.root)

    def cancel(self) -> JobPayload:
        """Stop the worker and its child processes, then release the session."""
        payload = self._jobs.cancel(self.job_id).to_payload()
        self.close()
        return payload

    def close(self) -> None:
        """Release the session; an unfinished worker is cancelled."""
        self._jobs.close()

    def __enter__(self) -> Self:
        """Return the run."""
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Release the session, cancelling an unfinished worker."""
        self.close()

    def _events(self, filename: str) -> Iterator[dict[str, JsonValue]]:
        """Yield provider events from the beginning until the worker exits."""
        job = self._jobs.get(self.job_id)
        # Opening in append mode also creates the stream if the worker is still loading.
        with (job.control_dir / filename).open("a+b") as stream:
            stream.seek(0)
            while True:
                finished = self._jobs.get(self.job_id).state != "running"
                position = stream.tell()
                line = stream.readline()
                if line.endswith(b"\n"):
                    yield json.loads(line)
                elif finished:
                    return
                else:
                    stream.seek(position)
                    self._jobs.get(self.job_id, wait_seconds=0.05)


class CohortRun(ModelRun):
    """A supervised cohort with per-case progress and a final ordered result."""

    def progress(self) -> Iterator[CohortProgress]:
        """Yield initial counts and an update after each newly processed case."""
        return cast(Iterator[CohortProgress], self._events("cohort.jsonl"))


class TrainingRun(ModelRun):
    """A trainer running in an isolated worker with cooperative checkpointing."""

    def request_stop(self) -> None:
        """Let the trainer finish at its next safe stopping point."""
        job = self._jobs.get(self.job_id)
        if job.state == "running":
            (job.control_dir / "stop").touch()

    def progress(self) -> Iterator[dict[str, JsonValue]]:
        """Yield provider events from the beginning until the worker exits."""
        return self._events("progress.jsonl")


def start_training(
    model_id: str, arguments: dict[str, JsonValue], *, root: str | Path | None = None,
) -> TrainingRun:
    """Start the declared trainer. The supervisor supplies progress and stop callbacks."""
    spec = registry.get_model(model_id)
    if spec.train is None:
        raise ValueError(f"{model_id} does not declare a trainer")
    trainer = registry.resolve(spec.train)
    if {"progress", "stop_requested"} & arguments.keys():
        raise ValueError("progress and stop_requested are supplied by the training supervisor")
    try:
        inspect.signature(trainer).bind(**arguments, progress=None, stop_requested=None)
    except TypeError as error:
        raise ValueError(f"Invalid training arguments for {model_id}: {error}") from error
    mlx = runtime_info()["mlx"]
    if not mlx["usable"]:
        raise RuntimeError(f"MLX is not usable: {mlx.get('reason')}. {MLX_HINT}")
    jobs = Jobs(root_directory(root))
    try:
        job = jobs.start(
            f"{model_id}:train", "medmlx.training:run",
            {"trainer": spec.train, "arguments": arguments}, version=spec.version,
        )
    except BaseException:
        jobs.close()
        raise
    return TrainingRun(jobs, job.job_id)


def start(
    model_id: str,
    /,
    *,
    root: str | Path | None = None,
    **arguments: JsonValue,
) -> ModelRun:
    """Start a model in a supervised worker and return without waiting.

    The keyword arguments are the runner's, for example
    ``start("mlx-segment-ct", image_path="ct.nii.gz", output_dir="segment-ct")``,
    plus optional ``series_uid`` when an image input is a multi-series DICOM
    folder; ``root`` is MedMLX's own. See ``start_run`` for paths and errors.
    """
    return start_run(model_id, arguments, root=root)


def start_run(
    model_id: str,
    arguments: dict[str, JsonValue],
    *,
    root: str | Path | None = None,
    series_uid: dicom_run.SeriesUidInput = None,
) -> ModelRun:
    """Start a model given its runner arguments as a mapping, as the CLI does.

    Relative model paths resolve against ``root`` (the current directory by
    default; ``~`` is expanded). Image arguments may point to a DICOM series
    directory; pass ``series_uid`` when a folder holds several series. Call
    ``wait`` on the result for the ``RunResult``, or ``cancel``. A name the
    runner lacks, ``root`` included, raises ``ValueError``.

    Raises:
        NotADirectoryError: ``root`` is not an existing directory.
        LookupError: ``model_id`` is not a discovered model.
        ValueError: ``arguments`` do not match the runner's signature.
        RuntimeError: MLX Metal is unusable on this host.
    """
    jobs = Jobs(root_directory(root))
    try:
        submitted = start_model(jobs, model_id, arguments, series_uid=series_uid)
    except BaseException:
        jobs.close()
        raise
    return ModelRun(jobs, submitted["job_id"])


def start_cohort_job(
    jobs: Jobs,
    model_id: str,
    preparation: Mapping[str, JsonValue],
    cases: Sequence[Mapping[str, JsonValue]],
    *,
    batch_size: int = MAX_COHORT_BATCH_SIZE,
    checkpoint_dir: str | Path | None = None,
    resume: bool = False,
    retry_failed: bool = False,
    csv_path: str | Path | None = None,
) -> JobPayload:
    """Bind cohort preparation and check Metal before starting one cohort worker.

    Raises:
        LookupError: ``model_id`` is not a discovered model.
        ValueError: The cases or batch options are invalid, the model has no cohort loader, or
            ``preparation`` does not match the loader's signature.
        RuntimeError: MLX Metal is not usable on this host.
    """
    if not cases:
        raise ValueError("A cohort requires at least one case")
    if type(batch_size) is not int or not 1 <= batch_size <= MAX_COHORT_BATCH_SIZE:
        raise ValueError(f"batch_size must be an integer between 1 and {MAX_COHORT_BATCH_SIZE}")
    if type(resume) is not bool or type(retry_failed) is not bool:
        raise ValueError("resume and retry_failed must be booleans")
    if (resume or retry_failed) and checkpoint_dir is None:
        raise ValueError("Supply checkpoint_dir to resume or retry a cohort")
    for path in (checkpoint_dir, csv_path):
        if path is not None and not str(path).strip():
            raise ValueError("Cohort file paths must not be empty")
    ids: set[str] = set()
    for index, case in enumerate(cases):
        case_id = case.get("case_id", str(index))
        if not isinstance(case_id, str) or not case_id.strip() or case_id in ids:
            raise ValueError(f"Expected a unique nonempty string case_id at index {index}")
        ids.add(case_id)
    spec, arguments = prepared_arguments(model_id, preparation)
    # Pre-validate per-case argument signatures before launching a worker or loading weights.
    case_sig = registry.case_signature(spec)
    case_params = None if case_sig is None else case_sig.parameters
    for index, case in enumerate(cases):
        case_args, _ = dicom_run.extract_series_uid(
            registry.case_arguments(case, case_params),
            declared_params=case_params,
        )
        if case_sig is not None:
            try:
                case_sig.bind(**case_args)
                registry.validate_prepared(spec, preparation, case_args)
            except TypeError as error:
                raise ValueError(
                    f"Invalid arguments for {model_id} case {index}: {error}"
                ) from error
    arguments["cases"] = [dict(case) for case in cases]
    arguments["model_id"] = spec.id
    arguments["version"] = spec.version
    arguments["batch_size"] = batch_size
    arguments["resume"] = resume or retry_failed
    arguments["retry_failed"] = retry_failed
    if checkpoint_dir is not None:
        arguments["output_checkpoint_dir"] = str(checkpoint_dir)
    if csv_path is not None:
        arguments["output_csv_path"] = str(csv_path)
    job = jobs.start(
        model_id, "medmlx.cohort:run", arguments,
        peak_memory_gb=spec.peak_memory_gb, version=spec.version,
    )
    return job.to_payload()


def prepared_arguments(
    model_id: str, preparation: Mapping[str, JsonValue],
) -> tuple[registry.ModelSpec, dict[str, JsonValue]]:
    """Bind model-specific loader defaults and admit the Metal runtime before launch."""
    spec = registry.get_model(model_id)
    if spec.cohort is None:
        raise ValueError(f"{model_id} does not declare a prepared cohort adapter")
    loader = registry.resolve(spec.cohort)
    bound_preparation = registry.bound_arguments(spec, loader, preparation)
    try:
        inspect.signature(loader).bind(**bound_preparation)
    except TypeError as error:
        raise ValueError(f"Invalid preparation for {model_id}: {error}") from error
    mlx = runtime_info()["mlx"]
    if not mlx["usable"]:
        raise RuntimeError(f"MLX is not usable: {mlx.get('reason')}. {MLX_HINT}")
    return spec, {
        "prepare": spec.cohort, "operation": registry.operation(spec),
        "preparation": bound_preparation,
    }


def start_cohort(
    model_id: str,
    *,
    preparation: Mapping[str, JsonValue] | None = None,
    cases: Sequence[Mapping[str, JsonValue]],
    batch_size: int = MAX_COHORT_BATCH_SIZE,
    checkpoint_dir: str | Path | None = None,
    resume: bool = False,
    retry_failed: bool = False,
    csv_path: str | Path | None = None,
    root: str | Path | None = None,
) -> CohortRun:
    """Run ordered batches in a single supervised worker.

    The provider must declare its ``load_model`` as ``cohort``; the loaded model
    runs each case with its ``run(**case)`` method, then
    ``close()``. ``preparation`` fixes weights and model configuration;
    each batch loads the model once and processes up to ``batch_size`` cases
    (1 to 256). A unique string ``case_id`` in a case labels its result and CSV
    row. The operation also receives it if it declares a case_id parameter.

    Set ``checkpoint_dir`` to persist each outcome. With the same cases and
    preparation, ``resume=True`` runs unfinished cases and ``retry_failed=True``
    also retries saved failures. ``csv_path`` selects a consolidated CSV.
    Iterate ``progress()`` for counts, percent and estimated seconds remaining.
    ``wait()`` returns a ``RunResult`` whose ``cases`` are ``CaseResult`` entries
    in input order, each with ``ok``, its ``outputs`` and ``artifacts`` or its
    ``error``; ordinary case failures do not stop later cases.
    The job result also reports the number of cases that succeeded or failed
    in ``succeeded`` and ``failed``. The worker closes after the last case. Its admission claim
    covers loading through close; cancellation stops its entire process group.
    Start another cohort to select different weights or configuration.
    """
    directory = root_directory(root)
    jobs = Jobs(directory)
    try:
        submitted = start_cohort_job(
            jobs, model_id, preparation or {}, cases, batch_size=batch_size,
            checkpoint_dir=checkpoint_dir, resume=resume, retry_failed=retry_failed,
            csv_path=csv_path,
        )
    except BaseException:
        jobs.close()
        raise
    return CohortRun(jobs, submitted["job_id"])


def run(
    model_id: str,
    /,
    *,
    root: str | Path | None = None,
    **arguments: JsonValue,
) -> RunResult:
    """Run a model synchronously in a worker; cancel its process group on interruption.

    The keyword arguments are the runner's, for example
    ``run("mlx-segment-ct", image_path="ct.nii.gz", output_dir="segment-ct")``;
    ``root`` is MedMLX's own and resolves relative paths (the current directory by
    default). Image arguments may point to a DICOM series directory; pass
    ``series_uid`` when a folder holds several series. Return the ``RunResult``
    with the outputs and artifacts by role, the provider's details and the
    completed job. A failed worker raises with its reported error instead of
    returning an apparent success.

    Raises:
        NotADirectoryError: ``root`` is not an existing directory.
        LookupError: ``model_id`` is not a discovered model.
        ValueError: The arguments do not match the runner's signature.
        RuntimeError: MLX Metal is unusable on this host.
        ModelRunError: The worker failed or was cancelled; see ``ModelRun.wait``.
    """
    with start_run(model_id, arguments, root=root) as model_run:
        return model_run.wait()
