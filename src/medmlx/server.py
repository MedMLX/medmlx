"""MCP server for discovered MedMLX models: listing, readiness, and supervised runs."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Callable, Generator
from contextlib import asynccontextmanager, contextmanager, nullcontext
from pathlib import Path
from typing import Annotated, cast

import anyio
from anyio import to_thread
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.utilities.types import Image
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from medmlx_core.declarations import ImageInput
from pydantic import Field, with_config

from medmlx import __version__, api, output_runner
from medmlx.jobs import Jobs
from medmlx.payloads import (
    MAX_COHORT_BATCH_SIZE,
    CheckpointListPayload,
    CohortPlan,
    ConvertedSeries,
    DicomSeries,
    JobListPayload,
    JobPayload,
    JsonValue,
    MemoryStatus,
    ModelDescription,
    ModelListPayload,
    OutputSummary,
    PackageListPayload,
    QCReport,
    QCRule,
    ReadinessPayload,
    RunCheck,
    RuntimeToolPayload,
)
from medmlx.probe import runtime_info as probe_runtime

_MAX_WAIT_SECONDS = 60.0
_WAIT_SLICE_SECONDS = 0.25


@with_config(extra="forbid")
class _AvailableImage(ImageInput):
    """Reject misspelled scan attributes before MCP can discard them."""


@with_config(extra="forbid", strict=True)
class _QCRule(QCRule):
    """Accept only explicit, correctly typed label expectations."""


_INSTRUCTIONS = """\
MedMLX runs medical imaging models natively on this Mac with MLX and Metal. It is
research software: outputs require human review and are not for clinical use.
Workflow: list_models -> describe_model (parameters, example_arguments, labels and
the provider's instructions) -> convert_dicom when the input is a DICOM folder
(list_dicom_series first if it holds several series) -> setup_model when weights
are not cached -> check_run with the intended arguments -> run_model (or run_cohort
for batches of cases) -> get_job
until the state is terminal -> summarize_output and preview_output on the outputs.
For nested DICOM studies, start with discover_cohort and review missing inputs,
candidate series and grid errors. prepare_cohort converts eligible studies into
a new directory. Use its execution field to select run_model or run_cohort.
After a segmentation cohort, pass the original cases and completed job_id to
qc_cohort for measurements, a CSV and overlays of flagged cases.
summarize_output reports label volumes in mL. Pass job_id for this run's label names,
or model_id for declared names. preview_output returns a PNG and the same summary.
Both report names_from. Neither interprets findings.
model_readiness checks that models are installed and Metal works. check_run checks one
run: run_ready true means every local check passed (runtime and Metal, argument
binding, input and weight paths, supplied or cached weights, NIfTI headers); null
means something could not be checked; false names the blocker in reason. No check
runs the model or proves that weights and images are compatible.
Weights: when weights_path is omitted, runs download the model's pinned weights on
first use; setup_model downloads them ahead of time as a job. Some models need a
local weights_path; describe_model says which.
Memory: one model runs at a time on this Mac across every MedMLX session, so models
never pile up in unified memory; memory_status shows what is running. check_run
compares the larger of a model's declared peak and its highest measured MLX peak
for the installed version with the available memory and reports it as a reason; it
never blocks a run. Measurements exclude NumPy and preprocessing memory.
Jobs: get_job waits up to 60 seconds per call; disconnecting cancels running jobs.
Paths: relative paths resolve against {root}. {paths}
Error messages carry a code, such as invalid_arguments, and a next step.
"""
_PATHS_OPEN = "This root is not a filesystem sandbox."
_PATHS_RESTRICTED = (
    "Path arguments outside this root are rejected; inputs are privately staged and "
    "outputs publish through pinned in-root parents."
)

# Each error code's suggested next step for the client.
_HINTS = {
    "unknown_model": "Call list_models for the installed model IDs.",
    "unknown_job": "Call list_jobs for this session's jobs.",
    "invalid_arguments": "Call describe_model for the runner's parameter names.",
    "manual_setup": "Pass a local weights_path folder; describe_model lists the assets.",
    "output_busy": "Wait for the active medical output request to finish, then retry.",
    "busy": "Wait for the running model to finish (memory_status shows it), or cancel it.",
    "metal_unavailable": "Use an Apple Silicon Mac with MLX installed and Metal available.",
    "missing_dependency": "Install the model's family, for example medmlx[all,mcp].",
    "path_outside_root": "Use paths inside the server root.",
}

_READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)
_RUNS = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=True)
_CANCELS = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False)
_WRITES = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)
_PREPARES = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=True,
)

Tool = Callable[..., object]


def _failure(code: str, message: str) -> ToolError:
    """A tool error whose text starts with a stable code and ends with a next step."""
    hint = _HINTS.get(code)
    return ToolError(f"{code}: {message}" + (f"\nNext: {hint}" if hint else ""))


@contextmanager
def _tool_errors(
    *, missing: str = "unknown_model", invalid: str = "invalid_arguments",
) -> Generator[None]:
    """Report anticipated failures to the client with a code, message and next step.

    ``missing`` names the code for a lookup failure and ``invalid`` the code for
    a rejected value in this tool.
    """

    try:
        yield
    except (LookupError, OSError, ValueError, ImportError, RuntimeError) as error:
        message = str(error) or type(error).__name__
        if isinstance(error, LookupError):
            code = missing
        elif isinstance(error, ImportError):
            code = "missing_dependency"
        elif isinstance(error, ValueError):
            code = invalid
        elif isinstance(error, OSError):
            code = "filesystem_error"
        elif "medical output request is already running" in message:
            code = "output_busy"
        elif "already has an active" in message or "already running on this Mac" in message:
            code = "busy"
        elif "MLX is not usable" in message:
            code = "metal_unavailable"
        else:
            code = "runtime_error"
        raise _failure(code, message) from error


def build_server(root: Path, *, restrict_paths: bool = False) -> MCPServer[Jobs]:
    """Build the stdio MCP server whose runs use ``root`` as working directory.

    With ``restrict_paths``, run checks and runs reject path arguments,
    outputs included, that resolve outside ``root``. Runners can still read
    their own managed caches.
    """

    root = root.resolve()

    def check_paths(arguments: dict[str, JsonValue] | None) -> None:
        if restrict_paths and arguments and (outside := api.paths_outside(arguments, root)):
            raise _failure(
                "path_outside_root", "Paths outside the server root: " + ", ".join(outside),
            )

    @asynccontextmanager
    async def lifespan(_server: MCPServer[Jobs]) -> AsyncGenerator[Jobs]:
        """Own one job supervisor per server session; on exit, cancel its running workers."""
        jobs = Jobs(root, restrict_paths=restrict_paths)
        try:
            yield jobs
        finally:
            await to_thread.run_sync(jobs.close)

    server: MCPServer[Jobs] = MCPServer(
        "medmlx",
        version=__version__,
        instructions=_INSTRUCTIONS.format(
            root=root, paths=_PATHS_RESTRICTED if restrict_paths else _PATHS_OPEN,
        ),
        lifespan=lifespan,
    )

    def list_packages() -> PackageListPayload:
        """Show optional runtime families, installed versions and declared models."""
        return api.list_packages()

    async def list_models(
        ctx: Context[Jobs, object],
        task: str | None = None, family: str | None = None, query: str | None = None,
        output_label: str | None = None, cohort: bool | None = None,
        modality: str | None = None, available_inputs: list[_AvailableImage] | None = None,
        dicom_dir: str | None = None,
    ) -> ModelListPayload:
        """Find installed models by task, family (segment/generate/vision) and cohort support.

        query matches all words across ID, title, task, package, summary and at most one
        output label. Use output_label to require a complete declared label name, e.g.
        "left kidney". Searches ignore case, separators and word order. matched_labels
        maps values to names and is empty for a text-only match. Check input requirements
        with describe_model. modality finds any option using that modality. Pass
        available_inputs as one object per scan to require a complete input option.
        Each entry in input_requirements is an alternative. Supply all its images
        together and respect same_grid. Or pass dicom_dir to inspect one folder
        and match within each study. Check dicom_series and dicom_matches review
        notes. With query or output_label, unmatched_inputs explains missing
        acquisitions by study. Convert selected UIDs to their suggested paths before using
        input_arguments. Header matches do not verify anatomy or alignment.
        """
        series = None
        if dicom_dir is not None:
            if available_inputs is not None:
                raise _failure("invalid_arguments", "Choose either dicom_dir or available_inputs")
            series = (await list_dicom_series(ctx, dicom_dir))["series"]
        with _tool_errors():
            return api.list_models(
                task, family, query=query, output_label=output_label, cohort=cohort,
                modality=modality,
                available_inputs=list(available_inputs) if available_inputs is not None else None,
                dicom_series=series,
            )

    def list_checkpoints(model_id: str | None = None) -> CheckpointListPayload:
        """List checkpoint source references and channel order; no downloads or qualification."""
        return api.list_checkpoints(model_id)

    def describe_model(model_id: str) -> ModelDescription:
        """Return a model's declaration and provider-authored guidance, not validation."""
        with _tool_errors():
            return api.describe_model(model_id)

    def model_readiness(model_ids: list[str] | None = None) -> ReadinessPayload:
        """Check that models (all when omitted) are installed and that Metal works.

        runtime_ready combines the provider's import check with the Metal probe.
        weights and memory describe a run without weights_path. Use check_run
        for one run's arguments.
        """
        with _tool_errors():
            return api.model_readiness(model_ids)

    def check_run(
        ctx: Context[Jobs, object], model_id: str, arguments: dict[str, JsonValue],
    ) -> RunCheck:
        """Check arguments, input and weight paths, NIfTI headers and required shared grids.

        run_ready true means every local check passed, null that something could
        not be checked, false that reason names a blocker. Paths resolve against
        the server root.
        """
        check_paths(arguments)
        with _tool_errors():
            if not restrict_paths:
                return api.check_run_arguments(model_id, arguments, root=root)
            with _jobs(ctx).restricted_request(arguments, stage_outputs=False) as request:
                checked = api.check_run_arguments(
                    model_id, request.arguments, root=request.workspace_root,
                )
                return cast(
                    RunCheck, request.restore_canonical(cast(JsonValue, checked)),
                )

    def runtime_info() -> RuntimeToolPayload:
        """Report the platform, package versions, and MLX Metal availability and device."""

        return {"root": root.as_posix(), **probe_runtime()}

    def run_model(
        ctx: Context[Jobs, object], model_id: str, arguments: dict[str, JsonValue],
    ) -> JobPayload:
        """Check argument binding and Metal, start a worker, and return its job; poll get_job."""
        check_paths(arguments)
        with _tool_errors():
            return api.start_model(_jobs(ctx), model_id, arguments)

    def plan_studies(
        ctx: Context[Jobs, object], model_id: str, directory: str, output_dir: str | None,
    ) -> CohortPlan:
        check_paths({"input_dir": directory, "output_dir": output_dir})
        with _tool_errors():
            if restrict_paths:
                with _jobs(ctx).restricted_access() as restricted:
                    return api.plan_dicom_cohort(
                        model_id, directory, output_dir, root=root,
                        restricted=restricted, supervised=True,
                    )
            return api.plan_dicom_cohort(
                model_id, directory, output_dir, root=root, supervised=True,
            )

    async def discover_cohort(
        ctx: Context[Jobs, object], model_id: str, directory: str,
    ) -> CohortPlan:
        """Inspect nested DICOM folders without writing files. Report missing inputs,
        ambiguous series and incompatible grids per study. Ready means the input
        headers match. Verify anatomy and registration before inference.
        """
        return await to_thread.run_sync(plan_studies, ctx, model_id, directory, None)

    async def prepare_cohort(
        ctx: Context[Jobs, object], model_id: str, directory: str, output_dir: str,
    ) -> CohortPlan:
        """Recheck studies and convert eligible series into a new output directory.

        No inference. Check issues and failed studies. For execution=run_cohort, pass
        cases to run_cohort. For execution=run_model each item is a separate request.
        """
        return await to_thread.run_sync(plan_studies, ctx, model_id, directory, output_dir)

    async def qc_cohort(
        ctx: Context[Jobs, object], cases: list[dict[str, JsonValue]], output_dir: str,
        job_id: str | None = None, role: str = "mask", channel: str | None = None,
        rules: list[_QCRule] | None = None, allow_empty: bool = False,
    ) -> QCReport:
        """Review 3D NIfTI masks and save qc.csv, qc.json and flagged PNGs in a new folder.

        Supply a homogeneous list of image_path and mask_path pairs, or the original
        cases and completed cohort job_id. Choose a channel for image_paths. Rules
        set expectations by label value. Inspect failed cases and review flags.
        """
        check_paths({"cases": cast(list[JsonValue], cases), "output_dir": output_dir})
        jobs = _jobs(ctx)

        def review() -> QCReport:
            job = jobs.get(job_id).to_payload() if job_id is not None else None
            with jobs.restricted_access() if restrict_paths else nullcontext(None) as restricted:
                return api.qc_cohort(
                    cases, output_dir, job=job, role=role, channel=channel, root=root,
                    rules=rules or [], allow_empty=allow_empty, restricted=restricted,
                    supervised=True,
                )

        with _tool_errors(missing="unknown_job"):
            return await to_thread.run_sync(review)

    def run_cohort(
        ctx: Context[Jobs, object],
        model_id: str,
        cases: list[dict[str, JsonValue]],
        preparation: dict[str, JsonValue] | None = None,
        batch_size: int = MAX_COHORT_BATCH_SIZE,
        checkpoint_dir: str | None = None,
        resume: bool = False,
        retry_failed: bool = False,
        csv_path: str | None = None,
    ) -> JobPayload:
        """Run ordered batches of up to 256 cases per load. Poll get_job for progress.

        Supply checkpoint_dir to save each outcome. Resume runs unfinished cases.
        retry_failed also retries saved errors. csv_path exports one row per case.
        Cases can include a unique string case_id.
        """
        prep = preparation or {}
        check_paths({"preparation": prep, "cases": cast(list[JsonValue], cases),
                     "checkpoint_dir": checkpoint_dir, "csv_path": csv_path})
        with _tool_errors():
            return api.start_cohort_job(
                _jobs(ctx), model_id, prep, cases, batch_size=batch_size,
                checkpoint_dir=checkpoint_dir, resume=resume, retry_failed=retry_failed,
                csv_path=csv_path,
            )

    def setup_model(ctx: Context[Jobs, object], model_id: str) -> JobPayload:
        """Download a model's pinned weights as a job and return it; poll get_job.

        Cached weights finish at once. The log tail shows status lines and JSON
        byte events; the result gives the weights_path folder. Models that need
        manual assets are rejected.
        """
        with _tool_errors(invalid="manual_setup"):
            return api.start_setup(_jobs(ctx), model_id)

    def memory_status() -> MemoryStatus:
        """Report this Mac's memory and every MedMLX model run holding it, from any session."""
        return api.memory_status()

    def summarize_output(
        ctx: Context[Jobs, object], path: str, model_id: str | None = None,
        job_id: str | None = None, frame: int = 0,
    ) -> OutputSummary:
        """Report NIfTI intensities or label volumes, or count each label in a PNG mask.

        frame selects a zero-based NIfTI frame.
        job_id supplies names from the run's artifacts for that file. Otherwise model_id
        supplies declared names. names_from reports outputs, declaration or null.
        Images report their value range. Nothing is interpreted.
        """
        check_paths({"output_path": path})
        jobs = _jobs(ctx)
        if job_id is not None:
            with _tool_errors(missing="unknown_job"):
                jobs.get(job_id)
        with _tool_errors():
            if restrict_paths:
                with jobs.restricted_request({"input_path": path}) as request:
                    read_path = cast(str, request.arguments["input_path"])
                    summary = api.summarize_job_output(
                        jobs, path, job_id=job_id, model_id=model_id, frame=frame,
                        _read_path=read_path,
                    )
                    summary["path"] = cast(str, request.canonical_arguments["input_path"])
                    return summary
            return api.summarize_job_output(
                jobs, path, job_id=job_id, model_id=model_id, frame=frame,
            )

    def preview_output(
        ctx: Context[Jobs, object], path: str, image_path: str | None = None,
        model_id: str | None = None, job_id: str | None = None, frame: int = 0,
    ) -> Annotated[CallToolResult, OutputSummary]:
        """Return a NIfTI slice or PNG mask preview, optionally over its source image.

        Masks show the slice with the most labeled voxels, colored by label,
        in radiological orientation (patient right on the image left).
        frame selects a zero-based NIfTI frame.
        job_id supplies output names before model_id supplies declared names.
        names_from reports outputs, declaration or null.
        """
        check_paths({"output_path": path, "image_path": image_path})
        jobs = _jobs(ctx)
        if job_id is not None:
            with _tool_errors(missing="unknown_job"):
                jobs.get(job_id)
        with _tool_errors():
            if restrict_paths:
                with jobs.restricted_request(
                    {"input_path": path, "image_path": image_path},
                ) as request:
                    png, summary = api.preview_job_output_with_summary(
                        jobs,
                        path,
                        job_id=job_id,
                        model_id=model_id, frame=frame,
                        image_path=image_path,
                        _read_path=cast(str, request.arguments["input_path"]),
                        _read_image_path=cast(str | None, request.arguments["image_path"]),
                    )
                    summary["path"] = cast(str, request.canonical_arguments["input_path"])
            else:
                png, summary = api.preview_job_output_with_summary(
                    jobs, path, job_id=job_id, model_id=model_id, frame=frame,
                    image_path=image_path,
                )
        return CallToolResult(
            content=[Image(data=png, format="png").to_image_content(),
                     TextContent(type="text", text=json.dumps(summary))],
            structured_content=summary,
        )

    async def list_dicom_series(
        ctx: Context[Jobs, object], directory: str,
    ) -> dict[str, list[DicomSeries]]:
        """Inspect one folder for modality, acquisition metadata and review notes.

        image_input is null for excluded or conflicting series. suggested_path is a
        proposed conversion destination only. Use list_models(dicom_dir=...) to
        match model inputs by study.
        """
        check_paths({"input_dir": directory})
        with _tool_errors():
            if restrict_paths:
                def _run() -> list[DicomSeries]:
                    with _jobs(ctx).restricted_request({"input_dir": directory}) as request:
                        staged = cast(str, request.arguments["input_dir"])
                        return output_runner.list_dicom_series(staged)

                series = await to_thread.run_sync(_run)
            else:
                series = await to_thread.run_sync(
                    lambda: output_runner.list_dicom_series(directory, root=root),
                )
        return {"series": series}

    async def convert_dicom(
        ctx: Context[Jobs, object], directory: str, output_path: str,
        series_uid: str | None = None,
    ) -> ConvertedSeries:
        """Write one DICOM series as NIfTI (.nii.gz) for model input; never replaces a file.

        series_uid may be omitted when the folder holds one series.
        """
        check_paths({"input_dir": directory, "output_path": output_path})
        with _tool_errors():
            if restrict_paths:
                def _convert() -> ConvertedSeries:
                    with _jobs(ctx).restricted_request(
                        {"input_dir": directory, "output_path": output_path},
                        exclusive_outputs=True,
                    ) as request:
                        converted = output_runner.convert_dicom(
                            cast(str, request.arguments["input_dir"]),
                            cast(str, request.arguments["output_path"]),
                            series_uid=series_uid,
                        )
                        request.publish()
                        converted["output_path"] = cast(
                            str, request.canonical_arguments["output_path"],
                        )
                        return converted

                return await to_thread.run_sync(_convert)
            return await to_thread.run_sync(lambda: output_runner.convert_dicom(
                directory, output_path, series_uid=series_uid, root=root))

    async def get_job(
        ctx: Context[Jobs, object],
        job_id: str,
        wait_seconds: Annotated[
            float,
            Field(ge=0, le=_MAX_WAIT_SECONDS, description="Wait up to this long for the job."),
        ] = 0,
    ) -> JobPayload:
        """Return a job's state, log tail, and its result or error once finished."""

        with _tool_errors(missing="unknown_job"):
            jobs = _jobs(ctx)
            if wait_seconds > 0:
                deadline = anyio.current_time() + wait_seconds
                job = jobs.get(job_id)
                while job.state == "running":
                    remaining = deadline - anyio.current_time()
                    if remaining <= 0:
                        break
                    step = min(_WAIT_SLICE_SECONDS, remaining)
                    job = await to_thread.run_sync(
                        lambda step=step: jobs.get(job_id, wait_seconds=step)
                    )
            else:
                job = jobs.get(job_id)
            return job.to_payload()

    def list_jobs(ctx: Context[Jobs, object]) -> JobListPayload:
        """List the runs started in this MCP session."""

        return {"jobs": [job.to_payload() for job in _jobs(ctx).all()]}

    def cancel_job(ctx: Context[Jobs, object], job_id: str) -> JobPayload:
        """Stop a running job and its child processes."""

        with _tool_errors(missing="unknown_job"):
            return _jobs(ctx).cancel(job_id).to_payload()

    tools: tuple[tuple[Tool, ToolAnnotations], ...] = (
        (list_packages, _READ_ONLY),
        (list_models, _READ_ONLY),
        (list_checkpoints, _READ_ONLY),
        (describe_model, _READ_ONLY),
        (model_readiness, _READ_ONLY),
        (check_run, _READ_ONLY),
        (runtime_info, _READ_ONLY),
        (memory_status, _READ_ONLY),
        (list_dicom_series, _READ_ONLY),
        (convert_dicom, _WRITES),
        (discover_cohort, _READ_ONLY),
        (prepare_cohort, _WRITES),
        (qc_cohort, _WRITES),
        (setup_model, _PREPARES),
        (run_model, _RUNS),
        (run_cohort, _RUNS),
        (get_job, _READ_ONLY),
        (list_jobs, _READ_ONLY),
        (cancel_job, _CANCELS),
        (summarize_output, _READ_ONLY),
        (preview_output, _READ_ONLY),
    )
    for tool, hints in tools:
        server.add_tool(tool, annotations=hints)
    return server


def _jobs(ctx: Context[Jobs, object]) -> Jobs:
    return ctx.request_context.lifespan_context



__all__ = ["build_server"]
