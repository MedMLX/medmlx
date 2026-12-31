"""MCP server for discovered MedMLX models: listing, readiness, and supervised runs."""

from __future__ import annotations

import hmac
import json
import os
import threading
from collections.abc import AsyncGenerator, Callable, Generator
from contextlib import (
    AbstractContextManager,
    asynccontextmanager,
    contextmanager,
    nullcontext,
    suppress,
)
from pathlib import Path
from typing import Annotated, cast
from uuid import uuid4

import anyio
from anyio import to_thread
from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.utilities.types import Image
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from medmlx_core.declarations import ImageInput
from pydantic import Field, with_config

from medmlx import __version__, api, dicom_cohort, output_runner, outputs
from medmlx.jobs import Jobs, latest_job_progress
from medmlx.payloads import (
    MAX_COHORT_BATCH_SIZE,
    CheckpointListPayload,
    CohortPlan,
    CompactModelListItem,
    ConvertedSeries,
    DicomSeries,
    EvaluationLabel,
    EvaluationReport,
    ExportedDicomSeg,
    JobPayload,
    JobSummaryListPayload,
    JsonValue,
    MemoryStatus,
    ModelDescription,
    ModelListItem,
    ModelListPagePayload,
    OutputSummary,
    PackageListPayload,
    QCReport,
    QCRule,
    ReadinessPayload,
    RecommendationPayload,
    RunCheck,
    RuntimeToolPayload,
    SegmentAlgorithmType,
    SessionClosePayload,
    SessionPayload,
    SessionStepPayload,
    WorkerError,
)
from medmlx.pet import PetUnits
from medmlx.probe import runtime_info as probe_runtime
from medmlx.restricted import RestrictedRequest, RestrictedSessionWorkspace

_MAX_WAIT_SECONDS = 60.0
_WAIT_SLICE_SECONDS = 0.25
_READINESS_PAGE = 15
_COMPACT_OMIT_KEYS = frozenset({
    "run", "readiness", "entry_point", "package", "version", "cohort", "train",
})


@with_config(extra="forbid")
class _AvailableImage(ImageInput):
    """Reject misspelled scan attributes before MCP can discard them."""


@with_config(extra="forbid", strict=True)
class _QCRule(QCRule):
    """Accept only explicit, correctly typed label expectations."""


@with_config(extra="forbid", strict=True)
class _EvaluationLabel(EvaluationLabel):
    """Accept only complete, correctly typed structures."""


_INSTRUCTIONS = """\
MedMLX runs medical imaging models natively on this Mac with MLX and Metal. It is
research software: outputs require human review and are not for clinical use.
Workflow: recommend_models or list_models -> describe_model (parameters,
example_arguments, labels and provider instructions) -> convert_dicom for DICOM folders
(list_dicom_series first if several series) -> setup_model when weights are uncached ->
check_run -> run_model, run_cohort, or open_session/session_step/close_session ->
get_job until terminal -> summarize_output, preview_output, or export_dicom_seg.
For nested DICOM studies, start with discover_cohort and review missing inputs,
candidate series and grid errors. prepare_cohort converts eligible studies into
a new directory. Use its execution field to select run_model or run_cohort.
After a segmentation cohort, pass the original cases and completed job_id to
qc_cohort for measurements, a CSV and overlays of flagged cases.
For a folder of NIfTI scans, list_cases builds the cases for run_cohort.
evaluate_cohort scores masks against reference masks (Dice, surface distances).
To follow a patient over time, run compare-scans on a baseline and follow-up scan.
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
Jobs: get_job waits 30 seconds by default (up to 60 seconds, or 0 for an instant
poll). In stdio mode, disconnecting cancels active workers; use
`medmlx serve --http` (default port 8766) when runs must persist across disconnects.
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
    "unknown_job": "Call list_jobs for jobs this server started.",
    "unknown_session": "Call open_session to start a stateful model session.",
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
        hint = getattr(error, "hint", None)
        resolved_hint = hint if isinstance(hint, str) and hint else _HINTS.get(code)
        suffix = f"\nNext: {resolved_hint}" if resolved_hint else ""
        raise ToolError(f"{code}: {message}{suffix}") from error


class _StaticTokenVerifier:
    """Verify HTTP bearer tokens against one local secret."""

    def __init__(self, expected: str, *, resource: str) -> None:
        self._expected = expected.encode("utf-8")
        self._resource = resource

    async def verify_token(self, token: str) -> AccessToken | None:
        if not hmac.compare_digest(token.encode("utf-8"), self._expected):
            return None
        return AccessToken(
            token=token,
            client_id="medmlx-local",
            scopes=[],
            resource=self._resource,
        )


def _staged_path(request: RestrictedRequest | None, key: str) -> str | None:
    """Read a path from staging when restricted, requiring its key to be present."""
    return None if request is None else cast(str, request.arguments[key])


def build_server(
    root: Path,
    *,
    restrict_paths: bool = False,
    http_token: str | None = None,
    http_port: int | None = None,
) -> MCPServer[Jobs]:
    """Build the MCP server whose runs use ``root`` as working directory.

    With ``restrict_paths``, run checks and runs reject path arguments,
    outputs included, that resolve outside ``root``. Runners can still read
    their own managed caches. When ``http_token`` and ``http_port`` are given,
    HTTP requests require ``Authorization: Bearer <http_token>``.
    """

    token_verifier: TokenVerifier | None = None
    auth: AuthSettings | None = None
    if http_token is not None or http_port is not None:
        if not http_token:
            raise ValueError("http_token must be non-empty when configuring HTTP auth")
        if http_port is None or isinstance(http_port, bool) or not 1 <= http_port <= 65535:
            raise ValueError("http_port must be an integer between 1 and 65535")
        resource_url = f"http://127.0.0.1:{http_port}/mcp"
        token_verifier = _StaticTokenVerifier(http_token, resource=resource_url)
        auth = AuthSettings.model_validate({
            "issuer_url": f"http://127.0.0.1:{http_port}",
            "resource_server_url": resource_url,
            "validate_token_resource": True,
        })

    expanded_root = root.expanduser()
    root = expanded_root.resolve()
    requested_root = (
        Path(os.path.abspath(expanded_root))
        if ".." not in expanded_root.parts
        else root
    )

    def check_paths(arguments: dict[str, JsonValue] | None) -> None:
        if restrict_paths and arguments and (outside := api.paths_outside(arguments, root)):
            raise _failure(
                "path_outside_root", "Paths outside the server root: " + ", ".join(outside),
            )

    def output_request(
        jobs: Jobs, arguments: dict[str, JsonValue], *, exclusive_outputs: bool = False,
    ) -> AbstractContextManager[RestrictedRequest | None]:
        """Keep staged inputs and publication targets alive for a restricted output call."""
        if restrict_paths:
            return jobs.restricted_request(arguments, exclusive_outputs=exclusive_outputs)
        return nullcontext()

    sessions: dict[str, api.ModelSession] = {}
    session_workspaces: dict[str, RestrictedSessionWorkspace] = {}
    sessions_lock = threading.Lock()

    def _cancel_all_sessions() -> None:
        # Cancel instead of closing: close waits for the session lock, which an
        # abandoned session_step holds until its worker stops. Cancel stops the
        # worker first, so shutdown fits in a stdio client's grace period.
        with sessions_lock:
            active = list(sessions.values())
            workspaces = list(session_workspaces.values())
            sessions.clear()
            session_workspaces.clear()
        for session in active:
            with suppress(Exception):
                session.cancel()
        for workspace in workspaces:
            with suppress(Exception):
                workspace.close()

    @asynccontextmanager
    async def lifespan(_server: MCPServer[Jobs]) -> AsyncGenerator[Jobs]:
        """Own one job supervisor per server session; on exit, cancel its running workers."""
        jobs = Jobs(root, restrict_paths=restrict_paths, root_aliases=(requested_root,))
        try:
            yield jobs
        finally:
            await to_thread.run_sync(_cancel_all_sessions)
            await to_thread.run_sync(jobs.close)

    server: MCPServer[Jobs] = MCPServer(
        "medmlx",
        version=__version__,
        instructions=_INSTRUCTIONS.format(
            root=root, paths=_PATHS_RESTRICTED if restrict_paths else _PATHS_OPEN,
        ),
        lifespan=lifespan,
        token_verifier=token_verifier,
        auth=auth,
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
        fits_memory: bool | None = None, cached: bool | None = None,
        trainable: bool | None = None,
        limit: Annotated[int, Field(ge=1, le=200)] = 25,
        offset: Annotated[int, Field(ge=0)] = 0,
        verbose: bool = False,
    ) -> ModelListPagePayload:
        """Find installed models by task, family, clinical query, inputs, memory or cache.

        Returns paginated compact rows (default 25 per page) with total_count, offset
        and has_more; pass verbose=True to include internal provider dispatch fields.
        query expands clinical synonyms (e.g. xray/cxr, renal, hepatic, hcc, cardiac,
        brain, interactive) and ranks relevant matches ahead of synthetic generators.
        Use output_label for a complete declared label name. Pass available_inputs or
        dicom_dir (inspected recursively by study) to match declared input requirements.
        """
        series = None
        if dicom_dir is not None:
            if available_inputs is not None:
                raise _failure("invalid_arguments", "Choose either dicom_dir or available_inputs")
            series = (await list_dicom_series(ctx, dicom_dir, recursive=True))["series"]
        with _tool_errors():
            full = await to_thread.run_sync(lambda: api.list_models(
                task, family, query=query, output_label=output_label, cohort=cohort,
                modality=modality,
                available_inputs=list(available_inputs) if available_inputs is not None else None,
                dicom_series=series,
                fits_memory=fits_memory, cached=cached, trainable=trainable,
            ))
        all_models = full["models"]
        total_count = len(all_models)
        page = all_models[offset : offset + limit]
        has_more = offset + len(page) < total_count
        models_out: list[CompactModelListItem] | list[ModelListItem] = (
            page if verbose else [_compact_model(row) for row in page]
        )
        payload: ModelListPagePayload = {
            "models": models_out,
            "total_count": total_count,
            "offset": offset,
            "has_more": has_more,
            "discovery_errors": full["discovery_errors"],
            "discovery_warnings": full["discovery_warnings"],
        }
        if "dicom_series" in full:
            payload["dicom_series"] = full["dicom_series"]
        if "unmatched_inputs" in full:
            payload["unmatched_inputs"] = full["unmatched_inputs"]
        return payload

    async def recommend_models(
        ctx: Context[Jobs, object],
        goal: str,
        modality: str | None = None,
        available_inputs: list[_AvailableImage] | None = None,
        dicom_dir: str | None = None,
        task: str | None = None,
        fits_memory: bool = False,
        cached_only: bool = False,
        limit: Annotated[int, Field(ge=1, le=25)] = 5,
    ) -> RecommendationPayload:
        """Rank installed models for a plain-English clinical goal, inputs and memory.

        Pass available_inputs or dicom_dir (inspected recursively by study) to filter by scans.
        """
        series = None
        if dicom_dir is not None:
            if available_inputs is not None:
                raise _failure("invalid_arguments", "Choose either dicom_dir or available_inputs")
            series = (await list_dicom_series(ctx, dicom_dir, recursive=True))["series"]
        with _tool_errors():
            return await to_thread.run_sync(lambda: api.recommend_models(
                goal,
                modality=modality,
                available_inputs=list(available_inputs) if available_inputs is not None else None,
                dicom_series=series,
                task=task,
                fits_memory=fits_memory,
                cached_only=cached_only,
                limit=limit,
            ))

    def list_checkpoints(model_id: str | None = None) -> CheckpointListPayload:
        """List checkpoint source references and channel order; no downloads or qualification."""
        return api.list_checkpoints(model_id)

    def describe_model(model_id: str) -> ModelDescription:
        """Return a model's declaration and provider-authored guidance, not validation."""
        with _tool_errors():
            return api.describe_model(model_id)

    def model_readiness(
        model_ids: list[str] | None = None,
        limit: Annotated[int | None, Field(ge=1, le=200)] = None,
        offset: Annotated[int, Field(ge=0)] = 0,
        only_unready: bool = False,
        full: bool = False,
    ) -> ReadinessPayload:
        """Check that installed models and Metal work without running inference.

        When model_ids is omitted and full is False, returns an aggregate summary plus
        a paginated slice (15 models per page by default) instead of a full dump.
        Pass only_unready=True to list blocked models or full=True for every row.
        """
        with _tool_errors():
            if limit is None and not full and not model_ids:
                limit = _READINESS_PAGE
            return api.model_readiness(
                model_ids, limit=limit, offset=offset, only_unready=only_unready,
            )

    def check_run(
        ctx: Context[Jobs, object], model_id: str, arguments: dict[str, JsonValue],
    ) -> RunCheck:
        """Check arguments, input and weight paths, NIfTI/DICOM headers and required shared grids.

        Image inputs may be DICOM series folders; pass series_uid inside arguments
        when a folder holds several series. run_ready true means every local check
        passed, null that something could not be checked, false that reason names a
        blocker. Paths resolve against the server root.
        """
        check_paths(arguments)
        with _tool_errors():
            if not restrict_paths:
                return api.check_run_arguments(model_id, arguments, root=root)
            with _jobs(ctx).restricted_request(arguments, stage_outputs=False) as request:
                checked = api.check_run_arguments(
                    model_id, request.arguments, root=request.workspace_root,
                    _inspect_dicom=False,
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
        """Check argument binding and Metal, start a worker, and return its job; poll get_job.

        Image inputs may be DICOM series folders (pass series_uid inside arguments when
        a folder holds several series); segmentation runs from DICOM also write seg.dcm
        beside the mask and include it under outputs.dicom_seg.
        """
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

    async def list_cases(
        arguments: dict[str, JsonValue], skip_incomplete: bool = False,
    ) -> dict[str, list[dict[str, JsonValue]]]:
        """List one cohort case for each file or folder that fits a {case} pattern.

        Write one run's arguments with {case} in place of the case name, such as
        {"image_path": "scans/{case}.nii.gz", "output_dir": "results/{case}"}. Pass the
        returned cases to run_cohort. A case that lacks an input file raises an error
        unless skip_incomplete is true.
        """
        check_paths(arguments)

        def find() -> dict[str, list[dict[str, JsonValue]]]:
            found = api.list_cases(
                arguments, root=root, skip_incomplete=skip_incomplete,
                restrict_paths=restrict_paths,
            )
            check_paths({"cases": cast(list[JsonValue], found)})
            return {"cases": found}

        with _tool_errors():
            return await to_thread.run_sync(find)

    async def evaluate_cohort(
        ctx: Context[Jobs, object], cases: list[dict[str, JsonValue]], output_dir: str,
        reference: str | None = None, job_id: str | None = None, role: str = "mask",
        labels: list[_EvaluationLabel] | None = None, tolerance_mm: float = 2.0,
    ) -> EvaluationReport:
        """Score 3D NIfTI masks against reference masks and save CSV and JSON in a new folder.

        Supply mask_path and reference_path per case, or the original cases, the completed
        cohort job_id and reference, a pattern such as "labels/{case}.nii.gz". Use labels
        when the masks number structures differently. Reports Dice, precision, sensitivity,
        surface distances in mm, surface Dice at tolerance_mm and volume differences.
        """
        check_paths({"cases": cast(list[JsonValue], cases), "output_dir": output_dir,
                     "reference_path": reference})
        jobs = _jobs(ctx)

        def evaluate() -> EvaluationReport:
            job = jobs.get(job_id).to_payload() if job_id is not None else None
            with jobs.restricted_access() if restrict_paths else nullcontext(None) as restricted:
                return api.evaluate_cohort(
                    cases, output_dir, reference=reference, job=job, role=role,
                    labels=labels or [], tolerance_mm=tolerance_mm, root=root,
                    restricted=restricted, supervised=True,
                )

        with _tool_errors(missing="unknown_job"):
            return await to_thread.run_sync(evaluate)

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
        Cases can include a unique string case_id and optional series_uid when an
        image input is a multi-series DICOM folder.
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

    async def summarize_output(
        ctx: Context[Jobs, object], path: str, model_id: str | None = None,
        job_id: str | None = None, frame: int = 0, image_path: str | None = None,
    ) -> OutputSummary:
        """Report NIfTI intensities or label volumes, or count each label in a PNG mask.

        Supply image_path for a 3D NIfTI label mask on a matching grid to include per-label
        ROI intensity stats (mean/median/std/iqr/p5/p95), 3D bbox, centroid, equivalent
        diameter and axial longest diameter. frame selects a zero-based NIfTI frame.
        """
        check_paths({"output_path": path, "image_path": image_path})
        jobs = _jobs(ctx)
        if job_id is not None:
            with _tool_errors(missing="unknown_job"):
                await to_thread.run_sync(jobs.get, job_id)

        def _summarize() -> OutputSummary:
            stage_args: dict[str, JsonValue] = {"input_path": path}
            if image_path is not None:
                stage_args["image_path"] = image_path
            with output_request(jobs, stage_args) as request:
                summary = api.summarize_job_output(
                    jobs, path, job_id=job_id, model_id=model_id, frame=frame,
                    image_path=image_path, _read_path=_staged_path(request, "input_path"),
                    _read_image_path=None if image_path is None else _staged_path(
                        request, "image_path",
                    ),
                )
                if request is not None:
                    summary["path"] = cast(str, request.canonical_arguments["input_path"])
                return summary

        with _tool_errors():
            return await to_thread.run_sync(_summarize)

    async def preview_output(
        ctx: Context[Jobs, object], path: str, image_path: str | None = None,
        model_id: str | None = None, job_id: str | None = None, frame: int = 0,
        axis: outputs.PreviewAxis = "axial", slice_index: int | None = None,
        montage: int | None = None, window: str | list[float] | None = None,
        focus_label: int | None = None, grid_overlay: bool = False,
    ) -> CallToolResult:
        """Return a NIfTI slice, montage or orthoview preview (or PNG mask), with its summary.

        axis selects axial, coronal, sagittal or orthoview. slice_index picks one canonical
        slice; montage tiles 2..25 evenly spaced slices. window accepts soft_tissue, lung,
        bone, brain, liver or [low, high]. focus_label isolates one label; grid_overlay draws
        a millimeter reference grid.
        """
        check_paths({"output_path": path, "image_path": image_path})
        jobs = _jobs(ctx)
        if job_id is not None:
            with _tool_errors(missing="unknown_job"):
                await to_thread.run_sync(jobs.get, job_id)

        def _preview() -> tuple[bytes, OutputSummary]:
            with output_request(jobs, {"input_path": path, "image_path": image_path}) as request:
                png, summary = api.preview_job_output_with_summary(
                    jobs, path, job_id=job_id, model_id=model_id, frame=frame,
                    image_path=image_path, axis=axis, slice_index=slice_index, montage=montage,
                    window=window, focus_label=focus_label, grid_overlay=grid_overlay,
                    _read_path=_staged_path(request, "input_path"),
                    _read_image_path=None if image_path is None else _staged_path(
                        request, "image_path",
                    ),
                )
                if request is not None:
                    summary["path"] = cast(str, request.canonical_arguments["input_path"])
                return png, summary

        with _tool_errors():
            png, summary = await to_thread.run_sync(_preview)
        return CallToolResult(
            content=[Image(data=png, format="png").to_image_content(),
                     TextContent(type="text", text=json.dumps(summary))],
        )

    async def list_dicom_series(
        ctx: Context[Jobs, object], directory: str, recursive: bool = False,
    ) -> dict[str, list[DicomSeries]]:
        """Inspect a DICOM folder (or nested folders with recursive=True) for series metadata.

        Each row reports modality, acquisition metadata and review notes; recursive
        listings also include each series's folder. image_input is null for excluded
        or conflicting series. suggested_path is a proposed conversion destination
        only. Use list_models(dicom_dir=...) to match model inputs by study.
        """
        check_paths({"input_dir": directory})
        with _tool_errors():
            if recursive:
                if restrict_paths:
                    def _run_recursive() -> list[DicomSeries]:
                        with _jobs(ctx).restricted_access() as restricted:
                            return dicom_cohort.list_series(
                                directory, root=root, restricted=restricted, supervised=True,
                            )

                    series = await to_thread.run_sync(_run_recursive)
                else:
                    series = await to_thread.run_sync(
                        lambda: dicom_cohort.list_series(directory, root=root, supervised=True),
                    )
            elif restrict_paths:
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
        series_uid: str | None = None, pet_units: PetUnits = "suv",
    ) -> ConvertedSeries:
        """Write one DICOM series as NIfTI (.nii.gz) for model input; never replaces a file.

        series_uid may be omitted when the folder holds one series. PET in Bq/mL is written
        as body-weight SUV, or refused when a header it needs is missing. pet_units="source"
        keeps the stored values.
        """
        arguments: dict[str, JsonValue] = {"input_dir": directory, "output_path": output_path}
        check_paths(arguments)

        def _convert() -> ConvertedSeries:
            with output_request(_jobs(ctx), arguments, exclusive_outputs=True) as request:
                paths = arguments if request is None else request.arguments
                converted = output_runner.convert_dicom(
                    cast(str, paths["input_dir"]), cast(str, paths["output_path"]),
                    series_uid=series_uid, root=root if request is None else None,
                    pet_units=pet_units,
                )
                if request is not None:
                    request.publish()
                    converted["output_path"] = cast(str, request.canonical_arguments["output_path"])
                return converted

        with _tool_errors():
            return await to_thread.run_sync(_convert)

    async def export_dicom_seg(
        ctx: Context[Jobs, object],
        mask_path: str,
        dicom_dir: str,
        output_path: str,
        series_uid: str | None = None,
        model_id: str | None = None,
        job_id: str | None = None,
        series_description: str | None = None,
        algorithm_type: SegmentAlgorithmType | None = None,
    ) -> ExportedDicomSeg:
        """Export a 3D NIfTI mask as a bit-packed BINARY DICOM SEG (.dcm); never replaces a file.

        The mask must match the source DICOM series voxel-for-voxel in physical space without
        resampling. Pass job_id for this run's label names, or model_id for declared names.
        algorithm_type defaults to AUTOMATIC with an explicit model_id or when the mask matches
        a completed job output from a known segmenter. It defaults to MANUAL otherwise.
        series_uid may be omitted when dicom_dir holds one series.
        """
        check_paths({"mask_path": mask_path, "input_dir": dicom_dir, "output_path": output_path})
        jobs = _jobs(ctx)
        if job_id is not None:
            with _tool_errors(missing="unknown_job"):
                await to_thread.run_sync(jobs.get, job_id)

        def _export() -> ExportedDicomSeg:
            if not Path(output_path).name.lower().endswith(".dcm"):
                raise ValueError("output_path must end in .dcm")
            with output_request(
                jobs, {"input_path": mask_path, "input_dir": dicom_dir, "output_path": output_path},
                exclusive_outputs=True,
            ) as request:
                exported = api.export_job_dicom_seg(
                    jobs, mask_path, dicom_dir, output_path,
                    job_id=job_id, model_id=model_id, series_uid=series_uid,
                    series_description=series_description, algorithm_type=algorithm_type,
                    _read_mask_path=_staged_path(request, "input_path"),
                    _read_dicom_dir=_staged_path(request, "input_dir"),
                    _write_output_path=_staged_path(request, "output_path"),
                )
                if request is not None:
                    request.publish()
                    exported["output_path"] = cast(str, request.canonical_arguments["output_path"])
                return exported

        with _tool_errors():
            return await to_thread.run_sync(_export)

    async def get_job(
        ctx: Context[Jobs, object],
        job_id: str,
        wait_seconds: Annotated[
            float,
            Field(ge=0, le=_MAX_WAIT_SECONDS, description="Wait up to this long for the job."),
        ] = 30,
    ) -> JobPayload:
        """Return a job's state, log tail, and its result or error once finished."""

        with _tool_errors(missing="unknown_job"):
            jobs = _jobs(ctx)
            last_progress: tuple[float, float | None, str | None] | None = None
            last_sent: float | None = None

            async def _emit_progress(control_dir: Path) -> None:
                nonlocal last_progress, last_sent
                current = await to_thread.run_sync(latest_job_progress, control_dir)
                if current is None or current == last_progress:
                    return
                last_progress = current
                progress, total, message = current
                if last_sent is not None and progress <= last_sent:
                    # MCP requires every notification's progress to exceed the last.
                    # A new phase can restart lower (download bytes, then stage
                    # counts), so continue from the last value and move this phase's
                    # position into the message.
                    position = f"{progress:g}" if total is None else f"{progress:g}/{total:g}"
                    message = f"{message or 'progress'} ({position})"
                    progress, total = last_sent + 1, None
                last_sent = progress
                await ctx.report_progress(progress=progress, total=total, message=message)

            # Jobs.get can wait on the supervisor lock, which restricted staging and
            # publication hold while copying files, so keep it off the event loop.
            deadline = anyio.current_time() + wait_seconds
            job = await to_thread.run_sync(jobs.get, job_id)
            if wait_seconds > 0:
                await _emit_progress(job.control_dir)
                while job.state == "running":
                    remaining = deadline - anyio.current_time()
                    if remaining <= 0:
                        break
                    step = min(_WAIT_SLICE_SECONDS, remaining)
                    job = await to_thread.run_sync(
                        lambda step=step: jobs.get(job_id, wait_seconds=step)
                    )
                    await _emit_progress(job.control_dir)
            return job.to_payload()

    def list_jobs(ctx: Context[Jobs, object]) -> JobSummaryListPayload:
        """List summary status for jobs this server started; call get_job for full results."""

        return {"jobs": [job.to_summary_payload() for job in _jobs(ctx).all()]}

    def cancel_job(ctx: Context[Jobs, object], job_id: str) -> JobPayload:
        """Stop a running job and its child processes."""

        with _tool_errors(missing="unknown_job"):
            return _jobs(ctx).cancel(job_id).to_payload()

    async def open_session(
        ctx: Context[Jobs, object],
        model_id: str,
        preparation: dict[str, JsonValue] | None = None,
        idle_timeout_seconds: Annotated[
            float,
            Field(gt=0, le=3600, description="Auto-unload after this many idle seconds."),
        ] = 300.0,
    ) -> SessionPayload:
        """Load a cohort-capable model once and keep it resident for interactive session_step calls.

        Auto-unloads and releases GPU memory after idle_timeout_seconds without activity.
        Call close_session when finished.
        """
        prep = preparation or {}
        check_paths({"preparation": prep})
        jobs = _jobs(ctx)
        session_id = uuid4().hex[:12]
        workspace = jobs.new_session_workspace() if restrict_paths else None
        if workspace is not None:
            with sessions_lock:
                session_workspaces[session_id] = workspace

        def _drop() -> None:
            with sessions_lock:
                sessions.pop(session_id, None)
                stale_workspace = session_workspaces.pop(session_id, None)
            if stale_workspace is not None:
                with suppress(Exception):
                    stale_workspace.close()

        def _open() -> api.ModelSession:
            # Jobs stages preparation paths in the worker's own mirror for the session's
            # lifetime; pass root paths, since it rejects paths already staged elsewhere.
            return api.open_session_in_jobs(
                jobs,
                model_id,
                preparation=prep,
                idle_timeout_seconds=idle_timeout_seconds,
                owns_jobs=False,
                on_close=_drop,
            )

        try:
            with _tool_errors():
                session = await to_thread.run_sync(_open)
        except BaseException:
            _drop()
            raise
        with sessions_lock:
            if session.closed:
                stale_workspace = session_workspaces.pop(session_id, None)
            else:
                sessions[session_id] = session
                stale_workspace = None
        if stale_workspace is not None:
            with suppress(Exception):
                stale_workspace.close()
        return {
            "session_id": session_id,
            "job_id": session.job_id,
            "model_id": session.model_id,
            "load_seconds": round(session.load_seconds, 4),
            "methods": list(session.methods),
            "idle_timeout_seconds": session.idle_timeout_seconds,
        }

    async def session_step(
        ctx: Context[Jobs, object],
        session_id: str,
        method: str = "run",
        arguments: dict[str, JsonValue] | None = None,
    ) -> SessionStepPayload:
        """Invoke a named method (run, refine, set_image, add_prompt, propagate, chat, reset)."""
        step_args = arguments or {}
        check_paths(step_args)
        with sessions_lock:
            session = sessions.get(session_id)
            workspace = session_workspaces.get(session_id)
        if session is None or (restrict_paths and workspace is None):
            raise _failure("unknown_session", f"Unknown or expired session_id {session_id!r}")
        jobs = _jobs(ctx)

        def _invoke_step() -> SessionStepPayload:
            if restrict_paths:
                assert workspace is not None
                with jobs.restricted_session_step(workspace, step_args) as request:
                    case = session.step(method, **request.arguments)
                    result_value = case.result
                    error_value = case.error
                    if case.ok:
                        request.publish()
                        result_value = request.restore_result(result_value)
                    elif error_value is not None:
                        error_value = cast(
                            WorkerError,
                            request.restore_result(cast(JsonValue, error_value)),
                        )
            else:
                case = session.step(method, **step_args)
                result_value = case.result
                error_value = case.error
            payload: SessionStepPayload = {
                "session_id": session_id,
                "method": method,
                "index": case.index,
                "ok": case.ok,
            }
            if case.ok:
                payload["result"] = result_value
                if case.stage_seconds:
                    payload["stage_seconds"] = case.stage_seconds
                if case.outputs_error is not None:
                    payload["outputs_error"] = case.outputs_error
            else:
                payload["error"] = error_value
            return payload

        with _tool_errors(missing="unknown_session"):
            # A step can run for minutes, and the transport cancels this handler on
            # disconnect. Abandon the thread so shutdown can start; it ends once
            # lifespan teardown cancels the session's worker. A step the client
            # cancels still finishes in the background and holds the session.
            return await to_thread.run_sync(_invoke_step, abandon_on_cancel=True)

    async def close_session(
        ctx: Context[Jobs, object], session_id: str,
    ) -> SessionClosePayload:
        """Close a resident model session and release its GPU memory immediately."""
        del ctx
        with sessions_lock:
            session = sessions.pop(session_id, None)
            workspace = session_workspaces.pop(session_id, None)
        if session is None:
            if workspace is not None:
                with suppress(Exception):
                    workspace.close()
            raise _failure("unknown_session", f"Unknown or expired session_id {session_id!r}")
        try:
            with _tool_errors(missing="unknown_session"):
                await to_thread.run_sync(session.close)
        finally:
            if workspace is not None:
                with suppress(Exception):
                    await to_thread.run_sync(workspace.close)
        return {"session_id": session_id, "model_id": session.model_id, "closed": True}

    tools: tuple[tuple[Tool, ToolAnnotations], ...] = (
        (list_packages, _READ_ONLY),
        (list_models, _READ_ONLY),
        (recommend_models, _READ_ONLY),
        (list_checkpoints, _READ_ONLY),
        (describe_model, _READ_ONLY),
        (model_readiness, _READ_ONLY),
        (check_run, _READ_ONLY),
        (runtime_info, _READ_ONLY),
        (memory_status, _READ_ONLY),
        (list_dicom_series, _READ_ONLY),
        (convert_dicom, _WRITES),
        (export_dicom_seg, _WRITES),
        (discover_cohort, _READ_ONLY),
        (prepare_cohort, _WRITES),
        (qc_cohort, _WRITES),
        (list_cases, _READ_ONLY),
        (evaluate_cohort, _WRITES),
        (setup_model, _PREPARES),
        (run_model, _RUNS),
        (run_cohort, _RUNS),
        (open_session, _RUNS),
        (session_step, _RUNS),
        (close_session, _CANCELS),
        (get_job, _READ_ONLY),
        (list_jobs, _READ_ONLY),
        (cancel_job, _CANCELS),
        (summarize_output, _READ_ONLY),
        (preview_output, _READ_ONLY),
    )
    for tool, hints in tools:
        server.add_tool(tool, annotations=hints, structured_output=False)

    @server.resource(
        "medmlx://models",
        name="models",
        title="MedMLX Model Catalog",
        description="Compact list of installed MedMLX models ordered by model ID.",
        mime_type="application/json",
    )
    def models_resource() -> str:
        models = api.list_models()["models"]
        return json.dumps({
            "models": [_compact_model(row) for row in models],
            "total_count": len(models),
        })

    @server.resource(
        "medmlx://models/{model_id}",
        name="model_description",
        title="MedMLX Model Description",
        description="Parameters, labels, input requirements, and instructions for one model.",
        mime_type="application/json",
    )
    def model_resource(model_id: str) -> str:
        with _tool_errors():
            return json.dumps(api.describe_model(model_id))

    @server.resource(
        "medmlx://jobs/{job_id}",
        name="job_status",
        title="MedMLX Job Record",
        description="Current status, progress, log tail, and result for a session job.",
        mime_type="application/json",
    )
    def job_resource(job_id: str, ctx: Context[Jobs, object]) -> str:
        with _tool_errors(missing="unknown_job"):
            return json.dumps(_jobs(ctx).get(job_id).to_payload())

    @server.prompt(
        name="segment-ct",
        title="Segment CT Anatomy",
        description=(
            "Find the right CT segmentation model, validate inputs, run, and inspect outputs."
        ),
    )
    def segment_ct_prompt(image_path: str, anatomy: str = "abdominal organs") -> str:
        return (
            f"Segment {anatomy} on CT image `{image_path}` with MedMLX:\n"
            f"1. Call `recommend_models` for goal=\"segment {anatomy} on CT\".\n"
            "2. Call `describe_model` on the top candidate and inspect `input_requirements` "
            "and `labels`.\n"
            f"3. Call `check_run` with image_path=`{image_path}` and a fresh `output_dir`.\n"
            "4. Call `run_model`, wait via `get_job`, then summarize and render a preview PNG "
            "with `summarize_output` and `preview_output`."
        )

    @server.prompt(
        name="measure-organ",
        title="Clinical 3D Volumetry & Indices",
        description=(
            "Run MedMLX clinical volumetry presets "
            "(liver, kidneys, spleen, prostate, hemorrhage, effusion)."
        ),
    )
    def measure_organ_prompt(preset: str, input_path: str, image_path: str = "") -> str:
        extra = f" and matching image `{image_path}`" if image_path else ""
        return (
            f"Run 3D volumetry with preset `{preset}` on `{input_path}`{extra}:\n"
            "1. Call `describe_model` for `measure` to review preset rules "
            "(`prostate`, `kidneys`, `hemorrhage`, `effusion`, `spleen`, `liver`) "
            "and clinical parameters (`psa`, `height_cm`).\n"
            "2. Call `check_run` on `measure` with a fresh `output_dir`, then "
            "`run_model` and `get_job`.\n"
            "3. Review `measurements.json`, `measurements.csv`, and `report.txt`, "
            "and use `export_dicom_seg` if a source DICOM series is present."
        )

    @server.prompt(
        name="prepare-cohort",
        title="Discover & Run DICOM Cohort",
        description=(
            "Inspect nested DICOM studies, convert eligible cases, run batch inference, "
            "and run QC."
        ),
    )
    def prepare_cohort_prompt(model_id: str, dicom_dir: str, output_dir: str) -> str:
        return (
            f"Process DICOM cohort `{dicom_dir}` with `{model_id}`:\n"
            f"1. Call `discover_cohort` for `model_id={model_id}` and "
            f"`directory={dicom_dir}` and review missing series, ambiguity, and grid errors.\n"
            f"2. Call `prepare_cohort` into `{output_dir}` and inspect `execution` "
            "(`run_cohort` vs `run_model`).\n"
            "3. Run inference with `checkpoint_dir` and `csv_path`, wait via `get_job`, "
            "then run `qc_cohort`."
        )

    @server.prompt(
        name="review-mask",
        title="Review Segmentation Mask",
        description="Quantify label volumes, ROI intensities, and render a preview overlay PNG.",
    )
    def review_mask_prompt(mask_path: str, image_path: str = "", model_id: str = "") -> str:
        overlay = f" overlaid on `{image_path}`" if image_path else ""
        model_hint = f" using label names from `{model_id}`" if model_id else ""
        return (
            f"Review segmentation mask `{mask_path}`{overlay}{model_hint}:\n"
            "1. Call `summarize_output` (pass `job_id` or `model_id`, and `image_path` "
            "if available).\n"
            "2. Call `preview_output` (`axis=\"orthoview\"` or `montage=6` with an "
            "appropriate CT `window`).\n"
            "3. Check voxel counts, volumes in mL, and label alignment before downstream use."
        )

    @server.prompt(
        name="register-scans",
        title="Deformable 3D Registration",
        description=(
            "Choose between multigradicon (cross-modality) and unigradicon "
            "(same-modality) registration."
        ),
    )
    def register_scans_prompt(
        moving_path: str, fixed_path: str, multimodal: bool = True,
    ) -> str:
        chosen = "multigradicon" if multimodal else "unigradicon"
        return (
            f"Register `{moving_path}` to `{fixed_path}`:\n"
            f"1. Call `describe_model` for `{chosen}` (`multigradicon` for CT<->MRI; "
            "`unigradicon` for same-modality CT/CT or MRI/MRI).\n"
            "2. Call `check_run`, then `run_model` and `get_job`, and inspect the warped "
            "image with `preview_output`."
        )

    @server.prompt(
        name="radiomics-workflow",
        title="CT Segmentation & Radiomics",
        description="Segment target structures and extract native MLX ROI radiomics tables.",
    )
    def radiomics_workflow_prompt(image_path: str, structures: str = "spleen, liver") -> str:
        return (
            f"Extract CT radiomics for `{structures}` from `{image_path}`:\n"
            "1. Call `describe_model` on `segment-radiomics` (or inspect "
            "`totalsegmentator` + `mlxradiomics`).\n"
            f"2. Call `check_run` for `segment-radiomics` with `image_path={image_path}` "
            "and a fresh `output_dir`, then `run_model` and wait via `get_job`.\n"
            "3. Verify structure labels in `preview_output` before accepting `features.csv`."
        )

    return server


def _compact_model(row: ModelListItem) -> CompactModelListItem:
    """Drop internal provider dispatch strings and expose booleans in compact list_models rows."""
    compact: dict[str, object] = {
        key: value for key, value in row.items() if key not in _COMPACT_OMIT_KEYS
    }
    compact["cohort_supported"] = bool(row.get("cohort"))
    compact["trainable"] = bool(row.get("train"))
    return cast(CompactModelListItem, compact)


def _jobs(ctx: Context[Jobs, object]) -> Jobs:
    return ctx.request_context.lifespan_context



__all__ = ["build_server"]
