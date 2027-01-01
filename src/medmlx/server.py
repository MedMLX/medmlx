"""MCP server for discovered MedMLX models: listing, readiness, and supervised runs."""

from __future__ import annotations

import hmac
import json
import os
import sys
import threading
from collections.abc import AsyncGenerator, Callable, Generator, Mapping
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
from mcp.server.mcpserver.exceptions import (
    ResourceError,
    ResourceNotFoundError,
    ToolError,
)
from mcp.server.mcpserver.utilities.types import Image
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from medmlx_core.declarations import ImageInput
from pydantic import Field, with_config

from medmlx import __version__, api, dicom_cohort, output_runner, outputs
from medmlx._json import error_text
from medmlx.jobs import Jobs, latest_job_progress
from medmlx.payloads import (
    MAX_COHORT_BATCH_SIZE,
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
    ModelDescription,
    ModelListItem,
    ModelListPagePayload,
    OutputSummary,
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


def _describe_fields(**descriptions: str) -> Callable[[Mapping[str, object]], None]:
    """Describe inherited fields in MCP without changing the shared payload types."""

    def describe(schema: Mapping[str, object]) -> None:
        properties = cast(dict[str, dict[str, object]], schema["properties"])
        for name, description in descriptions.items():
            properties[name]["description"] = description

    return describe


@with_config(
    extra="forbid",
    json_schema_extra=_describe_fields(
        modality="Acquisition modality such as CT, MRI or PET.",
        phase="Acquisition phase such as arterial or portal venous.",
        sequence="Image sequence such as T1 or T2 for MRI.",
        contrast="Contrast status of the acquisition.",
        units="Intensity units, for example SUV for PET.",
        tracer="Radiotracer used for the scan.",
    ),
)
class _AvailableImage(ImageInput):
    """Describe one image using known acquisition facts. Omit unknown attributes."""


@with_config(
    extra="forbid",
    strict=True,
    json_schema_extra=_describe_fields(
        value="Unique positive integer label in the mask.",
        required="Flag a case if this label is absent.",
        min_ml="Minimum acceptable volume in mL, at least zero.",
        max_ml="Maximum acceptable volume in mL, at least the minimum.",
        min_largest_fraction="Minimum share of label voxels in the largest component, from 0 to 1.",
    ),
)
class _QCRule(QCRule):
    """Set review thresholds for one foreground label."""


@with_config(
    extra="forbid",
    strict=True,
    json_schema_extra=_describe_fields(
        name="Unique structure name in the report.",
        prediction="Label values to combine in the predicted mask.",
        reference="Corresponding label values in the reference mask.",
    ),
)
class _EvaluationLabel(EvaluationLabel):
    """Compare one structure using the label values assigned in each mask."""


_Task = Annotated[str | None, Field(description="Exact task value from a model listing.")]
_Modality = Annotated[
    str | None,
    Field(description="Require this input modality, such as CT or MRI. MR also matches MRI."),
]
_AvailableInputs = Annotated[
    list[_AvailableImage] | None,
    Field(description="One image per required channel. Extra images are allowed. Omit dicom_dir."),
]
_StudyFolder = Annotated[
    str | None,
    Field(description="Match DICOM series by study in nested folders. Omit available_inputs."),
]
_ModelId = Annotated[
    str,
    Field(description="Exact installed model ID returned by list_models or recommend_models."),
]
_RunArguments = Annotated[
    dict[str, JsonValue],
    Field(description=(
        "Adapt describe_model.example_arguments to the runner. Paths are relative to "
        "the server root. Include series_uid for a multi-series DICOM folder."
    )),
]
_JobId = Annotated[
    str,
    Field(description="ID from a job started on this server. Find it with list_jobs."),
]
_CohortModelId = Annotated[
    str,
    Field(description="Installed ID from list_models with cohort set to true."),
]
_Preparation = Annotated[
    dict[str, JsonValue] | None,
    Field(description=(
        "Shared loader options such as weights_path. Keep per-case inputs in the "
        "individual calls."
    )),
]
_SessionId = Annotated[
    str,
    Field(description=(
        "Live session_id from open_session, distinct from the worker job_id. Reopen "
        "an expired session."
    )),
]
_DicomFolder = Annotated[str, Field(description="Folder containing the source DICOM instances.")]
_SeriesUid = Annotated[
    str | None,
    Field(description=(
        "Series Instance UID from list_dicom_series. Required when the folder holds "
        "multiple series."
    )),
]
_LabelModelId = Annotated[
    str | None,
    Field(description="Installed model ID from list_models for declared label names."),
]
_OutputJobId = Annotated[
    str | None,
    Field(description=(
        "Completed job that produced this file. Matching artifacts can supply "
        "run-specific label names."
    )),
]
_StudyModelId = Annotated[
    str,
    Field(description="Installed model ID whose declared inputs guide series selection."),
]
_StudyRoot = Annotated[
    str,
    Field(description="Root of the DICOM study folders to scan recursively."),
]
_CohortJobId = Annotated[
    str | None,
    Field(description="Completed run_cohort job supplying masks for the original cases."),
]
_MaskRole = Annotated[
    str,
    Field(description="Segmentation output key to select from the completed job, usually mask."),
]
_OutputPath = Annotated[
    str,
    Field(description="NIfTI volume or PNG mask. Resolve relative paths from the server root."),
]
_Frame = Annotated[
    int,
    Field(description=(
        "Zero-based frame to read from a multi-frame NIfTI volume. Use 0 for a single "
        "frame."
    )),
]


_INSTRUCTIONS = """\
MedMLX runs medical imaging models natively on this Mac with MLX and Metal. It is
research software: outputs require human review and are not for clinical use.
Workflow: recommend_models or list_models -> describe_model (parameters,
example_arguments, labels and provider instructions) -> convert_dicom for DICOM folders
(list_dicom_series first if several series) -> check_run ->
run_model, run_cohort, or open_session/session_step/close_session ->
get_job until terminal -> summarize_output, preview_output, or export_dicom_seg.
For the sample CT demo, use mode=fast with totalsegmentator or with measure
(preset=liver). Call check_run first. Skip setup_model for this demo. Call run_model
directly if run_ready is true. If run_ready is null, continue only when weights.source
is download and the 66 MB of fast weights are the only pending check. Stop on any
other issue.
For other runs with weights.source=download, call setup_model and repeat check_run
after setup succeeds.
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
never pile up in unified memory; runtime_info shows what is running. check_run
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
    "busy": "Wait for the running model to finish (runtime_info shows it), or cancel it.",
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
        message = error_text(error)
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


@contextmanager
def _resource_errors(*, missing: str = "unknown_model") -> Generator[None]:
    """Report the same code, message and next step when reading a resource.

    The SDK hides the text of any other exception, ``ToolError`` included.
    """
    try:
        with _tool_errors(missing=missing):
            yield
    except ToolError as error:
        absent = isinstance(error.__cause__, LookupError)
        raise (ResourceNotFoundError if absent else ResourceError)(str(error)) from error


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
            # A provider's print can still sit in Python's buffer. The stdio transport
            # sends stdout to stderr until this returns; later it would follow the protocol.
            if sys.stdout is not None:
                sys.stdout.flush()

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

    async def matching_series(
        ctx: Context[Jobs, object], dicom_dir: str | None,
        available_inputs: list[_AvailableImage] | None,
    ) -> list[DicomSeries] | None:
        if dicom_dir is None:
            return None
        if available_inputs is not None:
            raise _failure("invalid_arguments", "Choose either dicom_dir or available_inputs")
        return (await list_dicom_series(ctx, dicom_dir, recursive=True))["series"]

    async def list_models(
        ctx: Context[Jobs, object],
        task: _Task = None,
        family: Annotated[
            str | None,
            Field(description="Restrict results to one MedMLX runtime family."),
        ] = None,
        query: Annotated[
            str | None,
            Field(description="Match model and label text using synonyms such as CXR and X-ray."),
        ] = None,
        output_label: Annotated[
            str | None,
            Field(description="Match a complete declared label, ignoring word order."),
        ] = None,
        cohort: Annotated[
            bool | None,
            Field(description="Select models with a cohort loader (true) or without one (false)."),
        ] = None,
        modality: _Modality = None,
        available_inputs: _AvailableInputs = None,
        dicom_dir: _StudyFolder = None,
        fits_memory: Annotated[
            bool | None,
            Field(description=(
                "Filter on whether the estimated peak fits available memory. Omit to "
                "include unknowns."
            )),
        ] = None,
        cached: Annotated[
            bool | None,
            Field(description=(
                "Select cached or weight-free models (true) or uncached models "
                "(false)."
            )),
        ] = None,
        trainable: Annotated[
            bool | None,
            Field(description="Filter on whether the model declares a trainer."),
        ] = None,
        limit: Annotated[
            int,
            Field(ge=1, le=200, description=(
                "Maximum models on this page. Use total_count to see the size of the "
                "full match."
            )),
        ] = 25,
        offset: Annotated[
            int,
            Field(ge=0, description="Number of matching models to skip before this page."),
        ] = 0,
        verbose: Annotated[
            bool,
            Field(description=(
                "Include provider and dispatch details in each row instead of the "
                "compact fields."
            )),
        ] = False,
    ) -> ModelListPagePayload:
        """Browse installed models and return matching IDs, input options and a page of results.

        Use recommend_models to rank a goal or describe_model to inspect one ID. Scan filters
        compare metadata without converting files. Follow has_more using offset and limit.
        """
        series = await matching_series(ctx, dicom_dir, available_inputs)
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
        goal: Annotated[
            str,
            Field(description="Plain-language goal, for example segment the liver on CT."),
        ],
        modality: _Modality = None,
        available_inputs: _AvailableInputs = None,
        dicom_dir: _StudyFolder = None,
        task: _Task = None,
        fits_memory: Annotated[
            bool,
            Field(description=(
                "Exclude models known to exceed available memory. Unknown estimates "
                "remain eligible."
            )),
        ] = False,
        cached_only: Annotated[
            bool,
            Field(description="Keep only models with cached weights or no weight requirement."),
        ] = False,
        limit: Annotated[
            int,
            Field(ge=1, le=25, description="Maximum recommendations to return, in rank order."),
        ] = 5,
    ) -> RecommendationPayload:
        """Rank installed models for an imaging goal.

        Use list_models to browse by exact filters. Phase and sequence affect rank. If
        recommendations is empty, inspect uncovered_terms and partial_matches for missing anatomy
        or findings.
        """
        series = await matching_series(ctx, dicom_dir, available_inputs)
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

    def describe_model(model_id: _ModelId) -> ModelDescription:
        """Inspect one installed model before building a request.

        Read its parameters, example_arguments, labels and provider instructions. Adapt the example
        to local paths, then use check_run to validate the request. This lookup imports the runner
        without running inference.
        """
        with _tool_errors():
            return api.describe_model(model_id)

    def model_readiness(
        model_ids: Annotated[
            list[str] | None,
            Field(description=(
                "Installed IDs from list_models. Omit or pass an empty list to check "
                "all discovered models."
            )),
        ] = None,
        limit: Annotated[
            int | None,
            Field(ge=1, le=200, description=(
                "Cap the returned rows. An unfiltered request normally returns 15. An "
                "explicit limit still applies with full."
            )),
        ] = None,
        offset: Annotated[
            int,
            Field(ge=0, description="Skip this many rows after applying the readiness filter."),
        ] = 0,
        only_unready: Annotated[
            bool,
            Field(description=(
                "Return rows only for models whose runtime is blocked. The summary "
                "still includes all checked models."
            )),
        ] = False,
        full: Annotated[
            bool,
            Field(description=(
                "Remove the default page limit for the full catalog. Explicit filters "
                "and pagination still apply."
            )),
        ] = False,
    ) -> ReadinessPayload:
        """Check provider imports or readiness probes, Metal, weight status and memory estimates
        without running inference. The summary covers every checked model. Use check_run for
        a specific set of inputs."""
        with _tool_errors():
            if limit is None and not full and not model_ids:
                limit = _READINESS_PAGE
            return api.model_readiness(
                model_ids, limit=limit, offset=offset, only_unready=only_unready,
            )

    def check_run(
        ctx: Context[Jobs, object],
        model_id: _ModelId,
        arguments: _RunArguments,
    ) -> RunCheck:
        """Validate a proposed run without inference or downloads.

        Check argument binding, Metal, weights, image headers and required grids. A true run_ready
        means local checks passed, false gives a blocker in reason, and null means a check was
        inconclusive. Resolve issues before run_model.
        """
        check_paths(arguments)
        with _tool_errors():
            if not restrict_paths:
                return api.check_run_arguments(model_id, arguments, root=root)
            with _jobs(ctx).restricted_request(arguments, stage_outputs=False) as request:
                checked = api.check_run_arguments(
                    model_id, request.arguments, root=request.workspace_root,
                    _header_only=True,
                )
                return cast(
                    RunCheck, request.restore_canonical(cast(JsonValue, checked)),
                )

    def runtime_info(
        include_packages: Annotated[
            bool,
            Field(description=(
                "Add every runtime package with its installed version, declared models and "
                "discovery errors. Use this when an expected model is missing."
            )),
        ] = False,
    ) -> RuntimeToolPayload:
        """Inspect the server root, platform, MLX Metal device, memory and active runs on this Mac.

        Use this to resolve relative paths, diagnose host problems or see which run holds memory
        in any MedMLX session. A null memory estimate means the host could not report it. For one
        model's dependencies, call model_readiness. For jobs this server controls, use list_jobs.
        """
        payload: RuntimeToolPayload = {
            "root": root.as_posix(), **probe_runtime(), "memory": api.memory_status(),
        }
        if include_packages:
            payload["runtime_packages"] = api.list_packages()
        return payload

    def run_model(
        ctx: Context[Jobs, object],
        model_id: _ModelId,
        arguments: _RunArguments,
    ) -> JobPayload:
        """Start a supervised inference job and poll get_job with its job_id.

        Validate inputs with check_run first. The worker may download weights and write outputs.
        DICOM segmentation also writes seg.dcm beside the mask in outputs.dicom_seg. Use run_cohort
        for a batch.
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
        ctx: Context[Jobs, object],
        model_id: _StudyModelId,
        directory: _StudyRoot,
    ) -> CohortPlan:
        """Check nested DICOM studies against a model's input requirements without writing files.

        Inspect each study for missing channels, ambiguous series and grid mismatches. Ready means
        headers match. Review anatomy and alignment before converting with prepare_cohort.
        """
        return await to_thread.run_sync(plan_studies, ctx, model_id, directory, None)

    async def prepare_cohort(
        ctx: Context[Jobs, object],
        model_id: _StudyModelId,
        directory: _StudyRoot,
        output_dir: Annotated[
            str,
            Field(description=(
                "New folder for converted inputs and the cases.json or runs.json "
                "manifest when cases are prepared."
            )),
        ],
    ) -> CohortPlan:
        """Convert eligible DICOM studies to NIfTI without inference.

        Inspect with discover_cohort first. Check the returned issues and failed studies. If
        execution is run_cohort, submit the returned cases as a batch. For run_model, each entry is
        a separate request.
        """
        return await to_thread.run_sync(plan_studies, ctx, model_id, directory, output_dir)

    async def qc_cohort(
        ctx: Context[Jobs, object],
        cases: Annotated[
            list[dict[str, JsonValue]],
            Field(description=(
                "Supply image_path and mask_path pairs, or the original cases from "
                "one completed cohort together with job_id."
            )),
        ],
        output_dir: Annotated[
            str,
            Field(description="New directory for the review tables and flagged previews."),
        ],
        job_id: _CohortJobId = None,
        role: _MaskRole = "mask",
        channel: Annotated[
            str | None,
            Field(description=(
                "Key in image_paths to use as the reference image for multi-channel "
                "cases."
            )),
        ] = None,
        rules: Annotated[
            list[_QCRule] | None,
            Field(description=(
                "One set of expectations per foreground label. Volumes use mL and "
                "component size uses a fraction from 0 to 1."
            )),
        ] = None,
        allow_empty: Annotated[
            bool,
            Field(description=(
                "Permit an empty mask without the empty_mask flag. Required label "
                "checks still apply."
            )),
        ] = False,
    ) -> QCReport:
        """Review 3D NIfTI segmentation masks and write qc.csv, qc.json and flagged PNGs.

        Inspect failures and flags before accepting results. Use evaluate_cohort for agreement with
        reference masks.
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
        arguments: Annotated[
            dict[str, JsonValue],
            Field(description=(
                "One request with {case} in an input path, such as "
                "{\"image_path\":\"scans/{case}.nii.gz\"}. Omit case_id."
            )),
        ],
        skip_incomplete: Annotated[
            bool,
            Field(description=(
                "Skip cases missing an input if at least one complete case remains. "
                "Otherwise missing inputs raise an error."
            )),
        ] = False,
    ) -> dict[str, list[dict[str, JsonValue]]]:
        """Build cases in natural case_id order from file or folder patterns.

        The same {case} fills output paths such as results/{case}. Pass cases to run_cohort,
        qc_cohort or evaluate_cohort. No files are written. Use discover_cohort for DICOM study
        matching.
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
        ctx: Context[Jobs, object],
        cases: Annotated[
            list[dict[str, JsonValue]],
            Field(description=(
                "Give mask_path and reference_path per case, or pass the original "
                "cohort cases with job_id and a reference pattern."
            )),
        ],
        output_dir: Annotated[
            str,
            Field(description="New directory for per-case scores and summary reports."),
        ],
        reference: Annotated[
            str | None,
            Field(description=(
                "Reference mask pattern such as labels/{case}.nii.gz. Each case needs "
                "a case_id to fill the placeholder."
            )),
        ] = None,
        job_id: _CohortJobId = None,
        role: _MaskRole = "mask",
        labels: Annotated[
            list[_EvaluationLabel] | None,
            Field(description=(
                "Group prediction and reference values under the same structure name. "
                "Omit to compare labels by value."
            )),
        ] = None,
        tolerance_mm: Annotated[
            float,
            Field(description="Nonnegative distance in millimeters used for surface Dice."),
        ] = 2.0,
    ) -> EvaluationReport:
        """Compare 3D NIfTI masks on the same grid without resampling.

        Write CSV and JSON reports with Dice, precision, sensitivity, surface distances and volume
        differences. Inspect failed cases. Without reference masks, use qc_cohort.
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
        model_id: _CohortModelId,
        cases: Annotated[
            list[dict[str, JsonValue]],
            Field(description=(
                "Per-case runner inputs from list_cases or a prepared batch. Each "
                "optional case_id must be a unique string. Include series_uid for "
                "multi-series inputs."
            )),
        ],
        preparation: _Preparation = None,
        batch_size: Annotated[
            int,
            Field(description="Number of cases per model load, from 1 to 256."),
        ] = MAX_COHORT_BATCH_SIZE,
        checkpoint_dir: Annotated[
            str | None,
            Field(description=(
                "Directory for per-case outcomes. Reuse it only with matching cases "
                "and preparation."
            )),
        ] = None,
        resume: Annotated[
            bool,
            Field(description=(
                "Reuse saved outcomes in checkpoint_dir and rerun unfinished cases or "
                "those missing outputs."
            )),
        ] = False,
        retry_failed: Annotated[
            bool,
            Field(description=(
                "Resume from checkpoint_dir and rerun saved failures as well. Implies "
                "resume."
            )),
        ] = False,
        csv_path: Annotated[
            str | None,
            Field(description=(
                "Destination for one row per case. Use a new file unless resuming "
                "this cohort."
            )),
        ] = None,
    ) -> JobPayload:
        """Start a supervised job for ordered cases and poll get_job with its job_id.

        Use run_model for a single request. The worker may download weights and write outputs.
        Inspect each case's ok flag even after completion. Resume can replace the cohort's
        unchanged CSV.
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

    def setup_model(ctx: Context[Jobs, object], model_id: _ModelId) -> JobPayload:
        """Download pinned weights into the local cache before inference.

        Poll get_job with the returned job_id for progress and the resulting weights_path. Cached
        weights finish immediately. For manual assets, follow describe_model instead.
        """
        with _tool_errors(invalid="manual_setup"):
            return api.start_setup(_jobs(ctx), model_id)

    async def summarize_output(
        ctx: Context[Jobs, object],
        path: _OutputPath,
        model_id: _LabelModelId = None,
        job_id: _OutputJobId = None,
        frame: _Frame = 0,
        image_path: Annotated[
            str | None,
            Field(description=(
                "Intensity image on the same physical grid as the 3D NIfTI label mask "
                "for per-label statistics."
            )),
        ] = None,
    ) -> OutputSummary:
        """Measure an output without rendering it.

        Return NIfTI intensities, label volumes in mL or PNG mask pixel counts. With a matching
        image, report per-label intensity statistics and geometry. Check names_from for the source
        of label names. Use preview_output for a PNG.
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
        ctx: Context[Jobs, object],
        path: _OutputPath,
        image_path: Annotated[
            str | None,
            Field(description=(
                "Matching background image for a mask overlay. A NIfTI background "
                "must share the mask's physical grid."
            )),
        ] = None,
        model_id: _LabelModelId = None,
        job_id: _OutputJobId = None,
        frame: _Frame = 0,
        axis: Annotated[
            outputs.PreviewAxis,
            Field(description="Viewing plane. For orthoview omit slice_index and montage."),
        ] = "axial",
        slice_index: Annotated[
            int | None,
            Field(description=(
                "Zero-based index in the canonical viewing plane. Omit for automatic "
                "selection or a montage."
            )),
        ] = None,
        montage: Annotated[
            int | None,
            Field(description=(
                "Tile 2 to 25 evenly spaced slices. Omit slice_index and select a "
                "single plane."
            )),
        ] = None,
        window: Annotated[
            str | list[float] | None,
            Field(description=(
                "Use soft_tissue, lung, bone, brain, liver or a [low, high] intensity "
                "pair."
            )),
        ] = None,
        focus_label: Annotated[
            int | None,
            Field(description="Show only this label value in the mask preview."),
        ] = None,
        grid_overlay: Annotated[
            bool,
            Field(description="Draw a millimeter reference grid on the volume preview."),
        ] = False,
    ) -> CallToolResult:
        """Return a PNG preview and numeric summary without saving the preview.

        Use summarize_output for measurements alone. For NIfTI choose a single slice, a montage or
        an orthogonal view. PNG masks do not support volume display options.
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
        ctx: Context[Jobs, object],
        directory: _DicomFolder,
        recursive: Annotated[
            bool,
            Field(description="Scan subfolders and include the source folder for each series."),
        ] = False,
    ) -> dict[str, list[DicomSeries]]:
        """Inspect DICOM headers without converting files.

        Use the series UID to select a series for convert_dicom. A null image_input marks excluded
        or conflicting series. suggested_path is only a proposed destination. Use discover_cohort
        to check multiple studies for one model.
        """
        check_paths({"input_dir": directory})

        def inspect() -> list[DicomSeries]:
            jobs = _jobs(ctx)
            if recursive:
                access = jobs.restricted_access() if restrict_paths else nullcontext(None)
                with access as restricted:
                    return dicom_cohort.list_series(
                        directory, root=root, restricted=restricted, supervised=True,
                    )
            with output_request(jobs, {"input_dir": directory}) as request:
                if request is None:
                    return output_runner.list_dicom_series(directory, root=root)
                return output_runner.list_dicom_series(cast(str, request.arguments["input_dir"]))

        with _tool_errors():
            return {"series": await to_thread.run_sync(inspect)}

    async def convert_dicom(
        ctx: Context[Jobs, object],
        directory: _DicomFolder,
        output_path: Annotated[
            str,
            Field(description="New .nii.gz file for the converted volume."),
        ],
        series_uid: _SeriesUid = None,
        pet_units: Annotated[
            PetUnits,
            Field(description=(
                "Use suv to convert Bq/mL to body-weight SUV or source to retain the "
                "original units."
            )),
        ] = "suv",
    ) -> ConvertedSeries:
        """Write one DICOM series to a new NIfTI file for reuse across runs.

        Use list_dicom_series to resolve ambiguous folders. Existing files are protected. PET
        conversion to SUV fails when required metadata is missing.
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
        mask_path: Annotated[
            str,
            Field(description=(
                "3D label mask matching the source series in physical space, voxel "
                "for voxel."
            )),
        ],
        dicom_dir: Annotated[
            str,
            Field(description=(
                "Folder containing the original DICOM images referenced by the "
                "segmentation."
            )),
        ],
        output_path: Annotated[str, Field(description="New .dcm file for the segmentation.")],
        series_uid: _SeriesUid = None,
        model_id: _LabelModelId = None,
        job_id: _OutputJobId = None,
        series_description: Annotated[
            str | None,
            Field(description="Text to place in the exported DICOM Series Description."),
        ] = None,
        algorithm_type: Annotated[
            SegmentAlgorithmType | None,
            Field(description=(
                "Override the algorithm classification to reflect how the mask was "
                "created."
            )),
        ] = None,
    ) -> ExportedDicomSeg:
        """Write a binary DICOM SEG for a 3D NIfTI mask on the source series grid.

        No resampling or overwriting. Use list_dicom_series to select the source. An explicit
        model_id or a matched segmentation job defaults to AUTOMATIC, otherwise MANUAL.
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
        job_id: _JobId,
        wait_seconds: Annotated[
            float,
            Field(ge=0, le=_MAX_WAIT_SECONDS, description=(
                "Maximum time to wait in seconds. Use 0 for an immediate status "
                "check. A timeout leaves the job running."
            )),
        ] = 30,
    ) -> JobPayload:
        """Poll one job for state, progress and recent logs.

        A wait can end while the job is still running. Poll again for its final result or error.
        Use list_jobs to find the ID or cancel_job to stop the worker.
        """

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
        """List running and finished jobs started by this server, oldest first.

        Use each summary's job_id with get_job for logs and full results. For activity across
        sessions, use runtime_info.
        """

        return {"jobs": [job.to_summary_payload() for job in _jobs(ctx).all()]}

    def cancel_job(ctx: Context[Jobs, object], job_id: _JobId) -> JobPayload:
        """Stop a running job and its child processes, then return its final state.

        A finished job returns unchanged. This can interrupt writes. Use get_job for progress or
        close_session to finish a resident session gracefully.
        """

        with _tool_errors(missing="unknown_job"):
            return _jobs(ctx).cancel(job_id).to_payload()

    async def open_session(
        ctx: Context[Jobs, object],
        model_id: _CohortModelId,
        preparation: _Preparation = None,
        idle_timeout_seconds: Annotated[
            float,
            Field(gt=0, le=3600, description=(
                "Unload after this many seconds between calls. An active step "
                "continues until it finishes."
            )),
        ] = 300.0,
    ) -> SessionPayload:
        """Load a cohort-capable model once for repeated calls with session_step.

        The resident worker holds memory until close_session or idle expiry. Use the returned
        session_id and methods for steps. The separate job_id identifies the worker. Loading may
        download weights. For one request use run_model.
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

        worker_id: str | None = None
        abandoned = False

        def _started(job_id: str) -> None:
            nonlocal worker_id
            with sessions_lock:
                worker_id = job_id
                if abandoned:
                    raise RuntimeError("The client left before the model loaded")

        def _open() -> api.ModelSession:
            # Jobs stages preparation paths in the worker's own mirror for the session's
            # lifetime; pass root paths, since it rejects paths already staged elsewhere.
            return api.open_session_in_jobs(
                jobs,
                model_id,
                preparation=prep,
                idle_timeout_seconds=idle_timeout_seconds,
                owns_jobs=False,
                on_start=_started,
                on_close=_drop,
            )

        try:
            with _tool_errors():
                session = await to_thread.run_sync(_open, abandon_on_cancel=True)
        except BaseException:
            # A client that leaves or cancels never learns the session ID, so stop the
            # load instead of holding the model until it idles out.
            with sessions_lock:
                abandoned = True
                loading = worker_id
            if loading is not None:
                with anyio.CancelScope(shield=True):
                    await to_thread.run_sync(jobs.cancel, loading)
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
        session_id: _SessionId,
        method: Annotated[
            str,
            Field(description=(
                "Use a name in open_session.methods. Specify it if run is absent. A "
                "provider may support set_image to load a scan, add_prompt or refine "
                "to edit a mask, propagate to track it across frames, chat for "
                "dialogue, or reset to discard interactive state."
            )),
        ] = "run",
        arguments: Annotated[
            dict[str, JsonValue] | None,
            Field(description=(
                "Pass keyword inputs for the selected method, e.g. "
                "{\"image_path\":\"scan.nii.gz\"} for nnInteractive set_image. Omit for a "
                "method with no inputs."
            )),
        ] = None,
    ) -> SessionStepPayload:
        """Apply one method to a live model from open_session.

        Use run_model for a one-off job. A step can update state or write files. Read ok and then
        result or error. Cancelling the client call can leave the step running. Call close_session
        when finished.
        """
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
        ctx: Context[Jobs, object],
        session_id: _SessionId,
    ) -> SessionClosePayload:
        """Wait for the active step to finish, unload the resident model and return closed=true.

        Further calls with this ID fail with unknown_session. To interrupt a running worker, use
        cancel_job with its job_id.
        """
        del ctx
        with sessions_lock:
            session = sessions.pop(session_id, None)
            workspace = session_workspaces.pop(session_id, None)
        if session is None:
            if workspace is not None:
                with suppress(Exception):
                    workspace.close()
            raise _failure("unknown_session", f"Unknown or expired session_id {session_id!r}")

        def _close() -> None:
            try:
                session.close()
            finally:
                if workspace is not None:
                    with suppress(Exception):
                        workspace.close()

        with _tool_errors(missing="unknown_session"):
            # Closing waits behind an active step. As in session_step, abandon the
            # thread on disconnect so that shutdown can stop the worker.
            await to_thread.run_sync(_close, abandon_on_cancel=True)
        return {"session_id": session_id, "model_id": session.model_id, "closed": True}

    tools: tuple[tuple[Tool, ToolAnnotations], ...] = (
        (list_models, _READ_ONLY),
        (recommend_models, _READ_ONLY),
        (describe_model, _READ_ONLY),
        (model_readiness, _READ_ONLY),
        (check_run, _READ_ONLY),
        (runtime_info, _READ_ONLY),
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
        with _resource_errors():
            return json.dumps(api.describe_model(model_id))

    @server.resource(
        "medmlx://jobs/{job_id}",
        name="job_status",
        title="MedMLX Job Record",
        description="Current status, progress, log tail, and result for a session job.",
        mime_type="application/json",
    )
    def job_resource(job_id: str, ctx: Context[Jobs, object]) -> str:
        with _resource_errors(missing="unknown_job"):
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
