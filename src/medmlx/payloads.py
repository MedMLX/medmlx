"""Wire shapes produced by the server and its supervised workers."""

from __future__ import annotations

from typing import Literal, NotRequired, TypedDict

from medmlx_core.declarations import ImageInput, InputOption

MAX_COHORT_BATCH_SIZE = 256

type JsonValue = bool | int | float | str | list[JsonValue] | dict[str, JsonValue] | None
type JobState = Literal["running", "completed", "failed", "cancelled"]
type OutputNamesFrom = Literal["outputs", "declaration"] | None
type ErrorCategory = Literal[
    "InvalidInputError", "AssetNotReadyError", "MissingDependencyError", "ModelExecutionError",
]


class WorkerError(TypedDict):
    """A run's exception class name and message, as reported by the worker.

    ``category`` names the shared ``medmlx_core`` error the exception derives
    from, when it does; ``hint`` is the provider's setup hint, when given.
    """

    type: str
    message: str
    category: NotRequired[ErrorCategory]
    hint: NotRequired[str]


class RunMemory(TypedDict):
    """Separate allocation and residency measurements, all in bytes.

    RSS sampling covers runner import through return, including result shape/key
    checks. The kernel's worker RSS peak covers its entire process lifetime.
    MLX counters retain their native scope (since startup or the runner's last
    reset); active/cache are final readings. Descendant RSS is a sum per sample,
    so shared pages can appear in multiple processes. These counters overlap:
    none is added to another or treated as macOS physical footprint. Sampling
    can miss short-lived processes or peaks, including while the GIL is held.
    ``sampling_errors`` counts inaccessible/disappearing process readings.
    """

    scope: Literal["runner_import_through_return"]
    worker_peak_rss_bytes: int
    sample_interval_seconds: float
    sampling_duration_seconds: float
    sample_count: int
    sampling_errors: int
    sampled_worker_rss_peak_bytes: int | None
    sampled_descendants_rss_sum_peak_bytes: int | None
    sampled_process_count_peak: int
    mlx_active_bytes: NotRequired[int]
    mlx_peak_bytes: NotRequired[int]
    mlx_cache_bytes: NotRequired[int]


class WorkerResponse(TypedDict):
    """The packet a worker writes: ``result`` when ``ok``, otherwise ``error``."""

    ok: bool
    result: NotRequired[JsonValue]
    error: NotRequired[WorkerError]
    measured_peak_memory_gb: NotRequired[float]
    memory_metrics: NotRequired[RunMemory]
    stage_seconds: NotRequired[dict[str, float]]


class CohortProgress(TypedDict):
    """Counts include saved outcomes. An initial update has no case index or outcome."""

    index: int | None
    ok: bool | None
    total: int
    completed: int
    succeeded: int
    failed: int
    skipped: int
    percent: float
    batch: int
    batches: int
    elapsed_seconds: float
    eta_seconds: float | None


class JobPayload(TypedDict):
    """A job as returned to clients; times are UTC ISO 8601 strings."""

    job_id: str
    model_id: str
    state: JobState
    pid: int
    started_at: str
    finished_at: str | None
    exit_code: int | None
    log_tail: str
    progress: NotRequired[CohortProgress]
    result: NotRequired[JsonValue]
    error: NotRequired[WorkerError | None]
    measured_peak_memory_gb: NotRequired[float]
    memory_metrics: NotRequired[RunMemory]
    stage_seconds: NotRequired[dict[str, float]]
    outputs_error: NotRequired[str]


class JobSummaryPayload(TypedDict):
    """Compact job status returned by MCP list_jobs without full result or log_tail."""

    job_id: str
    model_id: str
    state: JobState
    pid: int
    started_at: str
    finished_at: str | None
    exit_code: int | None
    has_result: bool
    progress: NotRequired[CohortProgress]
    measured_peak_memory_gb: NotRequired[float]
    error: NotRequired[WorkerError | None]


class JobSummaryListPayload(TypedDict):
    """Compact summary of jobs retained by the current supervisor session."""

    jobs: list[JobSummaryPayload]


class SessionPayload(TypedDict):
    """Opened resident model session returned by MCP open_session."""

    session_id: str
    job_id: str
    model_id: str
    load_seconds: float
    methods: list[str]
    idle_timeout_seconds: float | None


class SessionStepPayload(TypedDict):
    """One method invocation on a resident model session."""

    session_id: str
    method: str
    index: int
    ok: bool
    result: NotRequired[JsonValue]
    error: NotRequired[WorkerError | None]
    stage_seconds: NotRequired[dict[str, float]]
    outputs_error: NotRequired[str]


class SessionClosePayload(TypedDict):
    """Confirmation that a resident session was closed and its memory released."""

    session_id: str
    model_id: str
    closed: bool


class MlxProbe(TypedDict):
    """What MLX reports in the probe subprocess; ``reason`` explains ``usable=False``."""

    usable: bool
    reason: NotRequired[str]
    version: NotRequired[str | None]
    metal_available: NotRequired[bool]
    default_device: NotRequired[str]
    device_info: NotRequired[dict[str, str | int | float | bool | None]]


class RuntimePayload(TypedDict):
    """Platform facts, installed distribution versions and the separate MLX probe.

    A package version is ``None`` when distribution metadata is absent; it does
    not prove which source files an import resolves to.
    """

    platform: str
    machine: str
    python: str
    packages: dict[str, str | None]
    mlx: MlxProbe


class RuntimeToolPayload(RuntimePayload):
    """Runtime facts, memory use and the server root used for relative model paths.

    ``runtime_packages`` is present only when the caller asks for it.
    """

    root: str
    memory: MemoryStatus
    runtime_packages: NotRequired[PackageListPayload]


class ModelPayload(TypedDict):
    """A provider declaration and its declaring distribution's metadata.

    ``run`` and ``readiness`` are ``module:attribute`` references, not calls.
    ``readiness``, ``summary``, ``package`` and ``version`` can be absent as
    metadata and are represented by ``None``.
    """

    id: str
    label: str
    task: str
    summary: str | None
    package: str | None
    version: str | None
    run: str
    readiness: str | None
    entry_point: str
    requires_weights: bool
    superseded_by: NotRequired[str]
    species: str
    input_requirements: NotRequired[list[InputOption]]
    cohort: NotRequired[str]
    train: NotRequired[str]


class DicomMatch(TypedDict):
    """Candidate series per runner input for one study and one returned option."""

    study_uid: str
    option_index: int
    candidates: dict[str, list[str]]
    input_arguments: dict[str, JsonValue] | None
    review: list[str]


class ModelListItem(ModelPayload):
    """A model declaration with its optional runtime family, or ``None``."""

    family: str | None
    #: Searches return the original numeric label values and names that matched.
    matched_labels: NotRequired[dict[str, str]]
    dicom_matches: NotRequired[list[DicomMatch]]


class DiscoveryError(TypedDict):
    """One entry point that failed discovery or declared a conflicting model id."""

    entry_point: str
    error: str


class DiscoveryWarning(TypedDict):
    """One loaded declaration with fields this MedMLX version ignores."""

    entry_point: str
    warning: str


class UnmatchedInputs(TypedDict):
    """One targeted model search that lacks a complete assignment of distinct scans."""

    id: str
    study_uid: str | None
    missing: list[dict[str, ImageInput]]
    reason: str


class ModelListPayload(TypedDict):
    """Discovered models, errors and warnings; filtering hides neither."""

    models: list[ModelListItem]
    discovery_errors: list[DiscoveryError]
    discovery_warnings: list[DiscoveryWarning]
    dicom_series: NotRequired[list[DicomSeries]]
    unmatched_inputs: NotRequired[list[UnmatchedInputs]]


class CompactModelListItem(TypedDict):
    """Compact MCP list_models row omitting internal provider dispatch fields."""

    id: str
    label: str
    task: str
    summary: str | None
    family: str | None
    superseded_by: NotRequired[str]
    species: str
    requires_weights: bool
    cohort_supported: bool
    trainable: bool
    input_requirements: NotRequired[list[InputOption]]
    matched_labels: NotRequired[dict[str, str]]
    dicom_matches: NotRequired[list[DicomMatch]]


class ModelListPagePayload(TypedDict):
    """Paginated MCP model listing with compact or verbose rows."""

    models: list[CompactModelListItem] | list[ModelListItem]
    total_count: int
    offset: int
    has_more: bool
    discovery_errors: list[DiscoveryError]
    discovery_warnings: list[DiscoveryWarning]
    dicom_series: NotRequired[list[DicomSeries]]
    unmatched_inputs: NotRequired[list[UnmatchedInputs]]


class ModelRecommendation(TypedDict):
    """One ranked model suggestion for a clinical imaging goal."""

    id: str
    label: str
    task: str
    family: str | None
    summary: str | None
    score: float
    reasons: list[str]
    matched_labels: dict[str, str]
    unmatched_terms: list[str]
    peak_memory_gb: float | None
    fits_memory: bool | None
    weights_cached: bool
    cohort_supported: bool
    trainable: bool
    superseded_by: NotRequired[str]
    species: str
    dicom_matches: NotRequired[list[DicomMatch]]


class PartialMatch(TypedDict):
    """A model that covers some of the anatomy and findings in a goal, and what it lacks."""

    id: str
    label: str
    missing_terms: list[str]


class RecommendationPayload(TypedDict):
    """Ranked model recommendations for a clinical goal."""

    goal: str
    recommendations: list[ModelRecommendation]
    uncovered_terms: NotRequired[list[str]]
    partial_matches: NotRequired[list[PartialMatch]]
    total_matches: int
    available_memory_gb: float | None
    discovery_errors: list[DiscoveryError]
    discovery_warnings: list[DiscoveryWarning]
    dicom_series: NotRequired[list[DicomSeries]]


class ParameterPayload(TypedDict):
    """A runner parameter's signature and provider-authored description.

    ``default`` is ``None`` both for a required argument and for an optional
    argument whose default is ``None``; use ``required`` to distinguish them.
    An absent annotation or extracted description is also ``None``.
    """

    name: str
    required: bool
    default: JsonValue
    annotation: str | None
    description: str | None


class MemoryPeak(TypedDict):
    """Declared peak and the current version's highest measured MLX allocation peak.

    ``effective_peak_memory_gb`` is the figure compared with available memory. A run check
    uses the larger of the provider's input estimate and the measured peak, or the
    larger model-wide peak without an estimate. ``peak_memory_source`` identifies the value used.
    """

    peak_memory_gb: float | None
    measured_peak_memory_gb: float | None
    estimated_peak_memory_gb: NotRequired[float]
    estimate_kind: NotRequired[Literal["heuristic"]]
    effective_peak_memory_gb: float | None
    peak_memory_source: Literal["declared", "measured", "input_estimate"] | None


class ModelDescription(ModelListItem, MemoryPeak):
    """A model declaration, signature parameters and full runner docstring.

    ``labels`` maps output label values (as strings) to names and
    ``example_arguments`` is one example runner call; both are ``None`` when the
    package does not declare them.
    """

    parameters: list[ParameterPayload]
    preparation_parameters: list[ParameterPayload] | None
    train_parameters: list[ParameterPayload] | None
    instructions: str | None
    labels: dict[str, str] | None
    example_arguments: dict[str, JsonValue] | None


class RoiIntensityStats(TypedDict):
    """Intensity summary within one foreground mask label on a matching 3D image."""

    mean: float
    median: float
    std: float
    iqr: float
    p5: float
    p95: float


class LabelSummary(TypedDict):
    """Describe a mask label on the canonical RAS grid used by the preview.

    Bounding boxes use half-open voxel ranges. Both IJK fields index this
    grid, which may differ from the axis order and directions on disk.
    """

    value: int
    name: str | None
    voxels: int | None
    volume_ml: float | None
    pixels: NotRequired[int]
    intensity: NotRequired[RoiIntensityStats]
    bbox_ijk: NotRequired[list[list[int]]]
    bbox_mm: NotRequired[list[float]]
    centroid_ijk: NotRequired[list[float]]
    centroid_mm: NotRequired[list[float]]
    equivalent_diameter_mm: NotRequired[float]
    axial_longest_diameter_mm: NotRequired[float]


class OutputSummary(TypedDict):
    """Geometry, mask label sizes or image intensity range.

    NIfTI shape includes canonical spatial and original nonspatial axes. For a
    multiframe volume, frame identifies the zero-based frame measured.
    PNG mask shapes are [height, width] and spacing_mm is empty. Each label
    reports pixels, with voxels and volume_ml set to None.

    ``kind`` is ``"labels"`` for integer-valued masks (background 0 excluded from
    ``labels``) and ``"image"`` otherwise.
    """

    path: str
    shape: list[int]
    frame: NotRequired[int]
    axial_index: NotRequired[int]
    spacing_mm: list[float]
    dtype: str
    kind: str
    labels: list[LabelSummary]
    value_range: list[float] | None
    names_from: OutputNamesFrom


class ActiveRun(MemoryPeak):
    """A model run holding memory on this machine, from any MedMLX session."""

    job_id: str
    model_id: str
    pid: int | None
    started_at: str


class MemoryStatus(TypedDict):
    """Physical and estimated available memory, and the runs using it.

    ``available_gb`` counts free, inactive, speculative and purgeable pages
    (macOS ``vm_stat``); it is ``None`` when the host does not report it.
    """

    total_gb: float | None
    available_gb: float | None
    max_runs: int
    active_runs: list[ActiveRun]


class MemoryCheck(MemoryPeak):
    """Whether a run can be admitted now: other runs, and the effective peak versus free memory."""

    available_gb: float | None
    fits: bool | None
    other_runs: list[ActiveRun]


class DicomHeader(TypedDict):
    """One DICOM series in a folder, as SimpleITK groups it."""

    series_uid: str
    modality: str | None
    description: str | None
    files: int


class ImageGrid(TypedDict):
    """Stored voxel dimensions and voxel-to-world transform in millimeters."""

    shape: list[int]
    affine_mm: list[list[float]]
    frame_uid: NotRequired[str]


class DicomSeries(DicomHeader):
    """Study and acquisition facts checked across all instances of a series.

    ``folder`` is set only by recursive listings. ``stored_units`` is set when
    ``convert_dicom`` changes them, as for PET in Bq/mL that it writes as SUV. The units in
    ``image_input`` are those of the converted file.
    """

    study_uid: str | None
    image_input: ImageInput | None
    review: list[str]
    suggested_path: str | None
    stored_units: NotRequired[str]
    grid: NotRequired[ImageGrid]
    grid_error: NotRequired[str]
    folder: NotRequired[str]


class StudyPlan(TypedDict):
    """A decision for one study, including unmet alternatives or selected series."""

    case_id: str
    study_uid: str
    status: Literal["ready", "missing", "review", "prepared", "failed"]
    candidates: dict[str, list[str]]
    missing: list[dict[str, ImageInput]]
    reasons: list[str]


class CohortPlan(TypedDict):
    """Read-only input eligibility or the result of preparing eligible studies."""

    model_id: str
    execution: Literal["run_cohort", "run_model"]
    counts: dict[str, int]
    studies: list[StudyPlan]
    issues: list[str]
    cases: list[dict[str, JsonValue]]
    manifest_path: str | None


class QCRule(TypedDict):
    """Optional expectations for a foreground label, with volumes in mL."""

    value: int
    required: NotRequired[bool]
    min_ml: NotRequired[float]
    max_ml: NotRequired[float]
    min_largest_fraction: NotRequired[float]


class QCLabel(TypedDict):
    """Measurements for one foreground value in the original voxel coordinates."""

    value: int
    name: str | None
    voxels: int
    volume_ml: float
    components: int
    largest_component_voxels: int
    bbox_ijk: list[list[int]]
    boundary_faces: list[str]
    flags: list[str]


class QCGeometry(ImageGrid):
    """NIfTI transform provenance and axis directions before display reorientation."""

    orientation: str
    spacing_mm: list[float]
    qform_code: int
    sform_code: int


class QCMetrics(TypedDict):
    image_grid: QCGeometry
    mask_grid: QCGeometry
    labels: list[QCLabel]


class QCDecision(TypedDict):
    case_id: str
    status: Literal["pass", "review", "failed"]
    flags: list[str]
    error: str | None
    overlay_path: str | None
    axial_index: int | None
    focus_label: int | None


class QCReport(TypedDict):
    """Compact review queue. The local report includes measurements for every case."""

    counts: dict[str, int]
    flagged: list[QCDecision]
    fences_ml: dict[str, list[float]]
    csv_path: str
    report_path: str


class EvaluationLabel(TypedDict):
    """One structure to score, made of one or more label values in each mask."""

    name: str
    prediction: list[int]
    reference: list[int]


class LabelScore(TypedDict):
    """Agreement for one structure of one case.

    ``status`` is ``missed`` without predicted voxels, ``false_positive`` without reference
    voxels and ``absent`` without either. Dice is 0 for the first two and None for ``absent``.
    Distances and surface Dice need voxels in both masks.
    """

    name: str
    status: Literal["scored", "missed", "false_positive", "absent"]
    dice: float | None
    precision: float | None
    sensitivity: float | None
    hd95_mm: float | None
    mean_surface_distance_mm: float | None
    surface_dice: float | None
    prediction_ml: float
    reference_ml: float
    volume_difference_ml: float
    volume_difference_percent: float | None


class ScoreSummary(TypedDict):
    """Distribution of one score over the cases that have it."""

    cases: int
    mean: float
    standard_deviation: float | None
    median: float
    first_quartile: float
    third_quartile: float
    minimum: float
    maximum: float


class StructureSummary(TypedDict):
    """Agreement for one structure over a cohort, with the cases behind each status."""

    name: str
    counts: dict[str, int]
    scores: dict[str, ScoreSummary | None]


class EvaluationFailure(TypedDict):
    case_id: str
    error: str


class EvaluationReport(TypedDict):
    """Cohort agreement by structure. The CSV files hold every case."""

    case_count: int
    evaluated: int
    failed: list[EvaluationFailure]
    labels: list[StructureSummary]
    tolerance_mm: float
    cases_csv_path: str
    summary_csv_path: str
    report_path: str


class ConvertedSeries(TypedDict):
    """A DICOM series written as NIfTI, with its geometry.

    PET adds ``units`` (``SUV``, or the DICOM code kept by ``pet_units="source"``). A series
    scaled from Bq/mL also has ``suv_factor``, the SUV per Bq/mL, and ``decay_seconds``, the
    time from injection to the reference time of the images.
    """

    output_path: str
    series_uid: str
    modality: str | None
    description: str | None
    shape: list[int]
    spacing_mm: list[float]
    units: NotRequired[str]
    suv_factor: NotRequired[float]
    decay_seconds: NotRequired[float]


type SegmentAlgorithmType = Literal["AUTOMATIC", "SEMIAUTOMATIC", "MANUAL"]


class ExportedSegment(TypedDict):
    """One non-empty mask label written into a DICOM Segmentation object."""

    segment_number: int
    source_label: int
    name: str
    voxels: int
    volume_ml: float
    category_code: str
    category_meaning: str
    type_code: str
    type_meaning: str
    laterality: str | None


class ExportedDicomSeg(TypedDict):
    """A 3D NIfTI label mask exported as a DICOM Segmentation (.dcm) object."""

    output_path: str
    source_series_uid: str
    study_uid: str
    seg_series_uid: str
    seg_sop_instance_uid: str
    frame_of_reference_uid: str
    series_description: str
    modality: Literal["SEG"]
    segmentation_type: Literal["BINARY"]
    algorithm_type: SegmentAlgorithmType
    shape_zyx: list[int]
    referenced_instances: int
    source_frames: int
    seg_frames: int
    segments: list[ExportedSegment]
    names_from: OutputNamesFrom


class Readiness(TypedDict):
    """A provider readiness report; ``reason`` and ``setup_hint`` are passed through as given."""

    ready: bool
    reason: object
    setup_hint: object


class PathCheck(TypedDict):
    """Existence check for one resolved input or weight path, not content validation."""

    parameter: str
    path: str
    available: bool


class WeightsCheck(TypedDict):
    """Where a run's weights come from, checked locally without downloading.

    ``source`` is ``"argument"`` for a supplied ``weights_path``, ``"cache"`` for a
    completed managed download, ``"download"`` when the run will download them
    first, ``"manual"`` when a local ``weights_path`` is required, and ``None``
    for models without learned weights.
    """

    required: bool
    source: str | None
    path: str | None
    missing_files: NotRequired[list[str]]


class ImageCheck(TypedDict):
    """A NIfTI input whose header was read; tensors and geometry semantics are not checked."""

    parameter: str
    path: str
    shape: list[int] | None
    spacing_mm: NotRequired[list[float] | None]
    valid: bool
    reason: str | None


class ModelReadiness(TypedDict):
    """One model's install and Metal check, without any run arguments.

    ``runtime_ready`` is the provider/import check combined with the Metal probe;
    ``reason`` joins every reported problem, or is ``None``. ``weights`` and
    ``memory`` describe a run that omits ``weights_path``.
    """

    id: str
    runtime_ready: bool
    reason: str | None
    setup_hint: object
    weights: WeightsCheck
    memory: MemoryCheck


class ReadinessSummary(TypedDict):
    """Aggregate readiness counts across all discovered models."""

    total_models: int
    runtime_ready_count: int
    runtime_not_ready_count: int
    weights_cached_count: int
    weights_download_count: int
    weights_manual_count: int
    not_ready_ids: list[str]
    manual_weights_ids: list[str]


class ReadinessPayload(TypedDict):
    """The shared MLX probe result and each requested or paged model's install check."""

    mlx_usable: bool
    models: list[ModelReadiness]
    total_count: NotRequired[int]
    offset: NotRequired[int]
    has_more: NotRequired[bool]
    summary: NotRequired[ReadinessSummary]


class RunCheck(TypedDict):
    """One run's check: runtime, arguments, paths, weights, NIfTI headers and memory.

    ``run_ready`` is ``False`` for a known blocker, ``None`` when no blocker was
    found but something could not be checked, and ``True`` when every check
    passed: runtime and Metal, argument binding, input and weight paths, weights
    supplied or cached, and every input file a readable NIfTI header. ``True``
    does not run the model or prove that weights and images are compatible.
    """

    id: str
    runtime_ready: bool
    run_ready: bool | None
    reason: str | None
    setup_hint: object
    arguments_valid: bool
    path_checks: list[PathCheck]
    weights: WeightsCheck
    image_checks: list[ImageCheck]
    memory: MemoryCheck


class PackagePayload(TypedDict):
    """A family requirement, its installed distribution version and model ids."""

    name: str
    version: str | None
    source: str
    models: list[str]


class FamilyPayload(TypedDict):
    """One MedMLX extra and its declared runtime packages."""

    name: str
    version: str | None
    packages: list[PackagePayload]


class PackageListPayload(TypedDict):
    """Family packages, models outside families, and discovery errors and warnings."""

    families: list[FamilyPayload]
    other_models: list[str]
    discovery_errors: list[DiscoveryError]
    discovery_warnings: list[DiscoveryWarning]


class CheckpointPayload(TypedDict):
    """Checkpoint source metadata; discovery of the runner does not qualify weights."""

    id: str
    label: str
    model_id: str
    source_url: str
    dataset: str
    input_channels: list[str]
    integration: Literal["named_adapter", "catalog_only"]
    asset_hint: str
    runner_installed: bool
    qualification: Literal["not_assessed_by_catalog"]


class CheckpointListPayload(TypedDict):
    """Checkpoint records and the catalog's qualification notice."""

    checkpoints: list[CheckpointPayload]
    notice: str
