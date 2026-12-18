"""Interpret model outputs and expose checked results to Python clients."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self, cast

from medmlx_core.outputs import Artifact, validate_outputs

from medmlx import dicom_seg, output_runner, outputs, provenance, registry
from medmlx.jobs import Jobs
from medmlx.payloads import (
    ExportedDicomSeg,
    JobPayload,
    JsonValue,
    OutputNamesFrom,
    OutputSummary,
    SegmentAlgorithmType,
    WorkerError,
)


def _declared_names(
    model_id: str | None, labels: Mapping[int, str] | None,
) -> tuple[Mapping[int, str] | None, OutputNamesFrom]:
    """Names from ``model_id``'s declaration when given, otherwise ``labels`` without provenance."""
    if model_id is None:
        return labels, None
    declared = registry.get_model(model_id).label_names()
    return declared, "declaration" if declared else None


def _named_summary(
    path: str | Path, names: Mapping[int, str] | None, source: OutputNamesFrom,
    root: str | Path | None, kind: str | None = None, *, frame: int = 0,
    image_path: str | Path | None = None,
) -> OutputSummary:
    summary = outputs.summarize_output(
        path, labels=names, root=root, artifact_kind=kind, frame=frame, image_path=image_path,
    )
    summary["names_from"] = source
    return summary


def _role_output(
    paths: Mapping[str, str], artifacts: Mapping[str, Artifact], role: str,
) -> tuple[str, Mapping[int, str] | None, OutputNamesFrom, str | None]:
    """Return one role's path and the label names its artifact assigns.

    Raises:
        LookupError: ``role`` is not a key of ``paths``.
    """
    if role not in paths:
        available = ", ".join(sorted(paths)) or "none"
        raise LookupError(f"No output role {role!r}; available roles: {available}")
    entry = artifacts.get(role)
    names = None if entry is None else outputs.artifact_names(entry)
    kind = entry["kind"] if entry else None
    return paths[role], names, None if names is None else "outputs", kind


def _job_metadata(
    jobs: Jobs, path: str | Path, *, job_id: str | None, model_id: str | None,
) -> tuple[Mapping[int, str] | None, OutputNamesFrom, str | None, str | None]:
    """Return names, kind and producer for one resolved, validated job output."""
    if job_id is not None:
        job = jobs.get(job_id).to_payload()
        if job["state"] == "completed" and "outputs_error" not in job:
            run = RunResult.from_job(job, jobs.root)
            file = (jobs.root / Path(path).expanduser()).resolve()
            match: tuple[RunResult | CaseResult, str] | None = None
            for result in (run, *run.cases):
                # Prefer the documented role if multiple roles name the same file.
                for role in dict.fromkeys((*result.artifacts, *result.outputs)):
                    candidate = Path(result.outputs[role]).expanduser()
                    if (jobs.root / candidate).resolve() != file:
                        continue
                    if match is not None:
                        raise ValueError("Output path belongs to multiple cases")
                    match = result, role
                    break
            if match is not None:
                result, role = match
                _, names, source, kind = _role_output(result.outputs, result.artifacts, role)
                if kind is None:
                    names, source = _declared_names(model_id, None)
                producer = provenance.segmentation_producer(job["model_id"], result.details)
                return names, source, kind, producer
    names, source = _declared_names(model_id, None)
    return names, source, None, None


def summarize_job_output(
    jobs: Jobs, path: str | Path, *, job_id: str | None, model_id: str | None,
    frame: int = 0, image_path: str | Path | None = None,
    _read_path: str | Path | None = None, _read_image_path: str | Path | None = None,
) -> OutputSummary:
    """Summarize an output for the MCP server, naming labels from a session job.

    Names come from ``job_id``'s artifact for ``path``, then from ``model_id``'s
    declaration. Paths resolve against the session root.

    Raises:
        LookupError: A job or model id is unknown.
        ValueError: Unsupported image or mask format.
        FileNotFoundError: ``path`` does not exist.
        ImportError: nibabel is not installed.
    """
    names, source, kind, _ = _job_metadata(jobs, path, job_id=job_id, model_id=model_id)
    return output_runner.summarize_output(
        path if _read_path is None else _read_path,
        labels=names,
        names_from=source, artifact_kind=kind, frame=frame,
        image_path=image_path if _read_path is None else _read_image_path,
        root=jobs.root if _read_path is None else None,
    )


def preview_job_output_with_summary(
    jobs: Jobs, path: str | Path, *, job_id: str | None, model_id: str | None,
    image_path: str | Path | None, _read_path: str | Path | None = None,
    _read_image_path: str | Path | None = None, frame: int = 0,
    axis: outputs.PreviewAxis = "axial", slice_index: int | None = None,
    montage: int | None = None, window: outputs.PreviewWindow | None = None,
    focus_label: int | None = None, grid_overlay: bool = False,
) -> tuple[bytes, OutputSummary]:
    """Render the job preview and its structured report from the same volume and label map."""
    names, source, kind, _ = _job_metadata(jobs, path, job_id=job_id, model_id=model_id)
    return output_runner.preview_with_summary(
        path if _read_path is None else _read_path,
        image_path=image_path if _read_path is None else _read_image_path,
        labels=names,
        names_from=source, artifact_kind=kind, frame=frame,
        axis=axis, slice_index=slice_index, montage=montage,
        window=window, focus_label=focus_label, grid_overlay=grid_overlay,
        root=jobs.root if _read_path is None else None,
    )


def summarize_output(
    path: str | Path, *, model_id: str | None = None, root: str | Path | None = None,
    labels: Mapping[int, str] | None = None, frame: int = 0,
    image_path: str | Path | None = None,
) -> OutputSummary:
    """Summarize NIfTI intensities or label volumes, or count labels in a PNG mask.

    For NIfTI, shape retains all axes and measurements describe the selected
    zero-based frame. The fourth axis varies fastest for higher-dimensional files.
    ``model_id`` names labels from that model's declaration and sets
    ``names_from`` to ``declaration``; otherwise ``labels`` supplies names and
    ``names_from`` is None. Supply ``image_path`` on a matching 3D NIfTI grid to
    include per-label ROI intensity statistics, 3D bounding box, centroid,
    equivalent diameter and axial longest diameter. Relative paths resolve against
    ``root`` (the current directory by default). ``RunResult.summarize`` names
    labels from a run's own outputs instead.

    Raises:
        LookupError: ``model_id`` is unknown.
        ValueError: Unsupported image or mask format or mismatched grids.
        FileNotFoundError: ``path`` does not exist.
        ImportError: nibabel is not installed.
    """
    names, source = _declared_names(model_id, labels)
    return _named_summary(path, names, source, root, frame=frame, image_path=image_path)


def preview_output(
    path: str | Path, *, model_id: str | None = None, image_path: str | Path | None = None,
    root: str | Path | None = None, labels: Mapping[int, str] | None = None, frame: int = 0,
    axis: outputs.PreviewAxis = "axial", slice_index: int | None = None,
    montage: int | None = None, window: outputs.PreviewWindow | None = None,
    focus_label: int | None = None, grid_overlay: bool = False,
) -> bytes:
    """Render NIfTI slice(s) as PNG bytes with a label legend, over ``image_path`` when given.

    For NIfTI, frame selects the same zero-based frame in the output and any
    multiframe background. A static background applies to every output frame.
    A model declaration or an explicit ``labels`` map supplies the legend names,
    as in ``summarize_output``. PNG text fields contain
    ``labels`` as JSON and ``names_from`` as ``declaration`` or ``null``.

    Raises:
        LookupError: ``model_id`` is unknown.
        ValueError: Unsupported image format, invalid preview options or mismatched grids.
        FileNotFoundError: A path does not exist.
        ImportError: nibabel or Pillow is not installed.
    """
    png, _ = preview_with_summary(
        path, model_id=model_id, image_path=image_path, root=root, labels=labels, frame=frame,
        axis=axis, slice_index=slice_index, montage=montage, window=window,
        focus_label=focus_label, grid_overlay=grid_overlay,
    )
    return png


def preview_with_summary(
    path: str | Path, *, model_id: str | None = None, image_path: str | Path | None = None,
    root: str | Path | None = None, labels: Mapping[int, str] | None = None, frame: int = 0,
    axis: outputs.PreviewAxis = "axial", slice_index: int | None = None,
    montage: int | None = None, window: outputs.PreviewWindow | None = None,
    focus_label: int | None = None, grid_overlay: bool = False,
) -> tuple[bytes, OutputSummary]:
    """Return the rendered PNG and measurements from the same selected frame."""
    names, source = _declared_names(model_id, labels)
    return outputs.preview_with_summary(
        path, image_path=image_path, labels=names, names_from=source, root=root, frame=frame,
        axis=axis, slice_index=slice_index, montage=montage, window=window,
        focus_label=focus_label, grid_overlay=grid_overlay,
    )


def export_dicom_seg(
    mask_path: str | Path,
    dicom_dir: str | Path,
    output_path: str | Path,
    *,
    series_uid: str | None = None,
    model_id: str | None = None,
    labels: Mapping[int, str] | None = None,
    series_description: str | None = None,
    algorithm_type: SegmentAlgorithmType | None = None,
    root: str | Path | None = None,
) -> ExportedDicomSeg:
    """Export a 3D NIfTI segmentation mask as a bit-packed ``BINARY`` DICOM SEG file.

    ``model_id`` names labels from that model's declaration, sets
    ``names_from`` to ``declaration``, and defaults ``algorithm_type`` to
    ``"AUTOMATIC"``; otherwise ``labels`` supplies names, ``names_from`` is
    None, and ``algorithm_type`` defaults to ``"MANUAL"`` (no AI algorithm
    identification). Pass ``algorithm_type`` explicitly (``"AUTOMATIC"``,
    ``"SEMIAUTOMATIC"``, or ``"MANUAL"``) to override. ``RunResult`` and
    ``CaseResult`` ``export_dicom_seg`` methods name labels from run outputs.
    The NIfTI mask must align physically with the source DICOM series without
    resampling; existing output entries are never replaced. Relative paths
    resolve against ``root`` (the current directory by default).

    Raises:
        LookupError: ``model_id`` is unknown.
        FileNotFoundError: ``mask_path`` does not exist.
        NotADirectoryError: ``dicom_dir`` is not a folder.
        FileExistsError: ``output_path`` already exists (including a symlink).
        ValueError: Invalid mask, empty mask, mismatched geometry, missing DICOM
            frame of reference, invalid ``algorithm_type``, or non-``.dcm`` path.
        ImportError: ``highdicom``, ``pydicom``, ``SimpleITK``, or ``nibabel`` is missing.
    """
    names, source = _declared_names(model_id, labels)
    return dicom_seg.export_dicom_seg(
        mask_path,
        dicom_dir,
        output_path,
        series_uid=series_uid,
        labels=names,
        names_from=source,
        series_description=series_description,
        algorithm_name=model_id,
        algorithm_type=algorithm_type,
        root=root,
    )


def export_job_dicom_seg(
    jobs: Jobs,
    mask_path: str | Path,
    dicom_dir: str | Path,
    output_path: str | Path,
    *,
    job_id: str | None = None,
    model_id: str | None = None,
    series_uid: str | None = None,
    series_description: str | None = None,
    algorithm_type: SegmentAlgorithmType | None = None,
    _read_mask_path: str | Path | None = None,
    _read_dicom_dir: str | Path | None = None,
    _write_output_path: str | Path | None = None,
) -> ExportedDicomSeg:
    """Export a NIfTI mask as DICOM SEG in the supervised parser process for MCP callers."""
    if model_id is not None and not model_id.strip():
        raise ValueError("model_id must be a nonempty model ID")
    names, source, kind, producer = _job_metadata(jobs, mask_path, job_id=job_id, model_id=model_id)
    return output_runner.export_dicom_seg(
        mask_path if _read_mask_path is None else _read_mask_path,
        dicom_dir if _read_dicom_dir is None else _read_dicom_dir,
        output_path if _write_output_path is None else _write_output_path,
        series_uid=series_uid,
        labels=names,
        names_from=source,
        artifact_kind=kind,
        series_description=series_description,
        algorithm_name=model_id if model_id is not None else producer,
        algorithm_type=algorithm_type,
        root=jobs.root if _read_mask_path is None else None,
    )


class ModelRunError(RuntimeError):
    """A model run that failed or was cancelled, with the worker's reported error.

    ``category`` names the shared ``medmlx_core`` error the provider raised
    (``InvalidInputError``, ``AssetNotReadyError``, ``MissingDependencyError``
    or ``ModelExecutionError``), or is None for other exceptions, crashes and
    cancellations. ``error_type`` is the raised class name and ``hint`` the
    provider's setup hint, when reported. ``job`` is the final job payload,
    including its log tail.
    """

    def __init__(self, job: JobPayload) -> None:
        """Keep the job's identity and reported error; the message names the model."""
        error = job.get("error")
        self.job = job
        self.job_id = job["job_id"]
        self.model_id = job["model_id"]
        self.state = job["state"]
        self.error_type = error["type"] if error else None
        self.category = error.get("category") if error else None
        self.hint = error.get("hint") if error else None
        message = error["message"] if error else f"Worker exited with {job['exit_code']}"
        super().__init__(f"{self.model_id}: {message}")


@dataclass(frozen=True)
class CaseResult:
    """One case of a cohort run, in input order.

    ``index`` is the case's position in the submitted ``cases``. ``ok`` is False
    when the case raised; ``error`` then holds the worker's error packet (type,
    message and, when known, category and hint) and ``outputs``, ``artifacts`` and
    ``details`` are empty. For a successful case ``outputs`` and ``artifacts`` are
    checked with ``validate_outputs`` exactly as for a single run, and ``result``
    is the provider's raw case result. Invalid output metadata fails the case
    with an InvalidOutput error and the reason in ``outputs_error``, even without
    a checkpoint. ``root`` is the directory relative output paths resolve against.
    """

    index: int
    ok: bool
    outputs: dict[str, str]
    artifacts: dict[str, Artifact]
    details: JsonValue
    error: WorkerError | None
    outputs_error: str | None
    result: JsonValue
    root: Path
    stage_seconds: dict[str, float] = field(default_factory=dict[str, float])
    case_id: str | None = None
    model_id: str | None = None

    def summarize(
        self, role: str, *, frame: int = 0, image_path: str | Path | None = None,
    ) -> OutputSummary:
        """Summarize this case's output ``role``; see ``RunResult.summarize``."""
        path, names, source, kind = _role_output(self.outputs, self.artifacts, role)
        return _named_summary(
            path, names, source, self.root, kind, frame=frame, image_path=image_path,
        )

    def preview(
        self, role: str, image_path: str | Path | None = None, *, frame: int = 0,
        axis: outputs.PreviewAxis = "axial", slice_index: int | None = None,
        montage: int | None = None, window: outputs.PreviewWindow | None = None,
        focus_label: int | None = None, grid_overlay: bool = False,
    ) -> bytes:
        """Render this case's output ``role``; see ``RunResult.preview``."""
        path, names, source, kind = _role_output(self.outputs, self.artifacts, role)
        return outputs.preview_output(
            path, image_path=image_path, labels=names, names_from=source, root=self.root,
            artifact_kind=kind, frame=frame, axis=axis, slice_index=slice_index,
            montage=montage, window=window, focus_label=focus_label, grid_overlay=grid_overlay,
        )

    def export_dicom_seg(
        self,
        role: str,
        dicom_dir: str | Path,
        output_path: str | Path,
        *,
        series_uid: str | None = None,
        series_description: str | None = None,
        algorithm_type: SegmentAlgorithmType | None = None,
    ) -> ExportedDicomSeg:
        """Export this case's output ``role`` as a DICOM SEG file; see ``RunResult``."""
        path, names, source, kind = _role_output(self.outputs, self.artifacts, role)
        return dicom_seg.export_dicom_seg(
            path,
            dicom_dir,
            output_path,
            series_uid=series_uid,
            labels=names,
            names_from=source,
            artifact_kind=kind,
            series_description=series_description,
            algorithm_name=provenance.segmentation_producer(self.model_id, self.details),
            algorithm_type=algorithm_type,
            root=self.root,
        )

    @classmethod
    def from_entry(
        cls, entry: Mapping[str, JsonValue], root: Path, *, model_id: str | None = None,
    ) -> Self:
        """Build a case from one ``cases`` entry of a cohort run rooted at ``root``.

        The cohort worker already validated each successful case and recorded an
        invalid one as ``outputs_error``, so validation here never raises for a
        job that ``Jobs`` accepted; such cases keep empty outputs and artifacts.
        """
        index = cast(int, entry["index"])
        error = cast("WorkerError | None", entry.get("error"))
        outputs_error = cast("str | None", entry.get("outputs_error"))
        result = entry.get("result")
        paths: dict[str, str] = {}
        artifacts: dict[str, Artifact] = {}
        details: JsonValue = None
        if isinstance(result, dict):
            details = result.get("details")
            if entry["ok"] is True and outputs_error is None:
                paths, artifacts = validate_outputs(result)
        return cls(
            index, entry["ok"] is True, paths, artifacts, details, error, outputs_error, result,
            root, cast(dict[str, float], entry.get("stage_seconds", {})),
            cast(str | None, entry.get("case_id")), model_id,
        )


@dataclass(frozen=True)
class RunResult:
    """A completed model run: its output files by role and the full job record.

    ``outputs`` maps each role to the path the provider wrote and ``artifacts``
    maps the same roles to what each file holds (kind, coordinate space, labels).
    ``details`` is the provider result's ``details`` value, or None when absent.
    ``cases`` holds a cohort's per-case ``CaseResult`` entries in input order and
    is empty for an ordinary run; a cohort has no top-level ``outputs``.
    ``result`` is the whole provider result, for fields beyond those. ``job`` is
    the final job payload with ``log_tail``, memory metrics and ``outputs_error``.
    ``root`` is the run's root, which relative ``outputs`` paths resolve against.

    A run whose provider reported invalid output metadata still completes: the job
    carries ``outputs_error``, ``outputs`` and ``artifacts`` are empty, and the
    unchecked values stay in ``result`` and ``job``.
    """

    outputs: dict[str, str]
    artifacts: dict[str, Artifact]
    details: JsonValue
    cases: list[CaseResult]
    result: JsonValue
    job: JobPayload
    root: Path

    @property
    def stage_seconds(self) -> dict[str, float]:
        """Seconds spent in each measured provider stage."""
        return self.job.get("stage_seconds", {})

    def summarize(
        self, role: str, *, frame: int = 0, image_path: str | Path | None = None,
    ) -> OutputSummary:
        """Summarize the output file of ``role``, a key of ``outputs``.

        Label names come from this run's ``artifacts`` entry for the role, with
        ``names_from`` set to ``outputs``; a role without artifact labels has
        unnamed labels and ``names_from`` None. See ``summarize_output`` for
        the summary itself.

        Raises:
            LookupError: ``role`` is not a key of ``outputs``; the message lists them.
            ValueError: Unsupported image or mask format.
            FileNotFoundError: The file does not exist.
            ImportError: nibabel is not installed.
        """
        path, names, source, kind = _role_output(self.outputs, self.artifacts, role)
        return _named_summary(
            path, names, source, self.root, kind, frame=frame, image_path=image_path,
        )

    def preview(
        self, role: str, image_path: str | Path | None = None, *, frame: int = 0,
        axis: outputs.PreviewAxis = "axial", slice_index: int | None = None,
        montage: int | None = None, window: outputs.PreviewWindow | None = None,
        focus_label: int | None = None, grid_overlay: bool = False,
    ) -> bytes:
        """Render the output file of ``role`` as PNG bytes, over ``image_path`` when given.

        Labels are named as in ``summarize``; a relative ``image_path`` resolves
        against ``root``. See ``preview_output`` for the rendering.

        Raises:
            LookupError: ``role`` is not a key of ``outputs``; the message lists them.
            ValueError: Unsupported image format or mismatched grids.
            FileNotFoundError: A file does not exist.
            ImportError: nibabel or Pillow is not installed.
        """
        path, names, source, kind = _role_output(self.outputs, self.artifacts, role)
        return outputs.preview_output(
            path, image_path=image_path, labels=names, names_from=source, root=self.root,
            artifact_kind=kind, frame=frame, axis=axis, slice_index=slice_index,
            montage=montage, window=window, focus_label=focus_label, grid_overlay=grid_overlay,
        )

    def export_dicom_seg(
        self,
        role: str,
        dicom_dir: str | Path,
        output_path: str | Path,
        *,
        series_uid: str | None = None,
        series_description: str | None = None,
        algorithm_type: SegmentAlgorithmType | None = None,
    ) -> ExportedDicomSeg:
        """Export the mask file of ``role`` as a bit-packed ``BINARY`` DICOM SEG file.

        Label names come from this run's ``artifacts`` entry for the role, with
        ``names_from`` set to ``outputs``. The algorithm defaults to ``"AUTOMATIC"``
        when the run identifies the segmenter. Relative paths resolve against ``root``. See
        ``export_dicom_seg`` for alignment and output rules.

        Raises:
            LookupError: ``role`` is not a key of ``outputs``; the message lists them.
            FileNotFoundError: The mask file does not exist.
            NotADirectoryError: ``dicom_dir`` is not a folder.
            FileExistsError: ``output_path`` already exists.
            ValueError: Non-mask artifact, empty mask, mismatched grids, or non-``.dcm`` target.
            ImportError: ``highdicom``, ``pydicom``, ``SimpleITK``, or ``nibabel`` is missing.
        """
        path, names, source, kind = _role_output(self.outputs, self.artifacts, role)
        return dicom_seg.export_dicom_seg(
            path,
            dicom_dir,
            output_path,
            series_uid=series_uid,
            labels=names,
            names_from=source,
            artifact_kind=kind,
            series_description=series_description,
            algorithm_name=provenance.segmentation_producer(self.job["model_id"], self.details),
            algorithm_type=algorithm_type,
            root=self.root,
        )

    @classmethod
    def from_job(cls, job: JobPayload, root: Path) -> Self:
        """Build the result of a completed job run at ``root``, checking its outputs."""
        result = job.get("result")
        paths: dict[str, str] = {}
        artifacts: dict[str, Artifact] = {}
        details: JsonValue = None
        cases: list[CaseResult] = []
        if isinstance(result, dict):
            details = result.get("details")
            entries = result.get("cases")
            if isinstance(entries, list):
                cases = [
                    CaseResult.from_entry(
                        cast(dict[str, JsonValue], entry), root, model_id=job["model_id"],
                    )
                    for entry in entries
                ]
            elif "outputs_error" not in job:
                paths, artifacts = validate_outputs(result)
        return cls(paths, artifacts, details, cases, result, job, root)
