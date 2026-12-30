"""Extract ROI radiomics on the original CT using named TotalSegmentator structures."""

from __future__ import annotations

import csv
import errno
import json
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from medmlx_core.declarations import ModelDeclaration
from medmlx_core.errors import InvalidInputError, ModelExecutionError
from medmlx_core.outputs import CheckedOutputs, artifact, validate_outputs
from medmlx_core.runtime import import_mlx
from packaging.version import Version

from medmlx.cohort_files import csv_cell
from medmlx.families import installed_version
from medmlx.grids import check_paths
from medmlx.provenance import radiomics

if TYPE_CHECKING:
    from mlxradiomics.contracts.types import RegionReport
    from totalsegmentator_mlx.medmlx import TotalSegmentatorModel

Mode = Literal["standard", "fast", "coarse"]

MODEL: ModelDeclaration = {
    "id": "segment-radiomics",
    "label": "CT segmentation and ROI radiomics",
    "task": "workflow",
    "run": "medmlx.workflows.segment_radiomics:run",
    "cohort": "medmlx.workflows.segment_radiomics:load_model",
    "validate_arguments": "medmlx.workflows.segment_radiomics:validate_arguments",
    "input_requirements": [{"images": {"image_path": {"modality": "CT", "units": "HU"}}}],
    "readiness": "medmlx.workflows.segment_radiomics:readiness",
    "weights_from": {"weights_path": "totalsegmentator"},
    "summary": "Segment named CT structures and extract radiomics for each label.",
    "example_arguments": {
        "image_path": "ct.nii.gz", "structure": "liver", "output_dir": "liver-radiomics",
    },
}


def readiness() -> dict[str, object]:
    """Check for both independently installed providers before a run."""
    missing = [name for name in ("totalsegmentator_mlx", "mlxradiomics") if find_spec(name) is None]
    reason = f"Missing {', '.join(missing)}" if missing else None
    version = installed_version("mlxradiomics")
    if not reason and version and Version(version) < Version("1.5.0"):
        reason = "Multi-region extraction requires mlxradiomics 1.5.0 or later"
    return {
        "ready": reason is None, "reason": reason,
        "setup_hint": "Install medmlx[segment,vision]." if reason else None,
    }


def _names(structure: object) -> list[str]:
    if isinstance(structure, str):
        structure = [structure]
    if not isinstance(structure, list) or not structure:
        raise ValueError("structure must be a name or a non-empty list of names")
    names: list[str] = []
    for name in cast(list[object], structure):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("structure names must be non-empty strings")
        names.append(name)
    if len(set(names)) != len(names):
        raise ValueError("structure names must be unique")
    return names


def _validate_case_id(identifier: object) -> str:
    """Reject missing, non-string or blank case identifiers."""
    if not isinstance(identifier, str) or not identifier.strip():
        raise ValueError("case_id must be non-empty text")
    return identifier


def _case_id(image_path: str | os.PathLike[str], case_id: str | None) -> str:
    """Resolve ``case_id`` or derive it from ``image_path`` without touching disk."""
    stem = Path(image_path).name.removesuffix(".gz").removesuffix(".nii")
    return _validate_case_id(case_id if case_id is not None else stem)


def validate_arguments(
    *,
    structure: object,
    image_path: str | os.PathLike[str] | None = None,
    case_id: object = None,
    **_: object,
) -> None:
    """Validate workflow arguments without touching the filesystem."""
    _names(structure)
    if case_id is not None:
        _validate_case_id(case_id)
    elif image_path is not None:
        _case_id(image_path, None)


def _write_regions(
    extracted: dict[int, RegionReport], labels: dict[str, int], case_id: str, stage: Path,
) -> CheckedOutputs:
    """Keep provider reports intact and emit rows in the requested structure order."""
    if list(extracted) != list(labels.values()):
        raise ModelExecutionError("Radiomics returned unexpected labels or label order")
    reports: list[dict[str, object]] = []
    table = stage / "features.csv"
    with table.open("x", newline="", encoding="utf-8") as stream:
        columns = dict.fromkeys(k for report in extracted.values() for k in report["features"])
        writer = csv.writer(stream)
        writer.writerow(["case_id", "structure", "label", *columns])
        for name, label in labels.items():
            report = extracted[label]
            if report["details"]["label"] != label:
                raise ModelExecutionError(f"Radiomics report has the wrong label for {name!r}")
            reports.append({
                "case_id": case_id, "structure": name, "label": label, "report": report,
            })
            # Only identifiers are free text. Schema-2 numeric strings include "-Infinity".
            values = report["features"]
            for value in values.values():
                if type(value) in (int, float):
                    continue
                if value not in ("NaN", "Infinity", "-Infinity"):
                    raise ModelExecutionError(f"Invalid radiomics feature value for {name!r}")
            writer.writerow([
                csv_cell(case_id), csv_cell(name), label, *(values.get(k) for k in columns),
            ])
    features = stage / "features.json"
    with features.open("x", encoding="utf-8") as stream:
        json.dump({"regions": reports}, stream, allow_nan=False)
    return CheckedOutputs(
        {"features": str(features), "features_table": str(table)},
        {"features": artifact(kind="report", coordinate_space="not_applicable"),
         "features_table": artifact(kind="measurement", coordinate_space="not_applicable")},
    )


def _staged_file(stage: Path, paths: dict[str, str], role: str) -> Path:
    """Require a complete, local file before making the result directory visible."""
    path = Path(paths.get(role, ""))
    if (
        path.parent != stage or stage.is_symlink() or path.is_symlink()
        or not path.is_file() or not path.stat().st_size
    ):
        raise ModelExecutionError(f"Missing or invalid staged {role} output")
    return path


def _publish_directory(stage: Path, destination: Path) -> None:
    """Publish a staged directory atomically without replacing an existing destination."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Output directory already exists: {destination}")
    try:
        os.rename(stage, destination)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        hidden = Path(tempfile.mkdtemp(prefix=".segment-radiomics-", dir=destination.parent))
        try:
            shutil.copytree(stage, hidden, dirs_exist_ok=True)
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(f"Output directory already exists: {destination}")
            os.rename(hidden, destination)
        except BaseException:
            shutil.rmtree(hidden, ignore_errors=True)
            raise


def run(
    *, image_path: str | Path, structure: str | list[str], output_dir: str | Path,
    case_id: str | None = None,
    weights_path: str | Path | None = None, params_path: str | Path | None = None,
    mode: Mode = "standard",
) -> dict[str, object]:
    """Segment once and publish the source-grid mask, feature JSON and CSV together.

    To process several CTs without reloading the segmenter, use :func:`load_model`.

    Args:
        image_path: Original 3D CT in Hounsfield units, in NIfTI format.
        structure: One canonical name for a single ROI report, or a list for a per-organ table.
        case_id: Case identifier for table rows. Defaults to the CT filename stem.
        output_dir: New directory for the mask and the two ROI feature files.
        weights_path: Optional TotalSegmentator weights folder.
        params_path: Optional radiomics YAML. The selected structure sets the mask label.
        mode: TotalSegmentator segmentation resolution.
    """
    from totalsegmentator_mlx.medmlx import run as segment

    return _run_case(
        segment, image_path=image_path, structure=structure, output_dir=output_dir,
        case_id=case_id, weights_path=weights_path, params_path=params_path, mode=mode,
    )


class SegmentRadiomicsModel:
    """Segmentation and radiomics with TotalSegmentator kept loaded until closed.

    :meth:`run` has the :func:`run` contract without ``weights_path``. CTs run one at a time.
    """

    def __init__(self, *, weights_path: str | Path | None = None) -> None:
        """Check both providers and resolve the weights folder, downloading it if omitted."""
        from totalsegmentator_mlx.medmlx import load_model as load_segmenter

        _require_extractors()
        self._weights_path = weights_path
        self._segmenter: TotalSegmentatorModel | None = load_segmenter(weights_path=weights_path)

    def run(
        self, *, image_path: str | Path, structure: str | list[str], output_dir: str | Path,
        case_id: str | None = None, params_path: str | Path | None = None,
        mode: Mode = "standard",
    ) -> dict[str, object]:
        """Segment one CT and extract its features; see :func:`run`.

        Raises:
            RuntimeError: The model is closed.
        """
        if self._segmenter is None:
            raise RuntimeError("Segmentation and radiomics model is closed")
        try:
            return _run_case(
                self._segmenter.run, image_path=image_path, structure=structure,
                output_dir=output_dir, case_id=case_id, weights_path=self._weights_path,
                params_path=params_path, mode=mode, loaded=True,
            )
        finally:
            # Return this case's freed buffers before the next case.
            import_mlx().clear_cache()

    def close(self) -> None:
        """Release the networks; later :meth:`run` calls raise ``RuntimeError``."""
        if self._segmenter is not None:
            self._segmenter.close()
            self._segmenter = None

    def __enter__(self) -> SegmentRadiomicsModel:
        """Return this model for a ``with`` block that closes it on exit."""
        return self

    def __exit__(self, *_: object) -> None:
        """Close the model."""
        self.close()


def load_model(*, weights_path: str | Path | None = None) -> SegmentRadiomicsModel:
    """Load TotalSegmentator once to measure several CTs, or for a MedMLX cohort."""
    return SegmentRadiomicsModel(weights_path=weights_path)


def _require_extractors() -> None:
    """Refuse a radiomics package without the multi-region interface before segmenting."""
    try:
        provider = import_module("mlxradiomics.medmlx")
        _ = provider.run, provider.extract_regions
    except (ImportError, AttributeError) as error:
        raise InvalidInputError(
            "Install medmlx[segment,vision] with mlxradiomics 1.5.0 or later"
        ) from error


def _run_case(
    segment: Callable[..., Mapping[str, object]], *, image_path: str | Path,
    structure: str | list[str], output_dir: str | Path, case_id: str | None,
    weights_path: str | Path | None, params_path: str | Path | None, mode: Mode,
    loaded: bool = False,
) -> dict[str, object]:
    """Run one CT through ``segment``, which already holds its weights when ``loaded``."""
    from totalsegmentator_mlx.medmlx import run as declared_segment

    names = _names(structure)
    identifier = _case_id(image_path, case_id)
    destination = Path(output_dir).expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Output directory already exists: {destination}")
    _require_extractors()
    from mlxradiomics.medmlx import extract_regions
    from mlxradiomics.medmlx import run as extract_radiomics

    destination.parent.mkdir(parents=True, exist_ok=True)
    # A supervised worker owns this directory and cleans it after cancellation.
    control = os.environ.get("MEDMLX_WORKER_CONTROL_DIR")
    with tempfile.TemporaryDirectory(
        dir=control if control and Path(control).is_dir() else None, prefix="segment-radiomics-",
    ) as temporary:
        # Providers can return canonical paths even when the output parent is a symlink.
        stage = Path(temporary).resolve() / "results"
        weights = {} if loaded else {"weights_path": weights_path}
        segmented = segment(
            image_path=image_path, output_dir=stage, classes=names, mode=mode, **weights,
        )
        seg_paths, seg_artifacts = validate_outputs(segmented)
        mask_path = _staged_file(stage, seg_paths, "mask")
        mask = seg_artifacts.get("mask")
        if not mask or mask["kind"] != "label_map" or mask.get("grid_of") != "image_path":
            raise ModelExecutionError("Expected a TotalSegmentator label map on the input CT grid")
        check_paths({"image_path": Path(image_path).expanduser(), "mask": mask_path})
        labels: dict[str, int] = {}
        for name in names:
            matches = [row["value"] for row in mask.get("labels") or () if row["name"] == name]
            if len(matches) != 1 or matches[0] <= 0:
                raise ValueError(f"Mask has no unique foreground label for {name!r}")
            labels[name] = matches[0]
        if isinstance(structure, str):
            measured = extract_radiomics(
                image_path=image_path, mask_path=mask_path, output_dir=stage,
                params_path=params_path, label=labels[structure],
            )
            if measured["details"]["label"] != labels[structure]:
                raise ModelExecutionError(f"Radiomics report has the wrong label for {structure!r}")
            paths, artifacts = validate_outputs(measured)
            details: dict[str, object] = {"structure": structure, "label": labels[structure],
                                          "mode": mode}
        else:
            regions = extract_regions(
                image_path=image_path, mask_path=mask_path,
                labels=list(labels.values()), params_path=params_path,
            )
            paths, artifacts = _write_regions(regions, labels, identifier, stage)
            details = {"case_id": identifier, "structures": names, "mode": mode}
        # Radiomics shares the staging directory. Recheck the mask alongside its reports.
        paths = {**paths, "mask": str(mask_path)}
        artifacts = {**artifacts, "mask": mask}
        outputs: dict[str, str] = {}
        for role in ("mask", "features", "features_table"):
            path = _staged_file(stage, paths, role)
            if role not in artifacts:
                raise ModelExecutionError(f"Missing {role} artifact")
            outputs[role] = str(destination / path.name)
        if len(set(outputs.values())) != len(outputs):
            raise ModelExecutionError("Mask and radiomics results must use distinct files")
        details["provenance"] = radiomics(
            segmented, weights_path, labels, mode, multiple=not isinstance(structure, str),
            segment=declared_segment,
        )
        # Publish atomically by rename; across volumes, stage a hidden sibling copy first.
        _publish_directory(stage, destination)
    return {"outputs": outputs, "artifacts": artifacts, "details": details}
