"""Extract ROI radiomics on the original CT using named TotalSegmentator structures."""

from __future__ import annotations

import csv
import json
import os
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal, cast

from medmlx_core.declarations import ModelDeclaration
from medmlx_core.errors import InvalidInputError, ModelExecutionError
from medmlx_core.outputs import CheckedOutputs, artifact

from medmlx.cohort_files import csv_cell
from medmlx.payloads import JsonValue
from medmlx.provenance import radiomics

if TYPE_CHECKING:
    from mlxradiomics.imaging.spatial import LoadedCase

MODEL: ModelDeclaration = {
    "id": "segment-radiomics",
    "label": "CT segmentation and ROI radiomics",
    "task": "workflow",
    "run": "medmlx.workflows.segment_radiomics:run",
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
    return {
        "ready": not missing, "reason": f"Missing {', '.join(missing)}" if missing else None,
        "setup_hint": "Install medmlx[segment,vision]." if missing else None,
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


def _multi_region_features(
    case: LoadedCase, labels: dict[str, int], case_id: str, params_path: str | Path | None,
    stage: Path,
) -> CheckedOutputs:
    """Share source-grid preparation and collect ROI reports without per-label files."""
    import numpy as np
    from mlxradiomics import extract
    from mlxradiomics.config.parameters import ExtractionParameters, load_params, parse_params
    from mlxradiomics.config.settings import Settings
    from mlxradiomics.config.spatial import ImageSettings
    from mlxradiomics.config.transforms import TransformSettings
    from mlxradiomics.contracts.json import json_safe
    from mlxradiomics.contracts.metadata import file_metadata, report_details
    from mlxradiomics.imaging.spatial import prepare_image_pair

    try:
        ndim = case.dimension()
        params = (
            parse_params(load_params(Path(params_path).expanduser()), ndim=ndim)
            if params_path
            else ExtractionParameters(Settings(), ImageSettings(), TransformSettings())
        )
        image, mask = case.volumes()
    except (ValueError, RuntimeError, OSError, EOFError) as error:
        raise InvalidInputError(str(error)) from error

    rows: list[dict[str, str]] = []
    reports: list[dict[str, object]] = []
    pair = None
    for name, label in labels.items():
        settings = replace(params.settings, label=label)
        try:
            # Only the source-grid path returns the original mask. Crops and
            # resampling depend on each label's bounds and must run separately.
            if pair is None:
                pair = prepare_image_pair(
                    image, mask, settings=settings, image_settings=params.image_settings,
                )
            elif not np.any(mask.array == label):
                raise ValueError("selected label is absent from mask")
        except (ValueError, RuntimeError, OSError, EOFError) as error:
            raise InvalidInputError(str(error)) from error
        try:
            result = extract(
                pair.image.array, pair.mask.array, spacing=pair.image.spacing,
                settings=replace(settings, normalize=False, remove_outliers=None),
                transforms=params.transforms, mode="roi",
            )
        except ValueError as error:
            raise InvalidInputError(str(error)) from error
        except (RuntimeError, ImportError, MemoryError) as error:
            raise ModelExecutionError(f"mlxradiomics extraction failed: {error}") from error
        metadata = file_metadata(
            result.metadata, pair.image, settings=settings, source_geometry=pair.source_geometry,
            image_settings=params.image_settings,
        )
        if pair.mask is not mask:
            pair = None
        features = {key: json_safe(result.features[key]) for key in sorted(result.features)}
        report = {
            "details": json_safe(report_details(metadata, count=len(features))),
            "features": features, "mode": "roi", "schema_version": 2,
        }
        key = {"case_id": case_id, "structure": name, "label": label}
        reports.append({**key, "report": report})
        csv_row = {
            item_key: csv_cell(cast(JsonValue, item_value))
            for item_key, item_value in {
                **key,
                **features,
            }.items()
        }
        rows.append(csv_row)

    table = stage / "features.csv"
    with table.open("w", newline="", encoding="utf-8") as stream:
        columns = dict.fromkeys(key for row in rows for key in row)
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    features = stage / "features.json"
    features.write_text(json.dumps({"regions": reports}, allow_nan=False), encoding="utf-8")
    return CheckedOutputs(
        {"features": str(features), "features_table": str(table)},
        {"features": artifact(kind="report", coordinate_space="not_applicable"),
         "features_table": artifact(kind="measurement", coordinate_space="not_applicable")},
    )


def run(
    *, image_path: str | Path, structure: str | list[str], output_dir: str | Path,
    case_id: str | None = None,
    weights_path: str | Path | None = None, params_path: str | Path | None = None,
    mode: Literal["standard", "fast", "coarse"] = "standard",
) -> dict[str, object]:
    """Segment once and publish the source-grid mask, feature JSON and CSV together.

    Args:
        image_path: Original 3D CT in Hounsfield units, in NIfTI format.
        structure: One canonical name for a single ROI report, or a list for a per-organ table.
        case_id: Case identifier for table rows. Defaults to the CT filename stem.
        output_dir: New directory for the mask and the two ROI feature files.
        weights_path: Optional TotalSegmentator weights folder.
        params_path: Optional radiomics YAML. The selected structure sets the mask label.
        mode: TotalSegmentator segmentation resolution.
    """
    from mlxradiomics.imaging.spatial import LoadedCase
    from mlxradiomics.medmlx import extract_case
    from totalsegmentator_mlx.medmlx import run as segment

    names = _names(structure)
    identifier = _case_id(image_path, case_id)
    destination = Path(output_dir).expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Output directory already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".segment-radiomics-") as temporary:
        # Providers can return canonical paths even when the output parent is a symlink.
        stage = Path(temporary).resolve() / "results"
        segmented = segment(
            image_path=image_path, output_dir=stage, weights_path=weights_path,
            classes=names, mode=mode,
        )
        mask = segmented["artifacts"]["mask"]
        mask_path = segmented["outputs"]["mask"]
        case = LoadedCase(Path(image_path).expanduser(), Path(mask_path))
        labels: dict[str, int] = {}
        for name in names:
            matches = [row["value"] for row in mask.get("labels") or () if row["name"] == name]
            if len(matches) != 1 or matches[0] <= 0:
                raise ValueError(f"Mask has no unique foreground label for {name!r}")
            labels[name] = matches[0]
        if isinstance(structure, str):
            measured = extract_case(
                case, output_dir=stage, params_path=params_path, label=labels[structure],
            )
            paths, artifacts = measured["outputs"], measured["artifacts"]
            details: dict[str, object] = {"structure": structure, "label": labels[structure],
                                          "mode": mode}
        else:
            paths, artifacts = _multi_region_features(
                case, labels, identifier, params_path, stage,
            )
            details = {"case_id": identifier, "structures": names, "mode": mode}
        paths = {"mask": mask_path, **paths}
        artifacts = {"mask": mask, **artifacts}
        outputs = {
            role: str(destination / Path(path).relative_to(stage)) for role, path in paths.items()
        }
        details["provenance"] = radiomics(
            segmented, weights_path, labels, mode, multiple=not isinstance(structure, str),
            segment=segment,
        )
        stage.rename(destination)
    return {"outputs": outputs, "artifacts": artifacts, "details": details}
