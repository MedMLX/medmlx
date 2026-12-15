"""Extract ROI radiomics on the original CT using named TotalSegmentator structures."""

from __future__ import annotations

import csv
import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal, cast

from medmlx_core.declarations import ModelDeclaration
from medmlx_core.outputs import CheckedOutputs, artifact

from medmlx.cohort_files import csv_cell
from medmlx.payloads import JsonValue

if TYPE_CHECKING:
    from mlxradiomics.imaging.spatial import LoadedCase

MODEL: ModelDeclaration = {
    "id": "segment-radiomics",
    "label": "CT segmentation and ROI radiomics",
    "task": "workflow",
    "run": "medmlx.workflows.segment_radiomics:run",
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


def _multi_region_features(
    case: LoadedCase, labels: dict[str, int], case_id: str, params_path: str | Path | None,
    stage: Path, scratch: Path,
) -> CheckedOutputs:
    """Extract each label from the same loaded CT and retain its full provider report."""
    from mlxradiomics.medmlx import extract_case

    rows: list[dict[str, str]] = []
    reports: list[dict[str, object]] = []
    for name, label in labels.items():
        measured = extract_case(case, output_dir=scratch / str(label), params_path=params_path,
                                label=label)
        report = json.loads(Path(measured["outputs"]["features"]).read_text(encoding="utf-8"))
        key = {"case_id": case_id, "structure": name, "label": label}
        reports.append({**key, "report": report})
        csv_row = {
            item_key: csv_cell(cast(JsonValue, item_value))
            for item_key, item_value in {
                **key,
                **cast(dict[str, object], report["features"]),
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
    stem = Path(image_path).name.removesuffix(".gz").removesuffix(".nii")
    identifier = case_id if case_id is not None else stem
    if not isinstance(cast(object, identifier), str) or not identifier.strip():
        raise ValueError("case_id must be non-empty text")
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
                case, labels, identifier, params_path, stage, Path(temporary),
            )
            details = {"case_id": identifier, "structures": names, "mode": mode}
        paths = {"mask": mask_path, **paths}
        artifacts = {"mask": mask, **artifacts}
        outputs = {
            role: str(destination / Path(path).relative_to(stage)) for role, path in paths.items()
        }
        stage.rename(destination)
    return {"outputs": outputs, "artifacts": artifacts, "details": details}
