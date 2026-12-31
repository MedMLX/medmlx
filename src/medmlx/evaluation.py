"""Score a cohort of predicted masks against reference masks, one case at a time."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import fmean, quantiles, stdev
from typing import cast

from medmlx_core.files import write_atomic

from medmlx import output_runner
from medmlx.case_list import CASE, file_identity
from medmlx.cohort_files import csv_cell
from medmlx.cohort_qc import case_path, job_entries, job_mask, paired_files
from medmlx.mask_agreement import score_masks
from medmlx.output_runner import OutputBusyError
from medmlx.payloads import (
    EvaluationFailure,
    EvaluationLabel,
    EvaluationReport,
    JsonValue,
    LabelScore,
    ScoreSummary,
    StructureSummary,
)
from medmlx.restricted import RestrictedPathError, RestrictedRoot, new_output_directory

_SCORES = (
    "dice", "precision", "sensitivity", "hd95_mm", "mean_surface_distance_mm", "surface_dice",
    "volume_difference_ml", "volume_difference_percent",
)
_STATUSES = ("scored", "missed", "false_positive", "absent")


def _labels(items: Sequence[Mapping[str, object]]) -> list[EvaluationLabel]:
    """Reject malformed structures before any mask is read."""
    labels: list[EvaluationLabel] = []
    for item in items:
        if item.keys() != EvaluationLabel.__annotations__.keys():
            raise ValueError("Each label needs name, prediction and reference")
        name = item["name"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Each label needs a non-empty name")
        for key in ("prediction", "reference"):
            values = item[key]
            if not isinstance(values, list) or not values or not all(
                type(value) is int and value > 0 for value in cast(list[object], values)
            ):
                raise ValueError(f"{key} of {name!r} must list positive integer label values")
        labels.append(cast(EvaluationLabel, dict(item)))
    if len({label["name"] for label in labels}) != len(labels):
        raise ValueError("Label names must be unique")
    return labels


def _require_file_names(cases: Sequence[Mapping[str, object]]) -> None:
    """Make sure that each case ID can stand for one file in the ``reference`` pattern."""
    seen: dict[str, str] = {}
    for case in cases:
        key = case.get("case_id")
        if not isinstance(key, str):
            raise ValueError("reference finds files by case_id, so every case needs one")
        if "/" in key or key in (".", ".."):
            raise ValueError(f"case_id {key!r} cannot be part of a reference file name")
        if (other := seen.setdefault(file_identity(key), key)) != key:
            raise ValueError(f"Case IDs {other!r} and {key!r} name the same reference file")


def _absent(name: str) -> LabelScore:
    return {
        "name": name, "status": "absent", "dice": None, "precision": None, "sensitivity": None,
        "hd95_mm": None, "mean_surface_distance_mm": None, "surface_dice": None,
        "prediction_ml": 0.0, "reference_ml": 0.0, "volume_difference_ml": 0.0,
        "volume_difference_percent": None,
    }


def _summary(values: list[float]) -> ScoreSummary | None:
    if not values:
        return None
    first, median, third = (
        quantiles(values, n=4, method="inclusive") if len(values) > 1 else values * 3
    )
    return {
        "cases": len(values), "mean": fmean(values),
        "standard_deviation": stdev(values) if len(values) > 1 else None,
        "median": median, "first_quartile": first, "third_quartile": third,
        "minimum": min(values), "maximum": max(values),
    }


def _summarize(
    names: Sequence[str], cases: Mapping[str, list[LabelScore]],
) -> list[StructureSummary]:
    rows: list[StructureSummary] = []
    for name in names:
        scores = [score for case in cases.values() for score in case if score["name"] == name]
        counts = Counter(score["status"] for score in scores)
        rows.append({
            "name": name, "counts": {status: counts[status] for status in _STATUSES},
            "scores": {
                key: _summary([
                    value for score in scores
                    if score["status"] != "absent" and (value := score[key]) is not None
                ])
                for key in _SCORES
            },
        })
    return rows


def _write_table(path: Path, columns: Sequence[str], rows: Sequence[Sequence[JsonValue]]) -> None:
    def write(temporary: Path) -> None:
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            writer.writerows([csv_cell(value) for value in row] for row in rows)

    write_atomic(path, write, overwrite=False)


def evaluate_cohort(
    cases: Sequence[Mapping[str, object]], output_dir: str | Path, *,
    reference: str | None = None, job: Mapping[str, object] | None = None, role: str = "mask",
    labels: Sequence[Mapping[str, object]] = (), tolerance_mm: float = 2.0,
    root: str | Path | None = None, restricted: RestrictedRoot | None = None,
    supervised: bool = False,
) -> EvaluationReport:
    """Score 3D NIfTI masks against reference masks and write the results as CSV and JSON.

    Each case needs a ``mask_path`` and a ``reference_path``. With a completed cohort ``job``,
    pass the cases of that run and masks come from its outputs. ``reference`` then names the
    reference files by case ID, such as ``"labels/{case}.nii.gz"``.

    Every label value found in either mask is scored, named after the job's labels. When the
    two masks number structures differently or one combines several, pass ``labels``, for
    example ``{"name": "kidney", "prediction": [1, 2, 3], "reference": [1]}``.

    Scores are Dice, precision, sensitivity, the 95th percentile Hausdorff distance (the larger
    of both directions), the mean surface distance, surface Dice at ``tolerance_mm`` and the
    volume difference. Surfaces are the centers of border voxels. Nothing is resampled, so
    both masks need the same grid. A structure absent from one mask has a Dice of 0. One
    absent from both is counted and left out of every average.

    Raises:
        ValueError: The case list, labels or job are invalid. A problem with one case is
            reported in ``failed`` instead, and the others are still scored.
        FileExistsError: ``output_dir`` already exists.
    """
    if not cases:
        raise ValueError("Evaluation requires at least one case")
    if isinstance(tolerance_mm, bool) or not math.isfinite(tolerance_mm) or tolerance_mm < 0:
        raise ValueError("tolerance_mm must be a finite number of at least 0")
    if reference is not None and CASE not in reference:
        raise ValueError(f"reference must hold {CASE}, for example labels/{CASE}.nii.gz")
    structures = _labels(labels)
    base = Path.cwd() if root is None else Path(root).expanduser().resolve()
    output = Path(case_path(base, output_dir, "output_dir"))
    entries = job_entries(cases, job, role, base)
    scored: dict[str, list[LabelScore]] = {}
    failed: list[EvaluationFailure] = []
    sources: dict[str, dict[str, str]] = {}
    names: dict[str, None] = dict.fromkeys(label["name"] for label in structures)
    ids: set[str] = set()
    for index, case in enumerate(cases):
        key = case.get("case_id", str(index))
        if not isinstance(key, str) or not key.strip() or key in ids:
            raise ValueError("Case IDs must be unique nonempty strings")
        ids.add(key)
    if reference is not None:
        _require_file_names(cases)

    measure = output_runner.score_masks if supervised else score_masks
    with new_output_directory(output, restricted) as (stage, target):
        for key, case, entry in zip(
            [str(case.get("case_id", index)) for index, case in enumerate(cases)],
            cases, entries, strict=True,
        ):
            try:
                declared: dict[int, str] = {}
                mask = case.get("mask_path")
                if entry is not None:
                    mask, artifact = job_mask(entry, role)
                    declared = {
                        row["value"]: row["name"] for row in artifact.get("labels") or []
                    }
                expected = case.get("reference_path")
                if expected is None and reference is not None:
                    expected = reference.replace(CASE, key)
                paths = {
                    "mask_path": case_path(base, mask, "mask_path"),
                    "reference_path": case_path(base, expected, "reference_path"),
                }
                sources[key] = paths
                with paired_files(
                    paths["mask_path"], paths["reference_path"], restricted, "Mask and reference",
                ) as (predicted, truth):
                    scored[key] = measure(
                        predicted, truth, labels=structures, names=declared,
                        tolerance_mm=tolerance_mm,
                    )
            except (RestrictedPathError, OutputBusyError):
                raise
            except (ValueError, OSError, RuntimeError) as error:
                failed.append({"case_id": key, "error": str(error)})
            else:
                names.update(dict.fromkeys(score["name"] for score in scored[key]))
        for scores in scored.values():
            present = {score["name"] for score in scores}
            scores.extend(_absent(name) for name in names if name not in present)

        summaries = _summarize(list(names), scored)
        report: EvaluationReport = {
            "case_count": len(cases), "evaluated": len(scored), "failed": failed,
            "labels": summaries, "tolerance_mm": tolerance_mm,
            "cases_csv_path": str(target / "cases.csv"),
            "summary_csv_path": str(target / "summary.csv"),
            "report_path": str(target / "evaluation.json"),
        }
        columns = [key for key in LabelScore.__annotations__ if key not in ("name", "status")]
        errors = {row["case_id"]: row["error"] for row in failed}
        rows: list[list[JsonValue]] = []
        for key in [str(case.get("case_id", index)) for index, case in enumerate(cases)]:
            if key in errors:
                rows.append([key, None, "failed", *[None] * len(columns), errors[key]])
            for score in scored.get(key, ()):
                values = cast(dict[str, JsonValue], score)
                rows.append([
                    key, score["name"], score["status"], *(values[name] for name in columns), None,
                ])
        _write_table(
            stage / "cases.csv", ["case_id", "structure", "status", *columns, "error"], rows,
        )
        statistics = list(ScoreSummary.__annotations__)
        _write_table(
            stage / "summary.csv", ["structure", *_STATUSES, "score", *statistics],
            [
                [row["name"], *row["counts"].values(), key,
                 *(cast(dict[str, JsonValue], summary)[name] for name in statistics)]
                for row in summaries for key, summary in row["scores"].items() if summary
            ],
        )
        document = {
            **report, "model_id": job.get("model_id") if job else None,
            "job_id": job.get("job_id") if job else None, "role": role,
            "requested_labels": structures,
            "cases": [
                {"case_id": key, **sources[key], "scores": scores}
                for key, scores in scored.items()
            ],
        }
        text = json.dumps(document, indent=2, allow_nan=False) + "\n"
        write_atomic(
            stage / "evaluation.json", lambda path: path.write_text(text), overwrite=False,
        )
    return report


__all__ = ["evaluate_cohort"]
