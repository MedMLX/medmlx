"""Review cohort segmentations against their own source images, one pair at a time."""

from __future__ import annotations

import csv
import json
import math
import os
from collections import Counter, defaultdict
from collections.abc import Generator, Mapping, Sequence
from contextlib import AbstractContextManager, closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from statistics import quantiles
from tempfile import TemporaryDirectory
from typing import cast

from medmlx_core.files import write_atomic
from medmlx_core.outputs import Artifact, validate_outputs

from medmlx import output_runner, outputs
from medmlx.cohort_files import csv_cell
from medmlx.output_runner import OutputBusyError
from medmlx.payloads import JsonValue, QCDecision, QCMetrics, QCReport, QCRule
from medmlx.restricted import (
    RestrictedPathError,
    RestrictedRoot,
    is_path_key,
    new_output_directory,
)

_MIN_REFERENCE = 8
_DEFAULT_FRACTION = 0.99


@dataclass
class _Record:
    decision: QCDecision
    image_path: str | None = None
    mask_path: str | None = None
    names: dict[int, str] = field(default_factory=dict[int, str])
    metrics: QCMetrics | None = None


def _rules(items: Sequence[Mapping[str, object]]) -> dict[int, QCRule]:
    """Reject malformed expectations before reading inputs or creating the output folder."""
    rules: dict[int, QCRule] = {}
    for item in items:
        if unknown := set(item) - QCRule.__annotations__.keys():
            raise ValueError(f"Unknown QC rule fields: {sorted(unknown)}")
        value = item.get("value")
        if type(value) is not int or value <= 0 or value in rules:
            raise ValueError("Each QC rule needs a unique positive integer value")
        if type(item.get("required", False)) is not bool:
            raise ValueError("required must be a boolean")
        for key in ("min_ml", "max_ml", "min_largest_fraction"):
            if key in item:
                limit = item[key]
                if (not isinstance(limit, int | float) or isinstance(limit, bool)
                        or not math.isfinite(limit) or limit < 0
                        or (key == "min_largest_fraction" and limit > 1)):
                    raise ValueError(f"Invalid {key} for label {value}")
        rule = cast(QCRule, dict(item))
        if rule.get("min_ml", 0) > rule.get("max_ml", math.inf):
            raise ValueError(f"min_ml exceeds max_ml for label {value}")
        rules[value] = rule
    return rules


def case_path(root: Path, value: object, key: str) -> str:
    """Resolve one required path of a case against the run's root."""
    if not isinstance(value, str | Path) or not str(value).strip():
        raise ValueError(f"Missing or invalid {key}")
    return str(root / Path(value).expanduser())


def _real_path(root: Path, value: str | Path) -> Path:
    """Resolve links and ``..``, so that one place has one path."""
    return Path(os.path.realpath(case_path(root, value, "path")))


def _output_owners(
    cases: Sequence[Mapping[str, object]], root: Path,
) -> defaultdict[Path, set[int]]:
    """Map every output location that the cases name to the cases that name it."""
    owners: defaultdict[Path, set[int]] = defaultdict(set)
    for i, case in enumerate(cases):
        for key, value in case.items():
            if key.startswith("output") and is_path_key(key) and value:
                if not isinstance(value, str | Path):
                    raise ValueError(f"Invalid {key} at index {i}")
                owners[_real_path(root, value)].add(i)
    return owners


def job_entries(
    cases: Sequence[Mapping[str, object]], job: Mapping[str, object] | None, role: str,
    root: Path,
) -> list[Mapping[str, JsonValue] | None]:
    """Never associate a result with a different case just because filenames look alike.

    Without a case ID, the mask must lie in the output location of its own case. ``root`` is
    the folder that relative paths of the run start from.
    """
    if job is None:
        return [None] * len(cases)
    result = job.get("result")
    if job.get("state") != "completed" or not isinstance(result, dict):
        raise ValueError("QC needs a completed cohort job")
    entries = cast(dict[str, object], result).get("cases")
    if not isinstance(entries, list) or len(cast(list[object], entries)) != len(cases):
        raise ValueError("Cohort job and input list have different case counts")
    owners = _output_owners(cases, root)
    located = set[int]().union(*owners.values())
    checked: list[Mapping[str, JsonValue] | None] = []
    for i, entry in enumerate(cast(list[JsonValue], entries)):
        if (not isinstance(entry, dict) or entry.get("index") != i
                or entry.get("case_id") != cases[i].get("case_id")):
            raise ValueError(f"Job index or case_id differs from input at index {i}")
        output = entry.get("result")
        paths = output.get("outputs") if isinstance(output, dict) else None
        written = paths.get(role) if isinstance(paths, dict) else None
        if entry.get("case_id") is None and owners and isinstance(written, str):
            mask = _real_path(root, written)
            # The deepest location counts when one lies inside another.
            owner = next(
                (owners[place] for place in (mask, *mask.parents) if place in owners), set[int](),
            )
            if i not in owner and (owner or i in located):
                raise ValueError(
                    f"The job result at index {i} was written for a different case. Keep the "
                    "order and root of the run, or give every case a case_id"
                )
        checked.append(entry)
    return checked


def job_mask(entry: Mapping[str, JsonValue], role: str) -> tuple[str, Artifact]:
    """Return one completed case's mask with its declaration, or raise its failure."""
    if entry.get("ok") is not True:
        error = entry.get("error")
        message = error.get("message") if isinstance(error, dict) else error
        raise ValueError(f"Cohort case failed: {message}")
    result = entry.get("result")
    if entry.get("outputs_error") or not isinstance(result, dict):
        raise ValueError(f"Invalid cohort output: {entry.get('outputs_error')}")
    paths, artifacts = validate_outputs(result)
    artifact = artifacts.get(role)
    if not artifact or artifact["kind"] not in ("label_map", "binary_mask"):
        raise ValueError(f"Role {role} is not a declared segmentation mask")
    return paths[role], artifact


def _pair(
    record: _Record, case: Mapping[str, object], entry: Mapping[str, JsonValue] | None,
    role: str, channel: str | None, root: Path,
) -> None:
    if channel is not None:
        images = case.get("image_paths")
        if not isinstance(images, dict) or channel not in images:
            raise ValueError(f"Missing image_paths.{channel}")
        image = cast(dict[str, object], images)[channel]
    else:
        if "image_paths" in case:
            raise ValueError("Choose a reference channel for image_paths")
        image = case.get("image_path")
    record.image_path = case_path(root, image, "image_path")
    if entry is None:
        mask = case.get("mask_path")
    else:
        mask, artifact = job_mask(entry, role)
        reference = artifact.get("grid_of")
        key = "image_path" if channel is None else "image_paths"
        if reference and reference not in (key, f"{key}.{channel}"):
            raise ValueError(f"Mask declares a different source grid: {reference}")
        record.names = {row["value"]: row["name"] for row in artifact.get("labels") or []}
    record.mask_path = case_path(root, mask, "mask_path")
    if record.mask_path == record.image_path:
        raise ValueError("Source and mask must be separate files")


def _files(
    record: _Record, restricted: RestrictedRoot | None,
) -> AbstractContextManager[tuple[Path, Path]]:
    assert record.image_path and record.mask_path
    return paired_files(record.image_path, record.mask_path, restricted, "Source and mask")


@contextmanager
def paired_files(
    first: str, second: str, restricted: RestrictedRoot | None, roles: str,
) -> Generator[tuple[Path, Path]]:
    """Keep restricted inputs pinned only for the duration of a single parser operation."""
    problem = f"{roles} must be separate files"
    if restricted is None:
        source, mask = Path(first), Path(second)
        if source.samefile(mask):
            raise ValueError(problem)
        yield source, mask
        return
    with TemporaryDirectory(prefix="medmlx-qc-") as folder, closing(restricted.prepare(
        {"image_path": first, "mask_path": second}, Path(folder) / "stage", max_entries=4,
    )) as request:
        source = Path(cast(str, request.arguments["image_path"]))
        mask = Path(cast(str, request.arguments["mask_path"]))
        if source == mask:
            raise ValueError(problem)
        try:
            yield source, mask
        except OutputBusyError:
            raise
        except (ValueError, RuntimeError, OSError) as error:
            message = str(error).replace(str(source), first)
            raise ValueError(message.replace(str(mask), second)) from error


def _below(value: float, limit: float) -> bool:
    # Affine determinants and interpolated quartiles can differ by a few ULPs
    # for volumes exactly on the inclusive threshold.
    return value < limit and not math.isclose(value, limit, rel_tol=1e-12)


def _assess(record: _Record, rules: dict[int, QCRule], allow_empty: bool) -> None:
    assert record.metrics is not None
    labels = record.metrics["labels"]
    present = {label["value"] for label in labels}
    decision = record.decision
    if record.names and (unknown := present - record.names.keys()):
        raise ValueError(f"Unexpected mask labels: {sorted(unknown)}")
    if not present and not allow_empty:
        decision["flags"].append("empty_mask")
    for value, rule in rules.items():
        if rule.get("required") and value not in present:
            decision["flags"].append(f"{value}:missing_required")
    if decision["flags"]:
        decision["status"] = "failed"
    for label in labels:
        value = label["value"]
        label["name"] = record.names.get(value)
        rule = rules.get(value, {"value": value})
        if label["boundary_faces"]:
            label["flags"].append("boundary_contact")
        fraction = label["largest_component_voxels"] / label["voxels"]
        if fraction < rule.get("min_largest_fraction", _DEFAULT_FRACTION):
            label["flags"].append("fragmented")
        if _below(label["volume_ml"], rule.get("min_ml", 0)):
            label["flags"].append("below_min_ml")
        if _below(rule.get("max_ml", math.inf), label["volume_ml"]):
            label["flags"].append("above_max_ml")


def _outliers(records: list[_Record]) -> dict[str, list[float]]:
    """Tukey's inner fences per label, excluding absent labels and failed cases."""
    samples: dict[int, list[float]] = defaultdict(list)
    names: dict[int, str | None] = {}
    for record in records:
        if not record.metrics or record.decision["status"] == "failed":
            continue
        for label in record.metrics["labels"]:
            value = label["value"]
            if names.setdefault(value, label["name"]) != label["name"]:
                raise ValueError(f"Inconsistent cohort label names for value {value}")
            samples[value].append(label["volume_ml"])
    fences: dict[str, list[float]] = {}
    for value, volumes in samples.items():
        if len(volumes) >= _MIN_REFERENCE:
            low, _, high = quantiles(volumes, n=4, method="inclusive")
            span = 1.5 * (high - low)
            fences[str(value)] = [low - span, high + span]
    for record in records:
        if record.metrics is None:
            continue
        decision = record.decision
        for label in record.metrics["labels"]:
            bounds = fences.get(str(label["value"]))
            volume = label["volume_ml"]
            if (decision["status"] != "failed" and bounds
                    and (_below(volume, bounds[0]) or _below(bounds[1], volume))):
                label["flags"].append("volume_outlier")
            decision["flags"].extend(f"{label['value']}:{flag}" for flag in label["flags"])
        if decision["status"] == "pass" and decision["flags"]:
            decision["status"] = "review"
    return fences


def _overlay(
    record: _Record, restricted: RestrictedRoot | None, supervised: bool,
) -> bytes:
    assert record.metrics is not None
    labels = record.metrics["labels"]
    focus = next((label for label in labels if label["flags"]), None)
    if not focus and labels:
        focus = max(labels, key=lambda label: label["voxels"])
    preview = output_runner.preview_with_summary if supervised else outputs.preview_with_summary
    with _files(record, restricted) as (image, mask):
        png, summary = preview(
            mask, image_path=image, root=None, labels=record.names or None,
            names_from="outputs" if record.names else None, artifact_kind="label_map",
            focus_label=focus["value"] if focus else 0,
            boundary=bool(focus and focus["boundary_faces"]),
        )
    counts = {label["value"]: label["voxels"] for label in labels}
    if counts != {label["value"]: label["voxels"] for label in summary["labels"]}:
        raise ValueError("Mask changed after measurement")
    record.decision["focus_label"] = focus["value"] if focus else None
    record.decision["axial_index"] = summary.get("axial_index")
    return png


def _table(path: Path, records: list[_Record]) -> None:
    """Write one row per present label and retain empty or unreadable cases."""
    fields = ["case_id", "status", "flags", "error", "image_path", "mask_path", "overlay_path",
              "focus_label", "axial_index"]
    values = ["value", "name", "voxels", "volume_ml", "components", "largest_component_voxels",
              "boundary_faces", "bbox_ijk"]

    def write(tmp: Path) -> None:
        with tmp.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=[*fields, *values, "label_flags"])
            writer.writeheader()
            for record in records:
                row = {**record.decision, "image_path": record.image_path,
                       "mask_path": record.mask_path}
                labels = record.metrics["labels"] if record.metrics else []
                base = {key: csv_cell(cast(JsonValue, row[key])) for key in fields}
                if not labels:
                    writer.writerow(base)
                for label in labels:
                    metrics = cast(dict[str, JsonValue], label)
                    writer.writerow({
                        **base, **{key: csv_cell(metrics[key]) for key in values},
                        "label_flags": csv_cell(metrics["flags"]),
                    })

    write_atomic(path, write, overwrite=False)


def qc_cohort(
    cases: Sequence[Mapping[str, object]], output_dir: str | Path, *,
    job: Mapping[str, object] | None = None, role: str = "mask", channel: str | None = None,
    rules: Sequence[Mapping[str, object]] = (), allow_empty: bool = False,
    root: str | Path | None = None, restricted: RestrictedRoot | None = None,
    supervised: bool = False,
) -> QCReport:
    """Check a homogeneous cohort of 3D NIfTI segmentations and export flagged previews.

    Pass image_path and mask_path per case, or pass the original cases together
    with the completed cohort job payload. Select a channel for image_paths.
    Label rules can require presence and set volume bounds or the minimum
    fraction of voxels in the largest 26-connected component. Empty masks fail
    unless allow_empty is set. Missing required labels always fail.

    Returns a compact review queue. The new output directory holds qc.csv,
    qc.json with measurements and geometry, and aligned PNGs for flagged cases.
    """
    if not cases:
        raise ValueError("QC requires at least one case")
    if type(allow_empty) is not bool:
        raise ValueError("allow_empty must be a boolean")
    expectations = _rules(rules)
    base = Path.cwd() if root is None else Path(root).expanduser().resolve()
    output = Path(case_path(base, output_dir, "output_dir"))
    entries = job_entries(cases, job, role, base)
    records: list[_Record] = []
    ids: set[str] = set()
    for i, case in enumerate(cases):
        key = case.get("case_id", str(i))
        if not isinstance(key, str) or not key.strip() or key in ids:
            raise ValueError("QC case IDs must be unique nonempty strings")
        ids.add(key)
        records.append(_Record({
            "case_id": key, "status": "pass", "flags": [], "error": None, "overlay_path": None,
            "focus_label": None, "axial_index": None,
        }))

    measure = output_runner.measure_mask if supervised else outputs.measure_mask
    with new_output_directory(output, restricted) as (stage, target):
        for record, case, entry in zip(records, cases, entries, strict=True):
            try:
                _pair(record, case, entry, role, channel, base)
                with _files(record, restricted) as (source, mask):
                    record.metrics = measure(source, mask)
                _assess(record, expectations, allow_empty)
            except (RestrictedPathError, OutputBusyError):
                raise
            except (ValueError, OSError, RuntimeError) as error:
                record.metrics = None
                record.decision["status"] = "failed"
                record.decision["error"] = str(error)
        fences = _outliers(records)
        for i, record in enumerate(records, 1):
            decision = record.decision
            if decision["status"] == "pass" or record.metrics is None:
                continue
            try:
                png = _overlay(record, restricted, supervised)
            except (RestrictedPathError, OutputBusyError):
                raise
            except (ValueError, OSError, RuntimeError) as error:
                decision["status"] = "failed"
                decision["error"] = f"Preview failed: {error}"
                continue
            # A case ID can be arbitrary user input, including a path.
            name = f"case-{i:06}.png"
            write_atomic(stage / name, lambda tmp, png=png: tmp.write_bytes(png), overwrite=False)
            decision["overlay_path"] = str(target / name)

        queue: QCReport = {
            "counts": dict(Counter(r.decision["status"] for r in records)),
            "flagged": [r.decision for r in records if r.decision["status"] != "pass"],
            "fences_ml": fences, "csv_path": str(target / "qc.csv"),
            "report_path": str(target / "qc.json"),
        }
        report = {
            **queue, "model_id": job.get("model_id") if job else None,
            "job_id": job.get("job_id") if job else None, "role": role, "channel": channel,
            "rules": list(expectations.values()), "allow_empty": allow_empty,
            "default_min_largest_fraction": _DEFAULT_FRACTION, "min_reference": _MIN_REFERENCE,
            "cases": [
                {**r.decision, "image_path": r.image_path, "mask_path": r.mask_path,
                 "metrics": r.metrics} for r in records
            ],
        }
        _table(stage / "qc.csv", records)
        text = json.dumps(report, indent=2, allow_nan=False) + "\n"
        write_atomic(stage / "qc.json", lambda tmp: tmp.write_text(text), overwrite=False)
    return queue
