"""Report how organ, tumor and lesion volumes change between two scans of one patient."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal, TypedDict, cast

import numpy as np
from medmlx_core.declarations import ModelDeclaration
from medmlx_core.errors import InvalidInputError, ModelExecutionError
from medmlx_core.outputs import Artifact, artifact, validate_outputs
from medmlx_core.transforms import orient
from numpy.typing import NDArray

from medmlx import provenance, registry
from medmlx._roi import ndimage_module
from medmlx._worker_memory import run_provider
from medmlx.cohort_files import csv_cell
from medmlx.grids import check_paths, nifti_grid, require_matching_affines
from medmlx.payloads import ImageGrid, JsonValue
from medmlx.workflows import measure, structure_names
from medmlx.workflows.lesion_pairs import (
    Lesion,
    LesionRow,
    Points,
    carried_voxels,
    change,
    distance_links,
    find_lesions,
    lesion_rows,
    overlap_links,
    physical,
)
from medmlx.workflows.measure_geometry import load_canonical_volumes

if TYPE_CHECKING:
    import nibabel

    from medmlx.workflows.measure_geometry import LoadedVolumes, StructureMeasurement

type Modality = Literal["ct", "mri"]
type Preset = Literal["prostate", "kidneys", "hemorrhage", "effusion", "spleen", "liver"]
type Mode = Literal["standard", "fast", "coarse"]

REGISTRATION_MODEL = "unigradicon"
_TIMES = ("baseline", "followup")
# Spacing of the displacement samples that locate lesions without an overlap.
_SAMPLE_MM = 4.0
# Accuracy and most iterations when following the displacement backward.
_INVERSION_MM = 0.01
_INVERSION_STEPS = 50
_STRUCTURE_COLUMNS = (
    "volume_ml", "axial_longest_diameter_mm", "axial_short_diameter_mm", "max_3d_diameter_mm",
    "components",
)

MODEL: ModelDeclaration = {
    "id": "compare-scans",
    "label": "Volume change between two scans",
    "task": "workflow",
    "run": "medmlx.workflows.compare_scans:run",
    "readiness": "medmlx.workflows.measure:readiness",
    "validate_arguments": "medmlx.workflows.compare_scans:validate_arguments",
    "requires_weights": False,
    "summary": (
        "Compare a baseline and a follow-up scan. Measure the change in organ, tumor and lesion "
        "volume and size, and match lesions over time to find new, resolved, growing and "
        "shrinking ones."
    ),
    "example_arguments": {
        "baseline_path": "january.nii.gz",
        "followup_path": "june.nii.gz",
        "preset": "liver",
        "output_dir": "liver-change",
    },
}


class StructureChange(TypedDict):
    """One mask label measured on both original scans."""

    label: int
    structure: str
    baseline: StructureMeasurement | None
    followup: StructureMeasurement | None
    change_ml: float
    change_percent: float | None
    at_scan_edge: list[str]


class Alignment(TypedDict):
    """How the baseline scan was aligned, so its quality can be judged."""

    model_id: str
    mean_displacement_mm: float
    max_displacement_mm: float
    image_correlation: float | None


def validate_arguments(
    *,
    output_dir: str | Path,
    baseline_path: str | Path | None = None,
    followup_path: str | Path | None = None,
    baseline_mask_path: str | Path | None = None,
    followup_mask_path: str | Path | None = None,
    preset: Preset | None = None,
    model_id: str | None = None,
    classes: str | list[str] | None = None,
    weights_path: str | Path | None = None,
    model_arguments: dict[str, JsonValue] | None = None,
    labels: dict[str, str] | None = None,
    mode: Mode | None = None,
    lesions: str | list[str] | None = None,
    modality: Modality | None = None,
    max_distance_mm: float = 10.0,
    min_lesion_ml: float = 0.0,
    registration_weights_path: str | Path | None = None,
    case_id: str | None = None,
    preview: bool = True,
) -> registry.ProviderCall | None:
    """Check both time points and return the segmentation call, or None for existing masks."""
    if (baseline_mask_path is None) != (followup_mask_path is None):
        raise ValueError("Supply both baseline_mask_path and followup_mask_path, or neither")
    if (baseline_path is None) != (followup_path is None):
        raise ValueError("Supply both baseline_path and followup_path")
    if baseline_path is None and baseline_mask_path is None:
        raise ValueError("Supply baseline_path and followup_path, or a mask of each scan")
    if modality is not None and modality not in ("ct", "mri"):
        raise ValueError("modality must be 'ct' or 'mri'")
    for name, limit in (("max_distance_mm", max_distance_mm), ("min_lesion_ml", min_lesion_ml)):
        if isinstance(limit, bool) or not 0 <= limit < float("inf"):
            raise ValueError(f"{name} must be a finite number of at least 0")
    if lesions is None:
        if modality is not None or registration_weights_path is not None:
            raise ValueError("modality and registration_weights_path apply only with lesions")
    else:
        structure_names(lesions, "lesions")
        if baseline_path is None or modality is None:
            raise ValueError(
                "Matching lesions aligns the scans. Supply baseline_path, followup_path and "
                "modality ('ct' or 'mri')"
            )
        registry.get_model(REGISTRATION_MODEL)
    call: registry.ProviderCall | None = None
    for image, mask in (
        (followup_path, followup_mask_path), (baseline_path, baseline_mask_path),
    ):
        call = measure.validate_arguments(
            output_dir=output_dir, image_path=image, mask_path=mask, preset=preset,
            model_id=model_id, classes=classes, weights_path=weights_path,
            model_arguments=model_arguments, labels=labels, case_id=case_id, mode=mode,
            preview=preview,
        )
    return call


@dataclass(frozen=True)
class _Scan:
    """One measured time point. ``structures`` is ordered by label."""

    image: Path | None
    mask: Path
    generated: Artifact | None
    preview: Path | None
    structures: dict[int, StructureMeasurement]
    summary: dict[str, JsonValue]
    names: dict[int, str]
    details: dict[str, object]


def _measured(result: Mapping[str, object], image: Path | None, mask: Path | None) -> _Scan:
    """Read back one ``measure`` report and keep the files worth publishing."""
    paths, artifacts = validate_outputs(result)
    report = cast(dict[str, object], json.loads(Path(paths["measurements"]).read_bytes()))
    structures = cast("list[StructureMeasurement]", report["structures"])
    generated = artifacts.get("mask")
    declared = generated.get("labels") if generated else None
    names = {row["value"]: row["name"] for row in declared or () if row["value"]}
    names.update({row["label"]: row["name"] for row in structures if row["name"]})
    return _Scan(
        image=image, mask=Path(paths["mask"]) if mask is None else mask,
        generated=generated,
        preview=Path(paths["preview"]) if "preview" in paths else None,
        structures={row["label"]: row for row in structures},
        summary=cast(dict[str, JsonValue], report["summary"]), names=names,
        details=cast(dict[str, object], result["details"]),
    )


def _edges(loaded: LoadedVolumes) -> set[int]:
    """Find labels that reach the border of the scan and may continue outside it."""
    data = loaded.mask_data
    faces = [data[index] for axis in range(3) for index in (
        (slice(None),) * axis + (0,), (slice(None),) * axis + (-1,),
    )]
    return {int(value) for face in faces for value in np.unique(face) if value}


def _alignment_output(
    path: Path, followup: LoadedVolumes,
) -> tuple[nibabel.Nifti1Image, NDArray[np.float64]]:
    """Open an alignment output and find the reorientation to the measured mask's voxel axes.

    Both files describe one grid. On a 45 degree oblique scan, header rounding alone can
    change the closest world axis, so match the voxel axes instead.
    """
    import nibabel as nib
    from nibabel.orientations import io_orientation

    image = nib.load(path)
    if not isinstance(image, nib.Nifti1Image) or image.affine is None:
        raise ModelExecutionError(f"Alignment wrote an unexpected file type: {path.name}")
    return image, io_orientation(np.linalg.inv(followup.affine_mm) @ image.affine)


@dataclass(frozen=True)
class _Aligned:
    """The baseline scan aligned to the follow-up, on the canonical follow-up grid."""

    image: Path
    ids: NDArray[np.generic]
    field: Path
    summary: Alignment
    provider: dict[str, JsonValue]


def _check_registration_grids(paths: Mapping[str, str], fixed: Path) -> None:
    """Verify the fixed grid before correlating images or pairing lesions by index."""
    reference = nifti_grid(fixed)
    shape = tuple(reference["shape"])
    affine = np.asarray(reference["affine_mm"], dtype=np.float64)
    for role in ("warped_moving", "warped_segmentation", "displacement_field"):
        try:
            grid = nifti_grid(Path(paths[role]), displacement=role == "displacement_field")
            if grid["shape"] != reference["shape"]:
                raise ValueError(f"Expected dimensions {reference['shape']}, got {grid['shape']}")
            require_matching_affines(shape, np.asarray(grid["affine_mm"], dtype=np.float64), affine)
        except (KeyError, OSError, ValueError) as error:
            raise ModelExecutionError(
                f"Registration output {role} must share the follow-up scan's grid. {error}"
            ) from error


def _align(
    baseline: _Scan, followup: _Scan, lesion_ids: NDArray[np.uint16],
    loaded: tuple[LoadedVolumes, LoadedVolumes], stage: Path, *,
    modality: Modality, weights_path: str | Path | None,
) -> _Aligned:
    """Register the baseline scan to the follow-up and carry the lesion IDs with it."""
    import nibabel as nib
    from nibabel.orientations import apply_orientation

    assert baseline.image is not None and followup.image is not None
    # Measurement can use a provider's resampled reference. Registration uses
    # the original scans, so reorienting label IDs alone would misplace them.
    for time, scan in zip(_TIMES, (baseline, followup), strict=True):
        if scan.generated is not None and scan.generated.get("grid_of") != "image_path":
            assert scan.image is not None
            try:
                check_paths({f"{time} scan": scan.image, "mask": scan.mask})
            except ValueError as error:
                raise InvalidInputError(
                    f"Lesion matching requires the scan grid. {error}"
                ) from error
    source = nib.load(baseline.image)
    affine = loaded[0].mask_image.affine
    if not isinstance(source, nib.Nifti1Image) or source.affine is None or affine is None:
        raise InvalidInputError("Matching lesions needs NIfTI scans with a spatial affine")
    # The registration model requires the lesion map in the scan's stored voxel order.
    stored, _ = orient(lesion_ids[None], np.linalg.inv(source.affine) @ affine, "RAS")
    # Keep the NIfTI version. NIfTI-1 rounds the float64 transform of a NIfTI-2 scan.
    carried = type(source)(stored[0], source.affine)
    carried.header.set_xyzt_units(source.header.get_xyzt_units()[0])
    carried_path = stage / "lesion-ids.nii.gz"
    nib.save(carried, carried_path)

    spec = registry.get_model(REGISTRATION_MODEL)
    arguments: dict[str, JsonValue] = {
        "moving_path": str(baseline.image), "fixed_path": str(followup.image),
        "moving_modality": modality, "fixed_modality": modality,
        "moving_segmentation_path": str(carried_path), "output_dir": str(stage / "alignment"),
    }
    if weights_path is not None:
        arguments["weights_path"] = str(weights_path)
    runner = registry.resolve(spec.run)
    result = run_provider(runner, arguments)
    if not isinstance(result, Mapping):
        raise ModelExecutionError(f"{spec.id} did not return a result mapping")
    aligned = cast(Mapping[str, object], result)
    paths, _ = validate_outputs(aligned)
    _check_registration_grids(paths, followup.image)
    details = cast(Mapping[str, float], aligned["details"])
    warped = Path(paths["warped_moving"])
    summary: Alignment = {
        "model_id": spec.id,
        "mean_displacement_mm": details["mean_displacement_mm"],
        "max_displacement_mm": details["max_displacement_mm"],
        "image_correlation": _correlation(warped, followup.image, modality),
    }
    labels, orientation = _alignment_output(Path(paths["warped_segmentation"]), loaded[1])
    return _Aligned(
        image=warped, ids=apply_orientation(np.asarray(labels.dataobj), orientation),
        field=Path(paths["displacement_field"]), summary=summary,
        provider=provenance.provider(
            spec.package, spec.version, provenance.parameters(arguments, runner),
            weights_path=weights_path, result=aligned,
        ),
    )


def _correlation(warped: Path, fixed: Path, modality: Modality) -> float | None:
    """Correlate the aligned scans where the baseline covers the follow-up."""
    from nibabel.orientations import apply_orientation, io_orientation

    from medmlx.outputs import open_nifti

    def sample(path: Path) -> NDArray[np.float32]:
        scan = open_nifti(path, measurement=True)
        if scan.affine is None:
            raise ModelExecutionError(f"Missing scan transform: {path.name}")
        orientation = io_orientation(scan.affine)
        # Sample from canonical index zero, which is the last index on a flipped axis.
        selection = tuple(
            slice((size - 1) % 2 if sign < 0 else 0, None, 2)
            for size, sign in zip(scan.shape, orientation[:, 1], strict=True)
        )
        return apply_orientation(np.asarray(scan.dataobj[selection], dtype=np.float32), orientation)

    first, second = sample(warped), sample(fixed)
    # Voxels outside the baseline scan are exactly zero after alignment.
    covered = (first != 0) & np.isfinite(first) & np.isfinite(second)
    a, b = first[covered].astype(np.float64), second[covered].astype(np.float64)
    if modality == "ct":
        a, b = np.clip(a, -1000, 1000), np.clip(b, -1000, 1000)
    if a.size < 2 or not a.std() or not b.std():
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 3)


class ScanMapping:
    """Convert positions between the follow-up and the baseline scan, in RAS millimeters."""

    def __init__(self, field: Path, followup: LoadedVolumes) -> None:
        from nibabel.orientations import apply_orientation

        image, orientation = _alignment_output(field, followup)
        shape = [image.shape[int(axis)] for axis in np.argsort(orientation[:, 0])]
        spacing = followup.geometry["spacing_mm"]
        # Sample both borders, where a lesion can leave the other scan.
        self._samples = [
            np.unique(np.append(np.arange(0, size, max(1, round(_SAMPLE_MM / step))), size - 1))
            for size, step in zip(shape, spacing, strict=True)
        ]
        grid = np.ix_(*self._samples)
        # NIfTI vector images store the displacement as LPS. It is smooth, so a coarse copy
        # is enough: the full field needs 12 bytes for each scan voxel.
        self._shifts: list[NDArray[np.float32]] = []
        for axis, sign in enumerate((-1.0, -1.0, 1.0)):
            component = np.asarray(image.dataobj[:, :, :, 0, axis], dtype=np.float32)
            if not np.isfinite(component).all():
                raise ModelExecutionError("Registration returned non-finite displacements")
            self._shifts.append(sign * apply_orientation(component, orientation)[grid])
            del component
        self._to_voxels = np.asarray(np.linalg.inv(followup.affine_mm), dtype=np.float64)

    def _shift(self, points: Points) -> Points:
        """Interpolate the displacement. Outside the scan, use the one at its border."""
        ndimage = ndimage_module()
        index = physical(self._to_voxels, points).T
        for axis, samples in enumerate(self._samples):
            index[axis] = np.interp(index[axis], samples, np.arange(len(samples)))
        return np.stack([
            ndimage.map_coordinates(shift, index, order=1, mode="nearest", output=np.float64)
            for shift in self._shifts
        ], axis=1)

    def to_baseline(self, points: Points) -> Points:
        """Map follow-up positions to the baseline scan."""
        return points + self._shift(points)

    def to_followup(self, points: Points) -> Points:
        """Find the follow-up positions that map to these baseline positions."""
        # Retry with damping when a steep displacement makes full steps oscillate.
        initial = points - self._shift(points)
        for step in (1.0, 0.5):
            found = initial.copy()
            for _ in range(_INVERSION_STEPS):
                error = points - self.to_baseline(found)
                residual = np.abs(error).max(initial=0.0)
                if not np.isfinite(residual):
                    raise ModelExecutionError("Registration inverse has a non-finite residual")
                if residual < _INVERSION_MM:
                    return found
                found += step * error
        raise ModelExecutionError(
            f"Registration inverse did not converge within {_INVERSION_MM} mm. "
            "Cannot reliably match lesions. Check alignment or omit lesions for volumes only."
        )


def _mostly_inside(points: Points, scan: LoadedVolumes) -> bool:
    """Tell whether a scan covers at least half of a lesion's voxels."""
    inverse = np.asarray(np.linalg.inv(scan.affine_mm), dtype=np.float64)
    index = physical(inverse, points)
    shape = np.array(scan.mask_data.shape)
    return bool(np.all((index >= -0.5) & (index < shape - 0.5), axis=1).mean() >= 0.5)


def _match(
    loaded: tuple[LoadedVolumes, LoadedVolumes],
    found: tuple[list[Lesion], list[Lesion]], followup_ids: NDArray[np.uint16],
    aligned: _Aligned, names: dict[int, str], max_distance_mm: float,
) -> tuple[list[LesionRow], list[int]]:
    """Pair lesions on the follow-up grid and separate missing lesions from unseen ones."""
    before, after = found
    baseline, followup = loaded
    if aligned.ids.shape != followup.mask_data.shape:
        raise ModelExecutionError("The aligned lesions do not share the follow-up scan's grid")
    voxels = carried_voxels(aligned.ids, len(before))
    overlaps: dict[int, dict[int, int]] = {}
    for key, value in voxels.items():
        shared, counts = np.unique(followup_ids[tuple(value.T)], return_counts=True)
        overlaps[key] = {
            int(other): int(count) for other, count in zip(shared, counts, strict=True) if other
        }
    links = overlap_links(
        before, after, overlaps, {key: len(value) for key, value in voxels.items()},
    )
    paired_before = {link.baseline for link in links}
    paired_after = {link.followup for link in links}
    rest_before = [lesion for lesion in before if lesion.id not in paired_before]
    rest_after = [lesion for lesion in after if lesion.id not in paired_after]

    # Locate the others from their own voxels. A small lesion can fall between the voxels of
    # a coarser follow-up grid, and one beyond its border has no voxels there at all.
    mapping = ScanMapping(aligned.field, followup)
    located = {
        lesion.id: mapping.to_followup(physical(baseline.affine_mm, lesion.voxels))
        for lesion in rest_before
    }
    links += distance_links(
        rest_before, rest_after, located,
        followup_affine_mm=followup.affine_mm, max_distance_mm=max_distance_mm,
    )
    return lesion_rows(
        before, after, links, names,
        unseen_before={
            lesion.id for lesion in rest_after if not _mostly_inside(
                mapping.to_baseline(physical(followup.affine_mm, lesion.voxels)), baseline,
            )
        },
        unseen_after={
            lesion.id for lesion in rest_before
            if not _mostly_inside(located[lesion.id], followup)
        },
    )


def _structure_changes(
    scans: Sequence[_Scan], names: dict[int, str], edges: Sequence[set[int]],
) -> list[StructureChange]:
    rows: list[StructureChange] = []
    for label in sorted(scans[0].structures.keys() | scans[1].structures.keys()):
        before, after = (scan.structures.get(label) for scan in scans)
        delta, percent = change(
            before["volume_mm3"] / 1000.0 if before else 0.0,
            after["volume_mm3"] / 1000.0 if after else 0.0,
        )
        rows.append({
            "label": label, "structure": names[label], "baseline": before, "followup": after,
            "change_ml": delta, "change_percent": percent,
            "at_scan_edge": [
                time for time, touching in zip(_TIMES, edges, strict=True) if label in touching
            ],
        })
    return rows


def _write_structures(path: Path, case_id: str, rows: Sequence[StructureChange]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "case_id", "label", "structure",
            *(f"{time}_{key}" for key in _STRUCTURE_COLUMNS for time in _TIMES),
            "change_ml", "change_percent", "at_scan_edge",
        ])
        for row in rows:
            sides = (row["baseline"], row["followup"])
            writer.writerow(csv_cell(value) for value in (
                case_id, row["label"], row["structure"],
                *((side[key] if side else 0) for key in _STRUCTURE_COLUMNS for side in sides),
                row["change_ml"], row["change_percent"], " ".join(row["at_scan_edge"]),
            ))


def _write_lesions(path: Path, case_id: str, rows: Sequence[LesionRow]) -> None:
    keys = (
        "lesion", "structure", "label", "status", "matched_by", "distance_mm", "baseline_ml",
        "followup_ml", "change_ml", "change_percent", "baseline_diameter_mm",
        "followup_diameter_mm",
    )
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case_id", *keys, "baseline_centroid_ras_mm", "followup_centroid_ras_mm"])
        for row in rows:
            centroids = [
                "; ".join(" ".join(map(str, item["centroid_ras_mm"])) for item in side)
                for side in (row["baseline_components"], row["followup_components"])
            ]
            writer.writerow(csv_cell(value) for value in (
                case_id, *(row[key] for key in keys), *centroids,
            ))


def _delta(change_ml: float | None, percent: float | None) -> str:
    if change_ml is None:
        return "no comparison"
    return f"{change_ml:+} mL" + ("" if percent is None else f", {percent:+}%")


def _report(
    case_id: str, structures: Sequence[StructureChange], lesions: Sequence[LesionRow] | None,
    alignment: Alignment | None, skipped: Sequence[int], min_lesion_ml: float,
) -> str:
    lines = [f"Case: {case_id}", "", "Volume change, measured on each mask grid"]
    for row in structures:
        before, after = (
            side["volume_ml"] if side else 0.0 for side in (row["baseline"], row["followup"])
        )
        line = (
            f"- {row['structure']}: {before} -> {after} mL "
            f"({_delta(row['change_ml'], row['change_percent'])})"
        )
        for side, time in ((row["baseline"], "baseline"), (row["followup"], "follow-up")):
            if side is None:
                line += f" | not found on the {time} scan, check that it is covered"
        if row["at_scan_edge"]:
            times = " and ".join(row["at_scan_edge"]).replace("followup", "follow-up")
            line += f" | reaches the edge of the {times} scan"
        lines.append(line)
    if not structures:
        lines.append("No foreground structures in either scan.")
    if lesions is None:
        return "\n".join(lines) + "\n"
    lines += ["", "Lesions"]
    for row in lesions:
        parts = [f"- {row['lesion']}. {row['structure']}, {row['status'].replace('_', ' ')}:"]
        parts.append(
            f"{row['baseline_ml'] if row['baseline_ml'] is not None else 'n/a'} -> "
            f"{row['followup_ml'] if row['followup_ml'] is not None else 'n/a'} mL "
            f"({_delta(row['change_ml'], row['change_percent'])})"
        )
        if row["baseline_diameter_mm"] is not None and row["followup_diameter_mm"] is not None:
            parts.append(
                f"| longest axial {row['baseline_diameter_mm']} -> "
                f"{row['followup_diameter_mm']} mm"
            )
        if row["distance_mm"] is not None:
            parts.append(f"| paired at {row['distance_mm']} mm without overlap")
        lines.append(" ".join(parts))
    if not lesions and not any(skipped):
        lines.append("No lesions in either scan.")
    if any(skipped):
        lines.append(
            f"Skipped below {min_lesion_ml} mL: {skipped[0]} baseline, {skipped[1]} follow-up."
        )
    if alignment is not None:
        lines += [
            "",
            f"Alignment: mean shift {alignment['mean_displacement_mm']} mm, maximum "
            f"{alignment['max_displacement_mm']} mm, image correlation "
            f"{alignment['image_correlation']}. Lesion pairs depend on it. Compare "
            "aligned_baseline.nii.gz with the follow-up scan before relying on them.",
        ]
    return "\n".join(lines) + "\n"


def run(
    *,
    output_dir: str | Path,
    baseline_path: str | Path | None = None,
    followup_path: str | Path | None = None,
    baseline_mask_path: str | Path | None = None,
    followup_mask_path: str | Path | None = None,
    preset: Literal[
        "prostate", "kidneys", "hemorrhage", "effusion", "spleen", "liver"
    ] | None = None,
    model_id: str | None = None,
    classes: str | list[str] | None = None,
    weights_path: str | Path | None = None,
    model_arguments: dict[str, JsonValue] | None = None,
    labels: dict[str, str] | None = None,
    mode: Literal["standard", "fast", "coarse"] | None = None,
    lesions: str | list[str] | None = None,
    modality: Literal["ct", "mri"] | None = None,
    max_distance_mm: float = 10.0,
    min_lesion_ml: float = 0.0,
    registration_weights_path: str | Path | None = None,
    case_id: str | None = None,
    preview: bool = True,
) -> dict[str, object]:
    """Compare structure and lesion volumes between a baseline and a follow-up scan.

    Both scans are segmented with the same model, or measured from existing masks. Every
    volume and diameter comes from the corresponding mask grid. Name ``lesions`` to also follow
    each separate lesion: uniGradICON aligns the baseline to the follow-up, and lesions that
    overlap or lie within ``max_distance_mm`` are paired. Alignment never changes a volume.

    Args:
        output_dir: New directory for ``comparison.json``, ``structures.csv``, ``report.txt``,
            the masks and previews. With ``lesions`` it also holds ``lesions.csv`` and
            ``aligned_baseline.nii.gz``.
        baseline_path: Earlier 3D scan, as NIfTI or a DICOM series folder.
        followup_path: Later 3D scan of the same patient and body region.
        baseline_mask_path: Existing label mask of the baseline scan, instead of segmenting.
        followup_mask_path: Existing mask of the follow-up scan with the same label values.
        preset: ``measure`` preset that selects the model and structures.
        model_id: Segmentation model for both scans, or the source of label names for masks.
        classes: One structure name or a list of names for models that accept ``classes``.
        weights_path: Optional local weights folder for the segmentation model.
        model_arguments: Optional extra keyword arguments for the segmentation model.
        labels: Optional integer-keyed label names (for example ``{"1": "metastasis"}``).
        mode: Segmentation resolution for models that accept ``mode``.
        lesions: Structure names whose separate components are followed one by one.
        modality: ``ct`` or ``mri``, the type of both scans. Required with ``lesions``.
        max_distance_mm: Largest gap between two aligned lesions that still pairs them.
        min_lesion_ml: Keep a matched group if any component on either scan reaches this volume.
        registration_weights_path: Optional local uniGradICON weights folder.
        case_id: Identifier for table rows. Defaults to the follow-up filename stem.
        preview: Write an overlay preview of each scan when Pillow is installed.

    Raises:
        ValueError: The inputs are incomplete, a lesion name is not a label of the masks, or
            a mask and its scan have different grids.
        FileExistsError: ``output_dir`` already exists.
    """
    validate_arguments(
        output_dir=output_dir, baseline_path=baseline_path, followup_path=followup_path,
        baseline_mask_path=baseline_mask_path, followup_mask_path=followup_mask_path,
        preset=preset, model_id=model_id, classes=classes, weights_path=weights_path,
        model_arguments=model_arguments, labels=labels, mode=mode, lesions=lesions,
        modality=modality, max_distance_mm=max_distance_mm, min_lesion_ml=min_lesion_ml,
        registration_weights_path=registration_weights_path, case_id=case_id, preview=preview,
    )
    destination = Path(output_dir).expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Output directory already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    inputs = [
        tuple(Path(path).expanduser() if path is not None else None for path in pair)
        for pair in ((baseline_path, baseline_mask_path), (followup_path, followup_mask_path))
    ]
    for time, (_, mask) in zip(_TIMES, inputs, strict=True):
        if mask is not None:
            # Volumes and positions need a stated transform, not one that a reader assumes.
            try:
                nifti_grid(mask)
            except ValueError as error:
                raise InvalidInputError(f"{time}_mask_path: {error}") from error
    last = inputs[1][0] or inputs[1][1]
    assert last is not None
    identifier = case_id or last.name.removesuffix(".gz").removesuffix(".nii") or "case"

    with TemporaryDirectory(dir=destination.parent, prefix=".compare-scans-") as temporary:
        work = Path(temporary).resolve()
        scans: list[_Scan] = []
        # One session keeps the segmentation model loaded for both scans, then frees it.
        with measure.load_model(
            preset=preset, model_id=model_id, weights_path=weights_path,
        ) as session:
            for time, (image, mask) in zip(_TIMES, inputs, strict=True):
                scans.append(_measured(session.run(
                    output_dir=work / time, image_path=image, mask_path=mask, classes=classes,
                    model_arguments=model_arguments, labels=labels, case_id=identifier,
                    mode=mode, preview=preview,
                ), image, mask))
        baseline, followup = scans
        # Include declared labels that neither mask contains, such as a tumor nobody has.
        declared = (
            registry.get_model(model_id).label_names()
            if model_id is not None and baseline_mask_path is not None else {}
        )
        declared.update(registry.label_map(labels))
        declared.pop(0, None)
        names = {**declared, **followup.names, **baseline.names}
        for label in baseline.structures.keys() | followup.structures.keys():
            names.setdefault(label, f"label_{label}")
        if conflicts := [
            label for label in baseline.names.keys() & followup.names.keys()
            if baseline.names[label] != followup.names[label]
        ]:
            raise InvalidInputError(f"The scans name labels {sorted(conflicts)} differently")

        loaded = (load_canonical_volumes(baseline.mask), load_canonical_volumes(followup.mask))
        structures = _structure_changes(scans, names, [_edges(item) for item in loaded])
        aligned: _Aligned | None = None
        rows: list[LesionRow] | None = None
        skipped = [0, 0]
        if lesions is not None:
            assert modality is not None
            wanted = structure_names(lesions, "lesions")
            known = set(names.values())
            if missing := [name for name in wanted if name not in known]:
                raise InvalidInputError(
                    f"No label is named {', '.join(map(repr, missing))}. The masks have: "
                    f"{', '.join(sorted(known)) or 'no labels'}"
                )
            # Two label values can share a name, such as the left and right of a pair.
            selected = [value for value in sorted(names) if names[value] in wanted]
            before, before_ids, skipped[0] = find_lesions(
                loaded[0], selected, min_ml=min_lesion_ml,
            )
            after, after_ids, skipped[1] = find_lesions(loaded[1], selected, min_ml=min_lesion_ml)
            rows = []
            if len(before) > skipped[0] or len(after) > skipped[1]:
                aligned = _align(
                    baseline, followup, before_ids, loaded, work,
                    modality=modality, weights_path=registration_weights_path,
                )
                rows, skipped = _match(
                    loaded, (before, after), after_ids, aligned, names, max_distance_mm,
                )
        return _publish(
            work, destination, identifier, scans, structures, rows, aligned, skipped,
            settings={
                "preset": preset, "labels": names, "lesions": lesions, "modality": modality,
                "max_distance_mm": max_distance_mm, "min_lesion_ml": min_lesion_ml,
            },
        )


def _publish(
    work: Path, destination: Path, case_id: str, scans: Sequence[_Scan],
    structures: Sequence[StructureChange], lesions: Sequence[LesionRow] | None,
    aligned: _Aligned | None, skipped: Sequence[int], *, settings: dict[str, object],
) -> dict[str, object]:
    """Write every report beside the kept images, then reveal the folder at once."""
    stage = work / "results"
    stage.mkdir()
    files: dict[str, tuple[Path, Artifact]] = {}

    def table(role: str, name: str) -> Path:
        path = stage / name
        kind = "measurement" if name.endswith(".csv") else "report"
        files[role] = path, artifact(kind=kind, coordinate_space="not_applicable")
        return path

    providers: dict[str, JsonValue] = {}
    mask_grids: dict[str, ImageGrid] = {}
    for time, scan in zip(_TIMES, scans, strict=True):
        mask_grids[time] = nifti_grid(scan.mask)
        history = cast(dict[str, dict[str, JsonValue]], scan.details["provenance"])
        providers.update(history["providers"])
        if scan.generated is not None:
            entry = scan.generated.copy()
            if entry.get("grid_of") == "image_path":
                entry["grid_of"] = f"{time}_path"
            else:
                entry.pop("grid_of", None)
            path = stage / f"{time}_{scan.mask.name}"
            scan.mask.rename(path)
            files[f"{time}_mask"] = path, entry
        if scan.preview is not None:
            path = stage / f"{time}_preview.png"
            scan.preview.rename(path)
            files[f"{time}_preview"] = (
                path, artifact(kind="preview", coordinate_space="not_applicable"),
            )
    if aligned is not None:
        providers[aligned.summary["model_id"]] = aligned.provider
        path = stage / "aligned_baseline.nii.gz"
        aligned.image.rename(path)
        files["aligned_baseline"] = path, artifact(
            kind="registered_image", coordinate_space="image_physical", grid_of="followup_path",
        )

    history = provenance.workflow(providers, provenance.parameters(settings), {
        "volumes": "mask grids", "aligned": "lesion pairing only" if aligned else None,
    })
    counts: dict[str, int] = {}
    for row in lesions or ():
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    details: dict[str, object] = {
        "case_id": case_id, "model_id": scans[1].details["model_id"],
        "structure_count": len(structures), "mask_grids": mask_grids,
        "lesion_counts": counts if lesions is not None else None,
        "alignment": aligned.summary if aligned else None, "provenance": history,
    }
    document = {
        **details, "baseline_summary": scans[0].summary, "followup_summary": scans[1].summary,
        "structures": structures, "lesions": lesions,
        "skipped_small_lesions": dict(zip(_TIMES, skipped, strict=True)),
    }
    table("comparison", "comparison.json").write_text(
        json.dumps(document, indent=2, allow_nan=False), encoding="utf-8",
    )
    _write_structures(table("structures_table", "structures.csv"), case_id, structures)
    if lesions is not None:
        _write_lesions(table("lesions_table", "lesions.csv"), case_id, lesions)
    table("report", "report.txt").write_text(_report(
        case_id, structures, lesions, aligned.summary if aligned else None, skipped,
        cast(float, settings["min_lesion_ml"]),
    ), encoding="utf-8")

    checked = validate_outputs({
        "outputs": {
            role: (destination / path.name).as_posix() for role, (path, _) in files.items()
        },
        "artifacts": {role: entry for role, (_, entry) in files.items()},
    })
    stage.rename(destination)
    return {"outputs": checked.paths, "artifacts": checked.artifacts, "details": details}
