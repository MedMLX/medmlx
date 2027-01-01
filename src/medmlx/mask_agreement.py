"""Score a predicted 3D mask against a reference mask on the same voxel grid."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import numpy as np
from medmlx_core.postprocess import binary_mask_slices
from numpy.typing import NDArray

from medmlx._roi import ndimage_module, spatial_tree
from medmlx.grids import header_grid, require_matching_affines
from medmlx.outputs import MAX_LABELS, label_counts, open_nifti, readable_nifti
from medmlx.payloads import EvaluationLabel, LabelScore

type Points = NDArray[np.float64]

# NIfTI stores voxel sizes as float32, so a distance equal to the tolerance can exceed it by
# this fraction.
_DISTANCE_ROUNDING = 1e-6


def _load(
    path: Path, role: str, grid_mm: Points | None = None,
) -> tuple[NDArray[np.generic], Points, set[int]]:
    """Read a label map in canonical orientation with its transform in millimeters.

    With ``grid_mm``, follow the voxel axes of that grid instead. On a 45 degree oblique
    scan, header rounding alone can change the closest world axis of one of two equal grids.
    """
    import nibabel as nib
    from nibabel.orientations import io_orientation

    if not path.name.lower().endswith((".nii", ".nii.gz")):
        raise ValueError(f"The {role} must be a .nii or .nii.gz file")
    with readable_nifti(f"Unreadable {role}"):
        stored = open_nifti(path)
        # open_nifti adds a third axis of unknown thickness to a 2D image.
        if len(cast(nib.Nifti1Image, nib.load(path)).shape) < 3:
            raise ValueError(f"The {role} must be a 3D mask")
        # Check the stored header first: reorienting invents a transform when none is coded.
        source = np.asarray(header_grid(stored.header)["affine_mm"], dtype=np.float64)
        axes = source if grid_mm is None else np.linalg.inv(grid_mm) @ source
        image = stored.as_reoriented(io_orientation(axes))
        affine = np.asarray(header_grid(image.header)["affine_mm"], dtype=np.float64)
        data = np.asanyarray(image.dataobj)
    counts = label_counts(data)
    if counts is None or any(value < 0 for value, _ in counts):
        raise ValueError(
            f"The {role} must hold at most {MAX_LABELS} nonnegative whole-number labels"
        )
    labels = {value for value, _ in counts if value}
    if data.dtype.kind == "f":
        # A float32 comparison would round large label values to their neighbors.
        data = data.astype(np.int32 if max(labels, default=0) < 2**31 else np.int64)
    return data, affine, labels


def _surface(mask: NDArray[np.bool_], affine: Points) -> Points:
    """Return the centers of mask voxels that have a face neighbor outside the mask."""
    ndimage = ndimage_module()
    border = np.argwhere(mask & ~ndimage.binary_erosion(mask))
    return border.astype(np.float64) @ affine[:3, :3].T


def _distances(first: Points, second: Points) -> Points:
    return spatial_tree(second).query(first, workers=-1)[0]


def _score(
    label: EvaluationLabel, prediction: NDArray[np.bool_], reference: NDArray[np.bool_],
    affine: Points, tolerance_mm: float,
) -> LabelScore:
    voxel_ml = abs(float(np.linalg.det(affine[:3, :3]))) / 1000.0
    predicted, expected = int(np.count_nonzero(prediction)), int(np.count_nonzero(reference))
    shared = int(np.count_nonzero(prediction & reference))
    score: LabelScore = {
        "name": label["name"], "status": "scored",
        "dice": None, "precision": None, "sensitivity": None,
        "hd95_mm": None, "mean_surface_distance_mm": None, "surface_dice": None,
        "prediction_ml": predicted * voxel_ml, "reference_ml": expected * voxel_ml,
        "volume_difference_ml": (predicted - expected) * voxel_ml,
        "volume_difference_percent": (
            100.0 * (predicted - expected) / expected if expected else None
        ),
    }
    if not predicted and not expected:
        score["status"] = "absent"
        return score
    score["dice"] = 2.0 * shared / (predicted + expected)
    if predicted:
        score["precision"] = shared / predicted
    if expected:
        score["sensitivity"] = shared / expected
    if not predicted or not expected:
        score["status"] = "missed" if expected else "false_positive"
        return score
    box = binary_mask_slices(prediction | reference)
    assert box is not None
    first, second = _surface(prediction[box], affine), _surface(reference[box], affine)
    outward, inward = _distances(first, second), _distances(second, first)
    both = np.concatenate([outward, inward])
    score["hd95_mm"] = float(max(np.percentile(outward, 95), np.percentile(inward, 95)))
    score["mean_surface_distance_mm"] = float(both.mean())
    score["surface_dice"] = float(
        np.count_nonzero(both <= tolerance_mm * (1.0 + _DISTANCE_ROUNDING)) / both.size
    )
    return score


def _require_unique_names(names: Mapping[int, str], present: set[int]) -> None:
    """Refuse to average two label values as if they were one structure."""
    used: dict[str, int] = {}
    for value in sorted({*names, *present}):
        name = names.get(value, f"label_{value}")
        if name in used:
            raise ValueError(
                f"Labels {used[name]} and {value} are both named {name!r}. Pass labels to say "
                "which values to combine or how to name them"
            )
        used[name] = value


def score_masks(
    mask_path: Path, reference_path: Path, *, labels: Sequence[EvaluationLabel] = (),
    names: Mapping[int, str] | None = None, tolerance_mm: float = 2.0,
) -> list[LabelScore]:
    """Compare two label maps voxel by voxel, without resampling either of them.

    Without ``labels``, every value in either mask is compared with the same value in the
    other. ``names`` names those values.

    Raises:
        ValueError: A file is not a 3D label map, the two grids differ, or two label values
            share a name.
    """
    predicted, a, present = _load(mask_path, "mask")
    reference, b, expected = _load(reference_path, "reference", a)
    if predicted.shape != reference.shape:
        raise ValueError(
            f"Mask and reference dimensions differ: {predicted.shape} and {reference.shape}"
        )
    require_matching_affines(predicted.shape, a, b)
    if not labels:
        _require_unique_names(names or {}, present | expected)
    chosen = labels or [
        EvaluationLabel(
            name=(names or {}).get(value, f"label_{value}"), prediction=[value], reference=[value],
        )
        for value in sorted(present | expected)
    ]

    def select(data: NDArray[np.generic], values: list[int]) -> NDArray[np.bool_]:
        return data == values[0] if len(values) == 1 else np.isin(data, values)

    return [
        _score(
            label, select(predicted, label["prediction"]), select(reference, label["reference"]),
            b, tolerance_mm,
        )
        for label in chosen
    ]


__all__ = ["score_masks"]
