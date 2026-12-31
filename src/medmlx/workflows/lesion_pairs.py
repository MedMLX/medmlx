"""Pair the lesions of two scans after alignment, without resampling what is measured.

Lesions are the 26-connected components of one mask label. Baseline lesions are carried onto
the follow-up grid only to find their counterparts. Volumes and diameters always come from
the grid of the original mask.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict, cast

import numpy as np
from medmlx_core.postprocess import binary_mask_slices
from numpy.typing import NDArray

from medmlx.outputs import spatial_module
from medmlx.workflows.measure_geometry import ComponentMeasurement, measure_binary_roi

if TYPE_CHECKING:
    from medmlx.workflows.measure_geometry import LoadedVolumes

type LesionStatus = Literal[
    "matched", "merged", "split", "merged_and_split", "new", "resolved",
    "outside_baseline_scan", "outside_followup_scan",
]
type Points = NDArray[np.float64]
type Indices = NDArray[np.int64]

# Lesion IDs are written as a uint16 label map for the registration model.
MAX_LESIONS = 65535
# Two adjacent lesions can graze after an imperfect alignment. Ignore an overlap below this
# fraction of the smaller lesion.
_MIN_OVERLAP = 0.1
# Accept a distance equal to the limit when the coordinates carry rounding error.
_DISTANCE_ROUNDING_MM = 1e-4


class _Ndimage(Protocol):
    def label(
        self, input: NDArray[np.bool_], structure: NDArray[np.bool_],
    ) -> tuple[NDArray[np.int32], int]: ...

    def find_objects(
        self, input: NDArray[np.generic], max_label: int,
    ) -> list[tuple[slice, slice, slice] | None]: ...


class Tree(Protocol):
    """The nearest-neighbor query of ``scipy.spatial.cKDTree``."""

    def query(
        self, x: Points, *, distance_upper_bound: float = ...,
    ) -> tuple[Points, Indices]: ...


class LesionRow(TypedDict):
    """One lesion followed from the baseline to the follow-up scan."""

    lesion: int
    structure: str
    label: int
    status: LesionStatus
    matched_by: Literal["overlap", "distance"] | None
    distance_mm: float | None
    baseline_ml: float | None
    followup_ml: float | None
    change_ml: float | None
    change_percent: float | None
    baseline_diameter_mm: float | None
    followup_diameter_mm: float | None
    baseline_components: list[ComponentMeasurement]
    followup_components: list[ComponentMeasurement]


@dataclass(frozen=True)
class Lesion:
    """One connected component in the canonical grid of its own mask."""

    id: int
    label: int
    metrics: ComponentMeasurement
    voxels: Indices


def tree(points: Points) -> Tree:
    """Index points in millimeters for nearest-neighbor queries."""
    spatial = import_module("scipy.spatial")
    return cast(Tree, spatial.cKDTree(points))


def physical(affine_mm: Points, voxels: NDArray[np.generic]) -> Points:
    """Convert voxel indices to RAS millimeters."""
    return np.asarray(voxels, dtype=np.float64) @ affine_mm[:3, :3].T + affine_mm[:3, 3]


def find_lesions(
    loaded: LoadedVolumes, labels: Sequence[int], *, min_ml: float,
) -> tuple[list[Lesion], NDArray[np.uint16], int]:
    """Measure the components of each label and map their IDs on the canonical grid.

    Returns the lesions, the ID map and how many components were smaller than ``min_ml``.
    """
    ndimage = cast(_Ndimage, import_module("scipy.ndimage"))
    spatial = spatial_module()
    ids = np.zeros(loaded.mask_data.shape, dtype=np.uint16)
    lesions: list[Lesion] = []
    skipped = 0
    for value in labels:
        # A float32 comparison would round large label values to their neighbors, and so
        # would a float64 one for the largest integers.
        target = value if loaded.mask_data.dtype.kind in "iu" else np.float64(value)
        if int(target) != value:
            continue
        mask = loaded.mask_data == target
        crop = binary_mask_slices(mask)
        if crop is None:
            continue
        regions, count = ndimage.label(mask[crop], structure=np.ones((3, 3, 3), dtype=np.bool_))
        sizes = np.bincount(regions.ravel(), minlength=count + 1)
        for region, local in enumerate(ndimage.find_objects(regions, max_label=count), start=1):
            if local is None:
                continue
            voxels = int(sizes[region])
            if voxels * loaded.voxel_mm3 / 1000.0 < min_ml:
                skipped += 1
                continue
            if len(lesions) == MAX_LESIONS:
                raise ValueError(
                    f"More than {MAX_LESIONS} separate lesions. Set min_lesion_ml to skip specks"
                )
            roi = regions[local] == region
            i, j, k = (
                slice(outer.start + inner.start, outer.start + inner.stop)
                for outer, inner in zip(crop, local, strict=True)
            )
            box = (i, j, k)
            metrics = measure_binary_roi(roi, box, loaded, voxels=voxels, spatial=spatial)
            identifier = metrics["component_id"] = len(lesions) + 1
            ids[box][roi] = identifier
            start = np.array([axis.start for axis in box], dtype=np.int64)
            lesions.append(Lesion(identifier, value, metrics, np.argwhere(roi) + start))
    return lesions, ids, skipped


def carried_voxels(warped_ids: NDArray[np.generic], count: int) -> dict[int, Indices]:
    """List the follow-up voxels that each baseline lesion covers after alignment."""
    ndimage = cast(_Ndimage, import_module("scipy.ndimage"))
    found: dict[int, Indices] = {}
    for region, box in enumerate(ndimage.find_objects(warped_ids, max_label=count), start=1):
        if box is not None:
            start = np.array([axis.start for axis in box], dtype=np.int64)
            found[region] = np.argwhere(warped_ids[box] == region) + start
    return found


@dataclass(frozen=True)
class Link:
    """One baseline lesion and one follow-up lesion judged to be the same."""

    baseline: int
    followup: int
    distance_mm: float | None = None


def overlap_links(
    baseline: Sequence[Lesion], followup: Sequence[Lesion], overlaps: dict[int, dict[int, int]],
    sizes: dict[int, int],
) -> list[Link]:
    """Link lesions of the same label that overlap after alignment.

    ``overlaps`` holds the voxels each aligned baseline lesion shares with each follow-up
    lesion and ``sizes`` its aligned voxel count.
    """
    labels = {lesion.id: lesion.label for lesion in followup}
    voxels = {lesion.id: lesion.metrics["voxels"] for lesion in followup}
    return [
        Link(lesion.id, other)
        for lesion in baseline
        for other, shared in sorted(overlaps.get(lesion.id, {}).items())
        if labels[other] == lesion.label
        and shared >= _MIN_OVERLAP * min(sizes[lesion.id], voxels[other])
    ]


def distance_links(
    baseline: Sequence[Lesion], followup: Sequence[Lesion], located: dict[int, Points],
    *, followup_affine_mm: Points, max_distance_mm: float,
) -> list[Link]:
    """Link the nearest lesions of the same label one to one, up to ``max_distance_mm``.

    ``located`` holds the aligned voxel positions of each baseline lesion in follow-up
    millimeters. The distance is the one between the closest voxel centers.
    """
    limit = max_distance_mm + _DISTANCE_ROUNDING_MM
    near: list[tuple[float, int, int]] = []
    for item in followup if baseline else ():
        index = tree(physical(followup_affine_mm, item.voxels))
        for other in baseline:
            if other.label != item.label:
                continue
            distances, _ = index.query(located[other.id], distance_upper_bound=limit)
            nearest = float(distances.min())
            if nearest <= limit:
                near.append((nearest, other.id, item.id))
    links: list[Link] = []
    used_before: set[int] = set()
    used_after: set[int] = set()
    for distance, first, second in sorted(near):
        if first not in used_before and second not in used_after:
            used_before.add(first)
            used_after.add(second)
            links.append(Link(first, second, round(distance, 3)))
    return links


def change(before: float, after: float) -> tuple[float, float | None]:
    """Return the absolute and percent change; percent is None from a zero baseline."""
    return round(after - before, 3), round(100.0 * (after - before) / before, 1) if before else None


def _groups(links: Sequence[Link]) -> list[tuple[set[int], set[int], list[Link]]]:
    """Join links that share a lesion, as when several lesions merge into one."""
    groups: list[tuple[set[int], set[int], list[Link]]] = []
    for link in links:
        first, second, members = {link.baseline}, {link.followup}, [link]
        rest: list[tuple[set[int], set[int], list[Link]]] = []
        for group in groups:
            if group[0] & first or group[1] & second:
                first |= group[0]
                second |= group[1]
                members = [*group[2], *members]
            else:
                rest.append(group)
        groups = [*rest, (first, second, members)]
    return groups


def _status(before: int, after: int) -> LesionStatus:
    if before == after == 1:
        return "matched"
    if after == 1:
        return "merged"
    return "split" if before == 1 else "merged_and_split"


def lesion_rows(
    baseline: Sequence[Lesion], followup: Sequence[Lesion], links: Sequence[Link],
    names: dict[int, str], *, unseen_before: set[int], unseen_after: set[int],
) -> list[LesionRow]:
    """Describe every lesion once, largest first within each structure.

    ``unseen_before`` holds follow-up lesions outside the baseline scan and
    ``unseen_after`` baseline lesions outside the follow-up scan.
    """
    first = {lesion.id: lesion for lesion in baseline}
    second = {lesion.id: lesion for lesion in followup}
    groups: list[tuple[LesionStatus, list[Lesion], list[Lesion], list[Link]]] = [
        (_status(len(a), len(b)), [first[i] for i in sorted(a)], [second[i] for i in sorted(b)], g)
        for a, b, g in _groups(links)
    ]
    linked_before = {link.baseline for link in links}
    linked_after = {link.followup for link in links}
    for item in baseline:
        if item.id not in linked_before:
            groups.append((
                "outside_followup_scan" if item.id in unseen_after else "resolved", [item], [], [],
            ))
    for item in followup:
        if item.id not in linked_after:
            groups.append((
                "outside_baseline_scan" if item.id in unseen_before else "new", [], [item], [],
            ))

    rows: list[LesionRow] = []
    for status, before, after, members in groups:
        label = (before or after)[0].label
        old, new = (
            sum(item.metrics["volume_mm3"] for item in side) / 1000.0 for side in (before, after)
        )
        covered = status not in ("outside_baseline_scan", "outside_followup_scan")
        delta, percent = change(old, new) if covered else (None, None)
        distances = [link.distance_mm for link in members if link.distance_mm is not None]
        diameters = [
            max((item.metrics["axial_longest_diameter_mm"] for item in side), default=None)
            for side in (before, after)
        ]
        rows.append({
            "lesion": 0, "structure": names[label], "label": label, "status": status,
            "matched_by": ("distance" if distances else "overlap") if members else None,
            "distance_mm": max(distances, default=None),
            "baseline_ml": round(old, 3) if before or covered else None,
            "followup_ml": round(new, 3) if after or covered else None,
            "change_ml": delta, "change_percent": percent,
            "baseline_diameter_mm": diameters[0], "followup_diameter_mm": diameters[1],
            "baseline_components": [item.metrics for item in before],
            "followup_components": [item.metrics for item in after],
        })
    rows.sort(key=lambda row: (
        row["label"], -max(row["baseline_ml"] or 0.0, row["followup_ml"] or 0.0),
    ))
    for number, row in enumerate(rows, start=1):
        row["lesion"] = number
    return rows
