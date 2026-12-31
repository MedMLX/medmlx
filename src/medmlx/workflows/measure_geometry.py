"""3D morphometry for NIfTI label masks on arbitrary physical grids.

All measurements operate on canonical RAS volumes produced by ``nibabel`` using
physical coordinates in millimeters (declared ``meter`` and ``micron`` units
convert to millimeters; unspecified units are treated as millimeters).

Geometric conventions:
- ``volume_mm3`` / ``volume_ml``: exact voxel count times ``|det(affine_mm[:3, :3])|``.
- ``extent_rl_mm``, ``extent_ap_mm``, ``extent_si_mm``: voxel-inclusive outer
  physical span along canonical RAS axes (equals ``bbox_mm`` on orthogonal grids
  and projects voxel footprints onto RAS axes on oblique grids).
- ``abc2``: Kothari ABC/2 reference on the largest-area canonical acquisition slice
  (``a_mm`` longest in-plane diameter, ``b_mm`` perpendicular short diameter,
  ``c_mm`` area-weighted slice count times perpendicular slice spacing
  ``voxel_mm3 / pixel_area_mm2``, so oblique gantry tilt does not inflate ``C``).
- ``axial_longest_diameter_mm``, ``axial_short_diameter_mm`` and
  ``max_3d_diameter_mm``: center-to-center Euclidean distances between foreground
  voxel centers, matching ``medmlx.outputs.summarize_output`` conventions.
  ``axial_short_diameter_mm`` is the maximum width perpendicular to the longest
  in-plane diameter on that same axial slice.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast

import numpy as np
from medmlx_core.errors import InvalidInputError
from medmlx_core.postprocess import binary_mask_slices
from numpy.typing import NDArray

from medmlx._roi import Ndimage, finite_samples, intensity_stats, label_boxes, ndimage_module
from medmlx.grids import header_grid
from medmlx.outputs import (
    MAX_LABELS,
    SpatialModule,
    canonical_scan_volume,
    label_counts,
    millimetres_per_unit,
    open_nifti,
    readable_nifti,
    roi_centroid_ijk,
    slice_hull_ij,
    spatial_module,
)
from medmlx.payloads import RoiIntensityStats

if TYPE_CHECKING:
    import nibabel

_PAIRWISE_BLOCK = 512


class IntensityMetrics(RoiIntensityStats):
    """ROI intensity summary extended with finite extrema."""

    min: float
    max: float


class Abc2Metrics(TypedDict):
    """Kothari ABC/2 reference dimensions measured on the largest-area axial slice."""

    slice_index: int
    a_mm: float
    b_mm: float
    c_mm: float
    volume_ml: float


class _RoiGeometry(TypedDict):
    """Geometric fields preceding the component summary in measurement reports."""

    voxels: int
    volume_mm3: float
    volume_ml: float
    equivalent_diameter_mm: float
    extent_rl_mm: float
    extent_ap_mm: float
    extent_si_mm: float
    axial_longest_diameter_mm: float
    axial_short_diameter_mm: float
    axial_longest_slice: int
    max_axial_area_cm2: float
    max_axial_area_slice: int
    max_3d_diameter_mm: float
    centroid_ras_mm: list[float]


class _RoiMetrics(_RoiGeometry):
    """Measurements shared by whole labels and individual components."""

    abc2: Abc2Metrics
    intensity: IntensityMetrics | None


class ComponentMeasurement(_RoiMetrics):
    """Morphometry for one 26-connected foreground component."""

    component_id: int


class StructureMeasurement(_RoiMetrics):
    """Volumetric, linear and optional intensity metrics for one integer mask label."""

    label: int
    name: str | None
    components: int
    largest_component_ml: float
    component_details: list[ComponentMeasurement] | None


class VolumeGeometry(TypedDict):
    """Canonical RAS grid metadata shared by all structure measurements."""

    shape: list[int]
    spacing_mm: list[float]
    voxel_volume_mm3: float
    orientation: str
    units: str
    assumed_mm: bool


@dataclass(frozen=True)
class LoadedVolumes:
    """Validated canonical RAS mask, optional matching scan and derived physical frame."""

    mask_image: nibabel.Nifti1Image
    mask_data: NDArray[np.generic]
    scan_data: NDArray[np.generic] | None
    affine_mm: NDArray[np.float64]
    slice_r: NDArray[np.float64]
    pixel_area_mm2: float
    slice_thickness_mm: float
    voxel_mm3: float
    voxel_footprint_mm: NDArray[np.float64]
    geometry: VolumeGeometry
    counts: list[tuple[int, int]]


def load_canonical_volumes(
    mask_path: Path, *, image_path: Path | None = None,
    volumes: Mapping[Path, nibabel.Nifti1Image] | None = None,
) -> LoadedVolumes:
    """Load a 3D NIfTI label mask and optional matching scan in canonical RAS space.

    Raises:
        FileNotFoundError: ``mask_path`` or ``image_path`` does not exist.
        InvalidInputError: Non-3D mask, invalid transform, non-integral labels or
            grid mismatch with ``image_path``.
    """
    import nibabel as nib
    from nibabel.affines import voxel_sizes

    try:
        raw_mask = open_nifti(
            mask_path, measurement=True,
            loaded=volumes.get(mask_path.resolve()) if volumes else None,
        )
        # Reorientation can encode a fallback transform as if the file supplied it.
        header_grid(raw_mask.header)
    except ValueError as error:
        raise InvalidInputError(str(error)) from error

    canonical = nib.as_closest_canonical(raw_mask)
    affine = canonical.affine
    if affine is None:
        raise InvalidInputError(f"{mask_path} has no spatial affine")
    units = canonical.header.get_xyzt_units()[0]
    try:
        scale = millimetres_per_unit(canonical)
    except KeyError as error:
        raise InvalidInputError(f"Unsupported NIfTI spatial units: {units}") from error

    affine_mm = np.asarray(affine, dtype=np.float64).copy()
    affine_mm[:3] *= scale
    if not np.isfinite(affine_mm).all():
        raise InvalidInputError(f"{mask_path} has a non-finite spatial affine")
    voxel_mm3 = abs(float(np.linalg.det(affine_mm[:3, :3])))
    if not math.isfinite(voxel_mm3) or voxel_mm3 <= 0:
        raise InvalidInputError(f"{mask_path} has a singular spatial affine")

    # Orthonormal 2D slice frame: basis_2d = Q @ R with Q^T Q = I_2 preserves
    # all in-plane Euclidean lengths and angles, including on oblique/sheared grids.
    _, r_mat = np.linalg.qr(affine_mm[:3, :2])
    slice_r = np.asarray(r_mat[:2, :2], dtype=np.float64)
    pixel_area_mm2 = abs(float(np.linalg.det(slice_r)))
    if not math.isfinite(pixel_area_mm2) or pixel_area_mm2 <= 0:
        raise InvalidInputError(f"{mask_path} has a degenerate axial plane transform")
    slice_thickness_mm = voxel_mm3 / pixel_area_mm2

    try:
        with readable_nifti(f"Unreadable NIfTI image {mask_path}"):
            data = np.asanyarray(canonical.dataobj)
    except ValueError as error:
        raise InvalidInputError(str(error)) from error
    counts = label_counts(data)
    if counts is None or any(value < 0 for value, _ in counts):
        raise InvalidInputError(
            f"Mask requires at most {MAX_LABELS} nonnegative integral label values"
        )

    scan_data: NDArray[np.generic] | None = None
    if image_path is not None:
        try:
            raw_scan = open_nifti(
                image_path, measurement=True,
                loaded=volumes.get(image_path.resolve()) if volumes else None,
            )
            header_grid(raw_scan.header)
            scan_data = canonical_scan_volume(image_path, canonical, data.shape, 0, scan=raw_scan)
        except ValueError as error:
            raise InvalidInputError(str(error)) from error

    spacing_mm = [round(float(size), 6) for size in voxel_sizes(affine_mm)]
    voxel_footprint_mm = np.sum(np.abs(affine_mm[:3, :3]), axis=1)
    geometry: VolumeGeometry = {
        "shape": [int(dim) for dim in data.shape],
        "spacing_mm": spacing_mm,
        "voxel_volume_mm3": round(voxel_mm3, 6),
        "orientation": "RAS",
        "units": "mm",
        "assumed_mm": units == "unknown",
    }
    return LoadedVolumes(
        mask_image=canonical,
        mask_data=data,
        scan_data=scan_data,
        affine_mm=affine_mm,
        slice_r=slice_r,
        pixel_area_mm2=pixel_area_mm2,
        slice_thickness_mm=slice_thickness_mm,
        voxel_mm3=voxel_mm3,
        voxel_footprint_mm=voxel_footprint_mm,
        geometry=geometry,
        counts=counts,
    )


def _slice_long_and_short_mm(
    pts_ij: NDArray[np.float64], slice_r: NDArray[np.float64],
) -> tuple[float, float]:
    """Return (longest_mm, perpendicular_short_mm) on one axial slice."""
    count = pts_ij.shape[0]
    if count < 2:
        return 0.0, 0.0
    pts_2d = pts_ij @ slice_r.T
    diffs = pts_2d[:, None, :] - pts_2d[None, :, :]
    d2 = np.sum(diffs * diffs, axis=-1)
    flat_idx = int(np.argmax(d2))
    p, q = divmod(flat_idx, count)
    max_d2 = float(d2[p, q])
    if max_d2 <= 0.0:
        return 0.0, 0.0
    long_mm = math.sqrt(max_d2)
    u_hat = (pts_2d[q] - pts_2d[p]) / long_mm
    v_hat = np.array([-u_hat[1], u_hat[0]], dtype=np.float64)
    proj = pts_2d @ v_hat
    short_mm = float(proj.max() - proj.min())
    return long_mm, short_mm


def _max_pairwise_distance(pts_3d: NDArray[np.float64], spatial: SpatialModule | None) -> float:
    """Return the exact maximum 3D Euclidean distance between points using convex hull pruning."""
    if pts_3d.shape[0] < 2:
        return 0.0
    hull_pts = pts_3d
    if spatial is not None and pts_3d.shape[0] >= 4:
        try:
            hull_pts = pts_3d[spatial.ConvexHull(pts_3d).vertices]
        except spatial.QhullError:
            # Coplanar or collinear point sets cannot form a 3D hull; project onto
            # the 2D subspace spanned by the two largest principal axes.
            centered = pts_3d - pts_3d[0]
            eigvals, eigvecs = np.linalg.eigh(centered.T @ centered)
            if float(eigvals[1]) > 1e-12:
                pts_2d = centered @ eigvecs[:, 1:]
                with suppress(spatial.QhullError):
                    hull_pts = pts_3d[spatial.ConvexHull(pts_2d).vertices]
            elif float(eigvals[2]) > 1e-12:
                proj = centered @ eigvecs[:, 2]
                return float(proj.max() - proj.min())
            else:
                return 0.0
    # Center near the origin before expanding squared norms to preserve float64 precision.
    centered = hull_pts - hull_pts[0]
    norms = np.sum(centered * centered, axis=1)
    best_d2 = 0.0
    for start in range(0, centered.shape[0], _PAIRWISE_BLOCK):
        chunk = centered[start : start + _PAIRWISE_BLOCK]
        chunk_norms = norms[start : start + _PAIRWISE_BLOCK]
        d2 = chunk_norms[:, None] + norms[None, :] - 2.0 * (chunk @ centered.T)
        block_max = float(np.max(d2))
        if block_max > best_d2:
            best_d2 = block_max
    return math.sqrt(max(0.0, best_d2))


def _intensity_stats(
    scan_crop: NDArray[np.generic] | None, roi: NDArray[np.bool_],
) -> IntensityMetrics | None:
    if scan_crop is None:
        return None
    finite = finite_samples(scan_crop[roi])
    if not finite.size:
        return None
    stats = intensity_stats(finite)
    return {
        "mean": round(stats["mean"], 4),
        "median": round(stats["median"], 4),
        "std": round(stats["std"], 4),
        "iqr": round(stats["iqr"], 4),
        "p5": round(stats["p5"], 4),
        "p95": round(stats["p95"], 4),
        "min": round(float(finite.min()), 4),
        "max": round(float(finite.max()), 4),
    }


def measure_binary_roi(
    roi: NDArray[np.bool_],
    box: tuple[slice, slice, slice],
    loaded: LoadedVolumes,
    *,
    voxels: int | None = None,
    spatial: SpatialModule | None = None,
) -> ComponentMeasurement:
    """Measure one non-empty 3D binary ROI inside its tight canonical RAS bounding box."""
    sz = box[2]
    count = int(np.count_nonzero(roi)) if voxels is None else voxels
    if count <= 0:
        raise ValueError("ROI must contain at least one foreground voxel")

    z_counts = roi.sum(axis=(0, 1), dtype=np.int64)
    occupied_z = np.flatnonzero(z_counts)
    max_area_local_z = int(occupied_z[int(np.argmax(z_counts[occupied_z]))])
    max_area_slice = sz.start + max_area_local_z
    max_area_cm2 = float(z_counts[max_area_local_z]) * loaded.pixel_area_mm2 / 100.0

    best_long = -1.0
    best_short = 0.0
    best_slice = sz.start + int(occupied_z[0])
    abc2_a = 0.0
    abc2_b = 0.0

    # Union of per-slice 2D convex hull vertices contains every 3D convex hull vertex.
    hull_chunks: list[NDArray[np.float64]] = []
    for k_raw in occupied_z.tolist():
        k = int(k_raw)
        pts_ij = slice_hull_ij(roi[:, :, k], spatial)
        if pts_ij.size == 0:
            continue
        long_mm, short_mm = _slice_long_and_short_mm(pts_ij, loaded.slice_r)
        if long_mm > best_long or (long_mm == best_long and short_mm > best_short):
            best_long = long_mm
            best_short = short_mm
            best_slice = sz.start + k
        if k == max_area_local_z:
            abc2_a = long_mm
            abc2_b = short_mm
        ks = np.full((pts_ij.shape[0], 1), float(k), dtype=np.float64)
        hull_chunks.append(np.hstack((pts_ij, ks)))

    if best_long < 0.0:
        best_long = 0.0

    all_local_ijk = (
        np.vstack(hull_chunks) if hull_chunks else np.zeros((1, 3), dtype=np.float64)
    )
    linear = loaded.affine_mm[:3, :3]
    pts_3d = all_local_ijk @ linear.T
    max_3d_mm = _max_pairwise_distance(pts_3d, spatial)

    # Physical extents along canonical RAS axes include the projected voxel footprint.
    ras_span = pts_3d.max(axis=0) - pts_3d.min(axis=0)
    extents = ras_span + loaded.voxel_footprint_mm
    extent_rl = float(extents[0])
    extent_ap = float(extents[1])
    extent_si = float(extents[2])

    volume_mm3 = count * loaded.voxel_mm3
    volume_ml = volume_mm3 / 1000.0
    equiv_diam = 2.0 * (3.0 * volume_mm3 / (4.0 * math.pi)) ** (1.0 / 3.0)

    centroid_ijk = np.array(roi_centroid_ijk(roi, box, count), dtype=np.float64)
    centroid_ras = linear @ centroid_ijk + loaded.affine_mm[:3, 3]

    # Kothari et al., Stroke 1996;27:1304: slices with at least 75% of the largest slice area
    # count 1, those with 25-75% count 0.5 and smaller slices count 0. Perpendicular slice
    # thickness avoids inflating C with in-plane width on oblique scans.
    area_ratio = z_counts[occupied_z] / float(z_counts[max_area_local_z])
    slice_weights = np.where(area_ratio >= 0.75, 1.0, np.where(area_ratio >= 0.25, 0.5, 0.0))
    abc2_c_mm = float(slice_weights.sum()) * loaded.slice_thickness_mm
    abc2_volume_ml = (abc2_a * abc2_b * abc2_c_mm) / 2000.0
    scan_crop = None if loaded.scan_data is None else loaded.scan_data[box]
    intensity = _intensity_stats(scan_crop, roi)

    return {
        "component_id": 1,
        "voxels": count,
        "volume_mm3": round(volume_mm3, 3),
        "volume_ml": round(volume_ml, 3),
        "equivalent_diameter_mm": round(equiv_diam, 3),
        "extent_rl_mm": round(extent_rl, 3),
        "extent_ap_mm": round(extent_ap, 3),
        "extent_si_mm": round(extent_si, 3),
        "axial_longest_diameter_mm": round(best_long, 3),
        "axial_short_diameter_mm": round(best_short, 3),
        "axial_longest_slice": best_slice,
        "max_axial_area_cm2": round(max_area_cm2, 3),
        "max_axial_area_slice": max_area_slice,
        "max_3d_diameter_mm": round(max_3d_mm, 3),
        "centroid_ras_mm": [round(float(v), 3) for v in centroid_ras],
        "abc2": {
            "slice_index": max_area_slice,
            "a_mm": round(abc2_a, 3),
            "b_mm": round(abc2_b, 3),
            "c_mm": round(abc2_c_mm, 3),
            "volume_ml": round(abc2_volume_ml, 3),
        },
        "intensity": intensity,
    }


def measure_label_union(
    loaded: LoadedVolumes,
    values: set[int],
    *,
    per_component: bool = False,
) -> tuple[ComponentMeasurement, int, float, list[ComponentMeasurement] | None] | None:
    """Measure the union of one or more integer mask labels, plus 26-connected components."""
    if not values:
        return None
    if len(values) == 1:
        only = next(iter(values))
        mask_bool = loaded.mask_data == only
    else:
        mask_bool = np.isin(loaded.mask_data, list(values))
    raw_box = binary_mask_slices(mask_bool)
    if raw_box is None or len(raw_box) != 3:
        return None
    box = (raw_box[0], raw_box[1], raw_box[2])
    roi = mask_bool[box]
    return _measure_roi_with_components(
        roi, box, loaded, per_component=per_component,
    )


def _measure_roi_with_components(
    roi: NDArray[np.bool_],
    box: tuple[slice, slice, slice],
    loaded: LoadedVolumes,
    *,
    voxels: int | None = None,
    per_component: bool = False,
    ndimage: Ndimage | None = None,
    spatial: SpatialModule | None = None,
) -> tuple[ComponentMeasurement, int, float, list[ComponentMeasurement] | None]:
    nd = ndimage_module() if ndimage is None else ndimage
    sp = spatial_module() if spatial is None else spatial
    whole = measure_binary_roi(roi, box, loaded, voxels=voxels, spatial=sp)
    structure = np.ones((3, 3, 3), dtype=np.bool_)
    labeled, num_components = nd.label(roi, structure=structure)
    voxel_ml = loaded.voxel_mm3 / 1000.0
    if num_components <= 1:
        largest_ml = whole["volume_ml"]
        details = [whole.copy()] if per_component else None
        return whole, int(num_components), largest_ml, details

    comp_counts = np.bincount(labeled.ravel())[1:]
    largest_ml = round(int(comp_counts.max()) * voxel_ml, 3)
    comp_details: list[ComponentMeasurement] | None = None
    if per_component:
        order = np.argsort(-comp_counts)
        comp_boxes = nd.find_objects(labeled, max_label=int(num_components))
        comp_details = []
        sx, sy, sz = box
        for rank, comp_idx_raw in enumerate(order.tolist(), start=1):
            comp_label = int(comp_idx_raw) + 1
            sub_box = comp_boxes[comp_label - 1]
            if sub_box is None or len(sub_box) != 3:
                continue
            sub_roi = labeled[sub_box] == comp_label
            global_box = (
                slice(sx.start + sub_box[0].start, sx.start + sub_box[0].stop),
                slice(sy.start + sub_box[1].start, sy.start + sub_box[1].stop),
                slice(sz.start + sub_box[2].start, sz.start + sub_box[2].stop),
            )
            measured = measure_binary_roi(
                sub_roi, global_box, loaded, voxels=int(comp_counts[comp_label - 1]), spatial=sp,
            )
            measured["component_id"] = rank
            comp_details.append(measured)
    return whole, int(num_components), largest_ml, comp_details


def measure_structures(
    loaded: LoadedVolumes,
    *,
    label_names: Mapping[int, str] | None = None,
    per_component: bool = False,
) -> list[StructureMeasurement]:
    """Measure every non-zero integer label in ``loaded`` in ascending label order."""
    foreground = [(value, count) for value, count in loaded.counts if value != 0]
    if not foreground:
        return []
    nd = ndimage_module()
    sp = spatial_module()
    names = label_names or {}

    boxes = label_boxes(loaded.mask_data, [value for value, _ in foreground])
    results: list[StructureMeasurement] = []
    for value, count in foreground:
        box = boxes.get(value)
        if box is None:
            continue
        roi = loaded.mask_data[box] == value
        whole, n_comp, largest_ml, comp_details = _measure_roi_with_components(
            roi, box, loaded, voxels=count, per_component=per_component, ndimage=nd, spatial=sp,
        )
        # Keep the component summary between geometry and ABC/2 in the JSON report.
        geometry = {key: val for key, val in whole.items() if key in _RoiGeometry.__required_keys__}
        results.append({
            "label": value,
            "name": names.get(value),
            **cast(_RoiGeometry, geometry),
            "components": n_comp,
            "largest_component_ml": largest_ml,
            "abc2": whole["abc2"],
            "intensity": whole["intensity"],
            "component_details": comp_details,
        })
    return results


def split_right_left_ml(
    loaded: LoadedVolumes,
    target_labels: set[int],
    reference_labels: set[int],
    *,
    reference_name: str,
    whole_components: bool = False,
) -> tuple[float, float, str]:
    """Split ``target_labels`` volume into patient right/left (mL) in RAS world X.

    By default, each voxel is split against the midpoint of the ``reference_labels``
    X span when that span straddles the image center (reported as ``reference_name``),
    or the image center otherwise (``image_center``). With ``whole_components=True``,
    the midline is the center of the X gap between the two largest 26-connected
    reference components when their X ranges do not overlap (or ``image_center``
    otherwise), and each 26-connected target component goes to the side of its centroid.
    """
    voxel_ml = loaded.voxel_mm3 / 1000.0
    row_x = loaded.affine_mm[0, :3]
    offset_x = float(loaded.affine_mm[0, 3])

    def _ras_x(mask_bool: NDArray[np.bool_]) -> Iterator[NDArray[np.float64]]:
        """Yield the RAS X of the foreground voxels on each occupied slice."""
        box = binary_mask_slices(mask_bool)
        if box is None or len(box) != 3:
            return
        sx, sy, sz = box
        sub = mask_bool[box]
        for k in range(sub.shape[2]):
            ii, jj = np.nonzero(sub[:, :, k])
            if ii.size:
                yield (
                    (ii.astype(np.float64) + sx.start) * row_x[0]
                    + (jj.astype(np.float64) + sy.start) * row_x[1]
                    + float(sz.start + k) * row_x[2]
                    + offset_x
                )

    def _component_x(mask_bool: NDArray[np.bool_]) -> NDArray[np.float64]:
        """Return voxel count and RAS X sum, minimum and maximum per 26-connected component."""
        box = binary_mask_slices(mask_bool)
        if box is None or len(box) != 3:
            return np.empty((4, 0), dtype=np.float64)
        labeled, count = ndimage_module().label(
            mask_bool[box], structure=np.ones((3, 3, 3), dtype=np.bool_),
        )
        rows = np.zeros((4, count + 1), dtype=np.float64)
        rows[2], rows[3] = math.inf, -math.inf
        planes = (labeled[:, :, k] for k in range(labeled.shape[2]))
        # Both iterate the occupied slices in order and each slice's voxels in C order.
        occupied = (plane[plane > 0] for plane in planes if plane.any())
        for xs, ids in zip(_ras_x(mask_bool), occupied, strict=True):
            rows[0] += np.bincount(ids, minlength=count + 1)
            rows[1] += np.bincount(ids, weights=xs, minlength=count + 1)
            np.minimum.at(rows[2], ids, xs)
            np.maximum.at(rows[3], ids, xs)
        return rows[:, 1:]

    midline_source = "image_center"
    image_center_x = float(
        row_x @ ((np.asarray(loaded.mask_data.shape, dtype=np.float64) - 1.0) / 2.0) + offset_x
    )
    midline_x = image_center_x
    if reference_labels:
        ref_mask = np.isin(loaded.mask_data, list(reference_labels))
        if whole_components:
            components = _component_x(ref_mask)
            largest = np.argsort(-components[0], kind="stable")[:2]
            if largest.size == 2:
                _, _, starts, ends = components[:, largest]
                # Positive only when the two X ranges are disjoint.
                if starts.max() > ends.min():
                    midline_x = 0.5 * float(starts.max() + ends.min())
                    midline_source = reference_name
        else:
            low, high = math.inf, -math.inf
            for xs in _ras_x(ref_mask):
                low, high = min(low, float(xs.min())), max(high, float(xs.max()))
            # Require bilateral coverage straddling the scan center so a single lung
            # (pneumonectomy, collapse) does not place the midline inside that organ.
            if low < image_center_x < high:
                midline_x = 0.5 * (low + high)
                midline_source = reference_name

    right_voxels = total_voxels = 0
    if target_labels and whole_components:
        voxels, x_sum, _, _ = _component_x(np.isin(loaded.mask_data, list(target_labels)))
        total_voxels = int(voxels.sum())
        # A component is right when its centroid X, sum(x) / n, lies at or past the midline.
        right_voxels = int(voxels[x_sum >= midline_x * voxels].sum())
    elif target_labels:
        for xs in _ras_x(np.isin(loaded.mask_data, list(target_labels))):
            total_voxels += int(xs.size)
            right_voxels += int(np.count_nonzero(xs >= midline_x))
    left_voxels = total_voxels - right_voxels
    return round(right_voxels * voxel_ml, 3), round(left_voxels * voxel_ml, 3), midline_source
