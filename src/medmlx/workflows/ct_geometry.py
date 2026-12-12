"""Map detector RAS boxes to MedSAM2 prompts and masks back to the source grid.

NiBabel owns reorientation and resampling. Orthogonal inputs are only permuted
and flipped; oblique/sheared inputs use linear HU interpolation onto an
orthogonal RAS grid at the canonical input voxel sizes. Label restoration uses
inverse orientation or nearest neighbors. No coordinates come from the model.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import prod
from pathlib import Path

import nibabel as nib
import numpy as np
from medmlx_core.geometry import same_grid
from medmlx_core.volumes import save_nifti
from mlx_reason_ct.nifti import load_ct
from nibabel.affines import apply_affine, voxel_sizes
from nibabel.orientations import apply_orientation, io_orientation, ornt_transform
from nibabel.processing import resample_from_to, resample_to_output
from nibabel.spaces import vox2out_vox
from numpy.typing import NDArray

from medmlx.workflows.ct_contracts import RESOURCE_LIMITS, Candidate, Detections, Measurement


@dataclass(frozen=True)
class Scan:
    """Original storage grid, physical mm grid, and the CT shared by all tools."""

    source: Path
    original: nib.Nifti1Image
    original_affine_mm: NDArray[np.float64]
    working: nib.Nifti1Image
    working_path: Path
    resampled: bool
    assumed_mm: bool


def read_nifti(path: Path) -> nib.Nifti1Image:
    """Require a NIfTI image with an explicit affine rather than an arbitrary image type."""
    image = nib.load(path)
    if not isinstance(image, nib.Nifti1Image | nib.Nifti2Image) or image.affine is None:
        raise ValueError(f"Expected a NIfTI image with a spatial affine: {path}")
    return image


def _affine_mm(image: nib.Nifti1Image, assume_mm: bool) -> NDArray[np.float64]:
    """Return header geometry in millimetres without decoding the voxel payload."""
    assert image.affine is not None
    units = image.header.get_xyzt_units()[0]
    if units == "unknown":
        if not assume_mm:
            raise ValueError("CT spatial units are unknown; confirm mm with assume_mm=True")
        scale = 1.0
    else:
        scales = {"meter": 1000.0, "mm": 1.0, "micron": 0.001}
        try:
            scale = scales[units]
        except KeyError as error:
            raise ValueError(f"Unsupported CT spatial units: {units}") from error
    affine = np.asarray(image.affine, dtype=np.float64).copy()
    affine[:3] *= scale
    return affine


def _physical_extent(shape: tuple[int, int, int], affine: NDArray[np.float64]) -> float:
    corners = np.asarray(
        list(product(*((0, size - 1) for size in shape))),
        dtype=np.float64,
    )
    world = apply_affine(affine, corners)
    return float(np.max(np.ptp(world, axis=0)))


def _validate_source_header(
    image: nib.Nifti1Image, *, assume_mm: bool,
) -> tuple[tuple[int, int, int], NDArray[np.float64]]:
    """Bound source geometry and its largest possible decoded representation."""
    if len(image.shape) != 3:
        raise ValueError("A chest CT must be a scalar 3D image")
    shape = (int(image.shape[0]), int(image.shape[1]), int(image.shape[2]))
    if any(size < 2 for size in shape):
        raise ValueError("A chest CT must have at least two voxels on each spatial axis")
    if any(size > RESOURCE_LIMITS.axis_voxels for size in shape):
        raise ValueError("CT axis exceeds the workflow voxel limit")
    voxels = prod(shape)
    if voxels > RESOURCE_LIMITS.source_voxels:
        raise ValueError("CT voxel count exceeds the workflow limit")
    dtype = np.dtype(image.get_data_dtype())
    if dtype.kind not in "iuf":
        raise ValueError("A chest CT must use a real numeric voxel type")
    decoded_bytes = voxels * max(dtype.itemsize, np.dtype(np.float32).itemsize)
    if decoded_bytes > RESOURCE_LIMITS.decoded_bytes:
        raise ValueError("CT decoded data exceeds the workflow byte limit")
    affine = _affine_mm(image, assume_mm)
    if not np.isfinite(affine).all() or np.linalg.det(affine[:3, :3]) == 0:
        raise ValueError("CT spatial affine must be finite and invertible")
    if _physical_extent(shape, affine) > RESOURCE_LIMITS.physical_extent_mm:
        raise ValueError("CT physical extent exceeds the workflow millimetre limit")
    return shape, affine


def _validate_target_grid(canonical: nib.Nifti1Image, resampled: bool) -> tuple[int, int, int]:
    """Calculate and bound the exact grid before SciPy allocates a resampled volume."""
    assert canonical.affine is not None
    if resampled:
        target, _ = vox2out_vox(
            (canonical.shape, canonical.affine),
            voxel_sizes(canonical.affine),
        )
        shape = (int(target[0]), int(target[1]), int(target[2]))
    else:
        shape = (
            int(canonical.shape[0]),
            int(canonical.shape[1]),
            int(canonical.shape[2]),
        )
    if any(size > RESOURCE_LIMITS.axis_voxels for size in shape):
        raise ValueError("CT target grid axis exceeds the workflow voxel limit")
    voxels = prod(shape)
    if voxels > RESOURCE_LIMITS.target_grid_voxels:
        raise ValueError("CT target grid voxel count exceeds the workflow limit")
    if voxels * np.dtype(np.float32).itemsize > RESOURCE_LIMITS.target_grid_bytes:
        raise ValueError("CT target grid exceeds the workflow byte limit")
    source_voxels = prod(int(size) for size in canonical.shape)
    if voxels > source_voxels * RESOURCE_LIMITS.resampling_amplification:
        raise ValueError("CT target grid exceeds the resampling amplification limit")
    return shape


def prepare_scan(source: Path, output: Path, *, assume_mm: bool = False) -> Scan:
    """Validate HU CT geometry and save one orthogonal RAS/mm tool input.

    Unknown spatial units require the caller's explicit ``assume_mm``. The
    Reason-CT loader enforces coded, consistent qform/sform, invertibility and
    finite scalar 3D voxels. HU calibration remains an input contract.
    """
    if source.stat().st_size > RESOURCE_LIMITS.source_file_bytes:
        raise ValueError("CT file size exceeds the workflow byte limit")
    original = read_nifti(source)
    source_shape, header_affine_mm = _validate_source_header(original, assume_mm=assume_mm)
    units = original.header.get_xyzt_units()[0]
    values, affine = load_ct(source)
    if tuple(values.shape) != source_shape or values.nbytes > RESOURCE_LIMITS.decoded_bytes:
        raise ValueError("CT decoded data differs from its bounded header geometry")
    if _physical_extent(source_shape, affine) > RESOURCE_LIMITS.physical_extent_mm:
        raise ValueError("CT decoded physical extent exceeds the workflow millimetre limit")
    if not np.allclose(affine, header_affine_mm, atol=1e-5, rtol=0):
        raise ValueError("CT decoded affine differs from its bounded header geometry")
    original_mm = nib.Nifti1Image(values, affine)
    original_mm.header.set_xyzt_units("mm")
    canonical = nib.as_closest_canonical(original_mm)
    assert canonical.affine is not None
    diagonal = np.diag(np.diag(canonical.affine[:3, :3]))
    resampled = not np.allclose(canonical.affine[:3, :3], diagonal, atol=1e-6, rtol=0)
    target_shape = _validate_target_grid(canonical, resampled)
    working = (
        resample_to_output(canonical, voxel_sizes(canonical.affine), order=1, cval=-1024)
        if resampled
        else canonical
    )
    if tuple(working.shape) != target_shape:
        raise ValueError("CT resampling produced an unexpected target grid")
    working.header.set_xyzt_units("mm")
    save_nifti(working, output)
    # Use the serialized transform for prompts, matching the models' own loader.
    working = read_nifti(output)
    return Scan(source, original, affine, working, output, resampled, units == "unknown")


def ground_candidates(
    scan: Scan,
    detections_path: Path,
    *,
    threshold: float,
    limit: int,
    padding_mm: float,
) -> tuple[list[Candidate], int]:
    """Convert finite RAS centre/size boxes into native-pixel slice prompts.

    All eight corners are transformed, then clipped to voxel-center bounds.
    Boxes wholly outside the image are excluded and counted. IDs retain the
    original detection row, independent of thresholding and score sorting.
    Padding expands the propagation interval only, by physical millimetres.
    """
    with detections_path.open("rb") as stream:
        payload = stream.read(RESOURCE_LIMITS.detector_document_bytes + 1)
    if len(payload) > RESOURCE_LIMITS.detector_document_bytes:
        raise ValueError("Detector document exceeds the workflow byte limit")
    document = Detections.model_validate_json(payload)
    if document.classes != {"0": "nodule"}:
        raise ValueError("Detector class 0 must mean nodule")
    assert scan.working.affine is not None
    inverse = np.asarray(np.linalg.inv(scan.working.affine), dtype=np.float64)
    upper = np.asarray(scan.working.shape, dtype=np.float64) - 1
    spacing = voxel_sizes(scan.working.affine)
    candidates: list[Candidate] = []
    outside = 0
    for index, row in sorted(enumerate(document.detections), key=lambda item: -item[1].score):
        if Path(row.source_image).resolve() != scan.working_path.resolve():
            raise ValueError("Detector output belongs to a different source CT")
        box = np.asarray(row.box, dtype=np.float64)
        if np.any(box[3:] <= 0):
            raise ValueError("Detector box sizes must be positive millimetres")
        if row.score < threshold:
            continue
        corners = np.asarray(
            list(product(*zip(box[:3] - box[3:] / 2, box[:3] + box[3:] / 2, strict=True)))
        )
        voxels = apply_affine(inverse, corners)
        low, high = voxels.min(axis=0), voxels.max(axis=0)
        if np.any(high < 0) or np.any(low > upper):
            outside += 1
            continue
        clipped = bool(np.any(low < 0) or np.any(high > upper))
        low, high = np.maximum(low, 0), np.minimum(high, upper)
        if np.any(high[:2] <= low[:2]):
            outside += 1
            continue
        seed = int(np.rint((low[2] + high[2]) / 2))
        start = max(0, int(np.floor(low[2] - padding_mm / spacing[2])))
        end = min(int(upper[2]), int(np.ceil(high[2] + padding_mm / spacing[2])))
        if end - start + 1 > RESOURCE_LIMITS.candidate_slices:
            raise ValueError("Detector candidate exceeds the propagation slice limit")
        candidates.append(
            Candidate(
                candidate_id=f"candidate-{index + 1:03d}",
                detection_index=index,
                score=row.score,
                box_ras_mm=row.box,
                box_xyxy=[float(low[0]), float(low[1]), float(high[0]), float(high[1])],
                frame_idx=seed,
                slice_range=[start, end],
                clipped_to_image=clipped,
            )
        )
    return candidates[:limit], outside


def restore_mask(scan: Scan, candidate: Candidate, mask_path: Path, output: Path) -> Measurement:
    """Check a MedSAM2 binary mask and restore it to the exact source storage grid.

    Reject wrong grids, nonbinary/empty masks, propagation outside the requested
    slices, or a seed mask missing its detector prompt. Orthogonal grids use
    exact inverse permutation/flips: resampling them can lose boundary voxels
    to serialized-affine rounding, particularly after unit conversion. Oblique
    grids require nearest-neighbor restoration. Measurements use source voxels
    and the determinant of the mm affine, including anisotropy/shear.
    """
    mask = read_nifti(mask_path)
    assert mask.affine is not None and scan.working.affine is not None
    if mask.header.get_xyzt_units()[0] != "mm":
        raise ValueError("MedSAM2 mask must retain its CT input's millimetre units")
    if not same_grid(
        mask.shape, mask.affine, scan.working.shape, scan.working.affine, atol_mm=1e-5,
    ):
        raise ValueError("MedSAM2 mask grid differs from its CT input")
    values = np.asarray(mask.dataobj)
    if values.dtype.kind in "bui":
        binary = values.max() == 1 and (values.dtype.kind != "i" or values.min() >= 0)
    else:
        # Check decoded values before narrowing: probabilities just below 1 can round to 1.
        binary = values.dtype.kind == "f" and np.any(values) and np.array_equal(values, values != 0)
    if not binary:
        raise ValueError("MedSAM2 must return a nonempty binary mask")
    start, end = candidate.slice_range
    if np.any(values[:, :, :start]) or np.any(values[:, :, end + 1 :]):
        raise ValueError("MedSAM2 mask extends outside its requested propagation range")
    x0, y0, x1, y1 = candidate.box_xyxy
    seed = values[
        int(np.floor(x0)) : int(np.ceil(x1)) + 1,
        int(np.floor(y0)) : int(np.ceil(y1)) + 1,
        candidate.frame_idx,
    ]
    if not np.any(seed):
        raise ValueError("MedSAM2 seed mask does not overlap the detector prompt")
    if scan.resampled:
        # Nearest neighbors select the original decoded label. Casting before sampling
        # avoids decoding the compressed mask again and bounds the resampled output.
        source = type(mask)(np.asarray(values, dtype=np.uint8), mask.affine, mask.header)
        native = resample_from_to(source, (scan.original.shape, scan.original_affine_mm), order=0)
        labels = np.asarray(native.dataobj, dtype=np.uint8)
    else:
        orientation = ornt_transform(
            io_orientation(scan.working.affine),
            io_orientation(scan.original_affine_mm),
        )
        labels = np.asarray(apply_orientation(values, orientation), dtype=np.uint8)
    counts_z = labels.sum(axis=(0, 1), dtype=np.int64)
    voxel_count = int(counts_z.sum())
    if not voxel_count:
        raise ValueError("The segmentation disappears on the source grid")
    # Marginal counts give exact voxel-coordinate sums without a row per foreground voxel.
    occupied = np.flatnonzero(counts_z)
    xy = labels[:, :, occupied[0] : occupied[-1] + 1].sum(axis=2, dtype=np.int64)
    marginals: tuple[NDArray[np.int64], ...] = (xy.sum(axis=1), xy.sum(axis=0), counts_z)
    moments = [counts @ np.arange(counts.size, dtype=np.int64) for counts in marginals]
    voxel_volume = abs(float(np.linalg.det(scan.original_affine_mm[:3, :3])))
    volume = voxel_count * voxel_volume
    centroid = apply_affine(scan.original_affine_mm, np.asarray(moments) / voxel_count)
    header = scan.original.header.copy()
    header.set_data_dtype(np.uint8)
    restored = type(scan.original)(labels, scan.original.affine, header)
    save_nifti(restored, output)
    return Measurement(
        candidate_id=candidate.candidate_id,
        voxel_count=voxel_count,
        volume_mm3=volume,
        equivalent_sphere_diameter_mm=float(np.cbrt(6 * volume / np.pi)),
        centroid_ras_mm=[float(value) for value in centroid],
        mask_path=str(output.resolve()),
    )


def display_plane[T: np.generic](values: NDArray[T], axis: int, index: int) -> NDArray[T]:
    """Use one radiological display transform for both CT and mask.

    RAS arrays display R at left in axial/coronal views, A at left in sagittal
    views, and A/S at the top respectively. Pixel aspect is handled by the viewer.
    """
    # Basic indexing keeps this a view even for Fortran-ordered NIfTI data.
    return np.moveaxis(values, axis, 0)[index].T[::-1, ::-1]
