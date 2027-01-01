"""Convert DICOM inputs and summarize or preview NIfTI volumes and PNG masks.

These helpers let an agent go from a DICOM folder to a model input, and from a
model's output mask to label volumes and a picture. Summaries and previews need
nibabel and Pillow, and DICOM conversion uses SimpleITK and pydicom.
Install ``medmlx[all]`` for all helpers or ``medmlx[dicom]`` for conversion.

Nothing here interprets findings. Volumes are voxel counts times the affine's
voxel volume, and previews are display renderings of one slice.

Decoded volumes, DICOM series and converted outputs are admitted against the
shared memory budget (``medmlx_core.budget``): half of this machine's memory
unless ``MEDMLX_MAX_VOLUME_BYTES`` says otherwise. Sizes are checked from headers
before anything is decoded. Preview PNGs are capped at 16 MiB.
"""

from __future__ import annotations

import gzip
import io
import json
import math
import os
import stat
import struct
import textwrap
import zlib
from collections import Counter
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict, cast, runtime_checkable

from medmlx_core.budget import (
    check_budget,
    physical_memory_bytes,
    volume_budget_bytes,
)
from medmlx_core.files import publish_new
from medmlx_core.outputs import Artifact

from medmlx.payloads import (
    ConvertedSeries,
    DicomHeader,
    DicomSeries,
    OutputNamesFrom,
    OutputSummary,
    QCGeometry,
    QCMetrics,
)
from medmlx.pet import (
    PetUnits,
    SuvScale,
    nifti_label,
    require_plausible_suv,
    require_suv_pixels,
    stored_units,
    suv_scale,
)

type PreviewAxis = Literal["axial", "coronal", "sagittal", "orthoview"]
type PreviewWindow = str | tuple[float, float] | list[float]

if TYPE_CHECKING:
    import nibabel
    import numpy as np
    import SimpleITK
    from numpy.typing import NDArray
    from PIL import Image
    from pydicom.dataset import Dataset

    # Displayed intensities with the mask labels over them, when the output is a mask.
    type _Plane = tuple[NDArray[np.float64], NDArray[np.generic] | None]


class PreviewOptions(TypedDict, total=False):
    """Display controls forwarded unchanged to the preview renderer."""

    frame: int
    focus_label: int | None
    axis: PreviewAxis
    slice_index: int | None
    montage: int | None
    window: PreviewWindow | None
    grid_overlay: bool


class _SitkArrayImage(Protocol):
    def GetDimension(self) -> int: ...
    def GetNumberOfComponentsPerPixel(self) -> int: ...
    def GetOrigin(self) -> tuple[float, ...]: ...
    def GetSpacing(self) -> tuple[float, ...]: ...
    def GetDirection(self) -> tuple[float, ...]: ...
    def __getitem__(self, key: tuple[slice | int, ...], /) -> SimpleITK.Image: ...


class _SitkArrayModule(Protocol):
    def GetArrayViewFromImage(self, image: SimpleITK.Image) -> NDArray[np.generic]: ...


@runtime_checkable
class _ScaledProxy(Protocol):
    slope: float
    inter: float

    def get_unscaled(self) -> NDArray[np.generic]: ...


class _Nifti4DHeader(Protocol):
    def set_zooms(self, zooms: Sequence[float]) -> None: ...


class _ConvexHullResult(Protocol):
    vertices: NDArray[np.int32]


class SpatialModule(Protocol):
    """The part of ``scipy.spatial`` used to prune diameter candidates."""

    QhullError: type[Exception]
    def ConvexHull(self, points: NDArray[np.float64]) -> _ConvexHullResult: ...


_UNCONFIRMED_SUV = "unconfirmed SUV"
# Largest difference in pixel spacing (mm) or direction cosines between slices of one stack.
_PLANE_ATOL = 1e-5
_DECODE_TAGS = [
    "Modality", "SeriesInstanceUID", "PhotometricInterpretation",
    "Rows", "Columns", "NumberOfFrames", "SamplesPerPixel", "BitsAllocated", "BitsStored",
    "PixelRepresentation", "PixelSpacing", "ImageOrientationPatient",
    "ImagePositionPatient", "PerFrameFunctionalGroupsSequence", "SharedFunctionalGroupsSequence",
    "RescaleSlope",
    "RescaleIntercept", "SpacingBetweenSlices", "SliceThickness",
]

# Integer masks with more distinct values than this are treated as images.
# The full uint16 domain includes background. Bound the sparse counter for
# wider IDs without indexing by an arbitrary external label value.
MAX_LABELS = 1 << 16
_AUTO_LABEL_VALUES = 512
MASK_KINDS = frozenset({"binary_mask", "label_map"})
# Bound temporary arrays used to classify and count labels on strided volumes.
_SUMMARY_BLOCK_VOXELS = 262_144
_PREVIEW_SIZE = 512
_CT_WINDOW = (-160.0, 240.0)
_WINDOW_PRESETS: dict[str, tuple[float, float]] = {
    "soft_tissue": (-160.0, 240.0),
    "lung": (-1350.0, 150.0),
    "bone": (-450.0, 1050.0),
    "brain": (0.0, 80.0),
    "liver": (-35.0, 115.0),
}
_AXIS_INDEX: dict[str, int] = {"sagittal": 0, "coronal": 1, "axial": 2}
_AXIS_LETTER: tuple[str, str, str] = ("x", "y", "z")
_GRID_STEPS_MM: tuple[int, ...] = (1, 2, 5, 10, 20, 25, 50, 100)
_MIB = 1024 * 1024
# Header sanity, not memory: the NIfTI-1 dimension field, as
# ``medmlx_core.volumes.MAX_NIFTI_AXIS``. Sizes go through the memory budget.
MAX_SPATIAL_AXIS = 32_767
_MAX_NIFTI_AXES = 7
_MAX_LEGEND_CHARACTERS = 32_768
_MAX_LEGEND_LINES = 512
MAX_PREVIEW_BYTES = 16 * _MIB
# Distinct, muted colors that read on a gray scan; label n uses entry n % len.
PALETTE = (
    (230, 97, 92), (93, 165, 218), (250, 164, 58), (96, 189, 104), (241, 124, 176),
    (178, 145, 47), (178, 118, 178), (222, 207, 63), (77, 201, 201), (241, 88, 84),
    (140, 140, 220), (160, 200, 120),
)
_MISSING = "{name} is required; install medmlx[{extra}]"
# DICOM objects that are not images: segmentations, structure sets, reports, plans.
_NOT_IMAGES = frozenset(
    {"SEG", "RTSTRUCT", "RTPLAN", "RTDOSE", "RTRECORD", "SR", "PR", "KO", "REG"},
)


OUTPUT_TIMEOUT_VARIABLE = "MEDMLX_OUTPUT_TIMEOUT_SECONDS"
# Converting or exporting a whole-body series takes minutes, not seconds.
_DEFAULT_OUTPUT_TIMEOUT_SECONDS = 600


def output_timeout_seconds() -> int:
    """Wall and CPU seconds one output request may take.

    ``MEDMLX_OUTPUT_TIMEOUT_SECONDS`` overrides the 600-second default.
    """
    raw = os.environ.get(OUTPUT_TIMEOUT_VARIABLE, "").strip()
    if not raw:
        return _DEFAULT_OUTPUT_TIMEOUT_SECONDS
    if not (raw.isascii() and raw.isdigit()) or int(raw) <= 0:
        raise ValueError(
            f"{OUTPUT_TIMEOUT_VARIABLE} must be a positive whole number of seconds; got {raw!r}"
        )
    return int(raw)


def output_memory_limit() -> int | None:
    """Resident bytes the output worker may reach before it is stopped, None if unlimited.

    Parsing holds a decoded volume plus a reoriented or converted copy, so three
    volume budgets, but never more than physical memory: the limit exists to stop a
    runaway parser before the host swaps.
    """
    budget = volume_budget_bytes()
    total = physical_memory_bytes()
    if budget is None:
        return total
    return 3 * budget if total is None else min(3 * budget, total)


def output_byte_limit() -> int | None:
    """Largest converted file or DICOM SEG: the memory budget, None when unlimited."""
    return volume_budget_bytes()


def resolve_path(path: str | Path, root: str | Path | None) -> Path:
    """Resolve ``path`` against ``root``, expanding ``~`` in both as readiness does."""
    candidate = Path(path).expanduser()
    if not candidate.is_absolute() and root is not None:
        candidate = Path(root).expanduser() / candidate
    return candidate.resolve()


@contextmanager
def readable_nifti(problem: str) -> Generator[None]:
    """Raise ``ValueError("<problem>: <cause>")`` for the errors a damaged NIfTI file causes.

    nibabel reports truncated or corrupt files with unrelated exception types, both
    when it parses the header and when it first reads the voxels.
    """
    from nibabel.spatialimages import HeaderDataError

    try:
        yield
    except (
        HeaderDataError, EOFError, KeyError, gzip.BadGzipFile, zlib.error, struct.error,
    ) as error:
        raise ValueError(f"{problem}: {error}") from error


def open_nifti(
    path: Path, *, loaded: nibabel.Nifti1Image | None = None, measurement: bool = False,
) -> nibabel.Nifti1Image:
    """Admit a file or its provider-owned image under the same grid and size limits."""
    import numpy as np

    try:
        import nibabel as nib
        from nibabel.filebasedimages import ImageFileError
    except ImportError as error:
        raise ImportError(_MISSING.format(name="nibabel", extra="all")) from error
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        with readable_nifti(f"Unreadable NIfTI image {path}"):
            image = nib.load(path) if loaded is None else loaded
    except ImageFileError as error:
        # nibabel cannot identify the file type, as for a PNG or .npy mask.
        raise ValueError(f"{path} is not a NIfTI image") from error
    if not isinstance(image, nib.Nifti1Image):
        raise ValueError(f"{path} is not a NIfTI image")
    if measurement and len(image.shape) != 3:
        raise ValueError(f"3D measurement requires a 3D volume; got shape {list(image.shape)}")
    if len(image.shape) < 2:
        raise ValueError(f"Expected at least a 2D NIfTI volume; got {len(image.shape)}D")
    if len(image.shape) > _MAX_NIFTI_AXES:
        raise ValueError(
            f"Expected at most {_MAX_NIFTI_AXES} NIfTI axes; got {len(image.shape)}"
        )
    spatial_shape = tuple(int(size) for size in image.shape[:3])
    if len(image.shape) == 2:
        spatial_shape += (1,)
    if any(size <= 0 or size > MAX_SPATIAL_AXIS for size in spatial_shape):
        raise ValueError(
            f"NIfTI spatial axes are limited to {MAX_SPATIAL_AXIS}; got {spatial_shape}"
        )
    voxels = math.prod(spatial_shape)
    # nibabel consumes header scaling when it constructs the proxy. Only scaled
    # proxies need the float64 allowance, regardless of whether a preview is requested.
    proxy = cast(_ScaledProxy, image.dataobj)
    itemsize = int(image.get_data_dtype().itemsize)
    data = cast(object, image.dataobj)
    if isinstance(data, np.ndarray):
        itemsize = max(itemsize, cast("NDArray[np.generic]", data).dtype.itemsize)
    elif (proxy.slope, proxy.inter) != (1.0, 0.0):
        itemsize = max(8, itemsize)
    check_budget(str(path), voxels * itemsize)
    zooms = image.header.get_zooms()[:3]
    if not all(math.isfinite(size) and size > 0 for size in zooms):
        raise ValueError(f"{path} has invalid spatial zooms {zooms}")
    if len(image.shape) == 2:
        with readable_nifti(f"Unreadable NIfTI image {path}"):
            slice_2d = np.asanyarray(image.dataobj)[:, :, None]
        return type(image)(slice_2d, image.affine, image.header)
    return image


def _frame_indices(frame: int, axes: tuple[int, ...]) -> tuple[int, ...]:
    """Index nonspatial axes in NIfTI storage order (fourth axis varies fastest)."""
    import numpy as np

    if type(frame) is not int:
        raise ValueError("Frame must be an integer")
    count = math.prod(axes)
    if not 0 <= frame < count:
        raise ValueError(f"Requested frame {frame} outside the available {count} frame(s)")
    return tuple(int(i) for i in np.unravel_index(frame, axes, order="F"))


def _canonical_frame(path: Path, frame: int) -> tuple[nibabel.Nifti1Image, tuple[int, ...]]:
    """Select one frame on disk before reorientation, retaining the nonspatial shape."""
    import nibabel as nib

    image = open_nifti(path)
    axes = image.shape[3:]
    indices = _frame_indices(frame, axes)
    with readable_nifti(f"Unreadable NIfTI image {path}"):
        if indices:
            selected = (slice(None),) * 3 + indices
            image = type(image)(image.dataobj[selected], image.affine, image.header)
        return nib.as_closest_canonical(image), axes


def _load_canonical_data(
    path: Path, frame: int,
) -> tuple[nibabel.Nifti1Image, NDArray[np.generic], tuple[int, ...]]:
    import numpy as np

    image, axes = _canonical_frame(path, frame)
    with readable_nifti(f"Unreadable NIfTI image {path}"):
        data = np.asanyarray(image.dataobj)
    return image, data, axes


def millimetres_per_unit(image: nibabel.Nifti1Image) -> float:
    """Convert declared spatial units; retain the existing mm assumption when unspecified."""
    return {"meter": 1000.0, "mm": 1.0, "micron": 0.001, "unknown": 1.0}[
        image.header.get_xyzt_units()[0]
    ]


def artifact_names(entry: Artifact) -> dict[int, str] | None:
    """Return an artifact's label names by value, or None when it assigns none.

    An empty ``labels`` list is a run that named no labels, so it gives an
    empty mapping rather than None.
    """
    assigned = entry.get("labels")
    return None if assigned is None else {row["value"]: row["name"] for row in assigned}


def label_counts(data: NDArray[np.generic]) -> list[tuple[int, int]] | None:
    """Count integral mask values, including every possible uint16 label."""
    import numpy as np

    kind = data.dtype.kind
    if kind not in "buif" or (kind == "f" and not data.size):
        return None
    # Walk in storage order, including reversed and noncontiguous canonical views.
    blocks = np.nditer(data, flags=["external_loop", "buffered", "zerosize_ok"],
                       order="K", buffersize=_SUMMARY_BLOCK_VOXELS)
    if kind == "u" and data.itemsize <= 2:
        # bincount widens to intp. Only one block needs that copy at a time.
        histogram = np.zeros(1 << (8 * data.itemsize), dtype=np.intp)
        for block in blocks:
            counts = np.bincount(block)
            histogram[:counts.size] += counts
        values = np.flatnonzero(histogram)
        return [(int(value), int(histogram[value])) for value in values]

    totals: Counter[int] = Counter()
    for block in blocks:
        if kind == "f" and (
            not np.isfinite(block).all() or not np.array_equal(block, np.rint(block))
        ):
            return None
        values, counts = np.unique(block, return_counts=True)
        if values.size > MAX_LABELS:
            return None
        for value, count in zip(values.tolist(), counts.tolist(), strict=True):
            totals[int(value)] += count
        if len(totals) > MAX_LABELS:
            return None
    return sorted(totals.items())


def _instance_ids(data: NDArray[np.generic], counts: list[tuple[int, int]]) -> bool:
    """Whether undeclared values look like instance IDs rather than an unsigned scan.

    Instance masks number objects 0..n without gaps on a background that covers
    most of the volume; a CT's padding value is common but never half the voxels
    together with every intermediate value present.
    """
    total = sum(count for _, count in counts)
    return (
        data.dtype.kind == "u" and counts[0][0] == 0 and counts[-1][0] == len(counts) - 1
        and 2 * counts[0][1] >= total
    )


def _qc_image(path: Path) -> tuple[nibabel.Nifti1Image, QCGeometry]:
    """Require an explicit physical transform for the original 3D source or mask."""
    import numpy as np
    from nibabel.orientations import aff2axcodes

    from medmlx.grids import header_grid

    if not path.name.lower().endswith((".nii", ".nii.gz")):
        raise ValueError("Mask QC requires single-file 3D NIfTI inputs")
    image = open_nifti(path)
    grid = header_grid(image.header)
    affine = np.asarray(grid["affine_mm"], dtype=np.float64)
    return image, {
        **grid, "orientation": "".join(code or "?" for code in aff2axcodes(affine)),
        "spacing_mm": np.linalg.norm(affine[:3, :3], axis=0).tolist(),
        "qform_code": int(image.get_qform(coded=True)[1]),
        "sform_code": int(image.get_sform(coded=True)[1]),
    }


def measure_mask(image_path: Path, mask_path: Path) -> QCMetrics:
    """Measure only matched 3D label maps, without resampling or interpreting intensities."""
    import numpy as np

    from medmlx.grids import require_same
    from medmlx.mask_qc import measure_labels

    with readable_nifti("Unreadable NIfTI input"):
        _, source = _qc_image(image_path)
        mask, grid = _qc_image(mask_path)
        require_same({"image": source, "mask": grid})
        data = np.asanyarray(mask.dataobj)
    counts = label_counts(data)
    if counts is None or any(value < 0 for value, _ in counts):
        raise ValueError(f"Mask requires at most {MAX_LABELS} nonnegative integral values")
    affine = np.asarray(grid["affine_mm"], dtype=np.float64)
    voxel_ml = abs(float(np.linalg.det(affine[:3, :3]))) / 1000.0
    if not math.isfinite(voxel_ml) or voxel_ml <= 0:
        raise ValueError("Invalid mask voxel volume")
    return {
        "image_grid": source, "mask_grid": grid,
        "labels": measure_labels(data, counts, voxel_ml),
    }


def summarize_output(
    path: str | Path, *, labels: Mapping[int, str] | None = None, root: str | Path | None = None,
    artifact_kind: str | None = None, frame: int = 0,
    image_path: str | Path | None = None,
) -> OutputSummary:
    """Summarize NIfTI intensities, NIfTI mask volumes or PNG mask pixel counts.

    A declared artifact kind selects the interpretation. A label map or NIfTI label
    intent identifies a mask even when it contains many instances. Otherwise the
    reader recognizes low-cardinality integer volumes and consecutive unsigned IDs
    with dominant background. Every nonzero label has a voxel count and volume in
    millilitres from the affine's voxel volume. ``labels`` supplies names, such as
    a model's declared label map. Other volumes report their value range.
    Declared spatial units are converted to millimetres; unspecified units are
    treated as millimetres.

    When ``image_path`` is supplied for a 3D NIfTI label mask on a matching physical
    grid, each label entry additionally reports ROI intensity statistics
    (mean, median, std, iqr, p5, p95), 3D bounding box, centroid, spherical
    equivalent diameter and maximum in-plane axial diameter in millimetres.

    Raises:
        FileNotFoundError: ``path`` or ``image_path`` does not exist.
        ValueError: Unsupported file format, mask values, image dimensions or mismatched grids.
        ImportError: The required image reader is missing.
    """

    file = resolve_path(path, root)
    if file.suffix.lower() == ".png":
        if image_path is not None:
            raise ValueError("ROI intensity and 3D geometry statistics require a 3D NIfTI mask")
        _frame_indices(frame, ())
        with _open_raster(file, mask=True) as image_mask:
            return _pixel_summary(file, image_mask, labels, artifact_kind)
    image, data, axes = _load_canonical_data(file, frame)
    summary = _summarize(file, image, data, labels, artifact_kind, axes, frame)
    if image_path is not None:
        if summary["kind"] != "labels":
            raise ValueError("image_path ROI summary requires a label mask output")
        scan_data = canonical_scan_volume(resolve_path(image_path, root), image, data.shape, frame)
        _enrich_roi_stats(summary, image, data, scan_data)
    return summary


def spatial_module() -> SpatialModule | None:
    """Load ``scipy.spatial``, or None when SciPy is not installed."""
    from importlib import import_module

    with suppress(ImportError):
        return cast(SpatialModule, import_module("scipy.spatial"))
    return None


def slice_hull_ij(
    plane: NDArray[np.bool_], spatial: SpatialModule | None,
) -> NDArray[np.float64]:
    """Return 2D convex hull vertices (or row extremes when degenerate) in local (i, j)."""
    import numpy as np

    ys = np.flatnonzero(plane.any(axis=0))
    if ys.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    sub = plane[:, ys]
    first_x = np.argmax(sub, axis=0)
    last_x = sub.shape[0] - 1 - np.argmax(sub[::-1, :], axis=0)
    diff = last_x != first_x
    xs = np.concatenate((first_x, last_x[diff]))
    y_coords = np.concatenate((ys, ys[diff]))
    pts = np.column_stack((xs, y_coords)).astype(np.float64)
    if spatial is not None and pts.shape[0] >= 4:
        with suppress(spatial.QhullError):
            pts = pts[spatial.ConvexHull(pts).vertices]
    return pts


def roi_centroid_ijk(
    roi: NDArray[np.bool_], box: tuple[slice, slice, slice], voxels: int,
) -> tuple[float, float, float]:
    """Return the volume index centroid of ``roi``, cropped to ``box``, from marginal sums."""
    import numpy as np

    def along(axis: int) -> float:
        others = tuple(i for i in range(3) if i != axis)
        marginal = roi.sum(axis=others, dtype=np.float64)
        steps = np.arange(roi.shape[axis], dtype=np.float64)
        return box[axis].start + float(np.dot(marginal, steps)) / voxels

    return along(0), along(1), along(2)


def _axial_longest_diameter_mm(
    roi: NDArray[np.bool_], basis_mm: NDArray[np.float64],
) -> float:
    """Return the maximum in-plane center-to-center axial diameter (mm) for a 3D ROI."""
    import numpy as np

    best_d2 = 0.0
    spatial = spatial_module()
    for z in range(roi.shape[2]):
        pts_mm = slice_hull_ij(roi[:, :, z], spatial) @ basis_mm.T
        if len(pts_mm) > 1:
            diffs = pts_mm[:, None, :] - pts_mm[None, :, :]
            best_d2 = max(best_d2, float(np.max(np.sum(diffs * diffs, axis=-1))))
    return round(math.sqrt(best_d2), 3)


def _enrich_roi_stats(
    summary: OutputSummary,
    image: nibabel.Nifti1Image,
    data: NDArray[np.generic],
    scan_data: NDArray[np.generic],
) -> None:
    """Attach per-label intensity distributions and 3D/axial geometry to ``summary``."""
    import numpy as np

    from medmlx._roi import finite_samples, intensity_stats, label_boxes

    rows = summary["labels"]
    if not rows:
        return
    scale = millimetres_per_unit(image)
    affine = image.affine
    if affine is None:
        raise ValueError("Mask volume has no spatial affine")
    affine_mm = affine.astype(np.float64, copy=True)
    affine_mm[:3] *= scale
    dx, dy, dz = summary["spacing_mm"][:3]
    voxel_mm3 = abs(float(np.linalg.det(affine_mm[:3, :3])))

    boxes = label_boxes(data, [row["value"] for row in rows])
    for row in rows:
        value = row["value"]
        count = row["voxels"]
        if count is None or count <= 0:
            continue
        box = boxes.get(value)
        if box is None:
            continue
        sx, sy, sz = box
        roi = data[box] == value
        finite = finite_samples(scan_data[box][roi])
        if finite.size:
            row["intensity"] = intensity_stats(finite)
        ci, cj, ck = roi_centroid_ijk(roi, (sx, sy, sz), count)
        world = affine_mm @ np.array([ci, cj, ck, 1.0], dtype=np.float64)
        volume_mm3 = count * voxel_mm3
        equiv_diam = 2.0 * (3.0 * volume_mm3 / (4.0 * math.pi)) ** (1.0 / 3.0)
        row["bbox_ijk"] = [[sx.start, sx.stop], [sy.start, sy.stop], [sz.start, sz.stop]]
        row["bbox_mm"] = [
            round((sx.stop - sx.start) * dx, 3),
            round((sy.stop - sy.start) * dy, 3),
            round((sz.stop - sz.start) * dz, 3),
        ]
        row["centroid_ijk"] = [round(ci, 3), round(cj, 3), round(ck, 3)]
        row["centroid_mm"] = [round(float(world[0]), 3), round(float(world[1]), 3),
                              round(float(world[2]), 3)]
        row["equivalent_diameter_mm"] = round(equiv_diam, 3)
        row["axial_longest_diameter_mm"] = _axial_longest_diameter_mm(roi, affine_mm[:3, :2])


def _summarize(
    file: Path, image: nibabel.Nifti1Image, data: NDArray[np.generic],
    labels: Mapping[int, str] | None, artifact_kind: str | None, axes: tuple[int, ...], frame: int,
) -> OutputSummary:
    """Measure the canonical volume used for both the report and the preview."""
    import numpy as np
    from nibabel.affines import voxel_sizes

    scale = millimetres_per_unit(image)
    affine = image.affine
    if affine is None:
        raise ValueError(f"{file} has no spatial affine")
    # The selected sform can describe a different grid from the header's pixdim.
    zooms = [float(size) * scale for size in voxel_sizes(affine)]
    # Multiplying axis lengths overstates voxel volume when the affine has shear.
    voxel_ml = abs(float(np.linalg.det(affine[:3, :3]))) * scale**3 / 1000.0
    if not math.isfinite(voxel_ml) or voxel_ml <= 0:
        raise ValueError(f"{file} has an invalid affine voxel volume")
    summary: OutputSummary = {
        "path": file.as_posix(), "shape": [*data.shape, *axes],
        "spacing_mm": zooms, "dtype": str(data.dtype), "kind": "image",
        "labels": [], "value_range": None, "names_from": None,
    }
    if axes:
        summary["frame"] = frame
    counts = label_counts(data) if artifact_kind is None or artifact_kind in MASK_KINDS else None
    declared_mask = artifact_kind in MASK_KINDS or (
        artifact_kind is None and (labels is not None or image.header.get_intent()[0] == "label")
    )
    if declared_mask and (counts is None or any(value < 0 for value, _ in counts)):
        raise ValueError(f"Mask requires at most {MAX_LABELS} nonnegative integral values")
    if (
        not declared_mask and counts is not None and len(counts) > _AUTO_LABEL_VALUES
        and not _instance_ids(data, counts)
    ):
        # Many values without a declaration: an intensity scan, not thousands of labels.
        counts = None
    if counts is not None:
        names = labels or {}
        summary["kind"] = "labels"
        summary["labels"] = [
            {"value": value, "name": names.get(value), "voxels": count,
             "volume_ml": round(count * voxel_ml, 3)}
            for value, count in counts if value != 0
        ]
    elif data.size:
        # Conversion of real extrema to float preserves their order. Other dtypes
        # retain the float64 conversion used for NIfTI image intensity ranges.
        values = data if data.dtype.kind in "buif" else data.astype(np.float64)
        low = float(np.fmin.reduce(values, axis=None))
        high = float(np.fmax.reduce(values, axis=None))
        if math.isfinite(low) and math.isfinite(high):
            summary["value_range"] = [low, high]
    return summary


def _display(plane: NDArray[np.generic]) -> NDArray[np.generic]:
    """Show an RAS axial plane radiologically: anterior up, patient right on the left."""
    return plane[::-1, ::-1].T


def _most_foreground_slice(data: NDArray[np.generic], axis_idx: int = 2) -> int:
    """Count foreground per slice along canonical ``axis_idx`` in storage order."""
    import numpy as np

    if axis_idx == 2:
        counts = np.zeros(data.shape[2], dtype=np.intp)
        stride_axis = int(np.argmax(np.abs(data.strides)))
        for index, plane in enumerate(np.moveaxis(data, stride_axis, 0)):
            if stride_axis == 2:
                counts[index] = np.count_nonzero(plane)
            else:
                counts += np.count_nonzero(plane, axis=0)
        return int(np.argmax(counts))
    other = tuple(i for i in range(3) if i != axis_idx)
    counts = np.count_nonzero(data, axis=other)
    return int(np.argmax(counts))


def _resolve_window(window: object) -> tuple[float, float] | None:
    """Validate and resolve a named HU window preset or explicit ``[low, high]`` pair."""
    if window is None:
        return None
    if isinstance(window, str):
        key = window.strip().lower().replace("-", "_").replace(" ", "_")
        if key not in _WINDOW_PRESETS:
            choices = ", ".join(sorted(_WINDOW_PRESETS))
            raise ValueError(
                f"Unknown window preset {window!r}; choose one of {choices} or [low, high]"
            )
        return _WINDOW_PRESETS[key]
    if isinstance(window, list | tuple):
        items = cast(Sequence[object], window)
        if len(items) == 2:
            low_raw, high_raw = items[0], items[1]
            if (
                not isinstance(low_raw, bool) and isinstance(low_raw, int | float)
                and not isinstance(high_raw, bool) and isinstance(high_raw, int | float)
            ):
                low, high = float(low_raw), float(high_raw)
                if math.isfinite(low) and math.isfinite(high) and low < high:
                    return (low, high)
    raise ValueError("window must be a preset name or [low, high] with finite low < high")


def _open_matching_scan(
    path: Path, output: nibabel.Nifti1Image, output_shape: tuple[int, ...],
    *, scan: nibabel.Nifti1Image | None = None,
) -> tuple[nibabel.Nifti1Image, NDArray[np.float64], NDArray[np.intp]]:
    """Match the scan's voxel axes to the canonical output, allowing header rounding.

    On a 45 degree oblique scan, header rounding alone can change the closest world
    axis. Match the voxel axes of the two files, then compare the volume corners.
    """
    import numpy as np
    from nibabel.orientations import inv_ornt_aff, io_orientation

    from medmlx.grids import require_matching_affines

    if scan is None:
        scan = open_nifti(path)
    if scan.affine is None or output.affine is None:
        raise ValueError("Output affine differs from scan affine; overlay grids must match")
    scan_mm, output_mm = scan.affine.copy(), output.affine.copy()
    scan_mm[:3] *= millimetres_per_unit(scan)
    output_mm[:3] *= millimetres_per_unit(output)
    orientation = io_orientation(np.linalg.inv(output_mm) @ scan_mm)
    axis_order = np.argsort(orientation[:, 0])
    shape = tuple(scan.shape[int(axis)] for axis in axis_order)
    if shape != output_shape:
        raise ValueError(f"Output grid {list(output_shape)} differs from scan grid {list(shape)}")
    try:
        require_matching_affines(
            shape, output_mm, scan_mm @ inv_ornt_aff(orientation, scan.shape[:3]),
        )
    except ValueError as error:
        raise ValueError(f"Output affine differs from scan affine. {error}") from error
    return scan, orientation, axis_order


def canonical_scan_volume(
    path: Path, output: nibabel.Nifti1Image, output_shape: tuple[int, ...], frame: int,
    *, scan: nibabel.Nifti1Image | None = None,
) -> NDArray[np.generic]:
    """Read a grid-verified scan frame in canonical RAS orientation."""
    import numpy as np
    from nibabel.orientations import apply_orientation

    scan, orientation, _ = _open_matching_scan(path, output, output_shape, scan=scan)
    indices = _frame_indices(frame, scan.shape[3:]) if len(scan.shape) > 3 else ()
    selection: tuple[slice | int, ...] = (slice(None), slice(None), slice(None), *indices)
    with readable_nifti(f"Unreadable NIfTI scan {path}"):
        # Integer CT rescaling usually produces exact HU, which fit in float32. Keep
        # fractional or wider ranges at the precision used by the NIfTI reader.
        dtype = scan.get_data_dtype()
        proxy = scan.dataobj
        if (
            not indices and dtype.kind in "iu" and dtype.itemsize <= 2
            and isinstance(proxy, _ScaledProxy)
        ):
            slope, offset = proxy.slope, proxy.inter
            if (
                (slope, offset) != (1.0, 0.0) and slope.is_integer() and offset.is_integer()
                and abs(slope) * 65535 + abs(offset) <= 2**24
            ):
                # Asking the proxy for float32 still creates a scaled float64 temporary.
                values = np.array(proxy.get_unscaled(), dtype=np.float32, copy=True)
                values *= slope
                values += offset
                return apply_orientation(values, orientation)
        return apply_orientation(scan.dataobj[selection], orientation)


def _scan_slice(
    scan: nibabel.Nifti1Image,
    orientation: NDArray[np.float64],
    axis_order: NDArray[np.intp],
    axis_idx: int,
    index: int,
    frame: int,
) -> NDArray[np.generic]:
    """Read one native slice corresponding to canonical ``(axis_idx, index)``."""
    from nibabel.orientations import apply_orientation

    axis = int(axis_order[axis_idx])
    native_idx = index if orientation[axis, 1] > 0 else scan.shape[axis] - 1 - index
    # A static source image may underlie every frame of a mask.
    indices = _frame_indices(frame, scan.shape[3:]) if len(scan.shape) > 3 else ()
    selection: list[slice | int] = [slice(None), slice(None), slice(None), *indices]
    selection[axis] = slice(native_idx, native_idx + 1)
    with readable_nifti("Unreadable NIfTI scan"):
        oriented = apply_orientation(scan.dataobj[tuple(selection)], orientation)
    return _slice_2d(oriented, axis_idx, 0)


def _preview_slice(
    data: NDArray[np.generic], axis_idx: int, *,
    mask: bool, focus_label: int | None, boundary: bool = False,
) -> int:
    """Choose the slice showing most of the focused label or mask, else the middle one."""
    if focus_label == 0 or (focus_label is None and not mask):
        return data.shape[axis_idx] // 2
    if focus_label is None:
        return _most_foreground_slice(data, axis_idx)
    selected = data == focus_label
    if boundary:
        # Keep the six outer faces only. The original mask is never modified.
        selected[1:-1, 1:-1, 1:-1] = False
    if not selected.any():
        raise ValueError("Flagged label or boundary changed after measurement")
    return _most_foreground_slice(selected, axis_idx)


def _slice_2d(data: NDArray[np.generic], axis_idx: int, index: int) -> NDArray[np.generic]:
    import numpy as np

    return np.moveaxis(data, axis_idx, 0)[index]


def _view_planes(
    views: Sequence[tuple[int, int]], volume: nibabel.Nifti1Image, data: NDArray[np.generic], *,
    mask: bool, image_path: Path | None, frame: int, scan_data: NDArray[np.generic] | None = None,
) -> list[_Plane]:
    """Read the displayed intensities and mask labels for each ``(axis_idx, index)`` view.

    Intensities come from ``scan_data`` or the scan at ``image_path``. Without
    either, an image shows its own values and a mask is drawn on black.
    """
    import numpy as np

    scan_info = _open_matching_scan(image_path, volume, data.shape) if image_path else None
    planes: list[_Plane] = []
    for axis_idx, index in views:
        shown = _display(_slice_2d(data, axis_idx, index))
        if scan_data is not None:
            source = _display(_slice_2d(scan_data, axis_idx, index))
        elif scan_info is not None:
            source = _display(_scan_slice(*scan_info, axis_idx, index, frame))
        else:
            source = np.zeros(shown.shape) if mask else shown
        planes.append((source.astype(np.float64), shown if mask else None))
    return planes


def _display_window(planes: Sequence[_Plane], *, has_image: bool) -> tuple[float, float]:
    """Choose one intensity window for every plane in a preview."""
    import numpy as np

    finite = np.concatenate([plane[np.isfinite(plane)] for plane, _ in planes])
    if not finite.size:
        return 0.0, 1.0
    if has_image and float(finite.min()) < -500:
        return _CT_WINDOW
    return float(np.percentile(finite, 1)), float(np.percentile(finite, 99))


def _render_plane(
    plane: NDArray[np.float64], label_plane: NDArray[np.generic] | None,
    window_range: tuple[float, float], focus_label: int | None,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.bool_] | None]:
    """Window a 2D grayscale plane and blend optional segmentation label colors."""
    import numpy as np

    low, high = window_range
    gray = np.clip((plane - low) / max(high - low, 1e-6), 0, 1)
    np.nan_to_num(gray, copy=False)
    gray *= 255
    rgb = np.empty((*gray.shape, 3), dtype=np.uint8)
    rgb[:] = gray[:, :, None]
    selected: NDArray[np.bool_] | None = None
    if label_plane is not None:
        if focus_label == 0:
            selected = np.zeros(label_plane.shape, dtype=bool)
        elif focus_label is not None:
            selected = label_plane == focus_label
        else:
            selected = label_plane != 0
        # Reduce in the label's own dtype so even values above int64 match the legend.
        indices = np.remainder(label_plane[selected], len(PALETTE)).astype(np.intp)
        colors = (0.55 * np.asarray(PALETTE))[indices]
        colors += 0.45 * gray[selected, None]
        rgb[selected] = colors
    return gray.astype(np.uint8), rgb, selected


def _extent_mm(
    shape: tuple[int, ...], spacing_mm: list[float], axis_idx: int,
) -> tuple[float, float]:
    """Return the physical ``(width, height)`` of a displayed plane across ``axis_idx``."""
    col_mm, row_mm = (size for i, size in enumerate(spacing_mm[:3]) if i != axis_idx)
    return shape[1] * col_mm, shape[0] * row_mm


def _fit_size(extent_mm: tuple[float, float], max_side: int) -> tuple[int, int]:
    """Scale a physical extent to pixels with its longer side at ``max_side``."""
    width, height = extent_mm
    scale = max_side / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def _resize_picture(
    picture: Image.Image, size: tuple[int, int], extent_mm: tuple[float, float], *,
    sharp: bool = False, grid_overlay: bool, box: tuple[float, float, float, float] | None = None,
) -> Image.Image:
    """Resize a rendered plane, or its ``box``, and draw the grid over ``extent_mm``."""
    from PIL import Image

    mode = Image.Resampling.NEAREST if sharp else Image.Resampling.BILINEAR
    resized = picture.resize(size, mode, box=box)
    return _draw_grid_overlay(resized, *extent_mm) if grid_overlay else resized


def _draw_grid_overlay(
    picture: Image.Image, width_mm: float, height_mm: float,
) -> Image.Image:
    """Draw a millimeter reference grid and spacing caption on a rendered 2D image."""
    from PIL import Image, ImageDraw, ImageFont

    longest_mm = max(width_mm, height_mm)
    step_mm = _GRID_STEPS_MM[-1]
    for candidate in _GRID_STEPS_MM:
        if longest_mm / candidate <= 10.0:
            step_mm = candidate
            break
    px_per_mm_x = picture.width / width_mm
    px_per_mm_y = picture.height / height_mm
    overlay = picture.convert("RGBA")
    grid_layer = Image.new("RGBA", overlay.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(grid_layer)
    line_color = (220, 220, 220, 96)
    pos_mm = float(step_mm)
    while pos_mm < width_mm:
        x = round(pos_mm * px_per_mm_x)
        draw.line([(x, 0), (x, picture.height - 1)], fill=line_color, width=1)
        pos_mm += step_mm
    pos_mm = float(step_mm)
    while pos_mm < height_mm:
        y = round(pos_mm * px_per_mm_y)
        draw.line([(0, y), (picture.width - 1, y)], fill=line_color, width=1)
        pos_mm += step_mm
    font = ImageFont.load_default(size=12)
    caption = f"Grid: {step_mm} mm"
    text_w = int(draw.textlength(caption, font=font))
    box_h = 18
    y0 = max(0, picture.height - box_h - 4)
    draw.rectangle((4, y0, min(picture.width - 1, 12 + text_w), y0 + box_h), fill=(0, 0, 0, 160))
    draw.text((8, y0 + 2), caption, font=font, fill=(255, 255, 255, 230))
    return Image.alpha_composite(overlay, grid_layer).convert("RGB")


def _montage_indices(
    data: NDArray[np.generic], axis_idx: int, count: int,
    *, mask: bool, focus_label: int | None,
) -> list[int]:
    """Select ``count`` evenly spaced canonical slice indices spanning foreground or volume."""
    import numpy as np

    lo, hi = 0, data.shape[axis_idx] - 1
    if mask:
        other = tuple(i for i in range(3) if i != axis_idx)
        target = (data == focus_label) if focus_label not in (None, 0) else (data != 0)
        present = np.flatnonzero(target.any(axis=other))
        if present.size > 0:
            lo, hi = int(present[0]), int(present[-1])
    return [round(v) for v in np.linspace(lo, hi, count).tolist()]


def _render_montage(
    volume: nibabel.Nifti1Image,
    data: NDArray[np.generic],
    summary: OutputSummary,
    *,
    axis_idx: int,
    montage: int,
    image_path: Path | None,
    frame: int,
    window_range: tuple[float, float] | None,
    focus_label: int | None,
    grid_overlay: bool,
) -> Image.Image:
    """Render a multi-slice tiled grid along one canonical axis."""
    from PIL import Image, ImageDraw, ImageFont

    mask = summary["kind"] == "labels"
    indices = _montage_indices(data, axis_idx, montage, mask=mask, focus_label=focus_label)
    planes = _view_planes([(axis_idx, index) for index in indices], volume, data,
                          mask=mask, image_path=image_path, frame=frame)
    window = window_range or _display_window(planes, has_image=image_path is not None)
    tile_side = 256 if montage <= 9 else 192 if montage <= 16 else 160
    cols = math.ceil(math.sqrt(montage))
    rows = math.ceil(montage / cols)
    gap, header_h = 4, 20
    letter = _AXIS_LETTER[axis_idx]
    font = ImageFont.load_default(size=13)
    tiles: list[Image.Image] = []
    for plane, label_plane in planes:
        _, rgb, _ = _render_plane(plane, label_plane, window, focus_label)
        extent = _extent_mm(plane.shape, summary["spacing_mm"], axis_idx)
        tiles.append(_resize_picture(
            Image.fromarray(rgb), _fit_size(extent, tile_side), extent,
            sharp=mask and image_path is None, grid_overlay=grid_overlay,
        ))

    tile_w, tile_h = max(pic.width for pic in tiles), max(pic.height for pic in tiles)
    cell_w, cell_h = tile_w, tile_h + header_h
    canvas = Image.new("RGB", (cols * cell_w + (cols - 1) * gap, rows * cell_h + (rows - 1) * gap))
    draw = ImageDraw.Draw(canvas)
    for pos, (idx, pic) in enumerate(zip(indices, tiles, strict=True)):
        r, c = divmod(pos, cols)
        x0 = c * (cell_w + gap)
        y0 = r * (cell_h + gap)
        draw.text((x0 + 4, y0 + 2), f"{letter}={idx}", font=font, fill="white")
        canvas.paste(pic, (x0 + (tile_w - pic.width) // 2, y0 + header_h))
    return canvas


def measurement_preview(
    path: Path, image: nibabel.Nifti1Image, mask: NDArray[np.generic],
    scan: NDArray[np.generic] | None, labels: Mapping[int, str] | None,
    names_from: OutputNamesFrom, window: PreviewWindow | None,
) -> bytes:
    """Render already grid-checked canonical arrays without decoding either volume again."""
    summary = _summarize(path, image, mask, labels, "label_map", (), 0)
    summary["names_from"] = names_from
    picture = _render_orthoview(
        image, mask, summary, image_path=None, scan_data=scan, frame=0,
        window_range=_resolve_window(window), focus_label=None, grid_overlay=False,
    )
    return _encode_preview(picture, summary)


def _render_orthoview(
    volume: nibabel.Nifti1Image,
    data: NDArray[np.generic],
    summary: OutputSummary,
    *,
    image_path: Path | None,
    frame: int,
    window_range: tuple[float, float] | None,
    focus_label: int | None,
    grid_overlay: bool,
    scan_data: NDArray[np.generic] | None = None,
) -> Image.Image:
    """Render axial, coronal and sagittal views side by side around the structure center."""
    from PIL import Image, ImageDraw, ImageFont

    mask = summary["kind"] == "labels"
    has_scan = scan_data is not None or image_path is not None
    views = [
        (axis_idx, _preview_slice(data, axis_idx, mask=mask, focus_label=focus_label))
        for axis_idx in (2, 1, 0)
    ]
    planes = _view_planes(views, volume, data, mask=mask, image_path=image_path, frame=frame,
                          scan_data=scan_data)
    window = window_range or _display_window(planes, has_image=has_scan)
    panel_side, heading, gap = 384, 28, 8
    font = ImageFont.load_default(size=15)
    rendered_panels: list[tuple[str, Image.Image]] = []
    for title, (axis_idx, index), (plane, label_plane) in zip(
        ("Axial", "Coronal", "Sagittal"), views, planes, strict=True,
    ):
        _, rgb, _ = _render_plane(plane, label_plane, window, focus_label)
        extent = _extent_mm(plane.shape, summary["spacing_mm"], axis_idx)
        rendered_panels.append((f"{title} ({_AXIS_LETTER[axis_idx]}={index})", _resize_picture(
            Image.fromarray(rgb), _fit_size(extent, panel_side), extent,
            sharp=mask and not has_scan, grid_overlay=grid_overlay,
        )))

    total_w = 3 * panel_side + 2 * gap
    canvas = Image.new("RGB", (total_w, heading + panel_side))
    draw = ImageDraw.Draw(canvas)
    for pos, (caption, pic) in enumerate(rendered_panels):
        x0 = pos * (panel_side + gap)
        draw.text((x0 + 8, heading // 2), caption, font=font, anchor="lm", fill="white")
        canvas.paste(
            pic,
            (x0 + (panel_side - pic.width) // 2, heading + (panel_side - pic.height) // 2),
        )
    return canvas


def _qc_panel(
    source: Image.Image, overlay: Image.Image, selected: NDArray[np.bool_],
    size: tuple[int, int], summary: OutputSummary, focus: int, index: int,
    extent_mm: tuple[float, float], *, grid_overlay: bool,
) -> Image.Image:
    """Show a clean reference and the selected label with the same orientation and window."""
    from medmlx_core.postprocess import binary_mask_slices
    from PIL import Image, ImageDraw, ImageFont

    side, heading, gap = _PREVIEW_SIZE, 36, 12
    width, height = size
    offset = ((side - width) // 2, heading + (side - height) // 2)
    box = binary_mask_slices(selected)
    canvas = Image.new("RGB", (2 * side + gap if box else side, heading + side))
    canvas.paste(_resize_picture(source, size, extent_mm, grid_overlay=grid_overlay), offset)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    title = f"Source   /   Axial slice {index + 1} of {summary['shape'][2]}"
    if box is None:
        title += "   /   Empty mask"
    draw.text((12, heading // 2), title, font=font, anchor="lm", fill="white")
    if box is None:
        return canvas

    rows, cols = box
    # Crop from native pixels, keeping the physical aspect and the entire label.
    zoom = min(8, width, height, int(0.75 * min(
        source.width / (cols.stop - cols.start), source.height / (rows.stop - rows.start),
    )))
    detail = ""
    if zoom >= 2:
        w, h = source.width / zoom, source.height / zoom
        x = max(0.0, min(source.width - w, (cols.start + cols.stop - w) / 2))
        y = max(0.0, min(source.height - h, (rows.start + rows.stop - h) / 2))
        view = (x, y, x + w, y + h)
        overlay = _resize_picture(
            overlay, size, (extent_mm[0] / zoom, extent_mm[1] / zoom),
            grid_overlay=grid_overlay, box=view,
        )
        sx, sy = width / source.width, height / source.height
        left, top = offset[0] + x * sx, offset[1] + y * sy
        draw.rectangle((left, top, left + w * sx - 1, top + h * sy - 1),
                       outline="white", width=1)
        detail = f"   /   {zoom}x detail"
    else:
        overlay = _resize_picture(overlay, size, extent_mm, grid_overlay=grid_overlay)
    canvas.paste(overlay, (side + gap + offset[0], offset[1]))
    # preview_with_summary has already rejected a focus label absent from the summary.
    row = next(item for item in summary["labels"] if item["value"] == focus)
    name = " ".join((row["name"] or "").split())
    prefix = f"Label {focus}"
    suffix = f"   /   {row['volume_ml']} mL{detail}"
    caption = f"{prefix}   {name}{suffix}" if name else prefix + suffix
    if len(caption) > 90 or draw.textlength(caption, font=font) > side - 24:
        caption = prefix + suffix
    draw.text((side + gap + 12, heading // 2), caption, font=font, anchor="lm", fill="white")
    return canvas


def preview_with_summary(
    path: str | Path, *, image_path: str | Path | None, root: str | Path | None,
    labels: Mapping[int, str] | None, names_from: OutputNamesFrom,
    artifact_kind: str | None = None, frame: int = 0,
    focus_label: int | None = None, boundary: bool = False,
    axis: PreviewAxis = "axial", slice_index: int | None = None,
    montage: int | None = None, window: PreviewWindow | None = None,
    grid_overlay: bool = False,
) -> tuple[bytes, OutputSummary]:
    """Render a PNG and return the summary used to choose its slice, colors and legend."""

    try:
        from PIL import Image
    except ImportError as error:
        raise ImportError(_MISSING.format(name="Pillow", extra="all")) from error
    if axis not in ("axial", "coronal", "sagittal", "orthoview"):
        raise ValueError(
            f"Unsupported preview axis {axis!r}; choose axial, coronal, sagittal or orthoview"
        )
    window_range = _resolve_window(window)
    if montage is not None and (type(montage) is not int or not 2 <= montage <= 25):
        raise ValueError("montage must be an integer between 2 and 25")
    if slice_index is not None and type(slice_index) is not int:
        raise ValueError("slice_index must be an integer")
    if axis == "orthoview" and (slice_index is not None or montage is not None):
        raise ValueError("slice_index and montage are not supported with axis='orthoview'")
    if slice_index is not None and montage is not None:
        raise ValueError("Choose either slice_index or montage")
    if (focus_label is not None and type(focus_label) is not int) or type(boundary) is not bool:
        raise ValueError("Invalid QC preview selection")
    if type(grid_overlay) is not bool:
        raise ValueError("grid_overlay must be a boolean")

    output = resolve_path(path, root)
    if output.suffix.lower() == ".png":
        if (axis != "axial" or slice_index is not None or montage is not None
                or window is not None or focus_label is not None or grid_overlay):
            raise ValueError(
                "3D preview options (axis, slice_index, montage, window, focus_label, "
                "grid_overlay) require a NIfTI volume"
            )
        _frame_indices(frame, ())
        background = None if image_path is None else resolve_path(image_path, root)
        return _pixel_preview(output, background, labels, artifact_kind, names_from)
    volume, data, axes = _load_canonical_data(output, frame)
    summary = _summarize(output, volume, data, labels, artifact_kind, axes, frame)
    summary["names_from"] = names_from
    mask = summary["kind"] == "labels"
    resolved_image = None if image_path is None else resolve_path(image_path, root)
    if resolved_image is not None and artifact_kind is not None and not mask:
        raise ValueError("An overlay requires a mask output")
    if focus_label is not None and focus_label == 0 and summary["labels"]:
        raise ValueError("Focus label 0 requires an empty mask")
    if focus_label not in (None, 0) and not any(
        row["value"] == focus_label for row in summary["labels"]
    ):
        raise ValueError(f"Focus label {focus_label} is not present in the mask")

    if axis == "orthoview":
        picture = _render_orthoview(
            volume, data, summary, image_path=resolved_image, frame=frame,
            window_range=window_range, focus_label=focus_label, grid_overlay=grid_overlay,
        )
        return _encode_preview(picture, summary), summary

    axis_idx = _AXIS_INDEX[axis]
    if montage is not None:
        picture = _render_montage(
            volume, data, summary, axis_idx=axis_idx, montage=montage,
            image_path=resolved_image, frame=frame, window_range=window_range,
            focus_label=focus_label, grid_overlay=grid_overlay,
        )
        return _encode_preview(picture, summary), summary

    if slice_index is not None:
        if not 0 <= slice_index < data.shape[axis_idx]:
            raise ValueError(
                f"slice_index {slice_index} outside valid range 0..{data.shape[axis_idx] - 1} "
                f"for {axis} axis"
            )
        index = slice_index
    else:
        index = _preview_slice(
            data, axis_idx, mask=mask, focus_label=focus_label, boundary=boundary,
        )
        if focus_label is not None and axis_idx == 2:
            summary["axial_index"] = index

    planes = _view_planes([(axis_idx, index)], volume, data,
                          mask=mask, image_path=resolved_image, frame=frame)
    has_image = resolved_image is not None
    window_range = window_range or _display_window(planes, has_image=has_image)
    [(plane, label_plane)] = planes
    gray, rgb, selected = _render_plane(plane, label_plane, window_range, focus_label)
    picture = Image.fromarray(rgb)
    extent = _extent_mm(plane.shape, summary["spacing_mm"], axis_idx)
    size = _fit_size(extent, _PREVIEW_SIZE)
    if focus_label is not None and selected is not None and "axial_index" in summary:
        picture = _qc_panel(
            Image.fromarray(gray), picture, selected, size, summary, focus_label, index, extent,
            grid_overlay=grid_overlay,
        )
    else:
        picture = _resize_picture(
            picture, size, extent, sharp=mask and not has_image, grid_overlay=grid_overlay,
        )
    return _encode_preview(picture, summary), summary


def _encode_preview(picture: Image.Image, summary: OutputSummary) -> bytes:
    """Add the label legend and embed the same label counts returned by the summary."""
    from PIL import Image, ImageDraw, PngImagePlugin

    legend_characters = sum(len(row["name"] or "") for row in summary["labels"])
    if legend_characters > _MAX_LEGEND_CHARACTERS:
        raise ValueError(
            f"Preview legends are limited to {_MAX_LEGEND_CHARACTERS} characters"
        )
    legend = [
        (row["value"], line)
        for row in summary["labels"] if row["name"] is not None
        for line in textwrap.wrap(f"{row['value']}: {row['name']}", width=60)
    ]
    if len(legend) > _MAX_LEGEND_LINES:
        raise ValueError(f"Preview legends are limited to {_MAX_LEGEND_LINES} wrapped lines")
    if legend and "axial_index" not in summary:
        # Long legends use up to three columns, as many as fit the widest line.
        width = max(picture.width, 400 if len(legend) <= 10 else 750)
        measure = ImageDraw.Draw(picture)
        line_width = 28 + math.ceil(max(measure.textlength(line) for _, line in legend))
        columns = 1 if len(legend) <= 10 else max(1, min(3, width // line_width))
        rows = math.ceil(len(legend) / columns)
        canvas = Image.new("RGB", (width, picture.height + 18 * rows + 8))
        canvas.paste(picture, ((canvas.width - picture.width) // 2, 0))
        draw = ImageDraw.Draw(canvas)
        for index, (value, line) in enumerate(legend):
            column, row = divmod(index, rows)
            left, top = 4 + column * (width // columns), picture.height + 4 + row * 18
            draw.rectangle((left, top, left + 10, top + 10), fill=PALETTE[value % len(PALETTE)])
            draw.text((left + 16, top), line, fill="white")
        picture = canvas
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("labels", json.dumps(summary["labels"]))
    metadata.add_text("names_from", summary["names_from"] or "null")
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG", pnginfo=metadata)
    png = buffer.getvalue()
    if len(png) > MAX_PREVIEW_BYTES:
        raise ValueError(
            f"Preview is {len(png)} bytes; PNG output is limited to {MAX_PREVIEW_BYTES} bytes"
        )
    return png


@contextmanager
def _open_raster(path: Path, *, mask: bool) -> Generator[Image.Image]:
    """Admit a single PNG mask or PNG/JPEG source frame before decoding pixels."""
    from PIL import Image

    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path, formats=("PNG",) if mask else ("PNG", "JPEG")) as picture:
        if max(picture.size) > MAX_SPATIAL_AXIS or getattr(picture, "n_frames", 1) != 1:
            raise ValueError(f"Expected a single frame within the raster size limits: {path}")
        check_budget(str(path), picture.width * picture.height * 4)
        if mask and picture.mode not in ("1", "L", "P", "I;16"):
            raise ValueError("Expected a single-channel integer PNG mask")
        yield picture


def _pixel_summary(
    path: Path, image: Image.Image, labels: Mapping[int, str] | None, artifact_kind: str | None,
) -> OutputSummary:
    """Count stored PNG label values on the source pixel grid without assuming calibration."""
    import numpy as np

    if artifact_kind is not None and artifact_kind not in MASK_KINDS:
        raise ValueError("PNG summaries require a mask artifact")
    data = np.asarray(image)
    counts = label_counts(data)
    if counts is None:
        raise ValueError(f"Expected a PNG mask with at most {MAX_LABELS} distinct labels")
    names = labels or {}
    return {
        "path": str(path), "shape": list(data.shape), "spacing_mm": [], "dtype": str(data.dtype),
        "kind": "labels", "value_range": None, "names_from": None,
        "labels": [
            {"value": value, "name": names.get(value), "pixels": count,
             "voxels": None, "volume_ml": None} for value, count in counts if value != 0
        ],
    }


def _pixel_preview(
    path: Path, background: Path | None, labels: Mapping[int, str] | None,
    artifact_kind: str | None, names_from: OutputNamesFrom,
) -> tuple[bytes, OutputSummary]:
    """Overlay PNG labels in raster row/column order, retaining RGB background colors."""
    import numpy as np
    from PIL import Image

    with _open_raster(path, mask=True) as mask:
        summary = _pixel_summary(path, mask, labels, artifact_kind)
        summary["names_from"] = names_from
        width, height = mask.size
        scale = _PREVIEW_SIZE / max(width, height)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        plane = np.asarray(mask.resize(size, Image.Resampling.NEAREST))
    if background is None:
        rgb = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    else:
        with _open_raster(background, mask=False) as source:
            if source.size != (width, height):
                raise ValueError("PNG mask and background must have the same pixel dimensions")
            if source.mode in ("I", "I;16"):
                # Converting a 16-bit radiograph directly to RGB clips every value above 255.
                resized = source.resize(size, Image.Resampling.BILINEAR)
                gray = np.asarray(resized, dtype=np.float64)
                low, high = np.percentile(gray, (1, 99))
                display = np.clip((gray - low) / max(high - low, 1), 0, 1) * 255
                rgb = np.repeat(display.astype(np.uint8)[:, :, None], 3, axis=2)
            else:
                rgb = np.array(source.convert("RGB").resize(size, Image.Resampling.BILINEAR))
    selected = plane != 0
    indices = np.remainder(plane[selected], len(PALETTE)).astype(np.intp)
    rgb[selected] = 0.55 * np.asarray(PALETTE)[indices] + 0.45 * rgb[selected]
    return _encode_preview(Image.fromarray(rgb), summary), summary


def _series_reader() -> SimpleITK.ImageSeriesReader:
    try:
        import SimpleITK as sitk
    except ImportError as error:
        raise ImportError(_MISSING.format(name="SimpleITK", extra="dicom")) from error
    return sitk.ImageSeriesReader()


def _series_info(uid: str, files: tuple[str, ...]) -> DicomHeader:
    """Read the first file's header once for the requested series metadata."""
    from pydicom.errors import InvalidDicomError
    from pydicom.filereader import dcmread

    try:
        header = dcmread(
            files[0], specific_tags=["Modality", "SeriesDescription"], stop_before_pixels=True,
        )
    except InvalidDicomError as error:
        raise ValueError(f"Cannot read DICOM header: {files[0]}") from error

    def tag(key: str) -> str | None:
        raw = header.get(key)
        text = "" if raw is None else str(raw).strip()
        return text or None

    return {"series_uid": uid, "modality": tag("Modality"),
            "description": tag("SeriesDescription"), "files": len(files)}


def _admit_dicom_directory(folder: Path) -> None:
    """Reject FIFOs, sockets and devices, which GDCM would block on, before it scans.

    Other files, however many or large, are left to GDCM: only the selected
    series is decoded, and its size is admitted by ``_admit_dicom_decode``.
    """
    with os.scandir(folder) as listing:
        for entry in listing:
            if entry.is_dir(follow_symlinks=False):
                continue
            details = entry.stat(follow_symlinks=True)
            if not stat.S_ISREG(details.st_mode):
                raise ValueError(f"DICOM folder contains a non-regular file: {entry.path}")


def _admit_dicom_files(files: tuple[str, ...]) -> None:
    """Validate the regular-file list returned by GDCM for one series."""
    if not files:
        raise ValueError("DICOM series contains no files")
    for name in files:
        if not stat.S_ISREG(Path(name).stat().st_mode):
            raise ValueError(f"DICOM series contains a non-regular file: {name}")


def _dicom_integer(
    header: Dataset, key: str, label: str, *, default: int | None = None,
) -> int:
    """Read one positive integer needed to bound a DICOM file's decoded pixels."""
    raw = header.get(key)
    if raw is None or not str(raw).strip():
        if default is not None:
            return default
        raise ValueError(f"DICOM image has no {label} ({key})")
    try:
        value = int(str(raw).strip())
    except ValueError as error:
        raise ValueError(f"DICOM image has invalid {label} ({key})") from error
    if value <= 0:
        raise ValueError(f"DICOM image has invalid {label} ({key})")
    return value


def _slice_position(values: Sequence[str | float]) -> tuple[float, float, float]:
    """Read a finite DICOM Image Position (Patient) in LPS millimeters."""
    if len(values) != 3:
        raise ValueError("DICOM slice position requires three coordinates")
    position = float(values[0]), float(values[1]), float(values[2])
    if not all(math.isfinite(value) for value in position):
        raise ValueError("DICOM slice position must be finite")
    return position


def _dicom_positions(header: Dataset, frames: int) -> list[tuple[float, float, float]]:
    """Read source slice origins from an already-parsed DICOM header without re-opening it."""
    if frames == 1:
        origin = header.get("ImagePositionPatient")
        if origin is None:
            raise ValueError("Cannot verify DICOM slice spacing without Image Position (Patient)")
        return [_slice_position(cast(Sequence[str | float], origin))]

    groups = cast("Sequence[Dataset]", header.get("PerFrameFunctionalGroupsSequence", ()))
    if len(groups) != frames:
        raise ValueError("Cannot verify DICOM slice spacing without per-frame positions")
    positions: list[tuple[float, float, float]] = []
    for group in groups:
        planes = cast("Sequence[Dataset]", group.get("PlanePositionSequence", ()))
        if len(planes) != 1:
            raise ValueError("Cannot verify DICOM slice spacing without a frame plane position")
        origin = cast(Sequence[float], planes[0].get("ImagePositionPatient", ()))
        positions.append(_slice_position(origin))
    return positions


def _rescale(header: Dataset) -> tuple[float, float]:
    """Return the slope and intercept, which default to no change."""
    slope, intercept = header.get("RescaleSlope"), header.get("RescaleIntercept")
    return float(slope or 1), float(intercept or 0)


def _shared_voxel_type(
    ranges: set[tuple[float, float]], scales: set[tuple[float, float]], bits: int,
) -> tuple[str, int]:
    """Choose a SimpleITK type that preserves all slices and budget its decoded bytes."""
    low, high = min(item[0] for item in ranges), max(item[1] for item in ranges)
    if all(value.is_integer() for scale in scales for value in scale):
        for name, size, first, last in (
            ("sitkInt16", 2, -(2**15), 2**15 - 1), ("sitkUInt16", 2, 0, 2**16 - 1),
            ("sitkInt32", 4, -(2**31), 2**31 - 1), ("sitkUInt32", 4, 0, 2**32 - 1),
        ):
            if first <= low and high <= last:
                return name, size
    elif bits <= 16:
        # A large intercept can hide a one-step change even in 16-bit source data.
        step = min(abs(slope) for slope, _ in scales)
        if step > 2**-149 and max(abs(low), abs(high)) < min(step * 2**23, 2**127):
            return "sitkFloat32", 4
    return "sitkFloat64", 8


def _rescaled_range(header: Dataset, slope: float, intercept: float) -> tuple[float, float]:
    """Return the values that the stored bits can reach after rescaling."""
    bits = int(header.get("BitsStored") or header.get("BitsAllocated") or 16)
    signed = bool(header.get("PixelRepresentation"))
    low, high = (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) if signed else (0, 2**bits - 1)
    ends = (low * slope + intercept, high * slope + intercept)
    return min(ends), max(ends)


def refuse_inverted(header: Dataset) -> None:
    """Refuse a CT, MR or PET image stored as MONOCHROME1, whose values ITK inverts for display."""
    photometric = str(header.get("PhotometricInterpretation", "") or "").strip().upper()
    if photometric == "MONOCHROME1" and header.get("Modality") in ("CT", "MR", "PT"):
        raise ValueError(
            f"Series {header.get('SeriesInstanceUID')} stores {header.get('Modality')} values as "
            "MONOCHROME1 (inverted grayscale), which is not supported. Export the series as "
            "MONOCHROME2"
        )


def dicom_sequence_item(dataset: Dataset | None, key: str) -> Dataset | None:
    if dataset is None:
        return None
    items = cast("Sequence[Dataset]", dataset.get(key, ()))
    return items[0] if items else None


def _frame_headers(header: Dataset) -> Generator[tuple[Dataset, Dataset, Dataset]]:
    """Resolve spacing, orientation and rescale for classic images and enhanced frames."""
    groups = cast("Sequence[Dataset]", header.get("PerFrameFunctionalGroupsSequence", ()))
    if not groups:
        yield header, header, header
        return
    shared = dicom_sequence_item(header, "SharedFunctionalGroupsSequence") or header
    measures = dicom_sequence_item(shared, "PixelMeasuresSequence") or header
    orientation = dicom_sequence_item(shared, "PlaneOrientationSequence") or header
    values = dicom_sequence_item(shared, "PixelValueTransformationSequence") or header
    for group in groups:
        yield (
            dicom_sequence_item(group, "PixelMeasuresSequence") or measures,
            dicom_sequence_item(group, "PlaneOrientationSequence") or orientation,
            dicom_sequence_item(group, "PixelValueTransformationSequence") or values,
        )


def _plane(measures: Dataset, orientation: Dataset) -> list[float]:
    """Return the pixel spacing and orientation, which every slice of one stack must share."""
    return [
        float(value)
        for source, key in ((measures, "PixelSpacing"), (orientation, "ImageOrientationPatient"))
        for value in cast(Sequence[str | float], source.get(key) or ())
    ]


def single_slice_mm(header: Dataset) -> float | None:
    """Return the thickness of a one-slice volume, or None when its header states none.

    ITK reads only SpacingBetweenSlices, which describes a stack, and otherwise assumes 1 mm.
    """
    for key in ("SpacingBetweenSlices", "SliceThickness"):
        raw = header.get(key)
        if raw is None or not str(raw).strip():
            continue
        size = float(str(raw))
        if not math.isfinite(size) or size <= 0:
            raise ValueError(f"Invalid DICOM {key}")
        return size
    return None


@dataclass(frozen=True, slots=True)
class _DecodePlan:
    """What the headers of a series say about its decoded volume."""

    positions: list[tuple[float, float, float]]
    # SimpleITK type to request, or None to keep the type that ITK takes from the first file.
    voxel_type: str | None
    # Thickness of a volume that has only one slice.
    single_slice_mm: float | None


def _admit_dicom_decode(files: tuple[str, ...], *, to_suv: bool) -> _DecodePlan:
    """Bound decoded pixels and check slice geometry in a single pass per DICOM file.

    ITK takes the voxel type from the first file. It must also hold the values of files with
    another scale, sign or number of stored bits.
    """
    from pydicom.errors import InvalidDicomError
    from pydicom.filereader import dcmread

    decoded_bytes = voxels = allocated_bits = 0
    budget = volume_budget_bytes()
    positions: list[tuple[float, float, float]] = []
    thickness: float | None = None
    plane: list[float] | None = None
    scales: set[tuple[float, float]] = set()
    ranges: set[tuple[float, float]] = set()
    for name in files:
        try:
            header = dcmread(name, specific_tags=_DECODE_TAGS, stop_before_pixels=True)
        except InvalidDicomError as error:
            raise ValueError(f"Cannot read DICOM header: {name}") from error
        refuse_inverted(header)
        rows = _dicom_integer(header, "Rows", "rows")
        columns = _dicom_integer(header, "Columns", "columns")
        frames = _dicom_integer(header, "NumberOfFrames", "number of frames", default=1)
        samples = _dicom_integer(header, "SamplesPerPixel", "samples per pixel", default=1)
        bits = _dicom_integer(header, "BitsAllocated", "bits allocated")
        if rows > MAX_SPATIAL_AXIS or columns > MAX_SPATIAL_AXIS:
            raise ValueError(
                f"DICOM spatial axes are limited to {MAX_SPATIAL_AXIS}; got {rows}x{columns}"
            )
        voxels += rows * columns * frames * samples
        decoded_bytes += rows * columns * frames * samples * ((bits + 7) // 8)
        if budget is not None and decoded_bytes > budget:
            check_budget("DICOM series", decoded_bytes)
        if len(files) > 1 or frames > 1:
            positions.extend(_dicom_positions(header, frames))
        frame_scales: set[tuple[float, float]] = set()
        for measures, orientation, values in _frame_headers(header):
            current = _plane(measures, orientation)
            if plane is None:
                plane = current
            if len(current) != len(plane) or any(
                not math.isclose(a, b, abs_tol=_PLANE_ATOL, rel_tol=0)
                for a, b in zip(current, plane, strict=True)
            ):
                raise ValueError(
                    "PixelSpacing or ImageOrientationPatient varies between DICOM slices"
                )
            if len(files) == frames == 1:
                thickness = single_slice_mm(measures)
            frame_scales.add(_rescale(values))
        if len(frame_scales) != 1:
            raise ValueError("DICOM frames have different rescale slopes or intercepts")
        slope, intercept = frame_scales.pop()
        scales.add((slope, intercept))
        ranges.add(_rescaled_range(header, slope, intercept))
        allocated_bits = max(allocated_bits, bits)
    if to_suv:
        voxel_type, size = "sitkFloat32", 4
    elif scales == {(1.0, 0.0)} and len(ranges) == 1:
        return _DecodePlan(positions, None, thickness)
    else:
        voxel_type, size = _shared_voxel_type(ranges, scales, allocated_bits)
    check_budget("DICOM series", voxels * size)
    return _DecodePlan(positions, voxel_type, thickness)


def _write_dicom_nifti(
    image: SimpleITK.Image, destination: Path, description: str | None = None,
) -> None:
    """Write a 3D/4D scalar SimpleITK image as NIfTI via parallel gzip with exact LPS->RAS."""
    import SimpleITK as sitk

    sitk_image = cast(_SitkArrayImage, image)
    dim = sitk_image.GetDimension()
    if sitk_image.GetNumberOfComponentsPerPixel() != 1 or dim not in (3, 4):
        sitk.WriteImage(image, str(destination))
        return
    try:
        import nibabel as nib
        import numpy as np
        from medmlx_core.volumes import NiftiHeader, save_nifti, set_spatial_forms
    except ImportError as error:
        raise ImportError(_MISSING.format(name="nibabel", extra="dicom")) from error

    # SimpleITK yields (z, y, x) or (t, z, y, x) C-order; reversing axes gives zero-copy F-order.
    view = cast(_SitkArrayModule, sitk).GetArrayViewFromImage(image)
    data = np.transpose(view, (2, 1, 0)) if dim == 3 else np.transpose(view, (3, 2, 1, 0))
    origin = np.array(sitk_image.GetOrigin()[:3], dtype=np.float64)
    spacing = np.array(sitk_image.GetSpacing()[:3], dtype=np.float64)
    direction = np.array(sitk_image.GetDirection(), dtype=np.float64).reshape(dim, dim)[:3, :3]
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = direction * spacing[None, :]
    affine[:3, 3] = origin
    # Convert ITK LPS physical coordinates to NIfTI RAS coordinates.
    affine[0, :] *= -1.0
    affine[1, :] *= -1.0
    nifti = nib.Nifti1Image(data, affine)
    nifti.header.set_data_dtype(data.dtype)
    nifti.header.set_xyzt_units("mm")
    if description is not None:
        nifti.header["descrip"] = description
    if dim == 4:
        cast(_Nifti4DHeader, nifti.header).set_zooms(
            tuple(float(size) for size in sitk_image.GetSpacing()[:4])
        )
    set_spatial_forms(cast(NiftiHeader, nifti.header), affine)
    save_nifti(nifti, destination)


def _check_slice_positions(
    image: SimpleITK.Image, positions: list[tuple[float, float, float]],
) -> None:
    """Compare source LPS positions with the actual regular grid before publishing it."""
    if not positions:  # One single-frame instance has no interslice spacing.
        return
    size = image.GetSize()
    if len(size) not in (3, 4) or math.prod(size[2:]) != len(positions):
        raise ValueError("DICOM slice count differs from the output grid")
    for ordinal, origin in enumerate(positions):
        # ITK stacks 2D instances along z and 3D instances along a fourth axis.
        volume, z = divmod(ordinal, size[2])
        index = (0, 0, z, volume) if len(size) == 4 else (0, 0, z)
        predicted = image.TransformIndexToPhysicalPoint(index)[:3]
        shift = math.dist(origin, predicted)
        # Allow decimal rounding in patient coordinates (one micron).
        if not math.isfinite(shift) or shift > 0.001:
            raise ValueError(
                f"DICOM slice position differs from the output grid by {shift:g} mm "
                f"at index {index}; conversion requires uniform slice spacing"
            )


def list_dicom_series(
    directory: str | Path, *, root: str | Path | None = None, recursive: bool = False,
) -> list[DicomSeries]:
    """List series in a folder (or nested folders when ``recursive=True``) for model discovery.

    Each row includes the original modality, a normalized image_input when usable,
    and review notes for conflicting, unsupported or incomplete headers. Recursive
    listings also include each series's ``folder`` and renumber ``suggested_path``
    across all folders. No pixel data is decoded. Pass these rows to
    list_models(dicom_series=...).

    Raises:
        NotADirectoryError: ``directory`` is not a folder.
        ValueError: The folder holds a device or pipe, or a series cannot be read.
        ImportError: SimpleITK is not installed.
    """
    if recursive:
        from medmlx.dicom_cohort import list_series

        return list_series(directory, root=root)
    from medmlx.dicom_inputs import inspect_series

    folder = resolve_path(directory, root)
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    _admit_dicom_directory(folder)
    reader = _series_reader()
    series = reader.GetGDCMSeriesIDs(str(folder))
    result: list[DicomSeries] = []
    for uid in sorted(series):
        files = reader.GetGDCMSeriesFileNames(str(folder), uid)
        _admit_dicom_files(files)
        result.append(inspect_series(_series_info(uid, files), files, len(result) + 1))
    return result


def select_dicom_series(
    folder: Path, series_uid: str | None = None,
) -> tuple[str, tuple[str, ...], DicomHeader, list[str]]:
    """Admit ``folder`` and select one bounded DICOM image series via GDCM."""
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    _admit_dicom_directory(folder)
    reader = _series_reader()
    series = reader.GetGDCMSeriesIDs(str(folder))
    if not series:
        raise ValueError(f"No DICOM series in {folder}")
    ordered_series = sorted(series)
    if series_uid is None:
        if len(ordered_series) > 1:
            raise ValueError(
                f"{len(ordered_series)} series in {folder}; choose one series_uid: "
                + ", ".join(ordered_series)
            )
        series_uid = ordered_series[0]
    if series_uid not in series:
        raise ValueError(f"Unknown series_uid {series_uid}")
    files = reader.GetGDCMSeriesFileNames(str(folder), series_uid)
    _admit_dicom_files(files)
    info = _series_info(series_uid, files)
    modality = info["modality"]
    if modality in _NOT_IMAGES:
        raise ValueError(
            f"Series {series_uid} is a {modality} object, not an image; "
            "choose an image series from list_dicom_series"
        )
    return series_uid, files, info, ordered_series


def check_dicom_pairing(sources: list[tuple[str, str]]) -> None:
    """Compare selected series in one process without returning any patient identifiers."""
    from medmlx.dicom_inputs import inspect_series, require_same_patient

    patient_ids: set[str] = set()
    for folder, uid in sources:
        _, files, info, ordered = select_dicom_series(Path(folder), uid)
        row = inspect_series(info, files, ordered.index(uid) + 1, patient_ids=patient_ids)
        if row["image_input"] is None:
            raise ValueError("; ".join(row["review"]))
    require_same_patient(patient_ids)


def _pet_scale(files: tuple[str, ...], pet_units: PetUnits) -> tuple[str, SuvScale | None]:
    """Return the units a converted PET series will have and the scale to reach them.

    Unconfirmed SUV, which only ``pet_units="source"`` lets through, is not called SUV.
    """
    from pydicom.filereader import dcmread

    headers = [
        dcmread(name, specific_tags=["Units", "SUVType", "RescaleSlope"], stop_before_pixels=True)
        for name in files
    ]
    units = stored_units(headers[0])
    if any(stored_units(header) != units for header in headers):
        raise ValueError("PET units differ between the files of this series")
    # In a series already in SUV, a file without a slope needs none.
    if units != "SUV" and len({bool(header.get("RescaleSlope")) for header in headers}) > 1:
        raise ValueError("RescaleSlope is missing or zero in some files of this PET series")
    try:
        if units == "SUV":
            require_suv_pixels(files)
            return units, None
        return (units, None) if pet_units == "source" else ("SUV", suv_scale(files))
    except ValueError as error:
        if pet_units == "source":
            return _UNCONFIRMED_SUV, None
        raise _not_suv(error) from error


def _not_suv(error: ValueError) -> ValueError:
    return ValueError(
        f"Cannot convert this PET series to SUV: {error}. Pass pet_units='source' "
        "(--pet-units source) to keep the stored values"
    )


def convert_dicom(
    directory: str | Path, output_path: str | Path, *, series_uid: str | None = None,
    root: str | Path | None = None, expected_series: DicomSeries | None = None,
    pet_units: PetUnits = "suv",
) -> ConvertedSeries:
    """Write one DICOM series as NIfTI, keeping its geometry and rescaled values (HU for CT).

    PET stored in Bq/mL is scaled to body-weight SUV from the dose, injection time, tracer
    half-life and patient weight in its headers. PET that cannot be scaled is refused, since
    models trained on SUV would read other values without an error. ``pet_units="source"``
    keeps the stored values of any PET series.

    With one series in the folder ``series_uid`` may be omitted. The output name
    must end in ``.nii.gz`` or ``.nii``; a completed temporary file is published
    without replacing an existing file, including one created during conversion.
    For stacks, each source slice must have a patient position within 0.001 mm
    of its output grid point. Multiframe instances need per-frame positions.
    Pass the discovery row as ``expected_series`` to recheck the selected
    acquisition and grid against the exact file list sent to the decoder.

    Raises:
        NotADirectoryError: ``directory`` is not a folder.
        ValueError: No series, several series without ``series_uid``, an unknown
            UID, a series that is not an image (such as SEG or RTSTRUCT), or a
            non-NIfTI output name, PET without the headers for SUV, or medical data
            outside the supported policy.
        FileExistsError: ``output_path`` already exists.
        ImportError: SimpleITK is not installed.
    """
    if pet_units not in ("suv", "source"):
        raise ValueError("pet_units must be 'suv' or 'source'")
    folder = resolve_path(directory, root)
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    target = resolve_path(output_path, root)
    if not target.name.lower().endswith((".nii", ".nii.gz")):
        raise ValueError("output_path must end in .nii or .nii.gz")
    if target.exists():
        raise FileExistsError(target)
    series_uid, files, info, ordered_series = select_dicom_series(folder, series_uid)
    if expected_series is not None:
        from medmlx.dicom_inputs import inspect_series

        current = inspect_series(
            info, files, ordered_series.index(series_uid) + 1,
            selected=expected_series["image_input"] is not None,
        )
        # A row's folder and proposed file name depend on how it was listed, not on the scan.
        listing_keys = ("folder", "suggested_path")
        if (
            {key: value for key, value in current.items() if key not in listing_keys}
            != {key: value for key, value in expected_series.items() if key not in listing_keys}
        ):
            raise ValueError(f"Series {series_uid} changed after discovery")
    modality = info["modality"]
    units, scale = _pet_scale(files, pet_units) if modality == "PT" else (None, None)
    plan = _admit_dicom_decode(files, to_suv=scale is not None)
    reader = _series_reader()
    reader.SetFileNames(files)
    if plan.voxel_type is not None:
        import SimpleITK as sitk

        reader.SetOutputPixelType(cast(int, getattr(sitk, plan.voxel_type)))
    image = reader.Execute()
    _check_slice_positions(image, plan.positions)
    if plan.single_slice_mm is not None:
        columns_mm, rows_mm, _, *rest = image.GetSpacing()
        image.SetSpacing((columns_mm, rows_mm, plan.single_slice_mm, *rest))
    volume = cast(_SitkArrayImage, image)
    if volume.GetDimension() == 4 and image.GetSize()[3] == 1:
        # ITK reads one multiframe instance as (x, y, z, 1); publish it as 3D.
        image = volume[:, :, :, 0]
    del volume
    if units == "SUV":
        import numpy as np
        import SimpleITK as sitk

        if scale is not None:
            image = sitk.Multiply(image, scale.factor)
        pixels = cast(_SitkArrayModule, sitk).GetArrayViewFromImage(image)
        peak = float(np.fmax.reduce(pixels, axis=None, initial=0.0))
        try:
            require_plausible_suv(peak)
        except ValueError as error:
            if pet_units == "suv":
                raise _not_suv(error) from error
            units = _UNCONFIRMED_SUV
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".medmlx-dicom-", dir=target.parent) as staging:
        temporary = Path(staging) / target.name
        _write_dicom_nifti(image, temporary, None if units is None else nifti_label(units))
        check_budget("Converted", temporary.stat().st_size, what="NIfTI")
        publish_new(temporary, target)
    result: ConvertedSeries = {
        "output_path": target.as_posix(), "series_uid": series_uid,
        "modality": modality, "description": info["description"],
        "shape": [int(size) for size in image.GetSize()],
        "spacing_mm": [float(size) for size in image.GetSpacing()],
    }
    if units is not None:
        result["units"] = units
    if scale is not None:
        result["suv_factor"], result["decay_seconds"] = scale.factor, scale.decay_seconds
    return result


__all__ = ["convert_dicom", "list_dicom_series", "preview_with_summary", "summarize_output"]
