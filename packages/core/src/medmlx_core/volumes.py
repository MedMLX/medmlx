"""Read 3D NIfTI volumes under one admission policy and write masks on their grid.

``read_volume`` is the single reader for model inputs: it rejects anything that is
not a real, finite, three-dimensional NIfTI-1 or NIfTI-2 volume on a valid
millimeter grid, and reports the header geometry that callers need for MONAI-style
header correction, resampling and writing. ``save_nifti`` streams array-backed
``.nii.gz`` files as a single gzip member using parallel deflate, ``write_volume``
writes a new NIfTI-1 file and ``write_like`` writes on a reference volume's grid
with its header. Both writers write straight to ``path``; the runner passes a
private staging path from ``medmlx_core.files.publish``, which handles overwrite
and atomic replacement.

nibabel is imported inside the functions, so importing this module needs neither
nibabel nor MLX. The typed protocols below are the only nibabel typing any runtime
needs.
"""

from __future__ import annotations

import gzip
import io
import math
import os
import struct
import sys
import zlib
from collections import deque
from collections.abc import Buffer, Generator, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib import import_module
from math import prod
from pathlib import Path
from typing import BinaryIO, Protocol, cast, overload, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from medmlx_core.budget import check_budget, volume_budget_bytes
from medmlx_core.errors import InvalidInputError, MissingDependencyError
from medmlx_core.files import PathLike, input_file
from medmlx_core.typing import HostArray

type Float64Array = NDArray[np.float64]
# Stored voxel types the reader admits: real integers and floating point.
type StoredScalar = np.integer | np.floating

# NIfTI spatial unit code (low three bits of ``xyzt_units``) -> millimeters per unit.
# 0 is unspecified, taken as millimeters; 1 is meter, 2 millimeter, 3 micron.
_UNIT_TO_MM = {0: 1.0, 1: 1000.0, 2: 1.0, 3: 0.001}
_DEFLATE_CHUNK = 1 << 20
_DEFLATE_WINDOW = 1 << 15
# Every CPU: deflate chunks and strip copies are independent of the worker count, and
# 18 workers wrote a float32 CT 1.75x faster than 8 on an 18-core M5 Max (perfkit).
_VOLUME_WORKERS = os.cpu_count() or 1
_WRITE_SLAB_BYTES = 16 << 20
_READ_SLAB_BYTES = 4 << 20
_READ_CHUNK_BYTES = 512 << 10
_NIFTI1_MAGIC = b"n+1\x00"
_NIFTI2_MAGIC = b"n+2\x00\r\n\x1a\n"
# Format safeguards against malformed or hostile headers. Decoded size is
# admitted against ``medmlx_core.budget``, which scales with host memory.
MAX_NIFTI_AXIS = 32767
_MAX_NIFTI_AXIS = MAX_NIFTI_AXIS
_MAX_NIFTI_HEADER_BYTES = 16 << 20
_MAX_NIFTI_COMPRESSION_RATIO = 2048
# Strict readers compare coded qform and sform rows to about this tolerance.
_QFORM_TOLERANCE_MM = 1e-5

type _NiftiStream = gzip.GzipFile | io.BufferedReader


@runtime_checkable
class NiftiHeader(Protocol):
    """The nibabel NIfTI header calls used here; treat an instance as read-only.

    ``header[name]`` returns the named NIfTI field (``"descrip"``, ``"intent_code"``,
    ``"pixdim"``, ...) as an array, in the header's own units.
    """

    def __getitem__(self, key: str) -> HostArray:
        """Return a named header field."""
        ...

    def __setitem__(self, key: str, value: HostArray) -> None:
        """Set a named header field."""
        ...

    @classmethod
    def from_fileobj(
        cls, fileobj: BinaryIO, endianness: str | None = None, check: bool = True,
    ) -> NiftiHeader:
        """Parse a NIfTI header and extensions from a binary stream."""
        ...

    def copy(self) -> NiftiHeader:
        """Return an independent copy with every field and extension."""
        ...

    def get_data_shape(self) -> tuple[int, ...]:
        """Return the stored array shape."""
        ...

    def get_data_dtype(self) -> np.dtype[np.generic]:
        """Return the stored voxel dtype."""
        ...

    def get_data_offset(self) -> int:
        """Return the byte offset to the start of voxel data."""
        ...

    def get_slope_inter(self) -> tuple[float | None, float | None]:
        """Return intensity scaling slope and intercept, or (None, None)."""
        ...

    def set_data_dtype(self, datatype: type[np.generic]) -> None:
        """Set the dtype voxels are written with."""
        ...

    def set_slope_inter(self, slope: float | None, inter: float | None = None) -> None:
        """Set the intensity scaling slope and intercept."""
        ...

    def write_to(self, fileobj: io.IOBase | BinaryIO) -> None:
        """Serialize the header and any extensions to ``fileobj``."""
        ...

    def get_zooms(self) -> tuple[float, ...]:
        """Return the voxel sizes in the header's spatial unit."""
        ...

    def get_sform(self, coded: bool = False) -> Float64Array:
        """Return the sform matrix, whatever its code."""
        ...

    def get_qform(self, coded: bool = False) -> Float64Array:
        """Return the qform matrix, whatever its code."""
        ...

    def get_best_affine(self) -> Float64Array:
        """Return the sform if coded, else the qform if coded, else the zoom grid."""
        ...

    def set_sform(self, affine: Float64Array, code: int) -> None:
        """Store an sform and its code."""
        ...

    def set_qform(self, affine: Float64Array, code: int) -> None:
        """Store a qform (shear removed) and its code."""
        ...

    def set_xyzt_units(self, xyz: str) -> None:
        """Set the spatial unit by name."""
        ...


class _NiftiImageWriter(Protocol):
    @property
    def header(self) -> object: ...
    @property
    def dataobj(self) -> object: ...
    def to_filename(self, filename: Path) -> None: ...
    def to_stream(self, io_obj: io.IOBase) -> None: ...
    def set_filename(self, filename: str) -> None: ...


@runtime_checkable
class _Image(Protocol):
    header: NiftiHeader
    dataobj: object
    affine: Float64Array

    def __init__(
        self, dataobj: HostArray, affine: Float64Array, header: NiftiHeader | None = None,
        *, dtype: type[np.generic] | None = None,
    ) -> None: ...
    def to_filename(self, filename: Path) -> None: ...
    def to_stream(self, io_obj: io.IOBase) -> None: ...
    def set_filename(self, filename: str) -> None: ...


class _Nibabel(Protocol):
    Nifti1Image: type[_Image]
    Nifti2Image: type[_Image]
    Nifti1Header: type[NiftiHeader]
    Nifti2Header: type[NiftiHeader]

    def load(self, filename: str) -> object: ...


@dataclass(frozen=True, eq=False)
class Volume[S: np.generic]:
    """A 3D NIfTI volume with the geometry its header carries.

    Attributes:
        data: Voxels in file axis order ``(i, j, k)`` with the header's slope and
            intercept applied. No reorientation or resampling.
        affine: Float64 4x4 voxel-to-world matrix in millimeters, as nibabel selects
            it (sform if its code is nonzero, else qform if its code is nonzero,
            else the zoom grid), with its first three rows scaled when the header
            spatial unit is meter or micron.
        path: The file read.
        zooms: Voxel sizes ``(i, j, k)`` in millimeters, finite and positive.
        sform: The header's sform, 4x4, in millimeters, whatever its code.
        sform_code: NIfTI ``sform_code``; 0 means the sform is unset.
        qform: The header's qform, 4x4, in millimeters, whatever its code.
        qform_code: NIfTI ``qform_code``; 0 means the qform is unset.
        header: The source header in its own units, for ``write_like`` and for
            fields not listed here. Do not modify it.
    """

    data: NDArray[S]
    affine: Float64Array
    path: Path
    zooms: tuple[float, float, float]
    sform: Float64Array
    sform_code: int
    qform: Float64Array
    qform_code: int
    header: NiftiHeader


@overload
def read_volume(
    path: PathLike, *, role: str = ..., allow_singleton_channel: bool = ...
) -> Volume[np.float32]: ...
@overload
def read_volume(
    path: PathLike, *, role: str = ..., dtype: type[np.float32], allow_singleton_channel: bool = ...
) -> Volume[np.float32]: ...
@overload
def read_volume(
    path: PathLike, *, role: str = ..., dtype: type[np.float64], allow_singleton_channel: bool = ...
) -> Volume[np.float64]: ...
@overload
def read_volume(
    path: PathLike, *, role: str = ..., dtype: None, allow_singleton_channel: bool = ...
) -> Volume[StoredScalar]: ...
def read_volume(
    path: PathLike,
    *,
    role: str = "image_path",
    dtype: type[np.float32] | type[np.float64] | None = np.float32,
    allow_singleton_channel: bool = False,
) -> Volume[np.float32] | Volume[np.float64] | Volume[StoredScalar]:
    """Read a 3D NIfTI-1 or NIfTI-2 volume, admitting only valid model input.

    Args:
        path: The ``.nii`` or ``.nii.gz`` file.
        role: Names the input in every error message, for example ``"image_path"``.
        allow_singleton_channel: Accept a fourth axis of length one and return its 3D volume.
        dtype: ``np.float32`` (default) or ``np.float64`` returns a writable,
            C-contiguous array of that type. ``None`` returns NiBabel's decoded dtype
            in file storage order, preserving integer labels for unscaled masks.
            Every slab is validated before the volume is returned.

    Returns:
        The voxels and header geometry; see ``Volume``. The affine and zooms are in
        millimeters: spatial unit meter or micron is converted and unspecified is
        taken as millimeter.

    Raises:
        MissingDependencyError: nibabel is not installed.
        InvalidInputError: The file is missing or unreadable, is not NIfTI-1 or
            NIfTI-2, is not a nonempty 3D volume of real integer or floating-point
            voxels, has an axis longer than 32767, needs more decoded memory than
            ``medmlx_core.budget.volume_budget_bytes()``, exceeds the gzip
            compression-ratio limit, contains NaN or infinity, has voxels outside
            the float32 range when ``dtype`` is ``np.float32``, has a spatial unit
            other than unspecified, meter, millimeter or micron, has an affine that
            is not finite with last row ``0 0 0 1`` and an invertible 3x3 block, or
            has zooms that are not finite and positive. Every message starts with
            ``role``.
    """
    file = input_file(role, path)
    with _open_admitted(
        file, role=role, dtype=dtype, allow_singleton_channel=allow_singleton_channel,
    ) as (stream, admitted):
        try:
            values = _read_voxels(
                stream,
                shape=admitted.shape,
                stored_dtype=admitted.stored_dtype,
                slope=admitted.slope,
                inter=admitted.inter,
                role=role,
                dtype=dtype,
                compressed=admitted.compressed,
                offset=admitted.offset,
            )
        except InvalidInputError:
            raise
        except _READ_ERRORS as error:
            raise InvalidInputError(f"{role} voxels cannot be read: {file}: {error}") from error
    return Volume(
        data=values,
        affine=admitted.affine,
        path=file,
        zooms=admitted.zooms,
        sform=admitted.sform,
        sform_code=int(admitted.header["sform_code"]),
        qform=admitted.qform,
        qform_code=int(admitted.header["qform_code"]),
        header=admitted.header,
    )


@dataclass(frozen=True, eq=False)
class VolumeInfo:
    """What ``read_volume`` would return, from the header alone.

    Attributes:
        path: The file inspected.
        shape: The 3D voxel shape ``(i, j, k)``.
        stored_dtype: The voxel type stored in the file.
        decoded_bytes: The peak bytes ``read_volume`` allocates with this ``dtype``,
            the figure admitted against ``medmlx_core.budget``.
        affine: As ``Volume.affine``, in millimeters.
        zooms: As ``Volume.zooms``, in millimeters.
        sform_code: NIfTI ``sform_code``.
        qform_code: NIfTI ``qform_code``.
    """

    path: Path
    shape: tuple[int, int, int]
    stored_dtype: np.dtype[StoredScalar]
    decoded_bytes: int
    affine: Float64Array
    zooms: tuple[float, float, float]
    sform_code: int
    qform_code: int


def inspect_volume(
    path: PathLike,
    *,
    role: str = "image_path",
    dtype: type[np.float32] | type[np.float64] | None = np.float32,
    allow_singleton_channel: bool = False,
) -> VolumeInfo:
    """Run every ``read_volume`` admission check that the header decides, without voxels.

    Preflight and readiness checks call this so they accept exactly the files the
    runtimes' reader accepts: container, NIfTI version, 3D shape, voxel type,
    axis length, decoded size against the memory budget, gzip ratio, spatial unit,
    affine and zooms. Only voxel values (non-finite, out of float32 range) and
    truncated gzip data are left for ``read_volume``; a plain ``.nii`` is also
    checked for its full voxel payload. Arguments match ``read_volume``.

    Raises:
        MissingDependencyError: nibabel is not installed.
        InvalidInputError: As ``read_volume``, for every header-decidable reason.
    """
    file = input_file(role, path)
    with _open_admitted(
        file, role=role, dtype=dtype, allow_singleton_channel=allow_singleton_channel,
    ) as (stream, admitted):
        if not admitted.compressed:
            remaining = os.fstat(stream.fileno()).st_size - stream.tell()
            if remaining < prod(admitted.shape) * admitted.stored_dtype.itemsize:
                raise InvalidInputError(
                    f"{role} voxels cannot be read: {file}: Incomplete NIfTI voxel data"
                )
    return VolumeInfo(
        path=file,
        shape=admitted.shape,
        stored_dtype=admitted.stored_dtype,
        decoded_bytes=admitted.decoded_bytes,
        affine=admitted.affine,
        zooms=admitted.zooms,
        sform_code=int(admitted.header["sform_code"]),
        qform_code=int(admitted.header["qform_code"]),
    )


_READ_ERRORS: tuple[type[Exception], ...] = (
    OSError, EOFError, OverflowError, ValueError, zlib.error,
)


@dataclass(frozen=True, eq=False)
class _Admitted:
    header: NiftiHeader
    shape: tuple[int, int, int]
    stored_dtype: np.dtype[StoredScalar]
    slope: float
    inter: float
    offset: int
    compressed: bool
    decoded_bytes: int
    affine: Float64Array
    zooms: tuple[float, float, float]
    sform: Float64Array
    qform: Float64Array


@contextmanager
def _open_admitted(
    file: Path,
    *,
    role: str,
    dtype: type[np.float32] | type[np.float64] | None,
    allow_singleton_channel: bool,
) -> Generator[tuple[_NiftiStream, _Admitted]]:
    """Open ``file``, admit its header and yield the stream positioned at the voxels."""
    nib = _nibabel()
    from nibabel.filebasedimages import ImageFileError
    from nibabel.spatialimages import HeaderDataError

    read_errors = (*_READ_ERRORS, ImageFileError)
    try:
        compressed_bytes = _compressed_nifti_bytes(role, file)
    except OSError as error:
        raise InvalidInputError(f"{role} is not a readable NIfTI file: {file}: {error}") from error
    compressed = compressed_bytes is not None
    try:
        with gzip.open(file, "rb") if compressed else file.open("rb") as stream:
            try:
                header = _read_nifti_header(nib, stream, role=role, file=file)
                slope_raw, inter_raw = header.get_slope_inter()
                offset = int(header.get_data_offset())
            except InvalidInputError:
                raise
            except (*read_errors, HeaderDataError) as error:
                raise InvalidInputError(
                    f"{role} is not a readable NIfTI file: {file}: {error}"
                ) from error

            shape = header.get_data_shape()
            singleton_channel = allow_singleton_channel and len(shape) == 4 and shape[-1] == 1
            if (len(shape) != 3 and not singleton_channel) or min(shape) < 1:
                raise InvalidInputError(f"{role} must be a nonempty 3D volume; got shape {shape}")
            stored_dtype = header.get_data_dtype()
            if stored_dtype.kind not in "iuf":
                raise InvalidInputError(
                    f"{role} must contain real integer or floating-point voxels"
                )
            slope = 1.0 if slope_raw is None else float(slope_raw)
            inter = 0.0 if inter_raw is None else float(inter_raw)
            decoded_bytes = _validate_nifti_size(
                role, shape, stored_dtype, dtype, compressed_bytes,
                offset=offset, slope=slope, inter=inter,
            )
            unit_code = int(header["xyzt_units"]) & 0x07
            if unit_code not in _UNIT_TO_MM:
                raise InvalidInputError(
                    f"{role} spatial unit code {unit_code} is not unspecified, meter, "
                    "millimeter or micron"
                )
            scale = _UNIT_TO_MM[unit_code]

            try:
                with np.errstate(over="raise", invalid="raise"):
                    affine = np.array(header.get_best_affine(), dtype=np.float64)
                    sform = header.get_sform(coded=False).astype(np.float64)
                    qform = header.get_qform(coded=False).astype(np.float64)
                    affine[:3] *= scale
                    zooms = np.asarray(header.get_zooms()[:3], dtype=np.float64) * scale
            except (FloatingPointError, HeaderDataError, ValueError) as error:
                raise InvalidInputError(f"{role} has invalid geometry in millimeters") from error
            _validate_affine(affine, role)
            if zooms.shape != (3,) or not np.isfinite(zooms).all() or (zooms <= 0.0).any():
                raise InvalidInputError(f"{role} voxel sizes must be finite and positive")
            # An uncoded form can contain arbitrary offsets. Only the grid selected
            # by the reader (or subsequently selected by MONAI) determines admission.
            sform[:3] *= scale
            qform[:3] *= scale
            yield stream, _Admitted(
                header=header,
                shape=(int(shape[0]), int(shape[1]), int(shape[2])),
                stored_dtype=cast(np.dtype[StoredScalar], stored_dtype),
                slope=slope,
                inter=inter,
                offset=offset,
                compressed=compressed,
                decoded_bytes=decoded_bytes,
                affine=affine,
                zooms=(float(zooms[0]), float(zooms[1]), float(zooms[2])),
                sform=sform,
                qform=qform,
            )
    except OSError as error:
        raise InvalidInputError(f"{role} is not a readable NIfTI file: {file}: {error}") from error


def _read_exact(stream: _NiftiStream, size: int) -> bytes:
    """Read up to ``size`` bytes from ``stream``, handling short reads."""
    if size <= 0:
        return b""
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        piece = stream.read(remaining)
        if not piece:
            break
        chunks.append(piece)
        remaining -= len(piece)
    return b"".join(chunks)


def _read_nifti_header(
    nib: _Nibabel, stream: _NiftiStream, *, role: str, file: Path,
) -> NiftiHeader:
    """Read one single-file header, leaving the stream at the first voxel."""
    fixed = _read_exact(stream, 348)
    if len(fixed) < 348:
        raise ValueError("File is smaller than a NIfTI header")
    header_cls: type[NiftiHeader] | None = None
    raw_offset: float | None = None
    for endian in ("<", ">"):
        size = int(struct.unpack_from(endian + "i", fixed)[0])
        if size == 348:
            if fixed[344:348] != _NIFTI1_MAGIC:
                raise InvalidInputError(f"{role} must be a NIfTI-1 or NIfTI-2 file: {file}")
            raw_offset = float(struct.unpack_from(endian + "f", fixed, 108)[0])
            header_cls = nib.Nifti1Header
            break
        if size == 540:
            fixed += _read_exact(stream, 540 - 348)
            if len(fixed) < 540:
                raise ValueError("File is smaller than a NIfTI-2 header")
            if fixed[4:12] != _NIFTI2_MAGIC:
                raise InvalidInputError(f"{role} must be a NIfTI-1 or NIfTI-2 file: {file}")
            raw_offset = float(struct.unpack_from(endian + "q", fixed, 168)[0])
            header_cls = nib.Nifti2Header
            break
    if header_cls is None or raw_offset is None:
        raise InvalidInputError(f"{role} must be a NIfTI-1 or NIfTI-2 file: {file}")
    if not math.isfinite(raw_offset) or not 0 <= raw_offset <= _MAX_NIFTI_HEADER_BYTES:
        raise ValueError("NIfTI extension region exceeds the header limit")
    minimum = len(fixed) + 4
    if not raw_offset.is_integer() or 0 < raw_offset < minimum:
        raise ValueError(f"NIfTI voxel offset must be zero or a whole byte position >= {minimum}")
    # A zero offset is the default. Single-file voxels always follow the fixed
    # header and four flag bytes, even when the stored offset says zero.
    header_end = int(raw_offset) or minimum
    header_buf = fixed + _read_exact(stream, header_end - len(fixed))
    if len(header_buf) != header_end:
        raise EOFError("Incomplete NIfTI header padding")
    if header_buf[len(fixed)] and header_end - minimum < 16:
        raise ValueError("NIfTI voxel offset leaves no room for the declared extension")
    header = header_cls.from_fileobj(io.BytesIO(header_buf), check=True)
    if raw_offset == 0:
        header["vox_offset"] = np.asarray(header_end)
    return header


def _compressed_nifti_bytes(role: str, file: Path) -> int | None:
    """Admit only the documented containers; return the gzip size for the ratio check."""
    name = file.name.lower()
    if name.endswith(".nii"):
        return None
    if not name.endswith(".nii.gz"):
        raise InvalidInputError(f"{role} must use a .nii or .nii.gz file: {file}")
    return file.stat().st_size


def _validate_nifti_size(
    role: str,
    shape: tuple[int, ...],
    stored_dtype: np.dtype[np.generic],
    dtype: type[np.float32] | type[np.float64] | None,
    compressed_bytes: int | None,
    *,
    offset: int,
    slope: float,
    inter: float,
) -> int:
    """Bound header-declared parser work; return the decoded peak in bytes."""
    spatial_shape = shape[:3]
    if max(spatial_shape) > _MAX_NIFTI_AXIS:
        raise InvalidInputError(
            f"{role} axis length exceeds {_MAX_NIFTI_AXIS}; got shape {shape}"
        )
    voxel_count = prod(spatial_shape)
    stored_bytes = voxel_count * stored_dtype.itemsize
    result_itemsize = stored_dtype.itemsize if dtype is None else np.dtype(dtype).itemsize
    # Nibabel promotes scaled reads to float64 only when dtype is None; explicit
    # float32 casts each streamed slab before storing it in the output array.
    scaled = slope != 1.0 or inter != 0.0
    promoted_itemsize = 8 if (scaled and dtype is None) else 0
    peak_itemsize = max(stored_dtype.itemsize, result_itemsize, promoted_itemsize)
    # The stored payload never exceeds the peak, so one budget check covers both.
    decoded_bytes = voxel_count * peak_itemsize
    check_budget(role, decoded_bytes)
    if compressed_bytes is None:
        return decoded_bytes

    if offset < 0 or offset > _MAX_NIFTI_HEADER_BYTES:
        raise InvalidInputError(f"{role} has an invalid NIfTI voxel offset")
    payload_bytes = offset + stored_bytes
    if payload_bytes > compressed_bytes * _MAX_NIFTI_COMPRESSION_RATIO:
        raise InvalidInputError(
            f"{role} NIfTI compression ratio exceeds {_MAX_NIFTI_COMPRESSION_RATIO}:1"
        )
    return decoded_bytes


def _voxel_slabs(
    shape: tuple[int, ...], itemsize: int,
) -> Iterator[tuple[int, int, int, int]]:
    """Yield consecutive file-order regions, splitting a large plane at row boundaries."""
    rows = max(1, _READ_SLAB_BYTES // (shape[0] * itemsize))
    depth = max(1, rows // shape[1])
    for z in range(0, shape[2], depth):
        for y in range(0, shape[1], rows):
            yield y, z, min(rows, shape[1] - y), min(depth, shape[2] - z)


def _read_voxels(
    stream: _NiftiStream,
    *,
    shape: tuple[int, ...],
    stored_dtype: np.dtype[StoredScalar],
    slope: float,
    inter: float,
    role: str,
    dtype: type[np.float32] | type[np.float64] | None,
    compressed: bool,
    offset: int = 0,
) -> NDArray[StoredScalar]:
    """Stream file-order slabs from one open handle, overlapping decode with C-order copy."""
    from nibabel.volumeutils import apply_read_scaling

    # Check the open file, including any header extensions, before reserving the output.
    if not compressed:
        remaining = os.fstat(stream.fileno()).st_size - stream.tell()
        if remaining < prod(shape) * stored_dtype.itemsize:
            raise EOFError("Incomplete NIfTI voxel data")

    scaled = slope != 1.0 or inter != 0.0
    itemsize = max(stored_dtype.itemsize, 8 if scaled else 0)
    limit = float(np.finfo(np.float32).max)

    def store(block: NDArray[StoredScalar], target: NDArray[StoredScalar]) -> None:
        if block.dtype.kind == "f":
            low, high = float(block.min()), float(block.max())
            if not (np.isfinite(low) and np.isfinite(high)):
                raise InvalidInputError(f"{role} contains non-finite voxels")
            if dtype is np.float32 and (low < -limit or high > limit):
                raise InvalidInputError(f"{role} contains voxels outside the float32 range")
        # A plain file can supply slabs faster than a serial file-to-C-order
        # copy. For gzip the existing worker already overlaps that copy with decoding.
        if (
            not compressed and dtype is not None and not target.flags.c_contiguous
            and block.nbytes >= 1 << 20 and block.shape[0] >= 64
        ):
            _copy_strips(block, target)
        elif block is not target:
            target[...] = block

    # Unscaled storage-order data can be read straight into its final allocation.
    direct = dtype is None and not scaled
    output: NDArray[StoredScalar] | None = (
        np.empty(shape, dtype=stored_dtype, order="F") if direct else None
    )
    pending: Future[None] | None = None

    def fill(raw: memoryview) -> None:
        # Only gzip needs an intermediate buffer. Bound it independently of slab size.
        filled = 0
        while filled < len(raw):
            if compressed:
                piece = stream.read(min(_READ_CHUNK_BYTES, len(raw) - filled))
                count = len(piece)
                raw[filled : filled + count] = piece
            else:
                count = stream.readinto(raw[filled:])
            if not count:
                raise EOFError("Incomplete NIfTI voxel data")
            filled += count

    # Bound the gzip tail drained after the voxels: it allocates nothing, but a
    # hostile stream could otherwise keep the reader decompressing.
    budget = volume_budget_bytes()
    tail_limit = None if budget is None else offset + budget
    with ThreadPoolExecutor(max_workers=1) as pool:
        for y, z, height, depth in _voxel_slabs(shape, itemsize):
            section = (slice(None), slice(y, y + height), slice(z, z + depth))
            if direct:
                assert output is not None
                block = output[section]
            else:
                block = np.empty((shape[0], height, depth), dtype=stored_dtype, order="F")
            fill(memoryview(block.T).cast("B"))
            if scaled:
                # Match ArrayProxy's promotion and rounding before the requested cast.
                block = apply_read_scaling(block, slope, inter)
            if output is None:
                output = np.empty(shape, dtype=block.dtype if dtype is None else dtype,
                                  order="F" if dtype is None else "C")
            if pending is not None:
                pending.result()
            target = block if direct else output[section]
            if dtype is not None and (z + depth < shape[2] or y + height < shape[1]):
                pending = pool.submit(store, block, target)
            else:
                store(block, target)
        # A voxel read can stop before gzip checks the CRC and uncompressed length.
        while compressed and stream.read(_READ_CHUNK_BYTES):
            if tail_limit is not None and stream.tell() > tail_limit:
                raise ValueError("NIfTI data exceeds the decoded memory budget")
    assert output is not None  # Admission requires a nonempty volume.
    return output


@overload
def read_monai_volume(
    path: PathLike, *, role: str = ..., allow_singleton_channel: bool = ...
) -> Volume[np.float32]: ...
@overload
def read_monai_volume(
    path: PathLike, *, role: str = ..., dtype: type[np.float32], allow_singleton_channel: bool = ...
) -> Volume[np.float32]: ...
@overload
def read_monai_volume(
    path: PathLike, *, role: str = ..., dtype: type[np.float64], allow_singleton_channel: bool = ...
) -> Volume[np.float64]: ...
@overload
def read_monai_volume(
    path: PathLike, *, role: str = ..., dtype: None, allow_singleton_channel: bool = ...
) -> Volume[StoredScalar]: ...
def read_monai_volume(
    path: PathLike,
    *,
    role: str = "image_path",
    dtype: type[np.float32] | type[np.float64] | None = np.float32,
    allow_singleton_channel: bool = False,
) -> Volume[np.float32] | Volume[np.float64] | Volume[StoredScalar]:
    """Read a volume via ``read_volume`` and apply MONAI's ``correct_nifti_header``."""
    from medmlx_core.transforms import correct_nifti_header

    if dtype is None:
        volume = read_volume(
            path, role=role, dtype=None, allow_singleton_channel=allow_singleton_channel
        )
    elif dtype is np.float64:
        volume = read_volume(
            path, role=role, dtype=np.float64, allow_singleton_channel=allow_singleton_channel
        )
    else:
        volume = read_volume(
            path, role=role, dtype=np.float32, allow_singleton_channel=allow_singleton_channel
        )
    header_float = (
        np.float64 if isinstance(volume.header, _nibabel().Nifti2Header) else np.float32
    )
    corrected_affine, _ = correct_nifti_header(
        volume.affine,
        volume.zooms,
        volume.sform,
        volume.sform_code,
        volume.qform,
        volume.qform_code,
        header_float=header_float,
    )
    _validate_affine(corrected_affine, role)
    return replace(volume, affine=corrected_affine)


def _validate_affine(matrix: Float64Array, role: str) -> None:
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.array_equal(matrix[3], [0.0, 0.0, 0.0, 1.0])
    ):
        raise InvalidInputError(f"{role} affine must be finite with last row 0 0 0 1")
    # Rank depends on axis directions, not the ratio of voxel sizes.
    axes = matrix[:3, :3]
    scales = np.max(np.abs(axes), axis=0)
    if np.any(scales == 0) or np.linalg.matrix_rank(axes / scales) < 3:
        raise InvalidInputError(f"{role} affine must be invertible")


def set_spatial_forms(header: NiftiHeader, affine: Float64Array, code: int = 1) -> None:
    """Store ``affine`` as the coded sform, and as the coded qform when it can hold it.

    A qform is a rotation, zooms and an offset, so nibabel strips shear when it
    stores one. Coding both forms for a sheared grid would give readers two
    different grids, which strict readers reject. A sheared affine therefore
    keeps only its sform and ``qform_code`` 0; any other affine stores both
    forms with ``code``.
    """
    header.set_sform(affine, code)
    header.set_qform(affine, code)
    if not np.allclose(
        header.get_qform()[:3], header.get_sform()[:3], rtol=0.0, atol=_QFORM_TOLERANCE_MM,
    ):
        header.set_qform(affine, 0)


def write_volume(
    path: PathLike, data: HostArray, affine: Float64Array, *, dtype: type[np.generic]
) -> None:
    """Write a new NIfTI-1 file from a 3D array and a millimeter affine.

    The voxels are cast to ``dtype`` without scaling. The affine (4x4, voxel to
    world in millimeters) is written as the scanner sform (code 1). The qform also
    uses code 1 when it reproduces that grid and is uncoded for a sheared grid it
    cannot represent; see ``set_spatial_forms``. The spatial unit is millimeter and
    the time unit unspecified. A
    ``.gz`` suffix selects gzip compression. ``path`` is written directly; use a
    staging path from ``medmlx_core.files.publish`` to replace a file atomically.

    Raises:
        MissingDependencyError: nibabel is not installed.
        InvalidInputError: Invalid grid, empty or non-3D data, non-finite
            voxels, overflow or fractional values for an integer output.
    """
    nib = _nibabel()
    array = _cast_volume(data, dtype)
    matrix = np.asarray(affine, dtype=np.float64)
    _validate_affine(matrix, "Output")
    # NIfTI-1 stores the sform and voxel sizes in float32. A full-rank
    # float64 transform can become singular when stored.
    with np.errstate(over="raise"):
        try:
            stored = matrix.astype(np.float32).astype(np.float64)
            np.linalg.norm(matrix[:3, :3], axis=0).astype(np.float32)
        except FloatingPointError as error:
            raise InvalidInputError("Output affine exceeds the NIfTI-1 range") from error
    _validate_affine(stored, "Output")
    image = nib.Nifti1Image(array, matrix, dtype=dtype)
    image.header.set_xyzt_units("mm")
    set_spatial_forms(image.header, matrix)
    save_nifti(image, path)


def write_like[S: np.generic](
    path: PathLike, data: HostArray, reference: Volume[S], *, dtype: type[np.generic]
) -> None:
    """Write ``data`` on the grid of ``reference`` with the reference file's header.

    ``data`` must be 3D with the shape of ``reference.data`` and is cast to ``dtype``
    without scaling. The file takes a copy of the reference header: voxel sizes,
    spatial and temporal units, the qform and sform with their codes, description,
    intent and extensions are those of the source file, in its own units and NIfTI
    version. Only the voxel dtype and the intensity scaling are replaced. ``path`` is
    written directly; use a staging path from ``medmlx_core.files.publish`` to
    replace a file atomically.

    Raises:
        MissingDependencyError: nibabel is not installed.
        InvalidInputError: Empty, non-3D or mismatched data, non-finite voxels,
            overflow or fractional values for an integer output.
    """
    nib = _nibabel()
    array = _cast_volume(data, dtype)
    if array.shape != reference.data.shape:
        raise InvalidInputError(
            f"Output shape {array.shape} differs from the reference shape {reference.data.shape}"
        )
    header = reference.header.copy()
    header.set_data_dtype(dtype)
    image_class = nib.Nifti2Image if isinstance(header, nib.Nifti2Header) else nib.Nifti1Image
    # The image affine must be the header's own, or nibabel rewrites the forms from it.
    image = image_class(array, header.get_best_affine(), header)
    save_nifti(image, path)


def _deflate_chunk(chunk: bytearray, window: bytes, *, final: bool) -> bytes:
    """Compress a byte-aligned part of the gzip member's raw deflate stream."""
    compressor = zlib.compressobj(1, zlib.DEFLATED, -zlib.MAX_WBITS, zdict=window)
    return compressor.compress(chunk) + compressor.flush(
        zlib.Z_FINISH if final else zlib.Z_SYNC_FLUSH
    )


class _ParallelGzip(io.RawIOBase):
    """Stream one gzip member with bounded in-flight 1 MiB deflate chunks."""

    def __init__(self, stream: io.BufferedWriter, pool: ThreadPoolExecutor) -> None:
        self._stream = stream
        self._pool = pool
        self._pending: deque[Future[bytes]] = deque()
        self._buffer = bytearray()
        self._window = b""
        self._checksum = 0
        self._size = 0
        # Match NiBabel's level 1 header with zero mtime and no filename.
        stream.write(b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x04\xff")

    def writable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._size

    def seek(self, offset: int, whence: int = io.SEEK_SET, /) -> int:
        """Let NiBabel handle forward padding when a seek needs to move."""
        if whence == io.SEEK_SET and offset == self._size:
            return offset
        raise io.UnsupportedOperation("gzip writes are sequential")

    def write(self, b: Buffer, /) -> int:
        """Fill fixed-size chunks that can be compressed independently."""
        data = memoryview(b).cast("B")
        size = len(data)
        while data:
            count = min(len(data), _DEFLATE_CHUNK - len(self._buffer))
            self._buffer.extend(data[:count])
            data = data[count:]
            if len(self._buffer) == _DEFLATE_CHUNK:
                self._submit(final=False)
        self._size += size
        return size

    def _submit(self, *, final: bool) -> None:
        # Transfer ownership to the worker. Only the dictionary needs a copy.
        chunk = self._buffer
        self._buffer = bytearray()
        # The previous 32 KiB lets deflate matches cross chunk boundaries.
        self._pending.append(self._pool.submit(_deflate_chunk, chunk, self._window, final=final))
        self._window = bytes(memoryview(chunk)[-_DEFLATE_WINDOW:])
        self._checksum = zlib.crc32(chunk, self._checksum)
        if len(self._pending) == _VOLUME_WORKERS:
            self._stream.write(self._pending.popleft().result())

    def finish(self) -> None:
        """Finish the deflate stream and write its required gzip trailer."""
        self._submit(final=True)
        while self._pending:
            self._stream.write(self._pending.popleft().result())
        self._stream.write(struct.pack("<II", self._checksum, self._size & 0xFFFFFFFF))


@lru_cache(maxsize=1)
def _volume_pool(_pid: int) -> ThreadPoolExecutor:
    """Reuse workers within a process. Forked children need their own threads."""
    return ThreadPoolExecutor(max_workers=_VOLUME_WORKERS)


def _copy_strips(source: HostArray, target: HostArray) -> None:
    """Convert between file and C order in disjoint strips of 32 adjacent X voxels."""
    def copy_strip(start: int) -> None:
        target[start : start + 32] = source[start : start + 32]

    list(_volume_pool(os.getpid()).map(copy_strip, range(0, source.shape[0], 32)))


def _native_byteorder(dtype: np.dtype[np.generic]) -> bool:
    return dtype.byteorder in ("=", "|", "<" if sys.byteorder == "little" else ">")


def _can_stream_slabs(image: _NiftiImageWriter, array: HostArray) -> bool:
    """Whether ``array`` benefits from bounded slabbed C->F reorder over NiBabel's XY walk."""
    if (
        array.ndim not in (3, 4)
        or array.dtype.kind not in "iuf"
        or not array.flags.c_contiguous
        or array.flags.f_contiguous
        or array.strides[0] < 4096
        or array.nbytes < 16 << 20
        or not _native_byteorder(array.dtype)
    ):
        return False
    header = cast(NiftiHeader, image.header)
    return (
        header.get_data_dtype() == array.dtype
        and header.get_data_shape() == array.shape
        and header.get_slope_inter() in ((None, None), (1.0, 0.0))
    )


def _write_slabbed(image: _NiftiImageWriter, array: HostArray, stream: io.IOBase) -> None:
    """Write the NIfTI header once, then stream parallel-reordered F-order Z slabs."""
    header = cast(NiftiHeader, image.header).copy()
    header.set_slope_inter(1.0, 0.0)
    header.write_to(stream)
    offset = int(header.get_data_offset())
    pos = stream.tell()
    if pos < offset:
        stream.write(b"\x00" * (offset - pos))
    x_size, y_size, z_size = array.shape[:3]
    slab_depth = max(1, min(z_size, _WRITE_SLAB_BYTES // (x_size * y_size * array.dtype.itemsize)))
    buffer = np.empty((x_size, y_size, slab_depth), dtype=array.dtype, order="F")
    volumes = (array,) if array.ndim == 3 else (array[:, :, :, t] for t in range(array.shape[3]))
    for volume in volumes:
        for start in range(0, z_size, slab_depth):
            length = min(slab_depth, z_size - start)
            target = buffer[:, :, :length]
            _copy_strips(volume[:, :, start : start + length], target)
            stream.write(memoryview(target.T).cast("B"))


def save_nifti(image: _NiftiImageWriter, path: PathLike) -> None:
    """Write a NIfTI image, streaming array-backed files with bounded parallel C->F slabs."""
    target = Path(path)
    data = image.dataobj
    is_gzip = target.name.lower().endswith(".nii.gz")
    if isinstance(data, np.ndarray):
        array = cast(HostArray, data)
        if _can_stream_slabs(image, array):
            with target.open("wb") as stream:
                if is_gzip:
                    compressor = _ParallelGzip(stream, _volume_pool(os.getpid()))
                    _write_slabbed(image, array, compressor)
                    compressor.finish()
                else:
                    _write_slabbed(image, array, stream)
            image.set_filename(str(target))
            return
    # NiBabel reads a file-backed proxy before opening the destination for writing.
    if not is_gzip or not isinstance(data, np.ndarray):
        image.to_filename(target)
        return
    with target.open("wb") as stream:
        compressor = _ParallelGzip(stream, _volume_pool(os.getpid()))
        image.to_stream(compressor)
        compressor.finish()
    image.set_filename(str(target))


def _cast_volume(data: HostArray, dtype: type[np.generic]) -> HostArray:
    array = np.asarray(data)
    if array.ndim != 3 or not array.size:
        raise InvalidInputError(f"Output volume must be nonempty and 3D; got shape {array.shape}")
    target = np.dtype(dtype)
    if array.dtype.kind not in "biuf" or target.kind not in "iuf":
        raise InvalidInputError("Output voxels must be real numbers")
    if array.dtype.kind == "f" and not (np.isfinite(array.min()) and np.isfinite(array.max())):
        raise InvalidInputError("Output contains non-finite voxels")
    if target.kind in "iu" and not np.can_cast(array.dtype, target, casting="safe"):
        limits = np.iinfo(target.str)
        # Compare Python scalars so that 2**63 and 2**63 - 1 remain distinct.
        if array.min().item() < int(limits.min) or array.max().item() > int(limits.max):
            raise InvalidInputError(f"Output voxels are outside the {target} range")
    with np.errstate(over="raise", invalid="raise"):
        try:
            result = array.astype(dtype, copy=False)
        except FloatingPointError as error:
            raise InvalidInputError(f"Output voxels are outside the {target} range") from error
    if target.kind in "iu" and array.dtype.kind == "f" and not np.array_equal(result, array):
        raise InvalidInputError(f"Output voxels must be integral for {target}")
    return result


def _nibabel() -> _Nibabel:
    try:
        return cast(_Nibabel, import_module("nibabel"))
    except ImportError as error:
        raise MissingDependencyError(
            "Reading and writing NIfTI volumes requires nibabel",
            extra="nifti",
            hint="Install nibabel, for example with medmlx-core[nifti].",
        ) from error


__all__ = [
    "NiftiHeader",
    "StoredScalar",
    "Volume",
    "read_monai_volume",
    "read_volume",
    "save_nifti",
    "write_like",
    "write_volume",
]
