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
import os
import struct
import zlib
from collections import deque
from collections.abc import Buffer
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib import import_module
from math import prod
from pathlib import Path
from typing import Protocol, cast, overload, runtime_checkable

import numpy as np
from numpy.typing import NDArray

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
_VOLUME_WORKERS = min(8, os.cpu_count() or 1)
_MAX_REORDER_BYTES = 128 << 20
_READ_SLAB_BYTES = 4 << 20
_READ_CHUNK_BYTES = 512 << 10
# Admission bounds include a 512 x 512 x 1024 float32 clinical volume.
_MAX_NIFTI_AXIS = 32767
_MAX_NIFTI_VOXELS = 256 << 20
_MAX_NIFTI_COMPRESSED_BYTES = 1024 << 20
_MAX_NIFTI_DECODED_BYTES = 1024 << 20
_MAX_NIFTI_COMPRESSION_RATIO = 2048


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

    def copy(self) -> NiftiHeader:
        """Return an independent copy with every field and extension."""
        ...

    def get_data_shape(self) -> tuple[int, ...]:
        """Return the stored array shape."""
        ...

    def get_data_dtype(self) -> np.dtype[np.generic]:
        """Return the stored voxel dtype."""
        ...

    def set_data_dtype(self, datatype: type[np.generic]) -> None:
        """Set the dtype voxels are written with."""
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


class _ArrayProxy(Protocol):
    shape: tuple[int, ...]
    dtype: np.dtype[StoredScalar]
    offset: int
    slope: float
    inter: float


class _NiftiImageWriter(Protocol):
    @property
    def dataobj(self) -> object: ...
    def to_filename(self, filename: Path) -> None: ...
    def to_stream(self, io_obj: io.IOBase) -> None: ...
    def set_filename(self, filename: str) -> None: ...


@runtime_checkable
class _Image(Protocol):
    header: NiftiHeader
    dataobj: _ArrayProxy
    affine: Float64Array

    def __init__(
        self, dataobj: HostArray, affine: Float64Array, header: NiftiHeader | None = None
    ) -> None: ...
    def to_filename(self, filename: Path) -> None: ...
    def to_stream(self, io_obj: io.IOBase) -> None: ...
    def set_filename(self, filename: str) -> None: ...


class _Nibabel(Protocol):
    Nifti1Image: type[_Image]
    Nifti2Image: type[_Image]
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
            voxels, exceeds the axis, voxel, decoded-byte, compressed-byte or
            compression-ratio limit, contains NaN or infinity, has voxels outside
            the float32 range when ``dtype`` is ``np.float32``, has a spatial unit
            other than unspecified, meter, millimeter or micron, has an affine that
            is not finite with last row ``0 0 0 1`` and an invertible 3x3 block, or
            has zooms that are not finite and positive. Every message starts with
            ``role``.
    """
    nib = _nibabel()
    from nibabel.filebasedimages import ImageFileError
    from nibabel.spatialimages import HeaderDataError

    read_errors = (OSError, EOFError, OverflowError, ValueError, zlib.error, ImageFileError)
    file = input_file(role, path)
    try:
        compressed_bytes = _compressed_nifti_bytes(role, file)
    except OSError as error:
        raise InvalidInputError(f"{role} is not a readable NIfTI file: {file}: {error}") from error
    try:
        # NiBabel reads variable-length extensions while loading the header.
        # Check the fixed header before allowing it to read the extension region.
        with gzip.open(file, "rb") if compressed_bytes is not None else file.open("rb") as stream:
            fixed = stream.read(540)
        for endian in ("<", ">"):
            if len(fixed) < 348:
                break
            size = struct.unpack_from(endian + "i", fixed)[0]
            if size == 348:
                offset = struct.unpack_from(endian + "f", fixed, 108)[0]
            elif size == 540 and len(fixed) == 540:
                offset = struct.unpack_from(endian + "q", fixed, 168)[0]
            else:
                continue
            if not 0 <= offset <= 16 * 1024**2:
                raise ValueError("NIfTI extension region exceeds the header limit")
            break
        image = nib.load(file.as_posix())
    except (*read_errors, HeaderDataError) as error:
        raise InvalidInputError(f"{role} is not a readable NIfTI file: {file}: {error}") from error
    if not isinstance(image, nib.Nifti1Image):
        raise InvalidInputError(f"{role} must be a NIfTI-1 or NIfTI-2 file: {file}")
    header = image.header
    shape = header.get_data_shape()
    singleton_channel = allow_singleton_channel and len(shape) == 4 and shape[-1] == 1
    if (len(shape) != 3 and not singleton_channel) or min(shape) < 1:
        raise InvalidInputError(f"{role} must be a nonempty 3D volume; got shape {shape}")
    stored_dtype = header.get_data_dtype()
    if stored_dtype.kind not in "iuf":
        raise InvalidInputError(f"{role} must contain real integer or floating-point voxels")
    _validate_nifti_size(
        role, image, shape, stored_dtype, dtype, compressed_bytes
    )
    unit_code = int(header["xyzt_units"]) & 0x07
    if unit_code not in _UNIT_TO_MM:
        raise InvalidInputError(
            f"{role} spatial unit code {unit_code} is not unspecified, meter, millimeter or micron"
        )
    scale = _UNIT_TO_MM[unit_code]

    affine = np.array(image.affine, dtype=np.float64)
    if (
        affine.shape != (4, 4)
        or not np.isfinite(affine).all()
        or not np.array_equal(affine[3], [0.0, 0.0, 0.0, 1.0])
    ):
        raise InvalidInputError(f"{role} affine must be finite with last row 0 0 0 1")
    affine[:3] *= scale
    if np.linalg.matrix_rank(affine[:3, :3]) < 3:
        raise InvalidInputError(f"{role} affine must be invertible")
    zooms = np.asarray(header.get_zooms()[:3], dtype=np.float64)
    if zooms.shape != (3,) or not np.isfinite(zooms).all() or (zooms <= 0.0).any():
        raise InvalidInputError(f"{role} voxel sizes must be finite and positive")

    try:
        values = _read_voxels(
            file, image.dataobj, role=role, dtype=dtype, compressed=compressed_bytes is not None,
        )
    except InvalidInputError:
        raise
    except read_errors as error:
        raise InvalidInputError(f"{role} voxels cannot be read: {file}: {error}") from error

    sform = header.get_sform(coded=False).astype(np.float64)
    qform = header.get_qform(coded=False).astype(np.float64)
    sform[:3] *= scale
    qform[:3] *= scale
    zooms *= scale
    return Volume(
        data=values,
        affine=affine,
        path=file,
        zooms=(float(zooms[0]), float(zooms[1]), float(zooms[2])),
        sform=sform,
        sform_code=int(header["sform_code"]),
        qform=qform,
        qform_code=int(header["qform_code"]),
        header=header,
    )


def _compressed_nifti_bytes(role: str, file: Path) -> int | None:
    """Admit only the documented containers and reject oversized gzip before parsing."""
    name = file.name.lower()
    if name.endswith(".nii"):
        return None
    if not name.endswith(".nii.gz"):
        raise InvalidInputError(f"{role} must use a .nii or .nii.gz file: {file}")
    compressed_bytes = file.stat().st_size
    if compressed_bytes > _MAX_NIFTI_COMPRESSED_BYTES:
        raise InvalidInputError(
            f"{role} compressed size is {compressed_bytes} bytes; "
            f"limit is {_MAX_NIFTI_COMPRESSED_BYTES} bytes"
        )
    return compressed_bytes


def _validate_nifti_size(
    role: str,
    image: _Image,
    shape: tuple[int, ...],
    stored_dtype: np.dtype[np.generic],
    dtype: type[np.float32] | type[np.float64] | None,
    compressed_bytes: int | None,
) -> None:
    """Bound header-declared parser work before materializing the voxel proxy."""
    spatial_shape = shape[:3]
    if max(spatial_shape) > _MAX_NIFTI_AXIS:
        raise InvalidInputError(
            f"{role} axis length exceeds {_MAX_NIFTI_AXIS}; got shape {shape}"
        )
    voxel_count = prod(spatial_shape)
    if voxel_count > _MAX_NIFTI_VOXELS:
        raise InvalidInputError(
            f"{role} has {voxel_count} voxels; limit is {_MAX_NIFTI_VOXELS}"
        )

    stored_bytes = voxel_count * stored_dtype.itemsize
    result_itemsize = stored_dtype.itemsize if dtype is None else np.dtype(dtype).itemsize
    # Nibabel can promote a scaled integer proxy to float64 before the requested cast.
    proxy = image.dataobj
    scaled = proxy.slope != 1.0 or proxy.inter != 0.0
    peak_itemsize = max(stored_dtype.itemsize, result_itemsize, 8 if scaled else 0)
    materialized_bytes = voxel_count * peak_itemsize
    if materialized_bytes > _MAX_NIFTI_DECODED_BYTES:
        raise InvalidInputError(
            f"{role} decoded volume requires {materialized_bytes} bytes; "
            f"limit is {_MAX_NIFTI_DECODED_BYTES} bytes"
        )
    if compressed_bytes is None:
        return

    offset = proxy.offset
    if offset < 0:
        raise InvalidInputError(f"{role} has an invalid NIfTI voxel offset")
    payload_bytes = offset + stored_bytes
    if payload_bytes > _MAX_NIFTI_DECODED_BYTES:
        raise InvalidInputError(
            f"{role} decoded NIfTI payload requires {payload_bytes} bytes; "
            f"limit is {_MAX_NIFTI_DECODED_BYTES} bytes"
        )
    if payload_bytes > compressed_bytes * _MAX_NIFTI_COMPRESSION_RATIO:
        raise InvalidInputError(
            f"{role} NIfTI compression ratio exceeds {_MAX_NIFTI_COMPRESSION_RATIO}:1"
        )


def _read_voxels(
    file: Path, proxy: _ArrayProxy, *, role: str,
    dtype: type[np.float32] | type[np.float64] | None, compressed: bool,
) -> NDArray[StoredScalar]:
    """Stream file-order slabs, overlapping decompression with C-order conversion."""
    from nibabel.volumeutils import apply_read_scaling

    shape = proxy.shape[:3]  # A fourth axis, when admitted, is a singleton.
    scaled = proxy.slope != 1.0 or proxy.inter != 0.0
    itemsize = max(proxy.dtype.itemsize, 8 if scaled else 0)
    depth = max(1, _READ_SLAB_BYTES // (shape[0] * shape[1] * itemsize))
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
        np.empty(shape, dtype=proxy.dtype, order="F") if direct else None
    )
    pending: Future[None] | None = None
    with (
        gzip.open(file, "rb") if compressed else file.open("rb") as stream,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        stream.seek(proxy.offset)
        for start in range(0, shape[2], depth):
            length = min(depth, shape[2] - start)
            section = slice(start, start + length)
            if direct:
                assert output is not None
                block = output[:, :, section]
            else:
                block = np.empty((*shape[:2], length), dtype=proxy.dtype, order="F")
            # GzipFile can allocate the full requested byte count on readinto.
            raw = memoryview(block.T).cast("B")
            for offset in range(0, len(raw), _READ_CHUNK_BYTES):
                chunk = raw[offset : offset + _READ_CHUNK_BYTES]
                if stream.readinto(chunk) != len(chunk):
                    raise EOFError("Incomplete NIfTI voxel data")
            if scaled:
                # Match ArrayProxy's promotion and rounding before the requested cast.
                block = apply_read_scaling(block, proxy.slope, proxy.inter)
            if output is None:
                output = np.empty(shape, dtype=block.dtype if dtype is None else dtype,
                                  order="F" if dtype is None else "C")
            if pending is not None:
                pending.result()
            target = block if direct else output[:, :, section]
            if dtype is not None and start + length < shape[2]:
                pending = pool.submit(store, block, target)
            else:
                store(block, target)
        # A voxel read can stop before gzip checks the CRC and uncompressed length.
        while compressed and stream.read(_READ_SLAB_BYTES):
            if stream.tell() > _MAX_NIFTI_DECODED_BYTES:
                raise ValueError("NIfTI data exceeds the decoded byte limit")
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
    return replace(volume, affine=corrected_affine)


def write_volume(
    path: PathLike, data: HostArray, affine: Float64Array, *, dtype: type[np.generic]
) -> None:
    """Write a new NIfTI-1 file from a 3D array and a millimeter affine.

    The voxels are cast to ``dtype`` without scaling. The affine (4x4, voxel to
    world in millimeters) is written as sform and as qform, both with code 1
    (scanner anatomical); the qform cannot represent shear, which nibabel removes
    from it. The spatial unit is millimeter and the time unit unspecified. A
    ``.gz`` suffix selects gzip compression. ``path`` is written directly; use a
    staging path from ``medmlx_core.files.publish`` to replace a file atomically.

    Raises:
        MissingDependencyError: nibabel is not installed.
        InvalidInputError: ``data`` is not 3D.
    """
    nib = _nibabel()
    array = _cast_volume(data, dtype)
    matrix = np.asarray(affine, dtype=np.float64)
    image = nib.Nifti1Image(array, matrix)
    image.header.set_xyzt_units("mm")
    image.header.set_sform(matrix, 1)
    image.header.set_qform(matrix, 1)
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
        InvalidInputError: ``data`` is not 3D or its shape differs from the
            reference's.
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


def save_nifti(image: _NiftiImageWriter, path: PathLike) -> None:
    """Write a NIfTI image, streaming array-backed ``.nii.gz`` files as one gzip member."""
    target = Path(path)
    # NiBabel reads a file-backed proxy before opening the destination for writing.
    if not target.name.lower().endswith(".nii.gz") or not isinstance(image.dataobj, np.ndarray):
        image.to_filename(target)
        return
    with target.open("wb") as stream:
        compressor = _ParallelGzip(stream, _volume_pool(os.getpid()))
        image.to_stream(compressor)
        compressor.finish()
    image.set_filename(str(target))


def _cast_volume(data: HostArray, dtype: type[np.generic]) -> HostArray:
    array = np.asarray(data)
    if array.ndim != 3:
        raise InvalidInputError(f"Output volume must be 3D; got shape {array.shape}")
    # NiBabel serializes one XY plane at a time. On C-order masks this walks
    # the entire volume with a long stride for every Z. Copy disjoint strips
    # in parallel, bounding the extra storage even for very large scans.
    if (
        array.dtype == dtype and array.dtype.kind in "iuf" and array.flags.c_contiguous
        and not array.flags.f_contiguous and array.strides[0] >= 4096
        and 16 << 20 <= array.nbytes <= _MAX_REORDER_BYTES
    ):
        ordered = np.empty(array.shape, dtype=array.dtype, order="F")
        _copy_strips(array, ordered)
        return ordered
    return array.astype(dtype, copy=False)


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
