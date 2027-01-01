"""Bit-exact parity of ``medmlx_core.transforms`` with MONAI 1.6.1 and PyTorch."""

import math
from collections.abc import Callable
from types import ModuleType
from typing import Literal, Protocol, cast

import nibabel as nib
import numpy as np
import numpy.typing as npt
import pytest
from real_images import real_image

from medmlx_core import transforms
from medmlx_core.errors import InvalidInputError
from medmlx_core.geometry import fma

type Float32Array = npt.NDArray[np.float32]
type Float64Array = npt.NDArray[np.float64]


def test_fma_preserves_products_across_the_split_range() -> None:
    """A finite product can have one factor too large for Dekker's split."""
    a = np.array([[1e308], [-1e308]], dtype=np.float64)
    b = np.array([1e-300, 1e-308, -1e-310], dtype=np.float64)
    c = np.array([-1e8, 0.0, 0.01], dtype=np.float64)
    expected = np.array([
        [math.fma(float(x), float(y), float(z)) for y, z in zip(b, c, strict=True)]
        for x in a[:, 0]
    ])
    np.testing.assert_array_equal(fma(a, b, c), expected, strict=True)


def test_fma_signed_zeros_and_subnormals() -> None:
    """The exact tail of a product can change an underflow tie."""
    tiny = math.ulp(0.0)
    a = np.array([-0.0, 0.0, tiny, -tiny, 1.0, 1.0])
    b = np.array([1.0, 1.0, 0.5, 0.5, 1.0, -1.0])
    c = np.array([-0.0, -0.0, tiny, -tiny, -1.0, 1.0])
    expected = np.array([
        math.fma(float(x), float(y), float(z)) for x, y, z in zip(a, b, c, strict=True)
    ])
    np.testing.assert_array_equal(fma(a, b, c).view(np.uint64), expected.view(np.uint64))
    assert np.signbit(fma(-0.0, 1.0, -0.0))


class _Tensor(Protocol):
    def numpy(self) -> npt.NDArray[np.generic]: ...


class _MetaTensor(_Tensor, Protocol):
    @property
    def affine(self) -> _Tensor: ...


class _Transform(Protocol):
    def __call__(self, data: _MetaTensor, **options: object) -> _MetaTensor: ...

    def inverse(self, data: _MetaTensor) -> _MetaTensor: ...


class _Monai:
    """The MONAI 1.6.1 and Torch entry points the tests compare against."""

    def __init__(self) -> None:
        torch = pytest.importorskip("torch")
        pytest.importorskip("monai")
        import monai.data
        import monai.data.utils
        import monai.transforms
        import monai.transforms.utils

        cast(Callable[[int], None], vars(torch)["set_num_threads"])(1)
        self._torch: ModuleType = torch
        self._data = vars(monai.data)
        self._utils = {**vars(monai.data.utils), **vars(monai.transforms.utils)}
        self._transforms = vars(monai.transforms)

    def array(self, data: npt.NDArray[np.generic]) -> object:
        from_numpy = vars(self._torch)["from_numpy"]
        return cast(Callable[[npt.NDArray[np.generic]], object], from_numpy)(data.copy())

    def tensor(self, data: npt.NDArray[np.generic], affine: Float64Array) -> _MetaTensor:
        meta = cast(Callable[..., _MetaTensor], self._data["MetaTensor"])
        return meta(self.array(data), affine=self.array(affine))

    def transform(self, name: str, **options: object) -> _Transform:
        return cast(Callable[..., _Transform], self._transforms[name])(**options)

    def utility(self, name: str) -> Callable[..., object]:
        return cast(Callable[..., object], self._utils[name])


@pytest.fixture(scope="module")
def monai() -> _Monai:
    return _Monai()


def _affine(
    spacing: tuple[float, float, float],
    angles: tuple[float, float, float] = (0.0, 0.0, 0.0),
    flips: tuple[int, int, int] = (1, 1, 1),
    shear: float = 0.0,
) -> Float64Array:
    a, b, c = angles
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    result = np.eye(4)
    result[:3, :3] = rx @ ry @ rz @ np.diag(np.multiply(spacing, flips))
    result[0, 1] += shear
    result[:3, 3] = (10.3, -20.7, 5.1)
    return result


# Real CT crops on awkward grids: anisotropic, flipped, oblique, sheared, odd sizes,
# and a target that keeps one axis (nonpositive pixdim) or matches within AFFINE_TOL.
GRIDS = {
    "anisotropic": ((11, 13, 9), _affine((0.7, 0.8, 2.5)), (1.5, 1.5, 2.0)),
    "flipped": ((12, 9, 10), _affine((0.9, 1.1, 3.0), flips=(-1, 1, -1)), (1.0, 1.0, 1.0)),
    "oblique": ((10, 11, 12), _affine((0.8, 0.9, 1.7), angles=(0.3, -0.2, 0.5)), (1.2, 1.1, 1.3)),
    "sheared": (
        (9, 10, 11),
        _affine((1.0, 1.0, 2.0), angles=(0.1, 0.05, -0.2), shear=0.2),
        (1.5, 1.5, 1.5),
    ),
    # More than 45 degrees off two scanner axes: two voxel axes point closest to one world axis.
    "steep": ((8, 9, 10), _affine((0.9, 1.2, 2.0), angles=(0.6, 0.85, 0.05)), (1.1, 1.0, 1.5)),
    "odd": ((7, 5, 3), _affine((2.3, 0.6, 1.9), flips=(1, -1, 1)), (1.0, 2.0, 0.7)),
    "kept axis": ((16, 12, 8), _affine((1.5, 1.5, 4.0)), (1.5, 1.0, -1.0)),
}


def _image(shape: tuple[int, int, int], channels: int = 2) -> Float32Array:
    return real_image((1, channels, *shape))[0] * np.float32(1024)


def _assert_identical(actual: npt.NDArray[np.generic], expected: npt.NDArray[np.generic]) -> None:
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
@pytest.mark.parametrize("grid", sorted(GRIDS))
@pytest.mark.parametrize("backend", ["numpy", "metal"])
def test_spacing_and_inverse_match_monai(
    monai: _Monai, grid: str, mode: str, backend: Literal["numpy", "metal"],
) -> None:
    shape, affine, pixdim = GRIDS[grid]
    data = _image(shape)
    spacing = monai.transform("Spacing", pixdim=pixdim, mode=mode, padding_mode="border")
    expected = spacing(monai.tensor(data, affine))
    resample_mode: transforms.Mode = "nearest" if mode == "nearest" else "bilinear"
    values, out_affine = transforms.spacing(
        data, affine, pixdim, mode=resample_mode, backend=backend
    )
    _assert_identical(values, cast(Float32Array, expected.numpy()))
    _assert_identical(out_affine, cast(Float64Array, expected.affine.numpy()))
    # Invertd replays SpatialResample back to the recorded affine and shape.
    restored = spacing.inverse(expected)
    back, back_affine = transforms.spatial_resample(
        values, out_affine, affine, shape, mode=resample_mode, backend=backend
    )
    _assert_identical(back, cast(Float32Array, restored.numpy()))
    _assert_identical(back_affine, cast(Float64Array, restored.affine.numpy()))


@pytest.mark.parametrize("grid", ["anisotropic", "oblique"])
@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
@pytest.mark.parametrize("backend", ["numpy", "metal"])
def test_resampled_argmax_matches_monai(
    monai: _Monai, grid: str, mode: transforms.Mode, backend: Literal["numpy", "metal"],
) -> None:
    shape, affine, pixdim = GRIDS[grid]
    target, out_shape = transforms.spacing_grid(affine, shape, pixdim)
    # Few distinct values make many channel ties and float32 rounding ties.
    data = np.rint(_image(shape, channels=5) / np.float32(256))[:, ::-1]
    resample = monai.transform("SpatialResample", mode=mode, padding_mode="border")
    sampled = resample(
        monai.tensor(data, affine), dst_affine=monai.array(target), spatial_size=out_shape
    )
    expected = monai.transform("AsDiscrete", argmax=True)(sampled)
    labels, _ = transforms.spatial_resample(
        data, affine, target, out_shape, mode=mode, argmax=True, backend=backend
    )
    _assert_identical(labels, cast(Float32Array, expected.numpy()))
    _assert_identical(transforms.channel_argmax(cast(Float32Array, sampled.numpy())), labels)


@pytest.mark.parametrize(
    "special", [np.nan, np.inf, -np.inf, None], ids=["nan", "inf", "-inf", "mixed"]
)
@pytest.mark.parametrize("backend", ["numpy", "metal"])
def test_non_finite_inputs_resample_like_monai(
    monai: _Monai, special: float | None, backend: Literal["numpy", "metal"],
) -> None:
    """NaN and infinite voxels among finite ones reach values and labels as in ATen."""
    rng = np.random.default_rng(0)
    for grid in ("anisotropic", "oblique"):
        shape, affine, pixdim = GRIDS[grid]
        data = _image(shape, channels=3)
        for index in range(6):
            value = (np.nan, np.inf, -np.inf)[index % 3] if special is None else special
            data[(index % 3, *(int(rng.integers(1, size - 1)) for size in shape))] = value
        spacing = monai.transform("Spacing", pixdim=pixdim, padding_mode="border")
        expected = spacing(monai.tensor(data, affine))
        values, out_affine = transforms.spacing(data, affine, pixdim, backend=backend)
        _assert_identical(values, cast(Float32Array, expected.numpy()))
        back, _ = transforms.spatial_resample(values, out_affine, affine, shape, backend=backend)
        _assert_identical(back, cast(Float32Array, spacing.inverse(expected).numpy()))
        labels = monai.transform("AsDiscrete", argmax=True)(expected)
        target, out_shape = transforms.spacing_grid(affine, shape, pixdim)
        _assert_identical(
            transforms.spatial_resample(
                data, affine, target, out_shape, argmax=True, backend=backend
            )[0],
            cast(Float32Array, labels.numpy()),
        )


@pytest.mark.parametrize("backend", ["numpy", "metal"])
def test_near_ties_resample_exactly(monai: _Monai, backend: Literal["numpy", "metal"]) -> None:
    """Halving the spacing samples midpoints of integers: exact float32 rounding ties."""
    shape = (9, 8, 7)
    affine = _affine((2.0, 2.0, 2.0))
    data = np.rint(_image(shape, channels=3) * np.float32(4096))
    spacing = monai.transform("Spacing", pixdim=(1.0, 1.0, 1.0), padding_mode="border")
    expected = spacing(monai.tensor(data, affine))
    values, _ = transforms.spacing(data, affine, (1.0, 1.0, 1.0), backend=backend)
    _assert_identical(values, cast(Float32Array, expected.numpy()))


def test_unchanged_grid_returns_input(monai: _Monai) -> None:
    shape, affine, _ = GRIDS["anisotropic"]
    data = _image(shape)
    values, out_affine = transforms.spatial_resample(data, affine, affine + 1e-4, shape)
    assert values is data
    _assert_identical(out_affine, affine)
    expected = monai.transform("SpatialResample")(
        monai.tensor(data, affine), dst_affine=monai.array(affine + 1e-4), spatial_size=shape
    )
    _assert_identical(values, cast(Float32Array, expected.numpy()))


def test_channel_argmax_matches_monai_on_strided_score_planes(monai: _Monai) -> None:
    # Wide planes, overlapping maxima and nonfinite channel scores on an oriented grid.
    scores = np.rint(_image((513, 517, 3), channels=4)).transpose(0, 3, 1, 2)[:, :, ::-1]
    scores[1:3, :, ::5, ::7] = np.nan
    scores[2:, :, ::3, ::9] = np.inf
    scores.flags.writeable = False
    expected = monai.transform("AsDiscrete", argmax=True)(monai.tensor(scores, np.eye(4)))
    _assert_identical(transforms.channel_argmax(scores), cast(Float32Array, expected.numpy()))


def test_large_orientation_preserves_reversed_planes_and_channel_order() -> None:
    data = np.arange(2 * 129 * 123 * 135, dtype=np.int32).reshape(2, 129, 123, 135)
    affine = np.diag([0.8, 0.9, 1.5, 1.0])
    oriented, world = transforms.orient(data, affine, "IPL")
    _assert_identical(oriented, data[:, ::-1, ::-1, ::-1].transpose(0, 3, 2, 1))
    assert oriented.flags.c_contiguous
    np.testing.assert_allclose(world @ [9, 7, 5, 1], affine @ [123, 115, 125, 1])


@pytest.mark.parametrize("affine", [
    _affine((0.7, 0.8, 2.5), angles=(0.1, 0.4, -0.3), flips=(-1, 1, -1)), GRIDS["steep"][1],
], ids=["oblique", "steep"])
@pytest.mark.parametrize("axcodes", ["RAS", "LPS", "PIR", "SAL"])
def test_orientation_and_inverse_match_monai(
    monai: _Monai, axcodes: str, affine: Float64Array,
) -> None:
    data = _image((5, 6, 7))
    expected = monai.transform(
        "Orientation", axcodes=axcodes, labels=(("L", "R"), ("P", "A"), ("I", "S"))
    )(monai.tensor(data, affine))
    oriented, oriented_affine = transforms.orient(data, affine, axcodes)
    _assert_identical(oriented, cast(Float32Array, expected.numpy()))
    _assert_identical(oriented_affine, cast(Float64Array, expected.affine.numpy()))
    assert transforms.axis_codes(oriented_affine) == axcodes
    restored, _ = transforms.orient(oriented, oriented_affine, transforms.axis_codes(affine))
    _assert_identical(restored, data)


@pytest.mark.parametrize(
    ("bounds", "shape"),
    [
        ((-175.0, 250.0, 0.0, 1.0), (6, 7, 8)),
        ((-1000.0, 1000.0, -1.0, 2.0), (6, 7, 8)),
        ((40.0, 40.0, 0.5, 1.0), (6, 7, 8)),
        ((-963.8247715525971, 1053.678477684517, 0.0, 1.0), (193, 173, 65)),
    ],
)
def test_scale_intensity_range_matches_monai(
    monai: _Monai, bounds: tuple[float, float, float, float], shape: tuple[int, int, int]
) -> None:
    a_min, a_max, b_min, b_max = bounds
    data = _image(shape, channels=1)
    expected = monai.transform(
        "ScaleIntensityRange", a_min=a_min, a_max=a_max, b_min=b_min, b_max=b_max, clip=True
    )(monai.tensor(data, np.eye(4)))
    _assert_identical(
        transforms.scale_intensity_range(data, a_min, a_max, b_min, b_max),
        cast(Float32Array, expected.numpy()),
    )


def test_scale_intensity_range_computes_float64_input_in_float64(monai: _Monai) -> None:
    data = np.random.default_rng(0).uniform(-1100.0, 1500.0, (1, 6, 7, 8))
    for a_min, a_max, b_min, b_max in ((-963.8247715525971, 1053.678477684517, 0.0, 1.0),
                                       (40.0, 40.0, 0.5, 1.0)):
        expected = monai.transform(
            "ScaleIntensityRange", a_min=a_min, a_max=a_max, b_min=b_min, b_max=b_max, clip=True
        )(monai.tensor(data, np.eye(4)))
        # MONAI keeps float64 for ``a_min == a_max``; the contract is float32 output.
        _assert_identical(
            transforms.scale_intensity_range(data, a_min, a_max, b_min, b_max),
            expected.numpy().astype(np.float32),
        )


@pytest.mark.parametrize("shape,margin", [
    ((12, 10, 9), 0), ((12, 10, 9), 3), ((12, 10, 9), 20), ((80, 131, 113), (2, 0, 4)),
])
def test_foreground_box_matches_monai(
    monai: _Monai, shape: tuple[int, int, int], margin: int | tuple[int, int, int],
) -> None:
    data = _image(shape)[:, ::-1]
    data[:, :3] = -1
    data[:, :, -2:] = 0
    data[:, :2] = np.nan
    data[-1, -2, -1, 1] = np.inf
    data.flags.writeable = False
    box = monai.utility("generate_spatial_bounding_box")
    start, end = cast(tuple[list[int], list[int]], box(data, margin=margin, allow_smaller=True))
    assert transforms.foreground_box(data, margin) == (tuple(start), tuple(end))
    assert transforms.foreground_box(np.zeros_like(data), margin) == ((0, 0, 0), (0, 0, 0))


class _Header(Protocol):
    def __getitem__(self, key: str) -> npt.NDArray[np.generic]: ...

    def get_zooms(self) -> tuple[float, ...]: ...

    def set_zooms(self, zooms: tuple[float, ...]) -> None: ...


class _Nifti(Protocol):
    @property
    def affine(self) -> Float64Array: ...

    @property
    def header(self) -> _Header: ...

    def get_sform(self) -> Float64Array: ...

    def get_qform(self) -> Float64Array: ...

    def set_sform(self, affine: Float64Array, code: int) -> None: ...

    def set_qform(self, affine: Float64Array, code: int) -> None: ...


def _nifti(
    version: int,
    sform: Float64Array,
    sform_code: int,
    qform: Float64Array,
    qform_code: int,
    zooms: tuple[float, float, float],
) -> _Nifti:
    image_type = cast(
        Callable[[Float32Array, None], _Nifti], nib.Nifti2Image if version == 2 else nib.Nifti1Image
    )
    image = image_type(np.zeros((4, 5, 6), dtype=np.float32), None)
    image.set_qform(qform, code=qform_code)
    image.set_sform(sform, code=sform_code)
    image.header.set_zooms(zooms)
    return image


# nibabel's get_qform() is built from pixdim, so after set_zooms the qform always
# matches the zooms: a mismatching sform with a nonzero code takes the qform.
HEADERS = {
    "consistent": (1, 1, (0.7, 0.8, 2.5)),
    "sform replaced by qform": (1, 1, (1.0, 1.0, 1.0)),
    "qform is the affine": (0, 1, (1.0, 1.0, 1.0)),
    "no codes": (0, 0, (1.0, 1.0, 1.0)),
}


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("case", sorted(HEADERS))
def test_header_correction_matches_monai(monai: _Monai, version: int, case: str) -> None:
    sform_code, qform_code, zooms = HEADERS[case]
    sform = _affine((0.7, 0.8, 2.5), angles=(0.2, -0.1, 0.3), flips=(-1, 1, 1))
    qform = _affine((0.9, 1.1, 3.0), angles=(0.0, 0.2, 0.0))
    image = _nifti(version, sform, sform_code, qform, qform_code, zooms)
    header = image.header
    arrays = (
        np.array(image.affine), header.get_zooms(), image.get_sform(),
        int(header["sform_code"]), image.get_qform(), int(header["qform_code"]),
    )
    corrected = cast(_Nifti, monai.utility("correct_nifti_header_if_necessary")(image))
    affine, out_zooms = transforms.correct_nifti_header(
        *arrays, header_float=np.float64 if version == 2 else np.float32
    )
    _assert_identical(affine, np.asarray(corrected.affine, dtype=np.float64))
    _assert_identical(out_zooms, np.asarray(corrected.header.get_zooms()[:3], dtype=np.float64))


def test_unsupported_inputs_raise() -> None:
    data = np.zeros((2, 4, 5, 6), dtype=np.float32)
    with pytest.raises(InvalidInputError):
        transforms.spacing_grid(np.eye(4), (4, 4, 4), ())
    with pytest.raises(InvalidInputError):
        wrong = cast(Float32Array, data.astype(np.float64))
        transforms.spatial_resample(wrong, np.eye(4), np.eye(4) * 2, (4, 5, 6))
    with pytest.raises(InvalidInputError):
        transforms.spacing(data, np.eye(4), (2.0,), mode=cast(transforms.Mode, "bicubic"))
    with pytest.raises(InvalidInputError):
        transforms.orient(data, np.eye(4), "RAR")


def test_metal_resample_softmax_argmax_matches_cpu_oracle() -> None:
    from medmlx_core.metal_resample import bundle_resample

    rng = np.random.default_rng(17)
    channels, shape = 4, (5, 6, 6)
    data = rng.standard_normal((channels, *shape)).astype(np.float32)
    winners = rng.integers(0, channels, size=shape)
    zz, yy, xx = np.meshgrid(
        np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing="ij"
    )
    data[winners, zz, yy, xx] += 8.0
    src = np.diag([1.5, 1.5, 2.0, 1.0])
    dst, out_shape = transforms.spacing_grid(src, shape, (1.2, 1.2, 1.5))
    gpu_out, _ = bundle_resample(
        data, src, dst, out_shape, arithmetic="paired", argmax=True, softmax=_probabilities
    )
    plan = transforms.resample_plan(src, dst, shape, out_shape, arithmetic="paired")
    assert plan is not None
    cpu_out = np.full((1, *out_shape), np.nan, dtype=np.float32)
    coords = plan.axis_indices() if plan.separable else None
    transforms.resolve_sample_rounding(
        cpu_out, data, plan, coords, (0, 0, 0), "bilinear", True, _probabilities
    )
    np.testing.assert_array_equal(gpu_out, cpu_out)


def _probabilities(values: Float32Array, _: npt.NDArray[np.int64]) -> Float32Array:
    exponent = np.exp(values - values.max(axis=0))
    return exponent / exponent.sum(axis=0, dtype=np.float32)


def test_softmax_labels_preserve_mixed_corners_and_ties_across_slabs() -> None:
    """A strong minority corner can outweigh the nearest class after softmax."""
    from medmlx_core.metal_resample import bundle_resample

    logits = np.zeros((128, 34), dtype=np.float32)
    logits[-1] = 0.25
    logits[1, 8:16] = 8.0
    logits[3, [2, 12, 20]] = np.nan, np.inf, -np.inf
    logits[:, 24:27] = 0.0
    logits[1, 24:27] = 1e-9  # Rounded softmax ties go to class zero.
    shape = (34, 51, 49)
    source = np.broadcast_to(logits[:, :, None, None], (128, *shape))
    target = np.eye(4)
    target[0, 3] = 0.25
    labels, _ = bundle_resample(
        source, np.eye(4), target, shape, arithmetic="paired", argmax=True, softmax=_probabilities,
    )
    with np.errstate(invalid="ignore"):
        low = _probabilities(logits, np.arange(34, dtype=np.int64))
    high = np.concatenate((low[:, 1:], low[:, -1:]), axis=1)
    expected = (0.75 * low + 0.25 * high).argmax(axis=0).astype(np.float32)
    np.testing.assert_array_equal(labels, np.broadcast_to(expected[:, None, None], (1, *shape)))


def test_rounded_source_softmax_tie_restores_first_class() -> None:
    from medmlx_core.metal_resample import bundle_resample

    # Channel one has higher logits, but the float32 exponential rounds to one.
    logits = np.zeros((4, 5, 7, 9), dtype=np.float32)
    logits[1] = 1e-9

    target = np.eye(4)
    for shear in (0.0, 0.17):
        target[1, 0] = shear
        labels, _ = bundle_resample(
            logits, np.eye(4), target, (5, 7, 9), arithmetic="paired",
            softmax=_probabilities, argmax=True,
        )
        np.testing.assert_array_equal(labels, np.zeros((1, 5, 7, 9), dtype=np.float32))


@pytest.mark.parametrize("grid", ["anisotropic", "oblique"])
def test_paired_fused_matches_cpu_round_and_fused_midpoint_ties(
    monai: _Monai, grid: str,
) -> None:
    from medmlx_core.metal_resample import bundle_resample

    shape, affine, pixdim = GRIDS[grid]
    data = np.rint(_image(shape, channels=3) * np.float32(4096))
    target, out_shape = transforms.spacing_grid(affine, shape, pixdim)
    plan = transforms.resample_plan(affine, target, shape, out_shape, arithmetic="paired-fused")
    assert plan is not None
    metal_values, metal_affine = bundle_resample(
        data, affine, target, out_shape, arithmetic="paired-fused"
    )
    _assert_identical(metal_affine, plan.affine)

    # A multi-channel output tile can be a noncontiguous view of the final grid.
    backing = np.full((*metal_values.shape, 2), np.nan, dtype=np.float32)
    expected = backing[..., 0]
    coords = plan.axis_indices() if plan.separable else None
    transforms.resolve_sample_rounding(
        expected, data, plan, coords, (0, 0, 0), "bilinear", False, None
    )
    _assert_identical(metal_values, expected)

    # Exact float32 midpoint where unfused 8-corner accumulation differs by 1 ULP from fused FMA.
    tie_data = np.broadcast_to(
        np.array([-528.2138061523438, -508.7498474121094], dtype=np.float32),
        (1, 2, 2, 2),
    ).copy()
    tie_grid = np.array(
        [127.2 - 127 - 0.5, 272.7935916750003 - 272 - 0.5, 464.4863858250004 - 464 - 0.5],
        dtype=np.float64,
    )
    tie_affine = np.eye(4)
    tie_affine[:3, 3] = tie_grid[::-1] + 0.5
    if grid == "oblique":
        tie_affine[0, 1] = 0.125
    tie_out, _ = bundle_resample(
        tie_data, np.eye(4), tie_affine, (1, 1, 1), arithmetic="paired-fused"
    )
    torch_expected = monai.transform("SpatialResample", padding_mode="border")(
        monai.tensor(tie_data, np.eye(4)),
        dst_affine=monai.array(tie_affine),
        spatial_size=(1, 1, 1),
    )
    _assert_identical(tie_out, cast(Float32Array, torch_expected.numpy()))
