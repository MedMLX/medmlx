"""Independent MONAI 1.6.1 references for placement, padding, and FP32 blending."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal, Never, Protocol, TypedDict, cast

import mlx.core as mx
import numpy as np
import pytest
from fixture_cases import HostArray, load_fixture
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import DTypeLike
from real_images import real_image

from medmlx_core import sliding_window_labels
from medmlx_core.sliding_window import (
    INVALID_LABEL,
    FloatArray,
    MlxSlabAccumulator,
    compute_importance_map,
    dense_patch_slices,
    reduce_label_slab,
    sliding_window_inference,
)
from medmlx_core.typing import ArrayEvaluator, IndexedUpdates
from medmlx_core.volume_workspace import VolumeWorkspace

eval_arrays = cast(ArrayEvaluator, vars(mx)["eval"])

type Coordinates = list[list[slice]]
type Mode = Literal["constant", "gaussian", "reflect", "replicate", "circular"]


class _TorchTensor(Protocol):
    @property
    def ndim(self) -> int: ...
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def dtype(self) -> object: ...
    def __getitem__(self, key: object) -> _TorchTensor: ...
    def __mul__(self, other: float) -> _TorchTensor: ...
    def __add__(self, other: _TorchTensor | float) -> _TorchTensor: ...
    def to(self, dtype: object) -> _TorchTensor: ...
    def numpy(self) -> HostArray: ...


class _MonaiSliding:
    """Lazy MONAI 1.6.1 and Torch references so framework-free tests run without them."""

    def __init__(self) -> None:
        torch = pytest.importorskip("torch")
        pytest.importorskip("monai")
        from monai.data.utils import compute_importance_map as monai_importance
        from monai.data.utils import dense_patch_slices as monai_patch_slices
        from monai.inferers import utils as monai_utils

        self.float16: object = vars(torch)["float16"]
        self.float32: object = vars(torch)["float32"]
        self._from_numpy = cast(Callable[[HostArray], _TorchTensor], vars(torch)["from_numpy"])
        self._cat = cast(Callable[..., _TorchTensor], vars(torch)["cat"])
        self._tensor = cast(Callable[..., _TorchTensor], vars(torch)["tensor"])
        self._importance = cast(Callable[..., _TorchTensor], monai_importance)
        self._patch_slices = cast(Callable[..., list[tuple[slice, ...]]], monai_patch_slices)
        self._inference = cast(
            Callable[..., _TorchTensor | Sequence[_TorchTensor] | dict[str, _TorchTensor]],
            vars(monai_utils)["sliding_window_inference"],
        )

    def from_numpy(self, array: HostArray) -> _TorchTensor:
        return self._from_numpy(array)

    def tensor(self, data: Sequence[float], *, dtype: object) -> _TorchTensor:
        return self._tensor(data, dtype=dtype)

    def predict(self, patch: _TorchTensor) -> _TorchTensor:
        anchor = patch[(slice(None), slice(0, 1), *(slice(0, 1),) * (patch.ndim - 2))]
        return self._cat((patch * 0.5 + anchor * 0.25, patch * -0.25 + 0.125), dim=1)

    def importance(
        self,
        patch: tuple[int, ...],
        mode: Mode = "constant",
        sigma_scale: Sequence[float] | float = 0.125,
        *,
        dtype: object | None = None,
    ) -> FloatArray:
        if dtype is None:
            return cast(FloatArray, self._importance(patch, mode, sigma_scale).numpy())
        return cast(FloatArray, self._importance(patch, mode, sigma_scale, dtype=dtype).numpy())

    def patch_slices(
        self, image: Sequence[int], patch: Sequence[int], steps: Sequence[int]
    ) -> list[tuple[slice, ...]]:
        return self._patch_slices(image, patch, steps)

    def inference(
        self,
        inputs: _TorchTensor,
        roi: Sequence[int | None] | int,
        sw_batch_size: int,
        predictor: Callable[..., _TorchTensor],
        **options: object,
    ) -> HostArray:
        result = self._inference(inputs, roi, sw_batch_size, predictor, **options)
        assert not isinstance(result, (Sequence, dict))
        return result.numpy()


@pytest.fixture(scope="module")
def monai() -> _MonaiSliding:
    return _MonaiSliding()


class RejectedOptions(TypedDict, total=False):
    device: str
    buffer_steps: int
    process_fn: Callable[..., object]
    progress: bool
    sw_device: mx.Device | mx.DeviceType | str
    accumulation: Literal["numpy", "mlx"]
    predictor_input: Literal["numpy", "mlx"]
    overlap_prediction: bool


class WindowOptions(TypedDict, total=False):
    overlap: float
    mode: str
    padding_mode: str
    cval: float
    sigma_scale: float
    device: str
    buffer_steps: int | None


# Representative full-size ROI/batch combinations; each is compared directly with MONAI.
WINDOW_SETTINGS = [
    pytest.param((240, 240, 160), 1, 0.5, "constant", id="large_anisotropic"),
    pytest.param((96, 96, 96), 4, 0.25, "replicate", id="batch4_replicate"),
]


def test_float64_host_windows_preserve_sub_float32_values_against_monai(
    monai: _MonaiSliding,
) -> None:
    values = real_image((1, 1, 11, 7)).astype(np.float64) + 1e8

    def host_prediction(patch: HostArray) -> HostArray:
        anchor = patch[:, :, :1, :1]
        return np.concatenate([patch * 0.5 + anchor * 0.25, patch * -0.25 + 0.125], axis=1)

    expected = monai.inference(monai.from_numpy(values), (6, 5), 3, monai.predict, overlap=0.5)
    actual = sliding_window_inference(values, (6, 5), 3, host_prediction, overlap=0.5,
                                      predictor_input="numpy")
    np.testing.assert_array_equal(actual, expected)
    with VolumeWorkspace() as workspace:
        streamed = sliding_window_inference(values, (6, 5), 3, host_prediction, overlap=0.5,
                                            predictor_input="numpy", workspace=workspace)
        np.testing.assert_array_equal(streamed, actual)


@pytest.mark.parametrize(("axes", "reverse"), [((3, 4, 2), False), ((4, 3, 2), True)])
def test_single_window_views_preserve_input_strides_without_copying(
    axes: tuple[int, ...], reverse: bool,
) -> None:
    values = real_image((2, 2, 6, 7, 8)).transpose((0, 1, *axes))
    if reverse:
        values = values[..., ::-1]
    calls = 0

    def predict(window: FloatArray, coordinates: Coordinates) -> FloatArray:
        nonlocal calls
        calls += 1
        assert len(coordinates) == 1
        assert window.strides == values.strides
        assert np.shares_memory(window, values)
        np.testing.assert_array_equal(window, values[tuple(coordinates[0])])
        return window

    result = sliding_window_inference(
        values, (4, 4, 4), 1, predict, overlap=0.5, with_coord=True,
        predictor_input="numpy", preserve_window_strides=True,
    )
    assert calls > 1
    np.testing.assert_array_equal(result, values)


def test_mlx_windows_read_strided_input_and_weights_without_mutation() -> None:
    image = real_image((1, 1, 8, 7, 6)).swapaxes(2, 4)
    weights = np.broadcast_to(np.arange(1, 5, dtype=np.float32), (4, 4, 4))
    expected = image.copy()
    image.setflags(write=False)

    def predict(patch: mx.array) -> mx.array:
        return patch

    result = sliding_window_inference(
        image, (4, 4, 4), 1, predict, overlap=0.5, roi_weight_map=weights,
        accumulation="mlx", preserve_window_strides=True, overlap_prediction=True,
    )
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(image, expected)


@given(image=st.lists(st.integers(1, 12), min_size=1, max_size=3), data=st.data())
@settings(max_examples=60, deadline=None)
def test_dense_patch_grid_matches_monai(
    monai: _MonaiSliding, image: list[int], data: st.DataObject
) -> None:
    patch = [data.draw(st.integers(0, size + 2)) for size in image]
    steps = [data.draw(st.integers(0, min(size, roi) if roi else size))
             for size, roi in zip(image, patch, strict=True)]
    expected = monai.patch_slices(image, patch, steps)
    assert dense_patch_slices(image, patch, steps) == expected
    assert dense_patch_slices(image, patch, steps, False) == [
        tuple((section.start, section.stop) for section in window) for window in expected
    ]


def test_float16_blending_retains_sequential_count_saturation() -> None:
    # Interior voxels receive up to 18**3 unit weights. Both the sequential
    # float16 numerator and denominator stop increasing after 2048 additions.
    volume = np.full((1, 1, 35, 35, 35), 1.0, dtype=np.float16)

    def identity(patch: FloatArray) -> FloatArray:
        return patch

    actual = sliding_window_inference(
        volume, (18, 18, 18), 32, identity, overlap=0.95, predictor_input="numpy",
    )
    np.testing.assert_array_equal(actual, volume)


def mlx_predict(patch: mx.array) -> mx.array:
    anchor = patch[(slice(None), slice(0, 1), *(slice(0, 1),) * (patch.ndim - 2))]
    left, offset, right = patch * 0.5, anchor * 0.25, patch * -0.25
    eval_arrays(left, offset, right)  # Separate multiply/add, like Torch eager execution.
    return mx.concatenate([left + offset, right + 0.125], axis=1)


def assert_parity(actual: HostArray, expected: HostArray, *, exact: bool = False) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    if exact:
        assert np.array_equal(actual, expected)
    else:
        error = float(np.max(np.abs(actual.astype(np.float32) - expected.astype(np.float32))))
        # NumPy/Torch FP32 exp kernels differ by a rounding unit; weighting,
        # ordered addition, and division propagate that small Gaussian error.
        assert error <= 1e-6, f"max abs difference {error} exceeds 1e-6"


@pytest.mark.parametrize(
    ("shape", "roi", "overlap", "mode", "sw_batch_size", "accumulation", "overlap_prediction"),
    [
        ((11, 9, 7), (8, 6, 4), 0.25, "constant", 1, "numpy", False),
        ((11, 9, 7), (8, 6, 4), 0.5, "gaussian", 3, "mlx", True),
        ((3, 5, 2), (8, 8, 6), 0.5, "constant", 3, "mlx", False),
        ((3, 5, 2), (8, 8, 6), 0.25, "gaussian", 1, "numpy", True),
        ((12, 3, 8), (6, 6, 4), 0.0, "constant", 3, "numpy", True),
        ((11, 3, 8), (6, 6, 4), 0.0, "constant", 3, "mlx", False),
        ((13,), (5,), 0.5, "gaussian", 3, "numpy", False),
        ((11, 7), (5, 4), 0.25, "constant", 1, "mlx", True),
    ],
)
def test_patch_dependent_blending_matches_monai(
    monai: _MonaiSliding,
    shape: tuple[int, ...],
    roi: tuple[int, ...],
    overlap: float,
    mode: Mode,
    sw_batch_size: int,
    accumulation: Literal["numpy", "mlx"],
    overlap_prediction: bool,
) -> None:
    # Two images expose batch-crossing window groups; two channels expose channel placement.
    inputs = (real_image((2, 2, shape[0], 1))[..., 0] if len(shape) == 1
              else real_image((2, 2, *shape)))
    original = inputs.copy()
    options = WindowOptions(overlap=overlap, mode=mode, padding_mode="constant", cval=-0.25)
    expected = monai.inference(monai.from_numpy(inputs), roi, sw_batch_size, monai.predict,
                               **options)
    actual = sliding_window_inference(
        inputs, roi, sw_batch_size, mlx_predict, **options,
        accumulation=accumulation, overlap_prediction=overlap_prediction,
    )
    assert_parity(actual, expected, exact=mode == "constant")
    with VolumeWorkspace() as workspace:
        streamed = sliding_window_inference(
            inputs, roi, sw_batch_size, mlx_predict, **options, workspace=workspace,
            accumulation=accumulation, overlap_prediction=overlap_prediction,
        )
        np.testing.assert_array_equal(streamed, actual)
    assert np.array_equal(inputs, original)


@pytest.mark.parametrize(
    "mode,cval", [("constant", -0.75), ("reflect", 0), ("replicate", 0), ("circular", 0)]
)
def test_padding_modes_match_monai(
    monai: _MonaiSliding, mode: Mode, cval: float
) -> None:
    inputs = real_image((1, 2, 3, 5, 2)).swapaxes(2, 3)
    roi = (8, 6, 4)
    expected = monai.inference(monai.from_numpy(inputs / 64), roi, 1, monai.predict,
                               padding_mode=mode, cval=cval)
    actual = sliding_window_inference(inputs / 64, roi, 1, mlx_predict,
                                      padding_mode=mode, cval=cval)
    assert_parity(actual, expected, exact=True)
    resident = mx.swapaxes(mx.array(inputs.swapaxes(2, 3)), 2, 3) / 64
    device_result = sliding_window_inference(
        resident, roi, 1, mlx_predict, accumulation="mlx", padding_mode=mode, cval=cval,
        preserve_window_strides=True,
    )
    assert_parity(device_result, expected, exact=True)


@pytest.mark.parametrize(
    "patch,scale,mode",
    [
        ((8, 8, 6), 0.125, "constant"),
        ((7, 5, 3), (0.2, 0.125, 0.25), "gaussian"),
        ((1, 4, 5), 0.125, "gaussian"),
        ((8, 6, 4), 0.01, "gaussian"),
    ],
)
def test_importance_map_matches_monai_center_clamp_and_dtype(
    monai: _MonaiSliding,
    patch: tuple[int, ...],
    scale: Sequence[float] | float,
    mode: Mode,
) -> None:
    expected = monai.importance(patch, mode, scale)
    actual = compute_importance_map(patch, mode, scale)
    assert actual.dtype == np.float32
    if mode == "constant" or scale == 0.01:
        # A sufficiently narrow Gaussian is entirely clamped to 1e-3.
        assert np.array_equal(actual, expected)
    else:
        # Same FP32 separable operations; exp differs between the independent kernels.
        assert float(np.max(np.abs(actual - expected))) <= 1e-7
        assert actual.min() >= np.float32(1e-3)
        assert np.array_equal(actual, np.flip(actual))
    expected_half = monai.importance(patch, mode, scale, dtype=monai.float16)
    assert np.array_equal(compute_importance_map(patch, mode, scale, np.float16), expected_half)


@pytest.mark.parametrize("roi,sw_batch_size,overlap,padding_mode", WINDOW_SETTINGS)
def test_full_roi_window_settings_match_monai(
    monai: _MonaiSliding,
    roi: tuple[int, ...],
    sw_batch_size: int,
    overlap: float,
    padding_mode: str,
) -> None:
    # Exercise the real patch dimensions and padding without a costly network.
    shape = tuple(size - 1 for size in roi)
    inputs = real_image((1, 1, *shape))

    def predict_torch(patch: _TorchTensor) -> _TorchTensor:
        assert patch.shape == (1, 1, *roi)
        return patch * 0.5 + 0.125

    def predict_mlx(patch: mx.array) -> mx.array:
        assert patch.shape == (1, 1, *roi)
        result = patch * 0.5
        eval_arrays(result)
        return result + 0.125

    options = WindowOptions(overlap=overlap, padding_mode=padding_mode, device="cpu")
    expected = monai.inference(monai.from_numpy(inputs), roi, sw_batch_size, predict_torch,
                               **options)
    actual = sliding_window_inference(inputs, roi, sw_batch_size, predict_mlx, **options)
    assert_parity(actual, expected, exact=True)


@pytest.mark.parametrize("accumulation", ["numpy", "mlx"])
def test_cached_gaussian_map_and_coordinate_predictor_are_bitwise_equal(
    monai: _MonaiSliding,
    accumulation: Literal["numpy", "mlx"],
) -> None:
    inputs = real_image((2, 1, 9, 7))
    weight = monai.importance((6, 4), "gaussian", (0.2, 0.15))
    expected_coords: Coordinates = []
    actual_coords: Coordinates = []

    def predict_torch(
        patch: _TorchTensor, coords: Coordinates, scale: float, *, bias: float
    ) -> _TorchTensor:
        expected_coords.extend(coords)
        # MONAI starts are np.int64, so these expressions are np.float64.
        # Without dtype=patch.dtype, Torch infers FP64 offsets/predictions and
        # weights in FP64 before casting to the FP32 accumulator. MLX uses FP32.
        offsets = monai.tensor(
            [int(c[2].start) / 32 + int(c[3].start) / 64 for c in coords], dtype=patch.dtype
        )[:, None, None, None]
        return patch * scale + offsets + bias

    def predict_mlx(patch: mx.array, coords: Coordinates, scale: float, *, bias: float) -> mx.array:
        actual_coords.extend(coords)
        offsets = mx.array([int(c[2].start) / 32 + int(c[3].start) / 64 for c in coords])[
            :, None, None, None
        ]
        result = patch * scale
        eval_arrays(result)
        return result + offsets + bias

    expected = monai.inference(monai.from_numpy(inputs), (6, 4), 4, predict_torch,
                               overlap=(0.5, 0.25), roi_weight_map=monai.from_numpy(weight),
                               with_coord=True, scale=0.5, bias=0.125)
    actual = sliding_window_inference(mx.array(inputs), (6, 4), 4, predict_mlx, overlap=(0.5, 0.25),
                                      roi_weight_map=weight, with_coord=True, scale=0.5,
                                      bias=0.125, device="cpu", buffer_steps=None, buffer_dim=0,
                                      progress=False, process_fn=None, accumulation=accumulation)
    assert actual_coords == expected_coords
    assert_parity(actual, expected, exact=True)


@pytest.mark.parametrize(
    ("input_dtype", "prediction_dtype", "batch_size", "overlap_prediction"),
    [
        (np.float32, np.float16, 1, False),
        (np.float32, np.float16, 4, True),
        (np.float16, np.float32, 2, True),
        (np.float16, np.float32, 4, False),
    ],
)
def test_predictor_weighting_precedes_accumulator_dtype_conversion(
    monai: _MonaiSliding,
    input_dtype: DTypeLike,
    prediction_dtype: DTypeLike,
    batch_size: int,
    overlap_prediction: bool,
) -> None:
    inputs = real_image((1, 1, 11, 8)).astype(input_dtype)
    inputs = inputs[..., ::-1]
    original = inputs.copy()
    weight = monai.importance((6, 4), "gaussian")
    torch_dtype = monai.float16 if prediction_dtype == np.float16 else monai.float32
    mlx_dtype = mx.float16 if prediction_dtype == np.float16 else mx.float32

    def torch_half(x: _TorchTensor) -> _TorchTensor:
        return monai.predict(x).to(torch_dtype)

    def mlx_half(x: mx.array) -> mx.array:
        return mlx_predict(x).astype(mlx_dtype)

    expected = monai.inference(monai.from_numpy(np.ascontiguousarray(inputs)), (6, 4), batch_size,
                               torch_half, roi_weight_map=monai.from_numpy(weight))
    actual = sliding_window_inference(inputs, (6, 4), batch_size, mlx_half, roi_weight_map=weight,
                                      overlap_prediction=overlap_prediction)
    assert_parity(actual, expected, exact=True)
    with VolumeWorkspace() as workspace:
        streamed = sliding_window_inference(
            inputs, (6, 4), batch_size, mlx_half, roi_weight_map=weight,
            overlap_prediction=overlap_prediction, workspace=workspace,
        )
        np.testing.assert_array_equal(streamed, actual)
    np.testing.assert_array_equal(inputs, original)


@pytest.mark.parametrize("roi", [4, (None, -1)])
def test_scalar_and_fallback_roi_match_monai(
    monai: _MonaiSliding, roi: Sequence[int | None] | int
) -> None:
    inputs = real_image((1, 1, 5, 7))
    expected = monai.inference(monai.from_numpy(inputs), roi, 2, monai.predict, overlap=0.5)
    actual = sliding_window_inference(inputs, roi, 2, mlx_predict, overlap=0.5)
    assert_parity(actual, expected, exact=True)


@pytest.mark.parametrize("mode", ["constant", "gaussian"])
def test_recorded_monai_scores_coordinates_and_labels(
    mode: Mode,
) -> None:
    _, reference = load_fixture(f"sliding_window_{mode}")
    inputs, weights, bias = reference["inputs"], reference["weights"], reference["bias"]
    coordinates: list[list[int]] = []

    def predict(patch: mx.array, coords: Coordinates) -> mx.array:
        coordinates.extend([[int(s.start) for s in coord[2:]] for coord in coords])
        result = patch * mx.array(weights)
        eval_arrays(result)  # Torch's eager multiplication precedes addition.
        return result + mx.array(bias)

    roi = tuple(map(int, reference["roi_size"]))
    actual = sliding_window_inference(inputs, roi, 1, predict, mode=mode,
                                      padding_mode="replicate", with_coord=True)
    assert_parity(actual, reference["scores"], exact=mode == "constant")
    np.testing.assert_array_equal(coordinates, reference["coordinates"])
    # MONAI AsDiscrete(argmax=True): channel indices, with first-index ties.
    # Background thresholds and external class-id remaps belong to model packages.
    labels = np.argmax(actual, axis=1)[:, None].astype(np.uint8)
    np.testing.assert_array_equal(labels, reference["labels"])
    reduced = sliding_window_labels(
        inputs, roi, 1, lambda patch: predict(patch, []), mode=mode, padding_mode="replicate",
    )
    assert reduced.dtype == np.uint16
    np.testing.assert_array_equal(reduced[:, None], reference["labels"])


@pytest.mark.parametrize("mode", ["constant", "gaussian"])
def test_label_slabs_preserve_ties_across_images_and_ring_wraps(mode: Mode) -> None:
    inputs = mx.swapaxes(mx.array(real_image((2, 1, 13, 3, 8))), 3, 4)
    roi = (5, 6, 6)

    def predict(patch: mx.array) -> mx.array:
        scores = mlx_predict(patch)
        return mx.concatenate([scores, scores], axis=1)

    logits = sliding_window_inference(
        inputs, roi, 5, predict, mode=mode, overlap=0.5, accumulation="mlx",
    )
    labels = sliding_window_labels(inputs, roi, 5, predict, mode=mode, overlap=0.5)
    np.testing.assert_array_equal(labels, np.argmax(logits, axis=1))


def test_label_inference_rejects_nonfinite_values_even_outside_the_crop() -> None:
    inputs = np.zeros((1, 1, 3, 4, 4), dtype=np.float32)

    def invalid_padding(patch: mx.array) -> mx.array:
        return cast(IndexedUpdates, patch.at)[:, :, :1].add(float("nan"))

    with pytest.raises(ValueError, match="non-finite"):
        sliding_window_labels(inputs, 6, 1, invalid_padding)


@pytest.mark.parametrize("sw_device", [None, "gpu", mx.Device(mx.gpu)])
def test_gpu_device_forms_are_explicitly_admitted(
    sw_device: mx.Device | mx.DeviceType | str | None,
) -> None:
    inputs = np.arange(12, dtype=np.float32).reshape(1, 1, 3, 4)

    def predict(patch: mx.array) -> mx.array:
        assert mx.default_device().type == mx.gpu
        return patch

    actual = sliding_window_inference(inputs, (2, 3), 2, predict, sw_device=sw_device)
    assert np.array_equal(actual, inputs)


@pytest.mark.parametrize(
    "options,error",
    [
        ({"overlap": 1}, ValueError),
        ({"buffer_steps": 2}, NotImplementedError),
        ({"progress": True}, NotImplementedError),
        ({"process_fn": np.abs}, NotImplementedError),
        ({"device": "gpu"}, ValueError),
        ({"sw_device": mx.cpu}, ValueError),
        ({"accumulation": "mlx", "predictor_input": "numpy"}, ValueError),
    ],
)
def test_invalid_or_unimplemented_options_fail_before_prediction(
    options: RejectedOptions, error: type[Exception]
) -> None:
    def unexpected_call(_: mx.array) -> Never:
        pytest.fail("invalid request reached predictor")

    with pytest.raises(error):
        sliding_window_inference(
            np.zeros((1, 1, 3, 3), dtype=np.float32), 4, 1, unexpected_call, **options
        )


def multiple_outputs(x: mx.array) -> tuple[mx.array, mx.array]:
    return x, x


def scaled_output(x: mx.array) -> mx.array:
    return x[:, :, ::2, ::2]


@pytest.mark.parametrize(
    "predictor,error", [(multiple_outputs, TypeError), (scaled_output, ValueError)],
)
@pytest.mark.parametrize("overlap_prediction", [False, True])
def test_unsupported_predictor_outputs_fail_explicitly(
    predictor: Callable[[mx.array], object], error: type[Exception], overlap_prediction: bool,
) -> None:
    with pytest.raises(error):
        sliding_window_inference(np.zeros((1, 1, 4, 4), dtype=np.float32), 3, 1, predictor,
                                  overlap_prediction=overlap_prediction)


@pytest.mark.parametrize("accumulation", ["numpy", "mlx"])
@pytest.mark.parametrize("overlap_prediction", [False, True])
def test_check_finite_rejects_nonfinite_predictor_outputs(
    accumulation: Literal["numpy", "mlx"], overlap_prediction: bool,
) -> None:
    inputs = np.random.default_rng(0).standard_normal((1, 1, 7, 5, 5), dtype=np.float32)
    valid = sliding_window_inference(
        inputs, (4, 4, 4), 2, mlx_predict, accumulation=accumulation,
        overlap_prediction=overlap_prediction, check_finite=True,
    )
    assert np.isfinite(valid).all()

    batch_index = 0

    def bad_on_second(patch: mx.array) -> mx.array:
        nonlocal batch_index
        out = mlx_predict(patch)
        if batch_index == 1:
            return cast(IndexedUpdates, out.at)[:, :1, :1, :1, :1].add(float("nan"))
        batch_index += 1
        return out

    with pytest.raises(ValueError, match="non-finite"):
        sliding_window_inference(
            inputs, (4, 4, 4), 2, bad_on_second, accumulation=accumulation,
            overlap_prediction=overlap_prediction, check_finite=True,
        )


@pytest.mark.parametrize("channel_axis", [0, 1])
@pytest.mark.parametrize("positive_only", [False, True])
def test_reduce_label_slab_matches_numpy_ties_thresholds_and_invalid_guards(
    channel_axis: Literal[0, 1], positive_only: bool,
) -> None:
    scores_dchw = np.array(
        [
            [[[1.0, 2.0], [-0.5, 0.0]], [[1.0, 4.0], [-0.2, 0.0]], [[0.5, 3.0], [-1.0, -2.0]]],
            [[[2.0, -3.0], [5.0, 6.0]], [[2.0, -1.0], [1.0, 9.0]], [[3.0, -2.0], [2.0, 4.0]]],
        ],
        dtype=np.float32,
    )  # shape (D=2, C=3, H=2, W=2)
    counts_dhw = np.array([[[2.0, 2.0], [1.0, 1.0]], [[1.0, 4.0], [2.0, 3.0]]], dtype=np.float32)
    class_ids = np.array([10, 300, 500], dtype=np.uint16)

    norm = scores_dchw / counts_dhw[:, None, :, :]
    max_val = norm.max(axis=1)
    max_idx = norm.argmax(axis=1)
    expected = class_ids[max_idx]
    if positive_only:
        expected = np.where(max_val > 0.0, expected, np.uint16(0))

    scores_in = (
        np.moveaxis(scores_dchw, 1, 0) if channel_axis == 0 else scores_dchw
    )
    actual = reduce_label_slab(
        mx.array(scores_in),
        mx.array(counts_dhw),
        mx.array(class_ids),
        positive_only=positive_only,
        channel_axis=channel_axis,
    )
    eval_arrays(actual)
    np.testing.assert_array_equal(np.asarray(actual, dtype=np.uint16), expected)

    # NaN in a non-winning channel and zero/non-finite count must yield INVALID_LABEL.
    bad_scores = scores_in.copy()
    if channel_axis == 1:
        bad_scores[0, 2, 0, 1] = np.nan
    else:
        bad_scores[2, 0, 0, 1] = np.nan
    bad_counts = counts_dhw.copy()
    bad_counts[1, 1, 0] = 0.0
    flagged = np.asarray(
        reduce_label_slab(
            mx.array(bad_scores),
            mx.array(bad_counts),
            mx.array(class_ids),
            positive_only=positive_only,
            channel_axis=channel_axis,
        ),
        dtype=np.uint16,
    )
    assert flagged[0, 0, 1] == INVALID_LABEL
    assert flagged[1, 1, 0] == INVALID_LABEL
    assert flagged[0, 0, 0] == expected[0, 0, 0]


def test_mlx_slab_accumulator_mlx_sink_streams_without_host_float_copy() -> None:
    shape = (4, 3, 2)
    roi = (2, 2, 2)
    crop = (slice(0, 4), slice(0, 3), slice(0, 2))
    importance = mx.ones(roi, dtype=mx.float32)
    seen_argmax: list[tuple[int, int, np.ndarray]] = []

    def mlx_sink(image: int, first: int, slab: mx.array) -> None:
        reduced = mx.argmax(slab, axis=0)
        eval_arrays(reduced)
        seen_argmax.append((image, first, np.asarray(reduced, dtype=np.int32)))

    acc = MlxSlabAccumulator(shape, roi, crop, 3, importance, None, mlx_sink=mlx_sink)
    patch0 = np.zeros((3, 2, 2, 2), dtype=np.float32)
    patch0[1] = 2.0
    patch1 = np.zeros((3, 2, 2, 2), dtype=np.float32)
    patch1[2] = 4.0
    acc.add(0, (slice(0, 2), slice(0, 2), slice(0, 2)), mx.array(patch0))
    acc.add(0, (slice(0, 2), slice(1, 3), slice(0, 2)), mx.array(patch0))
    acc.add(0, (slice(1, 3), slice(0, 2), slice(0, 2)), mx.array(patch1))
    acc.add(0, (slice(1, 3), slice(1, 3), slice(0, 2)), mx.array(patch1))
    acc.add(0, (slice(2, 4), slice(0, 2), slice(0, 2)), mx.array(patch0))
    acc.add(0, (slice(2, 4), slice(1, 3), slice(0, 2)), mx.array(patch0))
    acc.finish()

    out = np.empty(shape, dtype=np.int32)
    for _img, first, vals in seen_argmax:
        out[first : first + vals.shape[0]] = vals
    assert np.all(out[0] == 1)
    assert np.all(out[1] == 2)
    assert np.all(out[2] == 2)
    assert np.all(out[3] == 1)

    with pytest.raises(ValueError, match="exactly one"):
        MlxSlabAccumulator(shape, roi, crop, 3, importance, None, mlx_sink=None)


@pytest.mark.parametrize("chunk_size", [4, 11])
@pytest.mark.parametrize("apply_importance", [False, True])
def test_channel_chunked_mlx_slab_matches_monolithic_across_ties_wraps_and_images(
    chunk_size: int, apply_importance: bool,
) -> None:
    shape = (7, 5, 4)
    roi = (4, 3, 4)
    crop = (slice(1, 6), slice(0, 5), slice(0, 4))
    channels = 11
    importance = mx.array(compute_importance_map(roi, mode="gaussian", dtype=np.float32))
    label_ids = mx.array(np.arange(100, 100 + channels, dtype=np.uint16))
    windows = dense_patch_slices(shape, roi, (2, 2, 4))
    rng = np.random.default_rng(17)
    patches_by_image: list[list[np.ndarray]] = []
    for _img in range(2):
        img_patches: list[np.ndarray] = []
        for _win in windows:
            patch = rng.normal(-1.5, 1.0, size=(channels, *roi)).astype(np.float32)
            # Create exact cross-chunk ties (channel 3 == channel 4, channel 7 == channel 8).
            patch[4, 0, 0, 0] = patch[3, 0, 0, 0]
            patch[8, :, :, :] = patch[7, :, :, :]
            img_patches.append(patch)
        patches_by_image.append(img_patches)

    def run_labels(channel_chunk: int | None, use_apply: bool) -> np.ndarray:
        out = np.empty((2, crop[0].stop - crop[0].start, shape[1], shape[2]), dtype=np.uint16)

        def sink(image: int, first: int, slab: mx.array) -> None:
            eval_arrays(slab)
            vals = np.asarray(slab, dtype=np.uint16)
            out[image, first : first + vals.shape[0]] = vals

        with MlxSlabAccumulator(
            shape, roi, crop, channels, importance, None,
            mlx_sink=sink, label_ids=label_ids, channel_chunk_size=channel_chunk,
        ) as acc:
            for image, img_patches in enumerate(patches_by_image):
                for window, patch in zip(windows, img_patches, strict=True):
                    arr = mx.array(patch)
                    if use_apply:
                        acc.add(image, window, arr, apply_importance=True)
                    else:
                        acc.add(image, window, arr * importance)
            acc.finish()
        return out

    expected_labels = run_labels(None, False)
    actual_labels = run_labels(chunk_size, apply_importance)
    np.testing.assert_array_equal(actual_labels, expected_labels)


def test_channel_chunked_label_reduction_propagates_nonfinite_and_bad_count_guards() -> None:
    shape = (4, 3, 2)
    roi = (4, 3, 2)
    crop = (slice(0, 4), slice(0, 3), slice(0, 2))
    channels = 9
    importance = mx.ones(roi, dtype=mx.float32)
    importance = cast(IndexedUpdates, importance.at)[1, 1, 1].multiply(0.0)
    label_ids = mx.array(np.arange(10, 10 + channels, dtype=np.uint16))

    patch = np.full((channels, *roi), -2.0, dtype=np.float32)
    patch[5] = 1.0  # winning channel in middle chunk
    patch[0, 0, 0, 0] = np.nan  # non-winning NaN in first chunk
    patch[8, 2, 1, 0] = np.inf  # Inf in final chunk

    results: list[np.ndarray] = []

    def sink(_image: int, _first: int, slab: mx.array) -> None:
        eval_arrays(slab)
        results.append(np.asarray(slab, dtype=np.uint16))

    with MlxSlabAccumulator(
        shape, roi, crop, channels, importance, None,
        mlx_sink=sink, label_ids=label_ids, channel_chunk_size=3,
    ) as acc:
        acc.add(0, (slice(0, 4), slice(0, 3), slice(0, 2)), mx.array(patch), apply_importance=True)
        acc.finish()

    labels = results[0]
    assert labels[0, 0, 0] == INVALID_LABEL
    assert labels[2, 1, 0] == INVALID_LABEL
    assert labels[1, 1, 1] == INVALID_LABEL
    assert labels[3, 2, 1] == 15

    with pytest.raises(ValueError, match="channel_chunk_size"):
        MlxSlabAccumulator(
            shape, roi, crop, channels, importance, None,
            mlx_sink=sink, label_ids=label_ids, channel_chunk_size=0,
        )
    with pytest.raises(ValueError, match="requires label_ids"):
        MlxSlabAccumulator(
            shape, roi, crop, channels, importance, mlx_sink=sink, channel_chunk_size=3,
        )


def test_sliding_window_labels_channel_chunked_matches_monolithic_and_lowers_metal_peak() -> None:
    inputs = np.random.default_rng(1).standard_normal((1, 1, 20, 18, 16), dtype=np.float32)
    roi = (12, 12, 16)
    channels = 32
    offsets = mx.reshape(
        mx.linspace(-1.0, 1.0, channels, dtype=mx.float32), (1, channels, 1, 1, 1)
    )

    def predict(patch: mx.array) -> mx.array:
        return patch + offsets

    expected = sliding_window_labels(inputs, roi, 1, predict, mode="gaussian", overlap=0.5)
    chunked = sliding_window_labels(
        inputs, roi, 1, predict, mode="gaussian", overlap=0.5, channel_chunk_size=6,
    )
    np.testing.assert_array_equal(chunked, expected)

    # Verify bounded Metal peak memory on a 64-channel slab accumulation workload.
    shape = (48, 64, 64)
    slab_roi = (36, 48, 64)
    slab_crop = (slice(0, 48), slice(0, 64), slice(0, 64))
    slab_channels = 64
    weights = mx.array(compute_importance_map(slab_roi, mode="gaussian", dtype=np.float32))
    ids = mx.arange(slab_channels, dtype=mx.uint16)
    eval_arrays(weights, ids)
    wins = dense_patch_slices(shape, slab_roi, (12, 16, 64))
    ch_bias = mx.reshape(
        mx.linspace(-0.5, 0.5, slab_channels, dtype=mx.float32), (slab_channels, 1, 1, 1)
    )
    eval_arrays(ch_bias)

    def measure(chunk: int | None) -> tuple[np.ndarray, int]:
        out = np.empty(shape, dtype=np.uint16)

        def sink(_img: int, first: int, slab: mx.array) -> None:
            eval_arrays(slab)
            vals = np.asarray(slab, dtype=np.uint16)
            out[first : first + vals.shape[0]] = vals

        mx.clear_cache()
        mx.reset_peak_memory()
        with MlxSlabAccumulator(
            shape, slab_roi, slab_crop, slab_channels, weights, None,
            mlx_sink=sink, label_ids=ids, channel_chunk_size=chunk,
        ) as acc:
            for idx, win in enumerate(wins):
                pred = mx.contiguous(
                    mx.broadcast_to(ch_bias + float(idx) * 0.05, (slab_channels, *slab_roi))
                )
                eval_arrays(pred)
                if chunk is None:
                    weighted = pred * weights
                    del pred
                    acc.add(0, win, weighted)
                    del weighted
                else:
                    acc.add(0, win, pred, apply_importance=True)
                    del pred
                mx.synchronize()
            acc.finish()
        return out, int(mx.get_peak_memory())

    mono_out, mono_peak = measure(None)
    chunk_out, chunk_peak = measure(8)
    np.testing.assert_array_equal(chunk_out, mono_out)
    assert chunk_peak < mono_peak * 0.65
