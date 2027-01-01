"""Preserve primitive math across supported 3D rewrite shapes and parameters."""

from collections.abc import Sequence
from contextlib import AbstractContextManager
from typing import Protocol, cast

import pytest
import torch

from medmlx_convert.boundary import as_array, as_tensor
from medmlx_convert.evidence import compare_output
from medmlx_convert.guidance import require_transform_parity
from medmlx_convert.rewrites import (
    SeparableAvgPool3d,
    SeparableMaxPool3d,
    SeparableTrilinearUpsample,
    StridedTransposedConv3d,
    TiledGroupNorm,
    TiledInstanceNorm3d,
    ZeroInsertTransposedConv3d,
)


class _TorchRandom(Protocol):
    """Typed protocol for ``torch.random.fork_rng`` (unannotated upstream)."""

    def fork_rng(
        self, devices: Sequence[int | str | torch.device] | None = None,
    ) -> AbstractContextManager[None]: ...


def compare(source: torch.nn.Module, candidate: torch.nn.Module, image: torch.Tensor) -> None:
    with torch.no_grad():
        reference = as_tensor(source.eval()(image))
        actual = as_tensor(candidate.eval()(image))
    decision = compare_output(
        "primitive_rewrite", "features", as_array(actual.numpy()),
        as_array(reference.numpy()), 1e-4,
    )
    require_transform_parity((decision,))


@pytest.mark.parametrize(("size", "stride", "bias"), [(2, 1, False), (3, 2, True), (5, 3, False)])
def test_nonoverlapping_transposed_convolution(size: int, stride: int, bias: bool) -> None:
    # Installed Torch's contextmanager restores CPU RNG state but lacks annotations.
    with cast(_TorchRandom, torch.random).fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        source = torch.nn.ConvTranspose3d(2, 3, (stride, 2, 1), stride=(stride, 2, 1), bias=bias)
        image = torch.randn(1, 2, size, size + 1, size)
        compare(source, StridedTransposedConv3d(source), image)


@pytest.mark.parametrize(
    ("size", "stride", "padding"), [(2, 1, 0), (3, 2, 1), (5, 2, 0), (4, 1, 1)]
)
def test_overlapping_transposed_convolution(size: int, stride: int, padding: int) -> None:
    with cast(_TorchRandom, torch.random).fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        source = torch.nn.ConvTranspose3d(2, 3, 3, stride=stride, padding=padding,
                                          output_padding=stride - 1)
        compare(source, ZeroInsertTransposedConv3d(source), torch.randn(1, 2, size, size, size))


@pytest.mark.parametrize(
    ("shape", "affine", "scale"),
    [
        ((2, 3, 5), False, 0.0),
        ((9, 11, 13), True, 1e-4),
        ((1, 1, 1031), False, 1.0),
        ((1, 1, 1048583), True, 1.0),
    ],
)
def test_tiled_normalization(shape: tuple[int, int, int], affine: bool, scale: float) -> None:
    """Keep batch/group counts, epsilon and partial tiles correct, even near zero variance."""
    image = 2.75 + scale * torch.randn(
        (2, 4, *shape), generator=torch.Generator().manual_seed(0),
    )
    instance = torch.nn.InstanceNorm3d(4, affine=affine, eps=1e-3)
    group = torch.nn.GroupNorm(2, 4, affine=affine, eps=1e-3)
    for source in (instance, group):
        if affine:
            with torch.no_grad():
                source.weight.copy_(torch.tensor([0.123456, 0.7, 1.1, 1.987654]))
                source.bias.copy_(torch.tensor([-0.3, 0.5, 0.7, -0.9]))
    for source, candidate in ((instance, TiledInstanceNorm3d(instance)),
                              (group, TiledGroupNorm(group))):
        # Near-constant unscaled outputs magnify the source's FP32 affine
        # cancellation in relative metrics. Keep the same 1e-4 absolute contract
        # and check the mathematical result against a float64 source as well.
        with torch.no_grad():
            actual = as_tensor(candidate.eval()(image))
            expected = as_tensor(source.eval()(image))
            precise = as_tensor(source.double()(image.double())).float()
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-4)
        torch.testing.assert_close(actual, precise, rtol=0, atol=1e-4)


@pytest.mark.parametrize(("size", "padding", "stride"), [(3, 0, 1), (4, 1, 2), (7, 1, 1)])
def test_separable_max_pool(size: int, padding: int, stride: int) -> None:
    image = torch.randn((1, 2, size, size + 1, size), generator=torch.Generator().manual_seed(0))
    source = torch.nn.MaxPool3d(2, stride=stride, padding=padding)
    compare(source, SeparableMaxPool3d(source), image)


@pytest.mark.parametrize(
    ("size", "padding", "stride", "ceil", "include", "divisor"),
    [
        (3, 0, 1, False, True, None),
        (5, 1, 2, True, False, None),
        (6, 1, 3, True, True, 4),
        (7, 0, 2, False, False, 7),
    ],
)
def test_separable_average_pool(size: int, padding: int, stride: int,
                                ceil: bool, include: bool, divisor: int | None) -> None:
    image = torch.randn((1, 2, size, size + 1, size), generator=torch.Generator().manual_seed(0))
    source = torch.nn.AvgPool3d((2, 3, 2), stride=(stride, 2, 1), padding=padding,
                              ceil_mode=ceil, count_include_pad=include, divisor_override=divisor)
    compare(source, SeparableAvgPool3d(source), image)


@pytest.mark.parametrize(
    ("size", "align", "scale", "recompute"),
    [
        (5, False, (1.5, 1.5, 1.5), None),
        (3, True, (0.5, 1.0, 2.0), False),
        (4, False, (0.75, 2.5, 1.5), True),
        (2, True, (2.0, 0.75, 1.0), None),
    ],
)
def test_separable_trilinear_interpolation(
    size: int, align: bool, scale: tuple[float, float, float], recompute: bool | None,
) -> None:
    image = torch.randn((1, 2, size, size + 1, size), generator=torch.Generator().manual_seed(0))
    source = torch.nn.Upsample(scale_factor=scale, mode="trilinear", align_corners=align,
                               recompute_scale_factor=recompute)
    compare(source, SeparableTrilinearUpsample(source), image)
