"""The ``MODEL`` mapping a runtime package registers in the ``medmlx.models`` entry points."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import NotRequired, TypedDict


class EstimateImage(TypedDict):
    """Header-only input supplied to a provider's MLX allocation estimator."""

    parameter: str
    shape: list[int]
    spacing_mm: list[float] | None


def physical_extent_mm(image: EstimateImage) -> list[float] | None:
    """Return finite, positive 3D extents suitable for estimating network allocations."""
    shape, spacing = image["shape"], image["spacing_mm"]
    if len(shape) != 3 or not spacing or len(spacing) != 3:
        return None
    if any(n <= 0 or not 0 < mm < math.inf for n, mm in zip(shape, spacing, strict=True)):
        return None
    extent = [n * mm for n, mm in zip(shape, spacing, strict=True)]
    return extent if all(0 < x < 2**31 for x in extent) else None


class ImageInput(TypedDict):
    """Acquisition facts for one image, independent of its filename."""

    modality: str
    phase: NotRequired[str]
    sequence: NotRequired[str]
    contrast: NotRequired[str]
    units: NotRequired[str]
    tracer: NotRequired[str]


class InputOption(TypedDict):
    """One complete set of images, keyed by runner argument or image_paths channel."""

    images: dict[str, ImageInput]
    same_grid: NotRequired[bool]
    arguments: NotRequired[dict[str, str | bool]]


class ModelDeclaration(TypedDict):
    """One model declaration, with exactly the fields MedMLX discovery accepts.

    Annotating ``MODEL: ModelDeclaration`` lets a type checker reject a
    misspelled or mistyped field that discovery would otherwise report only as
    a warning or error at runtime. ``id`` uses lowercase letters, digits, ``.``,
    ``_`` and ``-``; ``run``, ``readiness``, ``cohort`` and ``train`` are
    ``module:attribute`` references. An optional field set to None counts as
    absent. ``labels`` keys are integer label values, or their decimal text.
    ``example_arguments`` must be one finite JSON object, and ``weights_from``
    maps each weight argument to the model ID whose automatic weights it uses.
    """

    id: str
    label: str
    task: str
    # Each option stands alone. All images within the chosen option are required.
    input_requirements: NotRequired[list[InputOption] | None]
    run: NotRequired[str | None]
    readiness: NotRequired[str | None]
    summary: NotRequired[str | None]
    superseded_by: NotRequired[str | None]
    species: NotRequired[str | None]
    cohort: NotRequired[str | None]
    train: NotRequired[str | None]
    # Pure keyword validator on bound runner arguments, including defaults.
    validate_arguments: NotRequired[str | None]
    # Optional read-only check for the exact files required by a bound request.
    missing_cached_files: NotRequired[str | None]
    requires_weights: NotRequired[bool]
    setup_supported: NotRequired[bool]
    labels: NotRequired[Mapping[int, str] | Mapping[str, str] | None]
    example_arguments: NotRequired[Mapping[str, object] | None]
    peak_memory_gb: NotRequired[float | None]
    estimate_peak_bytes: NotRequired[str | None]
    # Other consumers of the same entry point validate these optional fields.
    devices: NotRequired[list[str] | tuple[str, ...]]
    tensor_contract: NotRequired[Mapping[str, object]]
    weights_from: NotRequired[Mapping[str, str] | None]


__all__ = ["EstimateImage", "ImageInput", "InputOption", "ModelDeclaration", "physical_extent_mm"]
