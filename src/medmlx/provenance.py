"""Reproducible workflow settings without staging paths, prompts or model output."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import cast

from medmlx_core.weights import weights_revision

from medmlx import registry
from medmlx.payloads import JsonValue


def segmentation_producer(model_id: str | None, details: JsonValue) -> str | None:
    """Name the segmenter behind a mask, including masks produced by built-in workflows."""
    info = details if isinstance(details, dict) else {}
    reported = info.get("model_id")
    inner = reported.strip() if isinstance(reported, str) else ""
    if model_id == "measure":
        return None if info.get("mode") == "mask_only" else (inner or None)
    if model_id == "segment-radiomics":
        # The workflow runs TotalSegmentator unless it reports a different producer.
        return (inner or None) if "model_id" in info else "totalsegmentator"
    if model_id and inner:
        # Only workflows delegate segmentation. A provider may use model_id
        # for a checkpoint or architecture unrelated to its registration.
        try:
            if registry.get_model(model_id).task == registry.WORKFLOW_TASK:
                return inner
        except LookupError:
            pass
    return model_id or None


def installed(package: str) -> str | None:
    """A source-only provider can be importable without distribution metadata."""
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _setting(value: object) -> JsonValue:
    if isinstance(value, bool | str | int) or value is None:
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if isinstance(value, list | tuple):
        return [_setting(v) for v in cast(list[object] | tuple[object, ...], value)]
    if isinstance(value, Mapping):
        return parameters(cast(Mapping[str, object], value))
    return None


def parameters(
    arguments: Mapping[str, object], runner: Callable[..., object] | None = None,
) -> dict[str, JsonValue]:
    """Bind provider defaults, including preparation defaults for warm runs."""
    if runner is not None:
        bound = inspect.signature(runner).bind_partial(**arguments)
        bound.apply_defaults()
        arguments = bound.arguments
    return {
        str(k): _setting(v) for k, v in arguments.items()
        if not str(k).endswith(("_path", "_paths", "_dir", "_file"))
        and str(k) not in {"prompt", "case_id", "messages", "text", "tool_history"}
        and not isinstance(v, Path)
    }


def provider(
    package: str | None, provider_version: str | None, settings: Mapping[str, JsonValue],
    *, weights_path: str | Path | None = None, result: object = None,
) -> dict[str, JsonValue]:
    """Prefer the actual loaded revision and precision, never a configured download pin."""
    details: Mapping[str, object] = {}
    if isinstance(result, Mapping):
        raw = cast(Mapping[str, object], result).get("details")
        if isinstance(raw, Mapping):
            details = cast(Mapping[str, object], raw)
    revision = details.get("weights_revision")
    if revision is None and weights_path is not None:
        revision = weights_revision(weights_path)
    effective = dict(settings)
    for key in (
        "precision", "folds", "backend", "mode", "chunk_size", "patch_size",
        "source_profile", "configuration", "step_fraction", "use_mirroring",
        "training_labels", "regions_class_order",
    ):
        if key in details:
            effective[key] = _setting(details[key])
    return {
        "package": package, "version": provider_version,
        "weights_revision": _setting(revision), "precision": effective.get("precision"),
        "parameters": effective,
    }


def workflow(
    providers: dict[str, JsonValue], settings: dict[str, JsonValue],
    transformations: dict[str, JsonValue],
) -> dict[str, JsonValue]:
    """Create a JSON-safe record shared by the workflow report and run details."""
    return {
        "medmlx": installed("medmlx"), "medmlx_core": installed("medmlx-core"),
        "providers": providers, "parameters": settings, "transformations": transformations,
    }


def radiomics(
    segmented: object, weights_path: str | Path | None, labels: Mapping[str, int], mode: str,
    *, multiple: bool, segment: Callable[..., object],
) -> dict[str, JsonValue]:
    """Link the provider's exact per-region settings and grids to the segmentation run."""
    return workflow(
        {
            "totalsegmentator": provider(
                "totalsegmentator-mlx", installed("totalsegmentator-mlx"),
                parameters({"classes": list(labels), "mode": mode}, segment),
                weights_path=weights_path, result=segmented,
            ),
            "mlxradiomics": provider(
                "mlxradiomics", installed("mlxradiomics"),
                parameters({"labels": labels, "voxel": False, "precision": "float32"}),
            ),
        },
        parameters({"labels": labels, "mode": mode}),
        {"segmentation_grid": "image_path", "radiomics_output": "features",
         "settings_and_grids": (
             "regions[].report.details.execution" if multiple else "details.execution"
         )},
    )
