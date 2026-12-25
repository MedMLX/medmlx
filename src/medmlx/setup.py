"""Optional pre-downloads for models that obtain weights automatically on first use.

Supported learned-weight models return one folder as ``weights_path``. Workflows
that declare ``weights_from`` return one folder per weight argument, prepared as
the models they name. The core weights helper owns every Hub mapping. This
module does not load or qualify checkpoints.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import cache, partial
from pathlib import Path
from typing import TypedDict

from medmlx_core.errors import MedmlxError
from medmlx_core.weights import (
    DownloadProgress,
    cached_weights,
    weights_dir,
    weights_repo,
    weights_revision,
)

from medmlx import registry
from medmlx.payloads import DiscoveryError, JsonValue


class SetupPlan(TypedDict):
    """Read-only description of an installed model's optional pre-download.

    ``cached`` reports whether ``weights_dir`` can reuse the local download.
    It is ``None`` for weight-free or manual setup. ``revision`` is the cached
    commit, and ``weights_path`` is its folder; both are ``None`` without a cache.
    ``weights_from`` lists weights registered under other IDs. A workflow that
    uses several is cached when all of them are, and has no single
    ``weights_path`` or ``revision``.
    """

    model_id: str
    supported: bool
    package: str | None
    runtime_installed: bool
    source_url: str | None
    cached: bool | None
    weights_path: str | None
    revision: str | None
    #: Other IDs whose weights the model or workflow uses.
    weights_from: list[str]
    message: str


class SetupResult(TypedDict):
    """A model's prepared folder; weight-free models have empty arguments."""

    model_id: str
    arguments: dict[str, JsonValue]
    source_url: str | None
    revision: str | None


class SetupFailure(TypedDict):
    """One pre-download that failed; completed downloads remain reusable."""

    model_id: str
    error: str


class SetupManual(TypedDict):
    """One installed model whose weights must be supplied by hand."""

    model_id: str
    message: str


class SetupBatchResult(TypedDict):
    """Every prepared model, manual model and failure; errors prevent completion."""

    complete: bool
    models: list[SetupResult]
    manual: list[SetupManual]
    errors: list[SetupFailure]
    discovery_errors: list[DiscoveryError]


_MANUAL_SETUP_MESSAGE = "Weights are supplied by hand; see runner instructions."


def list_setup_plans() -> list[SetupPlan]:
    """Describe installed models without network access or model downloads."""
    return [_plan(spec) for spec in sorted(registry.discover().models.values(), key=lambda s: s.id)]


def setup_plan(model_id: str) -> SetupPlan:
    """Describe one installed model without preparing it; unknown IDs raise LookupError."""
    return _plan(registry.get_model(model_id))


def _supports_automatic_setup(spec: registry.ModelSpec) -> bool:
    """Whether ``spec`` can be prepared without hand-supplied local weights."""
    if not spec.setup_supported:
        return False
    if not spec.requires_weights:
        return True
    sources = [model_id for _, model_id in spec.weights_from] or [spec.id]
    return all(weights_repo(model_id) is not None for model_id in sources)


def _plan(spec: registry.ModelSpec) -> SetupPlan:
    """Describe the core-mapped source, or explain why setup is manual."""
    ready = registry.readiness(spec)
    shared = [model_id for _, model_id in spec.weights_from]
    weights_id = spec.weights_id
    repo = (
        weights_repo(weights_id)
        if weights_id and spec.requires_weights and spec.setup_supported else None
    )
    supported = _supports_automatic_setup(spec)
    folder = None if weights_id is None or repo is None else cached_weights(weights_id)
    cached = (
        (all(cached_weights(model_id) is not None for model_id in shared) if supported else None)
        if weights_id is None else None if repo is None else folder is not None
    )
    return {
        "model_id": spec.id,
        "supported": supported,
        "package": spec.package,
        "runtime_installed": ready["ready"],
        "source_url": None if repo is None else f"https://huggingface.co/{repo}",
        "cached": cached,
        "weights_path": None if folder is None else str(folder),
        "revision": None if folder is None else weights_revision(folder),
        "weights_from": shared,
        "message": (
            "Automatic setup is unavailable; see the runner instructions for required assets."
            if not supported
            else f"Pre-download the weights of {', '.join(shared)} for offline use; "
            "normal runs download on first use."
            if shared
            else "Pre-download model files for offline use; normal runs download on first use."
            if spec.requires_weights
            else "Existing masks need no weights. For a scan, set up the selected segmenter."
            if spec.run == "medmlx.workflows.measure:run"
            else "This model does not need learned weights."
        ),
    }


def setup_model(
    model_id: str, *, progress: Callable[[str], None] | None = None, refresh: bool = False,
    download_progress: Callable[[DownloadProgress], None] | None = None,
) -> SetupResult:
    """Pre-download one installed model using the same helper its runner uses.

    No inference is launched. Rerunning this resumes an interrupted download or
    reuses the completed folder offline. Runtime packages are installed with
    MedMLX's extras, not modified during a download. Explicit local folders are
    supplied as ``weights_path`` to the model run itself.

    ``progress`` receives status strings; ``download_progress`` receives byte
    events, including a final update. Unknown byte totals are ``None``.

    Raises:
        ValueError: The model requires manual asset setup.
    """
    download = partial(
        weights_dir, progress=progress, refresh=refresh, download_progress=download_progress,
    )
    return _prepare(registry.get_model(model_id), download)


def prepare(model_id: str) -> SetupResult:
    """Pre-download one model inside a supervised MedMLX job.

    The job's log tail contains status lines and JSON byte events.
    The result is the same as ``setup_model``.
    """
    return setup_model(
        model_id, progress=lambda message: print(message, flush=True),
        download_progress=lambda event: print(json.dumps(event), flush=True),
    )


def _prepare(spec: registry.ModelSpec, download: Callable[[str], Path]) -> SetupResult:
    """Prepare one supported model without inventing a source for manual assets."""
    if not spec.setup_supported:
        raise ValueError(
            f"{spec.id} does not support automatic setup; see its runner instructions for assets"
        )
    if not spec.requires_weights:
        return {"model_id": spec.id, "arguments": {}, "source_url": None, "revision": None}
    weights_id = spec.weights_id
    if weights_id is None:
        # Each argument gets the same folder its model's own runner would use.
        arguments: dict[str, JsonValue] = {
            argument: str(download(model_id)) for argument, model_id in spec.weights_from
        }
        return {"model_id": spec.id, "arguments": arguments, "source_url": None, "revision": None}
    repo = weights_repo(weights_id)
    if repo is None:
        raise ValueError(
            f"{spec.id} does not support automatic setup; see its runner instructions for assets"
        )
    directory = download(weights_id)
    return {
        "model_id": spec.id,
        "arguments": {"weights_path": str(directory)},
        "source_url": f"https://huggingface.co/{repo}",
        "revision": weights_revision(directory),
    }


def setup_all(
    *, progress: Callable[[str], None] | None = None, refresh: bool = False,
    download_progress: Callable[[DownloadProgress], None] | None = None,
) -> SetupBatchResult:
    """Pre-download every installed model that supports automatic setup.

    Models whose assets must be supplied by hand are reported under ``manual``
    without marking the batch incomplete. Download and preparation failures
    (``MedmlxError``, ``OSError`` and ``ValueError``) are collected in
    ``errors`` so remaining models still run; unexpected errors and interrupts
    propagate immediately. All discovery errors are returned in
    ``discovery_errors``. ``complete`` is true for a nonempty model list with
    no ``errors`` or ``discovery_errors``. Completed model caches survive for
    the next attempt. Within the batch each successful download serves every
    model or workflow that needs that weight ID, and a later use retries a
    failed download. Both callbacks have the same meaning as in
    ``setup_model``.
    """
    discovery = registry.discover()
    models = sorted(discovery.models.values(), key=lambda spec: spec.id)
    downloadable = [spec for spec in models if _supports_automatic_setup(spec)]
    manual: list[SetupManual] = [
        {"model_id": spec.id, "message": _MANUAL_SETUP_MESSAGE}
        for spec in models if not _supports_automatic_setup(spec)
    ]
    results: list[SetupResult] = []
    errors: list[SetupFailure] = []
    download = cache(partial(
        weights_dir, progress=progress, refresh=refresh, download_progress=download_progress,
    ))
    for index, spec in enumerate(downloadable, start=1):
        if progress:
            progress(f"Preparing {spec.id} · {index} of {len(downloadable)}")
        try:
            results.append(_prepare(spec, download))
        except (MedmlxError, OSError, ValueError) as error:
            errors.append({"model_id": spec.id, "error": str(error) or type(error).__name__})
    return {
        "complete": bool(models) and not errors and not discovery.errors,
        "models": results,
        "manual": manual,
        "errors": errors,
        "discovery_errors": discovery.errors,
    }


__all__ = ["DownloadProgress", "list_setup_plans", "setup_all", "setup_model", "setup_plan"]
