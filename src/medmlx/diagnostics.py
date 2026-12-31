"""Local installation checks with a fixed, shareable output schema."""

from __future__ import annotations

import json
import math
import os
import platform
import subprocess
from contextlib import suppress
from importlib import metadata
from typing import Literal, TypedDict, cast

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

from medmlx import families, memory, probe
from medmlx._process import worker_command

_METADATA_ERRORS = (metadata.PackageNotFoundError, OSError, ValueError, KeyError, TypeError)
_WORKFLOW_EXTRAS = {
    "segment-radiomics": "segment,vision",
    "reason-ct-tools": "reason-tools",
    "measure": "all",
    "compare-scans": "all",
}


class ModelHealth(TypedDict):
    """Aggregate provider checks and managed weight sources, counted per model."""

    total: int
    passed: int
    discovery_errors: int
    cached: int
    download: int
    manual: int
    not_required: int
    peak_gb: float | None


class DoctorReport(TypedDict):
    """A local diagnostic report. Only blocking failures set status to error."""

    status: Literal["ok", "warning", "error"]
    python: str
    packages: dict[str, str | None]
    apple_silicon: bool
    metal_available: bool | None
    total_gb: float | None
    available_gb: float | None
    scope: Literal["installed", "selected"]
    models: ModelHealth | None
    errors: list[str]
    warnings: list[str]
    tips: list[str]


def _version(value: str | None) -> str | None:
    """Drop local version suffixes, which can contain private build identifiers."""
    if value is None:
        return None
    try:
        return Version(value).public
    except (InvalidVersion, TypeError):
        return None


def _models(model_id: str | None) -> ModelHealth:
    """Contain provider output, imports and native failures outside the calling process."""
    # Match the inference worker. Importing from the caller's sys.path could
    # make a provider that is only on PYTHONPATH appear runnable.
    completed = subprocess.run(
        worker_command("medmlx._doctor"),
        input=json.dumps(model_id), text=True, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, check=True, timeout=90,
        env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
    )
    # Even a native write to stdout must not inject free text into a report.
    raw: object = json.loads(completed.stdout)
    if not isinstance(raw, dict):
        raise ValueError("Invalid provider summary")
    data = cast(dict[str, object], raw)
    keys = {"total", "passed", "discovery_errors", "cached", "download", "manual", "not_required"}
    if set(data) != keys | {"peak_gb"} or any(type(data[key]) is not int for key in keys):
        raise ValueError("Invalid provider counts")
    peak = data["peak_gb"]
    if peak is not None and (
        isinstance(peak, bool) or not isinstance(peak, int | float)
        or not math.isfinite(peak) or peak < 0
    ):
        raise ValueError("Invalid memory estimate")
    return cast(ModelHealth, raw)


def _gb(size: int | None) -> float | None:
    return None if size is None else round(size / 1e9, 2)


def _install_tip(model_id: str | None) -> str | None:
    """Use only known install groups. A package name can reveal the selected ID."""
    if model_id is None:
        return None
    extra = _WORKFLOW_EXTRAS.get(model_id)
    if extra is None and (target := families.install_target(model_id)):
        _, extra = target
    return f'Run uv pip install "medmlx[{extra}]".' if extra else None


def _check_install(python: str, packages: dict[str, str | None], errors: list[str]) -> None:
    """Read installed requirements without printing paths or malformed metadata."""
    try:
        package = metadata.distribution("medmlx")
        packages["medmlx"] = _version(package.version)
        if not packages["medmlx"]:
            raise ValueError("Missing package version")
        supported = package.metadata.get("Requires-Python")
        if supported and not SpecifierSet(supported).contains(python):
            errors.append("Use a supported Python version from the MedMLX installation guide.")
        for text in package.requires or ():
            requirement = Requirement(text)
            if canonicalize_name(requirement.name) == "medmlx-core":
                core = packages["medmlx-core"]
                if not core or not requirement.specifier.contains(core):
                    errors.append("Reinstall MedMLX with its matching medmlx-core dependency.")
                break
    except _METADATA_ERRORS:
        errors.append("Missing or invalid package metadata. Reinstall MedMLX in this environment.")


def doctor(model_id: str | None = None) -> DoctorReport:
    """Check this installation or one model without inference or model downloads.

    The default checks installed model runtimes. Select an optional workflow by ID
    to include its dependencies. Provider readiness is separate from Metal, memory
    and weight availability. The report excludes input IDs, paths, device names,
    provider messages, environment values and job details. It cannot verify a
    particular input or the contents of a checkpoint.
    """
    errors: list[str] = []
    warnings: list[str] = []
    tips: list[str] = []
    python = platform.python_version()
    silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
    packages: dict[str, str | None] = {"medmlx": None, "medmlx-core": None, "mlx": None}
    metal: bool | None = None
    try:
        runtime = probe.runtime_info()
        packages.update({name: _version(runtime["packages"].get(name))
                         for name in ("medmlx-core", "mlx")})
        available_metal = runtime["mlx"].get("metal_available")
        metal = available_metal if type(available_metal) is bool else None
        usable = runtime["mlx"]["usable"]
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        errors.append("The MLX probe failed. Check the Python environment with medmlx runtime.")
        # A failed GPU probe does not imply the packages are missing.
        for name in ("medmlx-core", "mlx"):
            with suppress(*_METADATA_ERRORS):
                packages[name] = _version(metadata.version(name))
    else:
        if not silicon:
            errors.append("Run native arm64 Python on an Apple Silicon Mac with macOS.")
        elif not packages["mlx"]:
            errors.append("MLX is missing or its metadata is invalid. Reinstall MLX here.")
        elif not usable:
            errors.append("MLX could not verify Metal. Check medmlx runtime locally.")
    _check_install(python, packages, errors)

    total = memory.total_bytes()
    available = memory.available_bytes()
    if available is None or total is None:
        warnings.append("Memory information is incomplete. Check Activity Monitor before a run.")
    try:
        memory.max_runs()
    except ValueError:
        errors.append("Set MEDMLX_MAX_RUNS to a positive integer or unset it.")

    models = None
    try:
        models = _models(model_id)
    except subprocess.TimeoutExpired:
        errors.append("Provider checks timed out. Retry with one model ID.")
    except subprocess.CalledProcessError as error:
        if error.returncode < 0:
            errors.append("Provider worker crashed. Check medmlx readiness --only-unready locally.")
        else:
            errors.append(
                "Provider worker failed. Check that MedMLX and its model packages share a "
                "virtual environment. Workers ignore user-site installs and PYTHONPATH."
            )
    except (OSError, ValueError, subprocess.SubprocessError):
        errors.append("Provider checks failed. Inspect medmlx packages and the cache locally.")
    else:
        if models["discovery_errors"] and (model_id is None or not models["total"]):
            errors.append("Model discovery failed for some entries. Inspect medmlx models locally.")
        if not models["total"]:
            if model_id is None:
                warnings.append('No model runtimes found. Try uv pip install "medmlx[segment]".')
            else:
                hint = _install_tip(model_id) or (
                    "Check the ID and confirm the provider is in the same virtual environment."
                )
                errors.append(f"Requested model unavailable. {hint}")
        elif models["passed"] < models["total"]:
            errors.append("Provider check failed. " + (
                _install_tip(model_id) or "Inspect medmlx readiness --only-unready locally."
            ))
        peak = models["peak_gb"]
        if peak is not None and total is not None and peak * 1e9 > total:
            warnings.append("Model peak exceeds physical memory. Consider a smaller model.")
        elif peak is not None and available is not None and peak * 1e9 > available:
            warnings.append("Model peak exceeds available memory. Free memory before running.")
        if model_id is not None and models["passed"] and models["download"]:
            tips.append("For offline use, cache the weights with medmlx setup MODEL_ID.")
        if model_id is not None and models["passed"] and models["manual"]:
            tips.append("Supply local weights. See medmlx describe MODEL_ID for the arguments.")

    return {
        "status": "error" if errors else "warning" if warnings else "ok",
        "python": python, "packages": packages, "apple_silicon": silicon,
        "metal_available": metal, "total_gb": _gb(total), "available_gb": _gb(available),
        "scope": "installed" if model_id is None else "selected",
        "models": models, "errors": errors, "warnings": warnings, "tips": tips,
    }
