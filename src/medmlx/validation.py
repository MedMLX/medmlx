"""Check provider arguments, image headers, weights and memory without inference."""

from __future__ import annotations

import gzip
import inspect
import math
import os
import struct
import zlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import cast

from medmlx_core.declarations import EstimateImage, physical_extent_mm
from medmlx_core.errors import MissingDependencyError
from medmlx_core.weights import cached_weights, weights_repo

from medmlx import dicom_run, memory, registry
from medmlx.payloads import (
    ImageCheck,
    JsonValue,
    MemoryStatus,
    MlxProbe,
    ModelReadiness,
    PathCheck,
    ReadinessPayload,
    ReadinessSummary,
    RunCheck,
    WeightsCheck,
)
from medmlx.probe import runtime_info
from medmlx.restricted import is_path_key

_NIFTI_SUFFIXES = (".nii", ".nii.gz")

MLX_HINT = "Use macOS arm64 (Apple Silicon) with MLX installed and Metal available."


def root_directory(root: str | Path | None) -> Path:
    """Resolve a run root, expanding ``~``; the current directory when ``root`` is None.

    Raises:
        NotADirectoryError: The root is not an existing directory.
    """
    directory = Path.cwd() if root is None else Path(root).expanduser().resolve()
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    return directory


def _install_check(
    spec: registry.ModelSpec, mlx: MlxProbe, snapshot: memory.ReadinessMemory,
) -> ModelReadiness:
    """Combine the provider/import check with the shared Metal probe for one model."""
    runtime = registry.readiness(spec)
    ready = runtime["ready"]
    hint = runtime["setup_hint"]
    reasons = [str(runtime["reason"])] if runtime["reason"] else []
    if not mlx["usable"]:
        ready = False
        hint = hint or MLX_HINT
        reasons.append(f"MLX is not usable: {mlx.get('reason')}")
    return {
        "id": spec.id, "runtime_ready": ready, "reason": "; ".join(reasons) or None,
        "setup_hint": hint, "weights": weights_check(spec, None, Path.cwd()),
        "memory": snapshot.check(spec.id, spec.version, spec.peak_memory_gb),
    }


def model_readiness(
    model_ids: Sequence[str] | None = None,
    *,
    limit: int | None = None,
    offset: int = 0,
    only_unready: bool = False,
) -> ReadinessPayload:
    """Check that models are installed and that MLX can use Metal, without running them.

    ``runtime_ready`` combines the provider's ``readiness`` (or, without one, an
    import of its runner) with the Metal probe. ``weights`` says where a run
    without ``weights_path`` would get its weights and ``memory`` whether a run
    would be admitted now. ``summary`` counts every checked model; ``limit`` and
    ``offset`` page through ``models`` (all rows by default) and ``only_unready``
    keeps models whose runtime is not ready.

    Raises:
        LookupError: A requested id is not discovered.
        ValueError: ``limit`` or ``offset`` is out of bounds.
    """
    if offset < 0:
        raise ValueError("offset must be non-negative")
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")
    discovery = registry.discover()
    if model_ids:
        specs = [discovery.get_model(model_id) for model_id in model_ids]
    else:
        specs = sorted(discovery.models.values(), key=lambda item: item.id)
    mlx = runtime_info()["mlx"]
    checked: list[ModelReadiness] = []
    if specs:
        snapshot = memory.ReadinessMemory()
        checked = [_install_check(spec, mlx, snapshot) for spec in specs]
    summary: ReadinessSummary = {
        "total_models": len(checked),
        "runtime_ready_count": sum(1 for row in checked if row["runtime_ready"]),
        "runtime_not_ready_count": sum(1 for row in checked if not row["runtime_ready"]),
        "weights_cached_count": sum(1 for row in checked if row["weights"]["source"] == "cache"),
        "weights_download_count": sum(
            1 for row in checked if row["weights"]["source"] == "download"
        ),
        "weights_manual_count": sum(1 for row in checked if row["weights"]["source"] == "manual"),
        "not_ready_ids": [row["id"] for row in checked if not row["runtime_ready"]],
        "manual_weights_ids": [
            row["id"] for row in checked if row["weights"]["source"] == "manual"
        ],
    }
    filtered = [row for row in checked if not row["runtime_ready"]] if only_unready else checked
    total_count = len(filtered)
    page = filtered[offset:] if limit is None else filtered[offset : offset + limit]
    has_more = offset + len(page) < total_count
    return {
        "mlx_usable": mlx["usable"],
        "models": page,
        "total_count": total_count,
        "offset": offset,
        "has_more": has_more,
        "summary": summary,
    }


def check_run(
    model_id: str,
    /,
    *,
    root: str | Path | None = None,
    **arguments: JsonValue,
) -> RunCheck:
    """Check one run of a model without inference, downloads or output writes.

    The keyword arguments are the runner's (plus optional ``series_uid`` when an
    image input is a multi-series DICOM folder); ``root`` is MedMLX's own. See
    ``check_run_arguments`` for the checks and the result.
    """
    return check_run_arguments(model_id, arguments, root=root)


def bind_run_arguments(
    spec: registry.ModelSpec,
    runner: Callable[..., object],
    arguments: Mapping[str, JsonValue],
    *,
    series_uid: dicom_run.SeriesUidInput = None,
) -> tuple[registry.ProviderCall, dict[str, JsonValue], dicom_run.SeriesUid]:
    """Bind a direct run and retain the caller's options for DICOM inspection."""
    supplied, resolved_series_uid = dicom_run.extract_series_uid(
        arguments, series_uid, declared_params=inspect.signature(runner).parameters,
    )
    plan = registry.ProviderCall.bind(
        spec, runner, registry.bound_arguments(spec, runner, supplied),
    )
    return plan, supplied, resolved_series_uid


def check_run_arguments(
    model_id: str,
    arguments: Mapping[str, JsonValue],
    *,
    root: str | Path | None = None,
    series_uid: dicom_run.SeriesUidInput = None,
    _inspect_dicom: bool = True,
) -> RunCheck:
    """Check one run given its runner arguments as a mapping, as the CLI and MCP do.

    ``run_ready=False`` identifies a known blocker. ``run_ready=True`` means every
    check passed: the runtime and Metal, argument binding, input and weight paths,
    weights supplied or already cached, and a readable NIfTI header for every input
    file. Otherwise ``run_ready=None``: no blocker was found, but something could
    not be checked, such as a non-NIfTI input or weights that the run would
    download first. A true ``run_ready`` does not prove that the weights and
    images are compatible.

    Supplied input/weight arguments named ``mask`` or ``checkpoint``, or ending in
    ``_path``, ``_paths``, ``_dir``, ``_dirs``, ``_directory``, ``_directories``,
    ``_file`` or ``_files``, are checked for existence; output parameters and
    provider defaults are excluded. NIfTI inputs
    (``.nii``, ``.nii.gz``) have their headers read. PET for a model that declares SUV
    input also has its voxels read, to refuse values in Bq/mL. Named channels declared
    on a shared grid must have matching shapes and affines. A name the runner lacks,
    ``root`` included, sets ``arguments_valid=False`` instead of raising.

    Args:
        model_id: The model to check.
        arguments: The runner's keyword arguments.
        root: Resolve relative paths against this directory, as runs do.

    Raises:
        LookupError: ``model_id`` is not discovered.
        NotADirectoryError: ``root`` is not an existing directory.
    """
    directory = root_directory(root)
    spec = registry.get_model(model_id)
    mlx = runtime_info()["mlx"]
    snapshot = memory.ReadinessMemory()
    install = _install_check(spec, mlx, snapshot)
    reasons = [install["reason"]] if install["reason"] else []
    check: RunCheck = {
        "id": spec.id, "runtime_ready": install["runtime_ready"],
        "run_ready": None if install["runtime_ready"] else False, "reason": None,
        "setup_hint": install["setup_hint"], "arguments_valid": False, "path_checks": [],
        "weights": install["weights"], "image_checks": [], "memory": install["memory"],
    }
    try:
        runner = registry.resolve(spec.run)
        plan, runner_args, resolved_series_uid = bind_run_arguments(
            spec, runner, arguments, series_uid=series_uid,
        )
        outer = plan
        if plan.nested is not None:
            plan = plan.nested
            spec = plan.spec
            runner_args = plan.arguments
            child = _install_check(spec, mlx, snapshot)
            if not child["runtime_ready"]:
                check["runtime_ready"] = False
                check["run_ready"] = False
                check["setup_hint"] = child["setup_hint"] or check["setup_hint"]
                reasons.append(f"{spec.id}: {child['reason']}")
            check["memory"] = child["memory"]
        values = plan.effective
        # A workflow can read more files than the segmentation call that it makes first.
        supplied: dict[str, object] = {**outer.arguments, **plan.arguments}
        check["path_checks"] = _check_paths(supplied, directory)
        check["weights"] = weights_check(spec, values, directory)
        check["image_checks"] = _check_images(
            check["path_checks"], measurement=model_id in dicom_run.SEGMENTING_WORKFLOWS,
        )
        time_points = {
            key: outer.arguments[key] for key in dicom_run.TIME_POINTS if key in outer.arguments
        }
        unjudged: list[str] = []
        if all(image["valid"] for image in check["image_checks"]):
            try:
                # A restricted check sees copies of the headers without the voxels.
                unjudged = dicom_run.check_suv_files(
                    spec, {**values, **time_points}, directory, header_only=not _inspect_dicom,
                )
            except ValueError as error:
                reasons.append(str(error))
                check["run_ready"] = False
        if _inspect_dicom:
            # A comparison runs the same single-image segmentation on each scan.
            folders = {
                key: folder for key, path in time_points.items()
                if isinstance(path, str)
                and (folder := directory / Path(path).expanduser()).is_dir()
            }
            if len(folders) > 1 and isinstance(resolved_series_uid, str):
                raise ValueError(f"Pass series_uid as a mapping keyed by {' and '.join(folders)}")
            points = list(folders) if plan is not outer else []
            for key in points or [None]:
                chosen = resolved_series_uid
                if key is not None:
                    values = {**values, "image_path": outer.arguments[key]}
                    chosen = chosen.get(key) if isinstance(chosen, dict) else chosen
                dicom_checks, dicom_reasons = dicom_run.check_dicom_inputs(
                    values, directory, series_uid=chosen,
                    model_id=spec.id, supplied=runner_args,
                )
                for item in dicom_checks:
                    item["parameter"] = key or item["parameter"]
                check["image_checks"].extend(dicom_checks)
                if dicom_reasons:
                    reasons.extend(f"{key}: {reason}" if key else reason
                                   for reason in dicom_reasons)
                    check["run_ready"] = False
            if len(folders) > 1 and all(image["valid"] for image in check["image_checks"]):
                chosen = resolved_series_uid if isinstance(resolved_series_uid, dict) else {}
                try:
                    dicom_run.require_one_patient([
                        (folder, chosen.get(key)) for key, folder in folders.items()
                    ])
                except ValueError as error:
                    reasons.append(str(error))
                    check["run_ready"] = False
        if plan.same_grid:
            from medmlx.grids import check_paths

            channels = cast(dict[str, str | Path], values["image_paths"])
            paths = {name: directory / Path(path).expanduser() for name, path in channels.items()}
            if all(path.is_file() for path in paths.values()):
                try:
                    check_paths(paths)
                except (ImportError, ValueError) as error:
                    reasons.append(str(error))
                    check["run_ready"] = False
        if spec.estimate_peak_bytes and check["runtime_ready"] and all(
            item["available"] for item in check["path_checks"]
        ) and all(image["valid"] for image in check["image_checks"]):
            images: list[EstimateImage] = [
                {"parameter": image["parameter"], "shape": image["shape"],
                 "spacing_mm": image.get("spacing_mm")}
                for image in check["image_checks"] if image["shape"] is not None
            ]
            # Estimators read paths such as weights_path from the run's root.
            located = {
                key: directory / Path(value).expanduser()
                if is_path_key(key) and isinstance(value, str | Path) and str(value).strip()
                else value
                for key, value in values.items()
            }
            predicted = estimate_peak_bytes(spec, located, images, mlx.get("device_info", {}))
            if predicted is not None:
                snapshot.apply_estimate(check["memory"], predicted)
            elif images and check["memory"]["fits"] is True:
                # An uncalibrated option (for example posterior export) cannot
                # be admitted on the strength of a smaller reference request.
                check["memory"]["fits"] = None
        check["arguments_valid"] = True
        _judge(check, reasons, spec)
        if unjudged:
            reasons.append(f"The run checks that {', '.join(unjudged)} is in SUV")
            if check["run_ready"]:
                check["run_ready"] = None
    except (TypeError, ValueError, ImportError, AttributeError, LookupError) as error:
        check["run_ready"] = False
        reasons.append(f"Invalid arguments: {error}")
    check["reason"] = "; ".join(reasons) or None
    return check


def estimate_peak_bytes(
    spec: registry.ModelSpec, arguments: Mapping[str, object], images: Sequence[EstimateImage],
    device: Mapping[str, object],
) -> int | None:
    """Provide a declared reference peak only to estimators that request it.

    A family of providers can share a single formula without repeating measured
    peaks. The reference is independent of prior jobs on the machine.
    """
    if spec.estimate_peak_bytes is None:
        return None
    if spec.task == "segmentation" and any(physical_extent_mm(img) is None for img in images):
        return None
    estimate = registry.resolve(spec.estimate_peak_bytes)
    options: dict[str, object] = {}
    if "reference_peak_bytes" in inspect.signature(estimate).parameters:
        if spec.peak_memory_gb is None:
            return None
        options["reference_peak_bytes"] = round(spec.peak_memory_gb * 1_000_000_000)
    predicted = estimate(arguments=arguments, images=images, device=device, **options)
    if predicted is not None and (type(predicted) is not int or predicted <= 0):
        raise ValueError("estimate_peak_bytes must return a positive int or None")
    return predicted


def _check_paths(arguments: dict[str, object], root: Path) -> list[PathCheck]:
    """Check conventional input/weight paths without reading data or writing outputs."""
    checks: list[PathCheck] = []
    for name, value in arguments.items():
        if value is None or name.startswith("output") or not is_path_key(name):
            continue
        plural = name.endswith(("_paths", "_dirs", "_directories", "_files"))
        if plural:
            if not isinstance(value, list | tuple | dict):
                raise ValueError(f"{name} must be a list of paths or map names to paths")
            values = _path_values(cast(object, value))
        else:
            values = [value]
        for item in values:
            if not isinstance(item, str | Path) or not str(item).strip():
                raise ValueError(f"{name} must contain non-empty paths")
            path = Path(item).expanduser()
            path = (root / path).resolve() if not path.is_absolute() else path.resolve()
            available = (
                path.is_dir()
                if name.endswith(("_dir", "_dirs", "_directory", "_directories"))
                else path.exists()
            )
            checks.append({"parameter": name, "path": path.as_posix(), "available": available})
    return checks


def memory_status() -> MemoryStatus:
    """Report this Mac's memory and every MedMLX model run holding it, from any session."""
    return memory.status()


def _judge(row: RunCheck, reasons: list[str], spec: registry.ModelSpec) -> None:
    """Set ``run_ready`` from the run, path, weight and image checks of one bound run.

    Memory only adds a reason: a peak above the available memory does not block the run.
    Weight folders are checked as weights and excluded from unchecked inputs.
    """
    weight_arguments = {"weights_path", *(name for name, _ in spec.weights_from)}
    blockers: list[str] = []
    running = row["memory"]["other_runs"]
    if len(running) >= memory.max_runs():
        blockers.append("Another MedMLX model is running on this Mac: "
                        + ", ".join(run["model_id"] for run in running))
    if row["memory"]["fits"] is False:
        reasons.append(f"Needs about {row['memory']['effective_peak_memory_gb']} GB at peak "
                       f"and about {row['memory']['available_gb']} GB is available; "
                       "the run is not blocked")
    missing = [item["path"] for item in row["path_checks"] if not item["available"]]
    if missing:
        blockers.append("Unavailable input/weight paths: " + ", ".join(missing))
    missing_files = row["weights"].get("missing_files")
    if missing_files:
        reasons.append(
            f"Missing {len(missing_files)} required weight files: " + ", ".join(missing_files)
        )
        if row["weights"]["source"] == "argument":
            blockers.append("The supplied weights_path is incomplete")
        elif os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}:
            blockers.append("HF_HUB_OFFLINE prevents downloading the missing weights")
    if row["weights"]["source"] == "manual":
        blockers.append("This model needs a local weights_path folder")
    unreadable_nifti = [
        f"{item['path']} ({item['reason']})"
        for item in row["image_checks"]
        if not item["valid"] and item["path"].lower().endswith(_NIFTI_SUFFIXES)
    ]
    if unreadable_nifti:
        blockers.append("Unreadable NIfTI inputs: " + ", ".join(unreadable_nifti))
    unreadable_dicom = [
        f"{item['path']} ({item['reason']})"
        for item in row["image_checks"]
        if not item["valid"] and not item["path"].lower().endswith(_NIFTI_SUFFIXES)
    ]
    if unreadable_dicom:
        blockers.append("Invalid DICOM inputs: " + ", ".join(unreadable_dicom))
    reasons.extend(blockers)
    if blockers:
        row["run_ready"] = False
        return
    if row["run_ready"] is False:
        return
    if row["weights"]["source"] == "download":
        reasons.append(
            "Weights are not cached; the run downloads them first (setup_model, "
            "`medmlx setup` or the setup_model MCP tool downloads them ahead of time)"
        )
    checked = {item["path"] for item in row["image_checks"]}
    unchecked = [
        item["path"] for item in row["path_checks"]
        if item["parameter"] not in weight_arguments and item["path"] not in checked
    ]
    if unchecked:
        reasons.append("Inputs that are not NIfTI files were not checked: " + ", ".join(unchecked))
    if unchecked or row["weights"]["source"] == "download":
        row["run_ready"] = None
    else:
        row["run_ready"] = True


def weights_check(
    spec: registry.ModelSpec, arguments: dict[str, object] | None, root: Path,
) -> WeightsCheck:
    """Report where a run's weights would come from, without downloading anything.

    A workflow that uses several models takes one folder per weight argument,
    each defaulting to the named model's automatic download, so it has no single
    ``path``. Its ``source`` is ``"argument"`` when every folder is supplied, and
    otherwise the least ready omitted folder: ``"manual"``, ``"download"``, then
    ``"cache"``.
    """
    if not spec.requires_weights:
        return {"required": False, "source": None, "path": None}
    weights_id = spec.weights_id
    if weights_id is None:
        values = arguments or {}
        omitted = [
            model_id for name, model_id in spec.weights_from
            if not (isinstance(value := values.get(name), str | Path) and str(value).strip())
        ]
        if omitted and (
            not spec.setup_supported or any(weights_repo(item) is None for item in omitted)
        ):
            source = "manual"
        elif any(cached_weights(item) is None for item in omitted):
            source = "download"
        else:
            source = "cache" if omitted else "argument"
        return {"required": True, "source": source, "path": None}
    supplied = (arguments or {}).get("weights_path")
    path: Path | None = None
    if isinstance(supplied, str | Path) and str(supplied).strip():
        path = (root / Path(supplied).expanduser()).resolve()
    elif not spec.setup_supported or weights_repo(weights_id) is None:
        return {"required": True, "source": "manual", "path": None}
    if spec.missing_cached_files and arguments is not None:
        options = arguments if path is None else {**arguments, "weights_path": path}
        try:
            missing = registry.resolve(spec.missing_cached_files)(arguments=options)
        except OSError as error:
            raise ValueError(f"Cannot inspect weights for {spec.id}: {error}") from error
        if not isinstance(missing, tuple) or not all(
            isinstance(item, str) for item in cast(tuple[object, ...], missing)
        ):
            raise ValueError("missing_cached_files must return a tuple of file names")
        if missing:
            return {"required": True, "source": "download" if path is None else "argument",
                    "path": None if path is None else path.as_posix(),
                    "missing_files": list(cast(tuple[str, ...], missing))}
        if path is None:
            # A selected subset may be complete without the default setup bundle.
            cached = cached_weights(weights_id)
            return {"required": True, "source": "cache",
                    "path": None if cached is None else cached.as_posix()}
    if path is not None:
        return {"required": True, "source": "argument", "path": path.as_posix()}
    folder = cached_weights(weights_id)
    if folder is None:
        return {"required": True, "source": "download", "path": None}
    return {"required": True, "source": "cache", "path": folder.as_posix()}


def _check_images(paths: list[PathCheck], *, measurement: bool = False) -> list[ImageCheck]:
    """Admit every available NIfTI input as the runtimes' reader would; skip other formats.

    A 3D input (or one with a singleton fourth axis) goes through
    ``medmlx_core.volumes.inspect_volume``, the header half of ``read_volume``, so
    preflight and the run agree on container, geometry, voxel type and the memory
    budget. The decoded size is taken at float64, the largest any runtime reads,
    so a ready input is never rejected by the run's reader for size.
    """
    checks: list[ImageCheck] = []
    for item in paths:
        if not item["available"] or not item["path"].lower().endswith(_NIFTI_SUFFIXES):
            continue
        try:
            if measurement:
                from medmlx.outputs import open_nifti

                open_nifti(Path(item["path"]), measurement=True)
            shape, spacing = _nifti_dimensions(item["path"])
            if len(shape) == 3 or (len(shape) == 4 and shape[3] == 1):
                _admit_volume(item["path"], item["parameter"])
        except (OSError, ValueError, EOFError, struct.error, zlib.error) as error:
            checks.append({"parameter": item["parameter"], "path": item["path"],
                           "shape": None, "valid": False, "reason": str(error)})
            continue
        checks.append({"parameter": item["parameter"], "path": item["path"],
                       "shape": shape, "spacing_mm": spacing, "valid": True, "reason": None})
    return checks


def _admit_volume(path: str, role: str) -> None:
    """Run the shared reader's header admission; a missing nibabel leaves it to the run."""
    import numpy as np
    from medmlx_core.volumes import inspect_volume

    try:
        inspect_volume(path, role=role, dtype=np.float64, allow_singleton_channel=True)
    except MissingDependencyError:
        return


def nifti_shape(path: str | Path) -> list[int]:
    """Return a NIfTI-1 or NIfTI-2 image's dimensions from its header alone.

    Only the header is read; gzip-compressed files are decompressed as far as
    the header. Raises ``ValueError`` when the file is not a NIfTI image or
    declares impossible dimensions.
    """
    return _nifti_dimensions(path)[0]


def _nifti_dimensions(path: str | Path) -> tuple[list[int], list[float] | None]:
    """Read stored dimensions and spatial pixdim in mm without decoding any voxels."""
    path = Path(path)
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    with opener(path, "rb") as stream:
        header = stream.read(540)
    for order in "<>":
        if (
            len(header) >= 348
            and struct.unpack(f"{order}i", header[:4])[0] == 348
            and header[344:348] in (b"n+1\0", b"ni1\0")
        ):
            dims = struct.unpack(f"{order}8h", header[40:56])
            zooms = struct.unpack_from(f"{order}3f", header, 80)
            unit = header[123] & 7
            break
        if (
            len(header) >= 540
            and struct.unpack(f"{order}i", header[:4])[0] == 540
            and header[4:8] in (b"n+2\0", b"ni2\0")
        ):
            dims = struct.unpack(f"{order}8q", header[16:80])
            zooms = struct.unpack_from(f"{order}3d", header, 112)
            unit = struct.unpack_from(f"{order}i", header, 500)[0] & 7
            break
    else:
        raise ValueError("not a NIfTI-1 or NIfTI-2 header")
    rank = dims[0]
    if not 1 <= rank <= 7 or any(size < 1 for size in dims[1:rank + 1]):
        raise ValueError(f"invalid NIfTI dimensions {list(dims)}")
    scale = {0: 1.0, 1: 1000.0, 2: 1.0, 3: 0.001}.get(unit)
    spacing = None
    if scale is not None and rank >= 3 and all(
        value > 0 and math.isfinite(value * scale) for value in zooms
    ):
        spacing = [value * scale for value in zooms]
    return [int(size) for size in dims[1:rank + 1]], spacing


def _path_values(value: object) -> list[object]:
    """The paths a path argument holds: one value, a list, or a name-to-path map.

    ``image_paths`` maps a model's channel names to files, so its values are paths.
    """
    if isinstance(value, dict):
        return list(cast(dict[object, object], value).values())
    if isinstance(value, list | tuple):
        return list(cast(Sequence[object], value))
    return [value]


def _iter_nested_paths(value: object) -> list[str]:
    """Collect non-empty string path candidates recursively through mappings and sequences."""
    found: list[str] = []
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            found.append(stripped)
    elif isinstance(value, Mapping):
        for item in cast(Mapping[object, object], value).values():
            found.extend(_iter_nested_paths(item))
    elif isinstance(value, list | tuple):
        for item in cast(Sequence[object], value):
            found.extend(_iter_nested_paths(item))
    return found


def _collect_outside(value: object, root: Path, outside: list[str]) -> None:
    if isinstance(value, Mapping):
        for key, item in cast(Mapping[object, object], value).items():
            key_str = str(key)
            if is_path_key(key_str):
                for text in _iter_nested_paths(item):
                    candidate = Path(text).expanduser()
                    resolved = (
                        candidate.resolve()
                        if candidate.is_absolute()
                        else (root / candidate).resolve()
                    )
                    if not resolved.is_relative_to(root):
                        outside.append(resolved.as_posix())
            elif isinstance(item, Mapping | list | tuple):
                _collect_outside(cast(object, item), root, outside)
    elif isinstance(value, list | tuple):
        for item in cast(Sequence[object], value):
            if isinstance(item, Mapping | list | tuple):
                _collect_outside(cast(object, item), root, outside)


def paths_outside(arguments: dict[str, JsonValue], root: Path) -> list[str]:
    """Return argument paths, outputs included, that resolve outside ``root``.

    Checks path-named arguments (``*_path``, ``*_paths``, ``*_dir``, ``*_dirs``,
    ``*_directory``, ``*_directories``, ``*_file``, ``*_files``, ``mask``, ``checkpoint``)
    at any nesting depth, resolving
    symlinks and stripping whitespace before comparing against ``root``.
    """
    root = root.resolve()
    outside: list[str] = []
    _collect_outside(arguments, root, outside)
    return outside
