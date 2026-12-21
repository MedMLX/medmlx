"""Measure exact 3D volumes, diameters and clinical indices from a scan or mask."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, cast

from medmlx_core.declarations import ModelDeclaration
from medmlx_core.errors import InvalidInputError, ModelExecutionError
from medmlx_core.outputs import Artifact, artifact, validate_outputs

from medmlx import outputs, provenance, registry
from medmlx._worker_memory import run_provider
from medmlx.cohort import prepared_runner
from medmlx.composition import capture_volumes
from medmlx.payloads import JsonValue
from medmlx.workflows.measure_presets import PRESETS, measurement_model
from medmlx.workflows.measure_presets import MeasurePreset as MeasurePreset
from medmlx.workflows.measure_reports import publish_measurements

type SegmentationMode = Literal["standard", "fast", "coarse"]

_MODES = frozenset({"standard", "fast", "coarse"})
_RESERVED_MODEL_ARGS = frozenset({
    "image_path", "image_paths", "output_dir", "weights_path", "classes", "mode", "model",
})


MODEL: ModelDeclaration = {
    "id": "measure",
    "label": "3D organ and lesion volumetry",
    "task": "workflow",
    "run": "medmlx.workflows.measure:run",
    "cohort": "medmlx.workflows.measure:load_model",
    "readiness": "medmlx.workflows.measure:readiness",
    "validate_arguments": "medmlx.workflows.measure:validate_arguments",
    "requires_weights": False,
    "summary": (
        "Measure exact 3D volume, linear diameters and clinical indices "
        "(prostate PSA density, kidney TKV/htTKV, hemorrhage ABC/2, pleural effusion, "
        "spleen, liver) from a scan or existing mask."
    ),
    "example_arguments": {
        "image_path": "ct.nii.gz",
        "preset": "spleen",
        "output_dir": "spleen-measure",
    },
}


def readiness() -> dict[str, object]:
    """Check core measurement dependencies without loading any segmentation model."""
    missing = [name for name in ("nibabel", "numpy", "scipy") if find_spec(name) is None]
    return {
        "ready": not missing,
        "reason": f"Missing {', '.join(missing)}" if missing else None,
        "setup_hint": "Install medmlx[all]." if missing else None,
    }


def _parse_preset(preset: object) -> MeasurePreset | None:
    if preset is None:
        return None
    if not isinstance(preset, str) or preset not in PRESETS:
        choices = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown preset {preset!r}; choose one of: {choices}")
    return cast(MeasurePreset, preset)


def _parse_classes(classes: object) -> list[str] | None:
    if classes is None:
        return None
    if isinstance(classes, str):
        items: list[object] = [classes]
    elif isinstance(classes, list):
        items = cast(list[object], classes)
    else:
        raise ValueError("classes must be a structure name or a non-empty list of names")
    if not items:
        raise ValueError("classes must not be empty")
    names: list[str] = []
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("classes entries must be non-empty strings")
        names.append(item)
    if len(set(names)) != len(names):
        raise ValueError("classes entries must be unique")
    return names


def _parse_optional_float(
    name: str, value: object, *, minimum: float, maximum: float | None = None, hint: str = "",
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number) or number < minimum or (maximum is not None and number > maximum):
        suffix = f" ({hint})" if hint else ""
        bounds = f">= {minimum}" if maximum is None else f"between {minimum} and {maximum}"
        raise ValueError(f"{name} must be {bounds}{suffix}")
    return number


def _parse_model_arguments(value: object, *, reserved: frozenset[str]) -> dict[str, JsonValue]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("model_arguments must be a JSON object")
    raw = cast(dict[object, object], value)
    parsed: dict[str, JsonValue] = {}
    for key, item in raw.items():
        if not isinstance(key, str) or not key.isidentifier():
            raise ValueError(f"Invalid model argument name: {key!r}")
        if key in reserved:
            raise ValueError(f"Pass {key!r} as a top-level argument instead of model_arguments")
        parsed[key] = cast(JsonValue, item)
    return parsed


def _default_case_id(
    image_path: str | Path | None,
    image_paths: Mapping[str, str | Path] | None,
    mask_path: str | Path | None,
) -> str:
    source: str | Path | None = mask_path if mask_path is not None else image_path
    if source is None and image_paths:
        source = image_paths[min(image_paths)]
    if source is None:
        return "case"
    return Path(source).name.removesuffix(".gz").removesuffix(".nii") or "case"


def _resolve_segmentation_call(
    target_model_id: str,
    *,
    preset: MeasurePreset | None,
    explicit_model_id: str | None,
    image_path: str | Path | None,
    image_paths: Mapping[str, str | Path] | None,
    weights_path: str | Path | None,
    classes: list[str] | None,
    mode: SegmentationMode | None,
    model_arguments: dict[str, JsonValue],
    output_dir: str | Path,
    preparation: dict[str, JsonValue] | None,
) -> registry.ProviderCall:
    """Build and bind runner arguments for the selected segmentation model."""
    spec = registry.get_model(target_model_id)
    if spec.task != "segmentation":
        raise ValueError(
            f"{target_model_id!r} has task {spec.task!r}; measure requires a segmentation model"
        )
    runner = registry.resolve(spec.run)
    params = inspect.signature(runner).parameters

    call_args: dict[str, JsonValue] = {
        **model_arguments,
        "output_dir": str(output_dir),
    }
    if image_path is not None:
        call_args["image_path"] = str(image_path)
    elif image_paths is not None:
        call_args["image_paths"] = {
            str(channel): str(path) for channel, path in image_paths.items()
        }
    if weights_path is not None and preparation is None:
        call_args["weights_path"] = str(weights_path)

    # TotalSegmentator accepts either a cropped subset or a class filter.
    subset = target_model_id == "totalsegmentator" and call_args.get("roi_subset") is not None
    if subset and classes is not None:
        raise ValueError("roi_subset cannot be combined with classes")
    selected_classes = classes
    if (
        selected_classes is None
        and explicit_model_id is None
        and preset is not None
        and PRESETS[preset].default_classes
        and "classes" in params
        and not subset
    ):
        selected_classes = list(PRESETS[preset].default_classes)
    if selected_classes is not None:
        if "classes" not in params:
            raise ValueError(f"{target_model_id} does not support the classes argument")
        call_args["classes"] = cast(list[JsonValue], selected_classes)

    if mode is not None:
        if "mode" not in params:
            raise ValueError(f"{target_model_id} does not support the mode argument")
        call_args["mode"] = mode

    try:
        if preparation is not None:
            return registry.bind_prepared(spec, preparation, call_args)
        bound = registry.bound_arguments(spec, runner, call_args)
        return registry.ProviderCall.bind(spec, runner, bound)
    except TypeError as error:
        raise ValueError(
            f"Invalid segmentation arguments for {target_model_id}: {error}"
        ) from error


def _require_nonempty_path(name: str, value: object) -> None:
    if not isinstance(value, str | Path) or not str(value).strip():
        raise ValueError(f"{name} must be a non-empty path")


def validate_arguments(
    *,
    output_dir: str | Path,
    image_path: str | Path | None = None,
    image_paths: dict[str, str | Path] | None = None,
    intensity_channel: str | None = None,
    seg_channel: str | None = None,
    mask_path: str | Path | None = None,
    preset: Literal[
        "prostate", "kidneys", "hemorrhage", "effusion", "spleen", "liver"
    ] | None = None,
    model_id: str | None = None,
    classes: str | list[str] | None = None,
    weights_path: str | Path | None = None,
    model_arguments: dict[str, JsonValue] | None = None,
    labels: dict[str, str] | None = None,
    case_id: str | None = None,
    psa: float | None = None,
    height_cm: float | None = None,
    per_component: bool = False,
    preview: bool = True,
    mode: Literal["standard", "fast", "coarse"] | None = None,
    _preparation: dict[str, JsonValue] | None = None,
) -> registry.ProviderCall | None:
    """Return the selected segmentation call, or None for an existing mask."""
    arguments = _MeasureArguments(
        output_dir=output_dir, image_path=image_path, image_paths=image_paths,
        intensity_channel=intensity_channel, seg_channel=seg_channel,
        mask_path=mask_path, preset=preset, model_id=model_id,
        classes=classes, weights_path=weights_path,
        model_arguments=model_arguments, labels=labels, case_id=case_id,
        psa=psa, height_cm=height_cm,
        per_component=per_component, preview=preview, mode=mode,
    )
    _, call = _validate_arguments(arguments, _preparation)
    return call


@dataclass(frozen=True, kw_only=True)
class _MeasureArguments:
    """Inputs bound by the public run, preflight or session signature."""

    output_dir: str | Path
    image_path: str | Path | None
    image_paths: dict[str, str | Path] | None
    intensity_channel: str | None
    seg_channel: str | None
    mask_path: str | Path | None
    preset: MeasurePreset | None
    model_id: str | None
    classes: str | list[str] | None
    weights_path: str | Path | None
    model_arguments: dict[str, JsonValue] | None
    labels: dict[str, str] | None
    case_id: str | None
    psa: float | None
    height_cm: float | None
    per_component: bool
    preview: bool
    mode: SegmentationMode | None
    # MeasureSession._case validates the preset before selecting a prepared model.
    preset_validated: bool = False


@dataclass(frozen=True)
class _MeasurementOptions:
    """Normalized values shared by segmentation and report generation."""

    preset: MeasurePreset | None
    labels: dict[int, str]
    psa: float | None
    height_cm: float | None


def _validate_arguments(
    args: _MeasureArguments,
    preparation: dict[str, JsonValue] | None,
) -> tuple[_MeasurementOptions, registry.ProviderCall | None]:
    """Check the request once and retain the parsed options for execution."""
    _require_nonempty_path("output_dir", args.output_dir)
    image_path = args.image_path
    image_paths = args.image_paths
    mask_path = args.mask_path
    model_id = args.model_id
    mode = args.mode
    weights_path = args.weights_path
    for key, channel in (
        ("intensity_channel", args.intensity_channel), ("seg_channel", args.seg_channel),
    ):
        if channel is not None and (not image_paths or channel not in image_paths):
            raise InvalidInputError(f"{key} must name a supplied image_paths channel")
    parsed_preset = args.preset if args.preset_validated else _parse_preset(args.preset)
    if model_id is not None and (
        not isinstance(cast(object, model_id), str) or not model_id.strip()
    ):
        raise ValueError("model_id must be a non-empty model ID")
    case_id = args.case_id
    if case_id is not None and (not isinstance(cast(object, case_id), str) or not case_id.strip()):
        raise ValueError("case_id must be non-empty text")
    if type(args.per_component) is not bool or type(args.preview) is not bool:
        raise ValueError("per_component and preview must be booleans")
    if mode is not None and (not isinstance(cast(object, mode), str) or mode not in _MODES):
        raise ValueError(f"mode must be one of: {', '.join(sorted(_MODES))}")

    parsed_classes = _parse_classes(args.classes)
    overrides = registry.label_map(args.labels)
    parsed_psa = _parse_optional_float("psa", args.psa, minimum=0.0, hint="ng/mL")
    parsed_height = _parse_optional_float(
        "height_cm", args.height_cm, minimum=30.0, maximum=300.0,
        hint="centimeters, e.g. 175 for 1.75 m",
    )
    if parsed_psa is not None and parsed_preset != "prostate":
        raise ValueError("psa requires preset='prostate'")
    if parsed_height is not None and parsed_preset != "kidneys":
        raise ValueError("height_cm requires preset='kidneys'")
    parsed_model_args = _parse_model_arguments(args.model_arguments, reserved=_RESERVED_MODEL_ARGS)

    options = _MeasurementOptions(parsed_preset, overrides, parsed_psa, parsed_height)

    if (
        model_id == "nnunet-kits2021" and parsed_preset == "kidneys" and 3 not in overrides
        and registry.get_model(model_id).label_names().get(3) == "cyst"
    ):
        raise InvalidInputError(
            "KiTS21 does not identify the organ for label 3. Upgrade nnunet-mlx or "
            "supply labels for the exported values."
        )

    if mask_path is not None:
        _require_nonempty_path("mask_path", mask_path)
        if image_path is not None:
            _require_nonempty_path("image_path", image_path)
        if image_paths is not None:
            raise ValueError("mask_path accepts an optional single image_path, not image_paths")
        if any(
            item is not None for item in (weights_path, parsed_classes, mode)
        ) or parsed_model_args:
            raise ValueError(
                "weights_path, classes, mode and model_arguments apply only when segmenting "
                "(omit mask_path)"
            )
        if model_id is not None:
            registry.get_model(model_id)
        return options, None

    if image_path is not None and image_paths is not None:
        raise ValueError("Supply either image_path or image_paths, not both")
    if image_path is None and image_paths is None:
        raise ValueError("Supply mask_path to measure an existing mask, or image_path/image_paths")
    if image_path is not None:
        _require_nonempty_path("image_path", image_path)
    if image_paths is not None:
        if not isinstance(cast(object, image_paths), dict) or not image_paths:
            raise ValueError("image_paths must be a non-empty mapping of channel names to paths")
        for channel, path in image_paths.items():
            if not isinstance(cast(object, channel), str) or not channel.strip():
                raise ValueError("image_paths channel names must be non-empty strings")
            _require_nonempty_path(f"image_paths.{channel}", path)
    if weights_path is not None:
        _require_nonempty_path("weights_path", weights_path)

    target_model_id = (
        model_id
        if model_id is not None
        else (PRESETS[parsed_preset].default_model if parsed_preset is not None else None)
    )
    if target_model_id is None:
        raise ValueError(
            "Specify preset or model_id to segment an image, or pass mask_path for an existing mask"
        )
    call = _resolve_segmentation_call(
        target_model_id,
        preset=parsed_preset,
        explicit_model_id=model_id,
        image_path=image_path,
        image_paths=image_paths,
        weights_path=weights_path,
        classes=parsed_classes,
        mode=mode,
        model_arguments=parsed_model_args,
        output_dir=args.output_dir,
        preparation=preparation,
    )
    return options, call


@dataclass(frozen=True)
class _MaskOutput:
    """A segmentation mask with channels for intensity sampling and DICOM SEG."""

    mask_path: Path
    artifact: Artifact
    label_names: dict[int, str]
    registered_role: str | None
    ref_image: Path | None
    intensity_channel: str | None
    seg_channel: str | None


def _extract_mask_output(
    seg_result: object,
    spec: registry.ModelSpec,
    image_path: str | Path | None,
    image_paths: Mapping[str, str | Path] | None,
    *, overrides: Mapping[int, str] | None = None,
    intensity_channel: str | None = None, seg_channel: str | None = None,
) -> _MaskOutput:
    if not isinstance(seg_result, Mapping):
        raise ModelExecutionError(f"{spec.id} did not return a result mapping")
    paths, artifacts = validate_outputs(cast(Mapping[str, object], seg_result))
    role: str | None = "mask" if "mask" in paths else None
    if role is None:
        mask_roles = [
            name for name, entry in artifacts.items()
            if entry["kind"] in {"label_map", "binary_mask"}
        ]
        if len(mask_roles) == 1:
            role = mask_roles[0]
    if role is None:
        raise ModelExecutionError(
            f"{spec.id} returned no mask output; available roles: {', '.join(sorted(paths))}"
        )
    mask_path = Path(paths[role])
    mask_artifact = artifacts.get(role) or artifact(
        kind="label_map",
        coordinate_space="image_physical",
        labels=[{"value": value, "name": name} for value, name in spec.label_names().items()],
    )
    label_names = outputs.artifact_names(mask_artifact)
    if mask_artifact["kind"] not in {"label_map", "binary_mask"}:
        raise ModelExecutionError(f"{spec.id} returned a non-mask artifact for {role!r}")
    if label_names is None:
        label_names = spec.label_names()
    overrides = overrides or {}
    details = cast(Mapping[str, object], seg_result).get("details")
    # Older fixed-label providers returned training regions as exported names.
    # Other runners (including custom nnU-Net folders) can assign labels per case.
    if spec.package == "nnunet-mlx" and (
        (isinstance(details, Mapping) and "training_labels" in details)
        or spec.id in {"nnunet-kits2021", "nnunet-kits2023", "nnunet-hepaticvessel",
                       "nnunet-lld-mmri"}
    ):
        declared = spec.label_names()
        for key in (declared.keys() | label_names.keys()) - overrides.keys() - {0}:
            if declared.get(key) != label_names.get(key):
                raise InvalidInputError(
                    f"{spec.id} returned {label_names.get(key)!r} for label {key}, "
                    f"declared as {declared.get(key)!r}. Upgrade nnunet-mlx or supply labels."
                )
    if overrides:
        label_names.update(overrides)
        mask_artifact = mask_artifact.copy()
        mask_artifact["labels"] = [
            {"value": value, "name": name} for value, name in sorted(label_names.items())
        ]

    registered_role: str | None = None
    ref_image: Path | None = None
    grid = mask_artifact.get("grid_of")
    if image_paths:
        channel = None
        if grid and grid.startswith("image_paths."):
            channel = grid.removeprefix("image_paths.")
        elif grid and grid != "image_paths" and grid in image_paths:
            channel = grid
        if channel is not None and channel not in image_paths:
            raise InvalidInputError(f"Missing declared grid channel {channel!r}")
        if seg_channel is not None and channel is not None and seg_channel != channel:
            raise InvalidInputError(f"seg_channel conflicts with the declared grid {grid!r}")
        if len(image_paths) == 1 and channel is None:
            channel = next(iter(image_paths))
        intensity_channel = intensity_channel or channel
        seg_channel = seg_channel or channel
        if (
            not intensity_channel or intensity_channel not in image_paths
            or seg_channel not in image_paths
        ):
            raise InvalidInputError(
                "A shared grid does not select a series. Specify intensity_channel and seg_channel"
            )
        ref_image = Path(image_paths[intensity_channel]).expanduser()
        mask_artifact = mask_artifact.copy()
        mask_artifact["grid_of"] = f"image_paths.{seg_channel}"
    elif image_path is not None:
        ref_image = Path(image_path).expanduser()
        if not grid:
            registered = [
                name for name, entry in artifacts.items()
                if entry["kind"] == "registered_image" and not entry.get("grid_of")
            ]
            if len(registered) > 1:
                raise InvalidInputError("Multiple registered images for the measurement mask")
            if registered:
                registered_role = registered[0]
                ref_image = Path(paths[registered_role]).expanduser()
    return _MaskOutput(
        mask_path=mask_path,
        artifact=mask_artifact,
        label_names=label_names,
        registered_role=registered_role,
        ref_image=ref_image,
        intensity_channel=intensity_channel,
        seg_channel=seg_channel,
    )


def _execute(
    args: _MeasureArguments,
    *,
    preparation: dict[str, JsonValue] | None = None,
    load: Callable[[], Callable[..., object]] | None = None,
) -> dict[str, object]:
    options, call = _validate_arguments(args, preparation)
    image_path, image_paths, mask_path = args.image_path, args.image_paths, args.mask_path
    model_id, case_id = args.model_id, args.case_id
    identifier = (
        case_id if case_id is not None else _default_case_id(image_path, image_paths, mask_path)
    )

    if mask_path is None:
        # Reject known rank and decoded-size failures before starting the segmenter.
        from medmlx.outputs import open_nifti

        scans = [image_path] if image_path is not None else list((image_paths or {}).values())
        for scan_path in scans:
            path = Path(scan_path).expanduser()
            if path.name.lower().endswith((".nii", ".nii.gz")):
                try:
                    open_nifti(path, measurement=True)
                except ValueError as error:
                    raise InvalidInputError(str(error)) from error

    destination = Path(args.output_dir).expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Output directory already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=destination.parent, prefix=".measure-") as temporary:
        stage = Path(temporary).resolve() / "results"
        stage.mkdir()

        if mask_path is not None:
            resolved_mask = Path(mask_path).expanduser()
            resolved_image = None if image_path is None else Path(image_path).expanduser()
            label_names: dict[int, str] = {}
            if model_id is not None:
                label_names.update(registry.get_model(model_id).label_names())
            label_names.update(options.labels)
            return publish_measurements(
                stage=stage,
                destination=destination,
                case_id=identifier,
                preset=options.preset,
                model_id=model_id,
                mask_path=resolved_mask,
                image_path=resolved_image,
                label_names=label_names,
                segmented_mask=None,
                psa=options.psa,
                height_cm=options.height_cm,
                per_component=args.per_component,
                preview=args.preview,
            )

        assert call is not None
        spec = call.spec
        bound_args = {**call.arguments, "output_dir": str(stage / "_seg")}
        runner = load() if load else registry.resolve(spec.run)
        with capture_volumes(spec) as volumes:
            seg_result = run_provider(spec.id, runner, bound_args)

        mask = _extract_mask_output(
            seg_result, spec, image_path, image_paths, overrides=options.labels,
            intensity_channel=args.intensity_channel, seg_channel=args.seg_channel,
        )
        source_image = Path(image_path).expanduser() if image_path is not None else mask.ref_image
        seg_channel = mask.seg_channel

        return publish_measurements(
            stage=stage,
            destination=destination,
            case_id=identifier,
            preset=options.preset,
            model_id=spec.id,
            mask_path=mask.mask_path,
            image_path=mask.ref_image,
            source_image=source_image, registered_role=mask.registered_role,
            intensity_channel=mask.intensity_channel, seg_channel=seg_channel,
            seg_image=Path(image_paths[seg_channel]) if image_paths and seg_channel else None,
            label_names=mask.label_names,
            segmented_mask=(mask.mask_path, mask.artifact),
            providers={spec.id: provenance.provider(
                spec.package, spec.version,
                provenance.parameters(call.effective),
                weights_path=args.weights_path, result=seg_result,
            )},
            volumes=volumes,
            psa=options.psa,
            height_cm=options.height_cm,
            per_component=args.per_component,
            preview=args.preview,
        )


def run(
    *,
    output_dir: str | Path,
    image_path: str | Path | None = None,
    image_paths: dict[str, str | Path] | None = None,
    intensity_channel: str | None = None,
    seg_channel: str | None = None,
    mask_path: str | Path | None = None,
    preset: Literal[
        "prostate", "kidneys", "hemorrhage", "effusion", "spleen", "liver"
    ] | None = None,
    model_id: str | None = None,
    classes: str | list[str] | None = None,
    weights_path: str | Path | None = None,
    model_arguments: dict[str, JsonValue] | None = None,
    labels: dict[str, str] | None = None,
    case_id: str | None = None,
    psa: float | None = None,
    height_cm: float | None = None,
    per_component: bool = False,
    preview: bool = True,
    mode: Literal["standard", "fast", "coarse"] | None = None,
) -> dict[str, object]:
    """Measure exact 3D volumes, linear diameters and clinical indices from a scan or mask.

    Run in either mode:
    - **Segment and measure:** supply ``image_path`` (or ``image_paths``) with ``preset``
      or any installed segmentation ``model_id``.
    - **Existing mask:** supply ``mask_path`` (and optional ``image_path`` for ROI
      intensity statistics and overlay previews, plus ``model_id`` or ``labels`` for names).

    Clinical presets: ``prostate`` (``nnunet-promise12``, optional ``psa`` for PSA density),
    ``kidneys`` (``totalsegmentator`` kidneys + cysts, optional ``height_cm`` for htTKV),
    ``hemorrhage`` (``totalsegmentator-cerebral-bleed``, Kothari ABC/2 comparison),
    ``effusion`` (``totalsegmentator-pleural-effusion``, right/left hemithorax split and
    pericardial volume), ``spleen`` (``totalsegmentator``, craniocaudal length and splenic
    index) and ``liver`` (``totalsegmentator``, craniocaudal length and lesion burden).

    Args:
        output_dir: New directory for ``measurements.json``, ``measurements.csv``,
            ``report.txt``, optional ``preview.png`` and segmented ``mask.nii.gz``.
        image_path: 3D NIfTI scan to segment, or matching scan for ``mask_path`` intensity stats.
        image_paths: Named 3D NIfTI scan channels for multi-channel segmentation models.
        intensity_channel: Channel to use for intensity statistics and previews.
        seg_channel: Channel to reference when exporting a DICOM SEG on a shared grid.
        mask_path: Existing 3D NIfTI integer label mask to measure without running segmentation.
        preset: Clinical measurement preset (``prostate``, ``kidneys``, ``hemorrhage``,
            ``effusion``, ``spleen`` or ``liver``).
        model_id: Segmentation model ID to run (overrides ``preset``'s default model), or
            model ID supplying declared label names when ``mask_path`` is provided.
        classes: One structure name or a list of names for models that accept ``classes``.
        weights_path: Optional local weights folder for the segmentation model.
        model_arguments: Optional extra keyword arguments passed to the segmentation model.
        labels: Optional integer-keyed label name mapping (for example ``{"1": "prostate"}``).
        case_id: Case identifier for CSV and report rows. Defaults to the input filename stem.
        psa: Serum PSA in ng/mL (``preset="prostate"`` only) to compute PSA density.
        height_cm: Patient height in cm (``preset="kidneys"`` only) to compute htTKV.
        per_component: Include per-26-connected-component metrics for each label.
        preview: Write an orthoview ``preview.png`` when Pillow is installed.
        mode: Segmentation resolution tier (``standard``, ``fast`` or ``coarse``) for models
            that accept ``mode``.
    """
    arguments = _MeasureArguments(
        output_dir=output_dir, image_path=image_path, image_paths=image_paths,
        intensity_channel=intensity_channel, seg_channel=seg_channel,
        mask_path=mask_path, preset=preset, model_id=model_id,
        classes=classes, weights_path=weights_path,
        model_arguments=model_arguments, labels=labels, case_id=case_id,
        psa=psa, height_cm=height_cm,
        per_component=per_component, preview=preview, mode=mode,
    )
    return _execute(arguments)


class MeasureSession:
    """Reusable measurement session that keeps a cohort-capable segmentation model loaded."""

    def __init__(
        self,
        *,
        preset: MeasurePreset | None = None,
        model_id: str | None = None,
        weights_path: str | Path | None = None,
        preparation_arguments: dict[str, JsonValue] | None = None,
    ) -> None:
        self._preset: MeasurePreset | None = _parse_preset(preset)
        self._explicit_model_id = model_id
        self._weights_path = weights_path
        self._closed = False
        self._resources = ExitStack()
        self._runner: Callable[..., object] | None = None
        self._options = _parse_model_arguments(
            preparation_arguments, reserved=frozenset({"weights_path", "model"}),
        )
        self._target = measurement_model({"preset": self._preset, "model_id": model_id}, {})
        if self._target is None and (weights_path is not None or self._options):
            raise ValueError("weights_path and preparation_arguments require preset or model_id")

    def _case(
        self, preset: MeasurePreset | None, model_id: str | None, mask_path: str | Path | None,
    ) -> tuple[MeasurePreset | None, str | None, str | Path | None, dict[str, JsonValue] | None]:
        """Use the same defaults and fixed model identity before launch and in the worker."""
        preset = self._preset if preset is None else _parse_preset(preset)
        model_id = self._explicit_model_id if model_id is None else model_id
        if mask_path is not None or self._target is None:
            return preset, model_id, None, None

        target = measurement_model({"preset": preset, "model_id": model_id}, {})
        if target != self._target:
            raise ValueError(f"Session for {self._target!r} cannot switch to {target!r}")
        spec = registry.get_model(self._target)
        if spec.cohort is None:
            if self._options:
                raise ValueError(f"{target} does not support cohort preparation_arguments")
            return preset, model_id, self._weights_path, None
        options = dict(self._options)
        if self._weights_path is not None:
            options["weights_path"] = str(self._weights_path)
        bound = registry.bound_arguments(spec, registry.resolve(spec.cohort), options)
        return preset, model_id, self._weights_path, bound

    def _load(self, preparation: dict[str, JsonValue]) -> Callable[..., object]:
        """Open the shared provider context once, after all scan checks have passed."""
        if self._runner is None:
            assert self._target is not None
            spec = registry.get_model(self._target)
            assert spec.cohort is not None
            self._runner = self._resources.enter_context(
                prepared_runner(spec.cohort, registry.operation(spec), preparation)
            )
        return self._runner

    @classmethod
    def validate_prepared(
        cls, preparation: Mapping[str, JsonValue], case: Mapping[str, JsonValue],
    ) -> None:
        """Check a measurement case with its segmenter configuration before launch."""
        setup = inspect.signature(cls).bind(**preparation)
        with cls(**setup.arguments) as session:
            bound = inspect.signature(session.run).bind(**case)
            bound.apply_defaults()
            args = bound.arguments
            args["preset"], args["model_id"], args["weights_path"], options = session._case(
                args["preset"], args["model_id"], args["mask_path"],
            )
            _validate_arguments(_MeasureArguments(**args, preset_validated=True), options)

    def run(
        self,
        *,
        output_dir: str | Path,
        image_path: str | Path | None = None,
        image_paths: dict[str, str | Path] | None = None,
        intensity_channel: str | None = None,
        seg_channel: str | None = None,
        mask_path: str | Path | None = None,
        preset: Literal[
            "prostate", "kidneys", "hemorrhage", "effusion", "spleen", "liver"
        ] | None = None,
        model_id: str | None = None,
        classes: str | list[str] | None = None,
        model_arguments: dict[str, JsonValue] | None = None,
        labels: dict[str, str] | None = None,
        case_id: str | None = None,
        psa: float | None = None,
        height_cm: float | None = None,
        per_component: bool = False,
        preview: bool = True,
        mode: Literal["standard", "fast", "coarse"] | None = None,
    ) -> dict[str, object]:
        """Measure one case using the session's resident segmentation model when loaded."""
        if self._closed:
            raise RuntimeError("MeasureSession is closed")
        preset, model_id, weights_path, preparation = self._case(preset, model_id, mask_path)
        arguments = _MeasureArguments(
            output_dir=output_dir, image_path=image_path, image_paths=image_paths,
            intensity_channel=intensity_channel, seg_channel=seg_channel,
            mask_path=mask_path, preset=preset, model_id=model_id,
            classes=classes, weights_path=weights_path,
            model_arguments=model_arguments, labels=labels, case_id=case_id,
            psa=psa, height_cm=height_cm,
            per_component=per_component, preview=preview, mode=mode,
            preset_validated=True,
        )
        return _execute(
            arguments,
            preparation=preparation,
            load=(lambda: self._load(preparation)) if preparation is not None else None,
        )

    def close(self) -> None:
        """Release any resident segmentation model."""
        if self._closed:
            return
        self._closed = True
        self._runner = None
        self._resources.close()

    def __enter__(self) -> MeasureSession:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def load_model(
    *,
    preset: Literal[
        "prostate", "kidneys", "hemorrhage", "effusion", "spleen", "liver"
    ] | None = None,
    model_id: str | None = None,
    weights_path: str | Path | None = None,
    preparation_arguments: dict[str, JsonValue] | None = None,
) -> MeasureSession:
    """Prepare a reusable measurement session for a cohort or interactive MedMLX session.

    Supply ``preset`` or ``model_id`` to load the segmenter on the first scan and reuse
    it across cases. Existing masks never trigger model loading.
    """
    return MeasureSession(
        preset=preset,
        model_id=model_id,
        weights_path=weights_path,
        preparation_arguments=preparation_arguments,
    )
