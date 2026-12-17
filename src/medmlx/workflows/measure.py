"""Measure exact 3D volumes, diameters and clinical indices from a scan or mask."""

from __future__ import annotations

import csv
import inspect
import json
import math
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal, cast

from medmlx_core.declarations import ModelDeclaration
from medmlx_core.errors import InvalidInputError, ModelExecutionError
from medmlx_core.outputs import Artifact, CheckedOutputs, OutputLabel, artifact, validate_outputs

from medmlx import dicom_run, registry
from medmlx.cohort_files import csv_cell
from medmlx.outputs import preview_with_summary
from medmlx.payloads import JsonValue

if TYPE_CHECKING:
    from medmlx.workflows.measure_geometry import LoadedVolumes, StructureMeasurement

type MeasurePreset = Literal["prostate", "kidneys", "hemorrhage", "effusion", "spleen", "liver"]
type SegmentationMode = Literal["standard", "fast", "coarse"]

_MODES = frozenset({"standard", "fast", "coarse"})
_RESERVED_MODEL_ARGS = frozenset({
    "image_path", "image_paths", "output_dir", "weights_path", "classes", "mode", "model",
})


@dataclass(frozen=True)
class _PresetSpec:
    default_model: str
    default_classes: tuple[str, ...] = ()
    single_structure_fallback: bool = False
    ct_window: str | None = None


_PRESETS: dict[str, _PresetSpec] = {
    "prostate": _PresetSpec(
        default_model="nnunet-promise12",
        single_structure_fallback=True,
    ),
    "kidneys": _PresetSpec(
        default_model="totalsegmentator",
        default_classes=("kidney_right", "kidney_left", "kidney_cyst_right", "kidney_cyst_left"),
        ct_window="soft_tissue",
    ),
    "hemorrhage": _PresetSpec(
        default_model="totalsegmentator-cerebral-bleed",
        single_structure_fallback=True,
        ct_window="brain",
    ),
    "effusion": _PresetSpec(
        default_model="totalsegmentator-pleural-effusion",
        ct_window="soft_tissue",
    ),
    "spleen": _PresetSpec(
        default_model="totalsegmentator",
        default_classes=("spleen",),
        single_structure_fallback=True,
        ct_window="soft_tissue",
    ),
    "liver": _PresetSpec(
        default_model="totalsegmentator",
        default_classes=("liver",),
        single_structure_fallback=True,
        ct_window="liver",
    ),
}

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
    if not isinstance(preset, str) or preset not in _PRESETS:
        choices = ", ".join(sorted(_PRESETS))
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


def _parse_labels(labels: object) -> dict[int, str] | None:
    if labels is None:
        return None
    if not isinstance(labels, Mapping):
        raise ValueError("labels must map integer label values to names")
    parsed: dict[int, str] = {}
    for key, name in cast(Mapping[object, object], labels).items():
        if (
            isinstance(key, bool)
            or not isinstance(key, int | str)
            or (isinstance(key, int) and key < 0)
            or (isinstance(key, str) and (not key.isascii() or not key.isdigit()))
        ):
            raise ValueError("labels keys must be non-negative integers")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("labels names must be non-empty strings")
        value = int(key)
        if value in parsed:
            raise ValueError(f"Duplicate integer label key {value}")
        parsed[value] = name.strip()
    return parsed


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
        source = next(iter(image_paths.values()))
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
    resident_runner: Callable[..., object] | None = None,
) -> tuple[registry.ModelSpec, dict[str, JsonValue]]:
    """Build and bind runner arguments for the selected segmentation model."""
    spec = registry.get_model(target_model_id)
    if spec.task != "segmentation":
        raise ValueError(
            f"{target_model_id!r} has task {spec.task!r}; measure requires a segmentation model"
        )
    runner = registry.resolve(spec.run) if resident_runner is None else resident_runner
    sig = inspect.signature(runner)
    params = sig.parameters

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
    if weights_path is not None and resident_runner is None:
        call_args["weights_path"] = str(weights_path)

    selected_classes = classes
    if (
        selected_classes is None
        and explicit_model_id is None
        and preset is not None
        and _PRESETS[preset].default_classes
        and "classes" in params
    ):
        selected_classes = list(_PRESETS[preset].default_classes)
    if selected_classes is not None:
        if "classes" not in params:
            raise ValueError(f"{target_model_id} does not support the classes argument")
        call_args["classes"] = cast(list[JsonValue], selected_classes)

    if mode is not None:
        if "mode" not in params:
            raise ValueError(f"{target_model_id} does not support the mode argument")
        call_args["mode"] = mode

    bound_args = (
        registry.bound_arguments(spec, runner, call_args)
        if resident_runner is None
        else call_args
    )
    try:
        bound = sig.bind(**bound_args)
    except TypeError as error:
        raise ValueError(
            f"Invalid segmentation arguments for {target_model_id}: {error}"
        ) from error
    if resident_runner is None and spec.validate_arguments is not None:
        bound.apply_defaults()
        registry.resolve(spec.validate_arguments)(**bound.arguments)
    return spec, bound_args


def _require_nonempty_path(name: str, value: object) -> None:
    if not isinstance(value, str | Path) or not str(value).strip():
        raise ValueError(f"{name} must be a non-empty path")


def validate_arguments(
    *,
    output_dir: str | Path,
    image_path: str | Path | None = None,
    image_paths: dict[str, str | Path] | None = None,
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
) -> None:
    """Validate workflow arguments before launching a worker or downloading weights."""
    _validate_invocation(
        output_dir=output_dir,
        image_path=image_path,
        image_paths=image_paths,
        mask_path=mask_path,
        preset=preset,
        model_id=model_id,
        classes=classes,
        weights_path=weights_path,
        model_arguments=model_arguments,
        labels=labels,
        case_id=case_id,
        psa=psa,
        height_cm=height_cm,
        per_component=per_component,
        preview=preview,
        mode=mode,
        resident_runner=None,
    )


def _validate_invocation(
    *,
    output_dir: str | Path,
    image_path: str | Path | None,
    image_paths: dict[str, str | Path] | None,
    mask_path: str | Path | None,
    preset: MeasurePreset | None,
    model_id: str | None,
    classes: str | list[str] | None,
    weights_path: str | Path | None,
    model_arguments: dict[str, JsonValue] | None,
    labels: dict[str, str] | None,
    case_id: str | None,
    psa: float | None,
    height_cm: float | None,
    per_component: bool,
    preview: bool,
    mode: SegmentationMode | None,
    resident_runner: tuple[registry.ModelSpec, Callable[..., object]] | None,
) -> None:
    _require_nonempty_path("output_dir", output_dir)
    parsed_preset = _parse_preset(preset)
    if model_id is not None and (
        not isinstance(cast(object, model_id), str) or not model_id.strip()
    ):
        raise ValueError("model_id must be a non-empty model ID")
    if case_id is not None and (not isinstance(cast(object, case_id), str) or not case_id.strip()):
        raise ValueError("case_id must be non-empty text")
    if type(per_component) is not bool or type(preview) is not bool:
        raise ValueError("per_component and preview must be booleans")
    if mode is not None and (not isinstance(cast(object, mode), str) or mode not in _MODES):
        raise ValueError(f"mode must be one of: {', '.join(sorted(_MODES))}")

    parsed_classes = _parse_classes(classes)
    _parse_labels(labels)
    parsed_psa = _parse_optional_float("psa", psa, minimum=0.0, hint="ng/mL")
    parsed_height = _parse_optional_float(
        "height_cm", height_cm, minimum=30.0, maximum=300.0,
        hint="centimeters, e.g. 175 for 1.75 m",
    )
    if parsed_psa is not None and parsed_preset != "prostate":
        raise ValueError("psa requires preset='prostate'")
    if parsed_height is not None and parsed_preset != "kidneys":
        raise ValueError("height_cm requires preset='kidneys'")
    parsed_model_args = _parse_model_arguments(model_arguments, reserved=_RESERVED_MODEL_ARGS)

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
        return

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
        else (_PRESETS[parsed_preset].default_model if parsed_preset is not None else None)
    )
    if target_model_id is None:
        raise ValueError(
            "Specify preset or model_id to segment an image, or pass mask_path for an existing mask"
        )
    resident = (
        resident_runner[1]
        if resident_runner is not None and resident_runner[0].id == target_model_id
        else None
    )
    _resolve_segmentation_call(
        target_model_id,
        preset=parsed_preset,
        explicit_model_id=model_id,
        image_path=image_path,
        image_paths=image_paths,
        weights_path=weights_path,
        classes=parsed_classes,
        mode=mode,
        model_arguments=parsed_model_args,
        output_dir=output_dir,
        resident_runner=resident,
    )


def _extract_mask_output(
    seg_result: object,
    spec: registry.ModelSpec,
    image_path: str | Path | None,
    image_paths: Mapping[str, str | Path] | None,
) -> tuple[Path, Artifact, dict[int, str], Path | None]:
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
    label_names: dict[int, str] = dict(spec.label_names())
    assigned = mask_artifact.get("labels")
    if assigned is not None:
        label_names = {row["value"]: row["name"] for row in assigned}

    ref_image: Path | None = None
    if image_path is not None:
        ref_image = Path(image_path).expanduser()
    elif image_paths:
        grid_of = mask_artifact.get("grid_of") or ""
        channel = grid_of.removeprefix("image_paths.") if grid_of.startswith("image_paths.") else ""
        chosen = image_paths.get(channel) if channel in image_paths else next(
            iter(image_paths.values())
        )
        if chosen is not None:
            ref_image = Path(chosen).expanduser()
    return mask_path, mask_artifact, label_names, ref_image


def _norm(name: str | None) -> str:
    if name is None:
        return ""
    return " ".join(name.casefold().replace("_", " ").replace("-", " ").split())


def _matching_ids(
    structures: Sequence[StructureMeasurement],
    all_labels: Mapping[int, str],
    predicate: Callable[[str], bool],
) -> set[int]:
    ids = {value for value, name in all_labels.items() if value > 0 and predicate(_norm(name))}
    for row in structures:
        if row["name"] is not None and predicate(_norm(row["name"])):
            ids.add(row["label"])
    return ids


def _single_fallback_ids(
    structures: Sequence[StructureMeasurement], matched: set[int], preset: MeasurePreset,
) -> set[int]:
    if matched or not _PRESETS[preset].single_structure_fallback:
        return matched
    if len(structures) == 1 and structures[0]["name"] is None:
        return {structures[0]["label"]}
    return matched


def _build_clinical_summary(
    preset: MeasurePreset | None,
    loaded: LoadedVolumes,
    structures: Sequence[StructureMeasurement],
    all_labels: Mapping[int, str],
    *,
    psa: float | None,
    height_cm: float | None,
) -> dict[str, JsonValue]:
    from medmlx.workflows.measure_geometry import measure_label_union, split_right_left_ml

    voxel_ml = loaded.voxel_mm3 / 1000.0
    if preset is None:
        total_voxels = sum(row["voxels"] for row in structures)
        return {
            "structure_count": len(structures),
            "total_foreground_volume_ml": round(total_voxels * voxel_ml, 3),
        }

    by_label = {row["label"]: row for row in structures}

    def _exact_ml(label_ids: set[int]) -> float:
        return sum(by_label[v]["voxels"] for v in label_ids if v in by_label) * voxel_ml

    if preset == "prostate":
        zone_names = frozenset({
            "pz", "tz", "cg", "peripheral zone", "transition zone", "central gland",
        })
        ids = _single_fallback_ids(
            structures,
            _matching_ids(
                structures, all_labels, lambda text: "prostate" in text or text in zone_names,
            ),
            preset,
        )
        present = {label for label in ids if label in by_label}
        if not present:
            summary: dict[str, JsonValue] = {"prostate_volume_ml": 0.0}
            if psa is not None:
                summary["psa_ng_ml"] = psa
                summary["psa_density_ng_ml2"] = None
            return summary
        if len(present) == 1:
            gland = by_label[next(iter(present))]
            exact_vol = gland["voxels"] * voxel_ml
            vol = gland["volume_ml"]
            rl, ap, si = gland["extent_rl_mm"], gland["extent_ap_mm"], gland["extent_si_mm"]
            max_3d = gland["max_3d_diameter_mm"]
        else:
            union = measure_label_union(loaded, present)
            assert union is not None
            whole = union[0]
            exact_vol = whole["voxels"] * voxel_ml
            vol = whole["volume_ml"]
            rl, ap, si = whole["extent_rl_mm"], whole["extent_ap_mm"], whole["extent_si_mm"]
            max_3d = whole["max_3d_diameter_mm"]
        summary = {
            "prostate_volume_ml": vol,
            "extent_rl_mm": rl,
            "extent_ap_mm": ap,
            "extent_si_mm": si,
            "max_3d_diameter_mm": max_3d,
        }
        pz_ids = _matching_ids(
            structures, all_labels, lambda t: t == "pz" or "peripheral" in t,
        )
        tz_ids = _matching_ids(
            structures, all_labels, lambda t: t == "tz" or "transition" in t,
        )
        if pz_ids or tz_ids:
            summary["peripheral_zone_ml"] = round(_exact_ml(pz_ids), 3)
            summary["transition_zone_ml"] = round(_exact_ml(tz_ids), 3)
        if psa is not None:
            summary["psa_ng_ml"] = psa
            summary["psa_density_ng_ml2"] = round(psa / exact_vol, 4) if exact_vol > 0 else None
        return summary

    if preset == "kidneys":
        if any(row["name"] is None for row in structures):
            raise InvalidInputError(
                "Unnamed label(s) with preset='kidneys' require model_id or labels to identify "
                "all structures"
            )
        r_par = _matching_ids(
            structures, all_labels, lambda t: "kidney" in t and "right" in t and "cyst" not in t,
        )
        l_par = _matching_ids(
            structures, all_labels, lambda t: "kidney" in t and "left" in t and "cyst" not in t,
        )
        r_cyst = _matching_ids(
            structures, all_labels, lambda t: "kidney" in t and "right" in t and "cyst" in t,
        )
        l_cyst = _matching_ids(
            structures, all_labels, lambda t: "kidney" in t and "left" in t and "cyst" in t,
        )

        def _side(
            par_ids: set[int], cyst_ids: set[int],
        ) -> tuple[float, float, float, float | None, float | None]:
            par_exact = _exact_ml(par_ids)
            cyst_exact = _exact_ml(cyst_ids)
            present = {v for v in (par_ids | cyst_ids) if v in by_label}
            if not present:
                return 0.0, par_exact, cyst_exact, None, None
            if len(present) == 1:
                row = by_label[next(iter(present))]
                return (
                    row["voxels"] * voxel_ml, par_exact, cyst_exact,
                    row["extent_si_mm"], row["max_3d_diameter_mm"],
                )
            union = measure_label_union(loaded, present)
            assert union is not None
            whole = union[0]
            return (
                whole["voxels"] * voxel_ml, par_exact, cyst_exact,
                whole["extent_si_mm"], whole["max_3d_diameter_mm"],
            )

        r_exact, r_par_exact, r_cyst_exact, r_cc, r_max3d = _side(r_par, r_cyst)
        l_exact, l_par_exact, l_cyst_exact, l_cc, l_max3d = _side(l_par, l_cyst)
        tkv_exact = r_exact + l_exact
        summary = {
            "right_kidney_ml": round(r_exact, 3),
            "left_kidney_ml": round(l_exact, 3),
            "total_kidney_volume_ml": round(tkv_exact, 3),
            "right_kidney_cc_length_mm": r_cc,
            "right_kidney_max_diameter_mm": r_max3d,
            "left_kidney_cc_length_mm": l_cc,
            "left_kidney_max_diameter_mm": l_max3d,
        }
        if r_cyst or l_cyst:
            summary["right_kidney_parenchyma_ml"] = round(r_par_exact, 3)
            summary["left_kidney_parenchyma_ml"] = round(l_par_exact, 3)
            summary["right_kidney_cyst_ml"] = round(r_cyst_exact, 3)
            summary["left_kidney_cyst_ml"] = round(l_cyst_exact, 3)
            summary["total_cyst_volume_ml"] = round(r_cyst_exact + l_cyst_exact, 3)
        if height_cm is not None:
            summary["height_cm"] = height_cm
            summary["height_adjusted_tkv_ml_per_m"] = round(tkv_exact / (height_cm / 100.0), 2)
        return summary

    if preset == "hemorrhage":
        tokens = ("hemorrhage", "haemorrhage", "bleed", "hematoma", "ich")
        ids = _single_fallback_ids(
            structures,
            _matching_ids(structures, all_labels, lambda t: any(tok in t for tok in tokens)),
            preset,
        )
        present = {v for v in ids if v in by_label}
        if not present:
            return {
                "hemorrhage_volume_ml": 0.0,
                "foci_count": 0,
                "largest_focus_ml": 0.0,
                "abc2_volume_ml": 0.0,
                "abc2_vs_mask_diff_ml": 0.0,
            }
        # Measure every focus without capping so aggregate ABC/2 is never truncated.
        union = measure_label_union(loaded, present, per_component=True, max_components=None)
        assert union is not None
        whole, foci_count, largest_ml, foci = union
        assert foci is not None and foci
        exact_vol = whole["voxels"] * voxel_ml
        abc2_exact = sum(
            (comp["abc2"]["a_mm"] * comp["abc2"]["b_mm"] * comp["abc2"]["c_mm"]) / 2000.0
            for comp in foci
        )
        primary = foci[0]["abc2"]
        summary = {
            "hemorrhage_volume_ml": whole["volume_ml"],
            "foci_count": foci_count,
            "largest_focus_ml": largest_ml,
            "abc2_a_mm": primary["a_mm"],
            "abc2_b_mm": primary["b_mm"],
            "abc2_c_mm": primary["c_mm"],
            "abc2_slice_index": primary["slice_index"],
            "abc2_volume_ml": round(abc2_exact, 3),
            "abc2_vs_mask_diff_ml": round(abc2_exact - exact_vol, 3),
        }
        if whole["intensity"] is not None:
            summary["intensity_mean"] = whole["intensity"]["mean"]
            summary["intensity_median"] = whole["intensity"]["median"]
            summary["intensity_max"] = whole["intensity"]["max"]
        return summary

    if preset == "effusion":
        if any(row["name"] is None for row in structures):
            raise InvalidInputError(
                "Unnamed label(s) with preset='effusion' require model_id or labels to identify "
                "effusion and lung labels"
            )
        pleural_ids = _matching_ids(
            structures, all_labels, lambda t: "pleural" in t and "effusion" in t,
        )
        pericardial_ids = _matching_ids(
            structures, all_labels, lambda t: "pericardial" in t and "effusion" in t,
        )
        lung_ids = _matching_ids(
            structures, all_labels, lambda t: "lung" in t and "effusion" not in t,
        )
        right_ml, left_ml, midline_source = split_right_left_ml(loaded, pleural_ids, lung_ids)
        pleural_total = round(_exact_ml(pleural_ids), 3)
        pericardial_ml = round(_exact_ml(pericardial_ids), 3)
        return {
            "pleural_effusion_total_ml": pleural_total,
            "right_pleural_effusion_ml": right_ml,
            "left_pleural_effusion_ml": left_ml,
            "midline_source": midline_source,
            "pericardial_effusion_ml": pericardial_ml,
        }

    if preset == "spleen":
        ids = _single_fallback_ids(
            structures,
            _matching_ids(structures, all_labels, lambda t: "spleen" in t),
            preset,
        )
        present = {v for v in ids if v in by_label}
        if not present:
            return {"spleen_volume_ml": 0.0}
        if len(present) == 1:
            row = by_label[next(iter(present))]
            vol_ml = row["volume_ml"]
            rl, ap, si = row["extent_rl_mm"], row["extent_ap_mm"], row["extent_si_mm"]
            max_3d, ax_long = row["max_3d_diameter_mm"], row["axial_longest_diameter_mm"]
        else:
            union = measure_label_union(loaded, present)
            assert union is not None
            whole = union[0]
            vol_ml = whole["volume_ml"]
            rl, ap, si = whole["extent_rl_mm"], whole["extent_ap_mm"], whole["extent_si_mm"]
            max_3d, ax_long = whole["max_3d_diameter_mm"], whole["axial_longest_diameter_mm"]
        splenic_index = round(rl * ap * si / 1000.0, 2)
        return {
            "spleen_volume_ml": vol_ml,
            "craniocaudal_length_mm": si,
            "max_3d_diameter_mm": max_3d,
            "axial_longest_diameter_mm": ax_long,
            "splenic_index_cm3": splenic_index,
        }

    # preset == "liver"
    lesion_tokens = ("lesion", "tumor", "tumour", "cancer")
    generic_lesions = frozenset({"cancer", "tumor", "tumour", "lesion", "lesions"})
    hepatic_tokens = ("liver", "hepatic", "hcc")
    liver_ids = _single_fallback_ids(
        structures,
        _matching_ids(
            structures, all_labels,
            lambda t: "liver" in t and not any(tok in t for tok in (*lesion_tokens, "vessel")),
        ),
        preset,
    )
    lesion_ids = _matching_ids(
        structures, all_labels,
        lambda t: (
            t in generic_lesions
            or (any(h in t for h in hepatic_tokens) and any(tok in t for tok in lesion_tokens))
        ),
    )
    present_liver = {v for v in liver_ids if v in by_label}
    present_lesion = {v for v in lesion_ids if v in by_label}
    parenchyma_exact = _exact_ml(present_liver)
    lesion_exact = _exact_ml(present_lesion)
    all_present = present_liver | present_lesion
    if not all_present:
        summary = {"liver_volume_ml": 0.0}
        if lesion_ids:
            summary["lesion_volume_ml"] = 0.0
            summary["tumor_burden_percent"] = 0.0
        return summary
    if len(all_present) == 1:
        only = by_label[next(iter(all_present))]
        total_exact = only["voxels"] * voxel_ml
        total_ml, cc_mm = only["volume_ml"], only["extent_si_mm"]
    else:
        union = measure_label_union(loaded, all_present)
        assert union is not None
        whole = union[0]
        total_exact = whole["voxels"] * voxel_ml
        total_ml, cc_mm = whole["volume_ml"], whole["extent_si_mm"]
    summary = {
        "liver_volume_ml": total_ml,
        "craniocaudal_length_mm": cc_mm,
    }
    if lesion_ids:
        summary["liver_parenchyma_ml"] = round(parenchyma_exact, 3)
        summary["lesion_volume_ml"] = round(lesion_exact, 3)
        summary["tumor_burden_percent"] = (
            round(100.0 * lesion_exact / total_exact, 2) if total_exact > 0 else 0.0
        )
    return summary


_CSV_BASE_COLUMNS: tuple[str, ...] = (
    "case_id",
    "label",
    "structure",
    "voxels",
    "volume_ml",
    "equivalent_diameter_mm",
    "extent_rl_mm",
    "extent_ap_mm",
    "extent_si_mm",
    "axial_longest_diameter_mm",
    "axial_short_diameter_mm",
    "axial_longest_slice",
    "max_axial_area_cm2",
    "max_3d_diameter_mm",
    "components",
    "largest_component_ml",
    "centroid_r_mm",
    "centroid_a_mm",
    "centroid_s_mm",
)
_CSV_INTENSITY_COLUMNS: tuple[str, ...] = (
    "intensity_mean",
    "intensity_median",
    "intensity_std",
    "intensity_iqr",
    "intensity_p5",
    "intensity_p95",
    "intensity_min",
    "intensity_max",
)


def _write_csv(
    path: Path, case_id: str, structures: Sequence[StructureMeasurement], *, has_intensity: bool,
) -> None:
    columns = (
        (*_CSV_BASE_COLUMNS, *_CSV_INTENSITY_COLUMNS) if has_intensity else _CSV_BASE_COLUMNS
    )
    rows: list[dict[str, str]] = []
    for item in structures:
        raw: dict[str, JsonValue] = {
            "case_id": case_id,
            "label": item["label"],
            "structure": item["name"] or f"label_{item['label']}",
            "voxels": item["voxels"],
            "volume_ml": item["volume_ml"],
            "equivalent_diameter_mm": item["equivalent_diameter_mm"],
            "extent_rl_mm": item["extent_rl_mm"],
            "extent_ap_mm": item["extent_ap_mm"],
            "extent_si_mm": item["extent_si_mm"],
            "axial_longest_diameter_mm": item["axial_longest_diameter_mm"],
            "axial_short_diameter_mm": item["axial_short_diameter_mm"],
            "axial_longest_slice": item["axial_longest_slice"],
            "max_axial_area_cm2": item["max_axial_area_cm2"],
            "max_3d_diameter_mm": item["max_3d_diameter_mm"],
            "components": item["components"],
            "largest_component_ml": item["largest_component_ml"],
            "centroid_r_mm": item["centroid_ras_mm"][0],
            "centroid_a_mm": item["centroid_ras_mm"][1],
            "centroid_s_mm": item["centroid_ras_mm"][2],
        }
        if has_intensity:
            stats = item["intensity"]
            for key in ("mean", "median", "std", "iqr", "p5", "p95", "min", "max"):
                raw[f"intensity_{key}"] = None if stats is None else stats[key]
        rows.append({col: csv_cell(raw.get(col)) for col in columns})

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _format_report(
    case_id: str,
    preset: MeasurePreset | None,
    model_id: str | None,
    structures: Sequence[StructureMeasurement],
    summary: Mapping[str, JsonValue],
) -> str:
    header = f"Case: {case_id}"
    if preset is not None:
        header += f" | Preset: {preset}"
    if model_id is not None:
        header += f" | Model: {model_id}"
    lines = [header, ""]

    if preset == "prostate":
        vol = summary.get("prostate_volume_ml")
        line = f"Prostate volume: {vol} mL"
        if "extent_rl_mm" in summary:
            line += (
                f" ({summary.get('extent_rl_mm')} x {summary.get('extent_ap_mm')} x "
                f"{summary.get('extent_si_mm')} mm RL x AP x SI)"
            )
        lines.append(line)
        if "peripheral_zone_ml" in summary:
            lines.append(
                f"Zones: peripheral {summary['peripheral_zone_ml']} mL, "
                f"transition {summary['transition_zone_ml']} mL"
            )
        if "psa_ng_ml" in summary:
            psad = summary.get("psa_density_ng_ml2")
            psad_text = "n/a" if psad is None else f"{psad} ng/mL^2"
            lines.append(f"PSA: {summary['psa_ng_ml']} ng/mL | PSA density: {psad_text}")
        lines.append("")
    elif preset == "kidneys":
        lines.append(
            f"Total kidney volume: {summary['total_kidney_volume_ml']} mL "
            f"(right {summary['right_kidney_ml']} mL, left {summary['left_kidney_ml']} mL)"
        )
        if "total_cyst_volume_ml" in summary:
            lines.append(
                f"Kidney cysts: {summary['total_cyst_volume_ml']} mL "
                f"(right {summary['right_kidney_cyst_ml']} mL, "
                f"left {summary['left_kidney_cyst_ml']} mL)"
            )
        if "height_adjusted_tkv_ml_per_m" in summary:
            lines.append(
                f"Height-adjusted TKV: {summary['height_adjusted_tkv_ml_per_m']} mL/m "
                f"(height {summary['height_cm']} cm)"
            )
        lines.append("")
    elif preset == "hemorrhage":
        lines.append(
            f"Hemorrhage volume: {summary['hemorrhage_volume_ml']} mL "
            f"({summary['foci_count']} focus/foci; largest {summary['largest_focus_ml']} mL)"
        )
        if "abc2_a_mm" in summary:
            foci = summary.get("foci_count")
            basis = (
                f"sum of {foci} foci; largest focus: "
                if isinstance(foci, int) and foci > 1
                else ""
            )
            lines.append(
                f"ABC/2 reference: {summary['abc2_volume_ml']} mL "
                f"({basis}A={summary['abc2_a_mm']} mm, B={summary['abc2_b_mm']} mm, "
                f"C={summary['abc2_c_mm']} mm; diff {summary['abc2_vs_mask_diff_ml']:+} mL)"
            )
        lines.append("")
    elif preset == "effusion":
        lines.append(
            f"Pleural effusion: {summary['pleural_effusion_total_ml']} mL total "
            f"(right {summary['right_pleural_effusion_ml']} mL, "
            f"left {summary['left_pleural_effusion_ml']} mL; "
            f"midline from {summary['midline_source']})"
        )
        lines.append(f"Pericardial effusion: {summary['pericardial_effusion_ml']} mL")
        lines.append("")
    elif preset == "spleen":
        if "craniocaudal_length_mm" in summary:
            lines.append(
                f"Spleen: {summary['spleen_volume_ml']} mL | "
                f"CC length {summary['craniocaudal_length_mm']} mm | "
                f"max 3D {summary['max_3d_diameter_mm']} mm | "
                f"splenic index {summary['splenic_index_cm3']} cm^3"
            )
        else:
            lines.append(f"Spleen: {summary['spleen_volume_ml']} mL")
        lines.append("")
    elif preset == "liver":
        line = f"Liver: {summary['liver_volume_ml']} mL"
        if "craniocaudal_length_mm" in summary:
            line += f" | CC length {summary['craniocaudal_length_mm']} mm"
        if "lesion_volume_ml" in summary:
            line += (
                f" | lesions {summary['lesion_volume_ml']} mL "
                f"({summary['tumor_burden_percent']}%)"
            )
        lines.append(line)
        lines.append("")

    if not structures:
        lines.append("No foreground structures detected.")
    else:
        for item in structures:
            label_name = item["name"] or f"label_{item['label']}"
            detail = (
                f"- {label_name} (label {item['label']}): {item['volume_ml']} mL | "
                f"RLxAPxSI {item['extent_rl_mm']} x {item['extent_ap_mm']} x "
                f"{item['extent_si_mm']} mm | "
                f"axial {item['axial_longest_diameter_mm']} x {item['axial_short_diameter_mm']} mm "
                f"(z={item['axial_longest_slice']}) | "
                f"3D max {item['max_3d_diameter_mm']} mm | "
                f"eq. diam {item['equivalent_diameter_mm']} mm"
            )
            if item["intensity"] is not None:
                stats = item["intensity"]
                detail += f" | intensity mean {stats['mean']:.1f} (median {stats['median']:.1f})"
            lines.append(detail)
    return "\n".join(lines) + "\n"


def _select_preview_window(
    preset: MeasurePreset | None, loaded: LoadedVolumes,
) -> str | None:
    if preset is None or loaded.scan_data is None:
        return None
    window = _PRESETS[preset].ct_window
    if window is None:
        return None
    import numpy as np

    # Only apply CT HU presets when the scan intensity range actually includes air HU.
    scan = loaded.scan_data
    finite = scan[np.isfinite(scan)]
    if finite.size and float(finite.min()) < -500.0:
        return window
    return None


def _publish_measurements(
    *,
    stage: Path,
    destination: Path,
    case_id: str,
    preset: MeasurePreset | None,
    model_id: str | None,
    mask_path: Path,
    image_path: Path | None,
    label_names: Mapping[int, str],
    segmented_mask: tuple[Path, Artifact] | None,
    psa: float | None,
    height_cm: float | None,
    per_component: bool,
    preview: bool,
) -> dict[str, object]:
    from medmlx.workflows.measure_geometry import load_canonical_volumes, measure_structures

    loaded = load_canonical_volumes(mask_path, image_path=image_path)
    structures = measure_structures(
        loaded, label_names=label_names, per_component=per_component,
    )
    summary = _build_clinical_summary(
        preset, loaded, structures, label_names, psa=psa, height_cm=height_cm,
    )

    stage_paths: dict[str, Path] = {}
    artifacts: dict[str, Artifact] = {}

    if segmented_mask is not None:
        src_mask, mask_artifact = segmented_mask
        suffix = ".nii.gz" if src_mask.name.lower().endswith(".nii.gz") else src_mask.suffix
        staged_mask = stage / f"mask{suffix}"
        if src_mask.resolve().is_relative_to(stage.resolve()):
            src_mask.rename(staged_mask)
        else:
            shutil.copy2(src_mask, staged_mask)
        seg_dir = stage / "_seg"
        if seg_dir.exists():
            shutil.rmtree(seg_dir)
        stage_paths["mask"] = staged_mask
        artifacts["mask"] = mask_artifact
        effective_mask = staged_mask
        published_mask_path = (destination / staged_mask.name).as_posix()
    else:
        effective_mask = mask_path
        published_mask_path = mask_path.resolve().as_posix()

    json_path = stage / "measurements.json"
    csv_path = stage / "measurements.csv"
    report_path = stage / "report.txt"

    recorded_image = dicom_run.active_dicom_source(image_path) or image_path
    document: dict[str, object] = {
        "schema_version": 1,
        "case_id": case_id,
        "source": {
            "mode": "segment_and_measure" if segmented_mask is not None else "mask_only",
            "preset": preset,
            "model_id": model_id,
            "mask_path": published_mask_path,
            "image_path": None if recorded_image is None else recorded_image.resolve().as_posix(),
        },
        "geometry": loaded.geometry,
        "structures": structures,
        "summary": summary,
    }
    json_path.write_text(json.dumps(document, indent=2, allow_nan=False), encoding="utf-8")
    _write_csv(csv_path, case_id, structures, has_intensity=loaded.scan_data is not None)
    report_path.write_text(
        _format_report(case_id, preset, model_id, structures, summary), encoding="utf-8",
    )

    stage_paths["measurements"] = json_path
    stage_paths["measurements_table"] = csv_path
    stage_paths["report"] = report_path
    artifacts["measurements"] = artifact(kind="report", coordinate_space="not_applicable")
    artifacts["measurements_table"] = artifact(
        kind="measurement", coordinate_space="not_applicable",
    )
    artifacts["report"] = artifact(kind="report", coordinate_space="not_applicable")

    if preview and find_spec("PIL") is not None:
        png, _ = preview_with_summary(
            effective_mask,
            image_path=image_path,
            root=None,
            labels=label_names or None,
            names_from="outputs" if segmented_mask is not None else (
                "declaration" if model_id is not None and label_names else None
            ),
            artifact_kind="label_map",
            axis="orthoview",
            window=_select_preview_window(preset, loaded),
        )
        preview_path = stage / "preview.png"
        preview_path.write_bytes(png)
        stage_paths["preview"] = preview_path
        artifacts["preview"] = artifact(kind="preview", coordinate_space="not_applicable")

    outputs = {
        role: (destination / path.relative_to(stage)).as_posix()
        for role, path in stage_paths.items()
    }
    checked = CheckedOutputs(outputs, artifacts)
    validate_outputs({"outputs": checked.paths, "artifacts": checked.artifacts})
    stage.rename(destination)

    details: dict[str, object] = {
        "case_id": case_id,
        "mode": "segment_and_measure" if segmented_mask is not None else "mask_only",
        "preset": preset,
        "model_id": model_id,
        "structure_count": len(structures),
        "summary": summary,
    }
    return {"outputs": checked.paths, "artifacts": checked.artifacts, "details": details}


def _execute(
    *,
    output_dir: str | Path,
    image_path: str | Path | None,
    image_paths: dict[str, str | Path] | None,
    mask_path: str | Path | None,
    preset: MeasurePreset | None,
    model_id: str | None,
    classes: str | list[str] | None,
    weights_path: str | Path | None,
    model_arguments: dict[str, JsonValue] | None,
    labels: dict[str, str] | None,
    case_id: str | None,
    psa: float | None,
    height_cm: float | None,
    per_component: bool,
    preview: bool,
    mode: SegmentationMode | None,
    loaded_runner: tuple[registry.ModelSpec, Callable[..., object]] | None = None,
) -> dict[str, object]:
    _validate_invocation(
        output_dir=output_dir,
        image_path=image_path,
        image_paths=image_paths,
        mask_path=mask_path,
        preset=preset,
        model_id=model_id,
        classes=classes,
        weights_path=weights_path,
        model_arguments=model_arguments,
        labels=labels,
        case_id=case_id,
        psa=psa,
        height_cm=height_cm,
        per_component=per_component,
        preview=preview,
        mode=mode,
        resident_runner=loaded_runner,
    )
    parsed_preset = _parse_preset(preset)
    parsed_classes = _parse_classes(classes)
    parsed_labels = _parse_labels(labels)
    parsed_psa = _parse_optional_float("psa", psa, minimum=0.0)
    parsed_height = _parse_optional_float("height_cm", height_cm, minimum=30.0, maximum=300.0)
    parsed_model_args = _parse_model_arguments(model_arguments, reserved=_RESERVED_MODEL_ARGS)
    identifier = (
        case_id if case_id is not None else _default_case_id(image_path, image_paths, mask_path)
    )

    destination = Path(output_dir).expanduser().absolute()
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
            if parsed_labels is not None:
                label_names.update(parsed_labels)
            return _publish_measurements(
                stage=stage,
                destination=destination,
                case_id=identifier,
                preset=parsed_preset,
                model_id=model_id,
                mask_path=resolved_mask,
                image_path=resolved_image,
                label_names=label_names,
                segmented_mask=None,
                psa=parsed_psa,
                height_cm=parsed_height,
                per_component=per_component,
                preview=preview,
            )

        target_model_id = (
            model_id
            if model_id is not None
            else _PRESETS[cast(MeasurePreset, parsed_preset)].default_model
        )
        seg_dir = stage / "_seg"
        use_resident = loaded_runner is not None and loaded_runner[0].id == target_model_id
        resident = loaded_runner[1] if use_resident and loaded_runner is not None else None
        spec, bound_args = _resolve_segmentation_call(
            target_model_id,
            preset=parsed_preset,
            explicit_model_id=model_id,
            image_path=image_path,
            image_paths=image_paths,
            weights_path=weights_path,
            classes=parsed_classes,
            mode=mode,
            model_arguments=parsed_model_args,
            output_dir=seg_dir,
            resident_runner=resident,
        )
        if use_resident and loaded_runner is not None:
            seg_result = loaded_runner[1](**bound_args)
        else:
            seg_result = registry.resolve(spec.run)(**bound_args)

        seg_mask_path, mask_artifact, label_names, ref_image = _extract_mask_output(
            seg_result, spec, image_path, image_paths,
        )
        if parsed_labels is not None:
            label_names.update(parsed_labels)
        out_labels: list[OutputLabel] = [
            {"value": value, "name": name} for value, name in sorted(label_names.items())
        ]
        if out_labels:
            updated_artifact: Artifact = {
                "kind": mask_artifact["kind"],
                "coordinate_space": mask_artifact["coordinate_space"],
                "labels": out_labels,
            }
            if "grid_of" in mask_artifact:
                updated_artifact["grid_of"] = mask_artifact["grid_of"]
            if "units" in mask_artifact:
                updated_artifact["units"] = mask_artifact["units"]
            mask_artifact = updated_artifact

        return _publish_measurements(
            stage=stage,
            destination=destination,
            case_id=identifier,
            preset=parsed_preset,
            model_id=spec.id,
            mask_path=seg_mask_path,
            image_path=ref_image,
            label_names=label_names,
            segmented_mask=(seg_mask_path, mask_artifact),
            psa=parsed_psa,
            height_cm=parsed_height,
            per_component=per_component,
            preview=preview,
        )


def run(
    *,
    output_dir: str | Path,
    image_path: str | Path | None = None,
    image_paths: dict[str, str | Path] | None = None,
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
    return _execute(
        output_dir=output_dir,
        image_path=image_path,
        image_paths=image_paths,
        mask_path=mask_path,
        preset=preset,
        model_id=model_id,
        classes=classes,
        weights_path=weights_path,
        model_arguments=model_arguments,
        labels=labels,
        case_id=case_id,
        psa=psa,
        height_cm=height_cm,
        per_component=per_component,
        preview=preview,
        mode=mode,
    )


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
        self._preset = _parse_preset(preset)
        self._explicit_model_id = model_id
        self._weights_path = weights_path
        self._closed = False
        self._loaded_object: object | None = None
        self._loaded_runner: tuple[registry.ModelSpec, Callable[..., object]] | None = None

        prep_args = _parse_model_arguments(
            preparation_arguments, reserved=frozenset({"weights_path", "model"}),
        )
        target_model_id = (
            model_id
            if model_id is not None
            else (_PRESETS[self._preset].default_model if self._preset is not None else None)
        )
        if target_model_id is None:
            if weights_path is not None or prep_args:
                raise ValueError(
                    "weights_path and preparation_arguments require preset or model_id"
                )
            return

        spec = registry.get_model(target_model_id)
        if spec.task != "segmentation":
            raise ValueError(
                f"{target_model_id!r} has task {spec.task!r}; measure requires a segmentation model"
            )
        if spec.cohort is not None:
            loader = registry.resolve(spec.cohort)
            loader_args: dict[str, JsonValue] = dict(prep_args)
            if weights_path is not None:
                loader_args["weights_path"] = str(weights_path)
            bound_prep = registry.bound_arguments(spec, loader, loader_args)
            inspect.signature(loader).bind(**bound_prep)
            loaded = loader(**bound_prep)
            operation_name = registry.operation(spec)
            runner = cast(Callable[..., object], getattr(loaded, operation_name))
            self._loaded_object = loaded
            self._loaded_runner = (spec, runner)
        elif prep_args:
            raise ValueError(
                f"{target_model_id} does not support cohort preparation_arguments"
            )

    def run(
        self,
        *,
        output_dir: str | Path,
        image_path: str | Path | None = None,
        image_paths: dict[str, str | Path] | None = None,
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
        effective_preset = _parse_preset(self._preset if preset is None else preset)
        effective_model_id = self._explicit_model_id if model_id is None else model_id
        if self._loaded_runner is not None and mask_path is None:
            effective_target = (
                effective_model_id
                if effective_model_id is not None
                else (
                    _PRESETS[effective_preset].default_model
                    if effective_preset is not None
                    else None
                )
            )
            if effective_target is not None and effective_target != self._loaded_runner[0].id:
                raise ValueError(
                    f"Session loaded {self._loaded_runner[0].id!r}; cannot switch to "
                    f"{effective_target!r} per case"
                )
        return _execute(
            output_dir=output_dir,
            image_path=image_path,
            image_paths=image_paths,
            mask_path=mask_path,
            preset=effective_preset,
            model_id=effective_model_id,
            classes=classes,
            weights_path=(
                None if (mask_path is not None or self._loaded_runner is not None)
                else self._weights_path
            ),
            model_arguments=model_arguments,
            labels=labels,
            case_id=case_id,
            psa=psa,
            height_cm=height_cm,
            per_component=per_component,
            preview=preview,
            mode=mode,
            loaded_runner=self._loaded_runner,
        )

    def close(self) -> None:
        """Release any resident segmentation model."""
        if self._closed:
            return
        self._closed = True
        loaded = self._loaded_object
        self._loaded_object = None
        self._loaded_runner = None
        if loaded is not None:
            close_fn = cast(Callable[[], None] | None, getattr(loaded, "close", None))
            if callable(close_fn):
                close_fn()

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

    Supply ``preset`` or ``model_id`` to load the underlying segmentation model once
    across all cases, or omit both to batch-measure existing NIfTI masks.
    """
    return MeasureSession(
        preset=preset,
        model_id=model_id,
        weights_path=weights_path,
        preparation_arguments=preparation_arguments,
    )
