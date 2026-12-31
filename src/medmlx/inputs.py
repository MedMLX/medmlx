"""Validate image declarations and match a study's acquisition metadata without file I/O."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import cast

from medmlx_core.declarations import ImageInput, InputOption
from medmlx_core.files import check_channel_names

from medmlx.payloads import DicomMatch, DicomSeries, JsonValue, UnmatchedInputs


def _object(value: object, field: str) -> dict[str, object]:
    if not isinstance(value, dict) or not value or not all(
        isinstance(key, str) for key in cast(dict[object, object], value)
    ):
        raise ValueError(f"{field} must be a non-empty object with string keys")
    return cast(dict[str, object], value)


def _image(value: object, field: str) -> ImageInput:
    image = _object(value, field)
    if "modality" not in image:
        raise ValueError(f"{field} needs a modality")
    for key, item in image.items():
        if key not in ImageInput.__annotations__:
            raise ValueError(f"Unknown image field {field}.{key}")
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field}.{key} must be non-empty text")
    return cast(ImageInput, image)


def requirements(value: object, example: object = None) -> str | None:
    """Freeze validated alternatives as JSON so callers never share mutable declarations."""
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise ValueError("input_requirements must be a non-empty list of alternatives")
    paths = cast(Mapping[str, object], example).get("image_paths") if isinstance(
        example, Mapping
    ) else None
    options: list[dict[str, object]] = []
    for index, item in enumerate(cast(list[object], value)):
        field = f"input_requirements[{index}]"
        option = _object(item, field)
        unknown = option.keys() - InputOption.__annotations__.keys()
        if unknown:
            raise ValueError(f"Unknown fields in {field}: {sorted(unknown)}")
        images = _object(option.get("images"), f"{field}.images")
        for name, image in images.items():
            if not name.isidentifier() and not (
                name.startswith("image_paths.") and name.removeprefix("image_paths.").isidentifier()
            ):
                raise ValueError(f"Invalid image argument {name!r} in {field}")
            _image(image, f"{field}.images.{name}")
        if "same_grid" in option and not isinstance(option["same_grid"], bool):
            raise ValueError(f"{field}.same_grid must be a boolean")
        if "arguments" in option:
            arguments = _object(option["arguments"], f"{field}.arguments")
            for key, arg in arguments.items():
                if not key.isidentifier() or not isinstance(arg, str | bool):
                    raise ValueError(f"Invalid argument {key!r} in {field}")
        # Disambiguate legacy bare channels from independent runner parameters
        # only when the provider itself supplies the corresponding mapping.
        if isinstance(paths, Mapping) and images.keys() == paths.keys():
            option = {**option, "images": {f"image_paths.{k}": v for k, v in images.items()}}
        options.append(option)
    return json.dumps(options, allow_nan=False)


def _channels(option: InputOption) -> dict[str, ImageInput]:
    """Canonical mapping keys for named image_paths, including older bare declarations."""
    channels = {key.removeprefix("image_paths."): im for key, im in option["images"].items()}
    if len(channels) != len(option["images"]):
        raise ValueError("Duplicate bare and qualified image channel names")
    return channels


def _channel_options(options: list[InputOption], image_paths: object) -> list[InputOption]:
    """Keep *all* complete alternatives until the actual acquisitions are known."""
    matched: list[InputOption] = []
    errors: list[str] = []
    for option in options:
        channels = _channels(option)
        try:
            check_channel_names(image_paths, list(channels))
        except ValueError as error:
            errors.append(str(error))
        else:
            matched.append(option)
    if not matched and errors:
        raise ValueError(" or ".join(errors))
    return matched


def check_channels(options: list[InputOption], image_paths: object) -> bool:
    """Validate named channels and return the grid constraint for file-only inputs."""
    return any(option.get("same_grid") for option in _channel_options(options, image_paths))


def suv_images(options: list[InputOption], supplied: Mapping[str, object]) -> dict[str, object]:
    """Return the supplied images that must be PET in SUV, by argument or channel name.

    An image counts when every alternative that fits the other arguments declares it so.
    """
    fitting = [
        option for option in options
        if all(supplied.get(key) in (None, value)
               for key, value in option.get("arguments", {}).items())
    ]
    paths = supplied.get("image_paths")
    channels: Mapping[str, object] = {}
    if isinstance(paths, Mapping):
        channels = cast(Mapping[str, object], paths)
    declared: dict[str, list[ImageInput]] = {}
    for option in fitting:
        for name, image in _channels(option).items():
            declared.setdefault(name, []).append(image)
    return {
        name: value for name, images in declared.items()
        if (value := channels.get(name, supplied.get(name))) is not None and all(
            canonical_modality(image["modality"]) == "pet"
            and image.get("units", "").strip().upper() == "SUV"
            for image in images
        )
    }


type Facts = frozenset[tuple[str, str]]

MODALITY_SYNONYMS: dict[str, frozenset[str]] = {
    "ct": frozenset({"ct", "cta", "ctpa", "cbct"}),
    "mri": frozenset({"mri", "mr", "mra"}),
    "pet": frozenset({"pet", "fdg"}),
    "radiograph": frozenset({"xray", "cxr", "radiograph", "radiographs"}),
    # In a radiology goal "pathology" means disease ("brain pathology on MRI"), so the bare
    # word is no modality cue. A declared "pathology" modality still canonicalizes to itself.
    "pathology": frozenset({"histopathology", "wsi"}),
    "ultrasound": frozenset({"ultrasound"}),
    "endoscopy": frozenset({"endoscopy", "endoscopic"}),
}
MODALITY_TO_CANONICAL: dict[str, str] = {
    word: canonical
    for canonical, aliases in MODALITY_SYNONYMS.items()
    for word in aliases
}


def canonical_modality(value: str) -> str:
    """Canonicalize scan modality strings across goals, declarations and available scans."""
    normalized = re.sub(r"\bx[- ]ray\b", "xray", value.strip().casefold())
    return MODALITY_TO_CANONICAL.get(normalized, normalized)


def _facts(image: ImageInput) -> Facts:
    return frozenset(
        (key, canonical_modality(value) if key == "modality" else value.strip().casefold())
        for key, value in cast(dict[str, str], image).items()
    )


def _compatible(required: Facts, acquired: Facts) -> bool:
    """A missing fact is not evidence that a required acquisition matches."""
    return required <= acquired


def inventory(value: object) -> list[Facts] | None:
    """Keep one entry per available scan, including repeated acquisition types."""
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise ValueError("available_inputs must be a non-empty list of image descriptions")
    return [_facts(_image(item, f"available_inputs[{i}]"))
            for i, item in enumerate(cast(list[object], value))]


def matches(option: InputOption, available: list[Facts] | None) -> bool:
    """Match every required channel to a distinct scan in any order."""
    return available is None or _candidates(option, available) is not None


def _candidates(option: InputOption, available: list[Facts]) -> list[list[int]] | None:
    """Keep channel candidates only if a complete, distinct assignment exists."""
    if len(option["images"]) > len(available):
        return None
    required = [_facts(image) for image in option["images"].values()]
    candidates = [
        [i for i, scan in enumerate(available) if _compatible(need, scan)]
        for need in required
    ]
    assigned: dict[int, int] = {}

    def assign(channel: int, seen: set[int]) -> bool:
        # A more specific channel can need a scan already assigned to a general one.
        for scan in candidates[channel]:
            if scan in seen:
                continue
            seen.add(scan)
            if scan not in assigned or assign(assigned[scan], seen):
                assigned[scan] = channel
                return True
        return False

    return candidates if all(assign(channel, set()) for channel in range(len(required))) else None


type Studies = dict[str, list[tuple[DicomSeries, Facts]]]


def unmet(
    model_id: str, options: list[InputOption], study_uid: str | None, scans: list[Facts],
) -> UnmatchedInputs:
    """List unmet channels by alternative, retaining the exact requested acquisition."""
    missing = [
        {key: image for key, image in option["images"].items()
         if not any(_compatible(_facts(image), scan) for scan in scans)}
        for option in options
    ]
    return {
        "id": model_id, "study_uid": study_uid, "missing": missing,
        "reason": ("Missing required acquisition metadata or scans" if all(missing)
                   else "Each required channel needs a distinct series"),
    }


def studies(series: list[DicomSeries]) -> Studies:
    """Never pool different studies or count one series twice."""
    groups: Studies = {}
    seen: set[str] = set()
    for row in series:
        if row["series_uid"] in seen:
            raise ValueError("Duplicate DICOM series UID")
        seen.add(row["series_uid"])
        if row["study_uid"]:
            entries = groups.setdefault(row["study_uid"], [])
            if row["image_input"] is not None:
                entries.append((row, _facts(row["image_input"])))
    return groups


def image_arguments(option: InputOption, files: dict[str, str]) -> dict[str, JsonValue]:
    """Translate declared channel names to the runner's nested keyword arguments."""
    arguments: dict[str, JsonValue] = dict(option.get("arguments", {}))
    paths: dict[str, JsonValue] = {}
    for key, path in files.items():
        if key.startswith("image_paths."):
            paths[key.removeprefix("image_paths.")] = path
        else:
            arguments[key] = path
    if paths:
        arguments["image_paths"] = paths
    return arguments


_CTMR_MODE_REQUIRED = (
    "The installed mlx-segment-ct lacks automatic DICOM settings. Upgrade mlx-segment-ct "
    "or specify modality explicitly (CT_BODY for CT, MRI_BODY or MRI_BRAIN for MRI)"
)


def _missing_ctmr_mode(model_id: str, option: InputOption) -> bool:
    # Older CTMR releases advertise both acquisitions but default to MRI_BODY for either.
    return model_id == "mlx-segment-ctmr" and "modality" not in option.get("arguments", {})


_PET_REQUIREMENTS_MISSING = (
    "The installed nnunet-mlx lacks FDG and SUV requirements for the pet channel. "
    "Upgrade nnunet-mlx or supply a verified SUV NIfTI."
)


def _missing_pet_requirements(model_id: str, option: InputOption) -> bool:
    # Published AutoPET II describes a quantitative input but declares only PET.
    # Never infer a tracer or scale on behalf of an older provider.
    if model_id not in {"nnunet-autopet", "nnunet-autopet2023"}:
        return False
    pet = _channels(option).get("pet")
    return pet is None or "tracer" not in pet or "units" not in pet


def dicom_matches(
    options: list[InputOption], groups: Studies, *, model_id: str,
) -> tuple[list[InputOption], list[DicomMatch]]:
    """Suggest conversion destinations and input keywords only for unambiguous series."""
    accepted: list[InputOption] = []
    plans: list[DicomMatch] = []
    for option in options:
        index = len(accepted)
        for study, entries in groups.items():
            choices = _candidates(option, [facts for _, facts in entries])
            if choices is None:
                continue
            if index == len(accepted):
                accepted.append(option)
            channels = dict(zip(option["images"], choices, strict=True))
            review: list[str] = []
            arguments: dict[str, JsonValue] | None = None
            if any(len(indices) > 1 for indices in choices):
                review.append("Choose among multiple candidate series before conversion")
            else:
                arguments = image_arguments(option, {
                    key: cast(str, entries[indices[0]][0]["suggested_path"])
                    for key, indices in channels.items()
                })
            if option.get("same_grid"):
                review.append("Verify alignment and a shared voxel grid before inference")
            plans.append({
                "study_uid": study, "option_index": index, "input_arguments": arguments,
                "candidates": {
                    key: [entries[i][0]["series_uid"] for i in indices]
                    for key, indices in channels.items()
                },
                "review": review,
            })
    # Multiple modes can use the very same MRI series. A series match alone
    # cannot establish whether the body or brain class vocabulary is intended.
    for plan in plans:
        choices = {
            accepted[other["option_index"]].get("arguments", {}).get("modality")
            for other in plans if other["study_uid"] == plan["study_uid"]
            and other["candidates"] == plan["candidates"]
        }
        if len(choices) > 1:
            plan["review"].append("Choose the segmentation modality for this acquisition")
            plan["input_arguments"] = None
        elif _missing_pet_requirements(model_id, accepted[plan["option_index"]]):
            plan["review"].append(_PET_REQUIREMENTS_MISSING)
            plan["input_arguments"] = None
        elif _missing_ctmr_mode(model_id, accepted[plan["option_index"]]):
            plan["review"].append(_CTMR_MODE_REQUIRED)
            plan["input_arguments"] = None
    return accepted, plans


def dicom_mode(
    options: list[InputOption], modality: str | None, arguments: Mapping[str, object],
    *, model_id: str = "",
) -> dict[str, JsonValue]:
    """Select automatic runner options from the acquired single image."""
    modes = [
        (option["images"]["image_path"]["modality"], defaults)
        for option in options
        if set(option["images"]) == {"image_path"} and (defaults := option.get("arguments"))
    ]
    acquired = "MRI" if modality == "MR" else modality
    # The loader's interactive flag preloads point weights. Only prompts on
    # this scan suppress the all-classes vocabulary.
    prompted = any(arguments.get(key) is not None for key in (
        "classes", "points", "point_labels", "previous_logits_path",
    ))
    if not modes:
        if not any(_missing_ctmr_mode(model_id, option) for option in options):
            return {}
        explicit = arguments.get("modality")
        if acquired not in ("CT", "MRI"):
            raise ValueError(f"No automatic input mode for DICOM modality {modality!r}")
        if explicit is None:
            if prompted:
                return {}
            raise ValueError(_CTMR_MODE_REQUIRED)
        allowed = ("CT_BODY",) if acquired == "CT" else ("MRI_BODY", "MRI_BRAIN")
        if not isinstance(explicit, str) or explicit not in allowed:
            raise ValueError(f"Runner options conflict with DICOM modality {modality!r}")
        return {"modality": explicit}
    candidates = [values for kind, values in modes if kind == acquired]
    if not candidates:
        raise ValueError(f"No automatic input mode for DICOM modality {modality!r}")
    if prompted:
        # Prompted CTMR requests prohibit an all-class modality.
        candidates = [{k: v for k, v in values.items() if k != "modality"} for values in candidates]
    compatible = [
        values for values in candidates
        if all(arguments.get(key) in (None, value) for key, value in values.items())
    ]
    if not compatible:
        raise ValueError(f"Runner options conflict with DICOM modality {modality!r}")
    if any(values != compatible[0] for values in compatible[1:]):
        raise ValueError("Choose an explicit modality for this MRI acquisition")
    return dict(compatible[0])


def bind_acquisitions(
    options: list[InputOption], rows: Mapping[str, DicomSeries], arguments: Mapping[str, object],
    supplied: Mapping[str, object], *, model_id: str,
) -> tuple[bool, dict[str, JsonValue]]:
    """Validate the caller's exact binding without reassigning scans as discovery can.

    NIfTI channels have no DICOM acquisition evidence. They still participate in
    channel and grid checks. Only an option that fits *all* DICOM slots can set
    defaults or require a shared grid.
    """
    names: dict[str, str] = {}
    scans: dict[str, Facts] = {}
    for key, row in rows.items():
        uid = row["series_uid"]
        if uid in names:
            raise ValueError(f"{names[uid]} and {key} require distinct DICOM series (same UID)")
        names[uid] = key
        if row["image_input"] is None:
            raise ValueError(f"{key}: {'; '.join(row['review'])}")
        scans[key] = _facts(row["image_input"])

    if arguments.get("image_paths") is not None:
        options = _channel_options(options, arguments["image_paths"])
    else:
        options = [opt for opt in options if rows.keys() <= opt["images"].keys()
                   and all(arguments.get(name) is not None for name in opt["images"])]
    compatible: list[InputOption] = []
    errors: list[str] = []
    for option in options:
        channels = _channels(option)
        if not scans.keys() <= channels.keys():
            continue
        if "pet" in scans and _missing_pet_requirements(model_id, option):
            errors.append(_PET_REQUIREMENTS_MISSING)
            continue
        for key, facts in scans.items():
            need = _facts(channels[key])
            if not _compatible(need, facts):
                actual = dict(facts)
                expected = cast(dict[str, str], channels[key])
                reason = ", ".join(
                    f"requires {field} {expected[field]} (found {actual[field].upper()})"
                    if field in actual else f"requires {field} {expected[field]} (unconfirmed)"
                    for field, _ in sorted(need - facts)
                )
                review = "; ".join(rows[key]["review"])
                errors.append(f"{key} {reason}" + (f"; {review}" if review else ""))
                break
        else:
            compatible.append(option)
    if not compatible:
        reason = " or ".join(dict.fromkeys(errors)) or "No complete declared input option"
        raise ValueError(f"{model_id}: {reason}")

    mode: dict[str, JsonValue]
    if "image_path" in rows:
        mode = dicom_mode(compatible, rows["image_path"]["modality"], supplied, model_id=model_id)
    else:
        compatible = [
            opt for opt in compatible
            if all(supplied.get(k) in (None, v) for k, v in opt.get("arguments", {}).items())
        ]
        if not compatible:
            raise ValueError(f"{model_id}: runner options conflict with DICOM acquisitions")
        mode = dict(compatible[0].get("arguments", {}))
        if any(opt.get("arguments", {}) != mode for opt in compatible[1:]):
            raise ValueError(f"{model_id}: choose explicit options for these DICOM acquisitions")
    same_grid = compatible[0].get("same_grid", False)
    if any(opt.get("same_grid", False) != same_grid for opt in compatible[1:]):
        raise ValueError(f"{model_id}: ambiguous DICOM grid requirements")
    return same_grid, mode
