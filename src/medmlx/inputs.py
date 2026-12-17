"""Validate image declarations and match a study's acquisition metadata without file I/O."""

from __future__ import annotations

import json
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


def requirements(value: object) -> str | None:
    """Freeze validated alternatives as JSON so callers never share mutable declarations."""
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise ValueError("input_requirements must be a non-empty list of alternatives")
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
    return json.dumps(value, allow_nan=False)


def check_channels(options: list[InputOption], image_paths: object) -> bool:
    """Validate named channels and return whether they must share one grid."""
    errors: list[str] = []
    for option in options:
        channels = [key.removeprefix("image_paths.") for key in option["images"]
                    if key.startswith("image_paths.")]
        if not channels:
            # Some declarations name the channels directly. Only treat them
            # as a map when they match the supplied image_paths keys.
            if (option.get("same_grid") and isinstance(image_paths, Mapping)
                    and option["images"].keys() == image_paths.keys()):
                return True
            continue
        try:
            check_channel_names(cast(object, image_paths), channels)
        except ValueError as error:
            errors.append(str(error))
        else:
            return option.get("same_grid", False)
    if errors:
        raise ValueError(" or ".join(errors))
    return False


type Facts = frozenset[tuple[str, str]]


def _facts(image: ImageInput) -> Facts:
    return frozenset((key, value.strip().casefold()) for key, value in
                     cast(dict[str, str], image).items())


def inventory(value: object) -> list[Facts] | None:
    """Keep one entry per available scan, including repeated acquisition types."""
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise ValueError("available_inputs must be a non-empty list of image descriptions")
    return [_facts(_image(item, f"available_inputs[{i}]"))
            for i, item in enumerate(cast(list[object], value))]


def matches(option: InputOption, modality: str | None, available: list[Facts] | None) -> bool:
    """Match every required channel to a distinct scan in any order."""
    images = option["images"].values()
    if modality is not None and not any(
        image["modality"].strip().casefold() == modality for image in images
    ):
        return False
    return available is None or _candidates(option, available) is not None


def _candidates(option: InputOption, available: list[Facts]) -> list[list[int]] | None:
    """Keep channel candidates only if a complete, distinct assignment exists."""
    if len(option["images"]) > len(available):
        return None
    required = [_facts(image) for image in option["images"].values()]
    candidates = [[i for i, scan in enumerate(available) if need <= scan] for need in required]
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
         if not any(_facts(image) <= scan for scan in scans)}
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
        and {"ct", "modality"}.intersection(defaults)
    ]
    acquired = "MRI" if modality == "MR" else modality
    prompted = any(arguments.get(key) is not None for key in (
        "classes", "points", "point_labels", "previous_logits_path",
    )) or arguments.get("interactive")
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
