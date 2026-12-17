"""Transparent DICOM series conversion and automatic DICOM SEG export for model runs."""

from __future__ import annotations

import json
import math
import os
import re
import stat
from collections.abc import Callable, Collection, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from medmlx_core.files import publish, publish_new_files
from medmlx_core.outputs import Artifact, OutputLabel, artifact, validate_outputs
from medmlx_core.timing import measure_stage

from medmlx import dicom_seg, inputs, outputs, registry
from medmlx.payloads import ImageCheck, ImageGrid, JsonValue, OutputNamesFrom

type SeriesUid = str | dict[str, str] | None
type SeriesUidInput = str | Mapping[str, str] | None

IMAGE_INPUT_KEYS = frozenset({
    "image_path",
    "image_paths",
    "input_path",
    "moving_path",
    "fixed_path",
})
_RASTER_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})
_NIFTI_SUFFIXES = (".nii", ".nii.gz")
_MAGIC_PROBE_LIMIT = 16

_ACTIVE_DICOM_SOURCES: ContextVar[Mapping[Path, _ConvertedInput] | None] = ContextVar(
    "_ACTIVE_DICOM_SOURCES", default=None,
)


@dataclass(frozen=True, slots=True)
class _DirectorySlot:
    param: str
    channel: str | None
    list_index: int | None
    folder: Path
    uid_keys: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _ConvertedInput:
    param: str
    channel: str | None
    list_index: int | None
    uid_keys: tuple[str, ...]
    dicom_dir: Path
    nifti_path: Path
    series_uid: str


def active_dicom_source(path: str | Path | None) -> Path | None:
    """Return the original DICOM folder when ``path`` is a temporary converted NIfTI."""
    if path is None:
        return None
    active = _ACTIVE_DICOM_SOURCES.get()
    if not active:
        return None
    resolved = Path(path).expanduser().resolve()
    item = active.get(resolved)
    return item.dicom_dir if item else None


def active_series_uid(path: Path | None) -> str | None:
    """Identify the selected series even when a source directory contains several."""
    active = _ACTIVE_DICOM_SOURCES.get()
    item = active.get(path.resolve()) if active and path else None
    return item.series_uid if item else None


def validate_series_uid(value: object) -> SeriesUid:
    """Validate an optional ``series_uid`` selector (single UID or mapping by input name)."""
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("series_uid must be a non-empty string")
        return cleaned
    if isinstance(value, Mapping):
        raw = cast(Mapping[object, object], value)
        if not raw:
            raise ValueError("series_uid mapping must not be empty")
        parsed: dict[str, str] = {}
        for key, item in raw.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("series_uid mapping keys must be non-empty strings")
            if not isinstance(item, str) or not item.strip():
                raise ValueError(
                    f"series_uid for {key!r} must be a non-empty string"
                )
            normalized_key = key.strip()
            if normalized_key in parsed:
                raise ValueError(f"Duplicate series_uid key {normalized_key!r}")
            parsed[normalized_key] = item.strip()
        return parsed
    raise ValueError("series_uid must be a string or a mapping of input names to series UIDs")


def extract_series_uid(
    arguments: Mapping[str, JsonValue],
    explicit: SeriesUidInput = None,
    *,
    declared_params: Collection[str] | None = None,
) -> tuple[dict[str, JsonValue], SeriesUid]:
    """Remove MedMLX's ``series_uid`` selector from runner arguments and validate it once."""
    if declared_params is not None and "series_uid" in declared_params and explicit is None:
        return dict(arguments), None
    inline = arguments.get("series_uid")
    if explicit is not None and inline is not None:
        raise ValueError("Pass series_uid either as an option or inside arguments, not both")
    resolved = validate_series_uid(explicit if explicit is not None else inline)
    cleaned = {key: value for key, value in arguments.items() if key != "series_uid"}
    return cleaned, resolved


def _has_dicom_magic(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            header = stream.read(132)
    except OSError:
        return False
    return len(header) >= 132 and header[128:132] == b"DICM"


def _is_dicom_dir(folder: Path, *, explicit_uid: bool) -> bool:
    """Decide whether a directory should be converted as DICOM without catching JPEG frame dirs."""
    if explicit_uid:
        return True
    saw_regular = False
    all_raster = True
    probed = 0
    entries = 0
    try:
        with os.scandir(folder) as listing:
            for entry in listing:
                entries += 1
                if entries > outputs.MAX_DICOM_FILES:
                    return not all_raster
                if entry.name.startswith(".") or entry.is_dir(follow_symlinks=False):
                    continue
                try:
                    details = entry.stat(follow_symlinks=True)
                except OSError:
                    continue
                if not stat.S_ISREG(details.st_mode):
                    continue
                saw_regular = True
                suffix = Path(entry.name).suffix.lower()
                if suffix in _RASTER_SUFFIXES:
                    continue
                all_raster = False
                if probed < _MAGIC_PROBE_LIMIT:
                    probed += 1
                    if _has_dicom_magic(Path(entry.path)):
                        return True
    except OSError:
        return False
    if not saw_regular or all_raster:
        return False
    # Legacy DICOM files can omit the 128-byte DICM preamble; verify with GDCM.
    try:
        import SimpleITK as sitk
    except ImportError:
        return False
    return bool(sitk.ImageSeriesReader().GetGDCMSeriesIDs(str(folder)))


def _resolve_dir(raw: str | Path, root: Path) -> Path | None:
    text = os.fspath(raw)
    stripped = text.strip()
    if not stripped:
        return None
    candidate = Path(stripped).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    return resolved if resolved.is_dir() else None


def _count_image_inputs(arguments: Mapping[str, object]) -> int:
    count = 0
    for key in IMAGE_INPUT_KEYS:
        if key not in arguments:
            continue
        value = arguments[key]
        if isinstance(value, str | Path) and os.fspath(value).strip():
            count += 1
        elif key == "image_paths" and isinstance(value, Mapping):
            count += sum(
                1 for item in cast(Mapping[object, object], value).values()
                if isinstance(item, str | Path) and os.fspath(item).strip()
            )
        elif key == "image_paths" and isinstance(value, list | tuple):
            count += sum(
                1 for item in cast(list[object] | tuple[object, ...], value)
                if isinstance(item, str | Path) and os.fspath(item).strip()
            )
    return count


def _directory_slots(
    arguments: Mapping[str, object], root: Path,
) -> list[_DirectorySlot]:
    slots: list[_DirectorySlot] = []
    for key in sorted(IMAGE_INPUT_KEYS):
        if key not in arguments:
            continue
        value = arguments[key]
        if isinstance(value, str | Path):
            folder = _resolve_dir(value, root)
            if folder is not None:
                slots.append(_DirectorySlot(key, None, None, folder, (key,)))
        elif key == "image_paths" and isinstance(value, Mapping):
            for channel, item in cast(Mapping[object, object], value).items():
                if isinstance(channel, str) and isinstance(item, str | Path):
                    folder = _resolve_dir(item, root)
                    if folder is not None:
                        slots.append(_DirectorySlot(
                            key, channel, None, folder, (channel, f"{key}.{channel}"),
                        ))
        elif key == "image_paths" and isinstance(value, list | tuple):
            for idx, item in enumerate(cast(list[object] | tuple[object, ...], value)):
                if isinstance(item, str | Path):
                    folder = _resolve_dir(item, root)
                    if folder is not None:
                        slots.append(_DirectorySlot(
                            key, None, idx, folder, (f"{key}[{idx}]", str(idx)),
                        ))
    return slots


def _select_dicom_slots(
    arguments: Mapping[str, object], root: Path, series_uid: SeriesUid,
) -> list[tuple[_DirectorySlot, str | None]]:
    slots = _directory_slots(arguments, root)
    if series_uid is None:
        return [
            (slot, None)
            for slot in slots
            if _is_dicom_dir(slot.folder, explicit_uid=False)
        ]

    if isinstance(series_uid, str):
        detected = [slot for slot in slots if _is_dicom_dir(slot.folder, explicit_uid=False)]
        if not detected and len(slots) == 1:
            detected = slots
        if not detected:
            raise ValueError("series_uid applies only when an image input is a DICOM directory")
        if len(detected) > 1:
            raise ValueError(
                "Pass series_uid as a mapping keyed by input or channel name when multiple "
                "DICOM directories are given"
            )
        return [(detected[0], series_uid)]

    matched_by_index: dict[int, str] = {}
    for key, uid in series_uid.items():
        hits = [index for index, slot in enumerate(slots) if key in slot.uid_keys]
        if not hits:
            available = sorted({name for slot in slots for name in slot.uid_keys})
            hint = f"; available inputs: {', '.join(available)}" if available else ""
            raise ValueError(f"Unknown series_uid key {key!r}{hint}")
        if len(hits) > 1:
            raise ValueError(f"Ambiguous series_uid key {key!r}")
        slot_index = hits[0]
        if slot_index in matched_by_index:
            raise ValueError(f"Multiple series_uid keys refer to {slots[slot_index].param!r}")
        matched_by_index[slot_index] = uid

    selected: list[tuple[_DirectorySlot, str | None]] = []
    for index, slot in enumerate(slots):
        explicit = matched_by_index.get(index)
        if explicit is not None or _is_dicom_dir(slot.folder, explicit_uid=False):
            selected.append((slot, explicit))
    if not selected:
        raise ValueError("series_uid applies only when an image input is a DICOM directory")
    return selected


def _nifti_stem(folder: Path) -> str:
    """Derive a safe NIfTI filename stem from a DICOM folder name for default case IDs."""
    raw = folder.name
    if raw.lower().endswith(".nii.gz"):
        raw = raw[:-7]
    elif raw.lower().endswith(".nii"):
        raw = raw[:-4]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).lstrip(".")
    return cleaned or "dicom"


def _safe_role_filename(role: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", role).strip(".")
    return f"{cleaned or 'mask'}_seg.dcm"


def _replace_slot(
    arguments: dict[str, JsonValue], slot: _DirectorySlot, nifti_path: Path,
) -> None:
    replacement = str(nifti_path)
    if slot.channel is not None:
        mapping = cast(dict[str, JsonValue], arguments[slot.param])
        copied = dict(mapping)
        copied[slot.channel] = replacement
        arguments[slot.param] = copied
    elif slot.list_index is not None:
        items = list(cast(list[JsonValue], arguments[slot.param]))
        items[slot.list_index] = replacement
        arguments[slot.param] = items
    else:
        arguments[slot.param] = replacement


def _match_dicom_source(
    converted: list[_ConvertedInput],
    grid_of: str | None,
    *,
    total_image_inputs: int,
) -> _ConvertedInput | None:
    """Find the unambiguous converted DICOM source matching a mask artifact's grid."""
    if not converted:
        return None
    if grid_of:
        for item in converted:
            if grid_of in item.uid_keys:
                return item
        if grid_of == "image_paths" and total_image_inputs == len(converted) == 1:
            return converted[0]
        return None
    if len(converted) == 1 and total_image_inputs == 1:
        return converted[0]
    return None


def _resolve_model_metadata(
    model_id: str, result: Mapping[str, JsonValue], mask_artifact: Artifact | None,
) -> tuple[str, Mapping[int, str] | None, OutputNamesFrom]:
    """Prefer mask artifact labels and workflow-reported underlying model ID."""
    effective_model_id = model_id
    details = result.get("details")
    if isinstance(details, dict):
        reported = details.get("model_id")
        if isinstance(reported, str) and reported.strip():
            effective_model_id = reported.strip()

    if mask_artifact is not None:
        assigned = mask_artifact.get("labels")
        if assigned:
            return (
                effective_model_id,
                {row["value"]: row["name"] for row in assigned},
                "outputs",
            )

    for candidate in (effective_model_id, model_id):
        if not candidate:
            continue
        try:
            declared = registry.get_model(candidate).label_names()
        except LookupError:
            continue
        if declared:
            return effective_model_id, declared, "declaration"
    return effective_model_id, None, None


def _is_segmentation_model(model_id: str) -> bool:
    if not model_id:
        return False
    try:
        return registry.get_model(model_id).task == "segmentation"
    except LookupError:
        return False


def _is_3d_nifti(path: Path) -> bool:
    """Return True when ``path`` is a readable 3D NIfTI volume (excluding 2D/4D+ masks)."""
    try:
        import nibabel as nib

        image = nib.load(path)
    except Exception:
        return False
    return isinstance(image, nib.Nifti1Image) and len(image.shape) == 3


def _matches_nifti_grid(mask_file: Path, source_nifti: Path) -> bool:
    """Return True when two 3D NIfTI volumes share shape and physical affine."""
    try:
        import nibabel as nib
        import numpy as np

        mask_img = nib.load(mask_file)
        src_img = nib.load(source_nifti)
    except Exception:
        return False
    if not isinstance(mask_img, nib.Nifti1Image) or not isinstance(src_img, nib.Nifti1Image):
        return False
    if len(mask_img.shape) != 3 or mask_img.shape != src_img.shape:
        return False
    if mask_img.affine is None or src_img.affine is None:
        return False
    return bool(np.allclose(mask_img.affine, src_img.affine, atol=1e-3, rtol=1e-5))


def _scratch_parent() -> Path | None:
    """Place worker scratch inside MEDMLX_WORKER_CONTROL_DIR so forced kills leave nothing."""
    control = os.environ.get("MEDMLX_WORKER_CONTROL_DIR")
    if not control:
        return None
    candidate = Path(control)
    return candidate if candidate.is_dir() else None


def _export_run_segs(
    result: dict[str, JsonValue],
    converted: list[_ConvertedInput],
    *,
    model_id: str,
    overwrite: bool,
    total_image_inputs: int,
) -> dict[str, JsonValue]:
    """Export ``seg.dcm`` transactionally beside each 3D NIfTI mask from a DICOM input."""
    try:
        paths, artifacts = validate_outputs(cast(Mapping[str, object], result))
    except ValueError:
        return result

    candidates: list[tuple[str, str, Artifact | None]] = [
        (role, paths[role], entry)
        for role, entry in artifacts.items()
        if entry["kind"] in outputs.MASK_KINDS
    ]
    if (
        not candidates
        and "mask" in paths
        and "mask" not in artifacts
        and _is_segmentation_model(model_id)
    ):
        candidates.append(("mask", paths["mask"], None))

    nifti_masks: list[tuple[str, str, Path, Path, Artifact | None]] = []
    for role, raw_path, entry in candidates:
        raw_obj = Path(raw_path).expanduser()
        if raw_obj.is_symlink():
            continue
        mask_parent = raw_obj.parent.resolve()
        mask_file = mask_parent / raw_obj.name
        if (
            mask_file.name.lower().endswith(_NIFTI_SUFFIXES)
            and mask_file.is_file()
            and _is_3d_nifti(mask_file)
        ):
            nifti_masks.append((role, raw_path, mask_parent, mask_file, entry))

    if not nifti_masks:
        return result

    updated_outputs = dict(paths)
    updated_artifacts: dict[str, Artifact] = dict(artifacts)
    skipped_reasons: dict[str, str] = {}
    stale_targets: list[Path] = []
    staged_exports: list[tuple[Path, Path, str, str, Artifact]] = []
    used_targets: set[Path] = set()

    with measure_stage("writing"):
        # Stage every SEG before publishing any target so a later failure leaves no partial SEGs.
        staging_dirs: list[TemporaryDirectory[str]] = []
        staging_by_parent: dict[Path, Path] = {}
        try:
            for role, raw_path, mask_parent, mask_file, entry in nifti_masks:
                source = _match_dicom_source(
                    converted,
                    entry.get("grid_of") if entry is not None else None,
                    total_image_inputs=total_image_inputs,
                )
                if source is None:
                    continue
                if role == "mask" or len(nifti_masks) == 1:
                    seg_name = "seg.dcm"
                    seg_role = "dicom_seg"
                else:
                    seg_name = _safe_role_filename(role)
                    seg_role = f"{role}_dicom_seg"
                if seg_role in updated_outputs:
                    continue

                seg_target = mask_parent / seg_name
                if seg_target in used_targets:
                    continue
                if (
                    entry is not None
                    and entry.get("grid_of") is None
                    and not _matches_nifti_grid(mask_file, source.nifti_path)
                ):
                    skipped_reasons[seg_role] = f"{role} is not on the source DICOM image grid"
                    if overwrite and seg_target.exists() and not seg_target.is_symlink():
                        stale_targets.append(seg_target)
                    continue
                if seg_target.is_symlink():
                    raise FileExistsError(seg_target)
                if not overwrite and seg_target.exists():
                    raise FileExistsError(seg_target)

                returned_path = (
                    seg_target.as_posix()
                    if Path(raw_path).is_absolute()
                    else (Path(raw_path).parent / seg_name).as_posix()
                )
                effective_model_id, labels, names_from = _resolve_model_metadata(
                    model_id, result, entry,
                )
                artifact_kind = entry["kind"] if entry is not None else None

                if mask_parent not in staging_by_parent:
                    temp = TemporaryDirectory(prefix=".medmlx-seg-batch-", dir=mask_parent)
                    staging_dirs.append(temp)
                    staging_by_parent[mask_parent] = Path(temp.name)
                staged_target = staging_by_parent[mask_parent] / seg_name

                try:
                    exported = dicom_seg.export_dicom_seg(
                        mask_file,
                        source.dicom_dir,
                        staged_target,
                        series_uid=source.series_uid,
                        labels=labels,
                        names_from=names_from,
                        artifact_kind=artifact_kind,
                        algorithm_name=effective_model_id or None,
                    )
                except dicom_seg.EmptyMaskError as error:
                    skipped_reasons[seg_role] = str(error)
                    if overwrite and seg_target.exists() and not seg_target.is_symlink():
                        stale_targets.append(seg_target)
                    continue

                seg_labels: list[OutputLabel] = [
                    {"value": seg["segment_number"], "name": seg["name"]}
                    for seg in exported["segments"]
                ]
                grid_of = (entry.get("grid_of") if entry is not None else None) or source.param
                seg_artifact = artifact(
                    kind="dicom_seg",
                    coordinate_space="patient",
                    labels=seg_labels,
                    grid_of=grid_of,
                )
                used_targets.add(seg_target)
                staged_exports.append(
                    (staged_target, seg_target, seg_role, returned_path, seg_artifact),
                )

            if overwrite and staged_exports:
                publish(
                    {target: partial(os.replace, staged) for staged, target, *_ in staged_exports},
                    remove=stale_targets,
                )
            elif overwrite:
                for stale in stale_targets:
                    if not stale.is_symlink():
                        stale.unlink(missing_ok=True)
            else:
                publish_new_files({target: staged for staged, target, *_ in staged_exports})
            for _, _, seg_role, returned_path, seg_artifact in staged_exports:
                updated_outputs[seg_role] = returned_path
                updated_artifacts[seg_role] = seg_artifact
        except OSError as error:
            roles = ", ".join(role for role, *_ in nifti_masks)
            if error.strerror:
                error.strerror += f" (DICOM SEG export failed; provider masks retained: {roles})"
            raise
        finally:
            for temp in staging_dirs:
                temp.cleanup()

    if not staged_exports and not skipped_reasons:
        return result

    updated = dict(result)
    if staged_exports:
        updated["outputs"] = cast(JsonValue, updated_outputs)
        updated["artifacts"] = cast(JsonValue, updated_artifacts)
    if skipped_reasons:
        raw_details = updated.get("details")
        note: JsonValue = (
            next(iter(skipped_reasons.values()))
            if len(skipped_reasons) == 1
            else cast(JsonValue, skipped_reasons)
        )
        if raw_details is None:
            updated["details"] = {"dicom_seg_skipped": note}
        elif isinstance(raw_details, dict):
            updated["details"] = {**raw_details, "dicom_seg_skipped": note}
    return updated


def _dicom_provider(
    model_id: str, arguments: Mapping[str, JsonValue], preparation: Mapping[str, JsonValue] | None,
) -> registry.ModelSpec | None:
    """Resolve the effective segmenter without passing preparation options to the case."""
    if model_id == "measure":
        if arguments.get("mask_path") is not None:
            return None
        from medmlx.workflows.measure_presets import measurement_model

        target = measurement_model(arguments, preparation or {})
        if target is None:
            return None
        model_id = target
    try:
        return registry.get_model(model_id)
    except LookupError:
        return None


def checkpoint_requirements(
    model_id: str, preparation: dict[str, JsonValue], cases: list[dict[str, JsonValue]],
) -> dict[str, str]:
    """Bind directory inputs to the declarations used for mode and shared-grid checks."""
    declarations: dict[str, str] = {}
    root = Path.cwd()
    for case in cases:
        if not _directory_slots(case, root):
            continue
        spec = _dicom_provider(model_id, case, preparation)
        if spec and spec.input_requirements and spec.id not in declarations:
            options = json.loads(spec.input_requirements)
            if spec.id == "mlx-segment-ctmr" or any(
                option.get("arguments") or option.get("same_grid") for option in options
            ):
                declarations[spec.id] = spec.input_requirements
    return declarations


def _apply_dicom_mode(
    spec: registry.ModelSpec, modality: str | None, arguments: dict[str, JsonValue],
    *, nested: bool,
) -> None:
    if spec.input_requirements is None:
        return
    options = json.loads(spec.input_requirements)
    if nested:
        extra = arguments.get("model_arguments") or {}
        if isinstance(extra, dict):
            resolved = inputs.dicom_mode(
                options, modality, {**arguments, **extra}, model_id=spec.id,
            )
            if resolved:
                arguments["model_arguments"] = {**extra, **resolved}
    else:
        arguments.update(inputs.dicom_mode(options, modality, arguments, model_id=spec.id))


def run_with_dicom(
    runner: Callable[..., object],
    arguments: Mapping[str, JsonValue],
    *,
    model_id: str,
    series_uid: SeriesUid = None,
    preparation: Mapping[str, JsonValue] | None = None,
) -> object:
    """Convert any DICOM directory image inputs, invoke ``runner``, and export DICOM SEG."""
    root = Path.cwd()
    selected = _select_dicom_slots(arguments, root, series_uid)
    if not selected:
        return runner(**arguments)

    spec = _dicom_provider(model_id, arguments, preparation)
    if spec and spec.input_requirements and "image_paths" in arguments:
        options = json.loads(spec.input_requirements)
        if inputs.check_channels(options, arguments["image_paths"]):
            # NIfTI conversion loses the DICOM frame of reference. Check the
            # selected acquisitions together while their headers are available.
            checks, reasons = check_dicom_inputs(
                arguments, root, series_uid=series_uid, same_grid=True,
            )
            reasons.extend(c["reason"] for c in checks if c["reason"])
            if reasons:
                raise ValueError("; ".join(reasons))

    total_image_inputs = _count_image_inputs(arguments)
    call_arguments = dict(arguments)
    converted: list[_ConvertedInput] = []
    source_map: dict[Path, _ConvertedInput] = {}

    with TemporaryDirectory(prefix="medmlx-dicom-in-", dir=_scratch_parent()) as scratch:
        scratch_root = Path(scratch)
        with measure_stage("preprocessing"):
            for idx, (slot, slot_uid) in enumerate(selected):
                slot_dir = scratch_root / f"in-{idx}"
                slot_dir.mkdir()
                nifti_path = slot_dir / f"{_nifti_stem(slot.folder)}.nii.gz"
                info = outputs.convert_dicom(slot.folder, nifti_path, series_uid=slot_uid)
                _replace_slot(call_arguments, slot, nifti_path)
                converted_input = _ConvertedInput(
                    param=slot.param,
                    channel=slot.channel,
                    list_index=slot.list_index,
                    uid_keys=slot.uid_keys,
                    dicom_dir=slot.folder,
                    nifti_path=nifti_path.resolve(),
                    series_uid=info["series_uid"],
                )
                converted.append(converted_input)
                source_map[converted_input.nifti_path] = converted_input
                if slot.param == "image_path" and spec:
                    _apply_dicom_mode(
                        spec, info["modality"], call_arguments, nested=model_id == "measure",
                    )

        token = _ACTIVE_DICOM_SOURCES.set(source_map)
        try:
            raw_result = runner(**call_arguments)
        finally:
            _ACTIVE_DICOM_SOURCES.reset(token)

        if not isinstance(raw_result, dict):
            return raw_result
        return _export_run_segs(
            cast(dict[str, JsonValue], raw_result),
            converted,
            model_id=model_id,
            overwrite=call_arguments.get("overwrite") is True,
            total_image_inputs=total_image_inputs,
        )


def _lps_grid_to_ras(grid: ImageGrid) -> ImageGrid:
    """Convert a DICOM LPS grid into NIfTI RAS coordinates for cross-format comparison."""
    affine = [list(row) for row in grid["affine_mm"]]
    affine[0] = [-val for val in affine[0]]
    affine[1] = [-val for val in affine[1]]
    converted: ImageGrid = {"shape": list(grid["shape"]), "affine_mm": affine}
    if "frame_uid" in grid:
        converted["frame_uid"] = grid["frame_uid"]
    return converted


def check_dicom_inputs(
    arguments: Mapping[str, object],
    root: Path,
    *,
    series_uid: SeriesUid,
    same_grid: bool = False,
    model_id: str = "",
    supplied: Mapping[str, object] | None = None,
) -> tuple[list[ImageCheck], list[str]]:
    """Inspect DICOM directory image inputs header-only for ``check_run``."""
    selected = _select_dicom_slots(arguments, root, series_uid)
    if not selected:
        return [], []

    checks: list[ImageCheck] = []
    reasons: list[str] = []
    channel_grids: dict[str, ImageGrid] = {}

    for slot, slot_uid in selected:
        try:
            uid, files, info, ordered = outputs.select_dicom_series(slot.folder, slot_uid)
        except (ValueError, OSError, ImportError) as error:
            checks.append({
                "parameter": slot.param,
                "path": slot.folder.as_posix(),
                "shape": None,
                "valid": False,
                "reason": str(error),
            })
            continue

        shape: list[int] | None = None
        spacing: list[float] | None = None
        grid_error: str | None = None
        try:
            from medmlx.dicom_inputs import inspect_series

            row = inspect_series(info, files, ordered.index(uid) + 1)
            if slot.param == "image_path" and model_id:
                spec = registry.get_model(model_id)
                if spec.input_requirements:
                    inputs.dicom_mode(
                        json.loads(spec.input_requirements), info["modality"], supplied or {},
                        model_id=spec.id,
                    )
            grid_error = row.get("grid_error")
            grid = row.get("grid")
            if grid is not None:
                shape = list(grid["shape"])
                affine = grid["affine_mm"]
                norms = [
                    math.sqrt(sum(affine[r][axis] ** 2 for r in range(3)))
                    for axis in range(3)
                ]
                if all(math.isfinite(val) and val > 0 for val in norms):
                    spacing = norms
                if slot.channel is not None:
                    channel_grids[slot.channel] = _lps_grid_to_ras(grid)
                elif slot.list_index is not None:
                    channel_grids[f"[{slot.list_index}]"] = _lps_grid_to_ras(grid)
        except (ValueError, OSError, ImportError) as error:
            checks.append({
                "parameter": slot.param,
                "path": slot.folder.as_posix(),
                "shape": None,
                "valid": False,
                "reason": str(error),
            })
            continue

        if grid_error is not None:
            checks.append({
                "parameter": slot.param,
                "path": slot.folder.as_posix(),
                "shape": None,
                "valid": False,
                "reason": grid_error,
            })
            continue

        entry: ImageCheck = {
            "parameter": slot.param,
            "path": slot.folder.as_posix(),
            "shape": shape,
            "valid": True,
            "reason": None,
        }
        if spacing is not None:
            entry["spacing_mm"] = spacing
        checks.append(entry)

    if same_grid and "image_paths" in arguments:
        raw_paths = arguments["image_paths"]
        combined_grids: dict[str, ImageGrid] = dict(channel_grids)
        expected_count = 0
        if isinstance(raw_paths, Mapping):
            from medmlx.grids import nifti_grid

            items = cast(Mapping[object, object], raw_paths)
            expected_count = len(items)
            for key, raw in items.items():
                if (
                    not isinstance(key, str)
                    or key in combined_grids
                    or not isinstance(raw, str | Path)
                ):
                    continue
                candidate = Path(raw).expanduser()
                path = (
                    candidate.resolve()
                    if candidate.is_absolute()
                    else (root / candidate).resolve()
                )
                if path.is_file():
                    try:
                        combined_grids[key] = nifti_grid(path)
                    except (ImportError, ValueError, OSError) as error:
                        reasons.append(str(error))
        elif isinstance(raw_paths, list | tuple):
            from medmlx.grids import nifti_grid

            seq = cast(list[object] | tuple[object, ...], raw_paths)
            expected_count = len(seq)
            for idx, raw in enumerate(seq):
                key = f"[{idx}]"
                if key in combined_grids or not isinstance(raw, str | Path):
                    continue
                candidate = Path(raw).expanduser()
                path = (
                    candidate.resolve()
                    if candidate.is_absolute()
                    else (root / candidate).resolve()
                )
                if path.is_file():
                    try:
                        combined_grids[key] = nifti_grid(path)
                    except (ImportError, ValueError, OSError) as error:
                        reasons.append(str(error))

        if expected_count > 1 and len(combined_grids) == expected_count:
            from medmlx.grids import require_same

            try:
                require_same(combined_grids)
            except ValueError as error:
                reasons.append(str(error))

    return checks, reasons
