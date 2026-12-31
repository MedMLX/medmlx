"""Transparent DICOM series conversion and automatic DICOM SEG export for model runs."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import stat
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import TracebackType
from typing import TYPE_CHECKING, Self, cast

from medmlx_core.declarations import InputOption
from medmlx_core.files import publish, publish_new_files
from medmlx_core.outputs import Artifact, OutputLabel, artifact, validate_outputs
from medmlx_core.timing import measure_stage

from medmlx import dicom_seg, inputs, outputs, provenance, registry
from medmlx._worker_memory import run_provider
from medmlx.payloads import (
    ConvertedSeries,
    DicomSeries,
    ImageCheck,
    ImageGrid,
    JsonValue,
    OutputNamesFrom,
)
from medmlx.pet import PetUnits, require_suv

if TYPE_CHECKING:
    import nibabel

type SeriesUid = str | dict[str, str] | None
type SeriesUidInput = str | Mapping[str, str] | None
type _FileStamp = tuple[str, int, int, int, int, int]
type _FolderStamp = tuple[tuple[int, int], tuple[_FileStamp, ...]]
type _ConversionKey = tuple[Path, str | None, _FolderStamp, PetUnits]

IMAGE_INPUT_KEYS = frozenset({
    "image_path",
    "image_paths",
    "input_path",
    "moving_path",
    "fixed_path",
    "baseline_path",
    "followup_path",
})
# Workflows whose DICOM inputs must suit the segmentation model they run.
TIME_POINTS = ("baseline_path", "followup_path")
SEGMENTING_WORKFLOWS = frozenset({"measure", "compare-scans"})
# Directory entries sampled when deciding whether a folder holds DICOM or raster frames.
_SNIFF_ENTRIES = 4096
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
    uid_keys: tuple[str, ...]
    dicom_dir: Path
    nifti_path: Path
    series_uid: str


@dataclass(frozen=True, slots=True)
class _CachedConversion:
    directory: Path
    nifti_path: Path
    info: ConvertedSeries


def _folder_stamp(folder: Path) -> _FolderStamp:
    """Fingerprint a DICOM folder and every file conversion may read, hidden ones included."""
    folder_stat = folder.stat()
    files: list[_FileStamp] = []
    with os.scandir(folder) as listing:
        for entry in listing:
            if entry.is_dir(follow_symlinks=False):
                continue
            details = entry.stat(follow_symlinks=True)
            files.append((
                entry.name,
                details.st_mode,
                details.st_ino,
                details.st_size,
                details.st_mtime_ns,
                details.st_ctime_ns,
            ))
    files.sort()
    return (folder_stat.st_dev, folder_stat.st_ino), tuple(files)


class DicomConversions:
    """Session-lifetime cache of converted DICOM series with stable NIfTI paths.

    Reusing the same path and file identity lets resident models keep encoded
    inputs and KV prefixes across steps on an unchanged DICOM folder.
    """

    def __init__(self) -> None:
        self._scratch: TemporaryDirectory[str] | None = None
        self._entries: dict[_ConversionKey, _CachedConversion] = {}
        self._next_id = 0
        self._closed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        del exc_type, exc_val, exc_tb
        self.close()

    def _root(self) -> Path:
        if self._closed:
            raise RuntimeError("DicomConversions is closed")
        if self._scratch is None:
            self._scratch = TemporaryDirectory(
                prefix="medmlx-dicom-in-", dir=_scratch_parent(),
            )
        return Path(self._scratch.name)

    def _evict_unused(self, keep: set[_ConversionKey]) -> None:
        stale = [key for key in self._entries if key not in keep]
        for key in stale:
            entry = self._entries.pop(key)
            if entry.directory.exists():
                shutil.rmtree(entry.directory)

    def convert_step(
        self, requests: Sequence[tuple[_DirectorySlot, str | None]],
        rows: Mapping[_DirectorySlot, DicomSeries],
    ) -> list[tuple[Path, ConvertedSeries]]:
        """Reuse unchanged series, checking the chosen headers again on each cache miss."""
        planned: dict[_DirectorySlot, _ConversionKey] = {}
        for slot, uid in requests:
            units: PetUnits = "source"
            if slot in rows:
                uid = rows[slot]["series_uid"]
                # Without a declared SUV input the model takes PET in any units.
                if (rows[slot]["image_input"] or {}).get("units") == "SUV":
                    units = "suv"
            planned[slot] = (slot.folder, uid, _folder_stamp(slot.folder), units)
        self._evict_unused(set(planned.values()))
        results: list[tuple[Path, ConvertedSeries]] = []
        for slot, key in planned.items():
            cached = self._entries.get(key)
            if cached is None:
                cached = self._convert_and_store(key, rows.get(slot))
            results.append((cached.nifti_path, cached.info))
        return results

    def _convert_and_store(
        self, key: _ConversionKey, expected: DicomSeries | None,
    ) -> _CachedConversion:
        folder, series_uid, stamp, units = key
        slot_dir = self._root() / f"in-{self._next_id}"
        self._next_id += 1
        slot_dir.mkdir()
        succeeded = False
        try:
            nifti_path = slot_dir / f"{_nifti_stem(folder)}.nii.gz"
            info = outputs.convert_dicom(
                folder, nifti_path, series_uid=series_uid, expected_series=expected,
                pet_units=units,
            )
            if _folder_stamp(folder) != stamp:
                raise ValueError(f"DICOM folder changed during conversion; run it again: {folder}")
            entry = _CachedConversion(
                directory=slot_dir,
                nifti_path=nifti_path.resolve(),
                info=info,
            )
            self._entries[key] = entry
            succeeded = True
            return entry
        finally:
            if not succeeded and slot_dir.exists():
                shutil.rmtree(slot_dir)

    def close(self) -> None:
        """Remove all cached conversions and the session scratch directory."""
        self._closed = True
        self._entries.clear()
        scratch = self._scratch
        self._scratch = None
        if scratch is not None:
            scratch.cleanup()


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
                if entries > _SNIFF_ENTRIES:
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
    candidate = Path(os.fspath(raw).strip()).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    return resolved if resolved.is_dir() else None


def _image_inputs(
    arguments: Mapping[str, object],
) -> Iterator[tuple[str, str | None, int | None, str | Path]]:
    """Yield ``(parameter, channel, list index, value)`` for every supplied image."""
    for key in sorted(IMAGE_INPUT_KEYS & arguments.keys()):
        value = arguments[key]
        entries: list[tuple[str | None, int | None, object]] = [(None, None, value)]
        if key == "image_paths" and isinstance(value, Mapping):
            channels = cast(Mapping[object, object], value)
            entries = [
                (channel, None, item) for channel, item in channels.items()
                if isinstance(channel, str)
            ]
        elif key == "image_paths" and isinstance(value, list | tuple):
            items = cast(Sequence[object], value)
            entries = [(None, index, item) for index, item in enumerate(items)]
        for channel, index, item in entries:
            if isinstance(item, str | Path) and os.fspath(item).strip():
                yield key, channel, index, item


def _directory_slots(
    arguments: Mapping[str, object], root: Path,
) -> list[_DirectorySlot]:
    slots: list[_DirectorySlot] = []
    for key, channel, index, value in _image_inputs(arguments):
        folder = _resolve_dir(value, root)
        if folder is None:
            continue
        uid_keys: tuple[str, ...] = (key,)
        if channel is not None:
            uid_keys = (channel, f"{key}.{channel}")
        elif index is not None:
            uid_keys = (f"{key}[{index}]", str(index))
        slots.append(_DirectorySlot(key, channel, index, folder, uid_keys))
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
    for item in converted:
        if grid_of in item.uid_keys:
            return item
    if grid_of in (None, "", "image_paths") and total_image_inputs == len(converted) == 1:
        return converted[0]
    return None


def _resolve_model_metadata(
    model_id: str, result: Mapping[str, JsonValue], mask_artifact: Artifact | None,
) -> tuple[str | None, Mapping[int, str] | None, OutputNamesFrom]:
    """Prefer the output artifact's labels and identify the segmenter that produced it."""
    producer = provenance.segmentation_producer(model_id, result.get("details"))

    if mask_artifact is not None:
        assigned = outputs.artifact_names(mask_artifact)
        if assigned is not None:
            return producer, assigned, "outputs"

    for candidate in (producer, model_id):
        if not candidate:
            continue
        try:
            declared = registry.get_model(candidate).label_names()
        except LookupError:
            continue
        if declared:
            return producer, declared, "declaration"
    return producer, None, None


def _is_segmentation_model(model_id: str) -> bool:
    if not model_id:
        return False
    try:
        return registry.get_model(model_id).task == "segmentation"
    except LookupError:
        return False


def _load_nifti(path: Path) -> nibabel.Nifti1Image | None:
    """Return the NIfTI-1 image at ``path`` (any dimensionality), or None for another format.

    Raises:
        ValueError: The file is not a recognized NIfTI or is truncated or corrupt.
    """
    import nibabel as nib
    from nibabel.filebasedimages import ImageFileError

    try:
        with outputs.readable_nifti(f"{path.name} is unreadable"):
            image = nib.load(path)
    except ImageFileError as error:
        raise ValueError(f"{path.name} is not a NIfTI image") from error
    return image if isinstance(image, nib.Nifti1Image) else None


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
    except ValueError as error:
        return _with_skip_note(result, f"result outputs are invalid: {error}")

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
    unusable_reasons: dict[str, str] = {}
    for role, raw_path, entry in candidates:
        raw_obj = Path(raw_path).expanduser()
        if raw_obj.is_symlink():
            continue
        mask_parent = raw_obj.parent.resolve()
        mask_file = mask_parent / raw_obj.name
        if not (mask_file.name.lower().endswith(_NIFTI_SUFFIXES) and mask_file.is_file()):
            continue
        try:
            image = _load_nifti(mask_file)
        except ValueError as error:
            unusable_reasons[role] = str(error)
            continue
        if image is None:
            continue
        if len(image.shape) != 3:
            unusable_reasons[role] = (
                f"{role} is a {len(image.shape)}D NIfTI; DICOM SEG export needs a 3D mask"
            )
            continue
        nifti_masks.append((role, raw_path, mask_parent, mask_file, entry))

    if not nifti_masks:
        if unusable_reasons:
            return _with_skip_note(result, unusable_reasons)
        return result

    updated_outputs = dict(paths)
    updated_artifacts: dict[str, Artifact] = dict(artifacts)
    skipped_reasons: dict[str, str] = dict(unusable_reasons)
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
                if seg_target.is_symlink():
                    raise FileExistsError(seg_target)
                if not overwrite and seg_target.exists():
                    raise FileExistsError(seg_target)

                returned_path = (
                    seg_target.as_posix()
                    if Path(raw_path).is_absolute()
                    else (Path(raw_path).parent / seg_name).as_posix()
                )
                producer, labels, names_from = _resolve_model_metadata(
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
                        algorithm_name=producer,
                    )
                except ValueError as error:
                    # EmptyMaskError and source-series or grid mismatches: the model run has
                    # finished, so record why no SEG was written instead of losing the result.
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
        return _with_skip_note(updated, skipped_reasons)
    return updated


def _with_skip_note(
    result: dict[str, JsonValue], reasons: str | Mapping[str, str],
) -> dict[str, JsonValue]:
    """Return ``result`` with ``details["dicom_seg_skipped"]`` recording why no SEG was written."""
    note: JsonValue = (
        reasons
        if isinstance(reasons, str)
        else next(iter(reasons.values())) if len(reasons) == 1 else dict(reasons)
    )
    updated = dict(result)
    raw_details = updated.get("details")
    if raw_details is None:
        updated["details"] = {"dicom_seg_skipped": note}
    elif isinstance(raw_details, dict):
        updated["details"] = {**raw_details, "dicom_seg_skipped": note}
    return updated


def _dicom_provider(
    model_id: str, arguments: Mapping[str, JsonValue], preparation: Mapping[str, JsonValue] | None,
) -> registry.ModelSpec | None:
    """Resolve the effective segmenter without passing preparation options to the case."""
    if model_id in SEGMENTING_WORKFLOWS:
        if any(arguments.get(key) is not None for key in ("mask_path", "baseline_mask_path")):
            return None
        from medmlx.workflows.measure_presets import measurement_model

        target = measurement_model(arguments, preparation or {})
        if target is None:
            return None
        model_id = target
    return registry.get_model(model_id) if model_id else None


def check_suv_files(
    spec: registry.ModelSpec, arguments: Mapping[str, object], root: Path, *,
    header_only: bool = False,
) -> list[str]:
    """Reject a supplied PET NIfTI that is not SUV when the model declares SUV input.

    A comparison of two scans gives each of them to the model as its ``image_path``.

    Returns:
        The names of images that ``header_only`` left unjudged.

    Raises:
        ValueError: The file is unreadable or its values cannot be SUV.
    """
    if not spec.input_requirements:
        return []
    options = cast(list[InputOption], json.loads(spec.input_requirements))
    points = [key for key in TIME_POINTS if arguments.get(key) is not None]
    images = {
        point: value for point in points
        for value in inputs.suv_images(
            options, {**arguments, "image_path": arguments[point]},
        ).values()
    } if points else inputs.suv_images(options, arguments)
    unjudged: list[str] = []
    for name, value in images.items():
        if not isinstance(value, str | Path):
            continue
        path = root / Path(os.fspath(value).strip()).expanduser()
        if not path.name.lower().endswith(_NIFTI_SUFFIXES) or not path.is_file():
            continue
        if (image := _load_nifti(path)) is None:
            continue
        with outputs.readable_nifti(f"{name} is unreadable"):
            try:
                if not require_suv(image, header_only=header_only):
                    unjudged.append(name)
            except ValueError as error:
                raise ValueError(f"{name} requires PET in SUV: {error}") from error
    return unjudged


def checkpoint_requirements(
    model_id: str, preparation: dict[str, JsonValue], cases: list[dict[str, JsonValue]],
) -> dict[str, str]:
    """Bind directory inputs to the acquisitions and modes enforced on replay."""
    declarations: dict[str, str] = {}
    root = Path.cwd()
    for case in cases:
        if not _directory_slots(case, root):
            continue
        spec = _dicom_provider(model_id, case, preparation)
        if spec and spec.input_requirements and spec.id not in declarations:
            declarations[spec.id] = spec.input_requirements
    return declarations


def require_one_patient(sources: Sequence[tuple[Path, str | None]]) -> None:
    """Refuse to compare DICOM files whose nonempty PatientIDs differ."""
    from pydicom.filereader import dcmread

    patient_ids: set[str] = set()
    for folder, uid in sources:
        _, files, _, _ = outputs.select_dicom_series(folder, uid)
        for name in files:
            header = dcmread(name, specific_tags=["PatientID"], stop_before_pixels=True)
            patient_ids.add(str(header.get("PatientID") or "").strip())
    if len(patient_ids - {""}) > 1:
        raise ValueError(
            "The baseline and follow-up scans have different DICOM PatientIDs. If they show the "
            "same patient, convert each one with convert-dicom and compare the NIfTI files"
        )


def _model_settings(
    model_id: str, arguments: Mapping[str, JsonValue], preparation: Mapping[str, JsonValue] | None,
) -> dict[str, JsonValue]:
    """Return the run's arguments with those that a workflow passes on to its model."""
    supplied = {**(preparation or {}), **arguments}
    if model_id in SEGMENTING_WORKFLOWS:
        for key in ("preparation_arguments", "model_arguments"):
            extra = supplied.get(key)
            if isinstance(extra, dict):
                supplied.update(extra)
    return supplied


def _validate_acquisitions(
    model_id: str, arguments: Mapping[str, JsonValue], preparation: Mapping[str, JsonValue] | None,
    selected: list[tuple[_DirectorySlot, str | None]],
) -> tuple[dict[_DirectorySlot, DicomSeries], dict[str, JsonValue]]:
    """Check the whole request before conversion and retain the exact headers for decoding."""
    if model_id == "compare-scans":
        require_one_patient([(slot.folder, uid) for slot, uid in selected])
    spec = _dicom_provider(model_id, arguments, preparation) if selected else None
    if spec is None or not spec.input_requirements:
        return {}, {}
    if model_id == "compare-scans":
        return _validate_time_points(arguments, selected)
    supplied = _model_settings(model_id, arguments, preparation)
    checks, reasons, rows, mode = _inspect_inputs(
        arguments, Path.cwd(), selected, spec=spec, supplied=supplied,
    )
    reasons.extend(c["reason"] for c in checks if c["reason"])
    if reasons:
        raise ValueError("; ".join(reasons))
    return rows, mode


def _validate_time_points(
    arguments: Mapping[str, JsonValue], selected: list[tuple[_DirectorySlot, str | None]],
) -> tuple[dict[_DirectorySlot, DicomSeries], dict[str, JsonValue]]:
    """Check each DICOM time point as the single scan that the segmentation model receives."""
    rows: dict[_DirectorySlot, DicomSeries] = {}
    modes: list[dict[str, JsonValue]] = []
    options = {key: value for key, value in arguments.items() if key not in IMAGE_INPUT_KEYS}
    for slot, uid in selected:
        scan = replace(slot, param="image_path", uid_keys=("image_path",))
        try:
            found, mode = _validate_acquisitions(
                "measure", {**options, "image_path": str(slot.folder)}, None, [(scan, uid)],
            )
        except ValueError as error:
            raise ValueError(f"{slot.param}: {error}") from error
        if scan in found:
            rows[slot] = found[scan]
        modes.append(mode)
    if any(mode != modes[0] for mode in modes):
        raise ValueError("The scans need different model settings. Compare scans of one type")
    return rows, modes[0]


def validate_case_acquisitions(
    model_id: str, case: Mapping[str, JsonValue], preparation: Mapping[str, JsonValue],
    *, series_uid: SeriesUid,
) -> None:
    """Reject a known acquisition mismatch before loading a batch or reusing a receipt."""
    selected = _select_dicom_slots(case, Path.cwd(), series_uid)
    if selected:
        _validate_acquisitions(model_id, case, preparation, selected)


def run_with_dicom(
    runner: Callable[..., object],
    arguments: Mapping[str, JsonValue],
    *,
    model_id: str,
    series_uid: SeriesUid = None,
    conversions: DicomConversions | None = None,
    preparation: Mapping[str, JsonValue] | None = None,
) -> object:
    """Convert any DICOM directory image inputs, invoke ``runner``, and export DICOM SEG."""
    root = Path.cwd()
    selected = _select_dicom_slots(arguments, root, series_uid)
    rows, mode = _validate_acquisitions(model_id, arguments, preparation, selected)
    if (spec := _dicom_provider(model_id, arguments, preparation)) is not None:
        check_suv_files(spec, _model_settings(model_id, arguments, preparation), root)
    if not selected:
        return run_provider(model_id, runner, arguments)

    total_image_inputs = sum(1 for _ in _image_inputs(arguments))
    call_arguments = dict(arguments)
    if mode and model_id in SEGMENTING_WORKFLOWS:
        extra = arguments.get("model_arguments") or {}
        if not isinstance(extra, dict):
            raise ValueError("model_arguments must be a mapping")
        call_arguments["model_arguments"] = {**extra, **mode}
    else:
        call_arguments.update(mode)
    source_map: dict[Path, _ConvertedInput] = {}

    # A one-shot run owns its conversions and removes them on return.
    with DicomConversions() if conversions is None else nullcontext(conversions) as cache:
        with measure_stage("preprocessing"):
            step_results = cache.convert_step(selected, rows)
            for (slot, _), (nifti_path, info) in zip(selected, step_results, strict=True):
                _replace_slot(call_arguments, slot, nifti_path)
                source_map[nifti_path] = _ConvertedInput(
                    param=slot.param,
                    uid_keys=slot.uid_keys,
                    dicom_dir=slot.folder,
                    nifti_path=nifti_path,
                    series_uid=info["series_uid"],
                )

        token = _ACTIVE_DICOM_SOURCES.set(source_map)
        try:
            raw_result = run_provider(model_id, runner, call_arguments)
        finally:
            _ACTIVE_DICOM_SOURCES.reset(token)

        if not isinstance(raw_result, dict):
            return raw_result
        return _export_run_segs(
            cast(dict[str, JsonValue], raw_result),
            list(source_map.values()),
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

    spec = registry.get_model(model_id) if model_id else None
    checks, reasons, _, _ = _inspect_inputs(
        arguments, root, selected, spec=spec,
        supplied=arguments if supplied is None else supplied, same_grid=same_grid,
    )
    return checks, reasons


def _inspect_inputs(
    arguments: Mapping[str, object], root: Path, selected: list[tuple[_DirectorySlot, str | None]],
    *, spec: registry.ModelSpec | None, supplied: Mapping[str, object], same_grid: bool = False,
) -> tuple[list[ImageCheck], list[str], dict[_DirectorySlot, DicomSeries], dict[str, JsonValue]]:
    """Inspect only selected series, then check their roles and physical grids together."""
    from medmlx.dicom_inputs import inspect_series, require_same_patient, series_grid

    checks: list[ImageCheck] = []
    reasons: list[str] = []
    rows: dict[_DirectorySlot, DicomSeries] = {}
    patient_ids: set[str] = set()
    mode: dict[str, JsonValue] = {}
    grids: dict[str, ImageGrid] = {}
    for slot, slot_uid in selected:
        key = slot.uid_keys[0]
        entry: ImageCheck = {
            "parameter": slot.param, "path": slot.folder.as_posix(),
            "shape": None, "valid": False, "reason": None,
        }
        checks.append(entry)
        try:
            uid, files, info, ordered = outputs.select_dicom_series(slot.folder, slot_uid)
            if spec and spec.input_requirements:
                row = inspect_series(
                    info, files, ordered.index(uid) + 1, patient_ids=patient_ids,
                )
                rows[slot] = row
                if "grid_error" in row and len(files) != 1:
                    raise ValueError(row["grid_error"])
                grid = series_grid(files) if len(files) == 1 else row.get("grid")
            else:
                grid = series_grid(files)
                if grid is None:
                    checks.pop()
                    continue
            if grid is not None:
                grids[key] = _lps_grid_to_ras(grid)
                entry["shape"] = list(grid["shape"])
                affine = grid["affine_mm"]
                norms = [
                    math.sqrt(sum(affine[r][axis] ** 2 for r in range(3)))
                    for axis in range(3)
                ]
                if all(math.isfinite(val) and val > 0 for val in norms):
                    entry["spacing_mm"] = norms
            entry["valid"] = True
        except (ValueError, OSError, ImportError) as error:
            entry["reason"] = f"{key}: {error}"

    if not all(c["valid"] for c in checks):
        return checks, reasons, rows, mode
    try:
        if spec and spec.input_requirements:
            required, mode = inputs.bind_acquisitions(
                json.loads(spec.input_requirements),
                {slot.uid_keys[0]: row for slot, row in rows.items()},
                arguments, supplied, model_id=spec.id,
            )
            same_grid = same_grid or required
        if same_grid:
            require_same_patient(patient_ids)
            if len({row["study_uid"] for row in rows.values()}) > 1:
                from pydicom.uid import UID

                frames = {grid.get("frame_uid", "") for grid in grids.values()}
                if len(grids) != len(rows) or len(frames) != 1 or not UID(frames.pop()).is_valid:
                    raise ValueError("Different DICOM studies require a shared FrameOfReferenceUID")
            _check_grids(arguments, root, grids)
    except (ImportError, OSError, ValueError) as error:
        reasons.append(str(error))
    return checks, reasons, rows, mode


def _check_grids(
    arguments: Mapping[str, object], root: Path, grids: dict[str, ImageGrid],
) -> None:
    """Compare DICOM frames before conversion, including NIfTI peers in RAS coordinates."""
    from medmlx.grids import check_paths

    raw = arguments.get("image_paths")
    if isinstance(raw, Mapping):
        paths = cast(Mapping[str, object], raw)
    elif isinstance(raw, list | tuple):
        paths = {f"image_paths[{i}]": path for i, path in enumerate(cast(list[object], raw))}
    else:
        paths = {key: arguments[key] for key in IMAGE_INPUT_KEYS if arguments.get(key) is not None}
    peers: dict[str, Path] = {}
    for key, value in paths.items():
        if key not in grids:
            if not isinstance(value, str | Path):
                raise ValueError(f"Cannot verify grid for {key}")
            peers[key] = root / Path(value).expanduser()
    check_paths(peers, known=grids)
