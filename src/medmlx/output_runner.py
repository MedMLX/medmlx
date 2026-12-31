"""Supervise bounded medical parsing outside the long-lived MCP process."""

from __future__ import annotations

import base64
import binascii
import json
import os
import stat
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Never, cast

import psutil
from medmlx_core.errors import (
    AssetNotReadyError,
    InvalidInputError,
    MissingDependencyError,
    ModelExecutionError,
)
from medmlx_core.files import publish_new

from medmlx import dicom_seg, jobs, outputs
from medmlx._process import worker_command
from medmlx.payloads import (
    ConvertedSeries,
    DicomSeries,
    EvaluationLabel,
    ExportedDicomSeg,
    JsonValue,
    LabelScore,
    OutputNamesFrom,
    OutputSummary,
    QCMetrics,
    SegmentAlgorithmType,
)
from medmlx.pet import PetUnits

_PROTOCOL = 1
_LOG_TAIL_BYTES = 4000
_MAX_RESPONSE_BYTES = 24 * 1024 * 1024
_SLOT_WAIT_SECONDS = 30.0
_PARSER_SLOT = threading.Lock()


class OutputBusyError(RuntimeError):
    """Raised when the synchronous output parser slot is already occupied."""


def _process_rss(monitor: psutil.Process) -> int:
    """Return resident bytes summed across the worker process and live descendants."""
    total = 0
    with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
        total += int(monitor.memory_info().rss)
        for child in monitor.children(recursive=True):
            with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                total += int(child.memory_info().rss)
    return total


def _tail(path: Path) -> str:
    with path.open("rb") as stream:
        stream.seek(max(0, stream.seek(0, os.SEEK_END) - _LOG_TAIL_BYTES))
        return stream.read().decode("utf-8", errors="replace").strip()


def _object(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict) or not all(
        isinstance(key, str) for key in cast(dict[object, object], value)
    ):
        raise RuntimeError(f"Malformed medical output {label}")
    return cast(dict[str, object], value)


def _raise_error(value: object) -> Never:
    error = _object(value, "worker error")
    types, message, hint = error.get("types"), error.get("message"), error.get("hint")
    if not isinstance(types, list) or not isinstance(message, str):
        raise RuntimeError("Malformed medical output worker error")
    hinted: dict[object, type[MissingDependencyError | AssetNotReadyError]] = {
        "MissingDependencyError": MissingDependencyError,
        "AssetNotReadyError": AssetNotReadyError,
    }
    exceptions: dict[object, type[Exception]] = {
        "EmptyMaskError": dicom_seg.EmptyMaskError,
        "InvalidInputError": InvalidInputError,
        "ModelExecutionError": ModelExecutionError,
        "PermissionError": PermissionError,
        "IsADirectoryError": IsADirectoryError,
        "FileExistsError": FileExistsError,
        "FileNotFoundError": FileNotFoundError,
        "NotADirectoryError": NotADirectoryError,
        "ImportError": ImportError,
        "OSError": OSError,
        "ValueError": ValueError,
        "LookupError": LookupError,
        "RuntimeError": RuntimeError,
    }
    # The list runs from the raised class to its bases, so the closest known class wins.
    for name in cast(list[object], types):
        if name in hinted:
            raise hinted[name](message, hint=hint if isinstance(hint, str) else None)
        if name in exceptions:
            raise exceptions[name](message)
    raise RuntimeError(message)


def _invoke(request: dict[str, JsonValue]) -> object:
    """Run one parser request with wall-clock supervision and a bounded response."""
    if not _PARSER_SLOT.acquire(timeout=max(0.0, _SLOT_WAIT_SECONDS)):
        raise OutputBusyError("A medical output request is already running")
    try:
        return _invoke_one(request)
    finally:
        _PARSER_SLOT.release()


def _invoke_one(request: dict[str, JsonValue]) -> object:
    """Launch the worker after the process-wide parser slot has been admitted."""
    with TemporaryDirectory(prefix=".medmlx-output-") as directory:
        control = Path(directory)
        request_path = control / "request.json"
        response_path = control / "response.json"
        log_path = control / "worker.log"
        request_path.write_text(json.dumps(request, allow_nan=False), encoding="utf-8")
        with log_path.open("wb") as log, subprocess.Popen(
            worker_command("medmlx._output_worker", str(request_path), str(response_path)),
            cwd=control, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            env=jobs.worker_environment(control_dir=control, cwd=control),
            start_new_session=os.name != "nt",
        ) as process:
            try:
                # Darwin cannot enforce a portable virtual-address limit. Observe
                # resident bytes while the parser is alive, including native allocations.
                monitor = psutil.Process(process.pid)
                timeout = outputs.output_timeout_seconds()
                memory_limit = outputs.output_memory_limit()
                deadline = time.monotonic() + timeout
                while process.poll() is None:
                    if memory_limit is not None and _process_rss(monitor) > memory_limit:
                        raise RuntimeError(
                            f"Medical output worker exceeded its memory limit of "
                            f"{memory_limit} bytes"
                        )
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(process.args, timeout)
                    with suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=min(remaining, 0.1))
                code = process.returncode
            except subprocess.TimeoutExpired as error:
                jobs.stop_worker_group(process, kill=True)
                process.wait()
                raise RuntimeError(
                    f"Medical output processing exceeded {error.timeout:g} seconds; set "
                    f"{outputs.OUTPUT_TIMEOUT_VARIABLE} to allow longer"
                ) from error
            except BaseException:
                jobs.stop_worker_group(process, kill=True)
                process.wait()
                raise
            # Terminate any surviving descendants while the leader PID/PGID is still valid.
            jobs.stop_worker_group(process, kill=True)
        if not response_path.is_file():
            raise RuntimeError(
                f"Medical output worker exited with code {code} without a response: "
                f"{_tail(log_path)}"
            )
        response_size = response_path.stat().st_size
        if response_size > _MAX_RESPONSE_BYTES:
            raise RuntimeError(
                f"Medical output response is {response_size} bytes; limit is {_MAX_RESPONSE_BYTES}"
            )
        try:
            packet = _object(json.loads(response_path.read_text(encoding="utf-8")), "response")
        except (OSError, ValueError) as error:
            raise RuntimeError("Malformed medical output worker response") from error
        if packet.get("protocol") != _PROTOCOL or type(packet.get("ok")) is not bool:
            raise RuntimeError("Malformed medical output worker response")
        if packet["ok"] is not True:
            _raise_error(packet.get("error"))
        if code != 0:
            raise RuntimeError(f"Medical output worker exited with code {code}")
        return packet.get("result")


def _labels(labels: Mapping[int, str] | None) -> JsonValue:
    if labels is None:
        return None
    return [[value, name] for value, name in labels.items()]


def summarize_output(
    path: str | Path, *, labels: Mapping[int, str] | None, names_from: OutputNamesFrom,
    root: str | Path | None, artifact_kind: str | None = None, frame: int = 0,
    image_path: str | Path | None = None,
) -> OutputSummary:
    """Summarize a NIfTI volume or PNG mask in the supervised parser process."""
    result = _invoke({
        "action": "summarize", "path": str(path), "labels": _labels(labels),
        "names_from": names_from, "artifact_kind": artifact_kind, "frame": frame,
        "image_path": None if image_path is None else str(image_path),
        "root": None if root is None else str(root),
    })
    return cast(OutputSummary, _object(result, "summary"))


def _window_json(window: outputs.PreviewWindow | None) -> JsonValue:
    if window is None or isinstance(window, str):
        return window
    # Forward every value; the worker rejects lists that are not [low, high].
    return [float(value) for value in window]


def preview_with_summary(
    path: str | Path, *, image_path: str | Path | None, labels: Mapping[int, str] | None,
    names_from: OutputNamesFrom, root: str | Path | None, artifact_kind: str | None = None,
    frame: int = 0, focus_label: int | None = None, boundary: bool = False,
    axis: outputs.PreviewAxis = "axial", slice_index: int | None = None,
    montage: int | None = None, window: outputs.PreviewWindow | None = None,
    grid_overlay: bool = False,
) -> tuple[bytes, OutputSummary]:
    """Render a NIfTI or pixel-mask preview in the supervised parser process."""
    result = _object(_invoke({
        "action": "preview", "path": str(path),
        "image_path": None if image_path is None else str(image_path),
        "labels": _labels(labels), "names_from": names_from, "artifact_kind": artifact_kind,
        "frame": frame, "focus_label": focus_label, "boundary": boundary,
        "axis": axis, "slice_index": slice_index, "montage": montage,
        "window": _window_json(window), "grid_overlay": grid_overlay,
        "root": None if root is None else str(root),
    }), "preview")
    encoded = result.get("png")
    if not isinstance(encoded, str):
        raise RuntimeError("Malformed medical output preview")
    try:
        png = base64.b64decode(encoded, validate=True)
    except binascii.Error as error:
        raise RuntimeError("Malformed medical output preview") from error
    if len(png) > outputs.MAX_PREVIEW_BYTES:
        raise RuntimeError("Medical output worker returned an oversized preview")
    return png, cast(OutputSummary, _object(result.get("summary"), "preview summary"))


def measure_mask(image_path: Path, mask_path: Path) -> QCMetrics:
    """Isolate one scan/mask pair in the same bounded parser used for previews."""
    result = _invoke({
        "action": "measure_mask", "image_path": str(image_path), "mask_path": str(mask_path),
    })
    return cast(QCMetrics, _object(result, "mask measurements"))


def score_masks(
    mask_path: Path, reference_path: Path, *, labels: Sequence[EvaluationLabel],
    names: Mapping[int, str], tolerance_mm: float,
) -> list[LabelScore]:
    """Isolate one mask and its reference in the same bounded parser used for previews."""
    result = _object(_invoke({
        "action": "score_masks", "mask_path": str(mask_path),
        "reference_path": str(reference_path), "tolerance_mm": tolerance_mm,
        "evaluation_labels": cast(JsonValue, list(labels)),
        "labels": [[value, name] for value, name in names.items()],
    }), "mask scores")
    return cast(list[LabelScore], result["scores"])


def list_dicom_series(
    directory: str | Path, *, root: str | Path | None = None,
) -> list[DicomSeries]:
    """List bounded DICOM metadata in the supervised parser process."""
    result = _object(_invoke({
        "action": "list_dicom", "directory": str(directory),
        "root": None if root is None else str(root),
    }), "DICOM listing")
    series = result.get("series")
    if not isinstance(series, list):
        raise RuntimeError("Malformed medical output DICOM listing")
    return cast(list[DicomSeries], series)


def check_dicom_pairing(sources: list[tuple[str, str]]) -> None:
    """Keep cross-folder patient comparisons in a single bounded parser."""
    _invoke({"action": "check_pairing", "sources": [list(pair) for pair in sources]})


def convert_dicom(
    directory: str | Path, output_path: str | Path, *, series_uid: str | None,
    root: str | Path | None = None, expected_series: DicomSeries | None = None,
    pet_units: PetUnits = "suv",
) -> ConvertedSeries:
    """Convert bounded DICOM data in a supervised staging directory, then publish once."""
    folder = outputs.resolve_path(directory, root)
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    target = outputs.resolve_path(output_path, root)
    if not target.name.lower().endswith((".nii", ".nii.gz")):
        raise ValueError("output_path must end in .nii or .nii.gz")
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".medmlx-dicom-worker-", dir=target.parent) as directory_name:
        directory_path = Path(directory_name)
        staged = directory_path / target.name
        result = _object(_invoke({
            "action": "convert_dicom", "directory": str(folder), "output_path": str(staged),
            "series_uid": series_uid, "root": None,
            "expected_series": cast(JsonValue, expected_series), "pet_units": pet_units,
        }), "DICOM conversion")
        if not staged.is_file():
            raise RuntimeError("Medical output worker did not create the converted NIfTI")
        limit = outputs.output_byte_limit()
        if limit is not None and staged.stat().st_size > limit:
            raise RuntimeError("Medical output worker returned an oversized NIfTI")
        publish_new(staged, target)
    result["output_path"] = target.as_posix()
    return cast(ConvertedSeries, result)


def export_dicom_seg(
    mask_path: str | Path,
    dicom_dir: str | Path,
    output_path: str | Path,
    *,
    series_uid: str | None = None,
    labels: Mapping[int, str] | None = None,
    names_from: OutputNamesFrom = None,
    artifact_kind: str | None = None,
    series_description: str | None = None,
    algorithm_name: str | None = None,
    algorithm_type: SegmentAlgorithmType | None = None,
    root: str | Path | None = None,
) -> ExportedDicomSeg:
    """Export a NIfTI label mask to DICOM SEG in a supervised staging directory, then publish."""
    mask_file = outputs.resolve_path(mask_path, root)
    if not mask_file.is_file():
        raise FileNotFoundError(mask_file)
    folder = outputs.resolve_path(dicom_dir, root)
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    target = dicom_seg.resolve_output_path(output_path, root)
    if not target.name.lower().endswith(".dcm"):
        raise ValueError("output_path must end in .dcm")
    anchor = target.parent
    while not anchor.exists():
        anchor = anchor.parent
    with TemporaryDirectory(prefix=".medmlx-seg-worker-", dir=anchor) as directory_name:
        directory_path = Path(directory_name)
        staged = directory_path / target.name
        result = _object(_invoke({
            "action": "export_dicom_seg",
            "mask_path": str(mask_file),
            "dicom_dir": str(folder),
            "output_path": str(staged),
            "series_uid": series_uid,
            "labels": _labels(labels),
            "names_from": names_from,
            "artifact_kind": artifact_kind,
            "series_description": series_description,
            "algorithm_name": algorithm_name,
            "algorithm_type": algorithm_type,
            "root": None,
        }), "DICOM SEG export")
        try:
            descriptor = os.open(staged, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        except OSError as error:
            raise RuntimeError(
                "Medical output worker did not create a regular DICOM SEG file"
            ) from error
        try:
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode):
                raise RuntimeError("Medical output worker did not create a regular DICOM SEG file")
            limit = outputs.output_byte_limit()
            if limit is not None and info.st_size > limit:
                raise RuntimeError("Medical output worker returned an oversized DICOM SEG")
        finally:
            os.close(descriptor)
        target.parent.mkdir(parents=True, exist_ok=True)
        publish_new(staged, target)
    result["output_path"] = target.as_posix()
    return cast(ExportedDicomSeg, result)
