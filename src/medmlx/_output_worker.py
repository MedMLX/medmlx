"""Resource-limited child-process entry point for medical output parsing."""

from __future__ import annotations

import base64
import faulthandler
import json
import resource
import sys
import traceback
from pathlib import Path
from typing import cast

from medmlx import dicom_seg, outputs
from medmlx.payloads import (
    DicomSeries,
    EvaluationLabel,
    JsonValue,
    OutputNamesFrom,
    SegmentAlgorithmType,
)
from medmlx.pet import PetUnits

_PROTOCOL = 1



def _limits() -> None:
    """Keep a parser failure or expansion inside this disposable process."""
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    seconds = outputs.output_timeout_seconds()
    resource.setrlimit(resource.RLIMIT_CPU, (seconds, seconds))
    if (file_bytes := outputs.output_byte_limit()) is not None:
        resource.setrlimit(resource.RLIMIT_FSIZE, (file_bytes, file_bytes))



def _string(request: dict[str, JsonValue], name: str) -> str:
    value = request.get(name)
    if not isinstance(value, str):
        raise ValueError(f"Medical output request requires string {name}")
    return value


def _optional_string(request: dict[str, JsonValue], name: str) -> str | None:
    value = request.get(name)
    if value is not None and not isinstance(value, str):
        raise ValueError(f"Medical output request requires string or null {name}")
    return value


def _labels(value: JsonValue) -> dict[int, str] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError("Medical output labels must be a list")
    labels: dict[int, str] = {}
    for entry in value:
        if (not isinstance(entry, list) or len(entry) != 2
                or not isinstance(entry[0], int) or isinstance(entry[0], bool)
                or not isinstance(entry[1], str)):
            raise ValueError("Medical output labels must contain integer/string pairs")
        labels[entry[0]] = entry[1]
    return labels


def _run(request: dict[str, JsonValue]) -> object:
    action = _string(request, "action")
    root = _optional_string(request, "root")
    frame = request.get("frame", 0)
    if type(frame) is not int:
        raise ValueError("Medical output frame must be an integer")
    if action == "summarize":
        summary = outputs.summarize_output(
            _string(request, "path"), artifact_kind=_optional_string(request, "artifact_kind"),
            labels=_labels(request.get("labels")), root=root, frame=frame,
            image_path=_optional_string(request, "image_path"),
        )
        summary["names_from"] = cast(OutputNamesFrom, request.get("names_from"))
        return summary
    if action == "preview":
        focus = request.get("focus_label")
        boundary = request.get("boundary", False)
        axis_raw = request.get("axis", "axial")
        slice_index = request.get("slice_index")
        montage = request.get("montage")
        window = request.get("window")
        grid_overlay = request.get("grid_overlay", False)
        if (focus is not None and type(focus) is not int) or type(boundary) is not bool:
            raise ValueError("Invalid QC preview selection")
        if not isinstance(axis_raw, str):
            raise ValueError("Preview axis must be a string")
        if slice_index is not None and type(slice_index) is not int:
            raise ValueError("slice_index must be an integer")
        if montage is not None and type(montage) is not int:
            raise ValueError("montage must be an integer")
        if type(grid_overlay) is not bool:
            raise ValueError("grid_overlay must be a boolean")
        png, summary = outputs.preview_with_summary(
            _string(request, "path"), image_path=_optional_string(request, "image_path"),
            artifact_kind=_optional_string(request, "artifact_kind"),
            root=root, labels=_labels(request.get("labels")), frame=frame,
            names_from=cast(OutputNamesFrom, request.get("names_from")),
            focus_label=focus, boundary=boundary,
            axis=cast(outputs.PreviewAxis, axis_raw),
            slice_index=slice_index, montage=montage,
            window=cast(outputs.PreviewWindow | None, window),
            grid_overlay=grid_overlay,
        )
        return {"png": base64.b64encode(png).decode("ascii"), "summary": summary}
    if action == "measure_mask":
        return outputs.measure_mask(
            Path(_string(request, "image_path")), Path(_string(request, "mask_path")),
        )
    if action == "score_masks":
        from medmlx.mask_agreement import score_masks

        return {"scores": score_masks(
            Path(_string(request, "mask_path")), Path(_string(request, "reference_path")),
            labels=cast(list[EvaluationLabel], request["evaluation_labels"]),
            names=_labels(request.get("labels")),
            tolerance_mm=cast(float, request["tolerance_mm"]),
        )}
    if action == "list_dicom":
        return {"series": outputs.list_dicom_series(_string(request, "directory"), root=root)}
    if action == "check_pairing":
        outputs.check_dicom_pairing(cast(list[tuple[str, str]], request["sources"]))
        return {}
    if action == "convert_dicom":
        return outputs.convert_dicom(
            _string(request, "directory"), _string(request, "output_path"),
            series_uid=_optional_string(request, "series_uid"), root=root,
            expected_series=cast(DicomSeries | None, request.get("expected_series")),
            pet_units=cast(PetUnits, _string(request, "pet_units")),
        )
    if action == "export_dicom_seg":
        return dicom_seg.export_dicom_seg(
            _string(request, "mask_path"),
            _string(request, "dicom_dir"),
            _string(request, "output_path"),
            series_uid=_optional_string(request, "series_uid"),
            labels=_labels(request.get("labels")),
            names_from=cast(OutputNamesFrom, request.get("names_from")),
            artifact_kind=_optional_string(request, "artifact_kind"),
            series_description=_optional_string(request, "series_description"),
            algorithm_name=_optional_string(request, "algorithm_name"),
            algorithm_type=cast(
                SegmentAlgorithmType | None, _optional_string(request, "algorithm_type"),
            ),
            root=root,
        )
    raise ValueError(f"Unknown medical output action {action!r}")


def main(argv: list[str] | None = None) -> int:
    """Read one private request and write a finite JSON response packet."""
    arguments = sys.argv[1:] if argv is None else argv
    if len(arguments) != 2:
        print("usage: python -m medmlx._output_worker REQUEST_JSON RESPONSE_JSON", file=sys.stderr)
        return 2
    request_path, response_path = map(Path, arguments)
    try:
        _limits()
        loaded: object = json.loads(request_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("Medical output request must be an object")
        request = cast(dict[str, JsonValue], loaded)
        result = _run(request)
        text = json.dumps(
            {"protocol": _PROTOCOL, "ok": True, "result": result}, allow_nan=False,
        )
        code = 0
    except Exception as error:
        traceback.print_exc()
        payload: dict[str, object] = {
            "types": [cls.__name__ for cls in type(error).__mro__],
            "message": str(error) or type(error).__name__,
            "hint": getattr(error, "hint", None),
        }
        text = json.dumps({"protocol": _PROTOCOL, "ok": False, "error": payload})
        code = 1
    response_path.write_text(text, encoding="utf-8")
    return code


if __name__ == "__main__":
    # A frozen application starts without Python's -X faulthandler flag.
    if not faulthandler.is_enabled() and sys.stderr is not None:
        faulthandler.enable()
    raise SystemExit(main())
