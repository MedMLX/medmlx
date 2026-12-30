"""Durable case records and the cohort table. Only the worker writes these files."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from medmlx_core.files import publish_new_files, write_atomic
from medmlx_core.outputs import validate_outputs
from medmlx_core.weights import pinned_revision

from medmlx import dicom_run, families, registry
from medmlx.payloads import JsonValue
from medmlx.restricted import path_arguments

type Row = dict[str, JsonValue]


def _json(value: object) -> str:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _argument_key(arguments: object) -> str:
    """Identify an exact argument set without storing prompts or patient paths."""
    return hashlib.sha256(_json(arguments).encode()).hexdigest()


def _file_state(path: Path) -> list[JsonValue]:
    info = path.stat()
    return [info.st_size, info.st_mtime_ns]


def _finder_metadata(path: Path) -> bool:
    """Detect Finder's ``.DS_Store`` and the ``._*`` AppleDouble files of non-Mac volumes."""
    return path.name == ".DS_Store" or path.name.startswith("._")


def _state(path: Path) -> JsonValue:
    """Record file metadata without rereading volumes or model weights on resume.

    Folder states leave out ``.DS_Store`` and ``._*`` AppleDouble files, so
    opening a DICOM or weights folder in Finder does not block a resume.
    """
    if path.is_file():
        return _file_state(path)
    if path.is_dir():
        return {
            str(child.relative_to(path)): _file_state(child)
            for child in path.rglob("*") if child.is_file() and not _finder_metadata(child)
        }
    return None


def input_state(case: Row) -> list[JsonValue]:
    """Check declared inputs in stable key order, including nested image channels."""
    normalized: Row = json.loads(_json(case))
    return [_state(path) for path in path_arguments(normalized, outputs=False)]


def _result_path(text: str) -> Path:
    """Read a reported path; ``relative_values`` writes a folder literally named ~ as ``./~``."""
    return Path(text) if text.startswith("./~") else Path(text).expanduser()


def _outputs(case: Row, entry: Row) -> list[JsonValue]:
    """Only inspect this case's requested destinations, even on replay."""
    result = entry["result"]
    if not isinstance(result, dict) or entry.get("outputs_error"):
        raise ValueError(str(entry.get("outputs_error") or "Invalid cohort result"))
    paths, _ = validate_outputs(result)
    targets = path_arguments(case, outputs=True)
    # Receipt JSON uses sorted keys, while a provider can return roles in any order.
    files = [_result_path(paths[role]).resolve() for role in sorted(paths)] or targets
    states: list[JsonValue] = []
    for path in files:
        if not any(path.is_relative_to(target) for target in targets):
            raise ValueError(f"Case {entry['index']} reported an unrequested output: {path}")
        states.append(_state(path))
    return states


def _read(path: Path) -> Row:
    value: JsonValue = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a cohort record in {path}")
    return value


def _save(path: Path, value: Row, *, replace: bool = True) -> None:
    write_atomic(path, lambda tmp: tmp.write_text(_json(value), encoding="utf-8"),
                 overwrite=replace)


@dataclass
class Record:
    """A case's last outcome, including cumulative attempts and elapsed inference time."""

    entry: Row
    attempts: int
    seconds: float
    missing_output: bool = False
    saved_outputs: list[JsonValue] | None = None


def measure_recovery(case: Row, record: Record) -> dict[str, Path]:
    """Reject changed siblings and unrelated files before restoring any lost roles."""
    result = record.entry["result"]
    folder = case.get("output_dir")
    saved = record.saved_outputs
    if not isinstance(result, dict) or not isinstance(folder, str) or saved is None:
        raise ValueError("Invalid measurement checkpoint")
    root = Path(folder).expanduser().absolute()
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Invalid measurement directory")
    paths, _ = validate_outputs(result)
    targets = {role: _result_path(path).absolute() for role, path in paths.items()}
    if any(target.parent != root for target in targets.values()):
        raise ValueError("Measurement checkpoint references an unexpected directory")
    for child in root.iterdir():
        if child.is_symlink() or not child.is_file() or child not in targets.values():
            raise ValueError(f"Unexpected file in completed measurement directory: {child}")
    missing: dict[str, Path] = {}
    for role, state in zip(sorted(targets), saved, strict=True):
        path = targets[role]
        if not path.exists():
            missing[role] = path
        elif _file_state(path) != state:
            raise ValueError(f"Completed measurement changed: {path}")
    return missing


def _same_content(old: Path, new: Path) -> bool:
    """Compare surviving results in bounded chunks, ignoring gzip wrapper timestamps."""
    opener = gzip.open if old.name.endswith(".gz") else open
    with opener(old, "rb") as left, opener(new, "rb") as right:
        while chunk := left.read(1024 * 1024):
            if chunk != right.read(len(chunk)):
                return False
        return not right.read(1)


def restore_measurement(
    case: Row, record: Record, missing: dict[str, Path], stage: Path, staged: Row,
) -> None:
    """Restore exactly the missing roles, with durable identifiers in the JSON report."""
    result = staged["result"]
    original = record.entry["result"]
    if not isinstance(result, dict) or not isinstance(original, dict):
        raise ValueError("Invalid recovery result")
    paths, artifacts = validate_outputs(result)
    previous, expected = validate_outputs(original)
    if paths.keys() != previous.keys() or artifacts != expected:
        raise ValueError("Measurement roles changed during recovery")
    if result.get("details") != original.get("details"):
        raise ValueError("Measurement result changed during recovery")
    writes: dict[Path, Path] = {}
    for role, raw_target in previous.items():
        target = _result_path(raw_target).absolute()
        source = Path(paths[role]).absolute()
        if source != stage / target.name or source.is_symlink() or not source.is_file():
            raise ValueError(f"Unexpected recovery output for {role}")
        if role == "measurements" and "mask" in previous:
            document = json.loads(source.read_text(encoding="utf-8"))
            mask = _result_path(previous["mask"]).resolve()
            if mask.is_relative_to(Path.cwd()):
                mask = mask.relative_to(Path.cwd())
            document["source"]["mask_path"] = mask.as_posix()
            source.write_text(json.dumps(document, allow_nan=False, indent=2), encoding="utf-8")
        if role in missing:
            writes[target] = source
        elif role == "measurements":
            if _read(target) != _read(source):
                raise ValueError("Measurement report changed during recovery")
        elif role != "dicom_seg" and not _same_content(target, source):
            raise ValueError(f"Measurement output changed during recovery: {role}")
    if measure_recovery(case, record) != missing:
        raise ValueError("Measurement directory changed during recovery")
    publish_new_files(writes)


def _pinned(model: str) -> str | None:
    """Return the Hub commit of the weights a model downloads for itself."""
    weights_id = registry.get_model(model).weights_id
    return None if weights_id is None else pinned_revision(weights_id)


def _dependencies(model: str, preparation: Row, cases: list[Row]) -> Row:
    """Record the packages behind a workflow, whose own version is only MedMLX's."""
    if model == "measure":
        return _measure_dependencies(preparation, cases)
    if model == "segment-radiomics":
        return {name: families.installed_version(name)
                for name in ("totalsegmentator-mlx", "mlxradiomics")}
    return {}


def _measure_dependencies(preparation: Row, cases: list[Row]) -> Row:
    """Record all segmenters that supply predictions or a mask label vocabulary."""
    from medmlx.workflows.measure_presets import measurement_model

    dependencies: Row = {}
    for case in cases:
        target = measurement_model(case, preparation)
        if target is None or target in dependencies:
            continue
        spec = registry.get_model(target)
        dependencies[target] = {
            "package": spec.package, "version": spec.version,
            "revision": None if preparation.get("weights_path") else _pinned(target),
            "run": spec.run, "cohort": spec.cohort,
            "labels": _argument_key(spec.label_names()),
        }
    return dependencies


class Checkpoints:
    """One immutable run identity and an atomic receipt for each completed case."""

    def __init__(
        self, directory: Path, *, model: str, version: str | None, prepare: str, operation: str,
        preparation: Row, cases: list[Row], ids: list[str], resume: bool,
    ) -> None:
        self.directory = directory
        weights = {key: value for key, value in preparation.items() if key.endswith("weights_path")}
        self.identity: Row = {
            "format": 2, "model": model, "version": version, "prepare": prepare,
            "operation": operation, "revision": _pinned(model),
            "core": families.installed_version("medmlx-core"),
            "dependencies": _dependencies(model, preparation, cases),
            "preparation": _argument_key(preparation), "weights": input_state(weights),
            "cases": _argument_key([ids, cases]),
        }
        # A provider can gain DICOM modes without a version change on dev.
        # Receipts predating frame checks or mode selection cannot certify these inputs.
        dicom = dicom_run.checkpoint_requirements(model, preparation, cases)
        if dicom:
            self.identity["dicom_inputs"] = _argument_key(dicom)
        manifest = directory / "manifest.json"
        if resume:
            if not manifest.is_file() or manifest.is_symlink():
                raise ValueError(f"No cohort manifest in {directory}")
            saved = _read(manifest)
            for key, value in self.identity.items():
                if key not in saved or saved[key] != value:
                    raise ValueError(f"Cohort checkpoint mismatch in {key}: {directory}")
            run_id = saved.get("run_id")
            if not isinstance(run_id, str) or not run_id:
                raise ValueError(f"Invalid cohort manifest in {directory}")
            self.run_id = run_id
        else:
            if directory.exists() and any(
                not _finder_metadata(child) or child.is_symlink() or not child.is_file()
                for child in directory.iterdir()
            ):
                raise ValueError("Use an empty checkpoint directory or resume the saved cohort")
            self.run_id = uuid4().hex

    def initialize(self) -> None:
        """Claim a new directory only after the loader and every case have bound."""
        _save(self.directory / "manifest.json", {**self.identity, "run_id": self.run_id},
              replace=False)

    def _path(self, index: int) -> Path:
        return self.directory / f"case-{index:06d}.json"

    def load(self, index: int, case: Row) -> Record | None:
        path = self._path(index)
        if path.is_symlink():
            raise ValueError(f"Invalid cohort record: {path}")
        if not path.exists():
            return None
        data = _read(path)
        entry = data.get("entry")
        attempts, seconds = data.get("attempts"), data.get("seconds")
        if (
            data.get("run_id") != self.run_id
            or not isinstance(entry, dict) or entry.get("index") != index
            or not isinstance(entry.get("ok"), bool) or type(attempts) is not int or attempts < 1
            or not isinstance(seconds, float) or seconds < 0
            or not isinstance(entry.get("result" if entry["ok"] else "error"), dict)
            or "inputs" not in data or "outputs" not in data
        ):
            raise ValueError(f"Invalid cohort record: {path}")
        record = Record(entry, attempts, seconds)
        if entry["ok"]:
            if input_state(case) != data["inputs"]:
                raise ValueError(f"Inputs changed for completed case {index}. Use a new cohort.")
            saved = data["outputs"]
            current = _outputs(case, entry)
            if not isinstance(saved, list) or len(saved) != len(current):
                raise ValueError(f"Invalid cohort record: {path}")
            # A missing file must not hide edits to another role of the same case.
            for before, now in zip(saved, current, strict=True):
                if now is None:
                    record.missing_output = True
                    record.saved_outputs = saved
                elif before != now:
                    raise ValueError(f"Outputs changed for completed case {index}. Check files.")
        return record

    def save(self, index: int, case: Row, inputs: list[JsonValue], record: Record) -> None:
        entry = record.entry
        outputs = None
        if entry["ok"]:
            try:
                outputs = _outputs(case, entry)
                if None in outputs:
                    raise ValueError("Cohort output is missing")
            except (ValueError, OSError) as error:
                entry = record.entry = {
                    "index": index, "ok": False,
                    "error": {"type": "InvalidOutput", "message": str(error)},
                }
        data: Row = {
            "run_id": self.run_id, "entry": entry,
            "attempts": record.attempts, "seconds": record.seconds,
            "inputs": inputs, "outputs": outputs,
        }
        _save(self._path(index), data)


def validate_destinations(
    cases: list[Row], preparation: Row, directory: Path | None, table: Path | None,
) -> None:
    """Keep journals and reports separate from source data and case destinations."""
    if directory is None and table is None:
        return
    protected = {p.resolve() for p in (directory, table) if p is not None}
    if table is not None:
        if table.suffix.lower() != ".csv":
            raise ValueError("csv_path must end in .csv")
        if directory is not None and (
            directory.resolve().is_relative_to(table.resolve())
            or table.resolve().is_relative_to(directory.resolve())
        ):
            raise ValueError("CSV and checkpoint destinations overlap")
    sources: set[Path] = set()
    outputs: set[Path] = set()
    for arguments in [preparation, *cases]:
        for output in (False, True):
            for path in path_arguments(arguments, outputs=output):
                if any(path.is_relative_to(p) or p.is_relative_to(path) for p in protected):
                    raise ValueError(f"Cohort files overlap a provider path: {path}")
                if directory is None:
                    continue
                if output:
                    if path in outputs:
                        raise ValueError(f"Repeated cohort output: {path}")
                    outputs.add(path)
                else:
                    sources.add(path)
    if any(parent in outputs for path in outputs for parent in path.parents):
        raise ValueError("Checkpointed cases must have separate output destinations")
    if (outputs & sources or any(parent in sources for path in outputs for parent in path.parents)
            or any(parent in outputs for path in sources for parent in path.parents)):
        raise ValueError("Checkpointed outputs must be separate from cohort inputs")


def csv_cell(value: JsonValue) -> str:
    """Encode one cohort field, escaping formula-like text in spreadsheet readers."""
    if isinstance(value, str):
        return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value
    return "" if value is None else _json(value)


def _column(name: str) -> str:
    return name.replace("~", "~0").replace(".", "~1")


def _fields(row: dict[str, str], prefix: str, value: JsonValue) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _fields(row, f"{prefix}.{_column(key)}", child)
    else:
        row[prefix] = csv_cell(value)


def _features(row: dict[str, str], table: Path) -> None:
    """Add a case's radiomics table: one unnamed region, or one row per ``structure``."""
    with table.open(encoding="utf-8", newline="") as stream:
        for region in csv.DictReader(stream):
            prefix = "features"
            if "structure" in region:
                prefix += "." + _column(region.pop("structure"))
                del region["case_id"], region["label"]
            for name, value in region.items():
                try:
                    float(value)
                except ValueError:
                    # Regions can lack a feature; csv_cell would quote a number's minus sign.
                    value = csv_cell(value)
                row[f"{prefix}.{_column(name)}"] = value


def check_table(path: Path, directory: Path | None, resume: bool) -> bool:
    """Replace only an unchanged CSV written by this checkpointed cohort."""
    if path.is_symlink():
        raise ValueError(f"CSV destination must not be a symlink: {path}")
    if not path.exists():
        return False
    if resume and directory is not None:
        receipt = directory / "table.json"
        if (receipt.is_file() and not receipt.is_symlink()
                and _read(receipt) == {"file": str(path), "state": _file_state(path)}):
            return True
    raise FileExistsError(f"CSV already exists: {path}")


def export_csv(
    path: Path, model: str, ids: list[str], records: list[Record], *,
    directory: Path | None, replace: bool,
) -> None:
    """Export one row per case, with radiomics features as columns and arrays as JSON cells."""
    columns = ["case_id", "index", "model", "status", "attempts", "seconds",
               "error.type", "error.message"]
    rows: list[dict[str, str]] = []
    for case_id, record in zip(ids, records, strict=True):
        entry = record.entry
        row = {"case_id": csv_cell(case_id), "index": str(entry["index"]),
               "model": csv_cell(model),
               "status": "succeeded" if entry["ok"] else "failed",
               "attempts": str(record.attempts), "seconds": str(record.seconds)}
        for key in ("error", "stage_seconds", "outputs_error"):
            if key in entry:
                _fields(row, key, entry[key])
        result = entry.get("result")
        if isinstance(result, dict):
            for key, value in result.items():
                if key in ("outputs", "details"):
                    _fields(row, key, value)
                elif key != "artifacts":
                    _fields(row, f"result.{key}", value)
            outputs = result.get("outputs")
            if entry["ok"] and isinstance(outputs, dict) and "features_table" in outputs:
                _features(row, _result_path(str(outputs["features_table"])))
        rows.append(row)
    columns.extend(sorted({key for row in rows for key in row} - set(columns)))

    def write(tmp: Path) -> None:
        with tmp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    if replace:
        check_table(path, directory, True)
    write_atomic(path, write, overwrite=replace)
    if directory is not None:
        _save(directory / "table.json", {"file": str(path), "state": _file_state(path)})
