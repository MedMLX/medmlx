"""Discover DICOM studies and prepare model inputs without loading weights or running inference."""

from __future__ import annotations

import inspect
import json
from collections import Counter, defaultdict
from collections.abc import Generator
from contextlib import ExitStack, closing, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from medmlx_core.declarations import InputOption
from medmlx_core.files import write_atomic

from medmlx import inputs, output_runner, outputs, registry
from medmlx.payloads import CohortPlan, DicomSeries, ImageGrid, JsonValue, StudyPlan
from medmlx.restricted import RestrictedPathError, RestrictedRoot, new_output_directory


@dataclass(frozen=True)
class _Source:
    folder: Path
    row: DicomSeries


@dataclass(frozen=True)
class _Selection:
    study: StudyPlan
    option: InputOption
    sources: dict[str, _Source]


@contextmanager
def _folder(path: Path, restricted: RestrictedRoot | None) -> Generator[Path]:
    """Snapshot one flat DICOM folder at a time for restricted MCP requests."""
    if restricted is None:
        yield path
        return
    with TemporaryDirectory(prefix="medmlx-series-") as workspace, closing(restricted.prepare(
        {"input_dir": str(path)}, Path(workspace) / "stage", flat_inputs=True,
        max_bytes=2 * 1024**3, max_entries=4098,
    )) as request:
        yield Path(cast(str, request.arguments["input_dir"]))


def _inventory(
    directory: Path, restricted: RestrictedRoot | None, supervised: bool, issues: list[str],
) -> dict[str, list[_Source]]:
    """Group by StudyInstanceUID across folders. A series must reside in one folder."""
    listing = output_runner.list_dicom_series if supervised else outputs.list_dicom_series
    studies: dict[str, list[_Source]] = defaultdict(list)
    access = closing(RestrictedRoot(directory)) if restricted is None else nullcontext(restricted)
    with access as authority:
        for folder in authority.file_folders(directory):
            with _folder(folder, restricted) as source:
                try:
                    rows = listing(source)
                except output_runner.OutputBusyError:
                    raise
                except (ValueError, OSError, RuntimeError) as error:
                    issues.append(f"{folder.name}: {str(error).replace(str(source), folder.name)}")
                    continue
            for row in rows:
                if not row["study_uid"]:
                    issues.append(f"Series {row['series_uid']}: {', '.join(row['review'])}")
                    continue
                studies[row["study_uid"]].append(_Source(folder, row))
    return studies


def _case_folders(
    stack: ExitStack, selection: _Selection, restricted: RestrictedRoot | None, supervised: bool,
) -> dict[Path, Path]:
    """Compare selected channels on the same restricted snapshots used for conversion."""
    folders = {
        path: stack.enter_context(_folder(path, restricted))
        for path in dict.fromkeys(source.folder for source in selection.sources.values())
    }
    if selection.option.get("same_grid") and len(selection.sources) > 1:
        parser = output_runner if supervised else outputs
        parser.check_dicom_pairing([
            (str(folders[source.folder]), source.row["series_uid"])
            for source in selection.sources.values()
        ])
    return folders


def _select(
    spec: registry.ModelSpec, options: list[InputOption], study: StudyPlan, sources: list[_Source],
    duplicates: set[str], *, restricted: RestrictedRoot | None = None, supervised: bool = False,
) -> _Selection | None:
    from medmlx.grids import require_same

    rows = [source.row for source in sources]
    repeated = {row["series_uid"] for row in rows} & duplicates
    if repeated:
        study["reasons"].append("Repeated series UID: " + ", ".join(sorted(repeated)))
        return None
    groups = inputs.studies(rows)
    accepted, matches = inputs.dicom_matches(options, groups, model_id=spec.id)
    if not matches:
        uid = study["study_uid"]
        unmet = inputs.unmet(spec.id, options, uid, [facts for _, facts in groups.get(uid, [])])
        study["missing"] = unmet["missing"]
        if all(unmet["missing"]) and all(row["image_input"] is not None for row in rows):
            study["status"] = "missing"
        study["reasons"].append(unmet["reason"])
        study["reasons"].extend(sorted({reason for row in rows for reason in row["review"]}))
        return None
    for match in matches:
        for key, choices in match["candidates"].items():
            study["candidates"].setdefault(key, []).extend(choices)
    if len(matches) != 1 or matches[0]["input_arguments"] is None:
        if len(matches) == 1 and matches[0]["review"]:
            study["reasons"].extend(matches[0]["review"])
        else:
            study["reasons"].append("Multiple input options or candidate series require a choice")
        return None
    option = accepted[0]
    by_uid = {source.row["series_uid"]: source for source in sources}
    chosen = {key: by_uid[uids[0]] for key, uids in study["candidates"].items()}
    grids: dict[str, ImageGrid] = {}
    for key, source in chosen.items():
        if "grid" not in source.row:
            reason = source.row.get("grid_error", "Unknown grid")
            study["reasons"].append(f"{key}: {reason}")
        else:
            grids[key] = source.row["grid"]
    if study["reasons"]:
        return None
    if option.get("same_grid"):
        try:
            require_same(grids)
        except ValueError as error:
            study["reasons"].append(str(error))
            return None
    # A generic workflow can require prompts or other arguments a scan cannot supply.
    runner = registry.resolve(spec.run)
    arguments = dict(matches[0]["input_arguments"])
    arguments["output_dir"] = "results"
    signature = inspect.signature(runner)
    if "modality" in signature.parameters and "modality" not in arguments:
        modalities = {img["modality"] for opt in options for img in opt["images"].values()}
        if len(modalities) > 1:
            study["reasons"].append("Choose the runner's modality for this acquisition")
            return None
    try:
        signature.bind(**registry.bound_arguments(spec, runner, arguments))
    except TypeError as error:
        study["reasons"].append(f"Additional runner requirements: {error}")
        return None
    selection = _Selection(study, option, chosen)
    if option.get("same_grid") and len(chosen) > 1:
        try:
            with ExitStack() as stack:
                _case_folders(stack, selection, restricted, supervised)
        except (RestrictedPathError, output_runner.OutputBusyError):
            raise
        except (ValueError, OSError, RuntimeError) as error:
            study["reasons"].append(str(error))
            return None
    study["status"] = "ready"
    return selection


def _convert(
    selection: _Selection, stage: Path, target: Path, restricted: RestrictedRoot | None,
    supervised: bool,
) -> dict[str, JsonValue]:
    """Recheck the selected series before conversion and validate published NIfTI grids."""
    from medmlx.grids import check_paths

    convert = output_runner.convert_dicom if supervised else outputs.convert_dicom
    case_id = selection.study["case_id"]
    with TemporaryDirectory(prefix=".case-", dir=stage) as work, ExitStack() as stack:
        files: dict[str, Path] = {}
        folders = _case_folders(stack, selection, restricted, supervised)
        for key, source in selection.sources.items():
            uid = source.row["series_uid"]
            file = Path(work) / f"image-{len(files) + 1}.nii.gz"
            convert(folders[source.folder], file, series_uid=uid, expected_series=source.row)
            files[key] = file
        if selection.option.get("same_grid"):
            check_paths(files)
        Path(work).rename(stage / case_id)
    arguments = inputs.image_arguments(selection.option, {
        key: str(target / case_id / file.name) for key, file in files.items()
    })
    arguments["output_dir"] = str(target / case_id / "results")
    return arguments


def _prepare(
    report: CohortPlan, selected: list[_Selection], output: Path,
    restricted: RestrictedRoot | None, supervised: bool,
) -> None:
    batch = report["execution"] == "run_cohort"
    with new_output_directory(output, restricted) as (stage, target):
        for selection in selected:
            study = selection.study
            try:
                arguments = _convert(selection, stage, target, restricted, supervised)
            except (RestrictedPathError, output_runner.OutputBusyError):
                raise
            except (ValueError, OSError, RuntimeError) as error:
                study["status"] = "failed"
                study["reasons"].append(str(error).replace(str(stage), str(target)))
                continue
            study["status"] = "prepared"
            if batch:
                report["cases"].append({"case_id": study["case_id"], **arguments})
            else:
                report["cases"].append({"model_id": report["model_id"], "arguments": arguments})
        if report["cases"]:
            name = "cases.json" if batch else "runs.json"
            text = json.dumps(report["cases"], indent=2, allow_nan=False) + "\n"
            write_atomic(stage / name, lambda file: file.write_text(text), overwrite=False)
            report["manifest_path"] = str(target / name)


def plan(
    model_id: str, directory: str | Path, output_dir: str | Path | None, *,
    root: str | Path | None = None, restricted: RestrictedRoot | None = None,
    supervised: bool = False,
) -> CohortPlan:
    """Match one installed model against every study, optionally preparing verified inputs."""
    spec = registry.get_model(model_id)
    if spec.input_requirements is None:
        raise ValueError(f"{model_id} has no declared image input requirements")
    options: list[InputOption] = json.loads(spec.input_requirements)
    base = Path.cwd() if root is None else Path(root).expanduser().resolve()
    directory = base / Path(directory).expanduser()
    if restricted is None:
        directory = directory.resolve()
        if not directory.is_dir():
            raise NotADirectoryError(directory)
    report: CohortPlan = {
        "model_id": model_id, "execution": "run_cohort" if spec.cohort else "run_model",
        "counts": {}, "studies": [], "issues": [], "cases": [], "manifest_path": None,
    }
    groups = _inventory(directory, restricted, supervised, report["issues"])
    if not groups and not report["issues"]:
        report["issues"].append("No DICOM studies found")
    counts = Counter(s.row["series_uid"] for sources in groups.values() for s in sources)
    duplicates = {uid for uid, count in counts.items() if count > 1}
    selected: list[_Selection] = []
    for index, uid in enumerate(sorted(groups), 1):
        study: StudyPlan = {
            "case_id": f"case-{index:06}", "study_uid": uid, "status": "review",
            "candidates": {}, "missing": [], "reasons": [],
        }
        report["studies"].append(study)
        selection = _select(
            spec, options, study, groups[uid], duplicates,
            restricted=restricted, supervised=supervised,
        )
        if selection:
            selected.append(selection)
    if output_dir is not None and selected:
        _prepare(report, selected, base / Path(output_dir).expanduser(), restricted, supervised)
    report["counts"] = dict(Counter(row["status"] for row in report["studies"]))
    return report
