"""The unified MedMLX command for discovery, execution, MCP and conversion."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import NoReturn, cast

from medmlx_core.declarations import ImageInput
from medmlx_core.files import write_atomic

from medmlx import api, outputs
from medmlx.payloads import MAX_COHORT_BATCH_SIZE, JsonValue


def _reject_constant(value: str) -> NoReturn:
    raise ValueError(f"Run arguments require finite JSON numbers, found {value}")


def read_arguments(path: Path) -> dict[str, JsonValue]:
    """Read a finite JSON object containing one model runner's keyword arguments.

    Raises:
        OSError: The file cannot be read.
        ValueError: The text is not JSON, is not an object, or contains ``NaN``,
            ``Infinity`` or a number too large for a finite float.
    """
    value: object = json.loads(path.read_text(), parse_constant=_reject_constant)
    if not isinstance(value, dict):
        raise ValueError("Run arguments must be a JSON object")
    # JSON exponents such as 1e400 can overflow without invoking parse_constant.
    json.dumps(value, allow_nan=False)
    return cast(dict[str, JsonValue], value)


def read_cases(path: Path) -> list[dict[str, JsonValue]]:
    """Read a finite JSON array of cohort case argument objects."""
    value: object = json.loads(path.read_text(), parse_constant=_reject_constant)
    if not isinstance(value, list) or not all(
        isinstance(item, dict) for item in cast(list[object], value)
    ):
        raise ValueError("Cohort cases must be a JSON array of objects")
    json.dumps(value, allow_nan=False)
    return cast(list[dict[str, JsonValue]], value)


def _available_inputs(text: str) -> list[ImageInput]:
    value: object = json.loads(text)
    if not isinstance(value, list):
        raise argparse.ArgumentTypeError("expected a JSON array of image descriptions")
    return cast(list[ImageInput], value)


def _preview_destination(output: Path, root: Path) -> Path:
    candidate = output.expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    return (root.expanduser().resolve() / candidate).resolve()


def inline_arguments(model_id: str, pairs: list[str]) -> dict[str, JsonValue]:
    """Parse ``KEY=VALUE`` and ``KEY:=JSON`` pairs into one runner's keyword arguments.

    ``KEY=VALUE`` converts ``VALUE`` to the type ``KEY`` declares (see
    ``api.text_arguments``); ``KEY:=JSON`` passes a finite JSON value unchanged,
    for lists, mappings, ``null`` and ambiguous unions.

    Raises:
        LookupError: ``model_id`` is not a discovered model.
        ValueError: A pair is malformed or repeated, a name is not a declared
            argument, a text value does not convert, or JSON is invalid or
            non-finite.
    """
    text: dict[str, str] = {}
    literal: dict[str, JsonValue] = {}
    for pair in pairs:
        name, separator, value = pair.partition("=")
        is_json = name.endswith(":")
        name = name.removesuffix(":")
        if not separator or not name.isidentifier():
            raise ValueError(f"Expected KEY=VALUE or KEY:=JSON, got {pair!r}")
        if name in text or name in literal:
            raise ValueError(f"Argument {name!r} is given more than once")
        if not is_json:
            text[name] = value
            continue
        try:
            literal[name] = json.loads(value, parse_constant=_reject_constant)
            json.dumps(literal[name], allow_nan=False)
        except ValueError as error:
            raise ValueError(f"Argument {name!r} is not finite JSON: {error}") from None
    return {**api.text_arguments(model_id, text), **literal}


def _arguments(model_id: str, path: Path | None, pairs: list[str]) -> dict[str, JsonValue]:
    """Merge an ``--arguments`` file with inline pairs; pairs replace file entries."""
    return {
        **({} if path is None else read_arguments(path)),
        **inline_arguments(model_id, pairs),
    }


def _add_argument_options(command: argparse.ArgumentParser, help_file: str) -> None:
    command.add_argument("model_id")
    command.add_argument(
        "pairs", nargs="*", metavar="KEY=VALUE",
        help="Runner argument; values take the declared type. Use KEY:=JSON for lists, "
             "objects and null. See medmlx describe MODEL for the names.",
    )
    command.add_argument("--arguments", type=Path, help=help_file)
    command.add_argument(
        "--root", type=Path, default=Path.cwd(),
        help="Resolve relative paths against this directory (default: current directory).",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="medmlx", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    models = commands.add_parser("models", help="List installed model declarations.")
    models.add_argument("--task")
    models.add_argument("--family", choices=("segment", "generate", "vision"))
    models.add_argument("--query", help="Search metadata and declared labels by keyword.")
    models.add_argument("--output-label", help="Match a full label name in any word order.")
    models.add_argument("--cohort", action=argparse.BooleanOptionalAction,
                        help="Filter by support for running cohorts.")
    models.add_argument("--modality", help="Require a declared input modality, e.g. CT.")
    scans = models.add_mutually_exclusive_group()
    scans.add_argument("--available-inputs", type=_available_inputs,
                       help="JSON array of available images, one object per scan.")
    scans.add_argument("--dicom-dir", type=Path,
                       help="Match headers in one DICOM folder by study, without conversion.")
    checkpoints = commands.add_parser("checkpoints", help="List checkpoint sources; no downloads.")
    checkpoints.add_argument("model_id", nargs="?", help="Show only this model's checkpoints.")
    commands.add_parser("packages", help="Show optional runtime families and versions.")
    commands.add_parser("runtime", help="Probe the MLX Metal runtime.")
    commands.add_parser("memory", help="Show host memory and active MedMLX model runs.")
    describe = commands.add_parser("describe", help="Show a runner's keyword arguments.")
    describe.add_argument("model_id")
    ready = commands.add_parser("readiness", help="Check models are installed and Metal works.")
    ready.add_argument("model_ids", nargs="*")
    check = commands.add_parser(
        "check", help="Check one run's arguments, paths and weights without running it.",
    )
    _add_argument_options(check, "JSON keyword-argument file; inline pairs override it.")
    setup = commands.add_parser(
        "setup", help="Optionally pre-download model weights for offline use.",
    )
    setup.add_argument(
        "model_id",
        nargs="?",
        help="Installed model ID. Omit to list models; normal runs download automatically.",
    )
    setup.add_argument("--all", action="store_true", help="Pre-download every installed model.")
    setup.add_argument("--refresh", action="store_true", help="Update or repair cached weights.")
    setup.add_argument(
        "--plan", action="store_true", help="Describe setup without changing anything.",
    )
    setup.add_argument("--progress", action="store_true", help="Stream JSON progress on stderr.")
    run = commands.add_parser("run", help="Run a model and wait for its result.")
    _add_argument_options(run, "JSON keyword-argument file; inline pairs override it.")
    train = commands.add_parser("train", help="Train a model. Ctrl-C requests a checkpointed stop.")
    train.add_argument("model_id")
    train.add_argument("--arguments", required=True, type=Path, help="Trainer arguments as JSON.")
    train.add_argument("--root", type=Path, default=Path.cwd(), help="Base for relative paths.")
    train.add_argument("--resume", action="store_true", help="Resume the saved training run.")
    for action, description in (
        ("discover-cohort", "Check nested DICOM studies for model inputs without writing files."),
        ("prepare-cohort", "Convert eligible studies and write a case list without inference."),
    ):
        plan = commands.add_parser(action, help=description)
        plan.add_argument("model_id")
        plan.add_argument("directory", type=Path, help="Root folder of the DICOM studies.")
        if action == "prepare-cohort":
            plan.add_argument("output_dir", type=Path, help="New directory for converted inputs.")
        plan.add_argument("--root", type=Path, default=Path.cwd(), help="Base for relative paths.")
    qc = commands.add_parser("qc-cohort", help="Check 3D masks and save flagged overlays.")
    qc.add_argument("--cases", type=Path, required=True, help="JSON case list.")
    qc.add_argument("--output-dir", type=Path, required=True, help="New QC report directory.")
    qc.add_argument("--job", type=Path, help="Completed cohort job JSON for the original cases.")
    qc.add_argument("--role", default="mask", help="Segmentation role in the job outputs.")
    qc.add_argument("--channel", help="Reference channel in image_paths.")
    qc.add_argument("--rules", type=Path, help="JSON array of per-label QC rules.")
    qc.add_argument("--allow-empty", action="store_true", help="Allow background-only masks.")
    qc.add_argument("--root", type=Path, default=Path.cwd(), help="Base for inputs and reports.")
    cohort = commands.add_parser(
        "cohort", help="Run all cases and exit 1 if any case fails.",
    )
    cohort.add_argument("model_id")
    cohort.add_argument(
        "--cases", type=Path, required=True, help="JSON array of per-case argument objects.",
    )
    cohort.add_argument(
        "--preparation", type=Path, help="Optional JSON object of load_model arguments.",
    )
    cohort.add_argument("--batch-size", type=int, default=MAX_COHORT_BATCH_SIZE,
                        help="Cases per model load, from 1 to %(default)s (default %(default)s).")
    cohort.add_argument("--checkpoint-dir", help="Save a record after each case under this path.")
    cohort.add_argument("--resume", action="store_true", help="Run unfinished cases.")
    cohort.add_argument("--retry-failed", action="store_true",
                        help="Resume and retry saved failures once.")
    cohort.add_argument("--csv", help="Write one row per case to this CSV file.")
    cohort.add_argument("--progress", action="store_true", help="Stream JSON progress on stderr.")
    cohort.add_argument(
        "--root", type=Path, default=Path.cwd(),
        help="Resolve relative paths against this directory (default: current directory).",
    )
    summarize = commands.add_parser(
        "summarize", help="Summarize a NIfTI volume or count pixels in a PNG mask.",
    )
    summarize.add_argument("path", help="NIfTI volume or PNG mask.")
    summarize.add_argument("--model-id", help="Model ID supplying declared label names.")
    summarize.add_argument(
        "--root", type=Path, default=Path.cwd(),
        help="Resolve relative paths against this directory (default: current directory).",
    )
    preview = commands.add_parser(
        "preview", help="Preview a NIfTI slice or PNG mask and print its summary.",
    )
    preview.add_argument("path", help="NIfTI volume or PNG mask.")
    preview.add_argument("--output", type=Path, required=True, help="Destination PNG path.")
    preview.add_argument("--image", help="Matching NIfTI scan or PNG/JPEG source frame.")
    preview.add_argument("--model-id", help="Model ID supplying declared label names.")
    preview.add_argument("--overwrite", action="store_true", help="Replace an existing PNG.")
    preview.add_argument(
        "--root", type=Path, default=Path.cwd(),
        help="Resolve relative paths against this directory (default: current directory).",
    )
    for command in (summarize, preview):
        command.add_argument(
            "--frame", type=int, default=0, help="Zero-based NIfTI frame (default 0).",
        )
    dicom_series = commands.add_parser(
        "dicom-series", help="List the DICOM series in a directory.",
    )
    dicom_series.add_argument("directory", help="Folder containing DICOM files.")
    dicom_series.add_argument(
        "--root", type=Path, default=Path.cwd(),
        help="Resolve relative paths against this directory (default: current directory).",
    )
    convert_dicom = commands.add_parser(
        "convert-dicom", help="Convert one DICOM image series to NIfTI (.nii.gz).",
    )
    convert_dicom.add_argument("directory", help="Folder containing DICOM files.")
    convert_dicom.add_argument("output_path", help="Destination NIfTI path (.nii or .nii.gz).")
    convert_dicom.add_argument(
        "--series-uid", help="Series Instance UID when the folder contains several series.",
    )
    convert_dicom.add_argument(
        "--root", type=Path, default=Path.cwd(),
        help="Resolve relative paths against this directory (default: current directory).",
    )
    serve = commands.add_parser("serve", help="Serve MCP on stdio (requires the mcp extra).")
    serve.add_argument("--root", type=Path, default=Path.cwd())
    serve.add_argument(
        "--restrict-root", action="store_true",
        help="Reject path arguments, outputs included, that resolve outside the root.",
    )
    convert = commands.add_parser("convert", help="Run a source-checkout conversion recipe.")
    convert.add_argument("recipe")
    convert.add_argument("recipe_arguments", nargs=argparse.REMAINDER)
    return parser


def _convert(recipe: str, arguments: list[str]) -> int:
    """Run ``conversion/recipes/<recipe>/export.py`` and return its exit code.

    The recipe runs through ``conversion/environment/setup.sh --run`` with
    ``conversion/`` as the working directory, in the conda environment that
    ``make env-convert`` created. Nothing is installed or synced here, and a
    missing environment makes the script fail. A leading ``--`` in
    ``arguments`` is dropped before the rest is passed to the recipe.

    Raises:
        FileNotFoundError: This is not a source checkout containing ``conversion/``.
        ValueError: ``recipe`` is not a directory under ``conversion/recipes``.
    """
    conversion = Path(__file__).resolve().parents[2] / "conversion"
    if not (conversion / "environment/setup.sh").is_file():
        raise FileNotFoundError(
            "Conversion requires the MedMLX source checkout and make env-convert"
        )
    recipes = {path.parent.name: path for path in (conversion / "recipes").glob("*/export.py")}
    if recipe not in recipes:
        raise ValueError(
            f"Unknown conversion recipe {recipe!r}; choose: {', '.join(sorted(recipes))}"
        )
    if arguments[:1] == ["--"]:
        arguments = arguments[1:]
    return subprocess.run(
        [
            "bash",
            str(conversion / "environment/setup.sh"),
            "--run",
            "python",
            str(recipes[recipe]),
            *arguments,
        ],
        cwd=conversion,
        check=False,
    ).returncode


def _serve(root: Path, *, restrict: bool = False) -> int:
    """Serve MCP on stdio until the client disconnects; ``root`` is the workers' cwd.

    ``restrict`` rejects path arguments that resolve outside ``root``.

    Raises:
        NotADirectoryError: ``root`` is not an existing directory.
        ImportError: The optional ``mcp`` package is not installed.
    """
    if not root.is_dir():
        raise NotADirectoryError(root)
    try:
        version("mcp")
    except PackageNotFoundError as error:
        raise ImportError(
            "MCP is optional; install it with uv sync --locked --extra mcp"
        ) from error
    from medmlx.server import build_server

    build_server(root, restrict_paths=restrict).run("stdio")
    return 0


def _execute(options: argparse.Namespace) -> tuple[object, int]:
    """Dispatch one parsed command and return its JSON payload and exit code.

    ``models`` still returns its payload when some entry points failed to load,
    but with exit code 1 so scripts notice the ``discovery_errors``; ``setup
    --all`` likewise returns its per-model ``errors`` with exit code 1.
    """
    match options.command:
        case "setup":
            if options.all and options.model_id is not None:
                raise ValueError("Choose one model ID or --all")
            if options.refresh and options.model_id is None and not options.all:
                raise ValueError("Use --refresh with a model ID or --all")
            if options.plan or (options.model_id is None and not options.all):
                if options.model_id is None:
                    return api.list_setup_plans(), 0
                return api.setup_plan(options.model_id), 0
            def progress(message: str) -> None:
                if options.progress:
                    print(json.dumps({"message": message}), file=sys.stderr, flush=True)
            def download_progress(event: api.DownloadProgress) -> None:
                print(json.dumps(event), file=sys.stderr, flush=True)
            if options.all:
                result = api.setup_all(
                    progress=progress, refresh=options.refresh,
                    download_progress=download_progress if options.progress else None,
                )
                return result, 0 if result["complete"] else 1
            assert options.model_id is not None
            return api.setup_model(
                options.model_id, progress=progress, refresh=options.refresh,
                download_progress=download_progress if options.progress else None,
            )["arguments"], 0
        case "models":
            payload = api.list_models(
                options.task, options.family, query=options.query,
                output_label=options.output_label, cohort=options.cohort,
                modality=options.modality, available_inputs=options.available_inputs,
                dicom_series=(outputs.list_dicom_series(options.dicom_dir)
                              if options.dicom_dir is not None else None),
            )
            return payload, int(bool(payload["discovery_errors"]))
        case "discover-cohort":
            plan = api.discover_cohort(options.model_id, options.directory, root=options.root)
            return plan, int(bool(plan["issues"]))
        case "prepare-cohort":
            plan = api.prepare_cohort(
                options.model_id, options.directory, options.output_dir, root=options.root,
            )
            failed = plan["issues"] or not plan["cases"] or plan["counts"].get("failed")
            return plan, int(bool(failed))
        case "checkpoints":
            return api.list_checkpoints(options.model_id), 0
        case "packages":
            return api.list_packages(), 0
        case "runtime":
            return api.runtime_info(), 0
        case "memory":
            return api.memory_status(), 0
        case "describe":
            return api.describe_model(options.model_id), 0
        case "readiness":
            return api.model_readiness(options.model_ids), 0
        case "check":
            arguments = _arguments(options.model_id, options.arguments, options.pairs)
            check = api.check_run_arguments(options.model_id, arguments, root=options.root)
            return check, int(check["run_ready"] is False)
        case "run":
            arguments = _arguments(options.model_id, options.arguments, options.pairs)
            with api.start_run(options.model_id, arguments, root=options.root) as model_run:
                return model_run.wait().job, 0
        case "train":
            arguments = read_arguments(options.arguments)
            if options.resume:
                arguments["resume"] = True
            with api.start_training(options.model_id, arguments, root=options.root) as training:
                try:
                    for event in training.progress():
                        print(json.dumps(event), file=sys.stderr, flush=True)
                    return training.wait().job, 0
                except KeyboardInterrupt:
                    training.request_stop()
                    print("Stop requested. Waiting for the trainer.", file=sys.stderr, flush=True)
                    return training.wait().job, 130
        case "qc-cohort":
            report = api.qc_cohort(
                read_cases(options.cases), options.output_dir,
                job=read_arguments(options.job) if options.job else None,
                channel=options.channel, role=options.role, allow_empty=options.allow_empty,
                rules=read_cases(options.rules) if options.rules else (), root=options.root,
            )
            return report, int(bool(report["counts"].get("failed")))
        case "cohort":
            preparation = (
                {} if options.preparation is None else read_arguments(options.preparation)
            )
            cases = read_cases(options.cases)
            with api.start_cohort(
                options.model_id, preparation=preparation, cases=cases, root=options.root,
                batch_size=options.batch_size, checkpoint_dir=options.checkpoint_dir,
                resume=options.resume, retry_failed=options.retry_failed, csv_path=options.csv,
            ) as model_run:
                if options.progress:
                    for event in model_run.progress():
                        print(json.dumps(event), file=sys.stderr, flush=True)
                completed = model_run.wait()
                return completed.job, int(any(not case.ok for case in completed.cases))
        case "summarize":
            return api.summarize_output(
                options.path, model_id=options.model_id, root=options.root, frame=options.frame,
            ), 0
        case "preview":
            destination = _preview_destination(options.output, options.root)
            if destination.exists() and not options.overwrite:
                raise FileExistsError(
                    f"Output exists: {destination}; pass --overwrite to replace it"
                )
            png, summary = api.preview_with_summary(
                options.path, model_id=options.model_id, image_path=options.image,
                frame=options.frame, root=options.root,
            )
            write_atomic(
                destination,
                lambda tmp: tmp.write_bytes(png),
                overwrite=options.overwrite,
            )
            return {"output_path": destination.as_posix(), "summary": summary}, 0
        case "dicom-series":
            return {
                "series": outputs.list_dicom_series(options.directory, root=options.root),
            }, 0
        case "convert-dicom":
            return outputs.convert_dicom(
                options.directory,
                options.output_path,
                series_uid=options.series_uid,
                root=options.root,
            ), 0
        case "serve":
            return None, _serve(options.root, restrict=options.restrict_root)
        case "convert":
            return None, _convert(options.recipe, options.recipe_arguments)
        case _:
            raise ValueError(f"Unknown command {options.command!r}")


def main(argv: list[str] | None = None) -> int:
    """Execute one action, printing JSON results and returning nonzero on failure.

    Results are printed to stdout as indented JSON with sorted keys. The exit
    code is 0 on success and 1 when the action raises ``OSError``,
    ``ValueError``, ``LookupError``, ``RuntimeError`` or ``ImportError`` (the
    message goes to stderr as ``medmlx: <message>``). ``convert`` returns the
    recipe's own exit code. Invalid command-line syntax exits with status 2
    through ``argparse``.
    """
    parser = _parser()
    options, extra = parser.parse_known_args(argv)
    if extra:
        # argparse fills the positional pairs before the first option, so
        # ``run`` and ``check`` pairs written after an option arrive here.
        if options.command not in ("run", "check") or any(i.startswith("-") for i in extra):
            parser.error(f"unrecognized arguments: {' '.join(extra)}")
        options.pairs.extend(extra)
    try:
        payload, code = _execute(options)
    except (OSError, ValueError, LookupError, RuntimeError, ImportError) as error:
        print(f"medmlx: {error}", file=sys.stderr)
        return 1
    if payload is not None:
        print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
