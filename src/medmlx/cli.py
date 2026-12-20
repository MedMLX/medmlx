"""The unified MedMLX command for discovery, execution, MCP and conversion."""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Literal, NoReturn, cast

from medmlx_core.declarations import ImageInput
from medmlx_core.files import write_atomic

from medmlx import api, families, outputs
from medmlx.payloads import MAX_COHORT_BATCH_SIZE, JsonValue

DEFAULT_HTTP_PORT = 8765
type OutputFormat = Literal["table", "compact", "json"]
_FORMAT_COMMANDS = frozenset({"models", "packages", "memory", "checkpoints", "setup", "recommend"})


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
        "--series-uid",
        help="Series Instance UID when an image input is a DICOM folder with several series.",
    )
    command.add_argument(
        "--root", type=Path, default=Path.cwd(),
        help="Resolve relative paths against this directory (default: current directory).",
    )


def _preview_window(text: str) -> outputs.PreviewWindow:
    stripped = text.strip()
    if stripped.startswith("["):
        parsed: object = json.loads(stripped, parse_constant=_reject_constant)
        if isinstance(parsed, list) and len(cast(list[object], parsed)) == 2:
            raw = cast(list[object], parsed)
            if all(not isinstance(v, bool) and isinstance(v, int | float) for v in raw):
                return [float(cast(int | float, raw[0])), float(cast(int | float, raw[1]))]
        raise argparse.ArgumentTypeError("window JSON must be [low, high]")
    if "," in stripped:
        parts = stripped.split(",")
        if len(parts) == 2:
            try:
                return [float(parts[0]), float(parts[1])]
            except ValueError as error:
                raise argparse.ArgumentTypeError("window range must be low,high") from error
        raise argparse.ArgumentTypeError("window range must be low,high")
    return stripped


def _add_format_option(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--format",
        choices=("table", "compact", "json"),
        default=None,
        help="Output format (default: table on an interactive terminal, json otherwise).",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="medmlx", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    models = commands.add_parser("models", help="List installed model declarations.")
    models.add_argument("--task")
    models.add_argument("--family", choices=families.FAMILIES)
    models.add_argument("--query", help="Search metadata and declared labels by keyword.")
    models.add_argument("--output-label", help="Match a full label name in any word order.")
    models.add_argument("--cohort", action=argparse.BooleanOptionalAction,
                        help="Filter by support for running cohorts.")
    models.add_argument("--fits-memory", action=argparse.BooleanOptionalAction,
                        help="Filter by whether peak memory fits currently available RAM.")
    models.add_argument("--cached", action=argparse.BooleanOptionalAction,
                        help="Filter by whether automatic weights are cached locally.")
    models.add_argument("--trainable", action=argparse.BooleanOptionalAction,
                        help="Filter by support for training.")
    models.add_argument("--modality", help="Require a declared input modality, e.g. CT.")
    scans = models.add_mutually_exclusive_group()
    scans.add_argument("--available-inputs", type=_available_inputs,
                       help="JSON array of available images, one object per scan.")
    scans.add_argument("--dicom-dir", type=Path,
                       help="Match headers in one DICOM folder by study, without conversion.")
    models.add_argument("--tier", choices=("primary", "specialist", "benchmark"),
                        help="Filter by the tier declared by the model package.")
    models.add_argument(
        "--all", action="store_true",
        help="Include non-human models in the table.",
    )
    _add_format_option(models)

    recommend = commands.add_parser(
        "recommend", help="Recommend installed models for a clinical imaging goal.",
    )
    recommend.add_argument("goal", help="Plain-English clinical imaging goal.")
    recommend.add_argument("--task")
    recommend.add_argument("--modality", help="Require a declared input modality, e.g. CT.")
    recommend.add_argument("--fits-memory", action="store_true",
                           help="Exclude models whose peak exceeds available memory.")
    recommend.add_argument("--cached-only", action="store_true",
                           help="Include only locally cached or weight-free models.")
    recommend.add_argument("--limit", type=int, default=5,
                           help="Maximum recommendations to return (1 to 25, default 5).")
    rec_scans = recommend.add_mutually_exclusive_group()
    rec_scans.add_argument("--available-inputs", type=_available_inputs,
                           help="JSON array of available images, one object per scan.")
    rec_scans.add_argument("--dicom-dir", type=Path,
                           help="Match headers in one DICOM folder by study, without conversion.")
    _add_format_option(recommend)

    checkpoints = commands.add_parser("checkpoints", help="List checkpoint sources; no downloads.")
    checkpoints.add_argument("model_id", nargs="?", help="Show only this model's checkpoints.")
    _add_format_option(checkpoints)
    packages = commands.add_parser("packages", help="Show optional runtime families and versions.")
    _add_format_option(packages)
    commands.add_parser("runtime", help="Probe the MLX Metal runtime.")
    mem = commands.add_parser("memory", help="Show host memory and active MedMLX model runs.")
    _add_format_option(mem)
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
    _add_format_option(setup)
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
    summarize.add_argument("--image", help="Matching 3D NIfTI scan for per-label ROI statistics.")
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
    preview.add_argument("--axis", choices=("axial", "coronal", "sagittal", "orthoview"),
                         default="axial", help="Slice axis or orthoview (default: axial).")
    preview.add_argument("--slice-index", type=int, help="Explicit canonical slice index.")
    preview.add_argument("--montage", type=int, help="Tile 2..25 evenly spaced slices.")
    preview.add_argument("--window", type=_preview_window,
                         help="HU preset (soft_tissue, lung, bone, brain, liver) or low,high.")
    preview.add_argument("--focus-label", type=int, help="Isolate one integer mask label.")
    preview.add_argument("--grid-overlay", action="store_true",
                         help="Draw a millimeter coordinate grid over the preview.")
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
    export_seg = commands.add_parser(
        "export-dicom-seg",
        help="Export a 3D NIfTI label mask as a DICOM Segmentation (.dcm) file.",
    )
    export_seg.add_argument("mask_path", help="3D NIfTI segmentation mask (.nii or .nii.gz).")
    export_seg.add_argument("dicom_dir", help="Folder containing the source DICOM image series.")
    export_seg.add_argument("output_path", help="Destination DICOM SEG path (.dcm).")
    export_seg.add_argument(
        "--series-uid", help="Source Series Instance UID when the folder contains several series.",
    )
    export_seg.add_argument(
        "--model-id", help="Model ID supplying declared label names and algorithm metadata.",
    )
    export_seg.add_argument(
        "--series-description", help="SeriesDescription written to the exported DICOM SEG.",
    )
    export_seg.add_argument(
        "--algorithm-type",
        choices=("AUTOMATIC", "SEMIAUTOMATIC", "MANUAL"),
        help="DICOM SegmentAlgorithmType (defaults to AUTOMATIC with --model-id, MANUAL without).",
    )
    export_seg.add_argument(
        "--root", type=Path, default=Path.cwd(),
        help="Resolve relative paths against this directory (default: current directory).",
    )
    serve = commands.add_parser(
        "serve",
        help="Serve MCP on stdio or loopback streamable HTTP (requires the mcp extra).",
    )
    serve.add_argument("--root", type=Path, default=Path.cwd())
    serve.add_argument(
        "--restrict-root", action="store_true",
        help="Reject path arguments, outputs included, that resolve outside the root.",
    )
    serve.add_argument(
        "--http",
        action="store_true",
        help="Serve streamable HTTP at http://127.0.0.1:PORT/mcp instead of stdio, "
             "so long jobs and sessions survive client disconnects.",
    )
    serve.add_argument(
        "--port",
        type=int,
        default=DEFAULT_HTTP_PORT,
        help=f"Loopback port for --http (default: {DEFAULT_HTTP_PORT}).",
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


def _serve(
    root: Path, *, restrict: bool = False, http: bool = False, port: int = DEFAULT_HTTP_PORT,
) -> int:
    """Serve MCP over stdio or loopback streamable HTTP; ``root`` is the workers' cwd.

    ``restrict`` rejects path arguments that resolve outside ``root``. When ``http``
    is set, binds strictly to ``127.0.0.1`` so the SDK enforces localhost Host/Origin
    headers and long-running jobs survive client disconnects.

    Raises:
        NotADirectoryError: ``root`` is not an existing directory.
        ValueError: ``port`` is outside 1..65535.
        ImportError: The optional ``mcp`` package is not installed.
    """
    if not root.is_dir():
        raise NotADirectoryError(root)
    if http and not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    try:
        version("mcp")
    except PackageNotFoundError as error:
        raise ImportError(
            "MCP is optional; install it with uv sync --locked --extra mcp"
        ) from error
    from medmlx.server import build_server

    server = build_server(root, restrict_paths=restrict)
    if http:
        # Loopback only, with no option to widen it: the SDK enforces localhost
        # Host/Origin headers against DNS-rebinding requests from web pages.
        asyncio.run(
            server.run_streamable_http_async(
                host="127.0.0.1", port=port, stateless_http=True,
            )
        )
    else:
        server.run("stdio")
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
                fits_memory=options.fits_memory, cached=options.cached,
                trainable=options.trainable, tier=options.tier,
            )
            return payload, int(bool(payload["discovery_errors"]))
        case "recommend":
            rec = api.recommend_models(
                options.goal,
                modality=options.modality,
                available_inputs=options.available_inputs,
                dicom_series=(outputs.list_dicom_series(options.dicom_dir)
                              if options.dicom_dir is not None else None),
                task=options.task,
                fits_memory=options.fits_memory,
                cached_only=options.cached_only,
                limit=options.limit,
            )
            return rec, int(bool(rec["discovery_errors"]))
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
            check = api.check_run_arguments(
                options.model_id, arguments, root=options.root, series_uid=options.series_uid,
            )
            return check, int(check["run_ready"] is False)
        case "run":
            arguments = _arguments(options.model_id, options.arguments, options.pairs)
            with api.start_run(
                options.model_id, arguments, root=options.root, series_uid=options.series_uid,
            ) as model_run:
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
                image_path=options.image,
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
                axis=options.axis, slice_index=options.slice_index, montage=options.montage,
                window=options.window, focus_label=options.focus_label,
                grid_overlay=options.grid_overlay,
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
        case "export-dicom-seg":
            return api.export_dicom_seg(
                options.mask_path,
                options.dicom_dir,
                options.output_path,
                series_uid=options.series_uid,
                model_id=options.model_id,
                series_description=options.series_description,
                algorithm_type=options.algorithm_type,
                root=options.root,
            ), 0
        case "serve":
            return None, _serve(
                options.root, restrict=options.restrict_root,
                http=options.http, port=options.port,
            )
        case "convert":
            return None, _convert(options.recipe, options.recipe_arguments)
        case _:
            raise ValueError(f"Unknown command {options.command!r}")


def _truncate(text: str, width: int) -> str:
    single = " ".join(text.split())
    return single if len(single) <= width else single[: max(1, width - 1)] + "…"


def _align_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [len(header) for header in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))
    header_line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)).rstrip()
    rule_line = "  ".join("-" * widths[i] for i in range(len(headers))).rstrip()
    body = [
        "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip()
        for row in rows
    ]
    return "\n".join([header_line, rule_line, *body])


def _format_output(
    command: str,
    payload: object,
    mode: OutputFormat,
    *,
    show_all_models: bool = False,
) -> str:
    """Render one command's payload as JSON, an aligned table, or tab-separated lines.

    Keep the API order in every format. The default table shows human models.
    """
    if mode == "json" or command not in _FORMAT_COMMANDS:
        return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    compact = mode == "compact"
    if command == "models":
        data = cast(Mapping[str, object], payload)
        all_models = cast(list[Mapping[str, object]], data["models"])
        models = all_models
        hidden_count = 0
        if not compact and not show_all_models:
            models = [m for m in all_models if m.get("species", "human") == "human"]
            hidden_count = len(all_models) - len(models)
        if compact:
            return "\n".join(
                f"{m['id']}\t{m['task']}\t{m.get('family') or '-'}\t"
                f"{_truncate(str(m.get('summary') or m['label']), 64)}"
                for m in models
            )
        rows = [
            [
                str(m["id"]),
                str(m["task"]),
                str(m.get("family") or "-"),
                "yes" if m.get("cohort") else "no",
                _truncate(str(m.get("summary") or m["label"]), 60),
            ]
            for m in models
        ]
        out = _align_table(("ID", "TASK", "FAMILY", "COHORT", "SUMMARY"), rows)
        if hidden_count:
            out += (
                f"\nHidden non-human models: {hidden_count}. "
                f"Run `medmlx models --all` for all {len(all_models)}."
            )
        errors = cast(list[object], data.get("discovery_errors", []))
        if errors:
            out += f"\n({len(errors)} discovery error(s))"
        return out
    if command == "recommend":
        data = cast(Mapping[str, object], payload)
        recs = cast(list[Mapping[str, object]], data["recommendations"])
        if compact:
            return "\n".join(
                f"{idx}\t{r['id']}\t{r['task']}\t"
                f"{r['peak_memory_gb'] if r['peak_memory_gb'] is not None else '-'}\t"
                f"{'; '.join(cast(list[str], r['reasons']))}"
                for idx, r in enumerate(recs, 1)
            )
        rows = [
            [
                str(idx),
                str(r["id"]),
                str(r["task"]),
                (
                    f"{r['peak_memory_gb']:.1f}"
                    if isinstance(r["peak_memory_gb"], int | float) else "-"
                ),
                "yes" if r["weights_cached"] else "no",
                _truncate("; ".join(cast(list[str], r["reasons"])), 52),
            ]
            for idx, r in enumerate(recs, 1)
        ]
        return _align_table(("RANK", "ID", "TASK", "PEAK GB", "CACHED", "WHY"), rows)
    if command == "packages":
        data = cast(Mapping[str, object], payload)
        families = cast(list[Mapping[str, object]], data["families"])
        rows = [
            [
                str(family["name"]),
                str(pkg["name"]),
                str(pkg["version"] or "-"),
                ", ".join(cast(list[str], pkg["models"])) or "-",
            ]
            for family in families
            for pkg in cast(list[Mapping[str, object]], family["packages"])
        ]
        if compact:
            return "\n".join("\t".join(row) for row in rows)
        return _align_table(("FAMILY", "PACKAGE", "VERSION", "MODELS"), rows)
    if command == "memory":
        data = cast(Mapping[str, object], payload)
        runs = cast(list[Mapping[str, object]], data["active_runs"])
        summary_line = (
            f"total_gb={data['total_gb']} available_gb={data['available_gb']} "
            f"max_runs={data['max_runs']} active={len(runs)}"
        )
        if compact:
            lines = [summary_line]
            for run in runs:
                lines.append(
                    f"{run['job_id']}\t{run['model_id']}\t{run['pid']}\t"
                    f"{run.get('effective_peak_memory_gb') or '-'}"
                )
            return "\n".join(lines)
        header = (
            f"Memory: {data['available_gb']} GB available / {data['total_gb']} GB total "
            f"(max_runs={data['max_runs']})"
        )
        if not runs:
            return f"{header}\nNo active runs."
        rows = [
            [
                str(run["job_id"]),
                str(run["model_id"]),
                str(run["pid"] or "-"),
                str(run.get("effective_peak_memory_gb") or "-"),
                str(run["started_at"]),
            ]
            for run in runs
        ]
        return f"{header}\n" + _align_table(("JOB", "MODEL", "PID", "PEAK GB", "STARTED"), rows)
    if command == "checkpoints":
        data = cast(Mapping[str, object], payload)
        items = cast(list[Mapping[str, object]], data["checkpoints"])
        rows = [
            [
                str(item["id"]),
                str(item["model_id"]),
                str(item["dataset"]),
                "yes" if item["runner_installed"] else "no",
                ", ".join(cast(list[str], item["input_channels"])),
            ]
            for item in items
        ]
        if compact:
            return "\n".join("\t".join(row) for row in rows)
        return _align_table(("ID", "MODEL", "DATASET", "INSTALLED", "CHANNELS"), rows)
    if command == "setup":
        if isinstance(payload, list):
            plans = cast(list[Mapping[str, object]], payload)
            rows = [
                [
                    str(p["model_id"]),
                    "yes" if p["supported"] else "no",
                    "-" if p["cached"] is None else ("yes" if p["cached"] else "no"),
                    "yes" if p["runtime_installed"] else "no",
                    str(p["source_url"] or "-"),
                ]
                for p in plans
            ]
            if compact:
                return "\n".join("\t".join(row) for row in rows)
            return _align_table(("MODEL", "SUPPORTED", "CACHED", "RUNTIME", "SOURCE"), rows)
        if isinstance(payload, Mapping):
            data = cast(Mapping[str, object], payload)
            if "model_id" in data and "supported" in data:
                row = [
                    str(data["model_id"]),
                    "yes" if data["supported"] else "no",
                    "-" if data["cached"] is None else ("yes" if data["cached"] else "no"),
                    "yes" if data["runtime_installed"] else "no",
                    str(data["source_url"] or "-"),
                ]
                return "\t".join(row) if compact else _align_table(
                    ("MODEL", "SUPPORTED", "CACHED", "RUNTIME", "SOURCE"), [row],
                )
            if "models" in data and "complete" in data:
                models = cast(list[Mapping[str, object]], data["models"])
                rows = [
                    [
                        str(m["model_id"]),
                        str(m.get("revision") or "-")[:12],
                        json.dumps(m.get("arguments", {}), sort_keys=True),
                    ]
                    for m in models
                ]
                if compact:
                    return "\n".join("\t".join(row) for row in rows)
                return _align_table(("MODEL", "REVISION", "ARGUMENTS"), rows)
            rows = [[str(k), str(v)] for k, v in sorted(data.items())]
            if compact:
                return "\n".join("\t".join(row) for row in rows)
            return _align_table(("ARGUMENT", "PATH"), rows)
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)


def _output_format(options: argparse.Namespace) -> OutputFormat:
    selected = cast(OutputFormat | None, getattr(options, "format", None))
    if selected is not None:
        return selected
    if options.command in _FORMAT_COMMANDS and sys.stdout.isatty():
        return "table"
    return "json"


def main(argv: list[str] | None = None) -> int:
    """Execute one action, printing JSON or table results and returning nonzero on failure.

    Results are printed to stdout as indented JSON with sorted keys (or formatted
    tables/compact lines for supported commands via ``--format`` or interactive TTY).
    The exit code is 0 on success and 1 when the action raises ``OSError``,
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
        show_all_models = options.command == "models" and bool(
            options.all or options.query or options.output_label
        )
        print(
            _format_output(
                options.command,
                payload,
                _output_format(options),
                show_all_models=show_all_models,
            )
        )
    return code


if __name__ == "__main__":
    sys.exit(main())
