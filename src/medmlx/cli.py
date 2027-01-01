"""The unified MedMLX command for discovery, execution, MCP and conversion."""

from __future__ import annotations

import argparse
import asyncio
import errno
import json
import os
import re
import secrets
import stat
import subprocess
import sys
from collections.abc import Mapping, Sequence
from contextlib import suppress
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal, NoReturn, cast

from medmlx_core.declarations import ImageInput
from medmlx_core.files import write_atomic

from medmlx import api, families, outputs, registry
from medmlx._json import error_text
from medmlx.diagnostics import DoctorReport
from medmlx.payloads import MAX_COHORT_BATCH_SIZE, JsonValue

DEFAULT_HTTP_PORT = 8766
type OutputFormat = Literal["table", "compact", "json"]
_FORMAT_COMMANDS = frozenset({
    "models", "packages", "memory", "checkpoints", "setup", "recommend", "doctor",
    "run", "describe", "check", "summarize", "demo",
})
_DEMO_CT_URL = (
    "https://raw.githubusercontent.com/wasserth/TotalSegmentator/"
    "d89e47f73d24f5fba732a715aeb6fdc0ae34526b/tests/reference_files/example_ct_sm.nii.gz"
)
_NEGATIVE_WINDOW_RE = re.compile(r"^-\d+(?:\.\d+)?,-?\d+(?:\.\d+)?$")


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


def inline_arguments(model_id: str | None, pairs: list[str]) -> dict[str, JsonValue]:
    """Parse ``KEY=VALUE`` and ``KEY:=JSON`` pairs into one runner's keyword arguments.

    Without ``model_id``, every ``KEY=VALUE`` stays text and any name is accepted.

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
    return {**(text if model_id is None else api.text_arguments(model_id, text)), **literal}


def _arguments(model_id: str, path: Path | None, pairs: list[str]) -> dict[str, JsonValue]:
    """Merge an ``--arguments`` file with inline pairs; pairs replace file entries."""
    return {
        **({} if path is None else read_arguments(path)),
        **inline_arguments(model_id, pairs),
    }


def _add_root_option(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--root", type=Path, default=Path.cwd(),
        help="Resolve relative paths against this directory (default: current directory).",
    )


def _add_scan_options(command: argparse.ArgumentParser) -> None:
    scans = command.add_mutually_exclusive_group()
    scans.add_argument("--available-inputs", type=_available_inputs,
                       help="JSON array of available images, one object per scan.")
    scans.add_argument("--dicom-dir", type=Path,
                       help="Match headers in a DICOM folder and its subfolders by study.")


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
    _add_root_option(command)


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
    _add_scan_options(models)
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
    _add_scan_options(recommend)
    _add_format_option(recommend)

    checkpoints = commands.add_parser("checkpoints", help="List checkpoint sources; no downloads.")
    checkpoints.add_argument("model_id", nargs="?", help="Show only this model's checkpoints.")
    _add_format_option(checkpoints)
    packages = commands.add_parser("packages", help="Show optional runtime families and versions.")
    _add_format_option(packages)
    commands.add_parser("runtime", help="Probe the MLX Metal runtime.")
    doctor = commands.add_parser(
        "doctor", help="Check installation, Metal, memory and cached weights without inference.",
    )
    doctor.add_argument("model_id", nargs="?", help="Check one model or optional workflow.")
    _add_format_option(doctor)
    mem = commands.add_parser("memory", help="Show host memory and active MedMLX model runs.")
    _add_format_option(mem)
    describe = commands.add_parser("describe", help="Show a runner's keyword arguments.")
    describe.add_argument("model_id")
    _add_format_option(describe)
    ready = commands.add_parser("readiness", help="Check models are installed and Metal works.")
    ready.add_argument("model_ids", nargs="*")
    ready.add_argument("--limit", type=int, default=None,
                       help="Maximum model rows to return (default: all).")
    ready.add_argument("--offset", type=int, default=0,
                       help="Pagination offset into readiness rows (default 0).")
    ready.add_argument("--only-unready", action="store_true",
                       help="Include only models whose runtime is not ready.")
    check = commands.add_parser(
        "check", help="Check one run's arguments, paths and weights without running it.",
    )
    _add_argument_options(check, "JSON keyword-argument file; inline pairs override it.")
    _add_format_option(check)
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
    run.add_argument("--progress", action="store_true",
                     help="Stream live progress to stderr (automatic on an interactive terminal).")
    _add_format_option(run)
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
    cases = commands.add_parser(
        "cases", help="List one case for each file that fits a {case} pattern, as cohort JSON.",
    )
    cases.add_argument(
        "pairs", nargs="+", metavar="KEY=VALUE",
        help="Arguments of one run with {case} in place of the case name, such as "
             "image_path=scans/{case}.nii.gz output_dir=results/{case}.",
    )
    cases.add_argument("--model", help="Check argument names and types against this model.")
    cases.add_argument("--skip-incomplete", action="store_true",
                       help="Leave out cases that lack one of the input files.")
    _add_root_option(cases)
    evaluate = commands.add_parser(
        "evaluate", help="Score 3D masks against reference masks (Dice, surface distances).",
    )
    evaluate.add_argument("--cases", type=Path, required=True, help="JSON case list.")
    evaluate.add_argument("--output-dir", type=Path, required=True, help="New report directory.")
    evaluate.add_argument("--reference", metavar="PATTERN",
                          help="Reference masks by case ID, such as labels/{case}.nii.gz.")
    evaluate.add_argument("--job", type=Path,
                          help="Completed cohort job JSON for the original cases.")
    evaluate.add_argument("--role", default="mask", help="Segmentation role in the job outputs.")
    evaluate.add_argument("--labels", type=Path,
                          help="JSON array of structures with name, prediction and reference.")
    evaluate.add_argument("--tolerance-mm", type=float, default=2.0,
                          help="Surface Dice tolerance in millimeters (default: 2).")
    _add_root_option(evaluate)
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
    _add_root_option(cohort)
    summarize = commands.add_parser(
        "summarize", help="Summarize a NIfTI volume or count pixels in a PNG mask.",
    )
    summarize.add_argument("path", help="NIfTI volume or PNG mask.")
    summarize.add_argument("--image", help="Matching 3D NIfTI scan for per-label ROI statistics.")
    summarize.add_argument("--model-id", help="Model ID supplying declared label names.")
    _add_root_option(summarize)
    _add_format_option(summarize)
    demo = commands.add_parser(
        "demo",
        help="Download a sample CT, run fast CT segmentation, summarize organs, and save a PNG.",
    )
    demo.add_argument(
        "--model",
        help="CT segmentation model ID (defaults to installed totalsegmentator or mlx-segment-ct).",
    )
    demo.add_argument(
        "--output", type=Path, default=Path("medmlx-demo"),
        help="Output folder or destination .png path (default: ./medmlx-demo).",
    )
    demo.add_argument("--no-preview", action="store_true", help="Skip rendering the preview PNG.")
    demo.add_argument("--overwrite", action="store_true", help="Replace an existing preview PNG.")
    _add_root_option(demo)
    _add_format_option(demo)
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
    _add_root_option(preview)
    for command in (summarize, preview):
        command.add_argument(
            "--frame", type=int, default=0, help="Zero-based NIfTI frame (default 0).",
        )
    dicom_series = commands.add_parser(
        "dicom-series", help="List the DICOM series in a directory.",
    )
    dicom_series.add_argument("directory", help="Folder containing DICOM files.")
    dicom_series.add_argument(
        "--recursive", action="store_true",
        help="Inspect nested subfolders and include each series folder.",
    )
    _add_root_option(dicom_series)
    convert_dicom = commands.add_parser(
        "convert-dicom", help="Convert one DICOM image series to NIfTI (.nii.gz).",
    )
    convert_dicom.add_argument("directory", help="Folder containing DICOM files.")
    convert_dicom.add_argument("output_path", help="Destination NIfTI path (.nii or .nii.gz).")
    convert_dicom.add_argument(
        "--series-uid", help="Series Instance UID when the folder contains several series.",
    )
    convert_dicom.add_argument(
        "--pet-units", choices=("suv", "source"), default="suv",
        help="Write PET in Bq/mL as body-weight SUV (default), or keep the stored values.",
    )
    _add_root_option(convert_dicom)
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
    _add_root_option(export_seg)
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


def _http_token_path() -> Path:
    """Return ``<config>/medmlx/mcp-http-token`` using ``$XDG_CONFIG_HOME`` or ``~/.config``."""
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "medmlx" / "mcp-http-token"


def _load_or_create_http_token() -> tuple[str, Path]:
    """Return the persistent HTTP bearer token and its path, creating it on first use.

    Creates ``<config>/medmlx`` with mode ``0o700`` and ``mcp-http-token``
    exclusively with mode ``0o600``. Rejects existing symlinks, non-regular
    files, files not owned by the current user, files with group or other
    permission bits, and empty files.
    """
    path = _http_token_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        fd = os.open(
            path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
        )
    except FileExistsError:
        pass
    except OSError as error:
        if error.errno != errno.ELOOP:
            raise
    else:
        token = secrets.token_urlsafe(32)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            os.fchmod(handle.fileno(), 0o600)
            handle.write(f"{token}\n")
        return token, path

    info = os.lstat(path)
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or (stat.S_IMODE(info.st_mode) & 0o077) != 0
    ):
        raise PermissionError(
            f"Refusing to use HTTP token file {path}: must be a regular file owned by the "
            f"current user with no group or other permissions (run: chmod 600 {path})"
        )
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "r", encoding="utf-8") as handle:
        token = handle.read().strip()
    if not token:
        raise ValueError(f"HTTP token file {path} is empty")
    return token, path


def _serve(
    root: Path, *, restrict: bool = False, http: bool = False, port: int = DEFAULT_HTTP_PORT,
) -> int:
    """Serve MCP over stdio or loopback streamable HTTP; ``root`` is the workers' cwd.

    ``restrict`` rejects path arguments that resolve outside ``root``. When ``http``
    is set, binds strictly to ``127.0.0.1`` with a persistent bearer token so the SDK
    enforces localhost Host/Origin headers and long-running jobs survive client
    disconnects.

    Raises:
        NotADirectoryError: ``root`` is not an existing directory.
        ValueError: ``port`` is outside 1..65535 or the HTTP token file is empty.
        PermissionError: The existing HTTP token file fails ownership, type or mode checks.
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
            "MCP is optional; install it with `uv pip install \"medmlx[mcp]\"` "
            "or `pip install \"medmlx[mcp]\"`."
        ) from error
    from medmlx.server import build_server

    if http:
        token, token_path = _load_or_create_http_token()
        server = build_server(root, restrict_paths=restrict, http_token=token, http_port=port)
        url = f"http://127.0.0.1:{port}/mcp"
        print(
            f"Serving MedMLX MCP at {url} (token file: {token_path}; "
            "clients must send Authorization: Bearer <token>)",
            file=sys.stderr,
            flush=True,
        )
        # Loopback only, with no option to widen it: the SDK enforces localhost
        # Host/Origin headers against DNS-rebinding requests from web pages.
        asyncio.run(
            server.run_streamable_http_async(
                host="127.0.0.1", port=port, stateless_http=True,
            )
        )
    else:
        server = build_server(root, restrict_paths=restrict)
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
                dicom_series=(outputs.list_dicom_series(options.dicom_dir, recursive=True)
                              if options.dicom_dir is not None else None),
                fits_memory=options.fits_memory, cached=options.cached,
                trainable=options.trainable,
            )
            return payload, int(bool(payload["discovery_errors"]))
        case "recommend":
            rec = api.recommend_models(
                options.goal,
                modality=options.modality,
                available_inputs=options.available_inputs,
                dicom_series=(outputs.list_dicom_series(options.dicom_dir, recursive=True)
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
        case "doctor":
            report = api.doctor(options.model_id)
            return report, int(report["status"] == "error")
        case "memory":
            return api.memory_status(), 0
        case "describe":
            return api.describe_model(options.model_id), 0
        case "readiness":
            return api.model_readiness(
                options.model_ids or None,
                limit=options.limit,
                offset=options.offset,
                only_unready=options.only_unready,
            ), 0
        case "check":
            arguments = _arguments(options.model_id, options.arguments, options.pairs)
            check = api.check_run_arguments(
                options.model_id, arguments, root=options.root, series_uid=options.series_uid,
            )
            return check, int(check["run_ready"] is False)
        case "run":
            arguments = _arguments(options.model_id, options.arguments, options.pairs)
            stream_tty = sys.stderr.isatty()
            emit_progress = stream_tty or options.progress
            renderer = _ProgressDisplay(options.model_id, tty=stream_tty)
            with api.start_run(
                options.model_id, arguments, root=options.root, series_uid=options.series_uid,
            ) as model_run:
                if emit_progress:
                    try:
                        for event in model_run.progress():
                            renderer.update(event)
                    finally:
                        renderer.finish()
                return model_run.wait().job, 0
        case "demo":
            return _run_demo(options), 0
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
        case "cases":
            return api.list_cases(
                inline_arguments(options.model, options.pairs), root=options.root,
                skip_incomplete=options.skip_incomplete,
            ), 0
        case "evaluate":
            evaluation = api.evaluate_cohort(
                read_cases(options.cases), options.output_dir, reference=options.reference,
                job=read_arguments(options.job) if options.job else None, role=options.role,
                labels=read_cases(options.labels) if options.labels else (),
                tolerance_mm=options.tolerance_mm, root=options.root,
            )
            return evaluation, int(bool(evaluation["failed"]))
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
                "series": outputs.list_dicom_series(
                    options.directory, root=options.root, recursive=options.recursive,
                ),
            }, 0
        case "convert-dicom":
            return outputs.convert_dicom(
                options.directory,
                options.output_path,
                series_uid=options.series_uid,
                root=options.root,
                pet_units=options.pet_units,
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


def _format_bytes(size: int | float) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{value:.1f} GB"


class _ProgressDisplay:
    """Render live byte download bars and stage transitions cleanly to stderr."""

    def __init__(self, model_id: str, *, tty: bool) -> None:
        self.model_id = model_id
        self.tty = tty
        self._bar_active = False
        self._last_line = ""

    def update(self, event: Mapping[str, object]) -> None:
        if not self.tty:
            print(json.dumps(dict(event)), file=sys.stderr, flush=True)
            return
        downloaded = event.get("bytes")
        total = event.get("total_bytes")
        message = event.get("message")
        stage = event.get("stage")
        if not isinstance(downloaded, bool) and isinstance(downloaded, int | float):
            label = str(message or f"Downloading {self.model_id}…")
            if not isinstance(total, bool) and isinstance(total, int | float) and total > 0:
                ratio = max(0.0, min(1.0, float(downloaded) / float(total)))
                filled = round(ratio * 24)
                bar = "#" * filled + "-" * (24 - filled)
                line = (
                    f"{label} [{bar}] {ratio * 100:5.1f}% "
                    f"({_format_bytes(downloaded)} / {_format_bytes(total)})"
                )
            else:
                line = f"{label} ({_format_bytes(downloaded)})"
            sys.stderr.write(f"\r\x1b[K{line}")
            sys.stderr.flush()
            self._bar_active = True
            return
        text = str(message or stage or "").strip()
        if not text or text == self._last_line:
            return
        self._clear_bar()
        self._last_line = text
        print(f"{self.model_id}: {text}", file=sys.stderr, flush=True)

    def _clear_bar(self) -> None:
        if self._bar_active:
            sys.stderr.write("\n")
            sys.stderr.flush()
            self._bar_active = False

    def finish(self) -> None:
        self._clear_bar()


def _is_cached_sample(sample_path: Path) -> bool:
    """Return whether ``sample_path`` is a readable 3D NIfTI; a bad cache is downloaded again."""
    if not sample_path.is_file():
        return False
    try:
        shape = outputs.open_nifti(sample_path).shape
    except (OSError, ValueError):
        return False
    return len(shape) >= 3 and all(int(dim) > 0 for dim in shape[:3])


def _demo_sample_ct(display: _ProgressDisplay) -> Path:
    from huggingface_hub.utils import httpx

    cache_root = Path(os.environ.get("MEDMLX_ASSET_CACHE", Path.home() / ".cache/medmlx"))
    sample_path = cache_root.expanduser() / "samples" / "example_ct_sm.nii.gz"
    if _is_cached_sample(sample_path):
        display.update({"stage": "sample", "message": f"Using cached sample CT ({sample_path})"})
        return sample_path
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    display.update({"stage": "download", "message": "Downloading sample CT…"})
    try:
        with httpx.stream("GET", _DEMO_CT_URL, follow_redirects=True, timeout=60.0) as response:
            response.raise_for_status()
            total_header = response.headers.get("Content-Length")
            total_bytes = int(total_header) if total_header and total_header.isdigit() else None
            downloaded = 0
            chunks: list[bytes] = []
            for chunk in response.iter_bytes(chunk_size=1 << 16):
                chunks.append(chunk)
                downloaded += len(chunk)
                display.update({
                    "stage": "download",
                    "message": "Downloading sample CT…",
                    "bytes": downloaded,
                    "total_bytes": total_bytes,
                })
    except httpx.HTTPError as error:
        raise OSError(
            f"Could not download the sample CT from {_DEMO_CT_URL}: {error}"
        ) from error
    finally:
        display.finish()
    payload = b"".join(chunks)
    if not payload.startswith(b"\x1f\x8b"):
        raise ValueError("Downloaded sample CT is not a valid .nii.gz archive")
    temp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            dir=sample_path.parent, prefix=".sample-", suffix=".nii.gz", delete=False,
        ) as handle:
            handle.write(payload)
            temp_path = Path(handle.name)
        if not _is_cached_sample(temp_path):
            raise ValueError("Downloaded sample CT is not a valid NIfTI archive")
        os.replace(temp_path, sample_path)
        temp_path = None
    finally:
        if temp_path is not None:
            with suppress(OSError):
                temp_path.unlink(missing_ok=True)
    return sample_path


def _select_demo_mask_role(completed: api.RunResult) -> str:
    mask_kinds = frozenset({"label_map", "binary_mask", "label_mask"})
    artifact_matches = [
        role for role in completed.outputs
        if (art := completed.artifacts.get(role)) is not None and art["kind"] in mask_kinds
    ]
    for preferred in ("mask", "segmentation"):
        if preferred in artifact_matches:
            return preferred
    if artifact_matches:
        return artifact_matches[0]
    for preferred in ("mask", "segmentation"):
        if preferred in completed.outputs:
            art = completed.artifacts.get(preferred)
            if art is None or art["kind"] in mask_kinds:
                return preferred
    raise RuntimeError(f"{completed.job['model_id']} produced no mask output")


def _pick_demo_model(requested: str | None) -> str:
    if requested is not None:
        registry.get_model(requested)
        return requested
    discovery = registry.discover()
    for candidate in ("totalsegmentator", "mlx-segment-ct", "mlx-segment-ctmr"):
        if candidate in discovery.models:
            return candidate
    raise LookupError(
        "No CT segmentation model is installed for `medmlx demo`. "
        'Install one with `uv tool install "medmlx[segment,mcp]"`, or add the '
        '`segment` extra where medmlx is installed.'
    )


def _run_demo(options: argparse.Namespace) -> dict[str, object]:
    model_id = _pick_demo_model(options.model)
    stream_tty = sys.stderr.isatty()
    display = _ProgressDisplay(model_id, tty=stream_tty)
    sample_ct = _demo_sample_ct(display)

    raw_output = cast(Path, options.output)
    resolved_output = _preview_destination(raw_output, options.root)
    if resolved_output.suffix.lower() == ".png":
        preview_path = resolved_output
        out_dir = preview_path.parent / f"{preview_path.stem}-outputs"
    else:
        out_dir = resolved_output
        preview_path = out_dir / "preview.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not options.no_preview and preview_path.exists() and not options.overwrite:
        raise FileExistsError(
            f"Preview exists: {preview_path}; pass --overwrite or a new --output path"
        )

    spec = registry.get_model(model_id)
    param_names = {p["name"] for p in registry.parameters(spec)}
    arguments: dict[str, JsonValue] = {"image_path": sample_ct.as_posix()}
    if "output_dir" in param_names:
        arguments["output_dir"] = out_dir.as_posix()
    elif "output_path" in param_names:
        arguments["output_path"] = (out_dir / "mask.nii.gz").as_posix()
    if model_id == "totalsegmentator" and "mode" in param_names:
        arguments["mode"] = "fast"
    if model_id == "mlx-segment-ctmr" and "modality" in param_names:
        arguments["modality"] = "CT_BODY"
    if "overwrite" in param_names:
        arguments["overwrite"] = bool(options.overwrite)

    with api.start_run(model_id, arguments, root=options.root) as model_run:
        if stream_tty:
            try:
                for event in model_run.progress():
                    display.update(event)
            finally:
                display.finish()
        completed = model_run.wait()

    mask_role = _select_demo_mask_role(completed)
    mask_path = (completed.root / completed.outputs[mask_role]).resolve()
    summary = completed.summarize(mask_role, image_path=sample_ct)
    written_preview: str | None = None
    if not options.no_preview:
        png = completed.preview(mask_role, image_path=sample_ct, window="soft_tissue")
        write_atomic(preview_path, lambda tmp: tmp.write_bytes(png), overwrite=options.overwrite)
        written_preview = preview_path.as_posix()
    return {
        "model_id": model_id,
        "image_path": sample_ct.as_posix(),
        "mask_path": mask_path.as_posix(),
        "preview_path": written_preview,
        "job_id": completed.job["job_id"],
        "stage_seconds": completed.job.get("stage_seconds", {}),
        "summary": summary,
    }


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


def _discovery_error_note(data: Mapping[str, object]) -> str:
    """Name the count of entry points that failed to load; JSON output lists them."""
    errors = cast(list[object], data.get("discovery_errors", []))
    if not errors:
        return ""
    return f"\n({len(errors)} discovery error(s); --format json lists them)"


def _format_doctor(report: DoctorReport, *, compact: bool) -> str:
    """Render only fields from the privacy-filtered diagnostic report."""
    def gb(value: float | None) -> str:
        return "unknown" if value is None else f"{value:g} GB"

    hardware = "Apple Silicon" if report["apple_silicon"] else "Unsupported platform"
    metal = {True: "available", False: "unavailable", None: "unverified"}
    packages = "   ".join(
        f"{name} {value or 'missing'}" for name, value in report["packages"].items()
    )
    rows = [
        ("Python", report["python"]),
        ("Packages", packages),
        ("Hardware", f"{hardware}   Metal {metal[report['metal_available']]}"),
        ("Memory", f"{gb(report['available_gb'])} available / {gb(report['total_gb'])} total"),
    ]
    models = report["models"]
    if models is not None:
        if models["peak_gb"] is not None:
            rows.append(("Model peak", f"{gb(models['peak_gb'])} estimated"))
        rows.append(("Providers", f"{models['passed']} of {models['total']} passed"))
        rows.append(("Weights", (
            f"{models['cached']} cached   {models['download']} to download   "
            f"{models['manual']} manual   {models['not_required']} not required"
        )))
    rows.extend(("Error", message) for message in report["errors"])
    rows.extend(("Warning", message) for message in report["warnings"])
    rows.extend(("Tip", message) for message in report["tips"])
    if compact:
        rows.insert(0, ("Status", report["status"]))
        return "\n".join(f"{label}\t{value}" for label, value in rows)
    heading = f"MedMLX doctor   {report['status'].upper()}"
    return "\n".join([heading, "", *(f"{label:<13}{value}" for label, value in rows)])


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

    def table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
        return "\n".join("\t".join(row) for row in rows) if compact else _align_table(headers, rows)

    if command == "doctor":
        return _format_doctor(cast(DoctorReport, payload), compact=compact)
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
        return out + _discovery_error_note(data)
    if command == "recommend":
        data = cast(Mapping[str, object], payload)
        recs = cast(list[Mapping[str, object]], data["recommendations"])
        if not recs:
            uncovered = cast(list[str], data["uncovered_terms"])
            closest = cast(list[Mapping[str, object]], data["partial_matches"])
            lines = ["No model recommended for this search."]
            if uncovered:
                lines.append(f"Not covered by any candidate: {', '.join(uncovered)}")
            lines.extend(
                f"Closest: {m['id']} (missing {', '.join(cast(list[str], m['missing_terms']))})"
                for m in closest
            )
            return "\n".join(lines) + _discovery_error_note(data)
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
        return (
            _align_table(("RANK", "ID", "TASK", "PEAK GB", "CACHED", "WHY"), rows)
            + _discovery_error_note(data)
        )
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
        return table(("FAMILY", "PACKAGE", "VERSION", "MODELS"), rows)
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
        return table(("ID", "MODEL", "DATASET", "INSTALLED", "CHANNELS"), rows)
    if command == "setup":
        data = cast(Mapping[str, object], payload)
        one_plan = "model_id" in data and "supported" in data
        if one_plan or isinstance(payload, list):
            plans = [data] if one_plan else cast(list[Mapping[str, object]], payload)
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
            return table(("MODEL", "SUPPORTED", "CACHED", "RUNTIME", "SOURCE"), rows)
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
            manual = [
                [str(row["model_id"]), " ".join(str(row["message"]).split())]
                for row in cast(list[Mapping[str, object]], data["manual"])
            ]
            # Failed models and entry points that did not load; the exit code is then 1.
            failed = [
                [str(row["model_id"]), " ".join(str(row["error"]).split())]
                for row in cast(list[Mapping[str, object]], data["errors"])
            ] + [
                [str(row["entry_point"]), " ".join(str(row["error"]).split())]
                for row in cast(list[Mapping[str, object]], data["discovery_errors"])
            ]
            if compact:
                return "\n".join([
                    *("\t".join(row) for row in rows),
                    *(f"{name}\tMANUAL\t{note}" for name, note in manual),
                    *(f"{name}\tFAILED\t{error}" for name, error in failed),
                ])
            out = table(("MODEL", "REVISION", "ARGUMENTS"), rows)
            if manual:
                out += "\n\nManual:\n" + table(("MODEL", "NOTE"), manual)
            if failed:
                out += "\n\nFailed:\n" + table(("MODEL OR ENTRY POINT", "ERROR"), failed)
            return out
        rows = [[str(k), str(v)] for k, v in sorted(data.items())]
        return table(("ARGUMENT", "PATH"), rows)
    if command == "describe":
        data = cast(Mapping[str, object], payload)
        params = cast(list[Mapping[str, object]], data.get("parameters", []))
        if compact:
            return "\n".join(
                f"{p['name']}\t{'required' if p['required'] else p['default']}\t"
                f"{p.get('annotation') or '-'}"
                for p in params
            )
        lines = [
            f"{data['id']} ({data['label']})  task={data['task']}  "
            f"species={data.get('species', 'human')}  "
            f"package={data.get('package') or '-'}  "
            f"peak_memory_gb={data.get('effective_peak_memory_gb') or '-'}",
        ]
        if data.get("superseded_by"):
            lines.append(f"Superseded by: {data['superseded_by']}")
        if data.get("summary"):
            lines.append(f"Summary: {data['summary']}")
        if params:
            rows = [
                [
                    str(p["name"]),
                    "yes" if p["required"] else "no",
                    "-" if p["required"] else json.dumps(p["default"]),
                    _truncate(str(p.get("annotation") or "-"), 28),
                    _truncate(str(p.get("description") or "-"), 48),
                ]
                for p in params
            ]
            lines.append("")
            lines.append(_align_table(("ARGUMENT", "REQ", "DEFAULT", "TYPE", "DESCRIPTION"), rows))
        labels = cast(Mapping[str, str] | None, data.get("labels"))
        if labels:
            sample = ", ".join(f"{k}={v}" for k, v in list(labels.items())[:8])
            suffix = f" (+{len(labels) - 8} more)" if len(labels) > 8 else ""
            lines.append(f"\nLabels ({len(labels)}): {sample}{suffix}")
        return "\n".join(lines)
    if command == "check":
        data = cast(Mapping[str, object], payload)
        verdict = (
            "READY" if data.get("run_ready") is True
            else ("BLOCKED" if data.get("run_ready") is False else "PARTIAL")
        )
        if compact:
            return f"{data['id']}\t{verdict}\t{data.get('reason') or 'ok'}"
        lines = [f"{data['id']}: {verdict} (runtime_ready={data.get('runtime_ready')})"]
        if data.get("reason"):
            lines.append(f"Reason: {data['reason']}")
        if data.get("setup_hint"):
            lines.append(f"Hint: {data['setup_hint']}")
        weights = cast(Mapping[str, object], data.get("weights", {}))
        mem = cast(Mapping[str, object], data.get("memory", {}))
        lines.append(
            f"Weights: required={weights.get('required')} source={weights.get('source')}  |  "
            f"Memory: peak={mem.get('effective_peak_memory_gb') or '-'} GB "
            f"available={mem.get('available_gb') or '-'} GB fits={mem.get('fits')}"
        )
        images = cast(list[Mapping[str, object]], data.get("image_checks", []))
        if images:
            rows = [
                [
                    str(img["parameter"]),
                    str(img.get("shape") or "-"),
                    str(img.get("spacing_mm") or "-"),
                    "yes" if img["valid"] else "no",
                    str(img.get("reason") or img["path"]),
                ]
                for img in images
            ]
            header = ("INPUT", "SHAPE", "SPACING MM", "VALID", "PATH/REASON")
            lines.append(_align_table(header, rows))
        return "\n".join(lines)
    if command == "summarize":
        data = cast(Mapping[str, object], payload)
        labels = cast(list[Mapping[str, object]], data.get("labels", []))
        if compact:
            return "\n".join(
                f"{row['value']}\t{row.get('name') or '-'}\t"
                f"{row.get('volume_ml') if row.get('volume_ml') is not None else row.get('pixels')}"
                for row in labels
            )
        lines = [
            f"Path: {data['path']}  shape={data['shape']}  spacing_mm={data['spacing_mm']}  "
            f"dtype={data['dtype']}  kind={data['kind']}  "
            f"names_from={data.get('names_from') or '-'}",
        ]
        if data.get("value_range") is not None:
            lines.append(f"Value range: {data['value_range']}")
        if labels:
            rows = [
                [
                    str(row["value"]),
                    str(row.get("name") or "-"),
                    (
                        f"{float(cast(int | float, row['volume_ml'])):.2f}"
                        if row.get("volume_ml") is not None else "-"
                    ),
                    str(row["voxels"] if row.get("voxels") is not None else row.get("pixels", "-")),
                    (
                        f"{float(cast(int | float, row['axial_longest_diameter_mm'])):.1f}"
                        if row.get("axial_longest_diameter_mm") is not None else "-"
                    ),
                ]
                for row in labels
            ]
            header = ("LABEL", "NAME", "VOLUME ML", "VOXELS", "DIAMETER MM")
            lines.append(_align_table(header, rows))
        return "\n".join(lines)
    if command == "demo":
        data = cast(Mapping[str, object], payload)
        summary = cast(Mapping[str, object], data.get("summary", {}))
        labels = cast(list[Mapping[str, object]], summary.get("labels", []))
        nonzero = sorted(
            [
                row for row in labels
                if isinstance(row.get("voxels"), int) and cast(int, row.get("voxels")) > 0
            ],
            key=lambda row: float(cast(int | float, row.get("volume_ml") or 0.0)),
            reverse=True,
        )
        if compact:
            return "\n".join(
                f"{row['value']}\t{row.get('name') or '-'}\t"
                f"{float(cast(int | float, row.get('volume_ml') or 0.0)):.2f}"
                for row in nonzero
            )
        lines = [
            f"Demo model: {data['model_id']} (job {data['job_id']})",
            f"Sample CT:  {data['image_path']}",
            f"Mask NIfTI: {data['mask_path']}",
        ]
        if nonzero:
            shown = nonzero[:20]
            rows = [
                [
                    str(row["value"]),
                    str(row.get("name") or "-"),
                    f"{float(cast(int | float, row.get('volume_ml') or 0.0)):.2f}",
                    str(row.get("voxels") or 0),
                ]
                for row in shown
            ]
            lines.append("")
            lines.append(_align_table(("LABEL", "STRUCTURE", "VOLUME ML", "VOXELS"), rows))
            if len(nonzero) > len(shown):
                lines.append(f"(+{len(nonzero) - len(shown)} smaller structures omitted)")
        if data.get("preview_path"):
            lines.append(f"\nPreview PNG: {data['preview_path']}")
            lines.append(f"Open with:   open {data['preview_path']}")
        return "\n".join(lines)
    if command == "run":
        data = cast(Mapping[str, object], payload)
        res = cast(Mapping[str, object] | None, data.get("result"))
        # As in api.RunResult, outputs that failed validation are not listed as paths.
        outputs_error = data.get("outputs_error")
        raw_outputs = (
            res.get("outputs") if isinstance(res, Mapping) and outputs_error is None else None
        )
        outputs_map: Mapping[str, str] = (
            cast(Mapping[str, str], raw_outputs) if isinstance(raw_outputs, Mapping) else {}
        )
        if compact:
            outs = ", ".join(f"{k}={v}" for k, v in outputs_map.items()) or "-"
            if outputs_error is not None:
                compact_error = " ".join(str(outputs_error).split())
                outs = f"outputs_error={compact_error}"
            return f"{data['model_id']}\t{data['state']}\t{data['job_id']}\t{outs}"
        lines = [
            f"{data['model_id']}: {data['state']} (job {data['job_id']})",
        ]
        stages = cast(Mapping[str, float] | None, data.get("stage_seconds"))
        peak = data.get("measured_peak_memory_gb")
        metrics_parts: list[str] = []
        if stages:
            metrics_parts.append(
                "stages: " + ", ".join(f"{k}={v:.2f}s" for k, v in stages.items())
            )
        if isinstance(peak, int | float):
            metrics_parts.append(f"peak_mlx={peak:.2f} GB")
        if metrics_parts:
            lines.append("  ".join(metrics_parts))
        if outputs_map:
            rows = [[str(role), str(path)] for role, path in outputs_map.items()]
            lines.append(_align_table(("OUTPUT ROLE", "PATH"), rows))
        if outputs_error is not None:
            lines.append(f"Outputs error: {outputs_error}")
        err = cast(Mapping[str, object] | None, data.get("error"))
        if isinstance(err, Mapping):
            lines.append(f"Error: {err.get('type')}: {err.get('message')}")
            if err.get("hint"):
                lines.append(f"Hint: {err['hint']}")
        return "\n".join(lines)
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)


def _output_format(options: argparse.Namespace) -> OutputFormat:
    selected = cast(OutputFormat | None, getattr(options, "format", None))
    if selected is not None:
        return selected
    if options.command in _FORMAT_COMMANDS and sys.stdout.isatty():
        return "table"
    return "json"


def _normalize_argv(argv: list[str] | None) -> list[str]:
    """Rewrite ``--window -150,250`` pairs so argparse does not see negative numbers as flags."""
    raw = list(sys.argv[1:] if argv is None else argv)
    normalized: list[str] = []
    idx = 0
    while idx < len(raw):
        token = raw[idx]
        if token == "--":
            normalized.extend(raw[idx:])
            break
        if token == "--window" and idx + 1 < len(raw) and _NEGATIVE_WINDOW_RE.match(raw[idx + 1]):
            normalized.append(f"--window={raw[idx + 1]}")
            idx += 2
            continue
        normalized.append(token)
        idx += 1
    return normalized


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
    options, extra = parser.parse_known_args(_normalize_argv(argv))
    if extra:
        # argparse fills the positional pairs before the first option, so
        # ``run``, ``check`` and ``cases`` pairs written after an option arrive here.
        takes_pairs = options.command in ("run", "check", "cases")
        if not takes_pairs or any(item.startswith("-") for item in extra):
            parser.error(f"unrecognized arguments: {' '.join(extra)}")
        options.pairs.extend(extra)
    try:
        payload, code = _execute(options)
    except (OSError, ValueError, LookupError, RuntimeError, ImportError) as error:
        print(f"medmlx: {error_text(error)}", file=sys.stderr)
        return 1
    if payload is not None:
        show_all_models = options.command == "models" and bool(
            options.all or options.query or options.output_label
        )
        text = _format_output(
            options.command, payload, _output_format(options), show_all_models=show_all_models,
        )
        try:
            print(text, flush=True)
        except BrokenPipeError:
            # The reader, such as ``head``, closed the pipe. Python flushes stdout again at exit.
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
            return 1
    return code


if __name__ == "__main__":
    sys.exit(main())
