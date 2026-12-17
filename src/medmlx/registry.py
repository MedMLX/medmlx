"""Discover MedMLX models that installed packages declare as entry points.

A model package declares one entry point per model in the ``medmlx.models``
group. The entry point names a mapping, or a callable returning one::

    [project.entry-points."medmlx.models"]
    totalsegmentator = "totalsegmentator_mlx.medmlx:MODEL"

    MODEL: ModelDeclaration = {  # from medmlx_core; keep it in step with _spec
        "id": "totalsegmentator",
        "label": "TotalSegmentator",
        "task": "segmentation",
        "readiness": "totalsegmentator_mlx.medmlx:readiness",  # optional
        "summary": "Whole-body CT segmentation.",  # optional
    }

``id``, ``label`` and ``task`` are required non-empty strings. ``task`` is one
of ``TASKS`` or ``workflow``. ``run`` names the package's ``run`` function,
whatever the task: the model ID already says what it does. It defaults to
``run`` in the module the entry point names (``totalsegmentator_mlx.medmlx:run``
above); a ``workflow`` declaration must give ``run`` and may name any function.
A runner with a ``model`` keyword serves several declarations; MedMLX passes
the declaration's ``id`` as ``model`` and hides that argument from callers.
MedMLX's Python ``run``, ``start`` and ``check_run`` take the runner's arguments
as keywords next to their own ``root``, so a runner must not name a parameter
``root``.
``readiness`` and ``summary`` are optional. ``requires_weights`` and
``setup_supported`` are optional booleans defaulting to true. ``labels``
optionally maps each integer output label to its name (``{"1": "spleen"}``), and
``example_arguments`` optionally gives one JSON object of runner arguments that
agents can adapt. ``peak_memory_gb`` optionally declares a run's peak memory in
GB. Readiness compares the larger of this declaration and this Mac's
highest measured MLX allocation peak for the current package version with the
available memory; measured peaks exclude NumPy and preprocessing memory. The
comparison is reported, never enforced. Weight-free providers set ``requires_weights``
false; providers whose assets must be supplied by hand set ``setup_supported`` false. A workflow
that runs other models sets ``weights_from`` to a mapping from each weight
argument to the model ID whose automatic weights it uses, such as
``{"detector_weights_path": "lung-nodule"}``; setup then prepares those models.
An optional ``cohort`` reference names the package's ``load_model`` factory, whose
returned object provides ``run(**case)`` as a method and
``close()`` in one supervised worker.
Weights and configuration belong to preparation, not per-case arguments.
Other fields are ignored and reported as discovery warnings, so a declaration
written for a newer MedMLX still loads.
``id`` uses lowercase letters, digits, ``.``, ``_``
and ``-``, and ``run`` and ``readiness`` are ``module:attribute`` references.
``run`` is called in a worker process with JSON keyword arguments and returns a
JSON object with string keys and finite numbers. ``readiness`` takes no arguments and returns a
mapping with ``ready`` and, when not ready, ``reason`` and ``setup_hint``; it
runs in the calling process, so it should be cheap. Packages need no import of
this module.
"""

from __future__ import annotations

import importlib
import inspect
import json
import math
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from importlib.metadata import EntryPoint, entry_points
from typing import cast, get_origin

from medmlx_core.cli import argument_descriptions, evaluate_annotation

from medmlx import inputs
from medmlx.payloads import (
    DiscoveryError,
    DiscoveryWarning,
    JsonValue,
    ModelPayload,
    ParameterPayload,
    Readiness,
)

ENTRY_POINT_GROUP = "medmlx.models"

_ID = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_REFERENCE = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_][\w.]*$")
_REQUIRED = ("id", "label", "task")

#: Tasks a model declaration may name; ``task`` describes the outputs, not the runner.
TASKS = (
    "segmentation", "detection", "generation", "feature-extraction", "report-generation",
    "correspondence",
)
#: The function name every model's ``run`` reference and cohort method must use.
RUNNER = "run"
#: Orchestration declarations, whose runner name is free.
WORKFLOW_TASK = "workflow"
#: A runner keyword MedMLX fills with the declaration's model ID.
MODEL_ARGUMENT = "model"
_OPTIONAL = (
    "run", "readiness", "summary", "cohort", "train", "validate_arguments", "estimate_peak_bytes",
    "missing_cached_files",
)


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """One model a package declares, and the distribution that declares it."""

    id: str
    label: str
    task: str
    run: str
    readiness: str | None
    summary: str | None
    package: str | None
    version: str | None
    entry_point: str
    requires_weights: bool = True
    setup_supported: bool = True
    labels: tuple[tuple[int, str], ...] = ()
    example_arguments: str | None = None
    peak_memory_gb: float | None = None
    #: (run argument, model ID) pairs for workflows that reuse other models' weights.
    weights_from: tuple[tuple[str, str], ...] = ()
    #: The package's load_model: returns an object with the task's operation and close().
    cohort: str | None = None
    #: Optional module:attribute trainer entry point for trainable models.
    train: str | None = None
    validate_arguments: str | None = None
    estimate_peak_bytes: str | None = None
    missing_cached_files: str | None = None
    input_requirements: str | None = None

    def label_names(self) -> dict[int, str]:
        """Return the declared output label names by integer value."""
        return dict(self.labels)

    def example(self) -> dict[str, JsonValue] | None:
        """Return the declared example runner arguments, or ``None``."""
        if self.example_arguments is None:
            return None
        return cast(dict[str, JsonValue], json.loads(self.example_arguments))

    def to_payload(self) -> ModelPayload:
        """Return the declaration as a JSON-serializable mapping."""
        payload: ModelPayload = {
            "id": self.id,
            "label": self.label,
            "task": self.task,
            "summary": self.summary,
            "package": self.package,
            "version": self.version,
            "run": self.run,
            "readiness": self.readiness,
            "entry_point": self.entry_point,
            "requires_weights": self.requires_weights,
        }
        if self.cohort is not None:
            payload["cohort"] = self.cohort
        if self.train is not None:
            payload["train"] = self.train
        if self.input_requirements is not None:
            payload["input_requirements"] = json.loads(self.input_requirements)
        return payload


@dataclass(frozen=True, slots=True)
class ProviderCall:
    """A workflow's validated provider call, also used for preflight and provenance."""

    spec: ModelSpec
    arguments: dict[str, JsonValue]
    effective: dict[str, object]
    nested: ProviderCall | None = None

    @classmethod
    def bind(
        cls, spec: ModelSpec, runner: Callable[..., object], arguments: dict[str, JsonValue],
    ) -> ProviderCall:
        """Check one bound request and retain defaults without sending them to the worker."""
        from medmlx.arguments import validate_options

        bound = inspect.signature(runner).bind(**arguments)
        validate_options(runner, bound)
        bound.apply_defaults()
        values = dict(bound.arguments)
        nested = None
        if spec.validate_arguments:
            checked = resolve(spec.validate_arguments)(**values)
            if isinstance(checked, ProviderCall):
                nested = checked
        return cls(spec, arguments, values, nested)


def validate_prepared(
    spec: ModelSpec, preparation: Mapping[str, JsonValue], case: Mapping[str, JsonValue],
) -> None:
    """Apply a provider's pure check to the matching preparation and case options."""
    if not spec.validate_arguments:
        return
    runner = resolve(spec.run)
    params = inspect.signature(runner).parameters
    combined = {
        k: v for k, v in {**preparation, **case}.items()
        if k in params and k != MODEL_ARGUMENT
    }
    if spec.id == "measure" and case.get("mask_path") is not None:
        combined.pop("weights_path", None)
    arguments = bound_arguments(spec, runner, combined)
    # Some prepared adapters replace a required one-shot input with resident state.
    # In that case the adapter owns the operation's validation.
    if any(
        param.default is inspect.Parameter.empty and name not in arguments
        and param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        for name, param in params.items()
    ):
        return
    ProviderCall.bind(spec, runner, arguments)


@dataclass(frozen=True, slots=True)
class Discovery:
    """Valid models by id, entry points that could not be used, and ignored fields."""

    models: dict[str, ModelSpec]
    errors: list[DiscoveryError]
    warnings: list[DiscoveryWarning] = field(default_factory=list[DiscoveryWarning])

    def copy(self) -> Discovery:
        """Give each caller its own mutable model index and diagnostics."""
        return Discovery(dict(self.models), [row.copy() for row in self.errors],
                         [row.copy() for row in self.warnings])

    def get_model(self, model_id: str) -> ModelSpec:
        """Look up an id among the models found by this discovery."""
        if model_id not in self.models:
            known = ", ".join(sorted(self.models)) or "none installed"
            raise LookupError(f"Unknown MedMLX model {model_id!r}; known models: {known}")
        return self.models[model_id]


type _FileStamp = tuple[int, int, int]
type _DistStamp = tuple[str, _FileStamp, _FileStamp | None]
type _DiscoveryKey = tuple[_DistStamp, ...]
type _DeclarationEntry = tuple[str, str, str | None, str | None]

_DISCOVERY_CACHE: dict[_DiscoveryKey, Discovery] = {}
_DISCOVERY_CACHE_LIMIT = 16
_PROBE_TIMEOUT_SECONDS = 60.0
_MAX_ISOLATION_PROBES = 32


def clear_cache() -> None:
    """Clear the cached ``medmlx.models`` discovery results."""
    _DISCOVERY_CACHE.clear()


def _file_stamp(path: str) -> _FileStamp | None:
    try:
        info = os.stat(path)
    except OSError:
        return None
    return (info.st_mtime_ns, info.st_size, info.st_ino)


def _discovery_cache_key() -> _DiscoveryKey:
    """Fingerprint distribution entry-point metadata across ``sys.path``.

    Ignores directory mtimes and path entries without entry-point metadata so
    unrelated directories created in or added to ``sys.path`` do not retrigger
    subprocess discovery, while adding, removing, or editing entry-point
    metadata invalidates the cache.
    """
    stamps: list[_DistStamp] = []
    seen_targets: set[str] = set()
    for path in sys.path:
        target = os.path.abspath(path or os.getcwd())
        if target in seen_targets:
            continue
        seen_targets.add(target)
        dir_stamps: list[_DistStamp] = []
        try:
            with os.scandir(target) as entries:
                for entry in entries:
                    if not entry.name.endswith((".dist-info", ".egg-info")):
                        continue
                    ep_stamp = _file_stamp(os.path.join(entry.path, "entry_points.txt"))
                    if ep_stamp is None:
                        continue
                    meta_stamp = (
                        _file_stamp(os.path.join(entry.path, "METADATA"))
                        or _file_stamp(os.path.join(entry.path, "PKG-INFO"))
                    )
                    dir_stamps.append((entry.path, ep_stamp, meta_stamp))
        except OSError:
            continue
        dir_stamps.sort(key=lambda stamp: stamp[0])
        stamps.extend(dir_stamps)
    return tuple(stamps)


def _probe(entries: list[_DeclarationEntry], timeout: float) -> str:
    response = subprocess.run(
        [sys.executable, "-I", "-m", "medmlx._declarations"],
        input=json.dumps([sys.path, entries]), capture_output=True, text=True, timeout=timeout,
        check=True,
    )
    if not response.stdout.strip():
        raise subprocess.CalledProcessError(0, response.args)
    return response.stdout


def _isolated_declarations(
    entries: list[_DeclarationEntry],
) -> tuple[str, list[DiscoveryError]]:
    """Bisect an abnormal exit, then check all survivors together for duplicate IDs."""
    deadline = time.monotonic() + _PROBE_TIMEOUT_SECONDS
    remaining = _MAX_ISOLATION_PROBES
    failures: list[DiscoveryError] = []
    survivors: list[_DeclarationEntry] = []

    def probe(batch: list[_DeclarationEntry]) -> str | None:
        nonlocal remaining
        timeout = deadline - time.monotonic()
        if remaining <= 0 or timeout <= 0:
            reason = "Declaration probe isolation budget exhausted"
        else:
            remaining -= 1
            try:
                payload = _probe(batch, timeout)
                json.loads(payload)
            except subprocess.TimeoutExpired:
                reason = "Declaration probe timed out"
            except subprocess.CalledProcessError as error:
                reason = f"Declaration probe exited with code {error.returncode}"
            except json.JSONDecodeError:
                reason = "Invalid declaration probe response"
            else:
                survivors.extend(batch)
                return payload
            if len(batch) > 1:
                middle = len(batch) // 2
                probe(batch[:middle])
                probe(batch[middle:])
                return None
        for name, value, _, _ in batch:
            failures.append({"entry_point": f"{name} = {value}", "error": reason})
        return None

    result = probe(entries)
    if result is None:
        # Do not merge independently validated declarations: an ID collision
        # across the split must disable every provider of that ID.
        if not survivors:
            return json.dumps(asdict(Discovery({}, []))), failures
        result = _probe(survivors, _PROBE_TIMEOUT_SECONDS)
    return result, failures


def discover() -> Discovery:
    """Load every ``medmlx.models`` entry point; report bad ones instead of raising.

    An entry point that fails to import or validate is reported in ``errors``
    and skipped; unknown fields are reported in ``warnings`` and the model is
    kept. When several entry points declare the same model id, none of
    them is served and each is reported, so a conflict cannot silently choose a
    provider. Entry points are visited in order of distribution name, then entry
    point name.
    """

    cache_key = _discovery_cache_key()
    cached = _DISCOVERY_CACHE.get(cache_key)
    if cached is not None:
        return cached.copy()

    entries = sorted(entry_points(group=ENTRY_POINT_GROUP), key=_entry_point_key)
    # Even a third-party declaration can import a native runtime at module scope.
    # Only the child loads provider modules. One probe covers the entire cache miss.
    request = [(entry.name, entry.value, *_distribution(entry)) for entry in entries]
    decoded, failures = _isolated_declarations(request)
    payload = json.loads(decoded)
    payload["errors"].extend(failures)
    models: dict[str, ModelSpec] = {}
    for name, fields in payload["models"].items():
        # Restore the frozen tuple fields across the JSON boundary.
        for key in ("labels", "weights_from"):
            fields[key] = tuple(tuple(pair) for pair in fields[key])
        models[name] = ModelSpec(**fields)
    discovery = Discovery(models, payload["errors"], payload["warnings"])
    if len(_DISCOVERY_CACHE) >= _DISCOVERY_CACHE_LIMIT:
        _DISCOVERY_CACHE.pop(next(iter(_DISCOVERY_CACHE)))
    _DISCOVERY_CACHE[cache_key] = discovery.copy()
    return discovery


def _distribution(entry: EntryPoint) -> tuple[str | None, str | None]:
    dist = entry.dist
    return (None, None) if dist is None else (dist.name, dist.version)


def load_declarations(entries: list[tuple[str, str, str | None, str | None]]) -> str:
    """Validate declarations inside the probe, including duplicate IDs and aliases."""
    models: dict[str, ModelSpec] = {}
    errors: list[DiscoveryError] = []
    warnings: list[DiscoveryWarning] = []
    duplicates: set[str] = set()
    for name, value, package, version in entries:
        entry_point = EntryPoint(name=name, value=value, group=ENTRY_POINT_GROUP)
        label = _entry_point_label(entry_point)
        try:
            spec, unknown = _spec(entry_point, package, version)
        except (Exception, SystemExit) as error:
            errors.append({"entry_point": label, "error": f"{type(error).__name__}: {error}"})
            continue
        if unknown:
            warnings.append({
                "entry_point": label,
                "warning": f"Ignored unknown field(s): {', '.join(unknown)}",
            })
        if spec.id in models or spec.id in duplicates:
            duplicates.add(spec.id)
            errors.append(
                {"entry_point": label, "error": f"Model id {spec.id!r} is declared more than once"}
            )
            continue
        models[spec.id] = spec
    for model_id in duplicates:
        first = models.pop(model_id, None)
        if first is not None:
            errors.append(
                {
                    "entry_point": first.entry_point,
                    "error": f"Model id {model_id!r} is declared more than once",
                }
            )
    discovery = Discovery(models=models, errors=errors, warnings=warnings)
    return json.dumps(asdict(discovery), allow_nan=False)


def get_model(model_id: str) -> ModelSpec:
    """Return one discovered model, or raise ``LookupError`` naming the known ids."""

    return discover().get_model(model_id)


def resolve(reference: str) -> Callable[..., object]:
    """Import a ``module:attribute`` reference and require a callable.

    ``attribute`` may be dotted. Import and attribute errors propagate; a
    non-callable target raises ``TypeError``.
    """

    module_name, _, attribute = reference.partition(":")
    target: object = importlib.import_module(module_name)
    for part in attribute.split("."):
        target = getattr(target, part)
    if not callable(target):
        raise TypeError(f"{reference} is not callable")
    return target


def _callable_parameters(
    function: Callable[..., object], *, exclude: frozenset[str] = frozenset(),
) -> list[ParameterPayload]:
    """Extract parameter signatures and docstring descriptions from a callable."""
    descriptions = argument_descriptions(inspect.getdoc(function) or "")
    rows: list[ParameterPayload] = []
    for parameter in inspect.signature(function).parameters.values():
        if parameter.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if parameter.name in exclude:
            continue
        required = parameter.default is inspect.Parameter.empty
        rows.append(
            {
                "name": parameter.name,
                "required": required,
                "default": None if required else _json_value(parameter.default),
                "description": descriptions.get(parameter.name),
                "annotation": None
                if parameter.annotation is inspect.Parameter.empty
                else str(parameter.annotation),
            }
        )
    return rows


def parameters(spec: ModelSpec) -> list[ParameterPayload]:
    """Describe the signature and provider-authored argument prose.

    Google-style Args entries take priority. Otherwise, introductory paragraphs
    that explicitly name an argument in backticks supply its description.
    Descriptions are documentation, not inferred validation constraints. The full
    runner docstring remains available, including unsupported documentation formats.
    """
    return _callable_parameters(resolve(spec.run), exclude=frozenset({MODEL_ARGUMENT}))


def preparation_parameters(spec: ModelSpec) -> list[ParameterPayload] | None:
    """Describe the cohort/session ``load_model`` signature, or None when undeclared."""
    if spec.cohort is None:
        return None
    return _callable_parameters(resolve(spec.cohort), exclude=frozenset({MODEL_ARGUMENT}))


def train_parameters(spec: ModelSpec) -> list[ParameterPayload] | None:
    """Describe the trainer signature excluding supervisor callbacks, or None when undeclared."""
    if spec.train is None:
        return None
    return _callable_parameters(
        resolve(spec.train), exclude=frozenset({"progress", "stop_requested"}),
    )


def operation_signature(prepare: str, operation_name: str) -> inspect.Signature | None:
    """Infer a cohort model's per-case signature from ``prepare`` without loading weights.

    Works when ``prepare`` is a class or a factory annotated with its model class return type.
    Returns ``None`` when the factory lacks an evaluable class return annotation.
    """
    loader = resolve(prepare)
    target_cls: object
    if isinstance(loader, type):
        target_cls = loader
    else:
        ret_annotation: object = inspect.signature(loader).return_annotation
        if ret_annotation is inspect.Parameter.empty:
            return None
        try:
            evaluated = evaluate_annotation(loader, ret_annotation)
        except (NameError, TypeError, AttributeError, SyntaxError):
            return None
        origin = get_origin(evaluated)
        target_cls = origin if isinstance(origin, type) else evaluated
    if not isinstance(target_cls, type):
        return None
    method = cast(object, getattr(target_cls, operation_name, None))
    if not callable(method):
        return None
    sig = inspect.signature(method)
    raw_attr = cast(object, inspect.getattr_static(target_cls, operation_name, None))
    if isinstance(raw_attr, staticmethod):
        return sig
    params = list(sig.parameters.values())
    if params and params[0].kind in (
        inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD,
    ):
        return sig.replace(parameters=params[1:])
    return sig


def case_arguments(
    case: Mapping[str, JsonValue], parameters: Mapping[str, inspect.Parameter] | None,
) -> dict[str, JsonValue]:
    """Only pass the tracking ID to operations that explicitly request it."""
    result = dict(case)
    if parameters is None or "case_id" not in parameters:
        result.pop("case_id", None)
    return result


def case_signature(spec: ModelSpec) -> inspect.Signature | None:
    """Return the inferred per-case method signature for a cohort-capable model, if typed."""
    if spec.cohort is None:
        return None
    return operation_signature(spec.cohort, operation(spec))


def readiness(spec: ModelSpec) -> Readiness:
    """Report the provider/import check; this does not certify run inputs or weights."""

    try:
        if spec.readiness is None:
            resolve(spec.run)
            return {"ready": True, "reason": None, "setup_hint": None}
        report = resolve(spec.readiness)()
    except Exception as error:
        return {
            "ready": False,
            "reason": f"{type(error).__name__}: {error}",
            "setup_hint": f"Install or repair the {spec.package or spec.id} package.",
        }
    values: Mapping[str, object] = (
        cast(Mapping[str, object], report) if isinstance(report, Mapping) else {}
    )
    if not isinstance(values.get("ready"), bool):
        return {
            "ready": False,
            "reason": f"{spec.readiness} must return a mapping with a boolean 'ready'",
            "setup_hint": None,
        }
    return {
        "ready": cast(bool, values["ready"]),
        "reason": values.get("reason"),
        "setup_hint": values.get("setup_hint"),
    }


def _spec(
    entry_point: EntryPoint, package: str | None, version: str | None,
) -> tuple[ModelSpec, list[str]]:
    """Validate one declaration; return it and its unknown field names."""
    loaded: object = entry_point.load()
    value: object = loaded() if callable(loaded) else loaded
    if not isinstance(value, Mapping):
        raise TypeError("must name a mapping or a callable returning one")
    raw = cast(Mapping[str, object], value)
    # medmlx_core.ModelDeclaration types these same fields; change both together.
    unknown = sorted(
        set(raw) - set(_REQUIRED) - set(_OPTIONAL)
        - {
            "requires_weights", "setup_supported", "labels", "example_arguments",
            "peak_memory_gb", "weights_from", "input_requirements",
        }
    )
    fields: dict[str, str | None] = {}
    for key in (*_REQUIRED, *_OPTIONAL):
        item = raw.get(key)
        if item is None and key in _OPTIONAL:
            fields[key] = None
            continue
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"field {key!r} must be non-empty text")
        fields[key] = item
    run = fields["run"]
    if run is None:
        if fields["task"] == WORKFLOW_TASK:
            raise ValueError("a workflow declaration must name its 'run' function")
        run = fields["run"] = f"{entry_point.module}:{RUNNER}"
    model_id = cast(str, fields["id"])
    if not _ID.match(model_id):
        raise ValueError(f"id {model_id!r} must be lowercase letters, digits, '.', '_', or '-'")
    for key in _OPTIONAL:
        if key == "summary":
            continue
        reference = fields[key]
        if reference is not None and not _REFERENCE.match(reference):
            raise ValueError(f"field {key!r} must be a 'module:attribute' reference")
    _check_operation(cast(str, fields["task"]), run, fields["cohort"])
    requires_weights = raw.get("requires_weights", True)
    if not isinstance(requires_weights, bool):
        raise ValueError("field 'requires_weights' must be a boolean")
    setup_supported = raw.get("setup_supported", True)
    if not isinstance(setup_supported, bool):
        raise ValueError("field 'setup_supported' must be a boolean")
    weights_from = _weights_from(raw.get("weights_from"))
    if weights_from and not requires_weights:
        raise ValueError("field 'weights_from' requires weights; remove requires_weights=False")
    spec = ModelSpec(
        input_requirements=inputs.requirements(raw.get("input_requirements")),
        labels=_labels(raw.get("labels")),
        example_arguments=_example(raw.get("example_arguments")),
        peak_memory_gb=_peak(raw.get("peak_memory_gb")),
        id=model_id,
        label=cast(str, fields["label"]),
        task=cast(str, fields["task"]),
        run=run,
        readiness=fields["readiness"],
        summary=fields["summary"],
        package=package,
        version=version,
        entry_point=_entry_point_label(entry_point),
        requires_weights=requires_weights,
        setup_supported=setup_supported,
        weights_from=weights_from,
        cohort=fields["cohort"],
        train=fields["train"],
        validate_arguments=fields["validate_arguments"],
        estimate_peak_bytes=fields["estimate_peak_bytes"],
        missing_cached_files=fields["missing_cached_files"],
    )
    return spec, unknown


def _check_operation(task: str, run: str, cohort: str | None) -> None:
    """Require a known task, a runner named ``run``, and ``load_model`` cohorts."""
    if task == WORKFLOW_TASK:
        return
    if task not in TASKS:
        tasks = ", ".join((*TASKS, WORKFLOW_TASK))
        raise ValueError(f"task {task!r} must be one of: {tasks}")
    name = run.rpartition(":")[2].rpartition(".")[2]
    if name != RUNNER:
        raise ValueError(f"field 'run' must name the package's {RUNNER} function, not {name}")
    if cohort is not None and cohort.rpartition(":")[2].rpartition(".")[2] != "load_model":
        raise ValueError("field 'cohort' must name the package's load_model")


def operation(spec: ModelSpec) -> str:
    """Return the method a prepared cohort model runs for each case."""
    return RUNNER if spec.task in TASKS else spec.run.rpartition(":")[2].rpartition(".")[2]


def binds_model(function: Callable[..., object]) -> bool:
    """Whether MedMLX passes the declaration's model ID as ``model=``."""
    return MODEL_ARGUMENT in inspect.signature(function).parameters


def bound_arguments(
    spec: ModelSpec, function: Callable[..., object], arguments: Mapping[str, JsonValue],
) -> dict[str, JsonValue]:
    """Return caller arguments plus ``model=spec.id`` for a shared runner or loader.

    Raises:
        ValueError: The caller passed ``model`` to a runner that MedMLX binds.
    """
    values = dict(arguments)
    if binds_model(function):
        if MODEL_ARGUMENT in values:
            raise ValueError(
                f"{spec.id} sets model itself; remove the model argument"
            )
        values[MODEL_ARGUMENT] = spec.id
    return values


def _labels(value: object) -> tuple[tuple[int, str], ...]:
    """Validate an optional ``labels`` mapping of integer values to names."""
    if value is None:
        return ()
    if not isinstance(value, Mapping):
        raise ValueError("field 'labels' must map integer label values to names")
    labels: list[tuple[int, str]] = []
    seen: set[int] = set()
    for key, name in cast(Mapping[object, object], value).items():
        if (
            isinstance(key, bool)
            or not isinstance(key, int | str)
            or (isinstance(key, int) and key < 0)
            or (isinstance(key, str) and (not key.isascii() or not key.isdigit()))
        ):
            raise ValueError("field 'labels' keys must be non-negative integers")
        parsed = int(key)
        if parsed in seen:
            raise ValueError(f"field 'labels' has duplicate integer key {parsed}")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("field 'labels' names must be non-empty text")
        seen.add(parsed)
        labels.append((parsed, name))
    return tuple(sorted(labels))


def _peak(value: object) -> float | None:
    """Validate an optional positive ``peak_memory_gb`` number."""
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(float(value))
        or not value > 0
    ):
        raise ValueError("field 'peak_memory_gb' must be a finite positive number")
    return float(value)


def _example(value: object) -> str | None:
    """Validate optional ``example_arguments`` as one finite JSON object."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("field 'example_arguments' must be a JSON object")
    try:
        return json.dumps(value, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError) as error:
        raise ValueError(f"field 'example_arguments' must be JSON: {error}") from error


def _weights_from(value: object) -> tuple[tuple[str, str], ...]:
    """Validate a ``{run argument: model ID}`` mapping, keeping declaration order."""
    if value is None:
        return ()
    if not isinstance(value, Mapping) or not value:
        raise ValueError("field 'weights_from' must be a non-empty mapping")
    pairs: list[tuple[str, str]] = []
    for argument, model_id in cast(Mapping[object, object], value).items():
        if not isinstance(argument, str) or not argument.isidentifier():
            raise ValueError("field 'weights_from' keys must be run argument names")
        if not isinstance(model_id, str) or not _ID.match(model_id):
            raise ValueError(f"field 'weights_from' has an invalid model id for {argument!r}")
        pairs.append((argument, model_id))
    return tuple(pairs)


def _entry_point_label(entry_point: EntryPoint) -> str:
    return f"{entry_point.name} = {entry_point.value}"


def _entry_point_key(entry_point: EntryPoint) -> tuple[str, str]:
    distribution = entry_point.dist
    return ("" if distribution is None else distribution.name, entry_point.name)


def _json_value(value: object) -> JsonValue:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, tuple | list):
        return [_json_value(item) for item in cast(Sequence[object], value)]
    return str(value)
