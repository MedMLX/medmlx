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
Shared declarations can include ``devices`` and ``tensor_contract`` for external
consumers. MedMLX does not use them to select devices or validate tensors.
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
from dataclasses import asdict, dataclass, field, replace
from difflib import get_close_matches
from importlib.metadata import EntryPoint, entry_points
from typing import cast, get_origin

from medmlx_core.cli import argument_descriptions, evaluate_annotation

from medmlx import families, inputs
from medmlx._process import worker_command
from medmlx.curation import ModelTier, default_species, default_superseded_by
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
    "tier", "superseded_by", "species", "license",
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
    tier: ModelTier | None = None
    superseded_by: str | None = None
    species: str | None = None
    license: str | None = None

    @property
    def weights_id(self) -> str | None:
        """The weight ID behind ``weights_path``, or ``None`` for a multi-model workflow."""
        if not self.weights_from:
            return self.id
        sources = dict(self.weights_from)
        return sources["weights_path"] if set(sources) == {"weights_path"} else None

    def effective_species(self) -> str:
        """Return normalized declared species, curated default species, or ``human``."""
        return default_species(self.id, self.species)

    def effective_superseded_by(self) -> str | None:
        """Return declared or curated replacement model ID when superseded."""
        return default_superseded_by(self.id, self.superseded_by)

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
            "species": self.effective_species(),
        }
        if self.tier is not None:
            payload["tier"] = self.tier
        superseded_by = self.effective_superseded_by()
        if superseded_by is not None:
            payload["superseded_by"] = superseded_by
        if self.license is not None:
            payload["license"] = self.license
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
    same_grid: bool = False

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
        same_grid = False
        if spec.input_requirements and values.get("image_paths") is not None:
            same_grid = inputs.check_channels(
                json.loads(spec.input_requirements), values["image_paths"],
            )
        nested = None
        if spec.validate_arguments:
            checked = resolve(spec.validate_arguments)(**values)
            if isinstance(checked, ProviderCall):
                nested = checked
        return cls(spec, arguments, values, nested, same_grid)


def validate_prepared(
    spec: ModelSpec, preparation: Mapping[str, JsonValue], case: Mapping[str, JsonValue],
) -> None:
    """Validate the call the prepared provider will actually execute."""
    if spec.id == "measure":
        from medmlx.workflows.measure import MeasureSession

        MeasureSession.validate_prepared(preparation, case)
    elif spec.validate_arguments or (spec.input_requirements and "image_paths" in case):
        bind_prepared(spec, preparation, dict(case))


def bind_prepared(
    spec: ModelSpec, preparation: Mapping[str, JsonValue], case: dict[str, JsonValue],
) -> ProviderCall:
    """Validate the effective direct call while dispatching only the case keywords.

    Case options include their own defaults (for example VISTA's interactive
    mode). A None default on a shared option inherits its prepared value, as
    in SIAM's regroup_regions.
    """
    from medmlx.arguments import validate_options

    if spec.cohort is None:
        raise ValueError(f"{spec.id} does not declare a prepared cohort adapter")
    loader = resolve(spec.cohort)
    options = dict(preparation)
    if binds_model(loader):
        options.setdefault(MODEL_ARGUMENT, spec.id)
        if options[MODEL_ARGUMENT] != spec.id:
            raise ValueError(f"{spec.id} sets model itself; remove the model argument")
    bound = inspect.signature(loader).bind(**options)
    validate_options(loader, bound)
    bound.apply_defaults()
    values = dict(bound.arguments)
    signature = case_signature(spec)
    if signature is not None:
        operation = signature.bind(**case)
        operation.apply_defaults()
        for name, value in operation.arguments.items():
            if value is not None or signature.parameters[name].default is not None:
                values[name] = value
    else:
        values.update(case)

    runner = resolve(spec.run)
    params = inspect.signature(runner).parameters
    combined = {
        name: cast(JsonValue, value) for name, value in values.items()
        if name in params and name != MODEL_ARGUMENT
    }
    arguments = bound_arguments(spec, runner, combined)
    # A resident adapter may replace a required one-shot input with internal state.
    if any(
        param.default is inspect.Parameter.empty and name not in arguments
        and param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        for name, param in params.items()
    ):
        return ProviderCall(spec, case, values)
    checked = ProviderCall.bind(spec, runner, arguments)
    return replace(checked, arguments=case, effective={**values, **checked.effective})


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
        """Look up an id among the models found by this discovery.

        Raises:
            LookupError: No valid declaration serves ``model_id``. When an entry
                point named ``model_id`` failed to load or validate, or several
                entry points declare the id, the message gives those discovery
                errors; otherwise it gives an install hint or the installed ids.
        """
        if model_id not in self.models:
            duplicate = _duplicate_error(model_id)
            failures = [
                f"{row['entry_point']}: {row['error']}" for row in self.errors
                if row["entry_point"].partition(" = ")[0] == model_id or row["error"] == duplicate
            ]
            if failures:
                raise LookupError(
                    f"MedMLX model {model_id!r} is installed but cannot be used: "
                    + "; ".join(failures)
                )
            installed_ids = tuple(sorted(self.models))
            known = ", ".join(installed_ids) or "none installed"
            if target := families.install_target(model_id):
                package, extra = target
                raise LookupError(
                    f"Unknown MedMLX model {model_id!r} (not installed). Install {package} "
                    f'(uv pip install {package} or uv pip install "medmlx[{extra}]"). '
                    f"Installed models: {known}"
                )
            if matches := get_close_matches(model_id, installed_ids, n=3, cutoff=0.6):
                raise LookupError(
                    f"Unknown MedMLX model {model_id!r}. Did you mean: {', '.join(matches)}? "
                    f"Installed models: {known}"
                )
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


def _probe(entries: list[_DeclarationEntry], timeout: float) -> tuple[str, str | None]:
    """Keep complete records even when subprocess.run kills and reaps a stalled child."""
    try:
        response = subprocess.run(
            worker_command("medmlx._declarations"),
            input=json.dumps([sys.path, entries]), capture_output=True, text=True,
            timeout=timeout, check=True, errors="replace",
        )
    except subprocess.TimeoutExpired as error:
        # TimeoutExpired preserves bytes even in text mode. A partial final line
        # belongs to the interrupted import, never to the next provider.
        return (error.stdout or b"").decode(errors="replace"), "Declaration probe timed out"
    except subprocess.CalledProcessError as error:
        return error.stdout or "", f"Declaration probe exited with code {error.returncode}"
    return response.stdout, None


def _declaration(line: str, label: str) -> tuple[ModelSpec | str, str]:
    """Restore a single provider's frozen fields across the private JSON boundary."""
    entry, fields, unknown = json.loads(line)
    if entry != label or not isinstance(unknown, list):
        raise ValueError("Mismatched declaration record")
    if isinstance(fields, str):
        return fields, ""
    if fields["entry_point"] != label or not isinstance(fields["id"], str):
        raise ValueError("Mismatched declaration identity")
    for key in ("labels", "weights_from"):
        fields[key] = tuple((k, v) for k, v in fields[key])
    names = ", ".join(cast(list[str], unknown))
    return ModelSpec(**fields), f"Ignored unknown field(s): {names}" if names else ""


def load_declaration(name: str, value: str, package: str | None, version: str | None) -> str:
    """Import one declaration in the probe process, keeping failures local to its entry."""
    entry = EntryPoint(name=name, value=value, group=ENTRY_POINT_GROUP)
    label = _entry_point_label(entry)
    try:
        spec, unknown = _spec(entry, package, version)
    except (Exception, SystemExit) as error:
        return json.dumps([label, f"{type(error).__name__}: {error}", []])
    return json.dumps([label, asdict(spec), unknown], allow_nan=False)


def _isolated_declarations(entries: list[_DeclarationEntry]) -> tuple[Discovery, bool]:
    """Retry only the unvisited suffix. Resolve ID conflicts once across all replies."""
    deadline = time.monotonic() + _PROBE_TIMEOUT_SECONDS
    models: dict[str, ModelSpec] = {}
    errors: list[DiscoveryError] = []
    warnings: list[DiscoveryWarning] = []
    duplicates: set[str] = set()
    complete = True
    index = 0
    for attempt in range(_MAX_ISOLATION_PROBES):
        remaining = deadline - time.monotonic()
        if index == len(entries) or remaining <= 0:
            break
        # Reserve time to resume after slow imports. The healthy path takes one child.
        timeout = remaining / 2 if index + 1 < len(entries) and attempt < 2 else remaining
        output, reason = _probe(entries[index:], timeout)
        if reason is not None:
            complete = False
        lines = iter(output.splitlines())
        while index < len(entries):
            name, value, _, _ = entries[index]
            index += 1
            label = f"{name} = {value}"
            line = next(lines, None)
            try:
                spec, warning = _declaration(line or "", label)
            except (KeyError, TypeError, ValueError, RecursionError):
                if line is not None:
                    reason = "Invalid declaration probe response"
                errors.append({
                    "entry_point": label,
                    "error": reason or "Declaration probe exited with code 0 without a reply",
                })
                complete = False
                break
            if warning:
                warnings.append({"entry_point": label, "warning": warning})
            if isinstance(spec, str):
                errors.append({"entry_point": label, "error": spec})
            elif spec.id in duplicates or spec.id in models:
                duplicates.add(spec.id)
                errors.append({"entry_point": label, "error": _duplicate_error(spec.id)})
            else:
                models[spec.id] = spec
    for name, value, _, _ in entries[index:]:
        errors.append({"entry_point": f"{name} = {value}",
                       "error": "Declaration probe isolation budget exhausted"})
    for model_id in sorted(duplicates):
        first = models.pop(model_id)
        errors.append({"entry_point": first.entry_point, "error": _duplicate_error(model_id)})
    return Discovery(models, errors, warnings), complete and index == len(entries)


def _duplicate_error(model_id: str) -> str:
    return f"Model id {model_id!r} is declared more than once"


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
    discovery, complete = _isolated_declarations(request)
    if not complete:
        return discovery
    if len(_DISCOVERY_CACHE) >= _DISCOVERY_CACHE_LIMIT:
        _DISCOVERY_CACHE.pop(next(iter(_DISCOVERY_CACHE)))
    _DISCOVERY_CACHE[cache_key] = discovery.copy()
    return discovery


def _distribution(entry: EntryPoint) -> tuple[str | None, str | None]:
    dist = entry.dist
    return (None, None) if dist is None else (dist.name, dist.version)


def get_model(model_id: str) -> ModelSpec:
    """Return one discovered model; see ``Discovery.get_model`` for the errors.

    This runs full discovery (cached per process): only loading every
    declaration finds another entry point that declares the same id, which
    makes the id ambiguous and unservable.
    """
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
            "peak_memory_gb", "weights_from", "input_requirements", "devices", "tensor_contract",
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
        if key in ("summary", "tier", "superseded_by", "species", "license"):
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
    tier: ModelTier | None
    match fields["tier"]:
        case None | "primary" | "specialist" | "benchmark" as tier:
            pass
        case _:
            raise ValueError("field 'tier' must be one of: primary, specialist, benchmark")
    superseded_by = fields["superseded_by"]
    if superseded_by is not None and not _ID.match(superseded_by):
        raise ValueError(
            f"superseded_by {superseded_by!r} must be lowercase letters, digits, '.', '_', or '-'"
        )
    species = fields["species"]
    normalized_species = None if species is None else species.strip().lower()
    weights_from = _weights_from(raw.get("weights_from"))
    if weights_from and not requires_weights:
        raise ValueError("field 'weights_from' requires weights; remove requires_weights=False")
    spec = ModelSpec(
        input_requirements=inputs.requirements(
            raw.get("input_requirements"), raw.get("example_arguments"),
        ),
        labels=tuple(sorted(label_map(raw.get("labels")).items())),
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
        tier=tier,
        superseded_by=superseded_by,
        species=normalized_species,
        license=fields["license"],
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


def label_map(value: object) -> dict[int, str]:
    """Validate an optional ``labels`` mapping of integer values to names."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("field 'labels' must map integer label values to names")
    labels: dict[int, str] = {}
    for key, name in cast(Mapping[object, object], value).items():
        if (
            isinstance(key, bool)
            or not isinstance(key, int | str)
            or (isinstance(key, int) and key < 0)
            or (isinstance(key, str) and (not key.isascii() or not key.isdigit()))
        ):
            raise ValueError("field 'labels' keys must be non-negative integers")
        parsed = int(key)
        if parsed in labels:
            raise ValueError(f"field 'labels' has duplicate integer key {parsed}")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("field 'labels' names must be non-empty text")
        labels[parsed] = name.strip()
    return labels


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
