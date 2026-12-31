"""Parse CLI arguments against the installed provider signature."""

from __future__ import annotations

import builtins
import inspect
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal, get_args, get_origin

from medmlx_core.cli import annotation_members, evaluate_annotation

from medmlx import registry
from medmlx.payloads import JsonValue

_SCALARS: tuple[object, ...] = (bool, int, float)


def text_arguments(model_id: str, text: Mapping[str, str]) -> dict[str, JsonValue]:
    """Convert command-line text values to the types the model's runner declares.

    Each value is converted by its parameter's evaluated annotation, ignoring
    ``None``: an annotation that admits a string or path keeps the text, ``bool``
    accepts only ``true`` or ``false``, ``int`` takes an integer and ``float`` a
    finite number. In a union of strings and scalars such as ``str | int``, text
    that would parse as one of the scalars is ambiguous and rejected; other text
    stays a string. Ambiguous values, lists, mappings and unannotated parameters
    have to be given as JSON by the caller instead.

    Raises:
        LookupError: ``model_id`` is not a discovered model.
        ValueError: A name is not one of the runner's parameters, a value does
            not parse as its declared scalar type, or the type cannot be written
            as plain text.
    """
    spec = registry.get_model(model_id)
    runner = registry.resolve(spec.run)
    # Only the named parameters' annotations are evaluated. Adapters keep types
    # from their MLX modules (often the return type) behind TYPE_CHECKING so the
    # declaration stays importable on any host; evaluating the whole signature
    # would raise NameError for those.
    declared = inspect.signature(runner).parameters
    converted: dict[str, JsonValue] = {}
    for name, value in text.items():
        parameter = declared.get(name)
        if parameter is None or parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD,
        ):
            if name == "series_uid":
                converted[name] = value
                continue
            raise ValueError(
                f"{model_id} has no argument {name!r}; choose: {', '.join(declared)}"
            )
        converted[name] = _text_value(
            name, value, evaluate_annotation(runner, parameter.annotation)
        )
    return converted


def _is_text(member: object) -> bool:
    """Whether a plain string satisfies ``member``: ``str``, a path type or string literals."""
    if get_origin(member) is Literal:
        return all(isinstance(choice, str) for choice in get_args(member))
    kind = get_origin(member) or member
    # os.PathLike and pathlib paths define __fspath__ on the class; str does not.
    return kind is str or (isinstance(kind, type) and hasattr(kind, "__fspath__"))


def _text_value(name: str, value: str, annotation: object) -> JsonValue:
    members, _ = annotation_members(annotation)
    if any(_is_text(member) for member in members):
        # In a union such as ``str | int``, "3" could mean either member.
        scalars = [member for member in members if member in _SCALARS]
        if not any(_parses_as(member, value) for member in scalars):
            return value
        raise ValueError(
            f"Argument {name!r} has type {_spelled(annotation)}, so {value!r} is ambiguous; "
            f"pass it as JSON with {name}:={value} or {name}:='\"{value}\"'"
        )
    try:
        match members:
            case [builtins.bool]:
                if value not in ("true", "false"):
                    raise ValueError
                return value == "true"
            case [builtins.int]:
                return int(value)
            case [builtins.float]:
                number = float(value)
                if not math.isfinite(number):
                    raise ValueError
                return number
            case _:
                pass
    except ValueError:
        raise ValueError(
            f"Argument {name!r} expects {_spelled(annotation)}, got {value!r}"
        ) from None
    raise ValueError(
        f"Argument {name!r} has type {_spelled(annotation)}; pass it as JSON with {name}:=VALUE"
    )


def _parses_as(scalar: object, value: str) -> bool:
    try:
        _text_value("", value, scalar)
    except ValueError:
        return False
    return True


def _spelled(annotation: object) -> str:
    if annotation is inspect.Parameter.empty:
        return "no declared type"
    if isinstance(annotation, type):
        return annotation.__name__
    return str(annotation).replace("collections.abc.", "")


def validate_options(
    runner: Callable[..., object], bound: inspect.BoundArguments,
) -> None:
    """Check unambiguous scalar and literal options without evaluating return types."""
    for name, value in bound.arguments.items():
        param = bound.signature.parameters[name]
        if param.annotation is inspect.Parameter.empty:
            continue
        annotation = evaluate_annotation(runner, param.annotation)
        members, optional = annotation_members(annotation)
        if value is None and (optional or param.default is None):
            continue
        if members and all(get_origin(member) is Literal for member in members):
            choices = [item for member in members for item in get_args(member)]
            if not any(type(value) is type(item) and value == item for item in choices):
                raise ValueError(f"{name} must be one of {choices}")
        elif members == [bool] and type(value) is not bool:
            raise ValueError(f"{name} must be boolean")
        elif members == [int] and type(value) is not int:
            raise ValueError(f"{name} must be an integer")
        elif members == [float] and (
            isinstance(value, bool) or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number")
        elif members == [str] and not isinstance(value, str):
            raise ValueError(f"{name} must be text")
        if (
            name in {"batch_size", "sw_batch_size", "slice_batch_size", "prompt_batch_size"}
            and type(value) is int and value < 1
        ):
            raise ValueError(f"{name} must be a positive integer")
        if name == "output_dir" and (not isinstance(value, str | Path) or not str(value).strip()):
            raise ValueError("output_dir must be a nonempty path")
