"""Runtime boundary validators and pinned Hub/Safetensors loaders.

The ``as_*`` helpers validate only the runtime Python/NumPy/Torch types they name,
not scientific values or tensor contents. Integer and float validators reject
``bool`` values explicitly.
"""

from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
import torch

Array = npt.NDArray[np.generic]


def as_module(value: object, what: str = "value") -> torch.nn.Module:
    """Require a ``torch.nn.Module`` and return it unchanged."""
    if not isinstance(value, torch.nn.Module):
        raise TypeError(f"{what} is {type(value).__name__}, not a torch.nn.Module")
    return value


def as_tensor(value: object, what: str = "value") -> torch.Tensor:
    """Require a ``torch.Tensor`` and return it unchanged."""
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{what} is {type(value).__name__}, not a tensor")
    return value


def as_tensors(value: object, what: str = "value") -> tuple[torch.Tensor, ...]:
    """Require a tuple or list of tensors and return them as a tuple."""
    if not isinstance(value, tuple | list):
        raise TypeError(f"{what} is {type(value).__name__}, not a sequence of tensors")
    items = cast(tuple[object, ...] | list[object], value)
    return tuple(as_tensor(entry, f"{what}[{i}]") for i, entry in enumerate(items))


def as_array(value: object, what: str = "value") -> Array:
    """Require a NumPy array and return it unchanged."""
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{what} is {type(value).__name__}, not a NumPy array")
    return cast(Array, value)


def as_str(value: object, what: str = "value") -> str:
    """Require a Python string and return it unchanged."""
    if not isinstance(value, str):
        raise TypeError(f"{what} is {type(value).__name__}, not a string")
    return value


def as_int(value: object, what: str = "value") -> int:
    """Require a plain Python int, rejecting ``bool``."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{what} is {type(value).__name__}, not an integer")
    return value


def as_ints(value: object, what: str = "value") -> tuple[int, ...]:
    """Require a list or tuple of plain Python ints, rejecting ``bool``."""
    if not isinstance(value, tuple | list):
        raise TypeError(f"{what} is {type(value).__name__}, not a sequence of integers")
    items = cast(tuple[object, ...] | list[object], value)
    return tuple(as_int(v, f"{what}[{i}]") for i, v in enumerate(items))


def as_int_pair(value: object, what: str = "value") -> tuple[int, int]:
    """Require a two-item list or tuple of plain Python ints, rejecting ``bool``."""
    if not isinstance(value, tuple | list):
        raise TypeError(f"{what} is {type(value).__name__}, not a pair")
    items = cast(tuple[object, ...] | list[object], value)
    if len(items) != 2:
        raise TypeError(f"{what} is not two integers: {items}")
    return as_int(items[0], f"{what}[0]"), as_int(items[1], f"{what}[1]")


def as_float(value: object, what: str = "value") -> float:
    """Convert a plain Python int or float, rejecting ``bool``; do not check finiteness."""
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise TypeError(f"{what} is {type(value).__name__}, not a number")
    return float(value)


def as_sequence(value: object, what: str = "value") -> tuple[object, ...]:
    """Return a tuple copy of a list or tuple, rejecting any other value."""
    if not isinstance(value, tuple | list):
        raise TypeError(f"{what} is {type(value).__name__}, not a sequence")
    return tuple(cast(tuple[object, ...] | list[object], value))


def as_str_dict(value: object, what: str = "value") -> dict[str, object]:
    """Require a dict with string keys; values and the original dict are unchanged."""
    if not isinstance(value, dict):
        raise TypeError(f"{what} is {type(value).__name__}, not a mapping")
    entries = cast(dict[object, object], value)
    if not all(isinstance(k, str) for k in entries):
        raise TypeError(f"{what} has non-string keys")
    return cast(dict[str, object], entries)


def as_state_dict(value: object, what: str = "checkpoint") -> dict[str, torch.Tensor]:
    """Copy string-keyed tensor entries from a dict; do not inspect tensor contents."""
    if not isinstance(value, dict):
        raise TypeError(f"{what} is {type(value).__name__}, not a state dict")
    entries = cast(dict[object, object], value)
    state: dict[str, torch.Tensor] = {}
    for key, tensor_value in entries.items():
        if not isinstance(key, str):
            raise TypeError(f"{what} has a non-string key {key!r}")
        state[key] = as_tensor(tensor_value, f"{what}[{key!r}]")
    return state


def unwrap(value: object, key: str) -> object:
    """``value[key]`` when ``value`` is a dict holding ``key``, else ``value`` itself."""
    result = value
    if isinstance(value, dict):
        entries = cast(dict[object, object], value)
        if key in entries:
            result = entries[key]
    return result


def hf_download(repo: str, filename: str, revision: str) -> Path:
    """One file from a pinned Hugging Face revision."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, filename, revision=revision))


def hf_snapshot(repo: str, revision: str, patterns: list[str]) -> Path:
    """The files matching ``patterns`` from a pinned Hugging Face revision."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, revision=revision, allow_patterns=patterns))


def load_safetensors(path: Path) -> dict[str, torch.Tensor]:
    """Load a Safetensors file as a copied string-keyed tensor state dict."""
    from safetensors.torch import load_file

    return as_state_dict(load_file(path), str(path))
