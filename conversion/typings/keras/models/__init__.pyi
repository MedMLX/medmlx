"""Keras 3.15 model loading and cloning helpers used by medmlx-convert."""

from collections.abc import Callable
from os import PathLike

from keras.layers import Layer

def load_model(
    filepath: str | PathLike[str],
    custom_objects: dict[str, object] | None = None,
    compile: bool = True,
    safe_mode: bool = True,
) -> Layer: ...

def model_from_json(
    json_string: str,
    custom_objects: dict[str, object] | None = None,
) -> Layer: ...

def clone_model(
    model: Layer,
    input_tensors: object = None,
    clone_function: Callable[[Layer], Layer] | None = None,
    call_function: Callable[..., object] | None = None,
    recursive: bool = False,
) -> Layer: ...
