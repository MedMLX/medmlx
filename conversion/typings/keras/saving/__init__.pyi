"""Keras 3.15 serialization registration helper used by medmlx-convert."""

from collections.abc import Callable

def register_keras_serializable(
    package: str = "Custom",
    name: str | None = None,
) -> Callable[[type], type]: ...
