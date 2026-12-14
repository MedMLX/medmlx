"""Safetensors PyTorch checkpoint reader used by medmlx-convert."""

from os import PathLike

from torch import Tensor

def load_file(
    filename: str | PathLike[str],
    device: str | int = "cpu",
    *,
    backend: str = "mmap",
) -> dict[str, Tensor]: ...
