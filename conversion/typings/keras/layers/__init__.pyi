"""Keras 3.15 layer surface on the PyTorch backend used by medmlx-convert."""

from os import PathLike
from typing import Self

import torch

class Layer(torch.nn.Module):
    dtype_policy: object
    def get_config(self) -> dict[str, object]: ...
    @classmethod
    def from_config(cls, config: dict[str, object]) -> Self: ...
    def load_weights(
        self, filepath: str | PathLike[str], skip_mismatch: bool = False,
    ) -> None: ...

class MaxPooling3D(Layer):
    pool_size: tuple[int, int, int]
    strides: tuple[int, int, int]
    data_format: str

class UpSampling3D(Layer):
    size: tuple[int, int, int]
    data_format: str
