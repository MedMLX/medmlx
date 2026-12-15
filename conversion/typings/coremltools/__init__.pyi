"""Core ML Tools 9.0 public conversion surface used by medmlx-convert."""

from collections.abc import Sequence
from enum import Enum

from coremltools import models as models
from numpy.typing import DTypeLike

class ComputeUnit(Enum):
    ALL = 1
    CPU_AND_GPU = 2
    CPU_ONLY = 3
    CPU_AND_NE = 4

class precision(Enum):
    FLOAT16 = "float16"
    FLOAT32 = "float32"

class target(Enum):
    macOS15 = 9

class SpecializationStrategy(Enum):
    Default = 1
    FastPrediction = 2

class TensorType:
    def __init__(
        self,
        name: str | None = None,
        shape: Sequence[int] | None = None,
        dtype: DTypeLike | None = None,
        default_value: object = None,
    ) -> None: ...

def convert(
    model: object,
    source: str = "auto",
    inputs: Sequence[TensorType] | None = None,
    outputs: Sequence[TensorType] | None = None,
    *,
    minimum_deployment_target: target | None = None,
    convert_to: str | None = None,
    compute_precision: precision | None = None,
    skip_model_load: bool = False,
    compute_units: ComputeUnit = ...,
) -> models.MLModel: ...
