"""Core ML Tools 9.0 MLModel surface used by medmlx-convert."""

from collections.abc import Mapping

import numpy as np
from coremltools import ComputeUnit
from coremltools.models import compute_plan as compute_plan
from numpy.typing import NDArray

class MLModel:
    def __init__(
        self,
        model: str,
        *,
        compute_units: ComputeUnit = ...,
        optimization_hints: dict[str, object] | None = None,
    ) -> None: ...
    def save(self, save_path: str) -> None: ...
    def predict(self, data: Mapping[str, NDArray[np.generic]]) -> dict[str, object]: ...
    def get_compiled_model_path(self) -> str: ...
