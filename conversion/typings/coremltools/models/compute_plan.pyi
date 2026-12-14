"""Core ML Tools 9.0 compute plan inspection surface used by medmlx-convert."""

from collections.abc import Mapping

from coremltools import ComputeUnit

class MLModelStructureProgramOperation:
    @property
    def operator_name(self) -> str: ...

class MLModelStructureProgramBlock:
    @property
    def operations(self) -> list[MLModelStructureProgramOperation]: ...

class MLModelStructureProgramFunction:
    @property
    def block(self) -> MLModelStructureProgramBlock: ...

class MLModelStructureProgram:
    @property
    def functions(self) -> Mapping[str, MLModelStructureProgramFunction]: ...

class MLModelStructure:
    @property
    def program(self) -> MLModelStructureProgram | None: ...

class MLComputePlanDeviceUsage:
    @property
    def preferred_compute_device(self) -> object: ...

class MLComputePlanCost:
    @property
    def weight(self) -> float: ...

class MLComputePlan:
    @property
    def model_structure(self) -> MLModelStructure: ...
    @classmethod
    def load_from_path(
        cls, path: str, compute_units: ComputeUnit = ...,
    ) -> MLComputePlan: ...
    def get_compute_device_usage_for_mlprogram_operation(
        self, operation: MLModelStructureProgramOperation,
    ) -> MLComputePlanDeviceUsage | None: ...
    def get_estimated_cost_for_mlprogram_operation(
        self, operation: MLModelStructureProgramOperation,
    ) -> MLComputePlanCost | None: ...
