"""coreai-torch 0.4.3 converter surface used by medmlx-convert."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Self

from torch._ops import OperatorBase
from torch.export import ExportedProgram

class _AIProgram:
    def save_asset(self, path: Path) -> object: ...

class TorchConverter:
    def __init__(self) -> None: ...
    def add_exported_program(
        self,
        exported_program: ExportedProgram,
        *,
        input_names: Sequence[str] | None = None,
        output_names: Sequence[str] | None = None,
        state_names: Sequence[str] | None = None,
        entrypoint_name: str = "main",
    ) -> Self: ...
    def to_coreai(self, *, entrypoints: Sequence[str] | None = None) -> _AIProgram: ...

def get_decomp_table() -> dict[OperatorBase, Callable[..., object]]: ...
