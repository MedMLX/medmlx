"""Transformers modeling output classes used by medmlx-convert."""

import torch

class BaseModelOutputWithPooling:
    pooler_output: torch.Tensor | None
    def __init__(self, pooler_output: torch.Tensor | None = None) -> None: ...
    def __setitem__(self, key: str, value: object) -> None: ...
