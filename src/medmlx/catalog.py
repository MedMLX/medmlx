"""Offline checkpoint sources, independent of runner installation and qualification.

Run ``make catalog`` to refresh the packaged snapshot from nnunet-mlx.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files
from typing import Literal


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """Source metadata and intended runner; an entry does not qualify its checkpoint."""

    id: str
    label: str
    model_id: str
    source_url: str
    dataset: str
    input_channels: tuple[str, ...]
    integration: Literal["named_adapter", "catalog_only"]
    asset_hint: str


CHECKPOINTS = tuple(
    Checkpoint(
        id=row["id"],
        label=row["label"],
        model_id=row["model_id"],
        source_url=row["source_url"],
        dataset=row["dataset"],
        input_channels=tuple(row["input_channels"]),
        integration="named_adapter",
        asset_hint=row["asset_hint"],
    )
    for row in json.loads(files("medmlx").joinpath("_nnunet.json").read_text(encoding="utf-8"))
)
