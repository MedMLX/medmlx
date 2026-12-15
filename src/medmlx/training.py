"""Attach supervised progress and cooperative stop callbacks inside the training worker."""

from __future__ import annotations

import json
import os
from pathlib import Path

from medmlx.payloads import JsonValue
from medmlx.registry import resolve


def run(trainer: str, arguments: dict[str, JsonValue]) -> object:
    """Run a provider trainer and flush every completed progress event to the supervisor."""
    control = Path(os.environ["MEDMLX_WORKER_CONTROL_DIR"])
    with (control / "progress.jsonl").open("a", encoding="utf-8") as stream:
        def progress(**fields: object) -> None:
            stream.write(json.dumps(fields, allow_nan=False) + "\n")
            stream.flush()

        return resolve(trainer)(
            **arguments, progress=progress, stop_requested=(control / "stop").exists,
        )
