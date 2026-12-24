"""Count installed providers and weight sources in an isolated, offline process."""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

from medmlx import memory, registry, validation
from medmlx.diagnostics import ModelHealth


def inspect_models(model_id: str | None) -> ModelHealth:
    """Check provider imports without loading weights, inputs or active job records."""
    discovery = registry.discover()
    # The hub ships optional workflows even in a base install. Their dependencies
    # are only relevant when the caller selects one of those workflows.
    if model_id is None:
        specs = [spec for spec in discovery.models.values() if spec.task != registry.WORKFLOW_TASK]
    else:
        selected = discovery.models.get(model_id)
        specs = [selected] if selected is not None else []
    weights: Counter[str | None] = Counter()
    ready = 0
    peak = None
    for spec in specs:
        ready += int(registry.readiness(spec)["ready"])
        weights[validation.weights_check(spec, None, Path("."))["source"]] += 1
        if model_id is not None:
            peak = memory.peak_info(spec.id, spec.version, spec.peak_memory_gb)[
                "effective_peak_memory_gb"
            ]
    return {
        "total": len(specs), "passed": ready, "discovery_errors": len(discovery.errors),
        "cached": weights["cache"], "download": weights["download"],
        "manual": weights["manual"], "not_required": weights[None], "peak_gb": peak,
    }


if __name__ == "__main__":
    requested = json.load(sys.stdin)
    # Reserve the pipe for the report. Native extensions can write straight to
    # file descriptor 1, bypassing Python's redirect_stdout.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w") as output:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        summary = inspect_models(requested)
        json.dump(summary, output, allow_nan=False)
