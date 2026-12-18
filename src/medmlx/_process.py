"""Construct worker commands for Python and frozen desktop applications."""

import sys


def worker_command(module: str, *args: str) -> list[str]:
    """A frozen executable dispatches -m itself and cannot parse Python flags."""
    command = [sys.executable]
    if not getattr(sys, "frozen", False):
        command.append("-I")
        if module in {"medmlx._output_worker", "medmlx._doctor"}:
            command.append("-B")
        if module in {"medmlx.worker", "medmlx._output_worker"}:
            # Enable tracebacks even for native failures during import.
            command.extend(("-X", "faulthandler"))
    return [*command, "-m", module, *args]
