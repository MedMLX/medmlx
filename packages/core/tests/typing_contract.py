"""Type-check contract between ``medmlx_core.typing`` and the installed MLX stubs.

Pyright checks this module; nothing runs it. Namespaces whose installed MLX stubs
match the protocol are assigned directly without casts, so an MLX upgrade that
breaks their stub signatures fails type checking.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import mlx.core as mx

    from medmlx_core.typing import MetalRuntime, RandomRuntime

    metal_runtime: MetalRuntime = mx.metal
    random_runtime: RandomRuntime = mx.random
