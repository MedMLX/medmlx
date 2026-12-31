"""Base class for models that stay loaded between runs."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Self

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime


class LoadedModel[NetworkT]:
    """A loaded network that runs many cases and frees its memory when closed.

    Subclasses set ``label``, the name used in the closed-model error, and add
    ``run``. One that holds more than the network extends :meth:`close`.
    """

    label: ClassVar[str] = "Model"

    def __init__(self, network: NetworkT, mx: MlxRuntime) -> None:
        self._network: NetworkT | None = network
        self._mx = mx

    @property
    def network(self) -> NetworkT:
        """The loaded network.

        Raises:
            RuntimeError: The model is closed.
        """
        if self._network is None:
            raise RuntimeError(f"{self.label} is closed")
        return self._network

    def close(self) -> None:
        """Drop the network and return MLX's cached memory; later calls do nothing."""
        if self._network is not None:
            self._network = None
            self._mx.clear_cache()

    def __enter__(self) -> Self:
        """Return the model, or raise ``RuntimeError`` if it is closed."""
        _ = self.network
        return self

    def __exit__(self, *_exception: object) -> None:
        self.close()


__all__ = ["LoadedModel"]
