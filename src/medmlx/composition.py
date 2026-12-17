"""Worker-local transfer of provider-owned source images and final label maps."""

from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import AbstractContextManager, contextmanager
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, cast

from medmlx.registry import ModelSpec

if TYPE_CHECKING:
    import nibabel


@contextmanager
def capture_volumes(spec: ModelSpec) -> Generator[Mapping[Path, nibabel.Nifti1Image] | None]:
    """Opt in to the runner module's image exchange for one call.

    Providers implementing capture_volumes publish their regular files and populate
    a per-call mapping from resolved paths to identical decoded images. The caller
    owns the references after the provider exits. No arrays cross the worker channel.
    """
    module = import_module(spec.run.partition(":")[0])
    capture = cast(object, getattr(module, "capture_volumes", None))
    if capture is None:
        yield None
        return
    if not callable(capture):
        raise TypeError(f"{spec.id} capture_volumes must be a context manager factory")
    with cast("AbstractContextManager[Mapping[Path, nibabel.Nifti1Image]]", capture()) as images:
        yield images
