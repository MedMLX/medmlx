"""Record the source checkpoint, configuration and checkout used by a recipe."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from enum import StrEnum
from importlib.metadata import version
from pathlib import Path, PurePosixPath


class SourceKind(StrEnum):
    """Whether a build consumed a released checkpoint or generated synthetic inputs."""

    RELEASED = "released"
    SYNTHETIC = "synthetic"
    UNVERIFIED = "unverified_checkpoint"


@dataclass(frozen=True)
class SourceRevision:
    """A checkout revision and whether local changes were present during capture."""

    repository: str
    revision: str
    dirty: bool

    @classmethod
    def capture(cls, root: Path) -> SourceRevision:
        """Record the checkout state without walking or hashing its source files."""
        revision = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                  check=True, capture_output=True, text=True).stdout.strip()
        status = subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                                check=True, capture_output=True, text=True).stdout
        return cls(root.name, revision, bool(status))


@dataclass(frozen=True)
class PinnedGitSource:
    """Text and identity read from one immutable path in a pinned Git commit."""

    source: Path
    path: str
    revision: str
    text: str


def _git_object(repository: Path, *arguments: str) -> bytes:
    """Run a non-interactive Git object query without caller Git overrides."""
    environment = {
        name: value for name, value in os.environ.items() if not name.startswith("GIT_")
    }
    environment.update({
        "GIT_NO_REPLACE_OBJECTS": "1",
        "GIT_TERMINAL_PROMPT": "0",
    })
    return subprocess.run(
        [
            "git", "--no-pager", "--no-replace-objects", "-C", str(repository),
            *arguments,
        ],
        check=True,
        capture_output=True,
        env=environment,
    ).stdout


def read_pinned_git_source(source: Path, *, revision: str, path: str) -> PinnedGitSource:
    """Read ``path`` from an exact commit, never from caller-controlled worktree bytes."""
    git_path = PurePosixPath(path)
    if (not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", revision)
            or git_path.is_absolute() or ".." in git_path.parts
            or git_path.as_posix() in {"", "."}):
        raise ValueError("Pinned Git source requires a full revision and repository-relative path")

    resolved_source = source.resolve(strict=True)
    try:
        checkout_text = _git_object(
            resolved_source.parent, "rev-parse", "--path-format=absolute", "--show-toplevel",
        ).decode("utf-8").strip()
        checkout = Path(checkout_text).resolve(strict=True)
        expected_source = (checkout / Path(*git_path.parts)).resolve(strict=True)
        if resolved_source != expected_source:
            raise ValueError(f"Source must point to the checkout's {git_path.as_posix()}")
        resolved_revision = _git_object(
            checkout, "rev-parse", "--verify", f"{revision}^{{commit}}",
        ).decode("ascii").strip()
        if resolved_revision != revision:
            raise ValueError(f"Git object did not resolve to pinned revision {revision}")
        _git_object(checkout, "fsck", "--strict", "--no-dangling", revision)
        content = _git_object(
            checkout, "cat-file", "blob", f"{revision}:{git_path.as_posix()}",
        )
    except subprocess.CalledProcessError as error:
        raise ValueError(
            f"Cannot read pinned Git source {revision}:{git_path.as_posix()}"
        ) from error

    return PinnedGitSource(
        source=resolved_source,
        path=git_path.as_posix(),
        revision=resolved_revision,
        text=content.decode("utf-8"),
    )


@dataclass(frozen=True)
class BuildSource:
    """The consumed checkpoint, its release, recipe settings and installed packages."""

    kind: SourceKind
    checkpoint: str | None
    origin: str
    configuration: dict[str, str]
    recipe: str
    revision: SourceRevision
    packages: dict[str, str]

    @classmethod
    def capture(
        cls, recipe: Path, checkpoint: Path | None = None, *, origin: str = "",
        configuration: dict[str, str] | None = None, synthetic: bool = False,
        unverified_checkpoint: bool = False,
    ) -> BuildSource:
        """Record source declarations and the Git checkout containing the recipe."""
        if not synthetic and (checkpoint is None or not origin):
            raise ValueError("A released build requires its checkpoint path and origin")
        # The recipe owns source identity even when the converter is installed as a wheel.
        recipe = recipe.resolve()
        checkout = subprocess.run(
            ["git", "-C", str(recipe.parent), "rev-parse", "--show-toplevel"],
            check=True, capture_output=True, text=True,
        )
        root = Path(checkout.stdout.strip())
        packages = {name: version(name) for name in (
            "torch", "coreai-core", "coreai-torch", "coremltools", "numpy", "monai",
            "nnunetv2", "transformers", "keras", "h5py", "safetensors",
        )}
        kind = SourceKind.SYNTHETIC if synthetic else SourceKind.RELEASED
        if unverified_checkpoint:
            if synthetic:
                raise ValueError("Synthetic inputs cannot declare a checkpoint origin")
            kind = SourceKind.UNVERIFIED
        return cls(kind, None if checkpoint is None else checkpoint.as_posix(), origin,
                   configuration or {}, recipe.relative_to(root).as_posix(),
                   SourceRevision.capture(root), packages)
