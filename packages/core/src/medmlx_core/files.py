"""Check runner inputs and output targets, and publish a run's files together.

Every MedMLX runner takes keyword paths, refuses to replace existing outputs
unless ``overwrite`` is true, and must never leave a mix of old and new files
behind. These helpers hold that contract so runtimes don't each copy it:

- ``input_file`` and ``input_channels`` check caller paths before weights load.
- ``output_targets`` turns ``output_dir`` and role file names into checked paths.
- ``publish`` writes each file into a private staging folder next to its
  target, then replaces the targets together and restores the earlier files if
  any step fails.

Returned paths preserve explicit symlinks. Checks resolve them to detect aliases
and keep output folders within the requested directory. No file contents are read.
"""

from __future__ import annotations

import errno
import os
import shutil
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from pathlib import Path
from tempfile import mkdtemp, mkstemp
from typing import cast

from medmlx_core.errors import InvalidInputError

type PathLike = str | os.PathLike[str]


def input_file(name: str, value: PathLike) -> Path:
    """Return the existing input file named by argument ``name``.

    Raises:
        InvalidInputError: ``value`` is not a path, or names no regular file.
    """
    path = _path(name, value)
    if not path.is_file():
        raise InvalidInputError(f"{name} not found: {path}")
    return path


def input_channels(
    image_paths: Mapping[str, PathLike], channels: Sequence[str],
) -> dict[str, Path]:
    """Return a case's channel files in the model's channel order.

    ``image_paths`` maps each of the model's ``channels`` to one existing file.
    Keys must match exactly, so a swapped or missing channel fails instead of
    silently changing the network input.

    Raises:
        InvalidInputError: ``image_paths`` is not a mapping, its keys differ from
            ``channels``, or a channel file does not exist.
    """
    check_channel_names(image_paths, channels)
    return {name: input_file(f"image_paths[{name!r}]", image_paths[name]) for name in channels}


def check_channel_names(image_paths: object, channels: Sequence[str]) -> None:
    """Check the channel mapping before resolving or opening any files."""
    if not isinstance(image_paths, Mapping):
        raise InvalidInputError(
            f"image_paths must map each channel to a file: {', '.join(channels)}"
        )
    given = set(cast(Mapping[object, object], image_paths))
    expected = set(channels)
    if given != expected:
        missing = [name for name in channels if name not in given]
        extra = sorted(str(name) for name in given - expected)
        problems = [f"missing {', '.join(missing)}"] if missing else []
        problems += [f"unexpected {', '.join(extra)}"] if extra else []
        raise InvalidInputError(
            f"image_paths needs exactly {', '.join(channels)}; {'; '.join(problems)}"
        )


def output_targets(
    output_dir: PathLike, files: Mapping[str, str], *, overwrite: bool,
    inputs: Iterable[PathLike] = (),
) -> dict[str, Path]:
    """Return absolute output paths by role, after checking them against the run.

    ``files`` maps each output role to its file name inside ``output_dir``.
    Nothing is created; ``publish`` creates ``output_dir`` when it writes.

    Raises:
        InvalidInputError: ``overwrite`` is not a bool; ``output_dir`` or one of its
            parents is not a directory; a name is empty, absolute or contains
            a parent traversal; a nested folder leaves the output directory or
            conflicts with a file; a target is a directory, or exists (a
            dangling symlink counts) without ``overwrite``; or a target is the same
            path or file as an input or another target.
    """
    if not isinstance(cast(object, overwrite), bool):
        raise InvalidInputError("overwrite must be true or false")
    root = _path("output_dir", output_dir).absolute()
    if any(_invalid_folder(path) for path in (root, *root.parents)):
        raise InvalidInputError(f"output_dir is not a directory: {root}")
    targets: dict[str, Path] = {}
    for role, name in files.items():
        relative = Path(name)
        if not relative.name or relative.is_absolute() or ".." in relative.parts:
            raise InvalidInputError(f"Output {role} must name a file inside output_dir")
        targets[role] = root / relative
    for path in targets.values():
        if path.is_dir():
            raise InvalidInputError(f"Output path is a directory: {path}")
        if (path.exists() or path.is_symlink()) and not overwrite:
            raise InvalidInputError(f"Output exists: {path}; pass overwrite=True to replace it")
    _check_output_folders(root, targets.values())
    # Index each file once. Repeated comparisons otherwise resolve the same paths
    # for every input/output combination in a run.
    occupied: dict[Path | tuple[int, int], Path] = {}
    for path in targets.values():
        key = _file_key(path)
        if key in occupied:
            raise InvalidInputError(f"Outputs {occupied[key]} and {path} are the same file")
        occupied[key] = path
    for value in inputs:
        source = Path(value).expanduser()
        if (target := occupied.get(_file_key(source))) is not None:
            raise InvalidInputError(f"Output {target} would replace input {source}")
    return targets


def publish(
    writes: Mapping[Path, Callable[[Path], object]], *, remove: Iterable[Path] = (),
) -> None:
    """Write a run's files and replace their targets together.

    Each writer receives a fresh path in a private staging folder created next
    to its target (in the same filesystem, so the final rename is atomic) and
    must write the complete file there. Only after every writer succeeds are
    existing targets hard-linked as backups, without following symlinks, and the
    staged files renamed over them; ``remove`` then deletes stale outputs. If a
    writer, rename or removal fails, every target is restored to its earlier
    file, or removed if it had none, and the error propagates. Staging folders
    are deleted afterwards, unless restoring failed, in which case the backups
    are kept and an ``OSError`` names their folder. Target parents are created.

    Concurrent writers to the same targets need their own lock; this function
    makes one run's files consistent, not exclusive.
    """
    if not writes:
        raise ValueError("publish needs at least one output")
    staging: dict[Path, Path] = {}
    cleanup = True
    try:
        partial: dict[Path, Path] = {}
        for index, (target, write) in enumerate(writes.items()):
            folder = target.parent
            if folder not in staging:
                folder.mkdir(parents=True, exist_ok=True)
                staging[folder] = Path(mkdtemp(prefix=".medmlx-staging-", dir=folder))
            partial[target] = staging[folder] / f"{index}-{target.name}"
            write(partial[target])
        # Renaming or unlinking affects the directory entry, not the file a
        # final symlink points to. A parent alias can name the new output itself.
        stale = [path for path in remove if path not in writes]
        if stale:
            destinations = {target.parent.resolve() / target.name for target in writes}
            stale = [
                path for path in stale if path.parent.resolve() / path.name not in destinations
            ]
        backups: dict[Path, Path] = {}
        for index, path in enumerate((*writes, *stale)):
            if path.exists() or path.is_symlink():
                if path.parent not in staging:
                    staging[path.parent] = Path(mkdtemp(prefix=".medmlx-staging-", dir=path.parent))
                backups[path] = staging[path.parent] / f"backup-{index}"
                os.link(path, backups[path], follow_symlinks=False)
        changed: list[Path] = []
        try:
            for target, staged in partial.items():
                os.replace(staged, target)
                changed.append(target)
            for path in stale:
                if path.exists() or path.is_symlink():
                    path.unlink()
                    changed.append(path)
        except BaseException:
            try:
                for path in reversed(changed):
                    backup = backups.get(path)
                    if backup is None:
                        path.unlink(missing_ok=True)
                    else:
                        os.replace(backup, path)
            except OSError as error:
                cleanup = False
                kept = ", ".join(str(folder) for folder in staging.values())
                raise OSError(f"Cannot restore outputs; backups retained at {kept}") from error
            raise
    finally:
        if cleanup:
            for folder in staging.values():
                shutil.rmtree(folder)


def write_atomic(
    path: PathLike,
    write: Callable[[Path], object],
    *,
    prefix: str | None = None,
    overwrite: bool = True,
) -> None:
    """Stage ``write`` in a sibling temporary file and publish it atomically."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = mkstemp(prefix=prefix or f".{target.name}.", dir=target.parent)
    os.close(descriptor)
    staged = Path(temporary_name)
    try:
        write(staged)
        if overwrite:
            os.replace(staged, target)
        else:
            os.link(staged, target)
    finally:
        staged.unlink(missing_ok=True)


def _path(name: str, value: object) -> Path:
    if not isinstance(value, str | os.PathLike):
        raise InvalidInputError(f"{name} must be a path")
    text = os.fspath(cast(PathLike, value))
    if not text.strip():
        raise InvalidInputError(f"{name} must be a path")
    return Path(text).expanduser()


def _file_key(path: Path) -> Path | tuple[int, int]:
    """Use the inode for existing files and the resolved name for future files."""
    try:
        info = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return path.resolve()
    except OSError as error:
        if error.errno == errno.ELOOP:
            # A circular leaf symlink can still be replaced as a directory entry.
            return path.parent.resolve() / path.name
        raise
    return info.st_dev, info.st_ino


def _invalid_folder(path: Path) -> bool:
    """A directory may be created, but a broken link cannot become one."""
    return not path.is_dir() and (path.exists() or path.is_symlink())


def _check_output_folders(root: Path, targets: Collection[Path]) -> None:
    """Reject nested outputs that escape the root or need a file as a parent."""
    folders = {path.parent for path in targets if path.parent != root}
    if not folders:
        return
    base = root.resolve()
    names = {path.parent.resolve() / path.name for path in targets}
    for folder in folders:
        resolved = folder.resolve()
        if not resolved.is_relative_to(base):
            raise InvalidInputError(f"Output folder must be inside output_dir: {folder}")
        for parent in (folder, *folder.parents):
            if parent == root:
                break
            if _invalid_folder(parent) or parent.resolve() in names:
                raise InvalidInputError(f"Output parent is not a directory: {parent}")


__all__ = [
    "PathLike",
    "check_channel_names",
    "input_channels",
    "input_file",
    "output_targets",
    "publish",
    "write_atomic",
]
