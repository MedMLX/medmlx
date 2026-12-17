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
import stat
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from secrets import token_hex
from tempfile import mkdtemp
from typing import cast

from medmlx_core.errors import InvalidInputError

type PathLike = str | os.PathLike[str]

# os.link errors on volumes without hard links, such as exFAT, FAT and some network
# shares: macOS reports ENOTSUP, Linux EPERM.
_NO_HARD_LINKS = frozenset({errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM})
_EXCLUSIVE = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC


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
    must write the complete file there. Only after every writer succeeds is each
    existing target hard-linked into the staging folder as its backup, without
    following symlinks, and its staged file renamed over it; ``remove`` then
    deletes stale outputs after the same backup. On volumes without hard links,
    such as exFAT, the backup is a rename, so a replaced path is briefly absent.
    If a writer, rename or removal fails, every target is restored to its
    earlier file, or removed if it had none, and the error propagates. Staging
    folders are deleted afterwards, unless restoring failed or was interrupted,
    in which case the backups are kept; a failure raises an ``OSError`` that
    names their folder. Target parents are created. Restoring and cleanup run
    only while Python unwinds: a process killed by a signal it does not handle
    keeps its staging folders, which on a volume without hard links can hold the
    only copy of an earlier file.

    Concurrent writers to the same targets need their own lock; this function
    makes one run's files consistent, not exclusive.

    Raises:
        IsADirectoryError: A target or stale output is a directory; nothing
            is replaced.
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
        for path in (*writes, *stale):
            # A backup rename would move a whole folder into staging, which cleanup deletes.
            if path.is_dir() and not path.is_symlink():
                raise IsADirectoryError(errno.EISDIR, "Cannot replace a directory", str(path))
        backups: dict[Path, Path] = {}
        changed: list[Path] = []
        # Until this step finishes or is undone, staging can hold the only earlier copy.
        cleanup = False
        try:
            for index, path in enumerate((*writes, *stale)):
                # Checked here because a stale path listed twice is already gone.
                if path.exists() or path.is_symlink():
                    if path.parent not in staging:
                        staging[path.parent] = Path(
                            mkdtemp(prefix=".medmlx-staging-", dir=path.parent)
                        )
                    backups[path] = staging[path.parent] / f"backup-{index}"
                    # Listed before each change, so an interrupt after it is still undone.
                    changed.append(path)
                    _back_up(path, backups[path])
                    if path not in partial:
                        path.unlink(missing_ok=True)
                if path in partial:
                    if path not in backups:
                        changed.append(path)
                    os.replace(partial[path], path)
        except BaseException:
            try:
                for path in reversed(changed):
                    backup = backups.get(path)
                    if backup is None:
                        path.unlink(missing_ok=True)
                    else:
                        with suppress(FileNotFoundError):  # The backup itself failed.
                            os.replace(backup, path)
            except OSError as error:
                kept = ", ".join(str(folder) for folder in staging.values())
                raise OSError(f"Cannot restore outputs; backups retained at {kept}") from error
            cleanup = True
            raise
        cleanup = True
    finally:
        if cleanup:
            for folder in staging.values():
                shutil.rmtree(folder)


def publish_new(source: PathLike, target: PathLike) -> None:
    """Publish ``source`` at ``target`` without replacing an existing file.

    Links ``source`` to ``target`` without following symlinks, so an existing
    target, including a dangling symlink or one another process creates first,
    raises ``FileExistsError`` and is kept. On volumes without hard links,
    copies ``source`` into an exclusively created target with its mode and
    modification time; readers can see a partial file while the copy fallback
    runs, and a failed copy is removed.
    """
    source_path, target_path = Path(source), Path(target)
    _publish_exclusive(source_path, target_path)


def _publish_exclusive(source_path: Path, target_path: Path) -> os.stat_result:
    # Never determine ownership by looking up the target after publication.
    info = source_path.lstat()
    try:
        os.link(source_path, target_path, follow_symlinks=False)
    except OSError as error:
        if error.errno not in _NO_HARD_LINKS:
            raise
        return _copy_to_new_file(source_path, target_path)
    return info


def publish_new_files(files: Mapping[Path, Path]) -> None:
    """Publish staged files keyed by destination, rolling back only our own writes."""
    created: dict[Path, os.stat_result] = {}
    try:
        for target, staged in files.items():
            created[target] = _publish_exclusive(staged, target)
    except OSError:
        for target, before in created.items():
            with suppress(FileNotFoundError):
                if os.path.samestat(before, target.lstat()):
                    target.unlink()
        raise


def write_atomic(
    path: PathLike,
    write: Callable[[Path], object],
    *,
    prefix: str | None = None,
    overwrite: bool = True,
) -> None:
    """Stage ``write`` in a sibling temporary file and publish it complete.

    ``write`` receives an empty file named ``prefix`` (default ``.<name>.``)
    plus random hex. Its mode is ``0o666`` less the process umask, as for
    ``publish`` outputs; ``write`` may change it. The staged file is removed if
    any step fails.

    With ``overwrite`` false, an existing target, even a dangling symlink, raises
    ``FileExistsError``, and a file another process creates first is kept. The
    staged file is hard-linked to the target. On volumes without hard links, such
    as exFAT, it is copied into an exclusively created target with its mode and
    modification time, so readers can see a partial file until the copy ends. A
    failed copy is removed.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    staged = target.parent / f"{prefix or f'.{target.name}.'}{token_hex(8)}"
    os.close(os.open(staged, _EXCLUSIVE, 0o666))
    try:
        write(staged)
        if overwrite:
            os.replace(staged, target)
            return
        publish_new(staged, target)
    finally:
        staged.unlink(missing_ok=True)


def _back_up(path: Path, backup: Path) -> None:
    """Link ``path`` as ``backup``, or rename it where hard links are unsupported."""
    try:
        os.link(path, backup, follow_symlinks=False)
    except OSError as error:
        if error.errno not in _NO_HARD_LINKS:
            raise
        os.replace(path, backup)


def _copy_to_new_file(source: Path, target: Path) -> os.stat_result:
    """Copy data, times and mode into a file that must not exist yet."""
    info = source.stat()
    mode = stat.S_IMODE(info.st_mode)
    descriptor = os.open(target, _EXCLUSIVE, mode)
    try:
        with open(descriptor, "wb", closefd=False) as stream, source.open("rb") as staged:
            # os.open applies the process umask; match the source mode explicitly.
            os.fchmod(descriptor, mode)
            shutil.copyfileobj(staged, stream)
            # Completion receipts record size and modification time. Keep metadata
            # updates on our open descriptor even if a competing writer renames it.
            stream.flush()
            os.utime(descriptor, ns=(info.st_atime_ns, info.st_mtime_ns))
            return os.fstat(descriptor)
    except BaseException:
        with suppress(FileNotFoundError):
            # exFAT may assign the final file number only after the first write.
            if os.path.samestat(os.fstat(descriptor), target.lstat()):
                target.unlink()
        raise
    finally:
        os.close(descriptor)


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
    "publish_new",
    "publish_new_files",
    "write_atomic",
]
