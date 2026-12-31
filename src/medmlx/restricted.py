"""Pinned filesystem capabilities for MCP restricted-root operations.

Restricted requests never hand a checked pathname to a later parser or worker.
Inputs are copied through descriptors opened beneath the pinned root, while
outputs are staged privately and published through parent descriptors retained
for the request's lifetime.
"""

from __future__ import annotations

import ctypes
import errno
import json
import os
import shutil
import stat
import sys
import threading
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, closing, contextmanager, suppress
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, cast
from uuid import uuid4

from medmlx.payloads import JsonValue

_PATH_KEY_SUFFIXES = (
    "_path", "_paths", "_dir", "_dirs", "_directory", "_directories", "_file", "_files",
)
_PATH_KEYS = frozenset({"mask", "checkpoint"})
_OPEN_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
_SYMLINK_LIMIT = 40
# Darwin <sys/clonefile.h> flags: never follow symlinks and keep caller ownership.
_CLONE_NOFOLLOW = 0x0001
_CLONE_NOOWNERCOPY = 0x0002
_CLONE_FLAGS = _CLONE_NOFOLLOW | _CLONE_NOOWNERCOPY
_CLONE_FALLBACK_ERRNOS = frozenset({
    errno.EXDEV,
    errno.ENOTSUP,
    errno.EOPNOTSUPP,
    errno.EPERM,
    errno.EINVAL,
    errno.ENOSYS,
})
# os.link errors on volumes without hard links, such as exFAT, FAT and some network
# shares: macOS reports ENOTSUP, Linux EPERM.
_NO_HARD_LINKS = frozenset({errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM})


@cache
def _libc_fclonefileat() -> Callable[[int, int, bytes, int], int] | None:
    """Resolve Darwin ``fclonefileat`` once, or return None off macOS."""
    if sys.platform != "darwin":
        return None
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        fn = libc.fclonefileat
    except (OSError, AttributeError):
        return None
    fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
    fn.restype = ctypes.c_int
    return cast(Callable[[int, int, bytes, int], int], fn)


def _clone_fd_to_dir(src_fd: int, dst_dir_fd: int, name: str) -> bool:
    """Attempt an APFS copy-on-write clone from a pinned fd into a pinned directory.

    Returns True when cloned, or False when the host/filesystem requires streaming copy.
    Raises OSError on unexpected errors (such as ENOSPC or EEXIST).
    """
    fn = _libc_fclonefileat()
    if fn is None:
        return False
    ctypes.set_errno(0)
    rc = fn(src_fd, dst_dir_fd, os.fsencode(name), _CLONE_FLAGS)
    if rc == 0:
        return True
    err = ctypes.get_errno()
    if err in _CLONE_FALLBACK_ERRNOS:
        return False
    raise OSError(err, os.strerror(err), name)


class RestrictedPathError(OSError):
    """A path that cannot be represented safely beneath the restricted root."""


@dataclass(frozen=True, slots=True)
class _Occurrence:
    text: str
    output: bool


@dataclass(slots=True)
class _OutputTarget:
    relative: Path
    parent: int
    name: str
    stage: Path
    existed: bool
    original_files: dict[Path, tuple[int, int, int]]
    # Parent folders that did not exist at staging, created beneath ``parent`` on publish.
    missing: tuple[str, ...] = ()
    original_dirs: set[Path] = field(default_factory=set[Path])

    # Only ordinary files reached without traversing a link can be removed.
    source_dirs: dict[Path, tuple[int, int]] = field(default_factory=dict[Path, tuple[int, int]])
    sources: dict[Path, tuple[int, int, int, int, int]] = field(
        default_factory=dict[Path, tuple[int, int, int, int, int]],
    )

    def remove_stale(self, staged: Path) -> None:
        """Propagate a worker deletion only if the original file is still in place."""
        relative = staged.relative_to(self.stage.parent)
        parent = os.dup(self.parent)
        try:
            current = self.stage.parent
            for part in relative.parent.parts:
                current /= part
                child = os.open(part, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=parent)
                os.close(parent)
                parent = child
                folder = os.fstat(parent)
                if self.source_dirs.get(current) != (folder.st_dev, folder.st_ino):
                    return
            info = os.stat(relative.name, dir_fd=parent, follow_symlinks=False)
            if stat.S_ISREG(info.st_mode) and _stage_identity(info) == self.sources[staged]:
                os.unlink(relative.name, dir_fd=parent)
        except FileNotFoundError:
            pass
        finally:
            os.close(parent)

    def validate_destination(self, stage_fd: int, stage_info: os.stat_result) -> None:
        """Check destination compatibility without creating missing parent folders."""
        parent = self.parent
        opened: int | None = None
        try:
            for part in self.missing:
                try:
                    child = os.open(part, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=parent)
                except FileNotFoundError:
                    return
                except OSError as error:
                    if error.errno in (errno.ELOOP, errno.ENOTDIR):
                        raise RestrictedPathError(
                            f"Output parent is not an ordinary folder: {self.relative}"
                        ) from error
                    raise
                if opened is not None:
                    os.close(opened)
                opened = child
                parent = child
            _validate_destination_fd(
                parent,
                self.name,
                existed=self.existed,
                src_fd=stage_fd,
                stage_info=stage_info,
                stage_path=self.stage,
                original_files=self.original_files,
                original_dirs=self.original_dirs,
            )
        finally:
            if opened is not None:
                os.close(opened)

    def create_parents(self) -> None:
        """Create the missing parent folders through the pinned ancestor descriptor."""
        while self.missing:
            part = self.missing[0]
            with suppress(FileExistsError):
                os.mkdir(part, dir_fd=self.parent)
            try:
                child = os.open(part, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=self.parent)
            except OSError as error:
                if error.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise RestrictedPathError(
                        f"Output parent is not an ordinary folder: {self.relative}"
                    ) from error
                raise
            os.close(self.parent)
            self.parent = child
            self.missing = self.missing[1:]

    def close(self) -> None:
        with suppress(OSError):
            os.close(self.parent)


def is_path_key(key: str) -> bool:
    """Recognize provider path parameters at any nesting depth."""
    return key.endswith(_PATH_KEY_SUFFIXES) or key in _PATH_KEYS


def _map_paths(
    value: JsonValue | Mapping[str, JsonValue] | tuple[JsonValue, ...],
    replace: Callable[[str, bool], str], *,
    check_all: bool = False, output: bool = False,
) -> JsonValue:
    """Map non-empty strings held by path-named keys, preserving the JSON shape."""
    if isinstance(value, str):
        return replace(value, output) if check_all and value.strip() else value
    if isinstance(value, list | tuple):
        return [
            _map_paths(item, replace, check_all=check_all, output=output)
            for item in value
        ]
    if isinstance(value, Mapping):
        mapped: dict[str, JsonValue] = {}
        for key, item in value.items():
            is_path = is_path_key(key)
            mapped[key] = _map_paths(
                item,
                replace,
                check_all=check_all or is_path,
                output=output or (is_path and key.startswith("output")),
            )
        return mapped
    return value


def path_arguments(
    arguments: dict[str, JsonValue], *, outputs: bool | None, root: Path | None = None,
) -> list[Path]:
    """Collect paths recognized by staging, including both roles when outputs is None."""
    paths: list[Path] = []

    def collect(text: str, output: bool) -> str:
        if outputs is None or output == outputs:
            candidate = Path(text.strip() if root is not None else text).expanduser()
            paths.append((root / candidate if root is not None else candidate).resolve())
        return text

    _map_paths(arguments, collect)
    return paths


def _copy_json(value: JsonValue, replace: Callable[[str], str]) -> JsonValue:
    if isinstance(value, str):
        return replace(value)
    if isinstance(value, list):
        return [_copy_json(item, replace) for item in value]
    if isinstance(value, dict):
        return {key: _copy_json(item, replace) for key, item in value.items()}
    return value


def relative_values(value: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Make staged cohort paths portable across successive worker directories."""
    prefix = str(Path.cwd()) + os.sep

    def portable(text: str) -> str:
        # A literal ~ beneath the mirror must remain a relative name on replay.
        if text.startswith(prefix + "~"):
            return "./" + text[len(prefix):]
        return text.replace(prefix, "")

    return cast(dict[str, JsonValue], _copy_json(value, portable))


def _lexical(relative: Path) -> Path:
    """Collapse ``..`` as text, for a path that is reported or checked but never opened."""
    return Path(os.path.normpath(relative))


def _output_name(relative: Path) -> str:
    """Return an output target's final name; neither the root nor ``..`` can be a target."""
    if not relative.parts:
        raise RestrictedPathError("The restricted root itself cannot be an output target")
    if relative.name == "..":
        raise RestrictedPathError(f"Output paths cannot end in '..': {relative}")
    return relative.name


@dataclass(slots=True, frozen=True)
class _CachedInput:
    source: tuple[int, int, int, int, int]
    stage: tuple[int, int, int, int, int]


# Guards against staging a whole home or volume by mistake; study folders,
# multi-series DICOM and cohorts stay far below it.
MAX_STAGED_ENTRIES = 1 << 20
# Free space left on the workspace volume after copying staged inputs.
_STAGING_RESERVE_BYTES = 1 << 30


def staging_bytes(workspace: Path) -> int:
    """Bytes a staging copy may write: the workspace volume's free space less a reserve."""
    return max(0, shutil.disk_usage(workspace).free - _STAGING_RESERVE_BYTES)


@dataclass(slots=True)
class _CopyBudget:
    """Bound copied snapshot storage while traversing and copying open files.

    Clones and reused stages share the source's blocks, so only byte copies spend
    ``remaining_bytes``.
    """

    remaining_bytes: int
    remaining_entries: int
    max_entries: int = field(init=False)

    def __post_init__(self) -> None:
        self.max_entries = self.remaining_entries

    def entry_limit(self) -> RestrictedPathError:
        """Name the request's limit, so a caller can split a cohort to fit it."""
        return RestrictedPathError(
            "Restricted input exceeds the staging entry limit of "
            f"{self.max_entries} files and folders per request"
        )

    def copy(self, descriptor: int, parent_fd: int, name: str, size: int) -> None:
        if self._clone(descriptor, parent_fd, name):
            return
        if size > self.remaining_bytes:
            raise RestrictedPathError(
                "Restricted input does not fit in the free space of the staging volume"
            )
        with suppress(FileNotFoundError):
            existing = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            if stat.S_ISDIR(existing.st_mode):
                raise RestrictedPathError(f"Staging destination is a directory: {name}")
            os.unlink(name, dir_fd=parent_fd)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW
        target_fd = os.open(name, flags, 0o600, dir_fd=parent_fd)
        try:
            writer = os.fdopen(target_fd, "wb")
        except BaseException:
            os.close(target_fd)
            with suppress(FileNotFoundError):
                os.unlink(name, dir_fd=parent_fd)
            raise
        try:
            with os.fdopen(os.dup(descriptor), "rb") as source, writer:
                while chunk := source.read(min(self.remaining_bytes + 1, 1024 * 1024)):
                    if len(chunk) > self.remaining_bytes:
                        raise RestrictedPathError(
                            "Restricted input does not fit in the free space of the staging volume"
                        )
                    writer.write(chunk)
                    self.remaining_bytes -= len(chunk)
        except BaseException:
            with suppress(FileNotFoundError):
                os.unlink(name, dir_fd=parent_fd)
            raise

    def _clone(self, descriptor: int, parent_fd: int, name: str) -> bool:
        """Clone a pinned input fd into ``parent_fd/name``; a clone copies no blocks."""
        # APFS inherits Finder's Locked flag, which prevents renaming or removing the clone.
        if sys.platform == "darwin" and os.fstat(descriptor).st_flags & (
            stat.UF_IMMUTABLE | stat.SF_IMMUTABLE | stat.UF_APPEND | stat.SF_APPEND
        ):
            return False
        temp_name = f".clone-{uuid4().hex}"
        if not _clone_fd_to_dir(descriptor, parent_fd, temp_name):
            return False
        try:
            cloned_fd = os.open(
                temp_name, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW, dir_fd=parent_fd,
            )
            try:
                info = os.fstat(cloned_fd)
                if not stat.S_ISREG(info.st_mode):
                    raise RestrictedPathError(f"Staged input is not a regular file: {name}")
                mode = stat.S_IMODE(info.st_mode) & 0o777
                if (mode & 0o600) != 0o600:
                    os.fchmod(cloned_fd, mode | 0o600)
            finally:
                os.close(cloned_fd)
            with suppress(FileNotFoundError):
                existing = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
                if stat.S_ISDIR(existing.st_mode):
                    raise RestrictedPathError(f"Staging destination is a directory: {name}")
            os.replace(temp_name, name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
            return True
        except BaseException:
            with suppress(FileNotFoundError):
                os.unlink(temp_name, dir_fd=parent_fd)
            raise


def _mkdir_no_follow(parent_fd: int, name: str, *, logical: Path) -> int:
    """Open or create ordinary directory ``name`` inside ``parent_fd``, rejecting symlinks."""
    try:
        return os.open(name, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=parent_fd)
    except FileNotFoundError:
        with suppress(FileExistsError):
            os.mkdir(name, mode=0o700, dir_fd=parent_fd)
        try:
            return os.open(name, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=parent_fd)
        except OSError as retry_error:
            if retry_error.errno in (errno.ELOOP, errno.ENOTDIR):
                raise RestrictedPathError(
                    f"Staging mirror contains a non-directory ancestor: {logical}"
                ) from retry_error
            raise
    except OSError as error:
        if error.errno in (errno.ELOOP, errno.ENOTDIR):
            raise RestrictedPathError(
                f"Staging mirror contains a non-directory ancestor: {logical}"
            ) from error
        raise


def _open_mirror_dir(mirror: Path, relative_dir: Path, *, create: bool) -> int | None:
    """Open ``mirror / relative_dir`` via pinned descriptors, rejecting symlink ancestors."""
    cur_fd = os.open(mirror, _OPEN_FLAGS | os.O_DIRECTORY)
    try:
        for index, part in enumerate(relative_dir.parts):
            logical = Path(*relative_dir.parts[: index + 1])
            if create:
                next_fd = _mkdir_no_follow(cur_fd, part, logical=logical)
            else:
                try:
                    next_fd = os.open(part, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=cur_fd)
                except FileNotFoundError:
                    os.close(cur_fd)
                    return None
                except OSError as error:
                    if error.errno in (errno.ELOOP, errno.ENOTDIR):
                        raise RestrictedPathError(
                            f"Staging mirror contains a non-directory ancestor: {logical}"
                        ) from error
                    raise
            os.close(cur_fd)
            cur_fd = next_fd
        return cur_fd
    except BaseException:
        os.close(cur_fd)
        raise


def _rmtree_dir_fd(parent_fd: int, name: str) -> None:
    """Recursively remove directory ``name`` inside ``parent_fd`` without following symlinks."""
    child_fd = os.open(name, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=parent_fd)
    try:
        mode = stat.S_IMODE(os.fstat(child_fd).st_mode)
        if (mode & 0o700) != 0o700:
            with suppress(OSError):
                os.fchmod(child_fd, mode | 0o700)
        with os.scandir(child_fd) as entries:
            items = [(entry.name, entry.is_dir(follow_symlinks=False)) for entry in entries]
        for child_name, is_dir in items:
            if is_dir:
                _rmtree_dir_fd(child_fd, child_name)
            else:
                with suppress(FileNotFoundError):
                    os.unlink(child_name, dir_fd=child_fd)
    finally:
        os.close(child_fd)
    os.rmdir(name, dir_fd=parent_fd)


def _remove_staged_relative(mirror: Path, relative: Path) -> None:
    """Remove ``mirror / relative`` via pinned descriptors without following any symlink."""
    if not relative.parts:
        mirror_fd = os.open(mirror, _OPEN_FLAGS | os.O_DIRECTORY)
        try:
            with os.scandir(mirror_fd) as entries:
                items = [(entry.name, entry.is_dir(follow_symlinks=False)) for entry in entries]
            for child_name, is_dir in items:
                if is_dir:
                    _rmtree_dir_fd(mirror_fd, child_name)
                else:
                    with suppress(FileNotFoundError):
                        os.unlink(child_name, dir_fd=mirror_fd)
        finally:
            os.close(mirror_fd)
        return
    parent_fd = _open_mirror_dir(mirror, relative.parent, create=False)
    if parent_fd is None:
        return
    try:
        try:
            info = os.stat(relative.name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            return
        if stat.S_ISDIR(info.st_mode) and not stat.S_ISLNK(info.st_mode):
            _rmtree_dir_fd(parent_fd, relative.name)
        else:
            with suppress(FileNotFoundError):
                os.unlink(relative.name, dir_fd=parent_fd)
    finally:
        os.close(parent_fd)


def _open_mirror_entry(mirror: Path, relative: Path) -> tuple[int, os.stat_result] | None:
    """Open staged ``mirror / relative`` via pinned descriptors, rejecting any symlink."""
    cur_fd = os.open(mirror, _OPEN_FLAGS | os.O_DIRECTORY)
    try:
        for index, part in enumerate(relative.parts):
            last = index == len(relative.parts) - 1
            flags = _OPEN_FLAGS if last else (_OPEN_FLAGS | os.O_DIRECTORY)
            try:
                next_fd = os.open(part, flags, dir_fd=cur_fd)
            except FileNotFoundError:
                os.close(cur_fd)
                return None
            except OSError as error:
                if error.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise RestrictedPathError(
                        f"Staging mirror contains a symlink or invalid entry: {mirror / relative}"
                    ) from error
                raise
            os.close(cur_fd)
            cur_fd = next_fd
        info = os.fstat(cur_fd)
        return cur_fd, info
    except BaseException:
        os.close(cur_fd)
        raise


def _stage_identity(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns, info.st_mtime_ns)


def _snapshot_staged_files(
    descriptor: int,
    stage: Path,
    original_files: dict[Path, tuple[int, int, int]],
    original_dirs: set[Path],
) -> None:
    info = os.fstat(descriptor)
    if stat.S_ISREG(info.st_mode):
        original_files[stage] = (info.st_ino, info.st_ctime_ns, info.st_size)
        return
    if not stat.S_ISDIR(info.st_mode):
        return
    original_dirs.add(stage)
    with os.scandir(descriptor) as entries:
        names = [entry.name for entry in entries]
    for name in names:
        child = os.open(name, _OPEN_FLAGS, dir_fd=descriptor)
        try:
            _snapshot_staged_files(child, stage / name, original_files, original_dirs)
        finally:
            os.close(child)


def _validate_output_tree_fd(src_fd: int, stage_path: Path, removed: set[Path]) -> None:
    """Reject symlinks, special files, and multiply linked regular files before publishing a dir."""
    with os.scandir(src_fd) as entries:
        names = sorted(entry.name for entry in entries)
    for name in names:
        child_stage = stage_path / name
        removed.discard(child_stage)
        try:
            child_fd = os.open(name, _OPEN_FLAGS, dir_fd=src_fd)
        except OSError as error:
            if error.errno == errno.ELOOP:
                raise RestrictedPathError(
                    f"Worker produced a symlink output: {child_stage}"
                ) from error
            raise
        try:
            info = os.fstat(child_fd)
            if stat.S_ISREG(info.st_mode):
                if info.st_nlink != 1:
                    raise RestrictedPathError(
                        f"Worker produced a hard-linked output: {child_stage}"
                    )
                continue
            if stat.S_ISDIR(info.st_mode):
                _validate_output_tree_fd(child_fd, child_stage, removed)
                continue
            raise RestrictedPathError(f"Worker produced an unsupported output: {child_stage}")
        finally:
            os.close(child_fd)


def _staged_tree_changed(
    src_fd: int,
    stage_path: Path,
    original_files: dict[Path, tuple[int, int, int]],
    original_dirs: set[Path],
) -> bool:
    """Report whether a staged folder or any entry beneath it differs from staging."""
    if stage_path not in original_dirs:
        return True
    with os.scandir(src_fd) as entries:
        names = [entry.name for entry in entries]
    for name in names:
        child_stage = stage_path / name
        child_fd = os.open(name, _OPEN_FLAGS, dir_fd=src_fd)
        try:
            info = os.fstat(child_fd)
            if stat.S_ISDIR(info.st_mode):
                if _staged_tree_changed(child_fd, child_stage, original_files, original_dirs):
                    return True
            elif original_files.get(child_stage) != (info.st_ino, info.st_ctime_ns, info.st_size):
                return True
        finally:
            os.close(child_fd)
    return False


def _unchanged_linked_folder(
    dst_parent: int,
    name: str,
    src_fd: int,
    stage_path: Path,
    original_files: dict[Path, tuple[int, int, int]],
    original_dirs: set[Path],
) -> bool:
    """Report a destination symlink whose staged folder copy has nothing to publish.

    Staging an existing output folder copies the contents of folder symlinks inside
    it, such as ``out/latest``. Publication never writes through a symlink, so it
    skips such a folder when nothing beneath it changed and refuses it otherwise.
    """
    try:
        info = os.stat(name, dir_fd=dst_parent, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(info.st_mode) and not _staged_tree_changed(
        src_fd, stage_path, original_files, original_dirs,
    )


def _validate_destination_fd(
    dst_parent: int,
    name: str,
    *,
    existed: bool,
    src_fd: int,
    stage_info: os.stat_result,
    stage_path: Path,
    original_files: dict[Path, tuple[int, int, int]],
    original_dirs: set[Path],
    allow_missing_dir: bool = False,
) -> None:
    """Verify destination compatibility recursively before publishing any output target."""
    try:
        dst_info = os.stat(name, dir_fd=dst_parent, follow_symlinks=False)
    except FileNotFoundError:
        if existed and stat.S_ISDIR(stage_info.st_mode) and not allow_missing_dir:
            raise
        return
    if stat.S_ISLNK(dst_info.st_mode):
        raise RestrictedPathError(f"Output destination is a symlink: {name}")
    if not existed:
        raise FileExistsError(name)
    if stat.S_ISREG(stage_info.st_mode):
        if stat.S_ISDIR(dst_info.st_mode):
            raise IsADirectoryError(name)
        if not stat.S_ISREG(dst_info.st_mode):
            raise RestrictedPathError(f"Output destination has unsupported type: {name}")
        return
    if not stat.S_ISDIR(dst_info.st_mode):
        raise NotADirectoryError(name)
    dst_dir_fd = os.open(name, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=dst_parent)
    try:
        with os.scandir(src_fd) as entries:
            child_names = sorted(entry.name for entry in entries)
        for child_name in child_names:
            child_stage = stage_path / child_name
            child_src_fd = os.open(child_name, _OPEN_FLAGS, dir_fd=src_fd)
            try:
                child_info = os.fstat(child_src_fd)
                if stat.S_ISREG(child_info.st_mode):
                    before = original_files.get(child_stage)
                    if before != (child_info.st_ino, child_info.st_ctime_ns, child_info.st_size):
                        _validate_destination_fd(
                            dst_dir_fd,
                            child_name,
                            existed=before is not None,
                            src_fd=child_src_fd,
                            stage_info=child_info,
                            stage_path=child_stage,
                            original_files=original_files,
                            original_dirs=original_dirs,
                        )
                elif stat.S_ISDIR(child_info.st_mode) and not _unchanged_linked_folder(
                    dst_dir_fd,
                    child_name,
                    child_src_fd,
                    child_stage,
                    original_files,
                    original_dirs,
                ):
                    _validate_destination_fd(
                        dst_dir_fd,
                        child_name,
                        existed=True,
                        src_fd=child_src_fd,
                        stage_info=child_info,
                        stage_path=child_stage,
                        original_files=original_files,
                        original_dirs=original_dirs,
                        allow_missing_dir=True,
                    )
            finally:
                os.close(child_src_fd)
    finally:
        os.close(dst_dir_fd)


class _SessionStep:
    """One step's changes to its session mirror, undone unless the step publishes.

    The mirror keeps one path per file for the whole session, because a resident
    model holds its input paths and compares them with later output paths. A step
    therefore moves an entry aside before replacing it and moves it back on failure.
    """

    def __init__(self, session: RestrictedSessionWorkspace) -> None:
        self._session = session
        self.mirror = session.mirror
        self.inputs = dict(session.inputs)
        self.exact = dict(session.exact)
        self._backup = session.workspace / f".rollback-{uuid4().hex}"
        self._replaced: list[tuple[Path, str | None]] = []

    def reuses(self, relative: Path, source: tuple[int, int, int, int, int]) -> bool:
        """Whether the staged copy still matches both its source and what was staged."""
        cached = self.inputs.get(relative)
        if cached is None or cached.source != source:
            return False
        opened = _open_mirror_entry(self.mirror, relative)
        if opened is None:
            return False
        descriptor, info = opened
        os.close(descriptor)
        return stat.S_ISREG(info.st_mode) and _stage_identity(info) == cached.stage

    def record_input(self, relative: Path, source: tuple[int, int, int, int, int]) -> None:
        opened = _open_mirror_entry(self.mirror, relative)
        if opened is None:
            raise RestrictedPathError(f"Staged input disappeared: {self.mirror / relative}")
        descriptor, info = opened
        os.close(descriptor)
        self.inputs[relative] = _CachedInput(source, _stage_identity(info))

    def set_aside(self, relative: Path) -> None:
        """Move ``relative`` out of the mirror without following symlinks."""
        for key in [key for key in self.inputs if key.is_relative_to(relative)]:
            del self.inputs[key]
        if not relative.parts:
            mirror_fd = os.open(self.mirror, _OPEN_FLAGS | os.O_DIRECTORY)
            try:
                names = os.listdir(mirror_fd)
            finally:
                os.close(mirror_fd)
            for name in names:
                self.set_aside(Path(name))
            # Undone first, so entries this step adds are cleared before the old ones return.
            self._replaced.append((relative, None))
            return
        # Undo removes the topmost folder this step creates, not only the entry inside it.
        while (parent_fd := _open_mirror_dir(self.mirror, relative.parent, create=False)) is None:
            relative = relative.parent
        try:
            self._backup.mkdir(mode=0o700, exist_ok=True)
            backup_name: str | None = uuid4().hex
            backup_fd = os.open(self._backup, _OPEN_FLAGS | os.O_DIRECTORY)
            try:
                os.rename(relative.name, backup_name, src_dir_fd=parent_fd, dst_dir_fd=backup_fd)
            except FileNotFoundError:
                backup_name = None
            finally:
                os.close(backup_fd)
        finally:
            os.close(parent_fd)
        self._replaced.append((relative, backup_name))

    def finish(self, *, published: bool) -> None:
        """Keep a published step's staged files, or restore the mirror it started from."""
        try:
            if published:
                self._session.inputs = self.inputs
                self._session.exact = self.exact
                return
            for relative, backup_name in reversed(self._replaced):
                _remove_staged_relative(self.mirror, relative)
                if backup_name is None:
                    continue
                parent_fd = _open_mirror_dir(self.mirror, relative.parent, create=True)
                assert parent_fd is not None
                try:
                    backup_fd = os.open(self._backup, _OPEN_FLAGS | os.O_DIRECTORY)
                    try:
                        os.rename(
                            backup_name, relative.name,
                            src_dir_fd=backup_fd, dst_dir_fd=parent_fd,
                        )
                    finally:
                        os.close(backup_fd)
                finally:
                    os.close(parent_fd)
        except (OSError, RecursionError) as error:
            self._session.mark_corrupt()
            raise RestrictedPathError(
                f"Failed to roll back restricted staging mirror: {error}"
            ) from error
        finally:
            shutil.rmtree(self._backup, ignore_errors=True)


class RestrictedRoot:
    """A server root held open as the authority for restricted path operations."""

    def __init__(self, root: Path, *, aliases: Sequence[Path] = ()) -> None:
        raw_root = root.expanduser()
        self.root = raw_root.resolve()
        candidate_aliases: list[Path] = [self.root]
        for alias in (raw_root, *aliases):
            expanded = alias.expanduser()
            # Keep lexical normalization out of symlink-parent traversal (e.g. a/link/..).
            if ".." not in expanded.parts:
                candidate_aliases.append(Path(os.path.abspath(expanded)))
        if sys.platform == "darwin":
            for prefix in (Path("/private/tmp"), Path("/private/var"), Path("/private/etc")):
                if self.root.is_relative_to(prefix):
                    candidate_aliases.append(
                        Path("/") / prefix.name / self.root.relative_to(prefix)
                    )
        verified: list[Path] = []
        for candidate in candidate_aliases:
            if candidate in verified:
                continue
            try:
                if candidate.resolve() == self.root:
                    verified.append(candidate)
            except OSError:
                continue
        self._root_aliases: tuple[Path, ...] = tuple(verified)
        try:
            self._descriptor = os.open(
                self.root, os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW,
            )
        except OSError as error:
            raise RestrictedPathError(f"Cannot pin restricted root {self.root}: {error}") from error

    def close(self) -> None:
        descriptor = self._descriptor
        if descriptor >= 0:
            self._descriptor = -1
            os.close(descriptor)

    def file_folders(self, directory: Path) -> Iterator[Path]:
        """Visit nonempty source folders under the pinned root, refusing links to other folders."""
        pending = [self._relative(str(directory))]
        while pending:
            relative = pending.pop()
            descriptor, resolved = self._open_relative(relative)
            children: list[Path] = []
            has_files = False
            try:
                with os.scandir(descriptor) as entries:
                    for entry in entries:
                        # Linked files are resolved beneath the root when the folder is staged.
                        if entry.is_symlink() and entry.is_dir():
                            raise RestrictedPathError(
                                "DICOM folders cannot contain symlinks to other folders"
                            )
                        if entry.is_dir(follow_symlinks=False):
                            children.append(resolved / entry.name)
                        else:
                            has_files = True
            finally:
                os.close(descriptor)
            pending.extend(sorted(children, reverse=True))
            if has_files:
                yield self.root / resolved

    def prepare(
        self, arguments: dict[str, JsonValue], workspace: Path, *, stage_outputs: bool = True,
        exclusive_outputs: bool = False,
        max_bytes: int | None = None, max_entries: int = MAX_STAGED_ENTRIES,
        flat_inputs: bool = False,
        publish_gate: Callable[[], AbstractContextManager[object]] | None = None,
    ) -> RestrictedRequest:
        """Stage one request and retain every selected output parent until publication."""
        workspace.mkdir(mode=0o700)
        mirror = workspace / "root"
        mirror.mkdir(mode=0o700)
        return self._prepare_in_workspace(
            arguments,
            workspace,
            mirror,
            stage_outputs=stage_outputs,
            exclusive_outputs=exclusive_outputs,
            max_bytes=max_bytes,
            max_entries=max_entries,
            flat_inputs=flat_inputs,
            publish_gate=publish_gate,
        )

    def prepare_session_step(
        self, arguments: dict[str, JsonValue], step: _SessionStep, *,
        max_bytes: int | None = None, max_entries: int = MAX_STAGED_ENTRIES,
        flat_inputs: bool = False,
        publish_gate: Callable[[], AbstractContextManager[object]] | None = None,
    ) -> RestrictedRequest:
        """Stage one interactive step into its session's persistent mirror."""
        return self._prepare_in_workspace(
            arguments,
            step.mirror.parent,
            step.mirror,
            max_bytes=max_bytes,
            max_entries=max_entries,
            flat_inputs=flat_inputs,
            publish_gate=publish_gate,
            step=step,
        )

    def _prepare_in_workspace(
        self,
        arguments: dict[str, JsonValue],
        workspace: Path,
        mirror: Path,
        *,
        stage_outputs: bool = True,
        exclusive_outputs: bool = False,
        max_bytes: int | None = None,
        max_entries: int = MAX_STAGED_ENTRIES,
        flat_inputs: bool = False,
        publish_gate: Callable[[], AbstractContextManager[object]] | None = None,
        step: _SessionStep | None = None,
    ) -> RestrictedRequest:
        if self._descriptor < 0:
            raise RuntimeError("Restricted root is closed")
        budget = _CopyBudget(
            staging_bytes(workspace) if max_bytes is None else max_bytes, max_entries,
        )
        occurrences: list[_Occurrence] = []

        def collect(text: str, output: bool) -> str:
            if text != text.strip():
                raise RestrictedPathError("Path arguments may not have surrounding whitespace")
            occurrences.append(_Occurrence(text, output))
            return text

        _map_paths(cast(JsonValue, arguments), collect)
        resolved_occurrences: list[tuple[Path, Path] | None] = [None] * len(occurrences)
        requested_targets: dict[Path, _OutputTarget] = {}
        targets: dict[Path, _OutputTarget] = {}
        try:
            # With exclusive_outputs, fail on existing destinations before copying large inputs.
            # Otherwise stage inputs first so an input/output alias retains its contents.
            order = sorted(
                enumerate(occurrences),
                key=lambda item: not item[1].output if exclusive_outputs else item[1].output,
            )
            for index, occurrence in order:
                relative = self._relative(occurrence.text)
                if occurrence.output and not stage_outputs:
                    parent, resolved_parent, missing, name = self._resolve_output_parent(relative)
                    os.close(parent)
                    resolved = resolved_parent.joinpath(*missing, name)
                    stage = mirror / resolved
                elif occurrence.output:
                    target = requested_targets.get(relative)
                    if target is None:
                        candidate = self._output_target(
                            relative,
                            mirror,
                            budget,
                            exclusive=exclusive_outputs,
                            step=step,
                        )
                        target = targets.get(candidate.relative)
                        if target is None:
                            target = candidate
                            targets[target.relative] = target
                        else:
                            candidate.close()
                        requested_targets[relative] = target
                    resolved = target.relative
                    stage = target.stage
                else:
                    try:
                        descriptor, resolved = self._open_relative(relative)
                    except FileNotFoundError:
                        if stage_outputs:
                            raise
                        resolved = _lexical(relative)
                        stage = mirror / resolved
                    else:
                        stage = mirror / resolved
                        try:
                            if step is None:
                                self._copy_to_mirror(
                                    descriptor, mirror, resolved, budget, flat=flat_inputs,
                                )
                            else:
                                self._stage_session_input(
                                    descriptor, resolved, budget, step, flat=flat_inputs,
                                )
                        finally:
                            os.close(descriptor)
                resolved_occurrences[index] = (resolved, stage)

            prepared: list[tuple[_Occurrence, Path, Path]] = []
            for index, occurrence in enumerate(occurrences):
                resolved = resolved_occurrences[index]
                if resolved is None:
                    raise RuntimeError("Restricted path preparation was incomplete")
                prepared.append((occurrence, resolved[0], resolved[1]))

            iterator = iter(prepared)
            exact: dict[str, str] = {}

            def replace(_text: str, _output: bool) -> str:
                occurrence, _resolved, stage = next(iterator)
                exact.setdefault(stage.as_posix(), occurrence.text)
                return stage.as_posix()

            staged = _map_paths(cast(JsonValue, arguments), replace)
            # Build canonical arguments in the same occurrence order without reopening paths.
            canonical_iterator = iter(prepared)

            def canonicalize(_text: str, _output: bool) -> str:
                _occurrence, resolved, _stage = next(canonical_iterator)
                return (self.root / resolved).as_posix()

            canonical = _map_paths(cast(JsonValue, arguments), canonicalize)
            if step is not None:
                exact = step.exact = {**step.exact, **exact}
            return RestrictedRequest(
                root=self.root,
                workspace=workspace,
                workspace_root=mirror,
                arguments=cast(dict[str, JsonValue], staged),
                canonical_arguments=cast(dict[str, JsonValue], canonical),
                exact=exact,
                targets=list(targets.values()),
                _publish_gate=publish_gate,
                _step=step,
            )
        except BaseException:
            for target in targets.values():
                target.close()
            if step is None:
                shutil.rmtree(workspace, ignore_errors=True)
            else:
                step.finish(published=False)
            raise

    def _stage_session_input(
        self, descriptor: int, resolved: Path, budget: _CopyBudget, step: _SessionStep, *,
        flat: bool,
    ) -> None:
        """Stage an input unless the session already holds an unchanged copy of the file."""
        info = os.fstat(descriptor)
        regular = stat.S_ISREG(info.st_mode)
        source = _stage_identity(info)
        if regular and step.reuses(resolved, source):
            return
        step.set_aside(resolved)
        self._copy_to_mirror(descriptor, step.mirror, resolved, budget, flat=flat)
        if regular:
            step.record_input(resolved, source)

    def _relative(self, text: str, *, base: Path = Path()) -> Path:
        """Spell ``text`` beneath the root, keeping ``..`` for the descriptor walk.

        After a symlinked folder, ``..`` names the link target's parent, as the
        operating system resolves it, so only ``_open_relative`` and ``_open_parent``
        can apply it. A path whose text alone climbs above the root is refused here.
        """
        if "\0" in text:
            raise RestrictedPathError("Path arguments may not contain NUL bytes")
        candidate = Path(text).expanduser()
        if candidate.is_absolute():
            alias = next(
                (alias for alias in self._root_aliases if candidate.is_relative_to(alias)),
                None,
            )
            if alias is None:
                raise RestrictedPathError(f"Path is outside the restricted root: {candidate}")
            combined = candidate.relative_to(alias)
        else:
            combined = base / candidate
        if _lexical(combined).parts[:1] == ("..",):
            raise RestrictedPathError(f"Path is outside the restricted root: {text}")
        return combined

    def _link_relative(self, target: str, base: Path, remaining: Sequence[str]) -> Path:
        link = Path(target)
        if link.is_absolute():
            relative = self._relative(target)
        else:
            relative = self._relative(target, base=base)
        suffix = Path(*remaining)
        return self._relative((relative / suffix).as_posix())

    def _open_relative(self, relative: Path) -> tuple[int, Path]:
        """Open one existing object without following an unchecked link component."""
        pending = list(relative.parts)
        resolved = Path()
        descriptor = os.dup(self._descriptor)
        links = 0
        try:
            while pending:
                name = pending.pop(0)
                if name == "..":
                    pending = [*self._parent_parts(resolved, relative), *pending]
                    os.close(descriptor)
                    descriptor = os.dup(self._descriptor)
                    resolved = Path()
                    continue
                try:
                    child = os.open(name, _OPEN_FLAGS, dir_fd=descriptor)
                except OSError as error:
                    if error.errno != errno.ELOOP:
                        raise
                    links += 1
                    if links > _SYMLINK_LIMIT:
                        raise RestrictedPathError(
                            f"Too many symlinks beneath {self.root}"
                        ) from error
                    try:
                        target = os.readlink(name, dir_fd=descriptor)
                    except OSError as link_error:
                        raise RestrictedPathError(
                            f"Path changed while resolving {self.root / resolved / name}"
                        ) from link_error
                    replacement = self._link_relative(target, resolved, pending)
                    os.close(descriptor)
                    descriptor = os.dup(self._descriptor)
                    pending = list(replacement.parts)
                    resolved = Path()
                    continue
                info = os.fstat(child)
                if pending and not stat.S_ISDIR(info.st_mode):
                    os.close(child)
                    raise NotADirectoryError(self.root / resolved / name)
                os.close(descriptor)
                descriptor = child
                resolved /= name
            return descriptor, resolved
        except BaseException:
            os.close(descriptor)
            raise

    @staticmethod
    def _parent_parts(resolved: Path, relative: Path) -> tuple[str, ...]:
        """Apply ``..`` to a walk, which is then restarted from the pinned root.

        ``resolved`` holds only real folder names, because a symlink restarts the
        walk from the root, so its parent is the one the operating system uses.
        """
        if not resolved.parts:
            raise RestrictedPathError(f"Path is outside the restricted root: {relative}")
        return resolved.parent.parts

    def _open_parent(self, relative: Path) -> tuple[int, Path, tuple[str, ...]]:
        """Open the deepest existing folder of an output parent without creating any.

        Returns its descriptor, its path beneath the root and the names of the missing
        folders below it, which ``_OutputTarget.create_parents`` makes on publication.
        """
        pending = list(relative.parts)
        resolved = Path()
        descriptor = os.dup(self._descriptor)
        links = 0
        try:
            while pending:
                name = pending.pop(0)
                if name == "..":
                    pending = [*self._parent_parts(resolved, relative), *pending]
                    os.close(descriptor)
                    descriptor = os.dup(self._descriptor)
                    resolved = Path()
                    continue
                try:
                    child = os.open(
                        name, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=descriptor,
                    )
                except FileNotFoundError as missing_error:
                    missing = (name, *pending)
                    if ".." in missing:
                        raise RestrictedPathError(
                            f"Output folder does not exist: {self.root / resolved / name}"
                        ) from missing_error
                    return descriptor, resolved, missing
                except OSError as error:
                    if error.errno not in (errno.ELOOP, errno.ENOTDIR):
                        raise
                    try:
                        info = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
                    except OSError as stat_error:
                        raise RestrictedPathError(
                            f"Path changed while resolving {self.root / resolved / name}"
                        ) from stat_error
                    if not stat.S_ISLNK(info.st_mode):
                        raise
                    links += 1
                    if links > _SYMLINK_LIMIT:
                        raise RestrictedPathError(
                            f"Too many symlinks beneath {self.root}"
                        ) from error
                    try:
                        target = os.readlink(name, dir_fd=descriptor)
                    except OSError as link_error:
                        raise RestrictedPathError(
                            f"Path changed while resolving {self.root / resolved / name}"
                        ) from link_error
                    replacement = self._link_relative(target, resolved, pending)
                    os.close(descriptor)
                    descriptor = os.dup(self._descriptor)
                    pending = list(replacement.parts)
                    resolved = Path()
                    continue
                os.close(descriptor)
                descriptor = child
                resolved /= name
            return descriptor, resolved, ()
        except BaseException:
            os.close(descriptor)
            raise

    def _resolve_output_parent(self, relative: Path) -> tuple[int, Path, tuple[str, ...], str]:
        """Resolve an output path to its deepest existing parent fd, missing folders and name."""
        name = _output_name(relative)
        parent, resolved_parent, missing = self._open_parent(relative.parent)
        links = 0
        try:
            # A name inside a missing folder cannot exist yet, so it cannot be a link.
            while not missing:
                try:
                    info = os.stat(name, dir_fd=parent, follow_symlinks=False)
                except FileNotFoundError:
                    break
                if not stat.S_ISLNK(info.st_mode):
                    break
                links += 1
                if links > _SYMLINK_LIMIT:
                    raise RestrictedPathError(f"Too many symlinks beneath {self.root}")
                target = os.readlink(name, dir_fd=parent)
                resolved = self._link_relative(target, resolved_parent, ())
                if resolved.name == "..":
                    resolved_fd, resolved_dir, resolved_missing = self._open_parent(resolved)
                    os.close(resolved_fd)
                    resolved = resolved_dir.joinpath(*resolved_missing)
                following_name = _output_name(resolved)
                following, resolved_parent, missing = self._open_parent(resolved.parent)
                os.close(parent)
                parent = following
                name = following_name
            return parent, resolved_parent, missing, name
        except BaseException:
            os.close(parent)
            raise

    def _output_target(
        self,
        relative: Path,
        mirror: Path,
        budget: _CopyBudget,
        *,
        exclusive: bool = False,
        step: _SessionStep | None = None,
    ) -> _OutputTarget:
        parent, resolved_parent, missing, name = self._resolve_output_parent(relative)
        try:
            resolved = resolved_parent.joinpath(*missing, name)
            stage = mirror / resolved
            if step is not None:
                step.set_aside(resolved)
            target = _OutputTarget(resolved, parent, name, stage, False, {}, missing)
            source: int | None = None
            if not missing:
                with suppress(FileNotFoundError):
                    source = os.open(name, _OPEN_FLAGS, dir_fd=parent)
            if source is not None:
                if exclusive:
                    os.close(source)
                    raise FileExistsError(self.root / resolved)
                target.existed = True
                try:
                    self._copy_to_mirror(source, mirror, resolved, budget, output=target)
                finally:
                    os.close(source)
            parent_dir_fd = _open_mirror_dir(mirror, resolved.parent, create=True)
            if parent_dir_fd is not None:
                os.close(parent_dir_fd)
            if target.existed:
                opened = _open_mirror_entry(mirror, resolved)
                if opened is not None:
                    stage_fd, _stage_info = opened
                    try:
                        _snapshot_staged_files(
                            stage_fd, stage, target.original_files, target.original_dirs,
                        )
                    finally:
                        os.close(stage_fd)
            return target
        except BaseException:
            os.close(parent)
            raise

    def _copy_to_mirror(
        self,
        descriptor: int,
        mirror: Path,
        resolved: Path,
        budget: _CopyBudget,
        *,
        flat: bool = False,
        output: _OutputTarget | None = None,
    ) -> None:
        if not resolved.parts:
            if budget.remaining_entries <= 0:
                raise budget.entry_limit()
            budget.remaining_entries -= 1
            info = os.fstat(descriptor)
            if not stat.S_ISDIR(info.st_mode):
                raise RestrictedPathError(
                    f"Unsupported file type beneath the restricted root: {resolved}"
                )
            identity = (info.st_dev, info.st_ino)
            mirror_fd = os.open(mirror, _OPEN_FLAGS | os.O_DIRECTORY)
            try:
                self._copy_dir_contents(
                    descriptor, mirror_fd, resolved, {identity}, budget, flat=flat,
                )
            finally:
                os.close(mirror_fd)
            return
        parent_fd = _open_mirror_dir(mirror, resolved.parent, create=True)
        assert parent_fd is not None
        try:
            self._copy_entry(
                descriptor, parent_fd, resolved.name, resolved, set(), budget, flat=flat,
                output=output,
            )
        finally:
            os.close(parent_fd)

    def _copy_entry(
        self,
        descriptor: int,
        dst_parent_fd: int,
        name: str,
        logical: Path,
        ancestors: set[tuple[int, int]],
        budget: _CopyBudget,
        *,
        flat: bool = False,
        output: _OutputTarget | None = None,
    ) -> None:
        if len(ancestors) > 128:
            raise RestrictedPathError(f"Restricted directory exceeds the nesting limit: {logical}")
        if budget.remaining_entries <= 0:
            raise budget.entry_limit()
        budget.remaining_entries -= 1
        info = os.fstat(descriptor)
        if stat.S_ISREG(info.st_mode):
            if output is not None:
                path = output.stage / logical.relative_to(output.relative)
                output.sources[path] = _stage_identity(info)
            budget.copy(descriptor, dst_parent_fd, name, info.st_size)
            # Resumed cohorts compare size and mtime across private worker mirrors.
            os.utime(
                name, ns=(info.st_atime_ns, info.st_mtime_ns),
                dir_fd=dst_parent_fd, follow_symlinks=False,
            )
            return
        if not stat.S_ISDIR(info.st_mode):
            raise RestrictedPathError(
                f"Unsupported file type beneath the restricted root: {logical}"
            )
        identity = (info.st_dev, info.st_ino)
        if identity in ancestors:
            raise RestrictedPathError(
                f"Directory symlink cycle beneath the restricted root: {logical}"
            )
        if output is not None:
            output.source_dirs[output.stage / logical.relative_to(output.relative)] = identity
        dst_dir_fd = _mkdir_no_follow(dst_parent_fd, name, logical=logical)
        try:
            self._copy_dir_contents(
                descriptor, dst_dir_fd, logical, {*ancestors, identity}, budget, flat=flat,
                output=output,
            )
        finally:
            os.close(dst_dir_fd)

    def _copy_dir_contents(
        self,
        descriptor: int,
        dst_dir_fd: int,
        logical: Path,
        nested: set[tuple[int, int]],
        budget: _CopyBudget,
        *,
        flat: bool = False,
        output: _OutputTarget | None = None,
    ) -> None:
        with os.scandir(descriptor) as entries:
            for entry in entries:
                if flat and entry.is_dir(follow_symlinks=False):
                    budget.remaining_entries -= 1
                    if budget.remaining_entries < 0:
                        raise budget.entry_limit()
                    continue
                name = entry.name
                child_logical = logical / name
                child_output = output
                try:
                    child = os.open(name, _OPEN_FLAGS, dir_fd=descriptor)
                except OSError as error:
                    if error.errno != errno.ELOOP:
                        raise
                    child_output = None
                    target = os.readlink(name, dir_fd=descriptor)
                    child_relative = self._link_relative(target, logical, ())
                    child, child_logical = self._open_relative(child_relative)
                try:
                    if flat and stat.S_ISDIR(os.fstat(child).st_mode):
                        continue
                    self._copy_entry(
                        child, dst_dir_fd, name, child_logical, nested, budget, output=child_output,
                    )
                finally:
                    os.close(child)


@dataclass(slots=True)
class RestrictedRequest:
    """Private path arguments and pinned publication targets for one operation."""

    root: Path
    workspace: Path
    workspace_root: Path
    arguments: dict[str, JsonValue]
    canonical_arguments: dict[str, JsonValue]
    exact: dict[str, str]
    targets: list[_OutputTarget]
    _closed: bool = False
    _publish_gate: Callable[[], AbstractContextManager[object]] | None = None
    _published: bool = False
    _step: _SessionStep | None = None

    def publish_completed(self, progress: Path) -> None:
        """On interruption publish finished cases' outputs, never the active case.

        The cohort writes a case's progress event after its outputs and checkpoint,
        so a case reported ok is complete, with or without a checkpoint folder.
        """
        directory = self.arguments.get("output_checkpoint_dir")
        cases = self.arguments.get("cases")
        if not isinstance(cases, list) or not progress.is_file():
            return
        targets = {Path(directory)} if isinstance(directory, str) else set[Path]()
        with progress.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                event = json.loads(line)
                index = event.get("index")
                if event.get("ok") and isinstance(index, int) and 0 <= index < len(cases):
                    case = cases[index]
                    if isinstance(case, dict):
                        targets.update(path_arguments(case, outputs=True))
        self.publish(only=targets)

    def publish(self, *, only: set[Path] | None = None) -> None:
        """Publish completed staged outputs without following a replaced target."""
        if self._publish_gate is not None:
            with self._publish_gate():
                self._publish_unlocked(only=only)
            return
        self._publish_unlocked(only=only)

    def _publish_unlocked(self, *, only: set[Path] | None = None) -> None:
        published_directories: list[Path] = []
        removals: list[tuple[_OutputTarget, Path]] = []
        validated: list[tuple[_OutputTarget, int, os.stat_result]] = []
        try:
            for target in sorted(self.targets, key=lambda item: len(item.relative.parts)):
                if only is not None and target.stage not in only:
                    continue
                if any(target.stage.is_relative_to(path) for path in published_directories):
                    continue
                opened = _open_mirror_entry(self.workspace_root, target.relative)
                if opened is None:
                    if target.stage in target.sources:
                        removals.append((target, target.stage))
                    continue
                stage_fd, info = opened
                try:
                    if stat.S_ISREG(info.st_mode):
                        if info.st_nlink != 1:
                            raise RestrictedPathError(
                                f"Worker produced a hard-linked output: {target.stage}"
                            )
                        changed = target.original_files.get(target.stage) != (
                            info.st_ino, info.st_ctime_ns, info.st_size,
                        )
                    elif stat.S_ISDIR(info.st_mode):
                        removed = set(target.sources)
                        _validate_output_tree_fd(stage_fd, target.stage, removed)
                        removals.extend((target, path) for path in removed)
                        published_directories.append(target.stage)
                        changed = not target.existed or _staged_tree_changed(
                            stage_fd, target.stage, target.original_files, target.original_dirs,
                        )
                    else:
                        raise RestrictedPathError(
                            f"Worker produced an unsupported output: {target.stage}"
                        )
                    if changed or stat.S_ISDIR(info.st_mode):
                        target.validate_destination(stage_fd, info)
                except BaseException:
                    os.close(stage_fd)
                    raise
                if changed:
                    validated.append((target, stage_fd, info))
                else:
                    os.close(stage_fd)
            # Copy everything beside its destination first, so a full or failing volume
            # leaves every existing output as it was.
            transfer = _Transfer(f".medmlx-{uuid4().hex}")
            try:
                for target, stage_fd, info in validated:
                    transfer.run("copy", stage_fd, info, target)
                # Copying can take minutes; look again for outputs created meanwhile.
                for target, stage_fd, info in validated:
                    target.validate_destination(stage_fd, info)
                for target, stage_fd, info in validated:
                    transfer.run("move", stage_fd, info, target)
            except BaseException:
                for target, stage_fd, info in validated:
                    with suppress(OSError):
                        transfer.run("discard", stage_fd, info, target)
                raise
            for target, path in removals:
                target.remove_stale(path)
            self._published = True
        finally:
            for _target, stage_fd, _info in validated:
                os.close(stage_fd)

    def restore_result(self, value: JsonValue) -> JsonValue:
        """Hide private staging names while preserving exact argument spellings in results."""
        mirror = self.workspace_root.as_posix()
        root = self.root.as_posix()

        def restore(text: str) -> str:
            if text in self.exact:
                return self.exact[text]
            if text.startswith(mirror + os.sep):
                for parent in Path(text).parents:
                    staged = str(parent)
                    if staged in self.exact:
                        return str(Path(self.exact[staged]) / text[len(staged) + 1:])
            return text.replace(mirror, root)

        return _copy_json(value, restore)

    def restore_canonical(self, value: JsonValue) -> JsonValue:
        """Replace private mirror paths with their canonical restricted-root spelling."""
        mirror = self.workspace_root.as_posix()
        root = self.root.as_posix()
        return _copy_json(value, lambda text: text.replace(mirror, root))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for target in self.targets:
            target.close()
        if self._step is None:
            shutil.rmtree(self.workspace, ignore_errors=True)
        else:
            self._step.finish(published=self._published)


type _Action = Literal["copy", "move", "discard"]


@dataclass(slots=True)
class _Transfer:
    """Copy changed outputs beside their destinations, then move them into place."""

    prefix: str
    # Staged folders whose destination existed when copying, and so holds its own copies.
    existing: set[Path] = field(default_factory=set[Path])

    def run(
        self, action: _Action, stage_fd: int, info: os.stat_result, target: _OutputTarget,
    ) -> None:
        """Apply one step to an output. A failed move discards that output's other copies."""
        # Creating missing parents replaces target.parent, but the copies stay in this folder.
        beside = os.dup(target.parent)
        try:
            if action == "move":
                try:
                    target.create_parents()
                    self._apply(action, stage_fd, info, target, target.parent, beside)
                except BaseException:
                    with suppress(OSError):
                        self._apply("discard", stage_fd, info, target, target.parent, beside)
                    raise
            else:
                self._apply(action, stage_fd, info, target, target.parent, beside)
        finally:
            os.close(beside)

    def _apply(
        self, action: _Action, stage_fd: int, info: os.stat_result, target: _OutputTarget,
        parent: int, beside: int,
    ) -> None:
        if stat.S_ISREG(info.st_mode):
            self._file(
                action, stage_fd, info, None if target.missing else parent, beside,
                target.name, target.existed,
            )
        else:
            self._folder(
                action, stage_fd, info, None if target.missing else parent, beside,
                target.name, target.stage, target,
            )

    def _folder(
        self, action: _Action, src_fd: int, info: os.stat_result, parent: int | None,
        beside: int, name: str, stage_path: Path, target: _OutputTarget,
    ) -> None:
        """Apply one step to a staged folder. ``parent`` is None until its parent exists."""
        folder: int | None = None
        if parent is not None:
            try:
                folder = os.open(name, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=parent)
            except FileNotFoundError:
                if action == "move":
                    os.mkdir(name, stat.S_IMODE(info.st_mode) & 0o777, dir_fd=parent)
                    folder = os.open(name, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=parent)
        try:
            if folder is not None:
                if action == "copy":
                    self.existing.add(stage_path)
                if stage_path in self.existing:
                    beside = folder
            with os.scandir(src_fd) as entries:
                names = sorted(entry.name for entry in entries)
            for child in names:
                self._entry(action, src_fd, folder, beside, child, stage_path / child, target)
        finally:
            if folder is not None:
                os.close(folder)

    def _entry(
        self, action: _Action, src_fd: int, folder: int | None, beside: int, name: str,
        stage_path: Path, target: _OutputTarget,
    ) -> None:
        try:
            child_fd = os.open(name, _OPEN_FLAGS, dir_fd=src_fd)
        except OSError as error:
            if error.errno == errno.ELOOP:
                raise RestrictedPathError(
                    f"Worker produced a symlink output: {stage_path}"
                ) from error
            raise
        try:
            info = os.fstat(child_fd)
            if stat.S_ISREG(info.st_mode):
                if info.st_nlink != 1:
                    raise RestrictedPathError(f"Worker produced a hard-linked output: {stage_path}")
                before = target.original_files.get(stage_path)
                if before != (info.st_ino, info.st_ctime_ns, info.st_size):
                    self._file(action, child_fd, info, folder, beside, name, before is not None)
            elif not stat.S_ISDIR(info.st_mode):
                raise RestrictedPathError(f"Worker produced an unsupported output: {stage_path}")
            elif folder is None or not _unchanged_linked_folder(
                folder, name, child_fd, stage_path, target.original_files, target.original_dirs,
            ):
                self._folder(action, child_fd, info, folder, beside, name, stage_path, target)
        finally:
            os.close(child_fd)

    def _file(
        self, action: _Action, src_fd: int, info: os.stat_result, folder: int | None,
        beside: int, name: str, existed: bool,
    ) -> None:
        copy = f"{self.prefix}-{info.st_ino}.tmp"
        if action == "copy":
            _copy_file_fd(src_fd, info, beside, copy)
        elif action == "move" and folder is not None:
            _move_file_fd(copy, beside, folder, name, existed)
        else:
            with suppress(FileNotFoundError):
                os.unlink(copy, dir_fd=beside)


def _copy_file_fd(src_fd: int, info: os.stat_result, parent: int, name: str) -> None:
    """Copy one staged file, its mode and its times to a new file."""
    mode = stat.S_IMODE(info.st_mode) & 0o777
    if _clone_fd_to_dir(src_fd, parent, name):
        descriptor = os.open(name, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW, dir_fd=parent)
        try:
            os.fchmod(descriptor, mode)
            os.utime(descriptor, ns=(info.st_atime_ns, info.st_mtime_ns))
        finally:
            os.close(descriptor)
        return
    descriptor = os.open(
        name,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW,
        mode,
        dir_fd=parent,
    )
    try:
        with (
            os.fdopen(os.dup(src_fd), "rb") as reader,
            os.fdopen(os.dup(descriptor), "wb") as writer,
        ):
            shutil.copyfileobj(reader, writer)
        os.utime(descriptor, ns=(info.st_atime_ns, info.st_mtime_ns))
    finally:
        os.close(descriptor)


def _move_file_fd(copy: str, beside: int, parent: int, name: str, existed: bool) -> None:
    """Move a copy to ``name``. A new output never replaces a file that appeared meanwhile."""
    claimed: os.stat_result | None = None
    if not existed:
        try:
            os.link(copy, name, src_dir_fd=beside, dst_dir_fd=parent, follow_symlinks=False)
        except OSError as error:
            if error.errno not in _NO_HARD_LINKS:
                raise
        else:
            os.unlink(copy, dir_fd=beside)
            return
        # Fallback for volumes without hard links, such as exFAT: claim the new
        # name with O_EXCL before replacing the placeholder with the copied file.
        claim = os.open(
            name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW,
            0o600,
            dir_fd=parent,
        )
        claimed = os.fstat(claim)
        os.close(claim)
    try:
        os.replace(copy, name, src_dir_fd=beside, dst_dir_fd=parent)
    except BaseException:
        if claimed is not None:
            # Remove the empty placeholder, unless another file has replaced it.
            with suppress(OSError):
                current = os.stat(name, dir_fd=parent, follow_symlinks=False)
                if (current.st_dev, current.st_ino) == (claimed.st_dev, claimed.st_ino):
                    os.unlink(name, dir_fd=parent)
        raise


@dataclass(slots=True)
class RestrictedSessionWorkspace:
    """Session-scoped private mirror that preserves staged inputs across steps."""

    workspace: Path
    mirror: Path = field(init=False)
    inputs: dict[Path, _CachedInput] = field(init=False)
    exact: dict[str, str] = field(init=False)
    _step_lock: threading.Lock = field(init=False)
    _state_lock: threading.Lock = field(init=False)
    _active_steps: int = field(init=False, default=0)
    _closed: bool = field(init=False, default=False)
    _removed: bool = field(init=False, default=False)
    _corrupt: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self.workspace.mkdir(mode=0o700, exist_ok=True)
        self.mirror = self.workspace / "root"
        self.mirror.mkdir(mode=0o700, exist_ok=True)
        self.inputs = {}
        self.exact = {}
        self._step_lock = threading.Lock()
        self._state_lock = threading.Lock()

    def mark_corrupt(self) -> None:
        """Refuse later steps after a failed rollback leaves retained inputs uncertain."""
        with self._state_lock:
            self._corrupt = True

    @contextmanager
    def lock_step(self) -> Generator[None]:
        """Serialize session steps without blocking concurrent session closure."""
        with self._step_lock:
            with self._state_lock:
                if self._closed:
                    raise RuntimeError("Restricted session workspace is closed")
                if self._corrupt:
                    raise RestrictedPathError(
                        "Restricted session workspace failed rollback and cannot continue"
                    )
                self._active_steps += 1
            try:
                yield
            finally:
                should_remove = False
                with self._state_lock:
                    self._active_steps -= 1
                    if self._closed and self._active_steps == 0 and not self._removed:
                        self._removed = True
                        should_remove = True
                if should_remove:
                    shutil.rmtree(self.workspace, ignore_errors=True)

    def prepare_step(
        self,
        root: RestrictedRoot,
        arguments: dict[str, JsonValue],
        *,
        publish_gate: Callable[[], AbstractContextManager[object]] | None = None,
        max_bytes: int | None = None,
        max_entries: int = MAX_STAGED_ENTRIES,
    ) -> RestrictedRequest:
        """Stage one interactive session step, reusing unchanged regular input files."""
        with self._state_lock:
            if self._closed:
                raise RuntimeError("Restricted session workspace is closed")
            if self._corrupt:
                raise RestrictedPathError(
                    "Restricted session workspace failed rollback and cannot continue"
                )
        return root.prepare_session_step(
            arguments, _SessionStep(self), flat_inputs="input_dir" in arguments,
            publish_gate=publish_gate, max_bytes=max_bytes, max_entries=max_entries,
        )

    def close(self) -> None:
        """Mark the session workspace closed and remove it once no step is active."""
        should_remove = False
        with self._state_lock:
            self._closed = True
            if self._active_steps == 0 and not self._removed:
                self._removed = True
                should_remove = True
        if should_remove:
            shutil.rmtree(self.workspace, ignore_errors=True)


@contextmanager
def new_output_directory(
    path: Path, restricted: RestrictedRoot | None,
) -> Generator[tuple[Path, Path]]:
    """Only publish under a new output directory. Reported paths must survive staging."""
    if restricted is None:
        path.mkdir(mode=0o700, parents=True, exist_ok=False)
        try:
            yield path, path
        except BaseException:
            with suppress(OSError):
                path.rmdir()
            raise
        return
    with TemporaryDirectory(prefix="medmlx-manifest-") as workspace, closing(restricted.prepare(
        {"output_dir": str(path)}, Path(workspace) / "stage",
        exclusive_outputs=True,
    )) as request:
        stage = Path(cast(str, request.arguments["output_dir"]))
        target = Path(cast(str, request.canonical_arguments["output_dir"]))
        if stage.exists():
            raise FileExistsError(target)
        stage.mkdir(mode=0o700)
        yield stage, target
        request.publish()
