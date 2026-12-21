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
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import AbstractContextManager, closing, contextmanager, suppress
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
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

    def close(self) -> None:
        with suppress(OSError):
            os.close(self.parent)


def is_path_key(key: str) -> bool:
    """Recognize provider path parameters at any nesting depth."""
    return key.endswith(_PATH_KEY_SUFFIXES) or key in _PATH_KEYS


def _map_paths(
    value: JsonValue, replace: Callable[[str, bool], str], *,
    check_all: bool = False, output: bool = False,
) -> JsonValue:
    """Map non-empty strings held by path-named keys, preserving the JSON shape."""
    if isinstance(value, str):
        return replace(value, output) if check_all and value.strip() else value
    if isinstance(value, list):
        return [
            _map_paths(item, replace, check_all=check_all, output=output)
            for item in value
        ]
    if isinstance(value, dict):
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


def path_arguments(arguments: dict[str, JsonValue], *, outputs: bool) -> list[Path]:
    """Collect the same nested input or output paths used for staging."""
    paths: list[Path] = []

    def collect(text: str, output: bool) -> str:
        if output == outputs:
            paths.append(Path(text).expanduser().resolve())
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


@dataclass(slots=True, frozen=True)
class _CachedInput:
    source: tuple[int, int, int, int, int]
    stage: tuple[int, int, int, int, int]


@dataclass(slots=True, frozen=True)
class _StageRollback:
    relative: Path
    backup_name: str | None
    saved_cached: tuple[tuple[Path, _CachedInput], ...]
    expect_stage: tuple[int, int, int, int, int] | None = None
    saved_dirs: tuple[Path, ...] = ()
    expect_tree: dict[Path, tuple[int, int, int, int, int] | int] | None = None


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
) -> None:
    info = os.fstat(descriptor)
    if stat.S_ISREG(info.st_mode):
        original_files[stage] = (info.st_ino, info.st_ctime_ns, info.st_size)
        return
    if not stat.S_ISDIR(info.st_mode):
        return
    with os.scandir(descriptor) as entries:
        names = [entry.name for entry in entries]
    for name in names:
        child = os.open(name, _OPEN_FLAGS, dir_fd=descriptor)
        try:
            _snapshot_staged_files(child, stage / name, original_files)
        finally:
            os.close(child)


def _validate_output_tree_fd(src_fd: int, stage_path: Path) -> None:
    """Reject symlinks, special files, and multiply linked regular files before publishing a dir."""
    with os.scandir(src_fd) as entries:
        names = sorted(entry.name for entry in entries)
    for name in names:
        child_stage = stage_path / name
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
                _validate_output_tree_fd(child_fd, child_stage)
                continue
            raise RestrictedPathError(f"Worker produced an unsupported output: {child_stage}")
        finally:
            os.close(child_fd)


def _snapshot_file_into_dir(
    src_fd: int,
    info: os.stat_result,
    dst_parent_fd: int,
    name: str,
) -> None:
    """Copy or CoW-clone regular file ``src_fd`` into ``dst_parent_fd / name`` without symlinks."""
    mode = stat.S_IMODE(info.st_mode) & 0o777
    if _clone_fd_to_dir(src_fd, dst_parent_fd, name):
        snap_fd = os.open(
            name, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW, dir_fd=dst_parent_fd,
        )
        try:
            os.fchmod(snap_fd, mode)
            os.utime(snap_fd, ns=(info.st_atime_ns, info.st_mtime_ns))
        finally:
            os.close(snap_fd)
        return
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW
    out_fd = os.open(name, flags, mode, dir_fd=dst_parent_fd)
    try:
        writer = os.fdopen(out_fd, "wb")
    except BaseException:
        os.close(out_fd)
        with suppress(FileNotFoundError):
            os.unlink(name, dir_fd=dst_parent_fd)
        raise
    try:
        os.lseek(src_fd, 0, os.SEEK_SET)
        with os.fdopen(os.dup(src_fd), "rb") as reader, writer:
            shutil.copyfileobj(reader, writer)
        os.utime(
            name,
            ns=(info.st_atime_ns, info.st_mtime_ns),
            dir_fd=dst_parent_fd,
            follow_symlinks=False,
        )
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(name, dir_fd=dst_parent_fd)
        raise


def _snapshot_staged_file(
    src_fd: int,
    info: os.stat_result,
    backup_dir: Path,
) -> str:
    """Snapshot an unchanged cached input file in ``backup_dir`` via CoW clone or copy."""
    backup_dir.mkdir(mode=0o700, exist_ok=True)
    backup_fd = os.open(backup_dir, _OPEN_FLAGS | os.O_DIRECTORY)
    try:
        snap_name = f"snap-{uuid4().hex}"
        _snapshot_file_into_dir(src_fd, info, backup_fd, snap_name)
        return snap_name
    finally:
        os.close(backup_fd)


def _snapshot_dir_tree(
    src_dir_fd: int,
    dst_dir_fd: int,
    prefix: Path,
    manifest: dict[Path, tuple[int, int, int, int, int] | int],
    *,
    depth: int = 0,
) -> None:
    """Snapshot a staged directory tree into ``dst_dir_fd`` and record its expected manifest."""
    if depth > 128:
        raise RestrictedPathError(f"Staging directory exceeds nesting limit: {prefix}")
    with os.scandir(src_dir_fd) as entries:
        names = sorted(entry.name for entry in entries)
    for name in names:
        child_rel = prefix / name
        try:
            child_fd = os.open(name, _OPEN_FLAGS, dir_fd=src_dir_fd)
        except OSError as error:
            if error.errno in (errno.ELOOP, errno.ENOTDIR):
                raise RestrictedPathError(
                    f"Staging mirror contains a symlink or invalid entry: {child_rel}"
                ) from error
            raise
        try:
            child_info = os.fstat(child_fd)
            if stat.S_ISREG(child_info.st_mode):
                _snapshot_file_into_dir(child_fd, child_info, dst_dir_fd, name)
                manifest[child_rel] = _stage_identity(child_info)
            elif stat.S_ISDIR(child_info.st_mode):
                mode = stat.S_IMODE(child_info.st_mode) & 0o777
                os.mkdir(name, 0o700, dir_fd=dst_dir_fd)
                dst_child_fd = os.open(
                    name, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=dst_dir_fd,
                )
                try:
                    manifest[child_rel] = mode
                    _snapshot_dir_tree(
                        child_fd, dst_child_fd, child_rel, manifest, depth=depth + 1,
                    )
                    if mode != 0o700:
                        os.fchmod(dst_child_fd, mode | 0o700)
                finally:
                    os.close(dst_child_fd)
            else:
                raise RestrictedPathError(
                    f"Staging mirror contains an unsupported entry: {child_rel}"
                )
        finally:
            os.close(child_fd)


def _snapshot_staged_dir(
    src_fd: int,
    info: os.stat_result,
    backup_dir: Path,
) -> tuple[str, dict[Path, tuple[int, int, int, int, int] | int]]:
    """Snapshot a retained directory tree in ``backup_dir`` via CoW clones or copies."""
    backup_dir.mkdir(mode=0o700, exist_ok=True)
    backup_fd = os.open(backup_dir, _OPEN_FLAGS | os.O_DIRECTORY)
    snap_name = f"snapdir-{uuid4().hex}"
    created = False
    try:
        mode = stat.S_IMODE(info.st_mode) & 0o777
        manifest: dict[Path, tuple[int, int, int, int, int] | int] = {Path(): mode}
        os.mkdir(snap_name, 0o700, dir_fd=backup_fd)
        created = True
        dst_fd = os.open(snap_name, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=backup_fd)
        try:
            _snapshot_dir_tree(src_fd, dst_fd, Path(), manifest)
            if mode != 0o700:
                os.fchmod(dst_fd, mode | 0o700)
        finally:
            os.close(dst_fd)
        return snap_name, manifest
    except BaseException:
        if created:
            with suppress(OSError):
                _rmtree_dir_fd(backup_fd, snap_name)
        raise
    finally:
        os.close(backup_fd)


def _mirror_dir_matches(
    mirror: Path,
    relative: Path,
    expect_tree: dict[Path, tuple[int, int, int, int, int] | int],
) -> bool:
    """Return True iff staged directory ``relative`` matches its snapshot tree exactly."""
    opened = _open_mirror_entry(mirror, relative)
    if opened is None:
        return False
    root_fd, root_info = opened
    try:
        if not stat.S_ISDIR(root_info.st_mode):
            return False
        root_mode = stat.S_IMODE(root_info.st_mode) & 0o777
        if expect_tree.get(Path()) != root_mode:
            return False
        seen = 1

        def walk(dir_fd: int, prefix: Path, depth: int) -> bool:
            nonlocal seen
            if depth > 128:
                return False
            with os.scandir(dir_fd) as entries:
                names = [entry.name for entry in entries]
            for name in names:
                child_rel = prefix / name
                expected = expect_tree.get(child_rel)
                if expected is None:
                    return False
                try:
                    child_fd = os.open(name, _OPEN_FLAGS, dir_fd=dir_fd)
                except FileNotFoundError:
                    return False
                except OSError as error:
                    if error.errno in (errno.ELOOP, errno.ENOTDIR):
                        return False
                    raise
                try:
                    child_info = os.fstat(child_fd)
                    if stat.S_ISREG(child_info.st_mode):
                        if not isinstance(expected, tuple):
                            return False
                        if _stage_identity(child_info) != expected:
                            return False
                        seen += 1
                    elif stat.S_ISDIR(child_info.st_mode):
                        if isinstance(expected, tuple):
                            return False
                        if (stat.S_IMODE(child_info.st_mode) & 0o777) != expected:
                            return False
                        seen += 1
                        if not walk(child_fd, child_rel, depth + 1):
                            return False
                    else:
                        return False
                finally:
                    os.close(child_fd)
            return True

        return walk(root_fd, Path(), 0) and seen == len(expect_tree)
    finally:
        os.close(root_fd)


def _validate_destination_fd(
    dst_parent: int,
    name: str,
    *,
    existed: bool,
    src_fd: int,
    stage_info: os.stat_result,
    stage_path: Path,
    original_files: dict[Path, tuple[int, int, int]],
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
                        )
                elif stat.S_ISDIR(child_info.st_mode):
                    _validate_destination_fd(
                        dst_dir_fd,
                        child_name,
                        existed=True,
                        src_fd=child_src_fd,
                        stage_info=child_info,
                        stage_path=child_stage,
                        original_files=original_files,
                        allow_missing_dir=True,
                    )
            finally:
                os.close(child_src_fd)
    finally:
        os.close(dst_dir_fd)


def _backup_staged_entry(
    mirror: Path,
    relative: Path,
    backup_dir: Path,
    *,
    on_corrupt: Callable[[], None] | None = None,
) -> str | None:
    """Atomically move an existing mirror entry into ``backup_dir`` without following symlinks."""
    if not relative.parts:
        mirror_fd = os.open(mirror, _OPEN_FLAGS | os.O_DIRECTORY)
        try:
            with os.scandir(mirror_fd) as entries:
                items = list(entries)
            if not items:
                return None
            backup_name = f"root-{uuid4().hex}"
            backup_sub = backup_dir / backup_name
            backup_sub.mkdir(mode=0o700, parents=True, exist_ok=True)
            backup_sub_fd = os.open(backup_sub, _OPEN_FLAGS | os.O_DIRECTORY)
            moved: list[str] = []
            try:
                try:
                    for entry in items:
                        if entry.is_symlink():
                            with suppress(FileNotFoundError):
                                os.unlink(entry.name, dir_fd=mirror_fd)
                        else:
                            os.rename(
                                entry.name,
                                entry.name,
                                src_dir_fd=mirror_fd,
                                dst_dir_fd=backup_sub_fd,
                            )
                            moved.append(entry.name)
                except BaseException as move_error:
                    undo_error: BaseException | None = None
                    for moved_name in reversed(moved):
                        try:
                            os.rename(
                                moved_name,
                                moved_name,
                                src_dir_fd=backup_sub_fd,
                                dst_dir_fd=mirror_fd,
                            )
                        except OSError as exc:
                            if undo_error is None:
                                undo_error = exc
                    if undo_error is not None:
                        if on_corrupt is not None:
                            on_corrupt()
                        raise RestrictedPathError(
                            f"Failed to recover interrupted root backup: {undo_error}"
                        ) from undo_error
                    with suppress(OSError):
                        os.rmdir(backup_sub)
                    raise move_error
            finally:
                os.close(backup_sub_fd)
            return backup_name
        finally:
            os.close(mirror_fd)
    parent_fd = _open_mirror_dir(mirror, relative.parent, create=False)
    if parent_fd is None:
        return None
    try:
        try:
            info = os.stat(relative.name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            return None
        if stat.S_ISLNK(info.st_mode):
            with suppress(FileNotFoundError):
                os.unlink(relative.name, dir_fd=parent_fd)
            return None
        backup_dir.mkdir(mode=0o700, exist_ok=True)
        backup_fd = os.open(backup_dir, _OPEN_FLAGS | os.O_DIRECTORY)
        try:
            backup_name = f"entry-{uuid4().hex}"
            os.rename(relative.name, backup_name, src_dir_fd=parent_fd, dst_dir_fd=backup_fd)
            return backup_name
        finally:
            os.close(backup_fd)
    finally:
        os.close(parent_fd)


def _restore_entry_from_backup(
    mirror: Path,
    backup_dir: Path,
    relative: Path,
    backup_name: str,
) -> None:
    if not relative.parts:
        mirror_fd = os.open(mirror, _OPEN_FLAGS | os.O_DIRECTORY)
        try:
            backup_sub_fd = os.open(backup_dir / backup_name, _OPEN_FLAGS | os.O_DIRECTORY)
            try:
                with os.scandir(backup_sub_fd) as entries:
                    names = [entry.name for entry in entries]
                for name in names:
                    os.rename(name, name, src_dir_fd=backup_sub_fd, dst_dir_fd=mirror_fd)
            finally:
                os.close(backup_sub_fd)
            os.rmdir(backup_dir / backup_name)
        finally:
            os.close(mirror_fd)
        return
    parent_fd = _open_mirror_dir(mirror, relative.parent, create=True)
    assert parent_fd is not None
    try:
        backup_fd = os.open(backup_dir, _OPEN_FLAGS | os.O_DIRECTORY)
        try:
            os.rename(backup_name, relative.name, src_dir_fd=backup_fd, dst_dir_fd=parent_fd)
        finally:
            os.close(backup_fd)
    finally:
        os.close(parent_fd)


def _pop_overlapping_cached(
    cached_inputs: dict[Path, _CachedInput] | None,
    relative: Path,
) -> None:
    """Remove cached-input metadata covering ``relative`` or any of its descendants."""
    if cached_inputs is None:
        return
    overlapping = [
        key for key in cached_inputs
        if key == relative
        or key.is_relative_to(relative)
        or relative.is_relative_to(key)
    ]
    for key in overlapping:
        cached_inputs.pop(key, None)


def _pop_dirs_under(cached_dirs: set[Path] | None, relative: Path) -> None:
    """Remove retained-directory entries equal to or nested beneath ``relative``."""
    if cached_dirs is None:
        return
    covered = [
        path for path in cached_dirs
        if path == relative or path.is_relative_to(relative)
    ]
    for path in covered:
        cached_dirs.discard(path)


def _refresh_cached_identities(
    mirror: Path,
    cached_inputs: dict[Path, _CachedInput],
    saved: Sequence[tuple[Path, _CachedInput]],
) -> None:
    """Recompute staged file identities after snapshot rollback while preserving sources."""
    for cached_key, cached_value in saved:
        restored = _open_mirror_entry(mirror, cached_key)
        if restored is None:
            raise RestrictedPathError(f"Restored cached input missing: {mirror / cached_key}")
        restored_fd, restored_info = restored
        try:
            if not stat.S_ISREG(restored_info.st_mode):
                raise RestrictedPathError(
                    f"Restored cached input is not a regular file: {mirror / cached_key}"
                )
            cached_inputs[cached_key] = _CachedInput(
                cached_value.source,
                _stage_identity(restored_info),
            )
        finally:
            os.close(restored_fd)


def _verified_after_snapshot(
    mirror: Path,
    cached_inputs: dict[Path, _CachedInput],
    candidates: Sequence[tuple[Path, _CachedInput]],
) -> tuple[tuple[Path, _CachedInput], ...]:
    """Keep cached entries whose staged files still match their cached identity after snapshot."""
    verified: list[tuple[Path, _CachedInput]] = []
    for key, value in candidates:
        try:
            opened = _open_mirror_entry(mirror, key)
        except RestrictedPathError:
            opened = None
        if opened is None:
            cached_inputs.pop(key, None)
            continue
        cur_fd, after_info = opened
        try:
            if stat.S_ISREG(after_info.st_mode) and _stage_identity(after_info) == value.stage:
                verified.append((key, value))
            else:
                cached_inputs.pop(key, None)
        finally:
            os.close(cur_fd)
    return tuple(verified)


def _verified_dir_cached(
    mirror: Path,
    dir_path: Path,
    cached_inputs: dict[Path, _CachedInput] | None,
    expect_tree: dict[Path, tuple[int, int, int, int, int] | int],
) -> tuple[tuple[Path, _CachedInput], ...]:
    """Return overlapping cached inputs still valid in ``expect_tree`` and in ``mirror``."""
    if cached_inputs is None:
        return ()
    candidates: list[tuple[Path, _CachedInput]] = []
    for key, value in list(cached_inputs.items()):
        if not (
            key == dir_path
            or key.is_relative_to(dir_path)
            or dir_path.is_relative_to(key)
        ):
            continue
        if (
            key != dir_path
            and key.is_relative_to(dir_path)
            and expect_tree.get(key.relative_to(dir_path)) == value.stage
        ):
            candidates.append((key, value))
        else:
            cached_inputs.pop(key, None)
    return _verified_after_snapshot(mirror, cached_inputs, candidates)


def _unlink_in_dir(directory: Path, name: str) -> None:
    """Remove ``name`` inside pinned ``directory`` without following symlinks."""
    dir_fd = os.open(directory, _OPEN_FLAGS | os.O_DIRECTORY)
    try:
        with suppress(OSError):
            os.unlink(name, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)


def _restore_stage_entries(
    mirror: Path,
    backup_dir: Path | None,
    entries: Sequence[_StageRollback],
    cached_inputs: dict[Path, _CachedInput] | None,
    *,
    cached_dirs: set[Path] | None = None,
    on_corrupt: Callable[[], None] | None = None,
    preserve_backup: bool = False,
) -> None:
    """Restore mirror entries and cached-input metadata, keeping backups intact on failure."""
    first_error: BaseException | None = None
    for entry in reversed(entries):
        try:
            if entry.expect_stage is not None:
                opened = _open_mirror_entry(mirror, entry.relative)
                if opened is not None:
                    cur_fd, cur_info = opened
                    os.close(cur_fd)
                    if stat.S_ISREG(cur_info.st_mode) and (
                        _stage_identity(cur_info) == entry.expect_stage
                    ):
                        continue
            if entry.expect_tree is not None and _mirror_dir_matches(
                mirror, entry.relative, entry.expect_tree,
            ):
                continue
            _pop_overlapping_cached(cached_inputs, entry.relative)
            _pop_dirs_under(cached_dirs, entry.relative)
            _remove_staged_relative(mirror, entry.relative)
            if entry.backup_name is not None and backup_dir is not None:
                _restore_entry_from_backup(mirror, backup_dir, entry.relative, entry.backup_name)
                if cached_dirs is not None and entry.saved_dirs:
                    cached_dirs.update(entry.saved_dirs)
                if cached_inputs is not None and entry.saved_cached:
                    _refresh_cached_identities(mirror, cached_inputs, entry.saved_cached)
        except (RestrictedPathError, OSError) as error:
            _pop_overlapping_cached(cached_inputs, entry.relative)
            _pop_dirs_under(cached_dirs, entry.relative)
            if first_error is None:
                first_error = error
    if first_error is not None:
        if on_corrupt is not None:
            on_corrupt()
        raise RestrictedPathError(
            f"Failed to roll back restricted staging mirror: {first_error}"
        ) from first_error
    if backup_dir is not None and not preserve_backup:
        shutil.rmtree(backup_dir, ignore_errors=True)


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
        """Visit nonempty source folders under the pinned root without following nested links."""
        pending = [self._relative(str(directory))]
        while pending:
            relative = pending.pop()
            descriptor, resolved = self._open_relative(relative)
            children: list[Path] = []
            has_files = False
            try:
                with os.scandir(descriptor) as entries:
                    for entry in entries:
                        if entry.is_symlink():
                            raise RestrictedPathError("DICOM cohorts cannot contain symlinks")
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
        self,
        arguments: dict[str, JsonValue],
        workspace: Path,
        mirror: Path,
        *,
        cached_inputs: dict[Path, _CachedInput],
        exact_history: dict[str, str],
        cached_dirs: set[Path] | None = None,
        flat_inputs: bool = False,
        publish_gate: Callable[[], AbstractContextManager[object]] | None = None,
        on_corrupt: Callable[[], None] | None = None,
        max_bytes: int | None = None,
        max_entries: int = MAX_STAGED_ENTRIES,
    ) -> RestrictedRequest:
        """Stage one interactive session step into a persistent workspace mirror."""
        return self._prepare_in_workspace(
            arguments,
            workspace,
            mirror,
            stage_outputs=True,
            exclusive_outputs=False,
            max_bytes=max_bytes,
            max_entries=max_entries,
            flat_inputs=flat_inputs,
            cached_inputs=cached_inputs,
            cached_dirs=cached_dirs,
            exact_history=exact_history,
            keep_workspace=True,
            publish_gate=publish_gate,
            on_corrupt=on_corrupt,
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
        cached_inputs: dict[Path, _CachedInput] | None = None,
        cached_dirs: set[Path] | None = None,
        exact_history: dict[str, str] | None = None,
        keep_workspace: bool = False,
        publish_gate: Callable[[], AbstractContextManager[object]] | None = None,
        on_corrupt: Callable[[], None] | None = None,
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
        backup_dir = workspace / f".rollback-{uuid4().hex}" if keep_workspace else None
        prep_rollbacks: list[_StageRollback] = []
        snapped_paths: set[Path] = set()
        snapped_dirs: set[Path] = set()
        snapped_dir_trees: dict[Path, dict[Path, tuple[int, int, int, int, int] | int]] = {}
        mutated_paths: set[Path] = set()
        backup_corrupted = False

        def mark_backup_corrupt() -> None:
            nonlocal backup_corrupted
            backup_corrupted = True
            if on_corrupt is not None:
                on_corrupt()

        def snapshot_retained_dir(dir_path: Path) -> None:
            if (
                not keep_workspace
                or not stage_outputs
                or backup_dir is None
                or cached_dirs is None
                or dir_path not in cached_dirs
            ):
                return
            if any(
                dir_path == mutated or dir_path.is_relative_to(mutated)
                for mutated in mutated_paths
            ):
                return
            if any(
                dir_path == snapped or dir_path.is_relative_to(snapped)
                for snapped in snapped_dirs
            ):
                return
            try:
                opened = _open_mirror_entry(mirror, dir_path)
            except RestrictedPathError:
                opened = None
            if opened is None:
                _pop_dirs_under(cached_dirs, dir_path)
                return
            dir_fd, dir_info = opened
            try:
                if not stat.S_ISDIR(dir_info.st_mode):
                    _pop_dirs_under(cached_dirs, dir_path)
                    return
                snap_name, expect_tree = _snapshot_staged_dir(
                    dir_fd, dir_info, backup_dir,
                )
            finally:
                os.close(dir_fd)
            saved_cached = _verified_dir_cached(mirror, dir_path, cached_inputs, expect_tree)
            saved_dirs = tuple(
                entry for entry in cached_dirs
                if entry == dir_path or entry.is_relative_to(dir_path)
            )
            prep_rollbacks.append(
                _StageRollback(
                    dir_path,
                    snap_name,
                    saved_cached,
                    saved_dirs=saved_dirs,
                    expect_tree=expect_tree,
                )
            )
            snapped_dirs.add(dir_path)
            snapped_dir_trees[dir_path] = expect_tree

        def snapshot_ancestor_dirs(path: Path) -> None:
            if (
                not keep_workspace
                or not stage_outputs
                or backup_dir is None
                or not cached_dirs
            ):
                return
            for dir_path in sorted(
                cached_dirs,
                key=lambda item: (len(item.parts), item.as_posix()),
            ):
                if path != dir_path and path.is_relative_to(dir_path):
                    snapshot_retained_dir(dir_path)

        def record_mutation(path: Path) -> None:
            if not keep_workspace:
                return
            snapshot_ancestor_dirs(path)
            overlapping_cached = (
                [
                    key for key in cached_inputs
                    if key == path or key.is_relative_to(path) or path.is_relative_to(key)
                ]
                if cached_inputs is not None
                else []
            )
            candidate_dirs = (
                tuple(
                    dir_path for dir_path in cached_dirs
                    if dir_path == path or dir_path.is_relative_to(path)
                )
                if cached_dirs is not None
                else ()
            )
            saved: tuple[tuple[Path, _CachedInput], ...] = ()
            saved_dirs: tuple[Path, ...] = ()
            if backup_dir is not None and (overlapping_cached or candidate_dirs):
                try:
                    opened = _open_mirror_entry(mirror, path)
                except RestrictedPathError:
                    _pop_overlapping_cached(cached_inputs, path)
                    _pop_dirs_under(cached_dirs, path)
                    backup_name = _backup_staged_entry(
                        mirror, path, backup_dir, on_corrupt=mark_backup_corrupt,
                    )
                else:
                    if opened is None:
                        _pop_overlapping_cached(cached_inputs, path)
                        _pop_dirs_under(cached_dirs, path)
                        backup_name = None
                    else:
                        cur_fd, before_info = opened
                        if stat.S_ISREG(before_info.st_mode):
                            try:
                                backup_name = _snapshot_staged_file(cur_fd, before_info, backup_dir)
                                after_info = os.fstat(cur_fd)
                            finally:
                                os.close(cur_fd)
                            if cached_inputs is not None:
                                before_id = _stage_identity(before_info)
                                after_id = _stage_identity(after_info)
                                valid: list[tuple[Path, _CachedInput]] = []
                                for key in overlapping_cached:
                                    value = cached_inputs.get(key)
                                    if (
                                        value is not None
                                        and key == path
                                        and before_id == value.stage
                                        and after_id == value.stage
                                    ):
                                        valid.append((key, value))
                                    else:
                                        cached_inputs.pop(key, None)
                                saved = tuple(valid)
                            _pop_dirs_under(cached_dirs, path)
                        elif stat.S_ISDIR(before_info.st_mode):
                            try:
                                backup_name, expect_tree = _snapshot_staged_dir(
                                    cur_fd, before_info, backup_dir,
                                )
                            finally:
                                os.close(cur_fd)
                            saved = _verified_dir_cached(
                                mirror, path, cached_inputs, expect_tree,
                            )
                            saved_dirs = candidate_dirs
                        else:
                            os.close(cur_fd)
                            _pop_overlapping_cached(cached_inputs, path)
                            _pop_dirs_under(cached_dirs, path)
                            backup_name = _backup_staged_entry(
                                mirror, path, backup_dir, on_corrupt=mark_backup_corrupt,
                            )
            else:
                backup_name = (
                    _backup_staged_entry(
                        mirror, path, backup_dir, on_corrupt=mark_backup_corrupt,
                    )
                    if backup_dir is not None
                    else None
                )
            mutated_paths.add(path)
            prep_rollbacks.append(
                _StageRollback(path, backup_name, saved, saved_dirs=saved_dirs)
            )

        def recover_cached_input(path: Path, cached: _CachedInput) -> None:
            if cached_inputs is None:
                return
            cached_inputs.pop(path, None)
            if backup_dir is None:
                mark_backup_corrupt()
                raise RestrictedPathError(
                    f"Cannot recover retained input without backup storage: {mirror / path}"
                )
            try:
                src_fd, resolved_src = self._open_relative(path)
            except (RestrictedPathError, OSError) as error:
                mark_backup_corrupt()
                raise RestrictedPathError(
                    f"Retained staged input changed concurrently and cannot be recovered: {path}"
                ) from error
            snap_name: str | None = None
            try:
                src_info = os.fstat(src_fd)
                if (
                    resolved_src != path
                    or not stat.S_ISREG(src_info.st_mode)
                    or _stage_identity(src_info) != cached.source
                ):
                    raise RestrictedPathError(
                        "Retained staged input changed concurrently and cannot be recovered: "
                        f"{path}"
                    )
                snap_name = _snapshot_staged_file(src_fd, src_info, backup_dir)
                _remove_staged_relative(mirror, path)
                parent_fd = _open_mirror_dir(mirror, path.parent, create=True)
                if parent_fd is None:
                    raise RestrictedPathError(
                        f"Cannot reopen staging parent for {mirror / path}"
                    )
                try:
                    _snapshot_file_into_dir(src_fd, src_info, parent_fd, path.name)
                finally:
                    os.close(parent_fd)
                after_src = os.fstat(src_fd)
                if _stage_identity(after_src) != cached.source:
                    raise RestrictedPathError(
                        f"Source input changed concurrently during recovery: {self.root / path}"
                    )
                opened_new = _open_mirror_entry(mirror, path)
                if opened_new is None:
                    raise RestrictedPathError(
                        f"Recovered staged input disappeared: {mirror / path}"
                    )
                new_fd, new_info = opened_new
                try:
                    if not stat.S_ISREG(new_info.st_mode):
                        raise RestrictedPathError(
                            f"Recovered staged input is not regular: {mirror / path}"
                        )
                    recovered = _CachedInput(cached.source, _stage_identity(new_info))
                finally:
                    os.close(new_fd)
                cached_inputs[path] = recovered
                snapped_paths.add(path)
                stale_snaps = [
                    entry for entry in prep_rollbacks
                    if entry.relative == path and entry.expect_stage is not None
                ]
                if stale_snaps:
                    prep_rollbacks[:] = [
                        entry for entry in prep_rollbacks
                        if not (entry.relative == path and entry.expect_stage is not None)
                    ]
                    for stale_entry in stale_snaps:
                        if stale_entry.backup_name is not None:
                            _unlink_in_dir(backup_dir, stale_entry.backup_name)
                prep_rollbacks.append(
                    _StageRollback(
                        path,
                        snap_name,
                        ((path, recovered),),
                        expect_stage=recovered.stage,
                    )
                )
            except BaseException:
                if snap_name is not None:
                    _unlink_in_dir(backup_dir, snap_name)
                cached_inputs.pop(path, None)
                mark_backup_corrupt()
                raise
            finally:
                os.close(src_fd)

        def record_cache_hit(
            path: Path, cached: _CachedInput, stage_fd: int, stage_info: os.stat_result,
        ) -> None:
            if not keep_workspace or backup_dir is None:
                return
            if path in snapped_paths:
                try:
                    same = _stage_identity(os.fstat(stage_fd)) == cached.stage
                except OSError:
                    same = False
                if not same:
                    recover_cached_input(path, cached)
                return
            snap_name = _snapshot_staged_file(stage_fd, stage_info, backup_dir)
            try:
                after_info = os.fstat(stage_fd)
                still_matches = _stage_identity(after_info) == cached.stage
            except OSError:
                still_matches = False
            if not still_matches:
                _unlink_in_dir(backup_dir, snap_name)
                recover_cached_input(path, cached)
                return
            snapped_paths.add(path)
            prep_rollbacks.append(
                _StageRollback(
                    path,
                    snap_name,
                    ((path, cached),),
                    expect_stage=cached.stage,
                )
            )

        def validate_cached_inputs() -> list[Path]:
            if (
                not keep_workspace
                or not stage_outputs
                or backup_dir is None
                or not cached_inputs
            ):
                return []
            recovered: list[Path] = []
            for cached_path, cached_meta in list(cached_inputs.items()):
                opened = _open_mirror_entry(mirror, cached_path)
                if opened is None:
                    recover_cached_input(cached_path, cached_meta)
                    recovered.append(cached_path)
                    continue
                cur_fd, cur_info = opened
                matches = False
                try:
                    matches = (
                        stat.S_ISREG(cur_info.st_mode)
                        and _stage_identity(cur_info) == cached_meta.stage
                    )
                finally:
                    os.close(cur_fd)
                if not matches:
                    recover_cached_input(cached_path, cached_meta)
                    recovered.append(cached_path)
            return recovered

        try:
            validate_cached_inputs()
            # With exclusive_outputs, fail on existing destinations before copying large inputs.
            # Otherwise stage inputs first so an input/output alias retains its contents.
            order = sorted(
                enumerate(occurrences),
                key=lambda item: not item[1].output if exclusive_outputs else item[1].output,
            )
            for index, occurrence in order:
                relative = self._relative(occurrence.text)
                if occurrence.output and not stage_outputs:
                    resolved = relative
                    stage = mirror / relative
                elif occurrence.output:
                    target = requested_targets.get(relative)
                    if target is None:
                        candidate = self._output_target(
                            relative,
                            mirror,
                            budget,
                            exclusive=exclusive_outputs,
                            replace_stage=keep_workspace,
                            on_replace=record_mutation if keep_workspace else None,
                        )
                        target = targets.get(candidate.relative)
                        if target is None:
                            target = candidate
                            targets[target.relative] = target
                        else:
                            candidate.close()
                        requested_targets[relative] = target
                    _pop_overlapping_cached(cached_inputs, target.relative)
                    _pop_dirs_under(cached_dirs, target.relative)
                    resolved = target.relative
                    stage = target.stage
                else:
                    try:
                        descriptor, resolved = self._open_relative(relative)
                    except FileNotFoundError:
                        if stage_outputs:
                            raise
                        resolved = relative
                        stage = mirror / relative
                    else:
                        stage = mirror / resolved
                        try:
                            if not stage_outputs:
                                self._stage_header(mirror, descriptor, resolved)
                            elif cached_inputs is None:
                                self._copy_to_mirror(
                                    descriptor, mirror, resolved, budget, flat=flat_inputs,
                                )
                            else:
                                self._stage_cached_input(
                                    descriptor,
                                    mirror,
                                    stage,
                                    resolved,
                                    budget,
                                    cached_inputs,
                                    cached_dirs=cached_dirs,
                                    flat=flat_inputs,
                                    on_replace=record_mutation,
                                    on_cache_hit=record_cache_hit if keep_workspace else None,
                                )
                        finally:
                            os.close(descriptor)
                resolved_occurrences[index] = (resolved, stage)

            if keep_workspace and stage_outputs and backup_dir is not None:
                if cached_dirs:
                    for dir_path in sorted(
                        cached_dirs,
                        key=lambda path: (len(path.parts), path.as_posix()),
                    ):
                        snapshot_retained_dir(dir_path)
                if cached_inputs:
                    for cached_path, cached_meta in list(cached_inputs.items()):
                        if cached_path in snapped_paths:
                            continue
                        if any(
                            cached_path == mutated or cached_path.is_relative_to(mutated)
                            for mutated in mutated_paths
                        ):
                            continue
                        if any(
                            cached_path == snapped or cached_path.is_relative_to(snapped)
                            for snapped in snapped_dirs
                        ):
                            continue
                        try:
                            opened = _open_mirror_entry(mirror, cached_path)
                        except RestrictedPathError:
                            opened = None
                        if opened is None:
                            recover_cached_input(cached_path, cached_meta)
                            continue
                        cur_fd, cur_info = opened
                        recover = False
                        try:
                            if (
                                stat.S_ISREG(cur_info.st_mode)
                                and _stage_identity(cur_info) == cached_meta.stage
                            ):
                                record_cache_hit(cached_path, cached_meta, cur_fd, cur_info)
                            else:
                                recover = True
                        finally:
                            os.close(cur_fd)
                        if recover:
                            recover_cached_input(cached_path, cached_meta)

            if keep_workspace and stage_outputs and backup_dir is not None:
                max_passes = (len(cached_inputs) if cached_inputs else 0) + 2
                recovered: list[Path] = []
                for _attempt in range(max_passes):
                    recovered = validate_cached_inputs()
                    if not recovered:
                        break
                    for dir_path in list(snapped_dirs):
                        if any(mutated.is_relative_to(dir_path) for mutated in mutated_paths):
                            continue
                        if not any(
                            path == dir_path or path.is_relative_to(dir_path)
                            for path in recovered
                        ):
                            continue
                        stale_dirs = [
                            entry for entry in prep_rollbacks
                            if entry.relative == dir_path and entry.expect_tree is not None
                        ]
                        if stale_dirs:
                            prep_rollbacks[:] = [
                                entry for entry in prep_rollbacks
                                if not (
                                    entry.relative == dir_path
                                    and entry.expect_tree is not None
                                )
                            ]
                            for stale_dir in stale_dirs:
                                if stale_dir.backup_name is not None:
                                    shutil.rmtree(
                                        backup_dir / stale_dir.backup_name,
                                        ignore_errors=True,
                                    )
                        snapped_dirs.discard(dir_path)
                        snapped_dir_trees.pop(dir_path, None)
                        snapshot_retained_dir(dir_path)
                else:
                    if recovered:
                        mark_backup_corrupt()
                        raise RestrictedPathError(
                            "Retained staged inputs changed repeatedly during preparation"
                        )
                for dir_path, expect_tree in list(snapped_dir_trees.items()):
                    if any(mutated.is_relative_to(dir_path) for mutated in mutated_paths):
                        continue
                    if not _mirror_dir_matches(mirror, dir_path, expect_tree):
                        mark_backup_corrupt()
                        raise RestrictedPathError(
                            "Retained staged directory changed concurrently during preparation: "
                            f"{mirror / dir_path}"
                        )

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
            if exact_history is not None:
                previous_exact: dict[str, str] | None = dict(exact_history)
                exact_history.update(exact)
                request_exact = dict(exact_history)
            else:
                previous_exact = None
                request_exact = exact
            return RestrictedRequest(
                root=self.root,
                workspace=workspace,
                workspace_root=mirror,
                arguments=cast(dict[str, JsonValue], staged),
                canonical_arguments=cast(dict[str, JsonValue], canonical),
                exact=request_exact,
                targets=list(targets.values()),
                _publish_gate=publish_gate,
                _keep_workspace=keep_workspace,
                _backup_dir=backup_dir,
                _rollbacks=tuple(prep_rollbacks),
                _cached_inputs=cached_inputs,
                _cached_dirs=cached_dirs,
                _exact_history=exact_history,
                _previous_exact=previous_exact,
                _on_corrupt=on_corrupt,
            )
        except BaseException:
            for target in targets.values():
                target.close()
            if keep_workspace:
                _restore_stage_entries(
                    mirror,
                    backup_dir,
                    prep_rollbacks,
                    cached_inputs,
                    cached_dirs=cached_dirs,
                    on_corrupt=on_corrupt,
                    preserve_backup=backup_corrupted,
                )
            else:
                shutil.rmtree(workspace, ignore_errors=True)
            raise

    def _stage_cached_input(
        self,
        descriptor: int,
        mirror: Path,
        stage: Path,
        resolved: Path,
        budget: _CopyBudget,
        cached_inputs: dict[Path, _CachedInput],
        *,
        cached_dirs: set[Path] | None = None,
        flat: bool = False,
        on_replace: Callable[[Path], None] | None = None,
        on_cache_hit: Callable[[Path, _CachedInput, int, os.stat_result], None] | None = None,
    ) -> None:
        info = os.fstat(descriptor)
        if stat.S_ISREG(info.st_mode):
            source_id = _stage_identity(info)
            cached = cached_inputs.get(resolved)
            if cached is not None and cached.source == source_id and resolved.parts:
                parent_fd = _open_mirror_dir(mirror, resolved.parent, create=False)
                if parent_fd is not None:
                    try:
                        try:
                            stage_fd = os.open(resolved.name, _OPEN_FLAGS, dir_fd=parent_fd)
                        except FileNotFoundError:
                            stage_fd = -1
                        except OSError as error:
                            if error.errno in (errno.ELOOP, errno.ENOTDIR):
                                raise RestrictedPathError(
                                    f"Staging mirror contains a symlink or invalid entry: {stage}"
                                ) from error
                            raise
                        if stage_fd >= 0:
                            try:
                                stage_info = os.fstat(stage_fd)
                                if (
                                    stat.S_ISREG(stage_info.st_mode)
                                    and _stage_identity(stage_info) == cached.stage
                                ):
                                    if budget.remaining_entries <= 0:
                                        raise RestrictedPathError(
                                            "Restricted directory exceeds the staging entry limit"
                                        )
                                    budget.remaining_entries -= 1
                                    if on_cache_hit is not None:
                                        on_cache_hit(resolved, cached, stage_fd, stage_info)
                                    return
                            finally:
                                os.close(stage_fd)
                    finally:
                        os.close(parent_fd)
            if on_replace is not None:
                on_replace(resolved)
            _pop_overlapping_cached(cached_inputs, resolved)
            _pop_dirs_under(cached_dirs, resolved)
            _remove_staged_relative(mirror, resolved)
            self._copy_to_mirror(descriptor, mirror, resolved, budget, flat=flat)
            opened = _open_mirror_entry(mirror, resolved)
            if opened is None:
                raise RestrictedPathError(f"Staged input disappeared: {stage}")
            staged_fd, staged_info = opened
            os.close(staged_fd)
            cached_inputs[resolved] = _CachedInput(source_id, _stage_identity(staged_info))
            return
        if on_replace is not None:
            on_replace(resolved)
        _pop_overlapping_cached(cached_inputs, resolved)
        _pop_dirs_under(cached_dirs, resolved)
        _remove_staged_relative(mirror, resolved)
        self._copy_to_mirror(descriptor, mirror, resolved, budget, flat=flat)
        if cached_dirs is not None:
            cached_dirs.add(resolved)

    @staticmethod
    def _stage_header(mirror: Path, descriptor: int, resolved: Path) -> None:
        """Readiness uses file existence, directory type and at most the NIfTI header."""
        mode = os.fstat(descriptor).st_mode
        if stat.S_ISDIR(mode):
            dir_fd = _open_mirror_dir(mirror, resolved, create=True)
            if dir_fd is not None:
                os.close(dir_fd)
            return
        if not stat.S_ISREG(mode) or not resolved.parts:
            raise RestrictedPathError("Readiness requires a regular file or directory")
        parent_fd = _open_mirror_dir(mirror, resolved.parent, create=True)
        assert parent_fd is not None
        try:
            flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_CLOEXEC | os.O_NOFOLLOW
            out_fd = os.open(resolved.name, flags, 0o600, dir_fd=parent_fd)
            try:
                writer = os.fdopen(out_fd, "wb")
            except BaseException:
                os.close(out_fd)
                raise
            with os.fdopen(os.dup(descriptor), "rb") as source, writer:
                lower = resolved.name.lower()
                if lower.endswith(".nii.gz"):
                    # Preserve malformed headers for the normal readiness diagnostic.
                    writer.write(source.read(64 * 1024))
                elif lower.endswith(".nii"):
                    writer.write(source.read(540))
        finally:
            os.close(parent_fd)

    def _relative(self, text: str, *, base: Path = Path()) -> Path:
        if "\0" in text:
            raise RestrictedPathError("Path arguments may not contain NUL bytes")
        candidate = Path(text).expanduser()
        if candidate.is_absolute():
            normalized = Path(os.path.normpath(candidate))
            for alias in self._root_aliases:
                try:
                    return normalized.relative_to(alias)
                except ValueError:
                    continue
            raise RestrictedPathError(
                f"Path is outside the restricted root: {normalized}"
            )
        combined = Path(os.path.normpath(base / candidate))
        if combined.is_absolute() or combined == Path("..") or ".." in combined.parts:
            raise RestrictedPathError(f"Path is outside the restricted root: {text}")
        return Path() if combined == Path(".") else combined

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

    def _open_parent(self, relative: Path) -> tuple[int, Path]:
        """Open an output parent, creating missing ordinary directories beneath the root."""
        pending = list(relative.parts)
        resolved = Path()
        descriptor = os.dup(self._descriptor)
        links = 0
        try:
            while pending:
                name = pending.pop(0)
                try:
                    child = os.open(
                        name, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=descriptor,
                    )
                except FileNotFoundError:
                    os.mkdir(name, dir_fd=descriptor)
                    child = os.open(
                        name, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=descriptor,
                    )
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
            return descriptor, resolved
        except BaseException:
            os.close(descriptor)
            raise

    def _output_target(
        self,
        relative: Path,
        mirror: Path,
        budget: _CopyBudget,
        *,
        exclusive: bool = False,
        replace_stage: bool = False,
        on_replace: Callable[[Path], None] | None = None,
    ) -> _OutputTarget:
        if not relative.parts:
            raise RestrictedPathError("The restricted root itself cannot be an output target")
        parent, resolved_parent = self._open_parent(relative.parent)
        name = relative.name
        links = 0
        try:
            while True:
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
                if not resolved.parts:
                    raise RestrictedPathError(
                        "The restricted root itself cannot be an output target"
                    )
                following, resolved_parent = self._open_parent(resolved.parent)
                os.close(parent)
                parent = following
                name = resolved.name
            resolved = resolved_parent / name
            stage = mirror / resolved
            if on_replace is not None:
                on_replace(resolved)
            if replace_stage:
                _remove_staged_relative(mirror, resolved)
            existed = False
            try:
                source = os.open(name, _OPEN_FLAGS, dir_fd=parent)
            except FileNotFoundError:
                pass
            else:
                if exclusive:
                    os.close(source)
                    raise FileExistsError(self.root / resolved)
                existed = True
                try:
                    self._copy_to_mirror(source, mirror, resolved, budget)
                finally:
                    os.close(source)
            parent_dir_fd = _open_mirror_dir(mirror, resolved.parent, create=True)
            if parent_dir_fd is not None:
                os.close(parent_dir_fd)
            original_files: dict[Path, tuple[int, int, int]] = {}
            if existed:
                opened = _open_mirror_entry(mirror, resolved)
                if opened is not None:
                    stage_fd, _stage_info = opened
                    try:
                        _snapshot_staged_files(stage_fd, stage, original_files)
                    finally:
                        os.close(stage_fd)
            return _OutputTarget(resolved, parent, name, stage, existed, original_files)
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
    ) -> None:
        if not resolved.parts:
            if budget.remaining_entries <= 0:
                raise RestrictedPathError("Restricted directory exceeds the staging entry limit")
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
    ) -> None:
        if budget.remaining_entries <= 0 or len(ancestors) > 128:
            raise RestrictedPathError("Restricted directory exceeds the staging entry limit")
        budget.remaining_entries -= 1
        info = os.fstat(descriptor)
        if stat.S_ISREG(info.st_mode):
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
        dst_dir_fd = _mkdir_no_follow(dst_parent_fd, name, logical=logical)
        try:
            self._copy_dir_contents(
                descriptor, dst_dir_fd, logical, {*ancestors, identity}, budget, flat=flat,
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
    ) -> None:
        with os.scandir(descriptor) as entries:
            for entry in entries:
                if flat and entry.is_dir(follow_symlinks=False):
                    budget.remaining_entries -= 1
                    if budget.remaining_entries < 0:
                        raise RestrictedPathError("Restricted directory exceeds the entry limit")
                    continue
                name = entry.name
                child_logical = logical / name
                try:
                    child = os.open(name, _OPEN_FLAGS, dir_fd=descriptor)
                except OSError as error:
                    if error.errno != errno.ELOOP:
                        raise
                    target = os.readlink(name, dir_fd=descriptor)
                    child_relative = self._link_relative(target, logical, ())
                    child, child_logical = self._open_relative(child_relative)
                try:
                    if flat and stat.S_ISDIR(os.fstat(child).st_mode):
                        continue
                    self._copy_entry(child, dst_dir_fd, name, child_logical, nested, budget)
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
    _keep_workspace: bool = False
    _published: bool = False
    _backup_dir: Path | None = None
    _rollbacks: tuple[_StageRollback, ...] = ()
    _cached_inputs: dict[Path, _CachedInput] | None = None
    _cached_dirs: set[Path] | None = None
    _exact_history: dict[str, str] | None = None
    _previous_exact: dict[str, str] | None = None
    _on_corrupt: Callable[[], None] | None = None

    def publish_completed(self, progress: Path) -> None:
        """On interruption publish only checkpointed cases, never the active case."""
        directory = self.arguments.get("output_checkpoint_dir")
        cases = self.arguments.get("cases")
        if not isinstance(directory, str) or not isinstance(cases, list) or not progress.is_file():
            return
        targets = {Path(directory)}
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
        validated: list[tuple[_OutputTarget, int, os.stat_result]] = []
        try:
            for target in sorted(self.targets, key=lambda item: len(item.relative.parts)):
                if only is not None and target.stage not in only:
                    continue
                if any(target.stage.is_relative_to(path) for path in published_directories):
                    continue
                opened = _open_mirror_entry(self.workspace_root, target.relative)
                if opened is None:
                    continue
                stage_fd, info = opened
                try:
                    if stat.S_ISREG(info.st_mode):
                        if info.st_nlink != 1:
                            raise RestrictedPathError(
                                f"Worker produced a hard-linked output: {target.stage}"
                            )
                        if target.original_files.get(target.stage) != (
                            info.st_ino, info.st_ctime_ns, info.st_size,
                        ):
                            _validate_destination_fd(
                                target.parent,
                                target.name,
                                existed=target.existed,
                                src_fd=stage_fd,
                                stage_info=info,
                                stage_path=target.stage,
                                original_files=target.original_files,
                            )
                    elif stat.S_ISDIR(info.st_mode):
                        _validate_output_tree_fd(stage_fd, target.stage)
                        _validate_destination_fd(
                            target.parent,
                            target.name,
                            existed=target.existed,
                            src_fd=stage_fd,
                            stage_info=info,
                            stage_path=target.stage,
                            original_files=target.original_files,
                        )
                        published_directories.append(target.stage)
                    else:
                        raise RestrictedPathError(
                            f"Worker produced an unsupported output: {target.stage}"
                        )
                except BaseException:
                    os.close(stage_fd)
                    raise
                validated.append((target, stage_fd, info))
            for target, stage_fd, info in validated:
                if stat.S_ISREG(info.st_mode):
                    if target.original_files.get(target.stage) != (
                        info.st_ino, info.st_ctime_ns, info.st_size,
                    ):
                        self._publish_file_fd(
                            stage_fd, info, target.stage, target.parent, target.name,
                            target.existed,
                        )
                else:
                    self._publish_directory_fd(stage_fd, info, target)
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
                return root + text[len(mirror):]
            return text

        return _copy_json(value, restore)

    def restore_canonical(self, value: JsonValue) -> JsonValue:
        """Replace private mirror paths with their canonical restricted-root spelling."""
        mirror = self.workspace_root.as_posix()
        root = self.root.as_posix()
        return _copy_json(
            value,
            lambda text: root + text[len(mirror):]
            if text == mirror or text.startswith(mirror + os.sep) else text,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for target in self.targets:
            target.close()
        if not self._keep_workspace:
            shutil.rmtree(self.workspace, ignore_errors=True)
            return
        if not self._published:
            if self._exact_history is not None and self._previous_exact is not None:
                self._exact_history.clear()
                self._exact_history.update(self._previous_exact)
            _restore_stage_entries(
                self.workspace_root,
                self._backup_dir,
                self._rollbacks,
                self._cached_inputs,
                cached_dirs=self._cached_dirs,
                on_corrupt=self._on_corrupt,
            )
            return
        if self._backup_dir is not None:
            shutil.rmtree(self._backup_dir, ignore_errors=True)

    @staticmethod
    def _publish_file_fd(
        src_fd: int,
        info: os.stat_result,
        source: Path,
        parent: int,
        name: str,
        existed: bool,
    ) -> None:
        temporary = f".medmlx-{uuid4().hex}.tmp"
        try:
            if not stat.S_ISREG(info.st_mode):
                raise RestrictedPathError(f"Worker produced an unsupported output: {source}")
            if info.st_nlink != 1:
                raise RestrictedPathError(f"Worker produced a hard-linked output: {source}")
            mode = stat.S_IMODE(info.st_mode) & 0o777
            if _clone_fd_to_dir(src_fd, parent, temporary):
                tmp_fd = os.open(
                    temporary, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW, dir_fd=parent,
                )
                try:
                    os.fchmod(tmp_fd, mode)
                    os.utime(tmp_fd, ns=(info.st_atime_ns, info.st_mtime_ns))
                finally:
                    os.close(tmp_fd)
            else:
                descriptor = os.open(
                    temporary,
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
            if existed:
                os.replace(temporary, name, src_dir_fd=parent, dst_dir_fd=parent)
            else:
                os.link(
                    temporary, name, src_dir_fd=parent, dst_dir_fd=parent,
                    follow_symlinks=False,
                )
                os.unlink(temporary, dir_fd=parent)
        finally:
            with suppress(FileNotFoundError):
                os.unlink(temporary, dir_fd=parent)

    def _publish_directory_fd(
        self, src_fd: int, info: os.stat_result, target: _OutputTarget,
    ) -> None:
        if target.existed:
            destination = os.open(
                target.name, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=target.parent,
            )
        else:
            os.mkdir(
                target.name, stat.S_IMODE(info.st_mode) & 0o777,
                dir_fd=target.parent,
            )
            destination = os.open(
                target.name, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=target.parent,
            )
        try:
            self._copy_output_directory_fd(
                src_fd, destination, target.stage, target.original_files,
            )
        finally:
            os.close(destination)

    def _copy_output_directory_fd(
        self,
        src_fd: int,
        destination: int,
        stage_path: Path,
        original_files: dict[Path, tuple[int, int, int]],
    ) -> None:
        with os.scandir(src_fd) as entries:
            names = sorted(entry.name for entry in entries)
        for name in names:
            child_stage = stage_path / name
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
                    before = original_files.get(child_stage)
                    if before != (info.st_ino, info.st_ctime_ns, info.st_size):
                        self._publish_file_fd(
                            child_fd, info, child_stage, destination, name, before is not None,
                        )
                    continue
                if not stat.S_ISDIR(info.st_mode):
                    raise RestrictedPathError(
                        f"Worker produced an unsupported output: {child_stage}"
                    )
                try:
                    nested = os.open(
                        name, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=destination,
                    )
                except FileNotFoundError:
                    os.mkdir(
                        name, stat.S_IMODE(info.st_mode) & 0o777, dir_fd=destination,
                    )
                    nested = os.open(
                        name, _OPEN_FLAGS | os.O_DIRECTORY, dir_fd=destination,
                    )
                try:
                    self._copy_output_directory_fd(child_fd, nested, child_stage, original_files)
                finally:
                    os.close(nested)
            finally:
                os.close(child_fd)


@dataclass(slots=True)
class RestrictedSessionWorkspace:
    """Session-scoped private mirror that preserves staged inputs across steps."""

    workspace: Path
    mirror: Path = field(init=False)
    exact: dict[str, str] = field(init=False)
    _staged_inputs: dict[Path, _CachedInput] = field(init=False)
    _staged_dirs: set[Path] = field(init=False)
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
        self.exact = {}
        self._staged_inputs = {}
        self._staged_dirs = set()
        self._step_lock = threading.Lock()
        self._state_lock = threading.Lock()

    def _mark_corrupt(self) -> None:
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
            arguments,
            self.workspace,
            self.mirror,
            cached_inputs=self._staged_inputs,
            cached_dirs=self._staged_dirs,
            exact_history=self.exact,
            flat_inputs="input_dir" in arguments,
            publish_gate=publish_gate,
            on_corrupt=self._mark_corrupt,
            max_bytes=max_bytes,
            max_entries=max_entries,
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
