"""Admit decoded data against this machine's memory instead of fixed ceilings.

Readers and parsers ask one question before they allocate: does this decoded
volume, series or staged input fit the host? The answer comes from physical
memory, not from a constant chosen for a smaller machine. By default one decoded
object may use half of physical memory. ``MEDMLX_MAX_VOLUME_BYTES`` overrides
that, as a byte count with an optional binary suffix (``64G``, ``512MiB``) or
``unlimited``.

Format safeguards stay separate and fixed: header and extension sizes, the gzip
compression ratio, axis counts and symlink depth protect against malformed or
hostile files and do not scale with memory.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
from functools import cache

from medmlx_core.errors import InvalidInputError

VOLUME_BUDGET_VARIABLE = "MEDMLX_MAX_VOLUME_BYTES"
# Used only when the host does not report its physical memory.
_FALLBACK_TOTAL_BYTES = 16 << 30
_UNITS = {"": 1, "k": 1 << 10, "m": 1 << 20, "g": 1 << 30, "t": 1 << 40}
_SIZE = re.compile(r"(\d+)\s*([kmgt]?)(?:i?b)?", re.IGNORECASE)


@cache
def physical_memory_bytes() -> int | None:
    """Return installed physical memory in bytes, or None when the host hides it."""
    if platform.system() == "Darwin":
        try:
            completed = subprocess.run(
                ["/usr/sbin/sysctl", "-n", "hw.memsize"],
                check=False, capture_output=True, text=True,
            )
        except OSError:
            completed = None
        raw = "" if completed is None else completed.stdout.strip()
        if raw.isdigit():
            return int(raw)
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return None
    return pages * page_size if pages > 0 and page_size > 0 else None


def parse_bytes(text: str, *, name: str = VOLUME_BUDGET_VARIABLE) -> int | None:
    """Parse ``123``, ``64G``, ``64GiB`` or ``512MB`` (binary units); None means unlimited."""
    value = text.strip()
    if value.casefold() in {"unlimited", "off", "none"}:
        return None
    match = _SIZE.fullmatch(value)
    if match is None or int(match[1]) <= 0:
        raise InvalidInputError(
            f"{name} must be a positive byte count such as 68719476736, 64G or 512MiB, "
            f"or 'unlimited'; got {text!r}"
        )
    return int(match[1]) * _UNITS[match[2].casefold()]


def volume_budget_bytes() -> int | None:
    """Return the decoded bytes one volume, series or staged input may use, None if unlimited.

    ``MEDMLX_MAX_VOLUME_BYTES`` wins when set; otherwise half of physical memory
    (8 GiB when the host does not report it).
    """
    raw = os.environ.get(VOLUME_BUDGET_VARIABLE)
    if raw is not None and raw.strip():
        return parse_bytes(raw)
    total = physical_memory_bytes()
    return (_FALLBACK_TOTAL_BYTES if total is None else total) // 2


def format_bytes(count: int) -> str:
    """Render a byte count in binary units for messages, for example ``1.50 GiB``."""
    size = float(count)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{count} B" if unit == "B" else f"{size:.2f} {unit}"
        size /= 1024
    raise AssertionError("unreachable")


def check_budget(role: str, required_bytes: int, *, what: str = "decoded volume") -> None:
    """Raise ``InvalidInputError`` when ``required_bytes`` exceeds ``volume_budget_bytes()``.

    The message starts with ``role`` and names the override variable, so a caller
    who knows the machine can raise it.
    """
    budget = volume_budget_bytes()
    if budget is None or required_bytes <= budget:
        return
    total = physical_memory_bytes()
    source = (
        f"set by {VOLUME_BUDGET_VARIABLE}" if os.environ.get(VOLUME_BUDGET_VARIABLE, "").strip()
        else "half of this machine's memory" if total is not None
        else "half of an assumed 16 GiB"
    )
    raise InvalidInputError(
        f"{role} {what} requires {required_bytes} bytes ({format_bytes(required_bytes)}); "
        f"the memory budget is {budget} bytes ({format_bytes(budget)}, {source}). "
        f"Set {VOLUME_BUDGET_VARIABLE} to change it."
    )
