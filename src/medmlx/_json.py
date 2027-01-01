"""Error descriptions and JSON response contracts shared by workers and clients."""

from typing import cast

from medmlx_core.errors import (
    AssetNotReadyError,
    InvalidInputError,
    MissingDependencyError,
    ModelExecutionError,
)

from medmlx.payloads import ErrorCategory, WorkerError

# Providers may subclass these; the category names the shared base so callers
# can branch on it without knowing each provider's exception classes.
_CATEGORIES: tuple[tuple[type[Exception], ErrorCategory], ...] = (
    (AssetNotReadyError, "AssetNotReadyError"),
    (MissingDependencyError, "MissingDependencyError"),
    (InvalidInputError, "InvalidInputError"),
    (ModelExecutionError, "ModelExecutionError"),
)


_PATH_ERRORS = (FileExistsError, FileNotFoundError, IsADirectoryError, NotADirectoryError)


def error_text(error: Exception) -> str:
    """Return the message to show for ``error``, never empty and never only a path.

    Path checks raise, for example, ``FileNotFoundError(path)``, whose text is the
    path alone. The class name then says what is wrong with it.
    """
    name = type(error).__name__
    message = str(error)
    if isinstance(error, _PATH_ERRORS) and error.strerror is None:
        return f"{name}: {message}"
    return message or name


def worker_error(error: Exception) -> WorkerError:
    """Describe a runner exception for the response packet.

    ``type`` is the raised class name. ``category`` is added when the class
    derives from a shared ``medmlx_core`` error, and ``hint`` when the
    exception carries a non-empty ``hint`` string.
    """
    name = type(error).__name__
    packet: WorkerError = {"type": name, "message": str(error) or name}
    for base, category in _CATEGORIES:
        if isinstance(error, base):
            packet["category"] = category
            break
    hint = cast(object, getattr(error, "hint", None))
    if isinstance(hint, str) and hint.strip():
        packet["hint"] = hint
    return packet


def require_string_keys(value: object) -> None:
    """Reject keys JSON would coerce, including inside arrays and nested objects."""

    if isinstance(value, dict):
        for key, item in cast(dict[object, object], value).items():
            if not isinstance(key, str):
                raise TypeError("Model run JSON object keys must be strings")
            require_string_keys(item)
    elif isinstance(value, list | tuple):
        for item in cast(list[object] | tuple[object, ...], value):
            require_string_keys(item)

