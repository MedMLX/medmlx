"""Composite model workflows executed inside the standard MedMLX worker."""

from typing import cast


def structure_names(value: object, field: str) -> list[str]:
    """Validate one structure name or a nonempty list of unique names."""
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, list) or not items or not all(
        isinstance(item, str) and item.strip() for item in cast(list[object], items)
    ):
        raise ValueError(f"{field} must be a structure name or a non-empty list of names")
    names = cast(list[str], items)
    if len(set(names)) != len(names):
        raise ValueError(f"{field} must not repeat a name")
    return names
