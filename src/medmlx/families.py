"""Model families declared as optional dependencies of the MedMLX distribution."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from importlib.metadata import PackageNotFoundError, distribution
from importlib.resources import files
from typing import cast

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

FAMILIES = ("segment", "generate", "vision", "vlm")
_UTILITY_DISTRIBUTIONS = frozenset({"nibabel", "numpy", "pillow", "pydantic", "scipy"})


@dataclass(frozen=True, slots=True)
class SubPackage:
    """One optional runtime requirement and its installed version, if present."""

    name: str
    source: str
    version: str | None


@dataclass(frozen=True, slots=True)
class Family:
    """A named install extra and the runtimes declared in its requirements."""

    name: str
    version: str | None
    packages: tuple[SubPackage, ...]


def _members(requirements: list[Requirement], family: str) -> list[Requirement]:
    return [
        item for item in requirements
        if item.marker is not None
        and "extra" in str(item.marker)
        and item.marker.evaluate({"extra": family})
        and canonicalize_name(item.name) not in _UTILITY_DISTRIBUTIONS
    ]


@cache
def _providers() -> dict[str, str]:
    """The locked providers' model IDs, including packages absent on this machine."""
    data = files("medmlx").joinpath("_providers.json").read_text(encoding="utf-8")
    providers: object = json.loads(data)
    if not isinstance(providers, dict):
        raise ValueError("Invalid provider index")
    owners: dict[str, str] = {}
    for package, models in cast(dict[str, object], providers).items():
        if not isinstance(models, list):
            raise ValueError("Invalid model list")
        for model in cast(list[object], models):
            if not isinstance(model, str) or model in owners:
                raise ValueError("Invalid or ambiguous model ID")
            owners[model] = package
    return owners


def install_target(model_id: str) -> tuple[str, str] | None:
    """Pair a registered model's package with its current MedMLX extra."""
    # Optional advice must not hide the original lookup error on a damaged install.
    try:
        package = _providers().get(model_id)
        if package is None:
            return None
        requirements = [Requirement(text) for text in distribution("medmlx").requires or []]
    except (PackageNotFoundError, OSError, ValueError):
        return None
    for family in FAMILIES:
        if any(canonicalize_name(item.name) == package for item in _members(requirements, family)):
            return package, family
    return None


def families() -> list[Family]:
    """Read family membership from installed metadata, including absent runtimes."""
    package = distribution("medmlx")
    requirements = [Requirement(text) for text in package.requires or []]
    tree: list[Family] = []
    for name in FAMILIES:
        members = _members(requirements, name)
        tree.append(
            Family(
                name,
                package.version,
                tuple(
                    SubPackage(
                        item.name,
                        item.url or str(item.specifier),
                        installed_version(item.name),
                    )
                    for item in sorted(members, key=lambda item: canonicalize_name(item.name))
                ),
            )
        )
    return tree


def family_index(tree: list[Family]) -> dict[str, str]:
    """Map each runtime's canonical distribution name to its install family."""
    return {
        canonicalize_name(package.name): family.name
        for family in tree
        for package in family.packages
    }


def installed_version(name: str) -> str | None:
    """Return a distribution's version, or ``None`` when it has no installed metadata."""
    try:
        return distribution(name).version
    except PackageNotFoundError:
        return None
