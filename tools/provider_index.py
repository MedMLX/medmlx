"""Build offline installation hints from the providers in the locked MedMLX extras."""

import argparse
import json
from pathlib import Path

from packaging.utils import canonicalize_name

import medmlx

INDEX = Path(__file__).resolve().parents[1] / "src/medmlx/_providers.json"


def render() -> str:
    """Use validated model IDs. An entry point can have a different name."""
    report = medmlx.list_packages()
    if report["discovery_errors"]:
        raise ValueError(f"Provider discovery failed: {report['discovery_errors']}")
    providers: dict[str, list[str]] = {}
    for family in report["families"]:
        for package in family["packages"]:
            name = canonicalize_name(package["name"])
            if not package["models"]:
                raise ValueError(f"No registered models found for {name}")
            providers[name] = package["models"]
    return json.dumps(providers, indent=2, sort_keys=True) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = render()
    if args.check:
        if not INDEX.is_file() or INDEX.read_text(encoding="utf-8") != content:
            parser.error("Stale provider index. Run make provider-index.")
    else:
        INDEX.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
