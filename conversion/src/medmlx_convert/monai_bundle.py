"""Build a MONAI bundle's network the way the bundle's own config does."""

import sys
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from monai.bundle.config_parser import ConfigParser

from medmlx_convert.boundary import as_state_dict, hf_snapshot, unwrap


@contextmanager
def _bundle_import_scope(root: Path) -> Generator[None]:
    """Temporarily expose ``root`` on ``sys.path`` and isolate ``scripts.*`` imports."""
    entry = str(root)
    inserted = (root / "scripts").is_dir() and entry not in sys.path
    saved_scripts = {
        name: mod
        for name, mod in list(sys.modules.items())
        if name == "scripts" or name.startswith("scripts.")
    }
    for name in saved_scripts:
        sys.modules.pop(name, None)
    if inserted:
        sys.path.insert(0, entry)
    try:
        yield
    finally:
        for name in [
            name for name in list(sys.modules) if name == "scripts" or name.startswith("scripts.")
        ]:
            sys.modules.pop(name, None)
        sys.modules.update(saved_scripts)
        if inserted and entry in sys.path:
            sys.path.remove(entry)


@dataclass(frozen=True)
class BundleNetwork:
    """A MONAI bundle network loaded from its pinned snapshot and checkpoint."""

    model: torch.nn.Module
    checkpoint: Path
    origin: str
    configuration: dict[str, str]


def load_bundle_network(
    repo_id: str,
    revision: str,
    network_key: str = "network_def",
    checkpoint: str = "models/model.pt",
    drop_args: tuple[str, ...] = (),
    set_args: dict[str, object] | None = None,
) -> BundleNetwork:
    """Build a MONAI bundle at its declared revision through its own config loader.

    ``drop_args`` removes network arguments that the pinned MONAI no longer accepts;
    ``set_args`` overrides network arguments.
    """
    root = hf_snapshot(
        repo_id, revision, ["configs/*", "scripts/*", "scripts/**/*", checkpoint]
    )
    parser = ConfigParser()
    parser.read_config(str(root / "configs" / "inference.json"))
    parser["bundle_root"] = str(root)
    for name in drop_args:
        del parser[network_key][name]
    for name, value in (set_args or {}).items():
        parser[f"{network_key}#{name}"] = value
    with _bundle_import_scope(root):
        network = parser.get_parsed_content(network_key)
    assert isinstance(network, torch.nn.Module)
    loaded: object = torch.load(root / checkpoint, map_location="cpu", weights_only=True)
    # Some bundles wrap the weights as {"model": state_dict}.
    state = unwrap(loaded, "model")
    network.load_state_dict(as_state_dict(state, str(root / checkpoint)))
    return BundleNetwork(network.eval(), root / checkpoint, f"{repo_id}@{revision}", {
        "config": "configs/inference.json", "network_key": network_key,
        **{f"drop/{name}": "" for name in drop_args},
        **{f"set/{name}": str(value) for name, value in (set_args or {}).items()},
    })
