"""Export all pinned FleXray ensemble members and check both formats against PyTorch."""

import sys
import types
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol, cast

import torch
import yaml

from medmlx_convert import export_and_check, recipe_args
from medmlx_convert.boundary import (
    as_module,
    as_str_dict,
    hf_snapshot,
    load_safetensors,
)
from medmlx_convert.evidence import LabelMode, LabelRequirement
from medmlx_convert.image_inputs import chest_tensor
from medmlx_convert.provenance import BuildSource
from medmlx_convert.sources import github_source

REPO = "VictorButoi/flexray"
REVISION = "6b63ddf09cfdff99aea494e3738cf243a4e22cdb"
# The FleXray package's own uv config points torch at a CUDA index, so only the model source
# is fetched, at the commit flexray-mlx pins.
SOURCE_REPO = "VictorButoi/FleXray"
SOURCE_REVISION = "bf6d01426fd3ae012aff9253ec9c9952c58bc960"
SOURCE_FILES = ("models/unet.py", "models/nn/__init__.py", "models/nn/blocks.py")


class _UNetModule(Protocol):
    """Runtime-fetched ``fxr.models.unet`` module surface."""

    UNet: object


def keep_source(path: str) -> str | None:
    """Map the required FleXray package files from the verified Git tree."""
    prefix = "src/fxr/"
    name = path.removeprefix(prefix)
    return f"fxr/{name}" if path.startswith(prefix) and name in SOURCE_FILES else None


def fxr_unet(workspace: Path) -> type[torch.nn.Module]:
    """Return the upstream FleXray ``UNet`` class from the pinned source revision.

    The needed files are fetched from a verified Git object and imported under
    stub parent packages.
    """
    root = github_source(SOURCE_REPO, SOURCE_REVISION, keep_source, workspace) / "fxr"
    # Namespace parents skip fxr's training-only package imports.
    for package, directory in (("fxr", root), ("fxr.models", root / "models")):
        module = types.ModuleType(package)
        module.__path__ = [str(directory)]
        sys.modules[package] = module
    unet_cls = cast(_UNetModule, import_module("fxr.models.unet")).UNet
    if not isinstance(unet_cls, type) or not issubclass(unet_cls, torch.nn.Module):
        raise TypeError("fxr.models.unet.UNet is not a torch.nn.Module subclass")
    return unet_cls


def main() -> None:
    options = recipe_args("flexray")
    out_dir = options.out
    snapshot = hf_snapshot(
        REPO, REVISION, ["members/*/config.yml", "members/*/model.safetensors"]
    )
    # flexray-mlx runs one 256x256 radiograph after percentile min-max scaling to [0, 1].
    image = chest_tensor((256, 256), normalized=False, channels=1)
    passed = True
    with TemporaryDirectory() as source_workspace:
        model_class = fxr_unet(Path(source_workspace))
        for member_name in ("flux000", "flux025", "flux0375", "flux050", "flux075"):
            member = snapshot / "members" / member_name
            config_path = member / "config.yml"
            document = as_str_dict(yaml.safe_load(config_path.read_text()), "config.yml")
            config = as_str_dict(document["model"], "config.yml model")
            if config.pop("_class") != "fxr.models.UNet":
                raise ValueError(f"unexpected FleXray model class in {config_path}")
            model = as_module(model_class(**config), "FleXray UNet")
            model.load_state_dict(load_safetensors(member / "model.safetensors"))
            # Independent sigmoid labels: argmax agreement is not a segmentation metric here.
            passed &= export_and_check(
                model, {"image": image}, ["multilabel_logits"],
                out_dir / f"flexray_{member.name}", tolerance=1e-2,
                source=BuildSource.capture(
                    Path(__file__), member / "model.safetensors", origin=f"{REPO}@{REVISION}",
                    configuration={"config": config_path.as_posix(),
                                   "source": f"VictorButoi/FleXray@{SOURCE_REVISION}"},
                ),
                profile=options.profile, source_device=options.source_device,
                coreml_profile=options.coreml_profile,
                # Each channel is an independent sigmoid decision at 0.5 (raw logit >0).
                output_requirements=(
                    LabelRequirement("multilabel_logits", LabelMode.INDEPENDENT, 0.999),
                ),
            )
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
