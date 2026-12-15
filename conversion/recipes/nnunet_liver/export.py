"""Export the released Zenodo 18807203 liver nnU-Net at its planned patch size."""

import os
import sys
import tempfile
from pathlib import Path

import torch

from medmlx_convert import export_and_check, recipe_args
from medmlx_convert.image_inputs import ct_tensor
from medmlx_convert.nnunet import load_nnunet_network
from medmlx_convert.provenance import BuildSource
from medmlx_convert.rewrites import COREAI_3D, COREML_3D

RECORD = "https://zenodo.org/api/records/18807203/files"


def main() -> None:
    options = recipe_args("nnunet_liver")
    out_dir = options.out
    folder = Path(torch.hub.get_dir()) / "nnunet-liver-18807203"
    for filename in ("plans.json", "dataset.json", "checkpoint_final.pth"):
        target = folder / ("fold_0" if filename.endswith(".pth") else "") / filename
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                partial = Path(tmp) / filename
                torch.hub.download_url_to_file(f"{RECORD}/{filename}/content", str(partial))
                os.replace(partial, target)
    network = load_nnunet_network(folder)
    image = ct_tensor(network.input_shape)
    passed = export_and_check(
        network.model, {"image": image}, ["logits"], out_dir / "nnunet_liver",
        source=BuildSource.capture(
            Path(__file__), folder / "fold_0/checkpoint_final.pth", origin=RECORD,
            unverified_checkpoint=True,
            configuration={"plans": (folder / "plans.json").as_posix(),
                           "dataset": (folder / "dataset.json").as_posix()},
        ), tolerance=1e-2,
        coreai_swaps=COREAI_3D, coreml_swaps=COREML_3D,
        profile=options.profile, source_device=options.source_device,
        coreml_profile=options.coreml_profile,
    )
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
