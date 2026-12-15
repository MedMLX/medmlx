"""Export TotalSegmentator's 3 mm model to Core AI and Core ML, then check both against PyTorch."""

import os
import sys
import tempfile
import zipfile
from pathlib import Path

import torch

from medmlx_convert import export_and_check, recipe_args
from medmlx_convert.image_inputs import ct_tensor
from medmlx_convert.nnunet import load_nnunet_network
from medmlx_convert.provenance import BuildSource
from medmlx_convert.rewrites import COREAI_3D, COREML_3D

# TotalSegmentator v2 `--fast`: all 117 classes of the open `total` task (Apache-2.0) at 3 mm,
# as one nnU-Net PlainConvUNet. nnunet-mlx runs it under the totalsegmentator-v2-ct profile.
DATASET = "Dataset297_TotalSegmentator_total_3mm_1559subj"
TRAINED_MODEL = "nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres"
WEIGHTS_URL = (
    f"https://github.com/wasserth/TotalSegmentator/releases/download/v2.0.0-weights/{DATASET}.zip"
)


def weights_dir() -> Path:
    """Use explicit TotalSeg paths or a converter-owned upstream source cache."""
    if "TOTALSEG_WEIGHTS_PATH" in os.environ:
        return Path(os.environ["TOTALSEG_WEIGHTS_PATH"])
    # Other ports rewrite TotalSegmentator's plans in place. Keep the source oracle separate.
    default_home = Path(torch.hub.get_dir()) / "medmlx-convert" / "totalsegmentator-v2.0.0"
    home = Path(os.environ.get("TOTALSEG_HOME_DIR", default_home))
    return home / "nnunet" / "results"


def _extract_zip_safely(archive: Path, destination: Path, *, max_bytes: int) -> None:
    if not destination.parent.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as stage_dir:
        staged = Path(stage_dir)
        remaining = max_bytes
        with zipfile.ZipFile(archive) as zip_file:
            for member in zip_file.infolist():
                if member.is_dir():
                    continue
                relative = Path(member.filename)
                if not relative.parts or relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"Unsafe archive entry path: {member.filename}")
                target = staged / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with zip_file.open(member) as source, target.open("xb") as output:
                    while chunk := source.read(min(remaining + 1, 1024 * 1024)):
                        if len(chunk) > remaining:
                            raise ValueError("Expanded archive exceeds byte budget")
                        output.write(chunk)
                        remaining -= len(chunk)
        os.replace(staged / DATASET, destination)


def trained_model_folder() -> Path:
    """Return the nnU-Net trained-model folder, downloading the release if absent."""
    results = weights_dir()
    dataset_root = results / DATASET
    folder = dataset_root / TRAINED_MODEL
    if not folder.exists():
        if not WEIGHTS_URL.startswith("https://"):
            raise ValueError(f"Expected https:// weights URL, got {WEIGHTS_URL!r}")
        results.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=results) as tmp:
            archive = Path(tmp) / f"{DATASET}.zip"
            torch.hub.download_url_to_file(WEIGHTS_URL, str(archive))
            _extract_zip_safely(archive, dataset_root, max_bytes=2 * 1024**3)
    return folder


def main() -> None:
    options = recipe_args("totalsegmentator")
    out_dir = options.out
    folder = trained_model_folder()
    network = load_nnunet_network(folder)

    # One sliding-window patch at the plans patch size, after nnU-Net's CT normalization.
    image = ct_tensor(network.input_shape)
    passed = export_and_check(
        network.model,
        {"image": image},
        ["logits"],
        out_dir / "totalsegmentator_3mm",
        source=BuildSource.capture(
            Path(__file__), folder / "fold_0/checkpoint_final.pth", origin=WEIGHTS_URL,
            unverified_checkpoint=True,
            configuration={"plans": (folder / "plans.json").as_posix(),
                           "dataset": (folder / "dataset.json").as_posix()},
        ), tolerance=1e-2,
        coreai_swaps=COREAI_3D,
        coreml_swaps=COREML_3D,
        profile=options.profile, source_device=options.source_device,
        coreml_profile=options.coreml_profile,
    )
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
