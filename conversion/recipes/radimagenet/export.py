"""Export the released Keras ResNet50 through Keras's maintained Torch backend."""

import os
import sys
from pathlib import Path

import gdown
import numpy as np
import torch

from medmlx_convert import export_and_check, recipe_args
from medmlx_convert.boundary import as_array, as_tensor
from medmlx_convert.evidence import OutputComparison, Verdict, compare_output, write_evidence
from medmlx_convert.provenance import BuildSource
from medmlx_convert.radimagenet_weights import (
    ARCHIVE_SHA256,
    DRIVE_ID,
    MEMBER,
    MODEL_SHA256,
    VerifiedWriter,
    release_checkpoint,
)


def download_release(writer: VerifiedWriter) -> None:
    """Stream the authors' public Google Drive release without account credentials."""
    gdown.download(id=DRIVE_ID, output=writer, use_cookies=False)


class Features(torch.nn.Module):
    """ResNet50 encoder exposing pooled and unpooled feature maps."""

    def __init__(self, encoder: torch.nn.Module) -> None:
        """Keep the loaded Keras encoder in Torch form."""
        super().__init__()
        self.encoder = encoder

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the spatial-mean feature vector and the unpooled spatial map."""
        spatial = as_tensor(self.encoder(image, training=False))
        return spatial.mean((1, 2)), spatial


def main() -> None:
    """Load RadImageNet on Keras Torch, check against TensorFlow, and export both native formats."""
    options = recipe_args("radimagenet")
    out_dir = options.out
    os.environ["KERAS_BACKEND"] = "torch"
    os.environ["KERAS_TORCH_DEVICE"] = "cpu"
    import keras

    with release_checkpoint(Path(torch.hub.get_dir()) / "radimagenet", download_release) as weights:
        encoder = keras.models.load_model(weights, compile=False)
    model = Features(encoder)
    default_references = Path(__file__).resolve().parents[2] / "build" / "real-reference"
    fixture = Path(os.environ.get("MEDMLX_CONVERSION_REFERENCES", str(default_references))) / (
        "radimagenet-tensorflow.npz"
    )
    names = ["features", "spatial_features"]
    comparisons: list[OutputComparison] = []
    with np.load(fixture, allow_pickle=False) as reference:
        image = torch.as_tensor(as_array(reference["image"]))
        with torch.no_grad():
            outputs = model(image)
        for name, output in zip(names, outputs, strict=True):
            decision = compare_output(
                "keras_torch", name, as_array(output.numpy()),
                as_array(reference[name]), 1e-3,
            )
            comparisons.append(decision)
            print(f"Keras Torch versus TensorFlow {name}: {decision.max_abs_diff:.2e}")
        write_evidence(out_dir / "keras_bridge", {"image": as_array(reference["image"])},
                       comparisons,
                       reference="TensorFlow 2.20.0 / Keras 3.15.0 CPU FP32 frozen reference",
                       compute_policy="Keras Torch CPU")
    if any(result.verdict != Verdict.PASS for result in comparisons):
        raise RuntimeError("Keras Torch backend differs from the independent TensorFlow reference")
    passed = export_and_check(
        model, {"image": image}, names, out_dir / "radimagenet_resnet50", tolerance=1e-3,
        source=BuildSource.capture(
            Path(__file__), MEMBER, origin=f"https://drive.google.com/file/d/{DRIVE_ID}",
            configuration={"tensorflow_reference": "radimagenet-tensorflow.npz",
                           "archive_sha256": ARCHIVE_SHA256, "checkpoint_sha256": MODEL_SHA256},
        ),
        profile=options.profile, source_device=options.source_device,
        coreml_profile=options.coreml_profile,
    )
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
