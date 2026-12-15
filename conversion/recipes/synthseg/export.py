"""Export SynthSeg 1.0 logits; Keras Torch is checked against original TF-Keras."""

import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import nibabel as nib
import numpy as np
import torch

from medmlx_convert import export_and_check, recipe_args
from medmlx_convert.boundary import as_array, as_ints, as_str_dict, as_tensor
from medmlx_convert.evidence import Verdict, compare_output, write_evidence
from medmlx_convert.provenance import BuildSource
from medmlx_convert.rewrites import SeparableMaxPool3d

if TYPE_CHECKING:
    import keras


def _build_export_layers() -> tuple[type["keras.layers.MaxPooling3D"],
                                    type["keras.layers.UpSampling3D"]]:
    """Define and register exportable SynthSeg pooling and upsampling subclasses."""
    os.environ["KERAS_BACKEND"] = "torch"
    os.environ["KERAS_TORCH_DEVICE"] = "cpu"
    import keras

    class ExportPool(keras.layers.MaxPooling3D):
        """The released graph's even-sized, non-overlapping 2x2x2 max pooling."""

        def call(self, inputs: torch.Tensor) -> torch.Tensor:
            """Pool 2x2x2 in channels-last layout through the exportable separable max pool."""
            if (as_ints(self.pool_size) != (2, 2, 2)
                    or as_ints(self.strides) != (2, 2, 2)
                    or self.data_format != "channels_last"
                    or any(size % 2 for size in inputs.shape[1:4])):
                raise ValueError("Unexpected SynthSeg pooling contract")
            pool = SeparableMaxPool3d(torch.nn.MaxPool3d(2))
            return as_tensor(pool(inputs.permute(0, 4, 1, 2, 3))).permute(0, 2, 3, 4, 1)

    class ExportUpsample(keras.layers.UpSampling3D):
        """Avoid Keras repeat-interleave's rank-six intermediate in Core ML."""

        def call(self, inputs: torch.Tensor) -> torch.Tensor:
            """Upsample nearest in channels-last layout without a rank-six intermediate."""
            if self.data_format != "channels_last":
                raise ValueError("Unexpected SynthSeg upsampling layout")
            output = torch.nn.functional.interpolate(
                inputs.permute(0, 4, 1, 2, 3),
                scale_factor=tuple(float(v) for v in as_ints(self.size)), mode="nearest",
            )
            return output.permute(0, 2, 3, 4, 1)

    register = keras.saving.register_keras_serializable(package="medmlx_convert")
    for layer_type in (ExportPool, ExportUpsample):
        register(layer_type)
    return ExportPool, ExportUpsample


class Segmentation(torch.nn.Module):
    """SynthSeg encoder emitting NCDHW logits from its channels-last graph."""

    def __init__(self, encoder: torch.nn.Module) -> None:
        """Keep the loaded Keras encoder in Torch form."""
        super().__init__()
        self.encoder = encoder

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Run the encoder in inference mode and move channels first."""
        return as_tensor(self.encoder(image, training=False)).permute(0, 4, 1, 2, 3)


def main() -> None:
    """Load SynthSeg 1.0, check Keras Torch against TF-Keras, and export both native formats."""
    options = recipe_args("synthseg")
    out_dir = options.out
    os.environ["KERAS_BACKEND"] = "torch"
    os.environ["KERAS_TORCH_DEVICE"] = "cpu"
    import keras

    export_pool, export_upsample = _build_export_layers()

    def clone_layer(layer: keras.layers.Layer) -> keras.layers.Layer:
        """Clone a pooling or upsampling layer into its exportable replacement."""
        if isinstance(layer, keras.layers.MaxPooling3D):
            return export_pool.from_config(layer.get_config())
        if isinstance(layer, keras.layers.UpSampling3D):
            return export_upsample.from_config(layer.get_config())
        return layer

    fixtures = Path(__file__).resolve().parents[2] / "tests/fixtures"
    graph = as_str_dict(json.loads((fixtures / "synthseg-v1-graph.json").read_text()))
    if graph["schema_version"] != 3:
        raise ValueError("Unsupported SynthSeg graph schema")
    encoder = keras.models.model_from_json(json.dumps(graph["model"]))
    weights = Path(torch.hub.get_dir()) / "synthseg_1.0.h5"
    if not weights.is_file():
        weights.parent.mkdir(parents=True, exist_ok=True)
        import tempfile

        with tempfile.TemporaryDirectory(dir=weights.parent) as tmp:
            partial = Path(tmp) / "synthseg_1.0.h5"
            torch.hub.download_url_to_file(
                "https://raw.githubusercontent.com/BBillot/SynthSeg/"
                "2a2aa3bbfccb83f8253a51ca8b329b9938a2646d/models/synthseg_1.0.h5",
                str(partial),
            )
            os.replace(partial, weights)
    encoder.load_weights(weights)
    encoder = keras.models.clone_model(encoder, clone_function=clone_layer)
    model = Segmentation(encoder).eval()
    default_references = Path(__file__).resolve().parents[2] / "build" / "real-reference"
    references = Path(os.environ.get("MEDMLX_CONVERSION_REFERENCES", str(default_references)))
    with np.load(references / "synthseg-v1-tensorflow.npz", allow_pickle=False) as reference:
        image = torch.as_tensor(as_array(reference["image"]))
        with torch.no_grad():
            actual = as_array(model(image).numpy())
        decision = compare_output(
            "keras_torch", "logits", actual,
            as_array(reference["logits"]).transpose(0, 4, 1, 2, 3), 1e-3,
        )
        write_evidence(
            out_dir / "keras_bridge", {"image": as_array(reference["image"])}, [decision],
            reference="TensorFlow 2.20.0 / TF-Keras 2.20.1 CPU FP32 frozen reference",
            compute_policy="Keras Torch CPU with exact pooling and upsampling rewrites",
        )
        print(f"Keras Torch versus TensorFlow logits: {decision.max_abs_diff:.2e}")
        if decision.verdict != Verdict.PASS:
            raise RuntimeError("SynthSeg differs from the original TensorFlow graph")
    default_ct = Path.home() / ".cache" / "medmlx" / "test-data" / "hcc_063_ct.nii.gz"
    ct_path = os.environ.get("MEDMLX_TEST_CT", str(default_ct))
    ct = nib.load(ct_path)
    if not isinstance(ct, nib.Nifti1Image):
        raise ValueError("Expected the HCC-TACE CT in NIfTI format")
    crop = np.asarray(ct.dataobj, dtype=np.float32)[100:164, 220:284, 30:94]
    if crop.shape != (64, 64, 64):
        raise ValueError(f"Unexpected CT crop shape {crop.shape}")
    input_data = np.clip((crop + np.float32(175)) / np.float32(425), 0, 1)[None, ..., None]
    image = torch.as_tensor(input_data)
    passed = export_and_check(
        model, {"image": image}, ["logits"], out_dir / "synthseg_v1", tolerance=1e-3,
        source=BuildSource.capture(
            Path(__file__), weights,
            origin="BBillot/SynthSeg@2a2aa3bbfccb83f8253a51ca8b329b9938a2646d",
            unverified_checkpoint=True,
            configuration={"graph": "tests/fixtures/synthseg-v1-graph.json",
                           "tensorflow_reference": "synthseg-v1-tensorflow.npz"},
        ),
        profile=options.profile, source_device=options.source_device,
        coreml_profile=options.coreml_profile,
    )
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
