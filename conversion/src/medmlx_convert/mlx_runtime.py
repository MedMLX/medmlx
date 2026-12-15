"""Matched FP32 MLX adapters for the existing export fixtures and source inputs.

Models execute in their owning packages. Native safetensors weights are supplied
explicitly for converted-only ports and checked against the independent source
outputs. Each call includes host transfer, layout adaptation and materialization.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from importlib import import_module
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
from medmlx_core.typing import ArrayTree, MlxRuntime

from medmlx_convert.boundary import Array, as_ints, as_str, as_str_dict
from medmlx_convert.guidance import BuildProfile
from medmlx_convert.provenance import SourceRevision
from medmlx_convert.runtime_benchmark import Call, Timing, Workload

if TYPE_CHECKING:
    import mlx.core as mx


class _FlexibleWeightsModule(Protocol):
    def load_model(self, weights_path: Path) -> Callable[[mx.array], mx.array]: ...


class _SegResNetBundle(Protocol):
    spec: object


class _SegResNetMedmlxModule(Protocol):
    BUNDLES: Mapping[str, _SegResNetBundle]


class _SegResNetWeightsModule(Protocol):
    def load_model(
        self, weights_path: Path, *, spec: object,
    ) -> Callable[[mx.array], mx.array]: ...


class _NnUNetModel(Protocol):
    def load_weights(self, file_or_weights: str, *, strict: bool = True) -> object: ...
    def eval(self) -> object: ...
    def parameters(self) -> ArrayTree: ...
    def __call__(self, x: mx.array) -> mx.array: ...


class _NnUNetFactoryModule(Protocol):
    def build_model_from_plans(
        self,
        plans: Mapping[str, object],
        *,
        configuration: str,
        input_channels: int,
        output_channels: int,
    ) -> _NnUNetModel: ...


class _NnUNetRuntimeModule(Protocol):
    def default_inference_compilation(self, model: object) -> bool: ...
    def compile_inference_model(
        self, model: Callable[[mx.array], mx.array],
    ) -> Callable[[mx.array], mx.array]: ...


class _SynthSegUNet(Protocol):
    def load_weights(self, file_or_weights: str, *, strict: bool = True) -> object: ...
    def eval(self) -> object: ...
    def parameters(self) -> ArrayTree: ...
    def logits(self, x: mx.array) -> mx.array: ...


class _SynthSegModule(Protocol):
    def UNet(self, channels: int, labels: int, prefix: str) -> _SynthSegUNet: ...


class _VistaAutomaticModel(Protocol):
    def __call__(
        self, image: mx.array, class_ids: Sequence[int] | None = None,
    ) -> mx.array: ...


class _VistaNetworkModule(Protocol):
    def required_shapes(self) -> dict[str, tuple[int, ...]]: ...
    def AutomaticModel(
        self,
        weights: Mapping[str, mx.array],
        class_ids: Sequence[int],
        *,
        mx: MlxRuntime,
    ) -> _VistaAutomaticModel: ...


class _VistaMedmlxModule(Protocol):
    def load_weights(
        self,
        mx: MlxRuntime,
        path: Path,
        shapes: dict[str, tuple[int, ...]],
    ) -> dict[str, mx.array]: ...


class Model(StrEnum):
    """Native MLX port selected by its export fixture name."""

    FLEXIBLE = "flexible_unet_endoscopic"
    RENAL = "renalStructures_CECT_segmentation"
    LIVER = "nnunet_liver"
    SYNTHSEG = "synthseg_v1"
    VISTA = "vista3d_auto"


_PORTS = {
    Model.FLEXIBLE: "flexible-unet-mlx", Model.RENAL: "segresnet-mlx",
    Model.LIVER: "nnunet-mlx",
    Model.SYNTHSEG: "synthseg-mlx", Model.VISTA: "mlx-segment-ct",
}


def _source_revisions(root: Path, model: Model) -> tuple[SourceRevision, ...]:
    """Record explicit checkout revisions before importing their model code."""
    if root.is_absolute():
        raise ValueError("Use a repository-relative MLX checkout root")
    sources: list[SourceRevision] = []
    for repo in ("medmlx/packages/core", _PORTS[model]):
        directory = root / repo
        if not (directory / "src").is_dir():
            raise FileNotFoundError(f"Missing MLX source checkout: {directory}")
        sources.append(SourceRevision.capture(directory))
        sys.path.insert(0, str((directory / "src").resolve()))
    return tuple(sources)


def _checkpoint(workload: Workload) -> tuple[Path, str]:
    """Read the checkpoint path and release recorded by the native source loader."""
    raw = as_str_dict(json.loads(workload.stem.with_suffix(".verification.json").read_text()))
    source = as_str_dict(raw["source"])
    return Path(as_str(source["checkpoint"])), as_str(source["origin"])


def _bundle(
    model: Model, origin: str, mx: MlxRuntime, weights_path: Path,
) -> tuple[object, Callable[[dict[str, Array]], mx.array]]:
    repo, _ = origin.rsplit("@", 1)
    if model == Model.FLEXIBLE:
        flexible_weights = cast(
            _FlexibleWeightsModule, import_module("flexible_unet_mlx.weights"),
        )
        native = flexible_weights.load_model(weights_path)
    else:
        segresnet_medmlx = cast(
            _SegResNetMedmlxModule, import_module("segresnet_mlx.medmlx"),
        )
        segresnet_weights = cast(
            _SegResNetWeightsModule, import_module("segresnet_mlx.weights"),
        )
        spec = segresnet_medmlx.BUNDLES[repo.split("/")[-1]].spec
        native = segresnet_weights.load_model(weights_path, spec=spec)

    def infer(arrays: dict[str, Array]) -> mx.array:
        return native(mx.array(arrays["image"]))

    return native, infer


def _liver(
    checkpoint: Path, mx: MlxRuntime, weights_path: Path,
) -> tuple[object, Callable[[dict[str, Array]], mx.array]]:
    from medmlx_convert.nnunet import load_nnunet_network

    factory = cast(_NnUNetFactoryModule, import_module("nnunet_mlx.model.factory"))
    runtime = cast(_NnUNetRuntimeModule, import_module("nnunet_mlx.runtime"))
    root = checkpoint.parent.parent
    source = load_nnunet_network(root)
    plans = as_str_dict(json.loads((root / "plans.json").read_text()))
    dataset = as_str_dict(json.loads((root / "dataset.json").read_text()))
    network = factory.build_model_from_plans(
        plans, configuration=source.configuration,
        input_channels=len(as_str_dict(dataset["channel_names"])),
        output_channels=len(as_str_dict(dataset["labels"])),
    )
    network.load_weights(str(weights_path), strict=True)
    network.eval()
    mx.eval(network.parameters())
    compilation = runtime.default_inference_compilation(network)
    # Match ModelFolderPredictor's qualified native-arithmetic default.
    native: Callable[[mx.array], mx.array] = (
        runtime.compile_inference_model(network) if compilation else network
    )

    def infer(arrays: dict[str, Array]) -> mx.array:
        value = mx.transpose(mx.array(arrays["image"]), (0, 2, 3, 4, 1))
        return mx.transpose(native(value), (0, 4, 1, 2, 3))

    return native, infer


def _synthseg(
    workload: Workload, checkpoint: Path, mx: MlxRuntime,
) -> tuple[object, Callable[[dict[str, Array]], mx.array]]:
    synthseg = cast(_SynthSegModule, import_module("synthseg_mlx.mlx_model"))
    native = synthseg.UNet(1, workload.references["logits"].shape[1], "unet")
    native.load_weights(str(checkpoint), strict=True)
    native.eval()
    mx.eval(native.parameters())

    def infer(arrays: dict[str, Array]) -> mx.array:
        logits = native.logits(mx.array(arrays["image"]))
        return mx.transpose(logits, (0, 4, 1, 2, 3))

    return native, infer


def _vista(
    workload: Workload, checkpoint: Path, mx: MlxRuntime,
) -> tuple[object, Callable[[dict[str, Array]], mx.array]]:
    network = cast(_VistaNetworkModule, import_module("mlx_segment_ct.mlx_network"))
    medmlx_mod = cast(_VistaMedmlxModule, import_module("mlx_segment_ct.medmlx"))
    shapes = network.required_shapes()
    weights = medmlx_mod.load_weights(mx, checkpoint, shapes)
    classes = as_ints(workload.arrays["class_vector"].reshape(-1).tolist())
    native = network.AutomaticModel(weights, classes, mx=mx)
    mx.eval(weights)

    def infer(arrays: dict[str, Array]) -> mx.array:
        # Supplying IDs includes the learned prompt path on every invocation.
        classes = as_ints(arrays["class_vector"].reshape(-1).tolist())
        return native(mx.array(arrays["image"]), classes)

    return native, infer


@dataclass(frozen=True)
class MLXSession:
    """A loaded native port, its workload, and the captured source revisions."""

    model: object
    workload: Workload
    invoke: Callable[[dict[str, Array]], mx.array]
    mx: MlxRuntime
    implementation: tuple[SourceRevision, ...]

    async def infer(self) -> Call:
        """Measure host input to evaluated, synchronized, completed host output."""
        self.mx.synchronize()
        started = perf_counter()
        output = self.invoke(self.workload.arrays)
        self.mx.eval(output)
        executed = perf_counter()
        host = cast(Array, np.asarray(output))
        self.mx.synchronize()
        finished = perf_counter()
        return Call(Timing(0, executed - started, finished - executed, finished - started),
                    {"logits": host})


def load_mlx(workload: Workload, root: Path, weights_path: Path | None = None) -> MLXSession:
    """Load the port with explicit native weights and the independent CPU FP32 oracle."""
    if workload.build_profile != BuildProfile.FP32:
        raise ValueError("These MLX ports are FP32; an FP16 comparison is not precision-matched")
    model = Model(workload.stem.name)
    if weights_path is None or weights_path.suffix != ".safetensors":
        raise ValueError(f"{model.value} requires a native --mlx-weights safetensors file")
    if not weights_path.is_file():
        raise FileNotFoundError(weights_path)
    sources = _source_revisions(root, model)
    import mlx.core as mx_module

    mx = cast(MlxRuntime, mx_module)
    if not mx.metal.is_available():
        raise RuntimeError("MLX Metal is required; no CPU fallback")
    mx.set_default_device(mx.gpu)
    checkpoint, origin = _checkpoint(workload)
    # Record the active adapter revision separately from the earlier export.
    sources = (*sources, SourceRevision.capture(Path(__file__).resolve().parents[2]))
    if model in (Model.FLEXIBLE, Model.RENAL):
        native, invoke = _bundle(model, origin, mx, weights_path)
    elif model == Model.LIVER:
        native, invoke = _liver(checkpoint, mx, weights_path)
    elif model == Model.SYNTHSEG:
        native, invoke = _synthseg(workload, weights_path, mx)
    else:
        native, invoke = _vista(workload, weights_path, mx)
    mx.synchronize()
    return MLXSession(native, workload, invoke, mx, sources)
