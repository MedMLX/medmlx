"""Export MONAI UNesT (renal structures) to Core AI and Core ML, then check both."""

import sys
from importlib import import_module
from pathlib import Path
from typing import Protocol, cast

import torch

from medmlx_convert import export_and_check, load_bundle_network, recipe_args
from medmlx_convert.boundary import as_int, as_module, as_tensor
from medmlx_convert.check import check_source_outputs
from medmlx_convert.image_inputs import ct_tensor
from medmlx_convert.provenance import BuildSource
from medmlx_convert.rewrites import COREAI_3D, COREML_3D, ModuleSwap


class _WeightedModule(Protocol):
    """Linear projection exposing its weight tensor."""

    weight: torch.Tensor

    def __call__(self, x: torch.Tensor) -> torch.Tensor: ...


class _BundleAttention(Protocol):
    """Expected attributes of the bundle's ``Attention`` module."""

    num_heads: int
    scale: float
    qkv: _WeightedModule
    proj: torch.nn.Module


class LowRankBlockAttention(torch.nn.Module):
    """NesT block attention with tensors of rank 4 or less; Core ML caps tensor rank at 5.

    Same math as the bundle's Attention, including its output channel order, which puts
    the head index last (channel = head_dim_index * heads + head).
    """

    def __init__(self, attention: torch.nn.Module) -> None:
        """Keep the source head count, scale and the QKV and output projections."""
        super().__init__()
        source = cast(_BundleAttention, attention)
        heads = as_int(source.num_heads, "num_heads")
        scale = source.scale
        if not isinstance(scale, float):
            raise TypeError("expected the bundle's Attention with int num_heads, float scale")
        self.heads, self.scale = heads, scale
        self.qkv = as_module(source.qkv, "qkv")
        self.proj = as_module(source.proj, "proj")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run block attention in rank-4 tensors and restore block and channel order."""
        b, t, n, c = x.shape
        qkv = as_tensor(self.qkv(x), "qkv").reshape(b * t, n, 3 * c).chunk(3, dim=-1)
        q, k, v = (
            part.reshape(b * t, n, self.heads, c // self.heads).permute(0, 2, 1, 3) for part in qkv
        )
        weights = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        out = (weights @ v).permute(0, 2, 3, 1).reshape(b, t, n, c)
        return as_tensor(self.proj(out), "proj")


options = recipe_args("unest")
out_dir = options.out
bundle = load_bundle_network(
    "MONAI/renalStructures_UNEST_segmentation", "f15df38db78f38865c8d49cbc4631f7a7286ef3b"
)
model = bundle.model
source = BuildSource.capture(Path(__file__), bundle.checkpoint,
                             origin=bundle.origin, configuration=bundle.configuration)
# Importable once the bundle's scripts directory is on the path.
raw_attention = getattr(import_module("scripts.networks.nest_transformer_3D"), "Attention", None)
if not isinstance(raw_attention, type) or not issubclass(raw_attention, torch.nn.Module):
    raise TypeError("scripts.networks.nest_transformer_3D.Attention is not a torch.nn.Module class")
Attention: type[torch.nn.Module] = raw_attention

# Exercise the layout rewrite independently with every source attention's learned weights.
attention_inputs: dict[str, torch.Tensor] = {}
source_outputs: list[torch.Tensor] = []
rewritten_outputs: list[torch.Tensor] = []
with torch.no_grad():
    for attention in model.modules():
        if type(attention) is not Attention:
            continue
        name = f"attention_{len(attention_inputs)}"
        channels = as_tensor(cast(_BundleAttention, attention).qkv.weight, "qkv.weight").shape[1]
        features = torch.randn((1, 3, 5, channels), generator=torch.Generator().manual_seed(0))
        attention_inputs[name] = features
        source_outputs.append(as_tensor(attention(features)))
        rewritten_outputs.append(LowRankBlockAttention(attention).eval()(features))
if not attention_inputs:
    raise ValueError("The pinned UNesT model contains no source Attention modules")
check_source_outputs(
    out_dir / "unest_attention_source", attention_inputs, tuple(rewritten_outputs),
    tuple(source_outputs), list(attention_inputs), dict.fromkeys(attention_inputs, 1e-4),
    "source_low_rank_attention",
)

# One 96^3 sliding-window patch after the bundle's intensity scaling to [0, 1].
image = ct_tensor((1, 1, 96, 96, 96), hu_window=(0, 300))
passed = export_and_check(
    model,
    {"image": image},
    ["logits"],
    out_dir / "unest_renal",
    source=source, tolerance=1e-2,
    coreai_swaps=COREAI_3D,
    coreml_swaps=[*COREML_3D, ModuleSwap(Attention, LowRankBlockAttention)],
    profile=options.profile, source_device=options.source_device,
    coreml_profile=options.coreml_profile,
)
sys.exit(0 if passed else 1)
