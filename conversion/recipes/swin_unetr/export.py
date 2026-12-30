"""Export MONAI SwinUNETR (BTCV) to Core AI and Core ML, then check both against PyTorch."""

import sys
from pathlib import Path

from medmlx_convert import export_and_check, load_bundle_network, recipe_args
from medmlx_convert.image_inputs import ct_tensor
from medmlx_convert.provenance import BuildSource
from medmlx_convert.rewrites import COREAI_3D, COREML_3D
from medmlx_convert.swin_merging import LegacyPatchMerging

options = recipe_args("swin_unetr")
out_dir = options.out
# MONAI 1.5 dropped `img_size`, which only validated input sizes, and changed the default patch
# merging. The weights predate that change, so the network keeps the earlier merging.
bundle = load_bundle_network(
    "MONAI/swin_unetr_btcv_segmentation",
    "e3e994c2b1438f84f431162a6b319f2819500c65",
    drop_args=("img_size",),
    set_args={"downsample": LegacyPatchMerging},
)
model = bundle.model
source = BuildSource.capture(Path(__file__), bundle.checkpoint,
                             origin=bundle.origin, configuration=bundle.configuration)
# One 96^3 sliding-window patch after the bundle's intensity scaling to [0, 1].
image = ct_tensor((1, 1, 96, 96, 96), hu_window=(-175, 250))
passed = export_and_check(
    model,
    {"image": image},
    ["logits"],
    out_dir / "swin_unetr_btcv",
    source=source, tolerance=1e-2,
    coreai_swaps=COREAI_3D,
    coreml_swaps=COREML_3D,
    profile=options.profile, source_device=options.source_device,
    coreml_profile=options.coreml_profile,
)
sys.exit(0 if passed else 1)
