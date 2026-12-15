"""Checkpoint source references, separate from installed runners and qualification.

Named entries follow nnunet_mlx.named_models. Liver and AutoPET source records follow
the upstream nnunet_liver and gc_autopet_fpr catalogs at revision
55db0359be8295ca6b88a5031568e669eba0b9dd. These are source references only:
this module neither downloads weights nor asserts that a checkpoint was qualified.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """Source metadata and intended runner; an entry does not qualify its checkpoint."""

    id: str
    label: str
    model_id: str
    source_url: str
    dataset: str
    input_channels: tuple[str, ...]
    integration: Literal["named_adapter", "catalog_only"]
    asset_hint: str


CHECKPOINTS = (
    Checkpoint(
        "pancct-multitalent-v2", "PancCTMultiTalentV2", "nnunet-pancreas",
        "https://zenodo.org/records/17212158", "Dataset999_PancCTPretrain", ("CT (HU)",),
        "named_adapter",
        "Optional local folder: 3d_fullres_bs4 inference-staged plans; "
        "retain background/pancreas/cancer labels. Upstream fold_all needs inference staging.",
    ),
    Checkpoint(
        "brats19-zenodo-11582627", "BraTS19 released BAMF checkpoint", "nnunet-brats2021",
        "https://zenodo.org/records/11582627", "Dataset002_BRATS19",
        ("T1", "T1ce", "T2", "FLAIR"), "named_adapter",
        "Optional local folder: 3d_fullres plans and the released BAMF labels, "
        "plus four co-registered NIfTI inputs.",
    ),
    Checkpoint(
        "mrsegmentator-1.2-base", "MRSegmentator 1.2 base", "mrsegmentator",
        "https://github.com/hhaentze/MRSegmentator/releases/tag/v1.2.0",
        "Dataset050_ukbb_inhouse_nako", ("MR",), "named_adapter",
        "Optional local 1.2 base folder with 3d_fullres_bs8 plans. The named adapter "
        "selects mrsegmentator-1.2-base, source-fp32 and no mirroring. Verify weight terms.",
    ),
    Checkpoint(
        "liver-zenodo-18807203", "CT liver and liver tumor", "nnunet-liver",
        "https://zenodo.org/records/18807203", "Dataset003_Liver", ("CT (HU)",), "named_adapter",
        "Omit weights_path to download the named liver model automatically; "
        "a local model folder can override it. No checkpoint qualification is implied.",
    ),
    Checkpoint(
        "msd-hepaticvessel", "MSD HepaticVessel", "nnunet-hepaticvessel",
        "https://huggingface.co/MIC-DKFZ/nnUNet_msd-hepaticvessel", "Dataset008_HepaticVessel",
        ("Portal venous CT (HU)",), "named_adapter",
        "Automatic fold_all download. Hepatic vessels share one label. Weights use CC BY-SA 4.0.",
    ),
    Checkpoint(
        "veela", "VEELA 2025", "nnunet-veela",
        "https://huggingface.co/MIC-DKFZ/nnUNet_veela", "Dataset164_VEELA2025",
        ("Portal venous CT (HU)",), "named_adapter",
        "Automatic fold_all download. Separate hepatic and portal veins. "
        "Weights use CC BY-NC-SA 4.0.",
    ),
    Checkpoint(
        "atlas2023-liver", "ATLAS 2023 liver and tumor", "nnunet-atlas2023-liver",
        "https://huggingface.co/MIC-DKFZ/nnUNet_atlas2023-liver", "Dataset097_atlas_bourgogne",
        ("Contrast-enhanced T1-weighted liver MRI",), "named_adapter",
        "Automatic fold_all download. Weights use CC BY-NC-SA 4.0.",
    ),
    Checkpoint(
        "autopet-ii-zenodo-8362371", "AutoPET II PET/CT tumor", "nnunet-autopet",
        "https://zenodo.org/records/8362371", "Dataset221_AutoPETII_2023",
        ("CT (HU)", "FDG PET (SUV)"), "named_adapter",
        "Omit weights_path to download the named AutoPET model automatically. Supply "
        "co-registered image_paths as ct and pet. The model selects bs80 plans; "
        "no checkpoint qualification is implied.",
    ),
    Checkpoint(
        "siam-v4-hf", "SIAM v4 head tissue cascade and sub-regions", "siam-v4",
        "https://huggingface.co/RomainValabregue/siam-model-v04",
        "Dataset782_Ano4DS_vAllen_nolesP2", ("Head MRI or CT",), "named_adapter",
        "Omit weights_path to download only the checkpoints required for the selected "
        "resolution, folds, and regions at pinned revision e8f482db; medmlx setup siam-v4 "
        "pre-downloads the 1 mm and 0.5 mm tissue models. Verify upstream weight terms "
        "before redistribution.",
    ),
)
