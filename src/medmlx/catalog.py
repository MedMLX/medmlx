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
        "aortaseg2024", "AortaSeg24 aortic zones and branches", "nnunet-aortaseg2024",
        "https://huggingface.co/MIC-DKFZ/nnUNet_aortaseg2024", "Dataset021_CTAAorta",
        ("CT angiography (HU)",), "named_adapter",
        "Automatic fold_all download. 23 SVS/STS aortic zones and branch arteries; "
        "no mirroring. Weights use CC BY-NC 4.0.",
    ),
    Checkpoint(
        "panorama", "PANORAMA pancreatic cancer, ducts and vessels", "nnunet-panorama",
        "https://huggingface.co/MIC-DKFZ/nnUNet_panorama", "Dataset147_PANORAMA",
        ("Contrast-enhanced abdominal CT (HU)",), "named_adapter",
        "Automatic fold_all download. PDAC, veins, arteries, pancreas parenchyma, "
        "pancreatic duct and common bile duct. Weights use CC BY-NC-SA 4.0.",
    ),
    Checkpoint(
        "kits2023", "KiTS23 kidney, tumor and cyst", "nnunet-kits2023",
        "https://huggingface.co/MIC-DKFZ/nnUNet_kits2023", "Dataset220_KiTS2023",
        ("Contrast-enhanced abdominal CT (HU)",), "named_adapter",
        "Automatic fold_all download. Region-based model separating kidney (1), "
        "tumor (2) and cyst (3). Weights use CC BY-NC-SA 4.0.",
    ),
    Checkpoint(
        "kipa2022", "KiPA22 renal vessels, kidney and tumor", "nnunet-kipa2022",
        "https://huggingface.co/MIC-DKFZ/nnUNet_kipa2022", "Dataset104_kipa22",
        ("Renal CT angiography (HU)",), "named_adapter",
        "Automatic fold_all download. Single-phase CTA renal vein, kidney, renal artery "
        "and tumor. Weights use CC BY-NC 4.0.",
    ),
    Checkpoint(
        "topcow2024", "TopCoW24 Circle of Willis vessels", "nnunet-topcow2024",
        "https://huggingface.co/MIC-DKFZ/nnUNet_topcow2024", "Dataset244_TopCoW24",
        ("Brain CTA or MRA",), "named_adapter",
        "Automatic fold_all download. 13 Circle of Willis vessel labels. "
        "Weights use CC BY-NC 4.0.",
    ),
    Checkpoint(
        "parse2022", "PARSE22 pulmonary arteries", "nnunet-parse2022",
        "https://huggingface.co/MIC-DKFZ/nnUNet_parse2022", "Dataset110_Parse22",
        ("CT pulmonary angiography (HU)",), "named_adapter",
        "Automatic fold_all download. Pulmonary arterial tree. Weights use CC BY-NC 4.0.",
    ),
    Checkpoint(
        "spider", "SPIDER lumbar spine MRI", "nnunet-spider",
        "https://huggingface.co/MIC-DKFZ/nnUNet_spider", "Dataset116_spider",
        ("Sagittal lumbar spine MRI",), "named_adapter",
        "Automatic fold_all download. Lumbar vertebrae, spinal canal and intervertebral "
        "discs. Weights use CC BY 4.0.",
    ),
    Checkpoint(
        "mnms", "M&Ms cardiac cine MRI", "nnunet-mnms",
        "https://huggingface.co/MIC-DKFZ/nnUNet_mnms", "Dataset101_MnMs1_SA",
        ("Short-axis cine cardiac MRI",), "named_adapter",
        "Automatic fold_all download. Left ventricle cavity, myocardium and right "
        "ventricle. Weights use CC BY-NC 4.0 (research use only).",
    ),
    Checkpoint(
        "imagecas", "ImageCAS coronary arteries", "nnunet-imagecas",
        "https://huggingface.co/MIC-DKFZ/nnUNet_imagecas", "Dataset175_ImageCAS",
        ("Coronary CT angiography (HU)",), "named_adapter",
        "Automatic fold_all download. Coronary arterial tree. Weights use CC BY-NC 4.0.",
    ),
    Checkpoint(
        "isles2022", "ISLES 2022 ischemic stroke MRI", "nnunet-isles2022",
        "https://huggingface.co/MIC-DKFZ/nnUNet_isles2022", "Dataset059_ISLES2022",
        ("ADC", "DWI"), "named_adapter",
        "Automatic fold_all download. Co-registered ADC and DWI brain MRI. "
        "Weights use CC BY 4.0.",
    ),
    Checkpoint(
        "mama-mia", "MAMA-MIA breast DCE-MRI tumor", "nnunet-mama-mia",
        "https://huggingface.co/MIC-DKFZ/nnUNet_mama-mia", "Dataset094_MAMA_MIA",
        ("Pre-contrast T1", "Post-contrast T1 phase 1", "Post-contrast T1 phase 2"),
        "named_adapter",
        "Automatic fold_all download. Three co-registered breast DCE-MRI phases. "
        "Weights use CC BY-NC 4.0.",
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
