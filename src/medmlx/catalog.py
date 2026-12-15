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
        "lidc-idri", "LIDC-IDRI lung nodules", "nnunet-lidc-idri",
        "https://huggingface.co/MIC-DKFZ/nnUNet_lidc-idri", "Dataset237_LIDC",
        ("Chest CT (HU)",), "named_adapter",
        "Automatic fold_all download. Lung nodules (>= 3 mm). Weights use CC BY 3.0.",
    ),
    Checkpoint(
        "msd-lung", "MSD Lung NSCLC tumor", "nnunet-msd-lung",
        "https://huggingface.co/MIC-DKFZ/nnUNet_msd-lung", "Dataset006_Lung",
        ("Chest CT (HU)",), "named_adapter",
        "Automatic fold_all download. Non-small cell lung cancer tumor. "
        "Weights use CC BY-SA 4.0.",
    ),
    Checkpoint(
        "atm2022", "ATM22 airway tree", "nnunet-atm2022",
        "https://huggingface.co/MIC-DKFZ/nnUNet_atm2022", "Dataset095_ATM2022",
        ("Chest CT (HU)",), "named_adapter",
        "Automatic fold_all download. Pulmonary airway tree. Weights use CC BY-NC 4.0.",
    ),
    Checkpoint(
        "aeropath", "AeroPath lungs and airways", "nnunet-aeropath",
        "https://huggingface.co/MIC-DKFZ/nnUNet_aeropath", "Dataset026_AeroPath",
        ("Chest CT (HU)",), "named_adapter",
        "Automatic fold_all download. Lungs and airways on chest CT. Weights use CC BY 4.0.",
    ),
    Checkpoint(
        "ribfrac", "RibFrac rib fractures", "nnunet-ribfrac",
        "https://huggingface.co/MIC-DKFZ/nnUNet_ribfrac", "Dataset015_RibFrac",
        ("Chest CT (HU)",), "named_adapter",
        "Automatic fold_all download. Rib fracture segmentation. Weights use CC BY-NC 4.0.",
    ),
    Checkpoint(
        "cirrmri600", "CirrMRI600+ cirrhotic liver MRI", "nnunet-cirrmri600",
        "https://huggingface.co/MIC-DKFZ/nnUNet_cirrmri600", "Dataset197_LiverCirrMRI",
        ("T1 or T2 abdominal MRI",), "named_adapter",
        "Automatic fold_all download. Liver segmentation including cirrhosis on T1 or T2 MRI. "
        "Weights use CC BY 4.0.",
    ),
    Checkpoint(
        "lld-mmri", "LLD-MMRI focal liver lesions", "nnunet-lld-mmri",
        "https://huggingface.co/MIC-DKFZ/nnUNet_lld-mmri", "Dataset167_LLD_MMRI",
        ("Abdominal liver MRI",), "named_adapter",
        "Automatic fold_all download. Focal liver lesion segmentation on single-phase MRI. "
        "Weights use CC BY-NC 4.0.",
    ),
    Checkpoint(
        "trials2025-task3", "TriALS 2025 multi-phase CT liver lesions",
        "nnunet-trials2025-task3",
        "https://huggingface.co/MIC-DKFZ/nnUNet_trials2025-task3",
        "Dataset372_TriALS_Task3_all_phases", ("Abdominal CT (HU)",), "named_adapter",
        "Automatic fold_all download. Liver and liver lesion segmentation across CT phases. "
        "Weights use CC BY-NC 4.0.",
    ),
    Checkpoint(
        "mre-bowel", "MRE Bowel GI tract MRI", "nnunet-mre-bowel",
        "https://huggingface.co/MIC-DKFZ/nnUNet_mre-bowel", "Dataset146_MRE_Bowel",
        ("MR enterography",), "named_adapter",
        "Automatic fold_all download. 10 gastrointestinal tract structures on MR enterography. "
        "Weights use CC BY 4.0.",
    ),
    Checkpoint(
        "msd-colon", "MSD Colon primary tumor", "nnunet-msd-colon",
        "https://huggingface.co/MIC-DKFZ/nnUNet_msd-colon", "Dataset010_Colon",
        ("Abdominal CT (HU)",), "named_adapter",
        "Automatic fold_all download. Primary colon cancer segmentation. "
        "Weights use CC BY-SA 4.0.",
    ),
    Checkpoint(
        "nci-isbi2013", "NCI-ISBI 2013 prostate zones T2 MRI", "nnunet-nci-isbi2013",
        "https://huggingface.co/MIC-DKFZ/nnUNet_nci-isbi2013", "Dataset083_NCI-ISBI_prostate",
        ("T2-weighted prostate MRI",), "named_adapter",
        "Automatic fold_all download. Peripheral zone and central gland on T2 MRI. "
        "Weights use CC BY 3.0.",
    ),
    Checkpoint(
        "msd-prostate", "MSD Prostate zones T2+ADC MRI", "nnunet-msd-prostate",
        "https://huggingface.co/MIC-DKFZ/nnUNet_msd-prostate", "Dataset005_Prostate",
        ("T2", "ADC"), "named_adapter",
        "Automatic fold_all download. Peripheral and transition zones on co-registered T2 "
        "and ADC MRI. Weights use CC BY-SA 4.0.",
    ),
    Checkpoint(
        "fedbca", "FedBCa bladder tumor MRI", "nnunet-fedbca",
        "https://huggingface.co/MIC-DKFZ/nnUNet_fedbca",
        "Dataset277_BladderCancerMRI_semantic", ("Pelvic MRI",), "named_adapter",
        "Automatic fold_all download. Bladder tumor segmentation on MRI. Weights use CC BY 4.0.",
    ),
    Checkpoint(
        "cc-tumor-heterogeneity", "Cervical cancer MRI", "nnunet-cc-tumor-heterogeneity",
        "https://huggingface.co/MIC-DKFZ/nnUNet_cc-tumor-heterogeneity",
        "Dataset098_cc_tumor_heterogeneity", ("Pelvic MRI",), "named_adapter",
        "Automatic fold_all download. Cervix and cervical tumor on MRI. Weights use CC BY 4.0.",
    ),
    Checkpoint(
        "adrenal-acc-ki67", "Adrenal ACC-Ki67 carcinoma CT", "nnunet-adrenal-acc-ki67",
        "https://huggingface.co/MIC-DKFZ/nnUNet_adrenal-acc-ki67",
        "Dataset138_Adrenal-ACC-Ki67-Seg", ("Abdominal CT (HU)",), "named_adapter",
        "Automatic fold_all download. Adrenocortical carcinoma on CT. Weights use CC BY 4.0.",
    ),
    Checkpoint(
        "brain-mets-lung-mri", "Brain metastases lung MRI", "nnunet-brain-mets-lung-mri",
        "https://huggingface.co/MIC-DKFZ/nnUNet_brain-mets-lung-mri",
        "Dataset326_Brain-Mets-Lung-MRI-Path-Segs", ("T1CE", "FLAIR"), "named_adapter",
        "Automatic fold_all download. Brain metastasis whole tumor and core on co-registered "
        "T1ce and FLAIR MRI. Weights use CC BY 4.0.",
    ),
    Checkpoint(
        "brats2024-men-rt", "BraTS 2024 meningioma radiotherapy MRI",
        "nnunet-brats2024-men-rt",
        "https://huggingface.co/MIC-DKFZ/nnUNet_brats2024-men-rt",
        "Dataset086_BraTS2024_Task03_Meningioma", ("T1ce brain MRI",), "named_adapter",
        "Automatic fold_all download. Meningioma gross tumor volume on T1ce MRI. "
        "Weights use CC BY-NC 4.0.",
    ),
    Checkpoint(
        "brats2024-gli", "BraTS 2024 post-treatment glioma MRI", "nnunet-brats2024-gli",
        "https://huggingface.co/MIC-DKFZ/nnUNet_brats2024-gli",
        "Dataset226_BraTS2024-BraTS-GLI", ("T1", "T1C", "T2W", "T2F"), "named_adapter",
        "Automatic fold_all download. Post-treatment glioma NETC, SNFH, ET and resection "
        "cavity on four co-registered MRI sequences. Weights use CC BY-NC 4.0.",
    ),
    Checkpoint(
        "brats2024-met", "BraTS 2024 brain metastases MRI", "nnunet-brats2024-met",
        "https://huggingface.co/MIC-DKFZ/nnUNet_brats2024-met",
        "Dataset087_BraTS2024_Task04_BrainMetastases",
        ("T1", "T1ce", "T2", "FLAIR"), "named_adapter",
        "Automatic fold_all download. Brain metastasis subregions on four co-registered MRI "
        "sequences. Weights use CC BY-NC 4.0 (research/educational only; cite UCSF-BMSR).",
    ),
    Checkpoint(
        "wmh2017", "WMH 2017 white matter hyperintensities MRI", "nnunet-wmh2017",
        "https://huggingface.co/MIC-DKFZ/nnUNet_wmh2017", "Dataset080_WMHSegChallenge",
        ("T1", "FLAIR"), "named_adapter",
        "Automatic fold_all download. White matter hyperintensities on co-registered T1 and "
        "FLAIR brain MRI. Weights use CC BY-NC 4.0.",
    ),
    Checkpoint(
        "crossmoda2022-cet1", "crossMoDA 2022 vestibular schwannoma MRI",
        "nnunet-crossmoda2022-cet1",
        "https://huggingface.co/MIC-DKFZ/nnUNet_crossmoda2022-cet1",
        "Dataset206_crossmoda22_sourceseq", ("Contrast-enhanced T1 MRI",), "named_adapter",
        "Automatic fold_all download. Vestibular schwannoma and cochlea on ceT1 MRI. "
        "Weights use CC BY-NC-SA 4.0.",
    ),
    Checkpoint(
        "tom500", "TOM500 orbital MRI", "nnunet-tom500",
        "https://huggingface.co/MIC-DKFZ/nnUNet_tom500", "Dataset152_TOM500",
        ("T2-weighted orbital MRI",), "named_adapter",
        "Automatic fold_all download. Nine orbital structures on T2w MRI. Weights use CC0 1.0.",
    ),
    Checkpoint(
        "toothfairy2", "ToothFairy2 dental CBCT", "nnunet-toothfairy2",
        "https://huggingface.co/MIC-DKFZ/nnUNet_toothfairy2", "Dataset119_ToothFairy2_All",
        ("Dental cone-beam CT (HU)",), "named_adapter",
        "Automatic fold_all download. 42 dental and maxillofacial structures on CBCT. "
        "Weights use CC BY-SA 4.0.",
    ),
    Checkpoint(
        "pddca", "PDDCA head and neck OARs CT", "nnunet-pddca",
        "https://huggingface.co/MIC-DKFZ/nnUNet_pddca", "Dataset111_PDDCA",
        ("Head and neck CT (HU)",), "named_adapter",
        "Automatic fold_all download. Nine head and neck radiotherapy organs at risk on CT. "
        "Weights use CC BY-NC 4.0.",
    ),
    Checkpoint(
        "emidec", "EMIDEC myocardial infarction LGE MRI", "nnunet-emidec",
        "https://huggingface.co/MIC-DKFZ/nnUNet_emidec", "Dataset102_emidec",
        ("Late gadolinium enhancement cardiac MRI",), "named_adapter",
        "Automatic fold_all download. Region-based cavity (1), myocardium (2), myocardial "
        "infarction (3) and no-reflow (4). Weights use CC BY-NC-SA 4.0.",
    ),
    Checkpoint(
        "soft-tissue-sarcoma", "Soft-tissue sarcoma MRI", "nnunet-soft-tissue-sarcoma",
        "https://huggingface.co/MIC-DKFZ/nnUNet_soft-tissue-sarcoma",
        "Dataset115_soft-tissue-sarcoma-mr", ("Extremity MRI",), "named_adapter",
        "Automatic fold_all download. Extremity sarcoma peritumoral edema and tumor mass on "
        "MRI. Weights use CC BY 3.0.",
    ),
    Checkpoint(
        "msd-hippocampus", "MSD Hippocampus MRI", "nnunet-msd-hippocampus",
        "https://huggingface.co/MIC-DKFZ/nnUNet_msd-hippocampus", "Dataset004_Hippocampus",
        ("Brain MRI",), "named_adapter",
        "Automatic fold_all download. Anterior and posterior hippocampus on brain MRI. "
        "Weights use CC BY-SA 4.0.",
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
