"""Automatic model folders shared by independent MedMLX runtimes.

Registered model IDs select their published Hugging Face repositories and pinned
commits. A completed download records its Hub commit so subsequent runs can reuse
it offline and report the exact revision.
"""

from __future__ import annotations

import math
import os
import re
import stat
import traceback
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypedDict, cast

from medmlx_core.errors import AssetNotReadyError, InvalidInputError, MissingDependencyError
from medmlx_core.files import write_atomic
from medmlx_core.progress import ProgressSink, current_progress_sink

if TYPE_CHECKING:
    import mlx.core as mx

_MODEL_ID = re.compile(r"[a-z0-9][a-z0-9._-]*\Z")
_REVISION = re.compile(r"[0-9a-f]{40}\Z")
_REVISION_FILE = ".medmlx-revision"
_DOWNLOAD_RECORDS = ".cache/huggingface/download"
_DIRECTORY_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY


class DownloadProgress(TypedDict):
    """Completed file bytes, including resumed bytes; totals may grow or be unknown."""

    message: str
    model_id: str
    bytes: int
    total_bytes: int | None


class _RepoFile(Protocol):
    rfilename: str
    size: int | None


class _ModelInfo(Protocol):
    sha: str | None
    siblings: Sequence[_RepoFile] | None


class _HubApi(Protocol):
    def model_info(
        self, repo_id: str, *, revision: str | None, files_metadata: bool,
    ) -> _ModelInfo: ...


class _Hub(Protocol):
    """The Hub operations used by the downloader's optional import boundary."""

    def HfApi(self) -> _HubApi: ...
    def snapshot_download(
        self, repo_id: str, *, revision: str, local_dir: Path, force_download: bool = False,
        allow_patterns: list[str] | None = None, tqdm_class: type[object] | None = None,
    ) -> str: ...


@dataclass(frozen=True, slots=True)
class _HubSource:
    """A published bundle and, when needed, the model's folder or file in it."""

    repo: str
    subfolder: str = ""
    filename: str = ""
    revision: str | None = None
    companion_subfolder: str = ""
    allow_patterns: tuple[str, ...] = ()
    required_files: tuple[str, ...] = ()


def _nnunet_hub(
    task: str, dataset: str, revision: str,
    *, variant: str = "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
) -> _HubSource:
    """Select the full-training-set checkpoint without downloading the CV folds."""
    folder = f"{dataset}/{variant}"
    checkpoint = "fold_all/checkpoint_final.safetensors"
    metadata = (f"{folder}/dataset.json", f"{folder}/plans.json")
    return _HubSource(
        f"MIC-DKFZ/nnUNet_{task}", subfolder=folder, filename=checkpoint, revision=revision,
        allow_patterns=(*metadata, f"{folder}/{checkpoint}"), required_files=metadata,
    )


# Every TotalSegmentator weight file is identical at this commit and the earlier pins.
_TOTALSEG_REVISION = "08028519c8f6e74feb31fe029521d7a65bed0af1"
_TOTALSEG_FILES = (
    "conversion.json",
    "dataset.json",
    "plans.json",
    "fold_0/checkpoint_final/state.json",
    "fold_0/checkpoint_final/weights.safetensors",
)


def _totalsegmentator_subtask(*folders: str) -> _HubSource:
    """Select only the task and crop-localizer folders from MedMLX/totalsegmentator-mlx."""
    return _HubSource(
        "MedMLX/totalsegmentator-mlx",
        revision=_TOTALSEG_REVISION,
        allow_patterns=tuple(f"{folder}/**" for folder in folders),
        required_files=tuple(f"{folder}/{name}" for folder in folders for name in _TOTALSEG_FILES),
    )


_SOURCES = {
    "biomedparse-v2": _HubSource(
        "MedMLX/biomedparse-v2-mlx", revision="399dc37a7b0ce73f5d72269148309d7759afad4a"
    ),
    "flexible-unet": _HubSource(
        "MedMLX/flexible-unet-effnetb2-mlx", revision="a0291cba83c0fec747beb5962731243aad921679"
    ),
    "flexray": _HubSource(
        "MedMLX/flexray-mlx", revision="0d3ce0d9055b7fcb245a16b66d0acb8c4f6fa4ae"
    ),
    "lesiondiffusion": _HubSource(
        "MedMLX/lesiondiffusion-mlx", revision="82d0ac55e5091ba654f39e5f71b336f90a6d4c4a"
    ),
    "lung-nodule": _HubSource(
        "MedMLX/retinanet-lung-nodule-mlx", revision="e4ed62af47430b28cec5baae290f11fac83ff20c"
    ),
    "medsam2": _HubSource(
        "MedMLX/medsam2-ct-lesion-mlx", revision="2ff9749e8b79f41e0ed913b38b1b9e6e6534413d"
    ),
    "merlin": _HubSource(
        "MedMLX/merlin", revision="d2fbc0daf032abf4bfabeef974ddf0459b67a029"
    ),
    "merlin-five-year": _HubSource(
        "MedMLX/merlin-five-year", revision="bc898552d15624941ee85c9d974ae724cde58b3a"
    ),
    "merlin-report": _HubSource(
        "MedMLX/merlin-report", revision="d3573de2bdb1f566b04b78d2c9c73d61a5e892dc"
    ),
    "merlin-text": _HubSource(
        "MedMLX/merlin-text", revision="421b4b200da009eb65ae9bb0a9cf63d953fdc253"
    ),
    "mlx-generate-ctmr-ct": _HubSource(
        "MedMLX/mlx-generate-ctmr", "ct", "model.safetensors",
        revision="08f664c9b31245001cd0536e0ba91447ae77428d", companion_subfolder="mask",
    ),
    "mlx-generate-ctmr-mr": _HubSource(
        "MedMLX/mlx-generate-ctmr", "mr", "model.safetensors",
        revision="08f664c9b31245001cd0536e0ba91447ae77428d",
    ),
    "mlx-generate-ctmr-mr-brain": _HubSource(
        "MedMLX/mlx-generate-ctmr", "mr-brain", "model.safetensors",
        revision="08f664c9b31245001cd0536e0ba91447ae77428d",
    ),
    # Keep on FP32 weights: mlx-reason-ct 0.10.1 and earlier refuse BF16 shards.
    "mlx-reason-ct": _HubSource(
        "MedMLX/MLX-Reason-CT", revision="e76cd726e3b355e6d0fc6981810d35d89327d26e"
    ),
    "mlx-reason-ct-bf16": _HubSource(
        "MedMLX/mlx-reason-ct-bf16", revision="dbaf3dd1eb289dfe3567ba263fd1b2ba2bb4642e",
        required_files=(
            "config.json", "generation_config.json", "chat_template.jinja", "tokenizer.json",
            "image_processor_3d/preprocessor_config.json", "mlx/vision.safetensors",
            "mlx/embedding.safetensors", "mlx/norm.safetensors",
            *(f"mlx/layer_{index:02d}.safetensors" for index in range(32)),
        ),
    ),
    "mlx-segment-ct": _HubSource(
        "MedMLX/vista3d-ct-mlx", revision="eb01771f17f66bb4e0e3c6a62db7615d9991b74c"
    ),
    "mlx-segment-ctmr": _HubSource(
        "MedMLX/vista3d-ctmr-mlx", revision="f94d15a85b45c9fd4f179d21989a771f2b226d2d"
    ),
    "multigradicon": _HubSource(
        "MedMLX/unigradicon-mlx", filename="multigradicon.safetensors",
        revision="d34d3c86e96ac1f2def6d3abce541fbb96f5a53a",
    ),
    "musclemap": _HubSource(
        "MedMLX/musclemap-mlx", revision="52bb2c3c4c5c0a9eb1e130cfa36b51d103ef0ab4"
    ),
    # Keep on v1.0: nninteractive-mlx 0.2.0 and earlier give wrong masks with v2.0 weights.
    "nninteractive": _HubSource(
        "MedMLX/nninteractive-mlx", revision="e6d6188abc2d16faef94dd7ed1afc3bff1e25709"
    ),
    "nninteractive-v2": _HubSource(
        "MedMLX/nninteractive-mlx", subfolder="nnInteractive_v2.0", filename="model.safetensors",
        revision="d6931d3ada58281f5f0c90d1ff27528dd69f9587",
    ),
    "nnunet-acdc": _nnunet_hub(
        "acdc", "Dataset027_ACDC", "afeaf6fc5ad480f5e14ef0c5bf53705f804f7644",
    ),
    "nnunet-adrenal-acc-ki67": _nnunet_hub(
        "adrenal-acc-ki67", "Dataset138_Adrenal-ACC-Ki67-Seg",
        "04b83e3af6b5a7e3803e0d40ec0fa0be5d7307ca",
        variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-aeropath": _nnunet_hub(
        "aeropath", "Dataset026_AeroPath", "c17104b531ca2d07b6c4a9f1035518137e676f49",
    ),
    "nnunet-aiib2023": _nnunet_hub(
        "aiib2023", "Dataset168_AIIB23", "d6f39ebe4e6c49a783512c770c2f7217e46f4d98",
        variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-amos2022": _nnunet_hub(
        "amos2022", "Dataset223_AMOS2022postChallenge", "69ebdbc233d5c6b1208d4a308a1645a661d5884d",
        variant="nnUNetTrainer_onlyMirror01__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-aortaseg2024": _nnunet_hub(
        "aortaseg2024", "Dataset021_CTAAorta", "da6e5bf581f58bad6542421597c50d7000facb38",
        variant="nnUNetTrainerNoMirroring__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    "nnunet-atlas2022-stroke": _nnunet_hub(
        "atlas2022-stroke", "Dataset207_Atlas22", "3f17918b842298d913ad174272f0503ff7ef3bac",
    ),
    "nnunet-atlas2023-liver": _nnunet_hub(
        "atlas2023-liver", "Dataset097_atlas_bourgogne", "7710a8f5ceeeabfe5025dfedc9ac6ae97a59996c",
    ),
    "nnunet-atm2022": _nnunet_hub(
        "atm2022", "Dataset095_ATM2022", "01db5062f1c7401195c41ef4da04a868a25c2a2e",
    ),
    "nnunet-atriaseg2018": _nnunet_hub(
        "atriaseg2018", "Dataset068_AtriaSeg2018", "5e77dc50e55a6459d605e644935a4d8dfbcf1e19",
    ),
    "nnunet-autopet": _HubSource(
        "MedMLX/nnunet-autopet-mlx", revision="64e9347665d1a5c17b3b0a3417569f3f23cbb17c"
    ),
    "nnunet-autopet2023": _nnunet_hub(
        "autopet2023", "Dataset221_AutoPETII_2023", "7bcc589f7ebf5affa4e728882e76d100b7777dc9",
        variant="nnUNetTrainerDiceCELoss_noSmooth__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-brain-mets-lung-mri": _nnunet_hub(
        "brain-mets-lung-mri", "Dataset326_Brain-Mets-Lung-MRI-Path-Segs",
        "260155bdeece787e054b3cc882f50315e84d75b8",
        variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-brats2021": _HubSource(
        "MedMLX/nnunet-brats-mlx", revision="5c409d77a739d32d64fd06f15e51616fbc599212"
    ),
    "nnunet-brats2024-africa": _nnunet_hub(
        "brats2024-africa", "Dataset085_BraTS2024_Task02_Africa",
        "2089efec67f01d0cc875fecb5ecd6aca4d7b1e64",
        variant="nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    "nnunet-brats2024-gli": _nnunet_hub(
        "brats2024-gli", "Dataset226_BraTS2024-BraTS-GLI",
        "cda8fd13175a76a756305dd133caa46c5355ede8",
    ),
    "nnunet-brats2024-goat": _nnunet_hub(
        "brats2024-goat", "Dataset089_BraTS2024_Task06_Generalizability",
        "7de19c23498fdbda457e45ce2831cef56afb1995",
    ),
    "nnunet-brats2024-men-rt": _nnunet_hub(
        "brats2024-men-rt", "Dataset086_BraTS2024_Task03_Meningioma",
        "d7d17aa6faec66dcc66246f99e7aa248b1296163",
        variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-brats2024-met": _nnunet_hub(
        "brats2024-met", "Dataset087_BraTS2024_Task04_BrainMetastases",
        "9e94a8a2bf592f597f56e5fe450378081db78b18",
        variant="nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    "nnunet-brats2024-ped": _nnunet_hub(
        "brats2024-ped", "Dataset088_BraTS2024_Task05_Pediatric",
        "e32fd4c3d2ba19674dc9143c44b7c917b08e91a1",
    ),
    "nnunet-btcv": _nnunet_hub(
        "btcv", "Dataset017_AbdominalOrganSegmentation", "5b4219bb5ff037b3b1eb4533f417f7a45e1ca99a",
    ),
    "nnunet-care2025-whs": _nnunet_hub(
        "care2025-whs", "Dataset173_CARE2025_WHS", "ce0d59bf5737878e33e4dc949a90e505e7ed056a",
    ),
    "nnunet-cc-tumor-heterogeneity": _nnunet_hub(
        "cc-tumor-heterogeneity", "Dataset098_cc_tumor_heterogeneity",
        "5bec3e07d0c36fd9af061923977bcb1e0c68d2f3",
        variant="nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    "nnunet-chaos-mri": _nnunet_hub(
        "chaos-mri", "Dataset047_CHAOS_Task_3_5_Variant2_new",
        "c151b3377b809ea077258599cc17b58b0ce0302e",
    ),
    "nnunet-cirrmri600": _nnunet_hub(
        "cirrmri600", "Dataset197_LiverCirrMRI", "f76ca63ca85b63a783c8251e98f5b280a202dc83",
        variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-covid-19-20": _nnunet_hub(
        "covid-19-20", "Dataset054_Covid-19-20_v2", "ba04c2cfcb80dc6151424516f04a81bf7d6620c2",
    ),
    "nnunet-crossmoda2022-cet1": _nnunet_hub(
        "crossmoda2022-cet1", "Dataset206_crossmoda22_sourceseq",
        "488e1840016a284c44cbaee521e477dbfb968d2a",
        variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-ctspine1k": _nnunet_hub(
        "ctspine1k", "Dataset210_CTSpine1k", "8ddd0c4737ebca3252eb376a6d98d304deaee9dc",
        variant="nnUNetTrainer_SV__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-curvas": _nnunet_hub(
        "curvas", "Dataset100_CURVAS", "0582a63f63892877ed48a0d381cbd724d42b150d",
        variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-duke-liver": _nnunet_hub(
        "duke-liver", "Dataset025_DukeLiverDatasetv2", "0df9b6f1b6edf12e38e85f73ef9576f508d91f01",
        variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-emidec": _nnunet_hub(
        "emidec", "Dataset102_emidec", "19dd9f0c1da05220d31bab454a9e85ba45a4c55d",
        variant="nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    "nnunet-enhance-pet-1-6k-ct": _nnunet_hub(
        "enhance-pet-1-6k-ct", "Dataset302_Enhance-PET-1_6k_CT",
        "dbfd090e9c64b6a7f43e5c2ceaf8419c6e7847eb",
        variant="nnUNetTrainer__nnUNetPlans_torchres__3d_fullres",
    ),
    "nnunet-fedbca": _nnunet_hub(
        "fedbca", "Dataset277_BladderCancerMRI_semantic",
        "aeb2b6743a636458372a0dc3e59cd167d6581ba3",
    ),
    "nnunet-flare2022": _nnunet_hub(
        "flare2022", "Dataset650_FLARE2022", "7660aeaa2e7dcdcc42f8d8b8e766d194449161a8",
        variant="nnUNetTrainer_onlyMirror01__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-hanseg-ct": _nnunet_hub(
        "hanseg-ct", "Dataset702_HanSeg_ct", "175545f58ebb904e3adff54f8bc18c660ca2f7e3",
        variant="nnUNetTrainer_onlyMirror01_SV__nnUNetPlans__3d_fullres",
    ),
    "nnunet-hepaticvessel": _nnunet_hub(
        "msd-hepaticvessel", "Dataset008_HepaticVessel", "df887f3a3be3b7a3cc396cfc68556658573c2736",
    ),
    "nnunet-imagecas": _nnunet_hub(
        "imagecas", "Dataset175_ImageCAS", "de476001c2d4709bf2067826fd75986420788fe6",
        variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-isles2022": _nnunet_hub(
        "isles2022", "Dataset059_ISLES2022", "3f54edfa81d380830a0e50af999bbb2096e69648",
        variant="nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    "nnunet-kipa2022": _nnunet_hub(
        "kipa2022", "Dataset104_kipa22", "e96713acbe19bc315e7ac682c96a10dcfec1b4b6",
    ),
    "nnunet-kits2019": _nnunet_hub(
        "kits2019", "Dataset064_KiTS_labelsFixed", "ed32588556da7e6f96e340ded65352f25c266b71",
        variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-kits2021": _nnunet_hub(
        "kits2021", "Dataset135_KiTS2021", "f47875527029c2ae1616a89847ccff590204ff41",
        variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-kits2023": _nnunet_hub(
        "kits2023", "Dataset220_KiTS2023", "85ce6e4caf808257579ffcc7d0b1d28181b53eea",
        variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-lidc-idri": _nnunet_hub(
        "lidc-idri", "Dataset237_LIDC", "5049c0a96718c3dd897a51a3df9bb03b74721ac7",
        variant="nnUNetTrainerDiceCELoss_noSmooth__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-liver": _HubSource(
        "MedMLX/nnunet-liver-mlx", revision="efdb43a4944f5e9deb7890b8a122218972685fee"
    ),
    "nnunet-lld-mmri": _nnunet_hub(
        "lld-mmri", "Dataset167_LLD_MMRI", "b28eefddb6ab02bb0e2ed5eca894d52f8fc01c7b",
        variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-mama-mia": _nnunet_hub(
        "mama-mia", "Dataset094_MAMA_MIA", "aec34399857bd1d7961ebe840b95179ec9495d31",
        variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-mnms": _nnunet_hub(
        "mnms", "Dataset101_MnMs1_SA", "56982933db7409484fec52bbfc4acf7627f7b44e",
    ),
    "nnunet-mouse-tumor-ct": _nnunet_hub(
        "mouse-tumor-ct", "Dataset081_MouseTumorCT", "2b801043342c8e265a8b48bdb881977afb1ae793",
        variant="nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    "nnunet-mrbrains2018": _nnunet_hub(
        "mrbrains2018", "Dataset105_mrbrains18", "7244ee82d840fa8df382624e35ec181a9db90e01",
        variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-mre-bowel": _nnunet_hub(
        "mre-bowel", "Dataset146_MRE_Bowel", "2ecc2a528412d38db795d4a3007ed253305be1bf",
        variant="nnUNetTrainer_onlyMirror01__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    "nnunet-msd-braintumour": _nnunet_hub(
        "msd-braintumour", "Dataset001_BrainTumour", "b95a4b294635f2b586e86d2a6d3ed77be26ad363",
        variant="nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    "nnunet-msd-colon": _nnunet_hub(
        "msd-colon", "Dataset010_Colon", "99587ff9d151b943062b6fa783aa494b0f1fdbbd",
        variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-msd-heart": _nnunet_hub(
        "msd-heart", "Dataset002_Heart", "d4cbdf8c1b3fea2339b2647673994458ca11ffe5",
    ),
    "nnunet-msd-hippocampus": _nnunet_hub(
        "msd-hippocampus", "Dataset004_Hippocampus", "8ae0a40d04264b3f47acb769506a0a6d7ad4b79b",
        variant="nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    "nnunet-msd-lung": _nnunet_hub(
        "msd-lung", "Dataset006_Lung", "583a9ce1f8ca59023671a367c09a83595a075b83",
        variant="nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    "nnunet-msd-prostate": _nnunet_hub(
        "msd-prostate", "Dataset005_Prostate", "f7159ca1f3ee756fe75a05c07f4b7731d9ab233c",
    ),
    "nnunet-msd-spleen": _nnunet_hub(
        "msd-spleen", "Dataset009_Spleen", "56074c79848f6ae4b3b4fbacea7acb2f7bf5b23e",
        variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-nci-isbi2013": _nnunet_hub(
        "nci-isbi2013", "Dataset083_NCI-ISBI_prostate", "9bf5989c2c3dd9fa6f173dad3e8561bbc8c99ef1",
    ),
    "nnunet-nih-pancreas-ct": _nnunet_hub(
        "nih-pancreas-ct", "Dataset062_NIHPancreas", "246acb8c543f46504d7c0acf677e8ab59e84766e",
        variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-nsclc-radiomics": _nnunet_hub(
        "nsclc-radiomics", "Dataset874_NSCLC_Radiomics", "aa4d4bfa982ba5e5a4b63ddc05143093f84c86c0",
        variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-pancreas": _HubSource(
        "MedMLX/nnunet-pancreas-mlx", revision="d343c069000c65e20bf74cb8cba3f4867cbcb557"
    ),
    "nnunet-panorama": _nnunet_hub(
        "panorama", "Dataset147_PANORAMA", "d348a65ed375e28cde517514bcfc117fcc41f485",
        variant="nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    "nnunet-parse2022": _nnunet_hub(
        "parse2022", "Dataset110_Parse22", "1b30394595ec0d37d52631840e2839c4867c4c47",
        variant="nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    "nnunet-pddca": _nnunet_hub(
        "pddca", "Dataset111_PDDCA", "5ae9d7916a1557bfdec2c67cbbd306a44b28ecfe",
        variant="nnUNetTrainer_onlyMirror01__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    "nnunet-promise12": _nnunet_hub(
        "promise12", "Dataset024_Promise", "8e6f9aa59728997acb83f1969b4cb1d3dbd0b061",
        variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-ribfrac": _nnunet_hub(
        "ribfrac", "Dataset015_RibFrac", "326bc0f7edd730b705014c50e1165ae05c5e54ef",
        variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-segthor": _nnunet_hub(
        "segthor", "Dataset055_SegTHOR", "62fe12ada2848bf66b2d67bfa4c01d46f876fd7c",
    ),
    "nnunet-soft-tissue-sarcoma": _nnunet_hub(
        "soft-tissue-sarcoma", "Dataset115_soft-tissue-sarcoma-mr",
        "8a80a69f4efa242eb8b54886695a589c127bca39",
        variant="nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    "nnunet-spider": _nnunet_hub(
        "spider", "Dataset116_spider", "866f0d7f5374b6380e45bdbb04aee13126635989",
        variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-tom500": _nnunet_hub(
        "tom500", "Dataset152_TOM500", "0fa6af86285442ac7a56bd25d6f0bc15236ef880",
        variant="nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    "nnunet-toothfairy2": _nnunet_hub(
        "toothfairy2", "Dataset119_ToothFairy2_All", "78415961a2670ca3fd8e9942d50b084994dab6e0",
        variant="nnUNetTrainer_onlyMirror01_DASegOrd0__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-toothfairy3": _nnunet_hub(
        "toothfairy3", "Dataset192_ToothFairy3", "1273774e49babf0779c6c4ca9a0b4a5593052edd",
        variant="nnUNetTrainer_onlyMirror01_DASegOrd0__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-topcow2024": _nnunet_hub(
        "topcow2024", "Dataset244_TopCoW24", "081fab12cb7874103edf10826ecbf3ce318366e9",
        variant="nnUNetTrainer_onlyMirror01__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    "nnunet-trials2025-task3": _nnunet_hub(
        "trials2025-task3", "Dataset372_TriALS_Task3_all_phases",
        "a4f5af61ed889a1400e5dc7632a47433a06a2bbb",
    ),
    "nnunet-upenn-gbm": _nnunet_hub(
        "upenn-gbm", "Dataset122_UPENN-GBM_unstripped", "1e3613c77b5ec2ba578619891e9f32d8762ec8e1",
        variant="nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    "nnunet-veela": _nnunet_hub(
        "veela", "Dataset164_VEELA2025", "552934d9fb8b694d1716f46d062b475f30f3f4a0",
    ),
    "nnunet-verse2019": _nnunet_hub(
        "verse2019", "Dataset078_VerSe2019", "11ef6c263c129458965151cceb18017aa1286577",
        variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-verse2020": _nnunet_hub(
        "verse2020", "Dataset079_VerSe2020", "3103cc739400250f1b047fe5ddb6e562855a4567",
        variant="nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "nnunet-wmh2017": _nnunet_hub(
        "wmh2017", "Dataset080_WMHSegChallenge", "39304d450d63fb1269e177edb3ebe322e9f87e3d",
    ),
    "nnunet-word": _nnunet_hub(
        "word", "Dataset654_word", "e160b9f812e88d8c052678beae7526394f5c33d1",
        variant="nnUNetTrainer_onlyMirror01__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    "radimagenet-densenet121": _HubSource(
        "MedMLX/radimagenet-mlx", filename="RadImageNet-DenseNet121_notop.safetensors",
        revision="7e0beddaf850a22e11e2fc0c34cb32d0c58632be",
    ),
    "radimagenet-inceptionresnetv2": _HubSource(
        "MedMLX/radimagenet-mlx", filename="RadImageNet-IRV2_notop.safetensors",
        revision="7e0beddaf850a22e11e2fc0c34cb32d0c58632be",
    ),
    "radimagenet-inceptionv3": _HubSource(
        "MedMLX/radimagenet-mlx", filename="RadImageNet-InceptionV3_notop.safetensors",
        revision="7e0beddaf850a22e11e2fc0c34cb32d0c58632be",
    ),
    "radimagenet-resnet50": _HubSource(
        "MedMLX/radimagenet-mlx", filename="RadImageNet-ResNet50_notop.safetensors",
        revision="7e0beddaf850a22e11e2fc0c34cb32d0c58632be",
    ),
    "sam3": _HubSource(
        "mlx-community/sam3-image", revision="b72a14d8127e17e6f2a3d2e075bbbf4307ba146e"
    ),
    "sam3-interactive": _HubSource(
        "MedMLX/sam3-interactive", revision="de6650651c902f42dfa58d6ebc75ec2ddf9e6aa2"
    ),
    "segresnet-renal-cect": _HubSource(
        "MedMLX/segresnet-renal-cect-mlx", revision="56338646d0f56ae39e565aabfaaec9f9aca05e70"
    ),
    "siam": _HubSource(
        "MedMLX/siam", revision="43c680354278888fd96b6ba7479522a60b468f8c"
    ),
    "siam-v4": _HubSource(
        "RomainValabregue/siam-model-v04",
        revision="e8f482dbae230d2b7276cfd1f9ec5942cb6ab781",
        allow_patterns=("Dataset782_Ano4DS_vAllen_nolesP2/**",),
    ),
    "swin-unetr": _HubSource(
        "MedMLX/swin-unetr-mlx", revision="2b7c03e11a20a8822c8db1bdbcff6eda06d72a19"
    ),
    "synthseg": _HubSource(
        "MedMLX/synthseg-mlx", revision="107699f8aa8d069640bff56ff92de022636e2cb6"
    ),
    # Standard parts, fast/coarse tiers and the optional body crop.
    "totalsegmentator": _totalsegmentator_subtask("291", "292", "293", "294", "295",
                                                 "297", "298", "300"),
    "totalsegmentator-abdominal-muscles": _totalsegmentator_subtask("952", "300"),
    "totalsegmentator-body": _totalsegmentator_subtask("299", "300"),
    "totalsegmentator-body-mr": _totalsegmentator_subtask("597", "598"),
    "totalsegmentator-breasts": _totalsegmentator_subtask("527"),
    "totalsegmentator-cerebral-bleed": _totalsegmentator_subtask("150", "298"),
    "totalsegmentator-craniofacial-structures": _totalsegmentator_subtask("115", "298"),
    "totalsegmentator-head-glands-cavities": _totalsegmentator_subtask("775", "298"),
    "totalsegmentator-head-muscles": _totalsegmentator_subtask("777", "298"),
    "totalsegmentator-headneck-bones-vessels": _totalsegmentator_subtask("776", "298"),
    "totalsegmentator-headneck-muscles": _totalsegmentator_subtask("778", "779", "298"),
    "totalsegmentator-hip-implant": _totalsegmentator_subtask("260", "298"),
    "totalsegmentator-kidney-cysts": _totalsegmentator_subtask("789", "298"),
    "totalsegmentator-liver-lesions": _totalsegmentator_subtask("591", "297"),
    "totalsegmentator-liver-lesions-mr": _totalsegmentator_subtask("589", "852"),
    "totalsegmentator-liver-segments": _totalsegmentator_subtask("570", "298"),
    "totalsegmentator-liver-segments-mr": _totalsegmentator_subtask("576", "852"),
    "totalsegmentator-lung-nodules": _totalsegmentator_subtask("913", "298"),
    "totalsegmentator-lung-vessels": _totalsegmentator_subtask("117", "297"),
    "totalsegmentator-mr": _totalsegmentator_subtask("850", "851", "852", "853"),
    "totalsegmentator-oculomotor-muscles": _totalsegmentator_subtask("351", "298"),
    "totalsegmentator-pleural-effusion": _totalsegmentator_subtask("315", "298"),
    "totalsegmentator-teeth": _totalsegmentator_subtask("113", "115", "298"),
    "totalsegmentator-trunk-cavities": _totalsegmentator_subtask("343"),
    "totalsegmentator-ventricle-parts": _totalsegmentator_subtask("552", "298"),
    "totalsegmentator-vertebrae-body": _totalsegmentator_subtask("305"),
    "totalsegmentator-vertebrae-mr": _totalsegmentator_subtask("756"),
    "unest": _HubSource(
        "MedMLX/unest-renal-ct-mlx", revision="356ff220f6802d88f2ed549532077a11a45e18f4"
    ),
    "unigradicon": _HubSource(
        "MedMLX/unigradicon-mlx", filename="unigradicon.safetensors",
        revision="d34d3c86e96ac1f2def6d3abce541fbb96f5a53a",
    ),
}
_NO_AUTOMATIC_WEIGHTS = frozenset({"medgemma", "medgemma-2", "mrsegmentator"})


def _source(model_id: str) -> _HubSource | None:
    if not isinstance(cast(object, model_id), str) or not _MODEL_ID.fullmatch(model_id):
        raise ValueError("Model IDs must use lowercase letters, digits, '.', '_' or '-'")
    if model_id in _NO_AUTOMATIC_WEIGHTS:
        return None
    return _SOURCES.get(model_id, _HubSource(f"MedMLX/{model_id}"))


def _select_folders(model_id: str, source: _HubSource, folders: Sequence[str]) -> _HubSource:
    """Narrow a bundle of separate model folders to the ones a run needs."""
    patterns = tuple(f"{folder}/**" for folder in folders)
    inventory = {name.partition("/")[0] for name in source.required_files}
    if (
        not patterns or not set(patterns) <= set(source.allow_patterns)
        or not set(folders) <= inventory
    ):
        raise ValueError(f"{model_id} has no separate model folders {list(folders)}")
    return replace(
        source, allow_patterns=patterns,
        required_files=tuple(
            name for name in source.required_files if name.partition("/")[0] in folders
        ),
    )


def weights_repo(model_id: str) -> str | None:
    """Return the Hub repository, or None when automatic weights are unavailable.

    Unlisted model IDs use the ``MedMLX/<model_id>`` naming convention.
    """
    source = _source(model_id)
    return None if source is None else source.repo


def pinned_revision(model_id: str) -> str | None:
    """Return the configured Hub commit for ``model_id``, or ``None`` if unpinned."""
    source = _source(model_id)
    return None if source is None else source.revision


def weights_dir(
    model_id: str, *, progress: Callable[[str], None] | None = None, refresh: bool = False,
    download_progress: Callable[[DownloadProgress], None] | None = None,
    folders: Sequence[str] | None = None,
) -> Path:
    """Return a model folder, downloading it on first use and resuming partial work.

    Download the published repository or its model-specific subset as ordinary files
    under ``~/.cache/medmlx/<model_id>`` (or ``MEDMLX_ASSET_CACHE``). Managed
    cache directories and files must be owned by the current user and protected
    from group or other writes. Use the registered model's pinned commit, or
    resolve ``main`` once for unlisted model IDs, then atomically record it after
    downloading. Completed private folders need no network or write access.
    ``refresh=True`` downloads the selected revision again to repair damaged local
    files. Concurrent processes share a lock and the Hub's resumable downloads;
    interruption never marks a partial download done.

    Without a matching completion marker the Hub must be reachable. Its client
    keeps existing files that already match the selected revision and downloads
    the rest. A file it could not check raises ``AssetNotReadyError``, so older
    weights are never recorded as the selected revision.

    ``folders`` limits the download to those model folders of a bundle that holds
    several, such as ``["297"]`` for TotalSegmentator's fast mode. The returned
    folder may then lack the others, and each folder is downloaded once. The
    completion marker is written when the whole bundle is present.

    ``progress`` receives status messages. ``download_progress`` receives byte
    events at most twice a second, plus a final event when the download stops.
    Hub totals can grow as files are discovered; unknown totals are ``None``.

    Call this only when ``weights_path`` is omitted. Explicit user paths belong
    to the runner and must not trigger downloads or have their links resolved.
    This helper does not load tensors or certify a model's numerical behavior.
    """
    source = _source(model_id)
    if source is None:
        raise AssetNotReadyError(
            f"No automatic weights are configured for {model_id}.",
            hint="Pass a compatible local weights_path folder.",
        )
    selected = source if folders is None else _select_folders(model_id, source, folders)
    try:
        import fcntl
    except ImportError as error:
        raise MissingDependencyError(
            "Automatic model downloads require a macOS or Unix host.",
        ) from error
    active_sink: ProgressSink | None = current_progress_sink()

    def notify(message: str) -> None:
        if active_sink is not None:
            with suppress(OSError, ValueError):
                active_sink({"stage": "weights", "model_id": model_id, "message": message})
        if progress is not None:
            progress(message)

    def on_download(event: DownloadProgress) -> None:
        if active_sink is not None:
            with suppress(OSError, ValueError):
                active_sink({
                    "stage": "download",
                    "model_id": event["model_id"],
                    "message": event["message"],
                    "bytes": event["bytes"],
                    "total_bytes": event["total_bytes"],
                })
        if download_progress is not None:
            download_progress(event)

    byte_callback: Callable[[DownloadProgress], None] | None = (
        on_download if download_progress is not None or active_sink is not None else None
    )

    def reuse() -> Path | None:
        """Return the completed folder. This needs no lock and no write access."""
        if refresh or (cached := cached_weights(model_id, folders=folders)) is None:
            return None
        notify(f"Using cached weights for {model_id}.")
        return cached

    if (cached := reuse()) is not None:
        return cached
    cache, target, folder = _locations(model_id, source)
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not _cache_root_is_private(cache):
        raise _unsafe_cache(cache)
    lock_dir = cache / ".locks"
    lock_dir.mkdir(exist_ok=True, mode=0o700)
    if not managed_tree_is_private(cache, lock_dir):
        raise _unsafe_cache(cache)
    # Keep lock files: unlinking one can let concurrent processes lock different
    # inodes. A cancelled worker automatically releases its advisory lock.
    lock_fd = os.open(
        lock_dir / f"{model_id}.lock",
        os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW,
        0o600,
    )
    with os.fdopen(lock_fd, "r+b") as lock, ExitStack() as locks:
        lock_meta = os.fstat(lock.fileno())
        if (
            lock_meta.st_uid != os.geteuid()
            or not stat.S_ISREG(lock_meta.st_mode)
            or lock_meta.st_nlink != 1
            or bool(lock_meta.st_mode & (stat.S_IWGRP | stat.S_IWOTH))
        ):
            raise _unsafe_cache(cache)
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if (target.exists() or target.is_symlink()) and not managed_tree_is_private(
            cache, target,
        ):
            raise _unsafe_cache(cache)
        # Another process may have finished the download while this one waited.
        if (cached := reuse()) is not None:
            return cached
        try:
            # Hub exposes its active HTTP client across the httpx to httpx2 transition.
            from huggingface_hub.utils import httpx

            from medmlx_core._download_progress import download_progress_bar

            hub = cast(_Hub, import_module("huggingface_hub"))
        except ImportError as error:
            raise MissingDependencyError(
                "Automatic model downloads require huggingface-hub.",
                hint="Upgrade medmlx-core to install its download dependency.",
            ) from error
        repo = source.repo
        try:
            revision, files = _hub_snapshot(hub, repo, source.revision)
            _ensure_managed_target(cache, folder)
            locks.enter_context(_download_lock(target))
            if folder != target:
                locks.enter_context(_download_lock(folder))
            if not managed_tree_is_private(cache, target):
                raise _unsafe_cache(cache)
            notify(f"Downloading {repo}…")
            # Invalidate completion immediately before files can change. An
            # interrupted refresh resumes on the next ordinary call.
            (folder / _REVISION_FILE).unlink(missing_ok=True)
            try:
                with download_progress_bar(
                    model_id, f"Downloading {repo}…", byte_callback,
                ) as tqdm_class:
                    _download_files(
                        hub, repo, revision, target, files, refresh=refresh,
                        allow_patterns=_allow_patterns(selected), tqdm_class=tqdm_class,
                    )
            finally:
                if target.is_dir() and not target.is_symlink():
                    _strip_group_other_write(cache, target)
            if missing := _missing_weights(selected, target, folder, files):
                raise FileNotFoundError(f"Missing {missing} in the downloaded model bundle")
            _reject_extra_weights(target, files, _allow_patterns(source))
        except AssetNotReadyError:
            raise
        except (httpx.HTTPError, OSError) as error:
            raise AssetNotReadyError(
                f"Could not download {repo}: {error}",
                hint="Retry to resume the download, or pass your own weights_path folder.",
            ) from error
        if not managed_tree_is_private(cache, target):
            raise _unsafe_cache(cache)
        if folders is not None and (
            _missing_weights(source, target, folder, files)
            or _outdated_file(target, files, revision, _allow_patterns(source))
        ):
            notify(f"Weights are available for {model_id}.")
            return folder
        _forget_removed_files(target, files)
        # The marker contains one commit, not a model manifest. Write it only
        # after downloading every selected file at that revision inside a cache
        # that lower-trust users cannot modify.
        def write_marker(staged: Path) -> None:
            staged.write_text(revision + "\n", encoding="utf-8")
            # write_atomic keeps the umask mode; a group-writable marker would
            # fail the cache privacy check on the next run.
            staged.chmod(0o600)

        write_atomic(folder / _REVISION_FILE, write_marker, prefix=".revision-")
        notify(f"Weights are available for {model_id}.")
        return folder


@contextmanager
def _download_lock(folder: Path) -> Generator[None]:
    """Serialize CLI and automatic writes to the same directory, including the marker."""
    import fcntl

    descriptor = os.open(folder, _DIRECTORY_FLAGS | os.O_NOFOLLOW)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def _hub_snapshot(
    hub: _Hub, repo: str, revision: str | None,
) -> tuple[str, dict[str, int | None]]:
    """Return the commit the Hub serves for ``revision`` (``main`` when omitted) and its files.

    Call this before clearing a recorded revision: it raises when the Hub is unreachable.
    """
    info = hub.HfApi().model_info(repo, revision=revision, files_metadata=True)
    if not isinstance(info.sha, str) or not _REVISION.fullmatch(info.sha) or not info.siblings:
        raise AssetNotReadyError(
            f"The Hub did not return a commit and its files for {repo}",
            hint="Retry the download, or pass your own weights_path folder.",
        )
    if revision is not None and info.sha != revision:
        raise AssetNotReadyError(f"The Hub returned {info.sha} instead of {revision} for {repo}")
    return info.sha, {file.rfilename: file.size for file in info.siblings}


def _download_files(
    hub: _Hub, repo: str, revision: str, target: Path, files: Mapping[str, int | None], *,
    refresh: bool = False, allow_patterns: list[str] | None = None,
    tqdm_class: type[object] | None = None,
) -> None:
    """Download the selected ``files`` and confirm that each one comes from ``revision``.

    When a request fails, the Hub client returns existing files unchanged without an error.

    Raises:
        OSError: The transfer failed, or a selected file is not at ``revision``.
    """
    from huggingface_hub.utils import filter_repo_objects

    for name in filter_repo_objects(files.keys(), allow_patterns=allow_patterns):
        # The client trusts its record of a file without checking the size. A crash can leave
        # a short file with its old date, which every retry would then keep.
        path, size = target / name, files[name]
        if size is not None and path.is_file() and path.stat().st_size != size:
            _download_record(target, name).unlink(missing_ok=True)
    try:
        hub.snapshot_download(
            repo, revision=revision, local_dir=target, force_download=refresh,
            allow_patterns=allow_patterns, tqdm_class=tqdm_class,
        )
    except RuntimeError as error:
        if not _raised_by_xet(error):
            raise
        raise OSError(str(error)) from error
    if outdated := _outdated_file(target, files, revision, allow_patterns):
        raise OSError(f"{outdated} was not downloaded at {revision}")


def _forget_removed_files(target: Path, files: Mapping[str, int | None]) -> None:
    """Drop download records of files that the new revision no longer has.

    A local_dir update leaves such a file and its older commit in place. The cache check
    would read that commit as an incomplete update and contact the Hub on every run.
    """
    records = target / _DOWNLOAD_RECORDS
    for record in list(records.rglob("*.metadata")):
        if record.relative_to(records).with_suffix("").as_posix() not in files:
            record.unlink()


def _reject_extra_weights(
    target: Path, files: Mapping[str, int | None], allow_patterns: list[str] | None,
) -> None:
    """A local_dir update leaves renamed shards behind for glob-based loaders."""
    from huggingface_hub.utils import filter_repo_objects

    extras = (
        path.relative_to(target).as_posix() for path in target.rglob("*.safetensors")
        if ".cache" not in path.relative_to(target).parts
    )
    for name in filter_repo_objects(extras, allow_patterns=allow_patterns):
        if name not in files:
            raise AssetNotReadyError(
                f"Unexpected weights {name} in {target} are absent from the Hub revision.",
                hint="Move the extra weights aside or download into an empty folder.",
            )


def _raised_by_xet(error: RuntimeError) -> bool:
    """Whether the Hub's compiled Xet client raised ``error``.

    It reports a failed transfer, such as a dropped connection, as a plain RuntimeError.
    Compiled code has no traceback frame, so the last one is the Hub function that called it.
    """
    *_, (frame, _) = traceback.walk_tb(error.__traceback__)
    return frame.f_code.co_name == "xet_get"


def _outdated_file(
    target: Path, files: Mapping[str, int | None], revision: str, allow_patterns: list[str] | None,
) -> str | None:
    """Return the first selected file the Hub client did not record at ``revision``, or None."""
    from huggingface_hub.utils import filter_repo_objects

    selected = filter_repo_objects(files.keys(), allow_patterns=allow_patterns)
    for name in selected:
        if _downloaded_commit(target, name, size=files[name]) != revision:
            return name
    return None


def _allow_patterns(source: _HubSource) -> list[str] | None:
    """Return the repository subset to download, or ``None`` for all of it."""
    if source.allow_patterns:
        return [*source.allow_patterns, "config.json", "README.md", "LICENSE*", "NOTICE",
                "SOURCE_LICENSE", "UPSTREAM_NOTICES.md", ".gitattributes"]
    if not source.subfolder and not source.filename:
        return None
    selected = f"{source.subfolder}/**" if source.subfolder else source.filename
    patterns = [selected]
    if source.companion_subfolder:
        # CT's learned mask model is a sibling of its image weights.
        patterns.append(f"{source.companion_subfolder}/**")
    # Include root config.json so Hub download telemetry counts subset fetches too.
    return [*patterns, "config.json", "README.md", "LICENSE*", "NOTICE", "SOURCE_LICENSE",
            "UPSTREAM_NOTICES.md", ".gitattributes"]


def _ensure_managed_target(cache: Path, target: Path) -> None:
    """Create the managed target, checking each folder's owner and following no links."""
    directory = os.open(cache, _DIRECTORY_FLAGS | os.O_NOFOLLOW)
    current = cache
    try:
        _require_private_directory(directory, current)
        for part in target.relative_to(cache).parts:
            current /= part
            with suppress(FileExistsError):
                os.mkdir(part, mode=0o700, dir_fd=directory)
            child = os.open(part, _DIRECTORY_FLAGS | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = child
            _require_private_directory(directory, current)
    finally:
        os.close(directory)


def _require_private_directory(descriptor: int, path: Path) -> None:
    """Reject managed cache directories another user could replace or rename."""
    metadata = os.fstat(descriptor)
    if metadata.st_uid != os.geteuid() or metadata.st_mode & 0o022:
        raise PermissionError(
            f"Managed cache directory must be owned by the current user and not writable "
            f"by other users: {path}"
        )


def model_folder(
    model_id: str, weights_path: str | os.PathLike[str] | None, *,
    folders: Sequence[str] | None = None,
) -> Path:
    """Return the weights folder a run uses: the caller's, or the managed download.

    ``None`` returns ``weights_dir(model_id)``, downloading the pinned folder on
    first use, or only its ``folders`` when given. An explicit path is used as
    given (``~`` expanded, links kept) and must be an existing folder; files and
    missing paths are refused without downloading anything. The folder's contents
    are the runner's to check.

    Raises:
        AssetNotReadyError: ``weights_path`` is not an existing folder, or the
            automatic download failed (see ``weights_dir``).
    """
    if weights_path is None:
        return weights_dir(model_id) if folders is None else weights_dir(model_id, folders=folders)
    folder = Path(weights_path).expanduser()
    if not folder.is_dir():
        problem = "is a file" if folder.is_file() else "does not exist"
        raise AssetNotReadyError(
            f"weights_path {problem}: {folder}; pass the {model_id} model folder",
            reason=f"weights_path {problem}",
            hint="Omit weights_path to download it.",
        )
    return folder


def cached_weights(model_id: str, *, folders: Sequence[str] | None = None) -> Path | None:
    """Return a model's completed managed folder without downloading, or ``None``.

    The folder must be in a current-user-owned managed tree that lower-trust
    users cannot modify, carry a recorded revision that matches any pinned
    revision, and have its companion files present: the same test ``weights_dir``
    uses before reusing a cache. This is a local read; it takes no lock, contacts
    no Hub, creates no directories and writes no files. It does not inspect
    tensors. Models without automatic weights return ``None``.

    ``folders`` asks about only those model folders of a bundle, as in ``weights_dir``.
    Without the bundle's recorded revision, every file in them must have been
    downloaded at the pinned commit.
    """
    source = _source(model_id)
    if source is None:
        return None
    cache, target, folder = _locations(model_id, source)
    if folders is not None:
        source = _select_folders(model_id, source, folders)
    partial = folders is not None
    return folder if _complete(source, cache, target, folder, partial=partial) else None


def _locations(model_id: str, source: _HubSource) -> tuple[Path, Path, Path]:
    """Return the cache root, the model's managed target and its weights folder."""
    cache = Path(os.environ.get("MEDMLX_ASSET_CACHE", Path.home() / ".cache/medmlx")).expanduser()
    target = cache / model_id
    # Old managed folders used the model ID as the repository name. Keep a
    # different source separate so its revision marker cannot certify this one.
    if source.repo.lower() != f"medmlx/{model_id}":
        target /= source.repo.replace("/", "--")
    return cache, target, target / source.subfolder


def _unsafe_cache(cache: Path) -> AssetNotReadyError:
    """Return the stable readiness error for a lower-trust managed cache."""
    return AssetNotReadyError(
        f"Managed weight cache is not private: {cache}",
        reason="unsafe managed cache",
        hint="Use a cache owned by the current user without group or other write access.",
    )


def _cache_root_is_private(cache: Path, *, allow_missing: bool = False) -> bool:
    """Whether the cache root and its ancestry exclude lower-trust writers."""
    try:
        uid = os.geteuid()
        root = Path(os.path.abspath(cache))
        parent = root.parent
        missing = allow_missing and _path_is_missing(root)
        if missing:
            while parent != parent.parent and _path_is_missing(parent):
                parent = parent.parent
        resolved_parent = parent.resolve(strict=True)
        return (
            _protected_ancestors(parent, uid)
            and _protected_ancestors(resolved_parent, uid)
            and (missing or _owned_directory(root, uid))
        )
    except (AttributeError, OSError, RuntimeError):
        return False


def _path_is_missing(path: Path) -> bool:
    """Distinguish an absent entry from an unreadable path or dangling symlink."""
    try:
        path.lstat()
    except FileNotFoundError:
        return True
    return False


def _protected_ancestors(path: Path, uid: int) -> bool:
    """Whether trusted owners and sticky directories protect an ancestor chain."""
    for directory in (path, *path.parents):
        metadata = directory.lstat()
        if stat.S_ISLNK(metadata.st_mode):
            if metadata.st_uid not in (0, uid):
                return False
            continue
        if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid not in (0, uid):
            return False
        writable = metadata.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
        if writable and not metadata.st_mode & stat.S_ISVTX:
            return False
    return True


def _owned_directory(path: Path, uid: int) -> bool:
    """Whether a path is a current-user-owned directory without shared writes."""
    metadata = path.lstat()
    return (
        stat.S_ISDIR(metadata.st_mode)
        and metadata.st_uid == uid
        and not metadata.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
    )


def managed_tree_is_private(cache: Path, tree: Path, *, allow_missing: bool = False) -> bool:
    """Check the ownership, permissions, and ancestry of a managed cache subtree.

    Set ``allow_missing`` to check a prospective tree before creating directories.
    All existing entries must pass the privacy checks. A dangling symlink counts
    as an existing entry.
    """
    try:
        uid = os.geteuid()
        root = Path(os.path.abspath(cache))
        managed = Path(os.path.abspath(tree))
        relative = managed.relative_to(root)
        if not _cache_root_is_private(root, allow_missing=allow_missing):
            return False
        parent = root
        for part in relative.parts[:-1]:
            parent /= part
            if allow_missing and _path_is_missing(parent):
                continue
            if not _owned_directory(parent, uid):
                return False
        if allow_missing and _path_is_missing(managed):
            return True
        return _owned_tree(managed, uid, lock_folder=managed / _DOWNLOAD_RECORDS, directory=True)
    except (AttributeError, OSError, RuntimeError, ValueError):
        return False


def _strip_group_other_write(cache: Path, tree: Path) -> None:
    """Clear group and world write bits under ``tree``, anchored from ``cache`` via descriptors."""
    uid = os.geteuid()
    open_flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW
    if hasattr(os, "O_NONBLOCK"):
        open_flags |= os.O_NONBLOCK
    try:
        root = Path(os.path.abspath(cache))
        managed = Path(os.path.abspath(tree))
        relative = managed.relative_to(root)
    except (OSError, ValueError):
        return
    if not relative.parts:
        return
    seen: set[tuple[int, int]] = set()

    def walk(descriptor: int) -> None:
        metadata = os.fstat(descriptor)
        if metadata.st_uid != uid:
            return
        if stat.S_ISREG(metadata.st_mode):
            if metadata.st_nlink != 1:
                return
            mode = stat.S_IMODE(metadata.st_mode)
            if mode & (stat.S_IWGRP | stat.S_IWOTH):
                os.fchmod(descriptor, mode & ~(stat.S_IWGRP | stat.S_IWOTH))
            return
        if not stat.S_ISDIR(metadata.st_mode):
            return
        identity = (metadata.st_dev, metadata.st_ino)
        if identity in seen:
            return
        seen.add(identity)
        mode = stat.S_IMODE(metadata.st_mode)
        if mode & (stat.S_IWGRP | stat.S_IWOTH):
            os.fchmod(descriptor, mode & ~(stat.S_IWGRP | stat.S_IWOTH))
        with os.scandir(descriptor) as entries:
            child_names = [entry.name for entry in entries]
        for name in child_names:
            try:
                child = os.open(name, open_flags, dir_fd=descriptor)
            except OSError:
                continue
            try:
                walk(child)
            finally:
                os.close(child)

    try:
        cur_fd = os.open(root, open_flags | os.O_DIRECTORY)
    except OSError:
        return
    try:
        root_meta = os.fstat(cur_fd)
        if root_meta.st_uid != uid or (
            stat.S_IMODE(root_meta.st_mode) & (stat.S_IWGRP | stat.S_IWOTH)
        ):
            return
        for part in relative.parts:
            try:
                next_fd = os.open(part, open_flags | os.O_DIRECTORY, dir_fd=cur_fd)
            except OSError:
                return
            os.close(cur_fd)
            cur_fd = next_fd
            if os.fstat(cur_fd).st_uid != uid:
                return
        walk(cur_fd)
    finally:
        os.close(cur_fd)


def _owned_tree(path: Path, uid: int, *, lock_folder: Path, directory: bool = False) -> bool:
    """Recursively reject foreign, writable, linked, or special managed entries."""
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        # A download in another process can finish with a temporary file during the walk.
        return not directory
    if metadata.st_uid != uid:
        return False
    if metadata.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        # Hub download locks carry no model data. Its filelock dependency creates
        # them with group write permission even under a protected directory.
        return (not directory and stat.S_ISREG(metadata.st_mode) and metadata.st_nlink == 1
                and path.suffix == ".lock" and path.is_relative_to(lock_folder)
                and not metadata.st_mode & stat.S_IWOTH)
    if stat.S_ISREG(metadata.st_mode):
        return not directory
    if not stat.S_ISDIR(metadata.st_mode):
        return False
    return all(_owned_tree(child, uid, lock_folder=lock_folder) for child in path.iterdir())


def _missing_weights(
    source: _HubSource, target: Path, folder: Path, files: Mapping[str, int | None] | None = None,
) -> str | None:
    """Apply the same payload check before writing and when trusting a revision."""
    def present(path: Path) -> bool:
        # A local_dir update leaves files deleted upstream in place.
        if files is not None and path.relative_to(target).as_posix() not in files:
            return False
        try:
            info = path.stat()
        except FileNotFoundError:
            return False
        return stat.S_ISREG(info.st_mode) and info.st_size > 0

    if source.filename and not present(folder / source.filename):
        return source.filename
    if source.companion_subfolder:
        companion = f"{source.companion_subfolder}/{source.filename}"
        if not present(target / companion):
            return companion
    for name in source.required_files:
        if not present(target / name):
            return name
    # Whole repositories can have multiple shards or folds. A revision and
    # metadata alone cannot serve a model, even after a successful download.
    if (
        source.revision and not source.filename and not source.required_files
        and not any(
            present(path)
            for path in folder.rglob("*.safetensors")
            if ".cache" not in path.relative_to(folder).parts
        )
    ):
        return "safetensors weights"
    return None


def _complete(
    source: _HubSource, cache: Path, target: Path, folder: Path, *, partial: bool = False,
) -> bool:
    """Whether a managed folder finished downloading the selected revision.

    A bundle downloaded in parts has no marker until all of it is present. With
    ``partial``, each required file then answers with its own recorded commit.
    """
    if not managed_tree_is_private(cache, target):
        return False
    cached_revision = weights_revision(folder)
    if cached_revision is None:
        current = partial and source.revision is not None and all(
            _downloaded_commit(target, name) == source.revision for name in source.required_files
        )
    else:
        current = source.revision is None or cached_revision == source.revision
    if not current or _missing_weights(source, target, folder) is not None:
        return False
    if cached_revision is None:
        return True  # The partial inventory was checked file by file above.
    # Older clients could mark a partial refresh complete. Preserve offline
    # copies without Hub metadata, but reject conflicting records for any
    # selected file, including plans and configuration used with the weights.
    records = target / _DOWNLOAD_RECORDS
    patterns = _allow_patterns(source)
    for record in records.rglob("*.metadata"):
        name = record.relative_to(records).with_suffix("")
        if patterns and not any(fnmatchcase(name.as_posix(), pattern) for pattern in patterns):
            continue
        try:
            with record.open(encoding="utf-8") as stream:
                commit = stream.readline().strip()
        except (OSError, UnicodeError):
            commit = None
        try:
            payload = (target / name).stat()
        except FileNotFoundError:
            payload = None
        except OSError:
            return False
        if payload is not None and stat.S_ISREG(payload.st_mode):
            # Compare commits, not file dates: copying a cache can reset the dates,
            # and the marker is removed before any download changes a file.
            if commit != cached_revision or (name.suffix == ".safetensors" and not payload.st_size):
                return False
        elif name.suffix == ".safetensors" and commit in (None, cached_revision):
            # Deleted shards from older revisions can leave orphan records.
            return False
    # This check takes no lock. An update removes the marker before it changes a file,
    # so the same marker at the end means that no update began during the check.
    return weights_revision(folder) == cached_revision


def _download_record(target: Path, name: str) -> Path:
    """Return where the Hub client records the commit, ETag and date of one file."""
    return target / _DOWNLOAD_RECORDS / f"{name}.metadata"


def _downloaded_commit(target: Path, name: str, *, size: int | None = None) -> str | None:
    """Return the commit the Hub client recorded for one file, unless the file is newer.

    The client replaces a file before its record, so an interrupted update leaves an
    old record. Like the client, allow one second for file time precision.
    """
    record = _download_record(target, name)
    try:
        commit, etag, recorded = record.read_text(encoding="utf-8").splitlines()[:3]
        timestamp = float(recorded)
        payload = (target / name).lstat()
        if not stat.S_ISREG(payload.st_mode) or (size is not None and payload.st_size != size):
            return None
        if name.endswith(".safetensors") and not payload.st_size:
            return None
        if not etag or not math.isfinite(timestamp) or payload.st_mtime > timestamp + 1:
            return None
        return commit
    except (OSError, ValueError):
        return None


def download_weights(repo: str, revision: str, model_dir: Path) -> dict[str, str]:
    """Download a pinned Hub snapshot to the given folder and record its commit.

    Return the absolute model directory, repository, and revision for CLI output.
    """
    if not _REVISION.fullmatch(revision):
        raise InvalidInputError("must be a full 40-character lowercase commit hash")
    from huggingface_hub.utils import httpx

    hub = cast(_Hub, import_module("huggingface_hub"))
    folder = model_dir.expanduser().absolute()
    marker = folder / _REVISION_FILE
    try:
        _, files = _hub_snapshot(hub, repo, revision)
        folder.mkdir(parents=True, exist_ok=True)
        with _download_lock(folder):
            # A failed or interrupted update must not leave the old revision recorded.
            marker.unlink(missing_ok=True)
            # A bundle's model folders can hold markers of their own.
            for nested in {folder / parent for name in files for parent in Path(name).parents}:
                if weights_revision(nested) != revision:
                    (nested / _REVISION_FILE).unlink(missing_ok=True)
            _download_files(hub, repo, revision, folder, files)
            _reject_extra_weights(folder, files, None)
            write_atomic(marker, lambda path: path.write_text(revision + "\n", encoding="utf-8"))
    except (httpx.HTTPError, OSError) as error:
        raise AssetNotReadyError(
            f"Could not download {repo}@{revision}: {error}", hint="Rerun to resume."
        ) from error
    return {"model_dir": folder.as_posix(), "repo": repo, "revision": revision}


def weights_revision(directory: str | Path) -> str | None:
    """Return the folder's recorded Hub commit, or ``None`` without a valid marker.

    This is a local read only. It does not contact the Hub, resolve user paths,
    inspect tensors, or assert checkpoint compatibility.
    """
    try:
        revision = (Path(directory) / _REVISION_FILE).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return None
    return revision if _REVISION.fullmatch(revision) else None


def _weights_hint(model_id: str, filename: str) -> str:
    repo = weights_repo(model_id)
    if repo is None:
        return f"Pass weights_path with a model folder containing {filename}."
    return (
        f"Download {filename} from {repo} on Hugging Face, or omit weights_path "
        f"to download it."
    )


def weights_file(model_id: str, weights_path: str | os.PathLike[str] | None, filename: str) -> Path:
    """Return the absolute path of ``filename`` in the model folder.

    The folder comes from ``model_folder`` (the caller's, or the managed
    download). Symlinks are kept: a Hub-cache link carries the ``.safetensors``
    name that MLX needs, while the blob behind it has no extension.

    Raises:
        AssetNotReadyError: The folder is not ready (see ``model_folder``); the
            file is missing (reason ``missing <path>``); or it is not a
            ``.safetensors`` file (reason ``unconverted <name>``). The hint names
            the model's Hub repository when it has one.
    """
    path = (model_folder(model_id, weights_path) / filename).absolute()
    hint = _weights_hint(model_id, filename)
    if not path.is_file():
        raise AssetNotReadyError(
            f"{filename} not found: {path}", reason=f"missing {path}", hint=hint,
        )
    if path.suffix != ".safetensors":
        raise AssetNotReadyError(
            f"{filename} must be a .safetensors file, got {path.name}",
            reason=f"unconverted {path.name}",
            hint=hint,
        )
    return path


_compiled_isfinite_cache: tuple[int, Callable[[mx.array], mx.array]] | None = None


def _compiled_isfinite(mx_module: object) -> Callable[[mx.array], mx.array]:
    """Cache the shapeless ``mx.isfinite`` graph once per ``mlx.core`` module."""
    global _compiled_isfinite_cache
    if _compiled_isfinite_cache is not None and _compiled_isfinite_cache[0] == id(mx_module):
        return _compiled_isfinite_cache[1]
    import mlx.core as mx

    compiled = mx.compile(mx.isfinite, shapeless=True)
    _compiled_isfinite_cache = (id(mx_module), compiled)
    return compiled


def load_tensors(
    path: Path,
    *,
    model_id: str,
    label: str,
    shapes: Mapping[str, tuple[int, ...]],
    dtypes: Mapping[str, mx.Dtype] | None = None,
) -> dict[str, mx.array]:
    """Load a safetensors file with MLX and check it against the expected inventory.

    The tensor names must equal the keys of ``shapes`` and each tensor must have
    its shape. Each dtype is float32 unless ``dtypes`` names another for that
    tensor. Every floating tensor must be finite; all checks run in one
    ``mx.eval``. MLX is imported here, not at module import.

    Args:
        path: The ``.safetensors`` file, normally from ``weights_file``.
        model_id: Registered model ID, used for the setup hint.
        label: Model name used in error messages.
        shapes: Expected shape of every tensor, by name.
        dtypes: Expected dtype for tensors that are not float32.

    Raises:
        AssetNotReadyError: The file cannot be read or is not a tensor mapping
            (reason ``unreadable <name>``), or its names, shapes, dtypes or
            values differ from the expectation (reason ``mismatched <name>``).
    """
    from medmlx_core.runtime import import_mlx

    runtime = import_mlx()
    import mlx.core as mx

    hint = _weights_hint(model_id, path.name)

    def fail(kind: str, message: str) -> AssetNotReadyError:
        return AssetNotReadyError(
            f"{label} weights {path}: {message}", reason=f"{kind} {path.name}", hint=hint,
        )

    try:
        loaded = mx.load(str(path), format="safetensors")
    except (OSError, RuntimeError, ValueError) as error:
        raise fail("unreadable", f"cannot read: {error}") from error
    if not isinstance(loaded, dict):
        raise fail("unreadable", "not a tensor mapping")
    tensors = {str(name): value for name, value in loaded.items()}
    missing = sorted(shapes.keys() - tensors.keys())
    unexpected = sorted(tensors.keys() - shapes.keys())
    if missing or unexpected:
        raise fail(
            "mismatched",
            f"tensor names differ; missing {missing[:4]}, unexpected {unexpected[:4]} "
            f"({len(missing)} missing, {len(unexpected)} unexpected)",
        )
    overrides = dtypes or {}
    for name, value in tensors.items():
        if tuple(value.shape) != tuple(shapes[name]):
            raise fail(
                "mismatched",
                f"tensor {name} has shape {tuple(value.shape)}, expected {tuple(shapes[name])}",
            )
        expected = overrides.get(name, mx.float32)
        if value.dtype != expected:
            raise fail("mismatched", f"tensor {name} has dtype {value.dtype}, expected {expected}")
    floating = [name for name, value in tensors.items() if mx.issubdtype(value.dtype, mx.floating)]
    if floating:
        # One rank lets all checkpoint shapes share the fused NaN and infinity
        # checks. Keep separate reductions so errors still identify the tensor.
        finite = _compiled_isfinite(mx)
        checks = [mx.all(finite(mx.reshape(tensors[name], (-1,)))) for name in floating]
        runtime.eval(checks)
        for name, check in zip(floating, checks, strict=True):
            if not bool(check.item()):
                raise fail("mismatched", f"tensor {name} has non-finite values")
    return tensors


__all__ = [
    "DownloadProgress",
    "cached_weights",
    "load_tensors",
    "managed_tree_is_private",
    "model_folder",
    "pinned_revision",
    "weights_dir",
    "weights_file",
    "weights_repo",
    "weights_revision",
]
