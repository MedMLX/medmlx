"""Automatic downloads resume safely and completed folders work offline."""

from __future__ import annotations

import fcntl
import os
import shutil
import stat
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fnmatch import fnmatch
from importlib import import_module
from pathlib import Path
from threading import Event
from time import time
from types import SimpleNamespace
from typing import Protocol

import huggingface_hub
import mlx.core as mx
import pytest
from huggingface_hub.hf_api import RepoFile
from huggingface_hub.utils import httpx
from tqdm.auto import tqdm

from medmlx_core import _download_progress
from medmlx_core.errors import AssetNotReadyError
from medmlx_core.typing import MlxRuntime
from medmlx_core.weights import (
    DownloadProgress,
    cached_weights,
    download_weights,
    load_tensors,
    managed_tree_is_private,
    model_folder,
    pinned_revision,
    weights_dir,
    weights_file,
    weights_repo,
    weights_revision,
)

REVISION = "a" * 40
CTMR_REVISION = pinned_revision("mlx-generate-ctmr-mr") or ""
CT_REVISION = CTMR_REVISION
FLEXIBLE_UNET_REVISION = pinned_revision("flexible-unet") or ""

REPRESENTATIVE_BUNDLES = [
    ("mlx-segment-ct", "MedMLX/vista3d-ct-mlx"),
    ("mlx-generate-ctmr-ct", "MedMLX/mlx-generate-ctmr"),
    ("radimagenet-resnet50", "MedMLX/radimagenet-mlx"),
    ("nnunet-autopet", "MedMLX/nnunet-autopet-mlx"),
    ("merlin", "MedMLX/merlin"),
    ("siam", "MedMLX/siam"),
]
BUNDLE_LAYOUTS = {
    "mlx-generate-ctmr-ct": ("ct", "model.safetensors"),
    "mlx-generate-ctmr-mr": ("mr", "model.safetensors"),
    "mlx-generate-ctmr-mr-brain": ("mr-brain", "model.safetensors"),
    "radimagenet-densenet121": ("", "RadImageNet-DenseNet121_notop.safetensors"),
    "radimagenet-inceptionresnetv2": ("", "RadImageNet-IRV2_notop.safetensors"),
    "radimagenet-inceptionv3": ("", "RadImageNet-InceptionV3_notop.safetensors"),
    "radimagenet-resnet50": ("", "RadImageNet-ResNet50_notop.safetensors"),
}
type Download = Callable[..., str]


def test_failed_explicit_download_clears_previous_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / ".medmlx-revision").write_text("b" * 40 + "\n", encoding="utf-8")

    def interrupted(repo_id: str, *, revision: str, local_dir: Path, **_kwargs: object) -> str:
        assert weights_revision(local_dir) is None
        raise httpx.TimeoutException("connection lost")

    hub(monkeypatch, interrupted)
    with pytest.raises(AssetNotReadyError, match="connection lost") as raised:
        download_weights("MedMLX/test-model", REVISION, tmp_path)

    assert raised.value.hint == "Rerun to resume."
    assert weights_revision(tmp_path) is None


@pytest.fixture(autouse=True)
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(tmp_path))
    return tmp_path


@dataclass
class Snapshot:
    names: tuple[str, ...]
    download: Download


def record_file(folder: Path, name: str, revision: str) -> None:
    record = folder / ".cache/huggingface/download" / f"{name}.metadata"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(f"{revision}\netag\n{time()}\n")


def hub(
    monkeypatch: pytest.MonkeyPatch, download: Download | Snapshot, repo: str = "MedMLX/test-model",
    *, revision: str = REVISION, names: tuple[str, ...] = ("model.safetensors",),
    size: int | None = None,
) -> None:
    """Serve one commit and route snapshot downloads to ``download``."""
    resolved = revision
    if isinstance(download, Snapshot):
        names = download.names
        download = download.download
    siblings = [SimpleNamespace(rfilename=name, size=size) for name in names]

    class Hub:
        def model_info(self, requested: str, *, revision: str | None = None,
                       files_metadata: bool = False) -> SimpleNamespace:
            assert requested == repo
            assert revision in (None, resolved)
            return SimpleNamespace(sha=resolved, siblings=siblings)

    monkeypatch.setattr(huggingface_hub, "HfApi", Hub)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)


@pytest.mark.parametrize("refresh", [False, True], ids=["update", "refresh"])
def test_unreachable_hub_never_records_old_files_as_the_pinned_revision(
    cache: Path, monkeypatch: pytest.MonkeyPatch, refresh: bool,
) -> None:
    """The real Hub client returns an existing folder unchanged when it is offline."""
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    folder = cache / "nnunet-autopet" / "MedMLX--nnunet-autopet-mlx"
    folder.mkdir(parents=True)
    (folder / "network.safetensors").write_bytes(b"old weights")
    (folder / ".medmlx-revision").write_text(REVISION)

    with pytest.raises(AssetNotReadyError, match="offline"):
        weights_dir("nnunet-autopet", refresh=refresh)
    with pytest.raises(AssetNotReadyError, match="offline"):
        download_weights("MedMLX/nnunet-autopet-mlx", "b" * 40, folder)

    assert weights_revision(folder) == REVISION


def test_legacy_marker_cannot_override_a_stale_checkpoint_record(
    cache: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = "MedMLX/swin-unetr-mlx"
    pin = pinned_revision("swin-unetr")
    assert pin is not None
    folder = cache / "swin-unetr" / repo.replace("/", "--")
    files("model.safetensors").download(repo, revision=REVISION, local_dir=folder)
    (folder / ".medmlx-revision").write_text(pin)
    assert cached_weights("swin-unetr") is None
    hub(monkeypatch, files("model.safetensors", expected_revision=pin), repo, revision=pin)
    assert weights_dir("swin-unetr") == folder
    assert cached_weights("swin-unetr") == folder


def test_failed_file_request_cannot_relabel_an_old_bundle(
    cache: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = "swin-unetr"
    repo = "MedMLX/swin-unetr-mlx"
    pin = pinned_revision(model)
    assert pin is not None
    folder = cache / model / repo.replace("/", "--")
    files("model.safetensors").download(repo, revision=REVISION, local_dir=folder)
    (folder / ".medmlx-revision").write_text(REVISION)
    # A file request can time out after the listing succeeds. The client
    # returns the cached file and reports success for the rest of the snapshot.
    def incomplete(repo: str, *, revision: str, local_dir: Path, **_kwargs: object) -> str:
        return files("config.json", expected_revision=pin).download(
            repo, revision=revision, local_dir=local_dir,
        )

    hub(monkeypatch, incomplete, repo, revision=pin, names=("config.json", "model.safetensors"))
    with pytest.raises(AssetNotReadyError, match=r"model\.safetensors"):
        weights_dir(model)
    assert cached_weights(model) is None
    with pytest.raises(AssetNotReadyError, match=r"model\.safetensors"):
        download_weights(repo, pin, folder)
    assert weights_revision(folder) is None

    hub(monkeypatch, files("config.json", expected_revision=pin), repo, revision=pin)
    with pytest.raises(AssetNotReadyError, match="Missing safetensors"):
        weights_dir(model)
    assert cached_weights(model) is None


def test_renamed_shards_are_preserved_without_certifying_mixed_weights(
    cache: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = "MedMLX/swin-unetr-mlx"
    folder = cache / "swin-unetr" / repo.replace("/", "--")
    pin = pinned_revision("swin-unetr")
    assert pin is not None
    files("old.safetensors").download(repo, revision=REVISION, local_dir=folder)
    hub(monkeypatch, files("new.safetensors", expected_revision=pin), repo, revision=pin)
    with pytest.raises(AssetNotReadyError, match=r"old\.safetensors"):
        weights_dir("swin-unetr")
    with pytest.raises(AssetNotReadyError, match=r"old\.safetensors"):
        download_weights(repo, pin, folder)
    assert (folder / "old.safetensors").read_text() == "old.safetensors"
    assert weights_revision(folder) is None
    (folder / "old.safetensors").rename(cache / "backup.safetensors")
    assert weights_dir("swin-unetr") == folder
    assert cached_weights("swin-unetr") == folder


@pytest.mark.parametrize("remove", [True, False], ids=["missing", "empty"])
def test_incomplete_recorded_shard_invalidates_offline_cache(
    monkeypatch: pytest.MonkeyPatch, remove: bool,
) -> None:
    hub(monkeypatch, files("first.safetensors", "second.safetensors"))
    folder = weights_dir("test-model")
    assert cached_weights("test-model") == folder
    shard = folder / "first.safetensors"
    if remove:
        shard.unlink()
    else:
        shard.write_bytes(b"")
    assert cached_weights("test-model") is None


def test_shard_recorded_at_another_commit_invalidates_the_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hub(monkeypatch, files("first.safetensors", "second.safetensors"))
    folder = weights_dir("test-model")
    record_file(folder, "first.safetensors", "b" * 40)
    assert cached_weights("test-model") is None
    assert weights_dir("test-model") == folder
    assert cached_weights("test-model") == folder
    # Copies made without the Hub client's records still work offline.
    shutil.rmtree(folder / ".cache")
    assert cached_weights("test-model") == folder


def test_copied_cache_with_new_file_dates_still_works_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``cp -R`` dates every file after the time in its download record."""
    hub(monkeypatch, files("model.safetensors", "config.json"))
    folder = weights_dir("test-model")
    later = time() + 60
    for name in ("model.safetensors", "config.json"):
        os.utime(folder / name, (later, later))
    assert cached_weights("test-model") == folder
    record_file(folder, "config.json", "b" * 40)
    assert cached_weights("test-model") is None


def test_unreadable_record_of_a_deleted_config_does_not_invalidate_the_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hub(monkeypatch, files("model.safetensors", "config.json"))
    folder = weights_dir("test-model")
    records = folder / ".cache/huggingface/download"
    (folder / "config.json").unlink()
    (records / "config.json.metadata").write_bytes(b"\xff")
    assert cached_weights("test-model") == folder
    (records / "model.safetensors.metadata").write_bytes(b"\xff")
    assert cached_weights("test-model") is None


def test_interrupted_explicit_download_clears_the_markers_of_nested_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file replaced before its record still names the older commit."""
    for name in ("ct", "mr", "other"):
        (tmp_path / name).mkdir()
        (tmp_path / name / ".medmlx-revision").write_text("b" * 40)
    (tmp_path / "mr" / ".medmlx-revision").write_text(REVISION)

    def interrupted(*_args: object, **_options: object) -> str:
        (tmp_path / "ct" / "model.safetensors").write_text("new")
        raise httpx.TimeoutException("connection lost")

    hub(monkeypatch, interrupted, names=("ct/model.safetensors", "mr/model.safetensors"))
    with pytest.raises(AssetNotReadyError, match="connection lost"):
        download_weights("MedMLX/test-model", REVISION, tmp_path)
    assert weights_revision(tmp_path / "ct") is None
    # Folders already at this commit, or outside the download, keep their markers.
    assert weights_revision(tmp_path / "mr") == REVISION
    assert weights_revision(tmp_path / "other") == "b" * 40


def test_named_weights_recorded_at_another_commit_invalidate_the_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = "unigradicon.safetensors"
    pin = pinned_revision("unigradicon")
    assert pin is not None
    hub(monkeypatch, files(name, expected_revision=pin),
        "MedMLX/unigradicon-mlx", revision=pin)
    folder = weights_dir("unigradicon")
    (folder / "multigradicon.safetensors").write_bytes(b"other")
    record_file(folder, "multigradicon.safetensors", REVISION)
    assert cached_weights("unigradicon") == folder
    record_file(folder, name, REVISION)
    assert cached_weights("unigradicon") is None


def test_current_commit_does_not_certify_truncated_weights(
    cache: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    hub(monkeypatch, files("model.safetensors"), size=8192)
    with pytest.raises(AssetNotReadyError, match=r"model\.safetensors"):
        weights_dir("test-model")
    assert weights_revision(cache / "test-model") is None


@pytest.mark.parametrize("content", [b"", b"mod"], ids=["empty", "truncated"])
def test_retry_replaces_a_file_that_a_crash_cut_short(
    cache: Path, monkeypatch: pytest.MonkeyPatch, content: bytes,
) -> None:
    """The Hub client keeps any file whose record has the requested commit."""
    name = "model.safetensors"

    def download(repo: str, *, revision: str, local_dir: Path, **_kwargs: object) -> str:
        record = local_dir / ".cache/huggingface/download" / f"{name}.metadata"
        if not (record.is_file() and record.read_text().startswith(revision)):
            files(name).download(repo, revision=revision, local_dir=local_dir)
        return str(local_dir)

    hub(monkeypatch, download, size=len(name))
    folder = cache / "test-model"
    files(name).download("MedMLX/test-model", revision=REVISION, local_dir=folder)
    (folder / name).write_bytes(content)
    assert weights_dir("test-model") == folder
    assert (folder / name).read_text() == name


def test_file_deleted_upstream_does_not_invalidate_the_updated_cache(
    cache: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An update leaves the deleted file and its older record in the folder."""
    repo, pin = "MedMLX/swin-unetr-mlx", pinned_revision("swin-unetr")
    assert pin is not None
    folder = cache / "swin-unetr" / repo.replace("/", "--")
    files("model.safetensors", "notes.md").download(repo, revision=REVISION, local_dir=folder)
    (folder / ".medmlx-revision").write_text(REVISION)
    hub(monkeypatch, files("model.safetensors", expected_revision=pin), repo, revision=pin)
    assert weights_dir("swin-unetr") == folder
    assert cached_weights("swin-unetr") == folder
    assert (folder / "notes.md").is_file()


def test_complete_cache_works_on_read_only_storage(
    cache: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    hub(monkeypatch, files("model.safetensors"))
    folder = weights_dir("test-model")
    lock = cache / ".locks/test-model.lock"
    lock.chmod(0o400)
    lock.parent.chmod(0o500)
    cache.chmod(0o500)
    try:
        assert weights_dir("test-model") == folder
    finally:
        cache.chmod(0o700)
        lock.parent.chmod(0o700)


def test_update_that_starts_during_the_cache_check_is_not_reused(
    cache: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A replaced checkpoint still has its old record until the Hub client rewrites it."""
    hub(monkeypatch, files("model.safetensors"))
    folder = weights_dir("test-model")
    assert folder.is_relative_to(cache)

    def update_starts(*_arguments: object) -> None:
        (folder / ".medmlx-revision").unlink()
        (folder / "model.safetensors").write_text("newer")

    monkeypatch.setattr("medmlx_core.weights._missing_weights", update_starts)
    assert cached_weights("test-model") is None


def test_privacy_check_allows_temporary_files_to_disappear(tmp_path: Path) -> None:
    """Another process can finish with a temporary download file while the folder is checked."""
    folder = tmp_path / "model"
    folder.mkdir()
    stop = Event()

    def download() -> None:
        while not stop.is_set():
            temporary = folder / "download.incomplete"
            temporary.touch()
            temporary.unlink()

    with ThreadPoolExecutor(max_workers=1) as pool:
        writer = pool.submit(download)
        try:
            checks = [managed_tree_is_private(tmp_path, folder) for _ in range(2000)]
        finally:
            stop.set()
        writer.result()
    assert all(checks)


@pytest.mark.parametrize("managed", [True, False])
def test_both_downloaders_hold_the_destination_lock(
    cache: Path, monkeypatch: pytest.MonkeyPatch, managed: bool,
) -> None:
    def check_lock(repo: str, *, revision: str, local_dir: Path, **kwargs: object) -> str:
        descriptor = os.open(local_dir, os.O_RDONLY)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(descriptor)
        return files("model.safetensors").download(repo, revision=revision, local_dir=local_dir)

    hub(monkeypatch, check_lock)
    if managed:
        weights_dir("test-model")
    else:
        download_weights("MedMLX/test-model", REVISION, cache / "test-model")


def test_cache_from_another_commit_is_updated_to_the_pin(
    cache: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_id, repo = "nnunet-autopet", "MedMLX/nnunet-autopet-mlx"
    pinned = pinned_revision(model_id) or ""
    folder = cache / model_id / repo.replace("/", "--")
    folder.mkdir(parents=True)
    (folder / "network.safetensors").write_bytes(b"old weights")
    (folder / ".medmlx-revision").write_text(REVISION)

    def download(repo_id: str, *, revision: str, local_dir: Path, **_kwargs: object) -> str:
        assert (repo_id, revision) == (repo, pinned)
        assert weights_revision(local_dir) is None
        (local_dir / "network.safetensors").write_bytes(b"new weights")
        record_file(local_dir, "network.safetensors", revision)
        return str(local_dir)

    hub(monkeypatch, download, repo, revision=pinned, names=("network.safetensors",))
    assert cached_weights(model_id) is None
    assert weights_dir(model_id) == folder
    assert (folder / "network.safetensors").read_bytes() == b"new weights"
    assert weights_revision(folder) == pinned
    assert cached_weights(model_id) == folder


def files(
    *names: str, calls: list[bool] | None = None, expected_revision: str = REVISION,
) -> Snapshot:
    """Write each named file that the requested allow patterns select."""

    def download(repo: str, *, revision: str, local_dir: Path, force_download: bool = False,
                 allow_patterns: list[str] | None = None,
                 tqdm_class: type[object] | None = None) -> str:
        assert revision == expected_revision
        if calls is not None:
            calls.append(force_download)
        local_dir.mkdir(parents=True, exist_ok=True)
        for name in names:
            if allow_patterns is None or any(fnmatch(name, pattern) for pattern in allow_patterns):
                (local_dir / name).parent.mkdir(parents=True, exist_ok=True)
                (local_dir / name).write_text(name)
                record_file(local_dir, name, revision)
        return str(local_dir)

    return Snapshot(names, download)


def test_download_uses_the_published_repository_and_keeps_other_revisions(
    cache: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    old_folder = cache / "flexible-unet"
    old_folder.mkdir()
    (old_folder / ".medmlx-revision").write_text("b" * 40)
    hub(monkeypatch, files("flexibleunet.safetensors", expected_revision=FLEXIBLE_UNET_REVISION),
        "MedMLX/flexible-unet-effnetb2-mlx", revision=FLEXIBLE_UNET_REVISION)
    folder = weights_dir("flexible-unet")
    assert folder != old_folder and (folder / "flexibleunet.safetensors").is_file()
    assert weights_revision(folder) == FLEXIBLE_UNET_REVISION
    assert weights_revision(old_folder) == "b" * 40


def test_nested_generation_bundle_returns_its_variant_folder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hub(monkeypatch, files("mr/model.safetensors", expected_revision=CTMR_REVISION),
        "MedMLX/mlx-generate-ctmr", revision=CTMR_REVISION)
    folder = weights_dir("mlx-generate-ctmr-mr")
    assert folder.name == "mr" and (folder / "model.safetensors").is_file()
    assert weights_revision(folder) == CTMR_REVISION


def test_ct_download_includes_separate_mask_bundle_for_offline_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = ("config.json", "ct/model.safetensors", "ct/configs/label_dict_124_to_132.json",
             "mask/model.safetensors", "mr/model.safetensors")
    hub(monkeypatch, files(*names, expected_revision=CT_REVISION),
        "MedMLX/mlx-generate-ctmr", revision=CT_REVISION)
    ct = weights_dir("mlx-generate-ctmr-ct")
    assert (ct / "model.safetensors").is_file()
    # Learned paired CT reads its label remap from the managed download, and root
    # config.json stays in the allowlist so Hub download telemetry counts subset fetches.
    assert (ct.parent / "config.json").is_file()
    assert (ct / "configs" / "label_dict_124_to_132.json").is_file()
    assert (ct.parent / "mask" / "model.safetensors").is_file()
    assert not (ct.parent / "mr" / "model.safetensors").exists()
    # Older caches may contain a completion marker for CT alone.
    (ct.parent / "mask" / "model.safetensors").unlink()
    assert weights_dir("mlx-generate-ctmr-ct") == ct
    assert (ct.parent / "mask" / "model.safetensors").is_file()


@pytest.mark.parametrize(("model_id", "task", "dataset", "variant"), [
    (
        "nnunet-aortaseg2024", "aortaseg2024", "Dataset021_CTAAorta",
        "nnUNetTrainerNoMirroring__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-hepaticvessel", "msd-hepaticvessel", "Dataset008_HepaticVessel",
        "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-veela", "veela", "Dataset164_VEELA2025",
        "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-atlas2023-liver", "atlas2023-liver", "Dataset097_atlas_bourgogne",
        "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-panorama", "panorama", "Dataset147_PANORAMA",
        "nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    (
        "nnunet-kits2023", "kits2023", "Dataset220_KiTS2023",
        "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-kipa2022", "kipa2022", "Dataset104_kipa22",
        "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-topcow2024", "topcow2024", "Dataset244_TopCoW24",
        "nnUNetTrainer_onlyMirror01__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-parse2022", "parse2022", "Dataset110_Parse22",
        "nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    (
        "nnunet-spider", "spider", "Dataset116_spider",
        "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-mnms", "mnms", "Dataset101_MnMs1_SA",
        "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-imagecas", "imagecas", "Dataset175_ImageCAS",
        "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-isles2022", "isles2022", "Dataset059_ISLES2022",
        "nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    (
        "nnunet-mama-mia", "mama-mia", "Dataset094_MAMA_MIA",
        "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-adrenal-acc-ki67", "adrenal-acc-ki67", "Dataset138_Adrenal-ACC-Ki67-Seg",
        "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-aeropath", "aeropath", "Dataset026_AeroPath",
        "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-atm2022", "atm2022", "Dataset095_ATM2022",
        "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-brain-mets-lung-mri", "brain-mets-lung-mri",
        "Dataset326_Brain-Mets-Lung-MRI-Path-Segs",
        "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-brats2024-gli", "brats2024-gli", "Dataset226_BraTS2024-BraTS-GLI",
        "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-brats2024-men-rt", "brats2024-men-rt", "Dataset086_BraTS2024_Task03_Meningioma",
        "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-brats2024-met", "brats2024-met", "Dataset087_BraTS2024_Task04_BrainMetastases",
        "nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    (
        "nnunet-cc-tumor-heterogeneity", "cc-tumor-heterogeneity",
        "Dataset098_cc_tumor_heterogeneity",
        "nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    (
        "nnunet-cirrmri600", "cirrmri600", "Dataset197_LiverCirrMRI",
        "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-crossmoda2022-cet1", "crossmoda2022-cet1", "Dataset206_crossmoda22_sourceseq",
        "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-emidec", "emidec", "Dataset102_emidec",
        "nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    (
        "nnunet-fedbca", "fedbca", "Dataset277_BladderCancerMRI_semantic",
        "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-lidc-idri", "lidc-idri", "Dataset237_LIDC",
        "nnUNetTrainerDiceCELoss_noSmooth__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-lld-mmri", "lld-mmri", "Dataset167_LLD_MMRI",
        "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-mre-bowel", "mre-bowel", "Dataset146_MRE_Bowel",
        "nnUNetTrainer_onlyMirror01__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-msd-colon", "msd-colon", "Dataset010_Colon",
        "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-msd-hippocampus", "msd-hippocampus", "Dataset004_Hippocampus",
        "nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    (
        "nnunet-msd-lung", "msd-lung", "Dataset006_Lung",
        "nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    (
        "nnunet-msd-prostate", "msd-prostate", "Dataset005_Prostate",
        "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-nci-isbi2013", "nci-isbi2013", "Dataset083_NCI-ISBI_prostate",
        "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-pddca", "pddca", "Dataset111_PDDCA",
        "nnUNetTrainer_onlyMirror01__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-ribfrac", "ribfrac", "Dataset015_RibFrac",
        "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-soft-tissue-sarcoma", "soft-tissue-sarcoma", "Dataset115_soft-tissue-sarcoma-mr",
        "nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    (
        "nnunet-tom500", "tom500", "Dataset152_TOM500",
        "nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    (
        "nnunet-toothfairy2", "toothfairy2", "Dataset119_ToothFairy2_All",
        "nnUNetTrainer_onlyMirror01_DASegOrd0__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-trials2025-task3", "trials2025-task3", "Dataset372_TriALS_Task3_all_phases",
        "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-wmh2017", "wmh2017", "Dataset080_WMHSegChallenge",
        "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-acdc", "acdc", "Dataset027_ACDC",
        "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-aiib2023", "aiib2023", "Dataset168_AIIB23",
        "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-amos2022", "amos2022", "Dataset223_AMOS2022postChallenge",
        "nnUNetTrainer_onlyMirror01__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-atlas2022-stroke", "atlas2022-stroke", "Dataset207_Atlas22",
        "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-atriaseg2018", "atriaseg2018", "Dataset068_AtriaSeg2018",
        "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-autopet2023", "autopet2023", "Dataset221_AutoPETII_2023",
        "nnUNetTrainerDiceCELoss_noSmooth__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-brats2024-africa", "brats2024-africa", "Dataset085_BraTS2024_Task02_Africa",
        "nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    (
        "nnunet-brats2024-goat", "brats2024-goat", "Dataset089_BraTS2024_Task06_Generalizability",
        "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-brats2024-ped", "brats2024-ped", "Dataset088_BraTS2024_Task05_Pediatric",
        "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-btcv", "btcv", "Dataset017_AbdominalOrganSegmentation",
        "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-care2025-whs", "care2025-whs", "Dataset173_CARE2025_WHS",
        "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-chaos-mri", "chaos-mri", "Dataset047_CHAOS_Task_3_5_Variant2_new",
        "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-covid-19-20", "covid-19-20", "Dataset054_Covid-19-20_v2",
        "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-ctspine1k", "ctspine1k", "Dataset210_CTSpine1k",
        "nnUNetTrainer_SV__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-curvas", "curvas", "Dataset100_CURVAS",
        "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-duke-liver", "duke-liver", "Dataset025_DukeLiverDatasetv2",
        "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-enhance-pet-1-6k-ct", "enhance-pet-1-6k-ct", "Dataset302_Enhance-PET-1_6k_CT",
        "nnUNetTrainer__nnUNetPlans_torchres__3d_fullres",
    ),
    (
        "nnunet-flare2022", "flare2022", "Dataset650_FLARE2022",
        "nnUNetTrainer_onlyMirror01__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-hanseg-ct", "hanseg-ct", "Dataset702_HanSeg_ct",
        "nnUNetTrainer_onlyMirror01_SV__nnUNetPlans__3d_fullres",
    ),
    (
        "nnunet-kits2019", "kits2019", "Dataset064_KiTS_labelsFixed",
        "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-kits2021", "kits2021", "Dataset135_KiTS2021",
        "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-mouse-tumor-ct", "mouse-tumor-ct", "Dataset081_MouseTumorCT",
        "nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    (
        "nnunet-mrbrains2018", "mrbrains2018", "Dataset105_mrbrains18",
        "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-msd-braintumour", "msd-braintumour", "Dataset001_BrainTumour",
        "nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    (
        "nnunet-msd-heart", "msd-heart", "Dataset002_Heart",
        "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-msd-spleen", "msd-spleen", "Dataset009_Spleen",
        "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-nih-pancreas-ct", "nih-pancreas-ct", "Dataset062_NIHPancreas",
        "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-nsclc-radiomics", "nsclc-radiomics", "Dataset874_NSCLC_Radiomics",
        "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-promise12", "promise12", "Dataset024_Promise",
        "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-segthor", "segthor", "Dataset055_SegTHOR",
        "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
    ),
    (
        "nnunet-toothfairy3", "toothfairy3", "Dataset192_ToothFairy3",
        "nnUNetTrainer_onlyMirror01_DASegOrd0__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-upenn-gbm", "upenn-gbm", "Dataset122_UPENN-GBM_unstripped",
        "nnUNetTrainer__nnUNetPlans__3d_fullres",
    ),
    (
        "nnunet-verse2019", "verse2019", "Dataset078_VerSe2019",
        "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-verse2020", "verse2020", "Dataset079_VerSe2020",
        "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
    ),
    (
        "nnunet-word", "word", "Dataset654_word",
        "nnUNetTrainer_onlyMirror01__nnUNetResEncUNetLPlans__3d_fullres",
    ),
])
def test_nnunet_hub_selects_only_the_named_full_training_checkpoint(
    cache: Path, monkeypatch: pytest.MonkeyPatch,
    model_id: str, task: str, dataset: str, variant: str,
) -> None:
    pinned = pinned_revision(model_id)
    assert pinned is not None
    repo = f"MIC-DKFZ/nnUNet_{task}"
    prefix = f"{dataset}/{variant}"
    checkpoint = "fold_all/checkpoint_final.safetensors"
    required = ["plans.json", "dataset.json", checkpoint]
    calls: list[bool] = []
    hub(monkeypatch, files(
        *(f"{prefix}/{item}" for item in required),
        f"{prefix}/fold_0/checkpoint_final.safetensors",
        f"{dataset}/nnUNetTrainer__nnUNetResEncUNetXLPlans__3d_fullres/{checkpoint}",
        calls=calls, expected_revision=pinned,
    ), repo, revision=pinned)
    folder = weights_dir(model_id)
    assert folder == cache / model_id / repo.replace("/", "--") / prefix
    assert all((folder / item).is_file() for item in required)
    assert list(cache.rglob("*.safetensors")) == [folder / checkpoint]
    assert weights_revision(folder) == pinned
    assert weights_dir(model_id) == folder
    assert calls == [False]
    target = cache / model_id / repo.replace("/", "--")
    record_file(target, f"{prefix}/plans.json", REVISION)
    assert cached_weights(model_id) is None
    record_file(target, f"{prefix}/plans.json", pinned)
    assert cached_weights(model_id) == folder
    (folder / checkpoint).unlink()
    assert cached_weights(model_id) is None


@pytest.mark.parametrize("name", ["plans.json", "dataset.json"])
def test_nnunet_checkpoint_needs_its_metadata(
    monkeypatch: pytest.MonkeyPatch, name: str,
) -> None:
    model = "nnunet-acdc"
    pin = pinned_revision(model)
    assert pin is not None
    repo = "MIC-DKFZ/nnUNet_acdc"
    prefix = "Dataset027_ACDC/nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres"
    names = [f"{prefix}/{item}" for item in (
        "dataset.json", "plans.json", "fold_all/checkpoint_final.safetensors",
    )]
    hub(monkeypatch, files(*names, expected_revision=pin), repo, revision=pin)
    folder = weights_dir(model)
    (folder / name).unlink()
    assert cached_weights(model) is None

    names.remove(f"{prefix}/{name}")
    hub(monkeypatch, files(*names, expected_revision=pin), repo, revision=pin)
    with pytest.raises(AssetNotReadyError, match=name):
        weights_dir(model)
    assert weights_revision(folder) is None


def test_merlin_and_siam_use_exact_pinned_revisions() -> None:
    expected = [
        ("merlin", "MedMLX/merlin", "d2fbc0daf032abf4bfabeef974ddf0459b67a029"),
        ("siam", "MedMLX/siam", "43c680354278888fd96b6ba7479522a60b468f8c"),
    ]
    for model_id, repo, expected_pin in expected:
        assert weights_repo(model_id) == repo
        assert pinned_revision(model_id) == expected_pin


def test_siam_v4_selective_allow_patterns_and_offline_reuse(
    cache: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pinned = pinned_revision("siam-v4")
    assert pinned == "e8f482dbae230d2b7276cfd1f9ec5942cb6ab781"
    assert weights_repo("siam-v4") == "RomainValabregue/siam-model-v04"
    tissue = (
        "Dataset782_Ano4DS_vAllen_nolesP2/"
        "nnUNetTrainerNoDA__nnUNetResEncUNetLPlans__3d_lowres/fold_0/checkpoint_final.safetensors"
    )
    region = (
        "regions/Dataset7824_reg_GM_allen_P4/"
        "nnUNetTrainerNoDA__nnUNetResEncUNetLPlans__3d_fullres/fold_0/checkpoint_final.safetensors"
    )
    calls: list[bool] = []
    hub(
        monkeypatch,
        files("config.json", tissue, region, calls=calls, expected_revision=pinned),
        "RomainValabregue/siam-model-v04",
        revision=pinned,
    )
    folder = weights_dir("siam-v4")
    assert folder == cache / "siam-v4" / "RomainValabregue--siam-model-v04"
    assert (folder / "config.json").is_file()
    assert (folder / tissue).is_file()
    assert not (folder / region).exists()
    assert weights_revision(folder) == pinned
    assert calls == [False]

    def unexpected(*_args: object, **_kwargs: object) -> str:
        pytest.fail("A completed selective cache must stay usable offline")

    monkeypatch.setattr(huggingface_hub, "HfApi", unexpected)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", unexpected)
    assert cached_weights("siam-v4") == folder
    assert weights_dir("siam-v4") == folder


_TS_PIN = "08028519c8f6e74feb31fe029521d7a65bed0af1"
_TS_REPO = "MedMLX/totalsegmentator-mlx"


def ts_files(*folders: str) -> list[str]:
    """Name the files each published TotalSegmentator model folder holds."""
    return [f"{folder}/{name}" for folder in folders for name in (
        "conversion.json", "dataset.json", "plans.json",
        "fold_0/checkpoint_final/state.json", "fold_0/checkpoint_final/weights.safetensors",
    )]


@pytest.mark.parametrize(("model_id", "folders"), [
    ("totalsegmentator", ("291", "292", "293", "294", "295", "297", "298", "300")),
    ("totalsegmentator-mr", ("850", "851", "852", "853")),
    ("totalsegmentator-liver-segments", ("570", "298")),
    ("totalsegmentator-liver-segments-mr", ("576", "852")),
    ("totalsegmentator-liver-lesions", ("591", "297")),
    ("totalsegmentator-liver-lesions-mr", ("589", "852")),
    ("totalsegmentator-cerebral-bleed", ("150", "298")),
    ("totalsegmentator-pleural-effusion", ("315", "298")),
    ("totalsegmentator-vertebrae-mr", ("756",)),
    ("totalsegmentator-kidney-cysts", ("789", "298")),
    ("totalsegmentator-trunk-cavities", ("343",)),
    ("totalsegmentator-body", ("299", "300")),
    ("totalsegmentator-body-mr", ("597", "598")),
    ("totalsegmentator-lung-vessels", ("117", "297")),
    ("totalsegmentator-lung-nodules", ("913", "298")),
    ("totalsegmentator-head-glands-cavities", ("775", "298")),
    ("totalsegmentator-head-muscles", ("777", "298")),
    ("totalsegmentator-headneck-bones-vessels", ("776", "298")),
    ("totalsegmentator-headneck-muscles", ("778", "779", "298")),
    ("totalsegmentator-oculomotor-muscles", ("351", "298")),
    ("totalsegmentator-craniofacial-structures", ("115", "298")),
    ("totalsegmentator-abdominal-muscles", ("952", "300")),
    ("totalsegmentator-ventricle-parts", ("552", "298")),
    ("totalsegmentator-hip-implant", ("260", "298")),
    ("totalsegmentator-breasts", ("527",)),
    ("totalsegmentator-vertebrae-body", ("305",)),
    ("totalsegmentator-teeth", ("113", "115", "298")),
])
def test_totalsegmentator_subtask_selects_only_its_folders(
    cache: Path, monkeypatch: pytest.MonkeyPatch,
    model_id: str, folders: tuple[str, ...],
) -> None:
    expected_pin = _TS_PIN
    assert pinned_revision(model_id) == expected_pin
    assert weights_repo(model_id) == "MedMLX/totalsegmentator-mlx"
    required = ts_files(*folders)
    other = "850" if model_id == "totalsegmentator" else "291"
    unrelated = f"{other}/fold_0/checkpoint_final/weights.safetensors"
    calls: list[bool] = []
    hub(
        monkeypatch,
        files("config.json", "LICENSE", "NOTICE", *required, unrelated,
              calls=calls, expected_revision=expected_pin),
        "MedMLX/totalsegmentator-mlx",
        revision=expected_pin,
    )
    folder = weights_dir(model_id)
    assert all((folder / item).is_file() for item in required)
    assert not (folder / unrelated).exists()
    assert weights_revision(folder) == expected_pin
    assert calls == [False]
    assert cached_weights(model_id) == folder
    (folder / required[-1]).write_bytes(b"")
    assert cached_weights(model_id) is None
    (folder / required[-1]).unlink()
    assert cached_weights(model_id) is None


def test_bundle_folders_download_once_each_and_complete_the_bundle(
    cache: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_id, everything = "totalsegmentator-liver-segments", ts_files("570", "298")
    calls: list[bool] = []
    hub(monkeypatch, files(*everything, calls=calls, expected_revision=_TS_PIN), _TS_REPO,
        revision=_TS_PIN)
    folder = weights_dir(model_id, folders=["298"])
    assert [name for name in everything if (folder / name).is_file()] == ts_files("298")
    assert cached_weights(model_id, folders=["298"]) == folder
    assert model_folder(model_id, None, folders=["298"]) == folder
    assert calls == [False]
    # Part of a bundle must never pass for all of it.
    assert weights_revision(folder) is None
    assert cached_weights(model_id) is None
    assert cached_weights(model_id, folders=["570"]) is None

    assert weights_dir(model_id, folders=["570"]) == folder
    assert calls == [False, False]
    assert weights_revision(folder) == _TS_PIN
    assert cached_weights(model_id) == folder


@pytest.mark.parametrize("name", ts_files("298"))
def test_bundle_folder_needs_every_file(
    monkeypatch: pytest.MonkeyPatch, name: str,
) -> None:
    model_id = "totalsegmentator-liver-segments"
    hub(monkeypatch, files(*ts_files("298"), expected_revision=_TS_PIN), _TS_REPO, revision=_TS_PIN)
    folder = weights_dir(model_id, folders=["298"])
    (folder / name).unlink()
    assert cached_weights(model_id, folders=["298"]) is None


def test_updating_one_bundle_folder_does_not_certify_the_older_ones(
    cache: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_id = "totalsegmentator-liver-segments"
    everything = ts_files("570", "298")
    folder = cache / model_id / _TS_REPO.replace("/", "--")
    files(*everything).download(_TS_REPO, revision=REVISION, local_dir=folder)
    (folder / ".medmlx-revision").write_text(REVISION)
    assert cached_weights(model_id, folders=["298"]) is None

    hub(monkeypatch, files(*everything, expected_revision=_TS_PIN), _TS_REPO, revision=_TS_PIN)
    assert weights_dir(model_id, folders=["298"]) == folder
    assert cached_weights(model_id, folders=["298"]) == folder
    assert cached_weights(model_id, folders=["570"]) is None
    assert cached_weights(model_id) is None


def test_bundle_folder_rejects_a_file_newer_than_its_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An update interrupted between a file and its record leaves the old commit."""
    model_id = "totalsegmentator-liver-segments"
    hub(monkeypatch, files(*ts_files("298"), expected_revision=_TS_PIN), _TS_REPO, revision=_TS_PIN)
    folder = weights_dir(model_id, folders=["298"])
    weights = folder / ts_files("298")[-1]
    later = weights.stat().st_mtime + 60
    os.utime(weights, (later, later))
    assert cached_weights(model_id, folders=["298"]) is None


def test_bundle_folder_left_unchanged_by_the_hub_is_not_the_new_commit(
    cache: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Hub client returns existing files without an error when a connection drops."""
    model_id = "totalsegmentator-liver-segments"
    folder = cache / model_id / _TS_REPO.replace("/", "--")
    files(*ts_files("298")).download(_TS_REPO, revision=REVISION, local_dir=folder)

    def unchanged(*_args: object, **_options: object) -> str:
        return str(folder)

    hub(monkeypatch, unchanged, _TS_REPO, revision=_TS_PIN, names=tuple(ts_files("298")))
    with pytest.raises(AssetNotReadyError, match="not downloaded"):
        weights_dir(model_id, folders=["298"])
    assert cached_weights(model_id, folders=["298"]) is None


def test_complete_bundle_serves_any_of_its_folders_offline(cache: Path) -> None:
    model_id = "totalsegmentator-liver-segments"
    folder = cache / model_id / _TS_REPO.replace("/", "--")
    for name in ts_files("570", "298"):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(name)
    (folder / ".medmlx-revision").write_text(_TS_PIN)
    assert weights_dir(model_id, folders=["298"]) == folder


@pytest.mark.parametrize(("model_id", "folders"), [
    ("totalsegmentator-liver-segments", ["291"]),
    ("totalsegmentator-liver-segments", []),
    ("totalsegmentator-liver-segments", "298"),
    ("mlx-segment-ct", ["298"]),
    ("siam-v4", ["Dataset782_Ano4DS_vAllen_nolesP2"]),
])
def test_unknown_bundle_folders_are_refused(model_id: str, folders: list[str]) -> None:
    with pytest.raises(ValueError, match="no separate model folders"):
        cached_weights(model_id, folders=folders)
    with pytest.raises(ValueError, match="no separate model folders"):
        weights_dir(model_id, folders=folders)


def test_missing_selected_variant_is_not_marked_complete(
    cache: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    hub(monkeypatch, files("README.md", expected_revision=CTMR_REVISION),
        "MedMLX/mlx-generate-ctmr", revision=CTMR_REVISION)
    with pytest.raises(AssetNotReadyError, match=r"Missing model\.safetensors"):
        weights_dir("mlx-generate-ctmr-mr")
    assert not list(cache.rglob(".medmlx-revision"))


def test_missing_automatic_source_requests_local_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(tmp_path / "unused"))
    with pytest.raises(AssetNotReadyError):
        weights_dir("mrsegmentator")
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize(("model_id", "repo"), REPRESENTATIVE_BUNDLES)
def test_registered_bundles_use_release_pins_and_reuse_completed_caches_offline(
    cache: Path, monkeypatch: pytest.MonkeyPatch, model_id: str, repo: str,
) -> None:
    pinned = pinned_revision(model_id)
    assert pinned is not None and len(pinned) == 40
    assert weights_repo(model_id) == repo
    target = cache / model_id
    if repo.lower() != f"medmlx/{model_id}":
        target /= repo.replace("/", "--")
    subfolder, filename = BUNDLE_LAYOUTS.get(model_id, ("", "network.safetensors"))
    folder = target / subfolder
    folder.mkdir(parents=True)
    marker = folder / ".medmlx-revision"
    marker.write_text(REVISION)
    assert cached_weights(model_id) is None
    names = [(Path(subfolder) / filename).as_posix()]
    if model_id == "mlx-generate-ctmr-ct":
        names.append("mask/model.safetensors")
    calls: list[bool] = []
    hub(monkeypatch, files(*names, calls=calls, expected_revision=pinned), repo, revision=pinned)
    assert weights_dir(model_id) == folder
    assert (folder / filename).is_file()
    assert marker.read_text() == pinned + "\n"
    assert calls == [False]

    def unexpected(*_args: object, **_kwargs: object) -> str:
        pytest.fail("A completed cache at the pinned commit must remain usable offline")

    monkeypatch.setattr(huggingface_hub, "HfApi", unexpected)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", unexpected)
    assert cached_weights(model_id) == folder
    assert weights_dir(model_id) == folder
    assert marker.read_text() == pinned + "\n"


def test_reason_ct_bf16_cache_needs_every_file_and_leaves_the_fp32_entry_alone(
    cache: Path,
) -> None:
    # Published mlx-reason-ct releases refuse BF16 shards, so their entry must not move.
    assert weights_repo("mlx-reason-ct") == "MedMLX/MLX-Reason-CT"
    assert pinned_revision("mlx-reason-ct") == "e76cd726e3b355e6d0fc6981810d35d89327d26e"
    folder = cache / "mlx-reason-ct-bf16"
    names = [
        "config.json", "generation_config.json", "chat_template.jinja", "tokenizer.json",
        "image_processor_3d/preprocessor_config.json",
        *(f"mlx/{name}.safetensors" for name in (
            "vision", "embedding", "norm", *(f"layer_{index:02d}" for index in range(32)),
        )),
    ]
    for name in names:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(name)
    (folder / ".medmlx-revision").write_text(f"{pinned_revision('mlx-reason-ct-bf16')}\n")
    assert cached_weights("mlx-reason-ct-bf16") == folder
    for name in names:
        (folder / name).write_bytes(b"")
        assert cached_weights("mlx-reason-ct-bf16") is None, name
        (folder / name).write_text(name)


def test_complete_folder_downloaded_once_then_usable_offline(
    cache: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[bool] = []
    hub(monkeypatch, files("model.safetensors", "CLIP_LICENSE", calls=calls))
    folder = weights_dir("test-model")
    assert folder == cache / "test-model"
    assert (folder / "CLIP_LICENSE").read_text() == "CLIP_LICENSE"
    assert not (folder / "model.safetensors").is_symlink()
    assert weights_revision(folder) == REVISION

    def offline() -> None:
        pytest.fail("A completed cache must not need network access")

    monkeypatch.setattr(huggingface_hub, "HfApi", offline)
    assert weights_dir("test-model") == folder
    assert len(calls) == 1


def test_interruption_resumes_partial_download_without_marking_it_complete(
    cache: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def download(repo: str, *, revision: str, local_dir: Path, force_download: bool = False,
                 allow_patterns: list[str] | None = None,
                 tqdm_class: type[object] | None = None) -> str:
        calls.append(repo)
        local_dir.mkdir(exist_ok=True)
        (local_dir / "first.safetensors").write_bytes(b"downloaded")
        record_file(local_dir, "first.safetensors", revision)
        if len(calls) == 1:
            raise KeyboardInterrupt
        assert (local_dir / "first.safetensors").read_bytes() == b"downloaded"
        (local_dir / "second.safetensors").write_bytes(b"resumed")
        record_file(local_dir, "second.safetensors", revision)
        return str(local_dir)

    hub(monkeypatch, download, names=("first.safetensors", "second.safetensors"))
    with pytest.raises(KeyboardInterrupt):
        weights_dir("test-model")
    assert weights_revision(cache / "test-model") is None
    folder = weights_dir("test-model")
    assert (folder / "second.safetensors").read_bytes() == b"resumed"
    assert weights_revision(folder) == REVISION
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("error", "reported"),
    [(OSError("connection interrupted"), AssetNotReadyError),
     (httpx.TimeoutException("timeout"), AssetNotReadyError),
     (ValueError("invalid download parameters"), ValueError)],
    ids=["connection", "timeout", "unexpected"],
)
def test_failed_download_leaves_no_completed_cache(
    cache: Path, monkeypatch: pytest.MonkeyPatch, error: Exception, reported: type[Exception],
) -> None:
    """Connectivity failures become retryable asset errors; other errors are not disguised."""

    def failed(repo: str, *, revision: str, local_dir: Path, force_download: bool = False,
               allow_patterns: list[str] | None = None,
               tqdm_class: type[object] | None = None) -> str:
        raise error

    hub(monkeypatch, failed)
    with pytest.raises(reported):
        weights_dir("test-model")
    assert weights_revision(cache / "test-model") is None


def test_concurrent_first_use_shares_one_download(
    cache: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[bool] = []
    hub(monkeypatch, files("model.safetensors", calls=calls))
    with ThreadPoolExecutor(max_workers=2) as pool:
        folders = list(pool.map(weights_dir, ["test-model", "test-model"]))
    assert folders == [cache / "test-model"] * 2
    assert len(calls) == 1


@pytest.mark.parametrize("model_id", ["../outside", "owner/model", "UPPER"])
def test_invalid_model_ids_never_create_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_id: str,
) -> None:
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(tmp_path / "unused"))
    with pytest.raises(ValueError):
        weights_dir(model_id)
    assert not (tmp_path / "unused").exists()


def test_refresh_repairs_cache_and_failed_refresh_is_resumed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[bool] = []

    def download(repo: str, *, revision: str, local_dir: Path, force_download: bool = False,
                 allow_patterns: list[str] | None = None,
                 tqdm_class: type[object] | None = None) -> str:
        calls.append(force_download)
        local_dir.mkdir(exist_ok=True)
        if len(calls) == 3:
            raise OSError("interrupted refresh")
        (local_dir / "model.safetensors").write_bytes(b"repaired")
        record_file(local_dir, "model.safetensors", revision)
        return str(local_dir)

    hub(monkeypatch, download)
    folder = weights_dir("test-model")
    (folder / "model.safetensors").unlink()
    assert weights_dir("test-model", refresh=True) == folder
    assert (folder / "model.safetensors").read_bytes() == b"repaired"
    with pytest.raises(AssetNotReadyError):
        weights_dir("test-model", refresh=True)
    assert weights_revision(folder) is None
    weights_dir("test-model")
    assert weights_revision(folder) == REVISION
    assert calls == [False, True, True, False]


def test_cache_preflight_checks_existing_ancestors_without_creating_folders(tmp_path: Path) -> None:
    parent = tmp_path / "shared"
    parent.mkdir(mode=0o700)
    cache = parent / "new" / "cache"
    tree = cache / "model" / "weights"
    assert not managed_tree_is_private(cache, tree)
    assert managed_tree_is_private(cache, tree, allow_missing=True)
    assert not cache.parent.exists()

    parent.chmod(0o770)
    try:
        assert not managed_tree_is_private(cache, tree, allow_missing=True)
    finally:
        parent.chmod(0o700)

    cache.mkdir(parents=True)
    tree.parent.symlink_to(tmp_path / "missing")
    assert not managed_tree_is_private(cache, tree, allow_missing=True)


def test_offline_cache_requires_protected_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    hub(monkeypatch, files("model.safetensors"))
    folder = weights_dir("test-model")
    lock = folder / ".cache/huggingface/download/model.safetensors.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.touch(mode=0o600)
    lock.chmod(0o664)
    assert cached_weights("test-model") == folder
    weights = folder / "model.safetensors"
    weights.chmod(0o666)
    assert cached_weights("test-model") is None
    with pytest.raises(AssetNotReadyError):
        weights_dir("test-model")
    weights.chmod(0o600)
    assert cached_weights("test-model") == folder


def test_cached_weights_never_downloads_locks_or_creates_cache(
    cache: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Readiness and setup plans may ask about the cache; they must never download."""
    root = cache / "unused"
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(root))

    def unexpected(*_args: object, **_kwargs: object) -> None:
        pytest.fail("cached_weights must not contact the Hub or take a lock")

    monkeypatch.setattr(huggingface_hub, "HfApi", unexpected)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", unexpected)
    monkeypatch.setattr(fcntl, "flock", unexpected)
    assert cached_weights("test-model") is None
    assert cached_weights("medgemma") is None
    assert cached_weights("mrsegmentator") is None
    assert not root.exists()

    folder = root / "test-model"
    folder.mkdir(parents=True)
    marker = folder / ".medmlx-revision"
    marker.write_text(REVISION)
    assert cached_weights("test-model") == folder
    assert marker.read_text() == REVISION
    assert sorted(path.relative_to(root).as_posix() for path in root.rglob("*")) == [
        "test-model", "test-model/.medmlx-revision",
    ]


@pytest.mark.parametrize("marker", [None, "not a revision"], ids=["partial", "invalid-marker"])
def test_cached_weights_requires_a_valid_completion_marker(cache: Path, marker: str | None) -> None:
    folder = cache / "test-model"
    folder.mkdir()
    (folder / "README.md").write_text("Partial download")
    if marker is not None:
        (folder / ".medmlx-revision").write_text(marker)
    assert cached_weights("test-model") is None


@pytest.mark.parametrize(
    ("model_id", "relative_folder", "revision"),
    [
        ("test-model", "test-model", REVISION),
        ("flexible-unet", "flexible-unet/MedMLX--flexible-unet-effnetb2-mlx",
         FLEXIBLE_UNET_REVISION),
        ("mlx-generate-ctmr-mr", "mlx-generate-ctmr-mr/MedMLX--mlx-generate-ctmr/mr",
         CTMR_REVISION),
    ],
    ids=["default-repo", "published-repo", "source-subfolder"],
)
def test_cached_weights_reads_the_model_folder_in_the_custom_cache(
    cache: Path, monkeypatch: pytest.MonkeyPatch,
    model_id: str, relative_folder: str, revision: str,
) -> None:
    root = cache / "custom-assets"
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(root))
    folder = root / relative_folder
    folder.mkdir(parents=True)
    (folder / ".medmlx-revision").write_text(revision + "\n")
    if model_id in BUNDLE_LAYOUTS:
        (folder / BUNDLE_LAYOUTS[model_id][1]).write_bytes(b'weights')
    else:
        (folder / "model.safetensors").write_bytes(b"weights")
    assert cached_weights(model_id) == folder


@pytest.mark.parametrize("matches_pin", [False, True], ids=["mismatch", "matching"])
def test_cached_weights_requires_the_runtime_pinned_revision(
    cache: Path, matches_pin: bool,
) -> None:
    pinned = "b72a14d8127e17e6f2a3d2e075bbbf4307ba146e"
    folder = cache / "sam3" / "mlx-community--sam3-image"
    folder.mkdir(parents=True)
    (folder / "model.safetensors").write_bytes(b"weights")
    (folder / ".medmlx-revision").write_text(pinned if matches_pin else REVISION)
    assert cached_weights("sam3") == (folder if matches_pin else None)


def test_pinned_bundle_needs_weight_data(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Metadata alone must neither trigger an offline hit nor certify a repair."""
    folder = cache / "merlin"
    folder.mkdir()
    pin = pinned_revision("merlin")
    assert pin is not None
    (folder / ".medmlx-revision").write_text(pin)
    assert cached_weights("merlin") is None
    hub(monkeypatch, files("config.json", expected_revision=pin), "MedMLX/merlin", revision=pin)
    with pytest.raises(AssetNotReadyError, match="Missing safetensors"):
        weights_dir("merlin")
    assert weights_revision(folder) is None


def test_cached_weights_requires_the_companion_file(cache: Path) -> None:
    target = cache / "mlx-generate-ctmr-ct" / "MedMLX--mlx-generate-ctmr"
    folder = target / "ct"
    folder.mkdir(parents=True)
    (folder / ".medmlx-revision").write_text(CT_REVISION)
    (folder / "model.safetensors").write_bytes(b"weights")
    assert cached_weights("mlx-generate-ctmr-ct") is None

    companion = target / "mask" / "model.safetensors"
    companion.parent.mkdir()
    companion.write_bytes(b"weights")
    assert cached_weights("mlx-generate-ctmr-ct") == folder
    record_file(target, "mask/model.safetensors", REVISION)
    assert cached_weights("mlx-generate-ctmr-ct") is None


def test_deleted_primary_weights_are_downloaded_again(
    cache: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    folder = cache / "mlx-generate-ctmr-mr" / "MedMLX--mlx-generate-ctmr" / "mr"
    folder.mkdir(parents=True)
    (folder / ".medmlx-revision").write_text(CTMR_REVISION)
    assert cached_weights("mlx-generate-ctmr-mr") is None
    downloads: list[str] = []

    def download(repo: str, *, local_dir: Path, **_kwargs: object) -> str:
        downloads.append(repo)
        (local_dir / "mr/model.safetensors").write_bytes(b"weights")
        record_file(local_dir, "mr/model.safetensors", CTMR_REVISION)
        return str(local_dir)

    hub(monkeypatch, download, "MedMLX/mlx-generate-ctmr", revision=CTMR_REVISION,
        names=("mr/model.safetensors",))
    assert weights_dir("mlx-generate-ctmr-mr") == folder
    assert downloads == ["MedMLX/mlx-generate-ctmr"]
    assert cached_weights("mlx-generate-ctmr-mr") == folder


@pytest.mark.parametrize("byte_reporting", [True, False], ids=["bytes", "legacy-strings"])
def test_progress_throttles_byte_updates_and_always_flushes_the_final_count(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], byte_reporting: bool,
) -> None:
    now = 0.0
    monkeypatch.setattr(_download_progress, "monotonic", lambda: now)
    messages: list[str] = []
    events: list[tuple[float, DownloadProgress]] = []

    def record(event: DownloadProgress) -> None:
        events.append((now, event))

    def download(
        repo: str, *, local_dir: Path, tqdm_class: type[tqdm[object]], **_kwargs: object,
    ) -> str:
        nonlocal now
        # Hub 1.23 creates both byte streams and a file-count bar. Only completed
        # file bytes describe progress toward the known file sizes.
        transfer = tqdm_class((), total=0, unit="B", desc="Downloading bytes")
        reconstructed = tqdm_class(
            (), total=0, unit="B", desc="Reconstructing (incomplete total...)",
        )
        assert list(tqdm_class(range(3), desc="Fetching 3 files")) == [0, 1, 2]
        now = 0.49
        reconstructed.total = 100
        reconstructed.refresh()
        reconstructed.update(10)
        now = 0.5
        transfer.update(999)
        reconstructed.update(20)
        now = 0.7
        reconstructed.total = 200
        reconstructed.refresh()
        reconstructed.update(50)
        now = 1.0
        reconstructed.update(40)
        now = 1.1
        reconstructed.update(80)
        reconstructed.close()
        transfer.close()
        return files("model.safetensors").download(repo, revision=REVISION, local_dir=local_dir)

    hub(monkeypatch, download)
    if byte_reporting:
        folder = weights_dir("test-model", progress=messages.append, download_progress=record)
    else:
        folder = weights_dir("test-model", progress=messages.append)
    assert messages == ["Downloading MedMLX/test-model…", "Weights are available for test-model."]
    if byte_reporting:
        assert events == [
            (0.0, {"message": "Downloading MedMLX/test-model…", "model_id": "test-model",
                   "bytes": 0, "total_bytes": None}),
            (0.5, {"message": "Downloading MedMLX/test-model…", "model_id": "test-model",
                   "bytes": 30, "total_bytes": 100}),
            (1.0, {"message": "Downloading MedMLX/test-model…", "model_id": "test-model",
                   "bytes": 120, "total_bytes": 200}),
            (1.1, {"message": "Downloading MedMLX/test-model…", "model_id": "test-model",
                   "bytes": 200, "total_bytes": 200}),
        ]
    else:
        assert events == []
    assert weights_dir("test-model", progress=messages.append, download_progress=record) == folder
    assert messages[-1] == "Using cached weights for test-model."
    assert len(events) == (4 if byte_reporting else 0)
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("interrupted", [False, True], ids=["completed", "interrupted"])
def test_progress_keeps_unknown_totals_and_resumed_bytes_even_on_interruption(
    cache: Path, monkeypatch: pytest.MonkeyPatch, interrupted: bool,
) -> None:
    monkeypatch.setattr(_download_progress, "monotonic", lambda: 0.0)
    events: list[DownloadProgress] = []

    def download(
        repo: str, *, local_dir: Path, tqdm_class: type[tqdm[object]], **_kwargs: object,
    ) -> str:
        bar = tqdm_class((), total=None, initial=7, unit="B")
        bar.update(20)
        if interrupted:
            raise KeyboardInterrupt("cancelled")
        return files("model.safetensors").download(repo, revision=REVISION, local_dir=local_dir)

    hub(monkeypatch, download)
    if interrupted:
        with pytest.raises(KeyboardInterrupt, match="cancelled"):
            weights_dir("test-model", download_progress=events.append)
        assert weights_revision(cache / "test-model") is None
    else:
        folder = weights_dir("test-model", download_progress=events.append)
        assert weights_revision(folder) == REVISION
    assert events == [
        {"message": "Downloading MedMLX/test-model…", "model_id": "test-model",
         "bytes": 7, "total_bytes": None},
        {"message": "Downloading MedMLX/test-model…", "model_id": "test-model",
         "bytes": 27, "total_bytes": None},
    ]


def test_real_hub_snapshot_hook_aggregates_concurrent_files_without_rendering_bars(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise the installed Hub orchestration, replacing only metadata and file IO."""
    monkeypatch.setattr(_download_progress, "monotonic", lambda: 0.0)

    def info(*_args: object, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(sha=REVISION, siblings=[
            SimpleNamespace(rfilename=name, size=None) for name in ("first", "second")
        ])

    def tree(*_args: object, **_kwargs: object) -> list[RepoFile]:
        return [RepoFile(path="first", size=40, oid="b" * 40),
                RepoFile(path="second", size=60, oid="c" * 40)]

    class FileProgress(Protocol):
        def __init__(self, **kwargs: object) -> None: ...
        def update(self, n: int) -> None: ...
        def update_transfer(self, n: int) -> None: ...

    def download(
        repo: str, filename: str, *, local_dir: str | Path, tqdm_class: type[FileProgress],
        **_kwargs: object,
    ) -> str:
        size = 40 if filename == "first" else 60
        bar = tqdm_class(total=size, initial=10)
        bar.update(size - 10)
        bar.update_transfer(5)  # Xet's compressed transfer count is a separate stream.
        directory = Path(local_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / filename
        path.write_bytes(b"x" * size)
        record_file(directory, filename, REVISION)
        return str(path)

    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", info)
    monkeypatch.setattr(huggingface_hub.HfApi, "repo_info", info)
    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_tree", tree)
    monkeypatch.setattr(import_module("huggingface_hub._snapshot_download"),
                        "hf_hub_download", download)
    events: list[DownloadProgress] = []
    folder = weights_dir("test-model", download_progress=events.append)
    assert (folder / "first").stat().st_size == 40
    assert (folder / "second").stat().st_size == 60
    assert events == [
        {"message": "Downloading MedMLX/test-model…", "model_id": "test-model",
         "bytes": 0, "total_bytes": None},
        {"message": "Downloading MedMLX/test-model…", "model_id": "test-model",
         "bytes": 100, "total_bytes": 100},
    ]
    assert capsys.readouterr() == ("", "")



def _save_safetensors(path: Path, tensors: dict[str, mx.array]) -> None:
    from typing import cast

    cast(MlxRuntime, mx).save_safetensors(path, tensors)


def _write(path: Path, tensors: dict[str, tuple[tuple[int, ...], float]]) -> Path:
    _save_safetensors(
        path,
        {name: mx.full(shape, value) for name, (shape, value) in tensors.items()},
    )
    return path


def _model_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "model"
    folder.mkdir()
    return folder


def test_weights_file_keeps_symlink_name_and_names_the_hub_repository(tmp_path: Path) -> None:
    folder = _model_dir(tmp_path)
    blob = _write(tmp_path / "blob.safetensors", {"w": ((2,), 1.0)}).rename(tmp_path / "blob")
    (folder / "net.safetensors").symlink_to(blob)

    assert weights_file("unest", folder, "net.safetensors") == folder / "net.safetensors"

    with pytest.raises(AssetNotReadyError) as missing:
        weights_file("unest", folder, "other.safetensors")
    assert (missing.value.reason or "").startswith("missing ")
    assert "MedMLX/unest" in (missing.value.hint or "")

    (folder / "net.bin").write_bytes(b"x")
    with pytest.raises(AssetNotReadyError) as unconverted:
        weights_file("unest", folder, "net.bin")
    assert unconverted.value.reason == "unconverted net.bin"


def test_load_tensors_returns_validated_tensors(tmp_path: Path) -> None:
    path = _write(tmp_path / "net.safetensors", {"a": ((2, 3), 1.0), "b": ((4,), 2.0)})

    tensors = load_tensors(
        path, model_id="unest", label="UNesT", shapes={"a": (2, 3), "b": (4,)},
    )

    assert {name: tuple(value.shape) for name, value in tensors.items()} == {
        "a": (2, 3), "b": (4,),
    }


def test_load_tensors_accepts_a_declared_non_float32_dtype(tmp_path: Path) -> None:
    path = tmp_path / "net.safetensors"
    _save_safetensors(path, {"a": mx.zeros((2,), dtype=mx.float16)})

    tensors = load_tensors(
        path, model_id="unest", label="UNesT", shapes={"a": (2,)}, dtypes={"a": mx.float16},
    )

    assert tensors["a"].dtype == mx.float16


@pytest.mark.parametrize(
    ("saved", "reason"),
    [
        ({"a": ((2,), 1.0)}, "mismatched"),
        ({"a": ((2,), 1.0), "b": ((1,), 1.0), "c": ((1,), 1.0)}, "mismatched"),
        ({"a": ((3,), 1.0), "b": ((1,), 1.0)}, "mismatched"),
        ({"a": ((2,), float("nan")), "b": ((1,), 1.0)}, "mismatched"),
        ({"a": ((2,), 1.0), "b": ((1,), float("inf"))}, "mismatched"),
        ({"a": ((2,), 1.0), "b": ((1,), -float("inf"))}, "mismatched"),
    ],
)
def test_load_tensors_rejects_wrong_inventory_shape_or_values(
    tmp_path: Path, saved: dict[str, tuple[tuple[int, ...], float]], reason: str,
) -> None:
    path = _write(tmp_path / "net.safetensors", saved)

    with pytest.raises(AssetNotReadyError) as error:
        load_tensors(
            path, model_id="unest", label="UNesT", shapes={"a": (2,), "b": (1,)},
        )

    assert error.value.reason == f"{reason} net.safetensors"
    assert "MedMLX/unest" in (error.value.hint or "")


def test_load_tensors_rejects_wrong_dtype(tmp_path: Path) -> None:
    path = tmp_path / "net.safetensors"
    _save_safetensors(path, {"a": mx.zeros((2,), dtype=mx.float16)})

    with pytest.raises(AssetNotReadyError) as error:
        load_tensors(path, model_id="unest", label="UNesT", shapes={"a": (2,)})

    assert error.value.reason == "mismatched net.safetensors"


def test_load_tensors_rejects_unreadable_file(tmp_path: Path) -> None:
    path = tmp_path / "net.safetensors"
    path.write_bytes(b"not safetensors")

    with pytest.raises(AssetNotReadyError) as error:
        load_tensors(path, model_id="unest", label="UNesT", shapes={"a": (2,)})

    assert error.value.reason == "unreadable net.safetensors"


def test_weights_dir_strips_group_write_umask_from_locks_and_downloads(
    cache: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def download(repo: str, *, revision: str, local_dir: Path, **_kwargs: object) -> str:
        assert revision == REVISION
        nested = local_dir / "nested"
        nested.mkdir(mode=0o777, exist_ok=True)
        (nested / "model.safetensors").write_bytes(b"weights")
        (local_dir / "network.safetensors").write_bytes(b"weights")
        record_file(local_dir, "network.safetensors", revision)
        record_file(local_dir, "nested/model.safetensors", revision)
        (local_dir / "README.md").write_bytes(b"hello\n")
        return str(local_dir)

    hub(monkeypatch, download, names=("network.safetensors", "nested/model.safetensors"))
    previous_umask = os.umask(0o002)
    try:
        folder = weights_dir("test-model")
        reused = weights_dir("test-model")
    finally:
        os.umask(previous_umask)

    assert reused == folder
    assert cached_weights("test-model") == folder
    assert ((cache / ".locks/test-model.lock").stat().st_mode & 0o077) == 0
    assert (stat.S_IMODE((folder / "nested").stat().st_mode) & 0o022) == 0
    assert (stat.S_IMODE((folder / "nested/model.safetensors").stat().st_mode) & 0o022) == 0


def test_weights_dir_rejects_group_writable_lock_and_protects_hardlinked_sentinel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected(*_args: object, **_kwargs: object) -> str:
        pytest.fail("Unsafe pre-existing lock must block before downloading")

    sub_cache = tmp_path / "private_cache"
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(sub_cache))
    lock_dir = sub_cache / ".locks"
    lock_dir.mkdir(mode=0o700, parents=True)
    bad_lock = lock_dir / "test-model.lock"
    bad_lock.write_bytes(b"")
    os.chmod(bad_lock, 0o664)
    hub(monkeypatch, unexpected)
    with pytest.raises(AssetNotReadyError):
        weights_dir("test-model")
    assert stat.S_IMODE(bad_lock.stat().st_mode) == 0o664

    os.chmod(bad_lock, 0o600)
    sentinel = tmp_path / "external_sentinel.bin"
    sentinel.write_bytes(b"weights")
    os.chmod(sentinel, 0o664)

    def download_with_hardlink(
        repo: str, *, revision: str, local_dir: Path, **_kwargs: object,
    ) -> str:
        del repo
        assert revision == REVISION
        os.link(sentinel, local_dir / "network.safetensors")
        (local_dir / "README.md").write_bytes(b"hello\n")
        return str(local_dir)

    hub(monkeypatch, download_with_hardlink)
    with pytest.raises(AssetNotReadyError):
        weights_dir("test-model")
    assert stat.S_IMODE(sentinel.stat().st_mode) == 0o664

    ext_parent = tmp_path / "external_parent"
    ext_model = ext_parent / "MedMLX--radimagenet-mlx"
    ext_model.mkdir(mode=0o755, parents=True)
    ext_file = ext_model / "nested.bin"
    ext_file.write_bytes(b"weights")
    os.chmod(ext_file, 0o664)
    os.chmod(ext_model, 0o775)
    hub_cache = tmp_path / "symlink_cache"
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(hub_cache))
    rad_rev = pinned_revision("radimagenet-resnet50") or REVISION

    def download_with_symlink_ancestor(
        repo: str, *, revision: str, local_dir: Path, **_kwargs: object,
    ) -> str:
        del repo, revision
        shutil.rmtree(local_dir.parent, ignore_errors=True)
        local_dir.parent.symlink_to(ext_parent)
        return str(local_dir)

    hub(
        monkeypatch,
        download_with_symlink_ancestor,
        repo="MedMLX/radimagenet-mlx",
        revision=rad_rev,
    )
    with pytest.raises(AssetNotReadyError):
        weights_dir("radimagenet-resnet50")
    assert (hub_cache / "radimagenet-resnet50").is_symlink()
    assert stat.S_IMODE(ext_file.stat().st_mode) == 0o664
    assert stat.S_IMODE(ext_model.stat().st_mode) == 0o775


def test_unwritable_ambient_progress_sink_does_not_abort_or_skip_callback(
    cache: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    del cache
    unwritable = tmp_path / "dir_not_file"
    unwritable.mkdir()
    monkeypatch.setenv("MEDMLX_PROGRESS_FILE", str(unwritable))

    def download(
        repo: str, *, revision: str, local_dir: Path, tqdm_class: Callable[..., object],
        **_kwargs: object,
    ) -> str:
        assert repo == "MedMLX/test-model" and revision == REVISION
        (local_dir / "network.safetensors").write_bytes(b"weights")
        record_file(local_dir, "network.safetensors", revision)
        (local_dir / "README.md").write_bytes(b"hello\n")
        bar = tqdm_class(total=7, unit="B")
        update = getattr(bar, "update", None)
        close = getattr(bar, "close", None)
        if callable(update):
            update(7)
        if callable(close):
            close()
        return str(local_dir)

    hub(monkeypatch, download, names=("network.safetensors",))
    seen: list[str] = []
    dl_events: list[DownloadProgress] = []
    folder = weights_dir("test-model", progress=seen.append, download_progress=dl_events.append)
    assert folder.is_dir()
    assert seen == ["Downloading MedMLX/test-model…", "Weights are available for test-model."]
    assert dl_events and dl_events[-1]["bytes"] == 7
    seen.clear()
    assert weights_dir("test-model", progress=seen.append) == folder
    assert seen == ["Using cached weights for test-model."]
