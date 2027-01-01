"""Agents can turn DICOM into model input and read a mask's labels, volumes and picture."""

from __future__ import annotations

import base64
import io
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol, cast

import anyio
import nibabel as nib
import numpy as np
import pytest
import SimpleITK as sitk
from hypothesis import given, settings
from hypothesis import strategies as st
from mcp import Client
from nibabel.orientations import aff2axcodes
from PIL import Image

import medmlx
from medmlx.payloads import JobPayload, JsonValue, ModelDescription, OutputSummary
from medmlx.server import build_server
from tests._medical_images import ct_crop
from tests.conftest import add_distribution, tool_json

_LABELLED = '''
LABELLED = {"id": "labelled", "label": "Labelled", "task": "segmentation",
            "run": "fakemlx:labelled.run",
            "requires_weights": False, "labels": {"1": "liver", "2": "spleen"},
            "example_arguments": {"seconds": 0}}

def segment_outputs(*, seconds=0, outputs=None, artifacts=None):
    return {} if outputs is None else {"outputs": outputs, "artifacts": artifacts or {}}

import types
labelled = types.SimpleNamespace(run=segment_outputs)
'''


@pytest.fixture
def labelled_site(model_site: Path) -> Path:
    add_distribution(model_site, "labelled-mlx", "[medmlx.models]\nlabelled = fakemlx:LABELLED\n")
    module = model_site / "fakemlx" / "__init__.py"
    module.write_text(module.read_text() + _LABELLED)
    return model_site


@pytest.mark.parametrize("restricted", [False, True])
def test_outputs_report_named_volumes_and_a_preview(
    labelled_site: Path, tmp_path: Path, restricted: bool,
) -> None:
    mask = np.zeros((20, 20, 10), dtype=np.uint8)
    mask[2:6, 2:6, 4] = 1  # 16 voxels of 2 x 2 x 5 mm = 0.32 mL
    mask[10:12, 10:12, 4:6] = 2
    affine = np.diag([2.0, 2.0, 5.0, 1.0])
    nib.save(nib.Nifti1Image(np.stack((0 * mask, mask), axis=-1), affine), tmp_path / "mask.nii.gz")
    scan = ct_crop((20, 20, 10)).astype(np.int16)
    nib.save(nib.Nifti1Image(scan, affine), tmp_path / "ct.nii.gz")

    async def body(client: Client) -> None:
        described = await client.call_tool("describe_model", {"model_id": "labelled"})
        description = tool_json(described, ModelDescription)
        assert description["labels"] == {"1": "liver", "2": "spleen"}
        assert description["example_arguments"] == {"seconds": 0}
        result = await client.call_tool(
            "summarize_output", {"path": "mask.nii.gz", "frame": 1, "model_id": "labelled"})
        summary = tool_json(result, OutputSummary)
        assert summary["kind"] == "labels" and summary["spacing_mm"] == [2.0, 2.0, 5.0]
        assert summary["names_from"] == "declaration"
        assert medmlx.summarize_output(
            "mask.nii.gz", model_id="labelled", root=tmp_path, frame=1) == summary
        assert [(row["name"], row["voxels"], row["volume_ml"]) for row in summary["labels"]] == [
            ("liver", 16, 0.32), ("spleen", 8, 0.16)]
        preview = await client.call_tool(
            "preview_output", {"path": "mask.nii.gz", "image_path": "ct.nii.gz", "frame": 1,
                               "model_id": "labelled"})
        assert tool_json(preview, OutputSummary) == summary
        image = next(item for item in preview.content if item.type == "image")
        with Image.open(io.BytesIO(base64.b64decode(image.data))) as picture:
            assert picture.info["names_from"] == "declaration"
            assert json.loads(picture.info["labels"]) == summary["labels"]

    async def run() -> None:
        async with Client(build_server(tmp_path, restrict_paths=restricted)) as client:
            await body(client)

    anyio.run(run)


def test_output_tools_use_run_names_for_the_resolved_file(
    labelled_site: Path, tmp_path: Path,
) -> None:
    mask = tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(np.array([0, 1, 2], dtype=np.uint8).reshape(3, 1, 1), np.eye(4)), mask)
    Image.fromarray(np.array([[0, 255]], dtype=np.uint8)).save(tmp_path / "tools.png")
    alias = tmp_path / "alias.nii.gz"
    alias.symlink_to(mask)
    nib.save(nib.Nifti1Image(np.arange(4, dtype=np.int16).reshape(2, 2, 1), np.eye(4)),
             tmp_path / "scan.nii")

    async def run() -> None:
        async with Client(build_server(tmp_path)) as client:
            started = await client.call_tool("run_model", {"model_id": "labelled", "arguments": {
                "outputs": {"other": "other/mask.nii.gz", "mask": "./mask.nii.gz",
                            "tools": "tools.png", "scan": "scan.nii"},
                "artifacts": {
                    "scan": {"kind": "synthetic_image", "coordinate_space": "image_physical"},
                    "tools": {"kind": "binary_mask", "coordinate_space": "pixel",
                              "labels": [{"value": 255, "name": "tools"}]},
                    "other": {"kind": "binary_mask", "coordinate_space": "image_voxel",
                              "labels": [{"value": 1, "name": "wrong"}]},
                    "mask": {"kind": "label_map", "coordinate_space": "image_voxel",
                             "labels": [{"value": 1, "name": "prompt one"},
                                        {"value": 2, "name": "prompt two"}]},
                },
            }})
            job_id = tool_json(started, JobPayload)["job_id"]
            finished = await client.call_tool("get_job", {"job_id": job_id, "wait_seconds": 5})
            job = tool_json(finished, JobPayload)
            assert job["state"] == "completed", job["log_tail"]
            assert "outputs_error" not in job
            arguments = {"path": str(alias), "job_id": job_id, "model_id": "labelled"}
            result = await client.call_tool("summarize_output", arguments)
            summary = tool_json(result, OutputSummary)
            assert summary["names_from"] == "outputs"
            assert summary["labels"] == [
                {"value": 1, "name": "prompt one", "voxels": 1, "volume_ml": 0.001},
                {"value": 2, "name": "prompt two", "voxels": 1, "volume_ml": 0.001},
            ]
            preview = await client.call_tool("preview_output", arguments)
            assert tool_json(preview, OutputSummary) == summary
            image = next(item for item in preview.content if item.type == "image")
            with Image.open(io.BytesIO(base64.b64decode(image.data))) as picture:
                assert picture.info["names_from"] == "outputs"
                assert json.loads(picture.info["labels"]) == summary["labels"]

            for file, kind in (("tools.png", "labels"), ("scan.nii", "image")):
                args = {"path": file, "job_id": job_id}
                measured = await client.call_tool("summarize_output", args)
                rendered = await client.call_tool("preview_output", args)
                values = tool_json(measured, OutputSummary)
                assert tool_json(rendered, OutputSummary) == values
                assert values["kind"] == kind
                if kind == "labels":
                    assert values["labels"][0].get("pixels") == 1
                    assert values["labels"][0]["name"] == "tools"
                else:
                    assert values["value_range"] == [0, 3]

    anyio.run(run)


def test_run_results_name_their_own_outputs_and_python_falls_back_to_declarations(
    labelled_site: Path, tmp_path: Path,
) -> None:
    path = tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((1, 1, 1), dtype=np.uint8), np.eye(4)), path)
    arguments: dict[str, JsonValue] = {
        "outputs": {"mask": "mask.nii.gz"},
        "artifacts": {"mask": {"kind": "binary_mask", "coordinate_space": "image_voxel",
                               "labels": [{"value": 1, "name": "prompt name"}]}},
    }
    finished = medmlx.run("labelled", **arguments, root=tmp_path)
    assert finished.outputs == {"mask": "mask.nii.gz"}
    assert finished.job["state"] == "completed"
    # The relative output resolves against the run's root, not the test's cwd.
    named = finished.summarize("mask")
    assert named["path"] == path.resolve().as_posix()
    assert named["names_from"] == "outputs"
    assert named["labels"] == [
        {"value": 1, "name": "prompt name", "voxels": 1, "volume_ml": 0.001},
    ]
    with Image.open(io.BytesIO(finished.preview("mask"))) as picture:
        assert picture.info["names_from"] == "outputs"
        assert json.loads(picture.info["labels"]) == named["labels"]
    with pytest.raises(LookupError, match="available roles: mask"):
        finished.summarize("masks")
    invalid = medmlx.run("labelled", outputs={"mask": 1}, root=tmp_path)
    assert (invalid.outputs, invalid.artifacts) == ({}, {})
    assert "outputs_error" in invalid.job
    assert invalid.result == {"outputs": {"mask": 1}, "artifacts": {}}
    unnamed = medmlx.summarize_output("mask.nii.gz", root=tmp_path)
    assert unnamed["names_from"] is None
    assert unnamed["labels"] == [{"value": 1, "name": None, "voxels": 1, "volume_ml": 0.001}]
    fallback = medmlx.summarize_output("mask.nii.gz", model_id="labelled", root=tmp_path)
    assert fallback["names_from"] == "declaration"
    assert fallback["labels"][0]["name"] == "liver"
    png = medmlx.preview_output("mask.nii.gz", root=tmp_path)
    with Image.open(io.BytesIO(png)) as picture:
        assert picture.info["names_from"] == "null"
        assert json.loads(picture.info["labels"]) == unnamed["labels"]


@pytest.mark.parametrize("dtype", [np.uint64, np.float64])
def test_output_summary_and_preview_preserve_labels_above_signed_int64(
    tmp_path: Path, dtype: type[np.uint64] | type[np.float64],
) -> None:
    label = 2**63 + 2048
    data = np.zeros((96, 96, 40), dtype=dtype)
    data[0, 0, [0, -1]] = label
    data[-1, -1, -1] = 7
    path = tmp_path / "large-labels.nii"
    header = nib.Nifti1Header()
    header.set_data_dtype(dtype)
    nib.save(nib.Nifti1Image(data, np.diag([2.0, 2.0, 5.0, 1.0]), header=header), path)

    summary = medmlx.summarize_output(path, labels={label: "large label", 7: "small label"})

    assert summary["kind"] == "labels"
    assert summary["labels"] == [
        {"value": 7, "name": "small label", "voxels": 1, "volume_ml": 0.02},
        {"value": label, "name": "large label", "voxels": 2, "volume_ml": 0.04},
    ]
    with Image.open(io.BytesIO(medmlx.preview_output(path, labels={label: "large label"}))) as png:
        pixels = np.asarray(png)
        # The voxel at (0, 0) is at the bottom right; its legend swatch is below the slice.
        swatch = pixels[png.width + 8, 8]
        np.testing.assert_array_equal(pixels[png.width - 1, -1], (0.55 * swatch).astype(np.uint8))


@pytest.mark.parametrize(
    ("name", "columns"), [("rib", 3), ("structure " * 5 + "left", 2), ("w" * 50, 1)],
)
def test_preview_lists_every_label_in_legend_columns(
    tmp_path: Path, name: str, columns: int,
) -> None:
    data = np.zeros((10, 10, 10), dtype=np.uint8)
    data.flat[1:101] = np.arange(1, 101)
    path = tmp_path / "atlas.nii"
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)

    labels = {value: name for value in range(1, 101)}
    with Image.open(io.BytesIO(medmlx.preview_output(path, labels=labels))) as png:
        pixels = np.asarray(png.convert("RGB"))
    rows = -(-100 // columns)
    top = pixels.shape[0] - 18 * rows - 4
    swatches = [
        pixels[top + 5 + 18 * (index % rows), 9 + index // rows * (pixels.shape[1] // columns)]
        for index in range(100)
    ]

    assert all(swatch.any() for swatch in swatches)


@pytest.mark.parametrize(("dtype", "label"), [(np.uint8, 255), (np.uint16, 65535)])
def test_output_summary_counts_sparse_unsigned_labels(
    tmp_path: Path, dtype: type[np.uint8] | type[np.uint16], label: int,
) -> None:
    data = np.zeros((96, 96, 40), dtype=dtype)
    data[0, 0, [0, -1]] = 3
    data[-1, -1, [0, 1, -1]] = label
    path = tmp_path / "sparse-labels.nii"
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)

    summary = medmlx.summarize_output(path)

    assert summary["labels"] == [
        {"value": 3, "name": None, "voxels": 2, "volume_ml": 0.002},
        {"value": label, "name": None, "voxels": 3, "volume_ml": 0.003},
    ]


def test_instance_mask_summary_and_qc_do_not_drop_label_512(tmp_path: Path) -> None:
    from medmlx.outputs import measure_mask

    data = np.zeros((17, 17, 17), dtype=np.uint16)
    data[1::2, 1::2, 1::2] = np.arange(1, 513, dtype=np.uint16).reshape(8, 8, 8)
    path = tmp_path / "instances.nii"
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)

    summary = medmlx.summarize_output(path)
    qc = measure_mask(path, path)
    for rows in (summary["labels"], qc["labels"]):
        assert [row["value"] for row in rows] == list(range(1, 513))
        assert all(row["voxels"] == 1 for row in rows)


def test_declared_mask_accepts_sparse_ids_and_full_uint16_range(tmp_path: Path) -> None:
    from medmlx.outputs import label_counts, summarize_output

    counts = label_counts(np.arange(65536, dtype=np.uint16))
    assert counts is not None and len(counts) == 65536 and counts[-1] == (65535, 1)
    data = np.arange(600, dtype=np.uint32).reshape(6, 10, 10) * 100003
    path = tmp_path / "instances.nii"
    image = nib.Nifti1Image(data, np.eye(4))
    nib.save(image, path)
    explicit = summarize_output(path, artifact_kind="label_map")
    assert len(explicit["labels"]) == 599
    assert explicit["labels"][-1]["value"] == 599 * 100003
    image.header.set_intent("label")
    nib.save(image, path)
    assert summarize_output(path) == explicit


def test_undeclared_instance_ids_need_a_majority_background(tmp_path: Path) -> None:
    # 600 consecutive IDs on background covering most voxels: an instance mask.
    instances = np.zeros(27_000, dtype=np.uint16)
    instances[:1200] = np.arange(1, 601, dtype=np.uint16).repeat(2)
    instances = instances.reshape(30, 30, 30)
    masks = tmp_path / "instances.nii"
    nib.save(nib.Nifti1Image(instances, np.eye(4)), masks)
    assert medmlx.summarize_output(masks)["kind"] == "labels"

    # A padded unsigned scan has zero as its commonest value and every value up to
    # its maximum, but the padding is not most of the volume.
    scan = np.arange(27_000, dtype=np.uint16).reshape(30, 30, 30) % 900
    scan[:6] = 0
    scan_path = tmp_path / "padded-scan.nii"
    nib.save(nib.Nifti1Image(scan, np.eye(4)), scan_path)
    assert medmlx.summarize_output(scan_path)["kind"] == "image"


def test_output_summary_treats_many_uint16_values_as_an_image(tmp_path: Path) -> None:
    data = (ct_crop((24, 24, 24)) + 2048).astype(np.uint16)
    assert np.unique(data).size > 512
    path = tmp_path / "intensity-image.nii"
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)

    summary = medmlx.summarize_output(path)

    assert summary["kind"] == "image"
    assert summary["labels"] == []
    assert summary["value_range"] == [float(data.min()), float(data.max())]


def test_nifti_admission_prices_voxels_at_their_decoded_dtype(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 4096 int16 voxels decode to 8192 bytes unscaled and 32768 bytes (float64) when scaled.
    monkeypatch.setenv("MEDMLX_MAX_VOLUME_BYTES", "8192")
    mask = np.zeros((16, 16, 16), dtype=np.int16)
    mask[4:8, 4:8, 4:8] = 1
    scaled = tmp_path / "scaled.nii"
    nib.save(nib.Nifti1Image(mask, np.eye(4)), scaled)
    assert medmlx.summarize_output(scaled)["labels"][0]["voxels"] == 64
    raw = bytearray(scaled.read_bytes())
    struct.pack_into("<2f", raw, 112, 2.0, 0.0)  # scl_slope, scl_inter
    scaled.write_bytes(raw)
    with pytest.raises(ValueError, match="32768 bytes"):
        medmlx.summarize_output(scaled)


def test_multiframe_summary_and_preview_select_the_requested_frame(tmp_path: Path) -> None:
    reference, series = tmp_path / "reference.nii.gz", tmp_path / "series.nii.gz"
    frame = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    affine = np.array([[0, 0, -4, 12], [-2, 0, 0, 4], [0, 3, 0, 0], [0, 0, 0, 1.]])
    nib.save(nib.Nifti1Image(np.stack((frame, frame + 100), axis=-1), affine), series)

    default = medmlx.summarize_output(series)
    assert default["shape"] == [4, 2, 3, 2] and default.get("frame") == 0
    for index, data in enumerate((frame, frame + 100)):
        nib.save(nib.Nifti1Image(data, affine), reference)
        expected = medmlx.summarize_output(reference)
        summary = medmlx.summarize_output(series, frame=index)
        assert summary["labels"] == expected["labels"] and summary.get("frame") == index
        assert medmlx.preview_output(series, frame=index) == medmlx.preview_output(reference)
    for outside in (-1, 2):
        with pytest.raises(ValueError, match="frame"):
            medmlx.summarize_output(series, frame=outside)


def test_reoriented_2d_mask_and_overlay_match_a_single_slice_volume(tmp_path: Path) -> None:
    flat, volume = tmp_path / "slice.nii", tmp_path / "volume.nii"
    plane = np.arange(12, dtype=np.int16).reshape((3, 4))
    affine = np.array([[0, 3, 0, 10], [-2, 0, 0, 20], [0, 0, 4, 30], [0, 0, 0, 1.]])
    nib.save(nib.Nifti1Image(plane, affine), flat)
    nib.save(nib.Nifti1Image(plane[:, :, None], affine), volume)
    expected = medmlx.summarize_output(volume)
    expected["path"] = str(flat.resolve())
    assert medmlx.summarize_output(flat) == expected
    assert medmlx.preview_output(flat, image_path=flat) == medmlx.preview_output(
        volume, image_path=volume)


def test_summary_and_preview_use_the_same_grid_as_the_selected_sform(tmp_path: Path) -> None:
    path = tmp_path / "registered.nii"
    affine = np.diag([2., 3., 4., 1.])
    nib.save(nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.uint8), affine), path)
    raw = bytearray(path.read_bytes())
    struct.pack_into("<3f", raw, 80, 1., 1., 1.)  # Native pixdim, independent of coded sform.
    path.write_bytes(raw)
    summary = medmlx.summarize_output(path)
    assert summary["spacing_mm"] == [2., 3., 4.]
    assert summary["labels"][0]["volume_ml"] == 0.192
    with Image.open(io.BytesIO(medmlx.preview_output(path))) as png:
        assert png.width == round(png.height * 2 / 3)


def test_overlay_matches_a_scan_stored_with_a_reversed_slice_axis(tmp_path: Path) -> None:
    mask, reference, native = (tmp_path / name for name in ("mask.nii", "ct.nii", "series.nii.gz"))
    labels = np.zeros((5, 6, 7), dtype=np.uint8)
    labels[1:3, 1:4, 1] = 1
    affine = np.diag([2., 3., 4., 1.])
    scan = ct_crop(labels.shape).astype(np.int16)
    nib.save(nib.Nifti1Image(labels, affine), mask)
    # The first storage axis runs superior to inferior, followed by x and y.
    frame = scan[:, :, ::-1].transpose(2, 0, 1)
    native_affine = np.array([[0, 2, 0, 0], [0, 0, 3, 0], [-4, 0, 0, 24], [0, 0, 0, 1.]])
    nib.save(nib.Nifti1Image(np.stack([frame, -frame], axis=3), native_affine), native)
    nib.save(nib.Nifti1Image(np.stack((labels, labels), axis=-1), affine), mask)
    for index, data in enumerate((scan, -scan)):
        nib.save(nib.Nifti1Image(data, affine), reference)
        assert medmlx.preview_output(mask, image_path=native, frame=index) == medmlx.preview_output(
            mask, image_path=reference, frame=index)


def test_overlay_matches_forms_that_round_to_different_axes_at_45_degrees(tmp_path: Path) -> None:
    """At 135 degrees two world axes are equally close, so the header form decides the order."""
    mask, reference, scan = (tmp_path / name for name in ("mask.nii", "ct.nii", "scan.nii"))
    turn = np.sqrt(0.5) * 1.5
    affine = np.array([[-turn, -turn, 0, 10], [turn, -turn, 0, -20], [0, 0, 1.5, 30], [0, 0, 0, 1]])
    labels = np.zeros((16, 16, 4), dtype=np.uint8)
    labels[2:5, 9:13, 1:3] = 1
    values = ct_crop(labels.shape).astype(np.int16)
    nib.save(nib.Nifti1Image(values, affine), scan)
    for path, data in ((mask, labels), (reference, values)):
        image = nib.Nifti1Image(data, affine)
        image.set_qform(affine, 1)
        image.set_sform(None, 0)
        nib.save(image, path)
    axes: list[tuple[str | None, ...]] = []
    for path in (scan, mask):
        stored = nib.load(path)
        assert isinstance(stored, nib.Nifti1Image) and stored.affine is not None
        axes.append(aff2axcodes(stored.affine))
    assert axes[0] != axes[1]
    expected = medmlx.preview_output(mask, image_path=reference)
    assert medmlx.preview_output(mask, image_path=scan) == expected
    rows = medmlx.summarize_output(mask, image_path=scan)["labels"]
    assert rows == medmlx.summarize_output(mask, image_path=reference)["labels"]


@pytest.mark.parametrize("difference", ["origin", "spacing", "shear", "units"])
def test_preview_rejects_same_shape_on_different_physical_grids(
    tmp_path: Path, difference: str,
) -> None:
    mask = tmp_path / "mask.nii.gz"
    scan = tmp_path / "scan.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((3, 4, 2), np.uint8), np.eye(4)), mask)
    affine = np.eye(4)
    if difference == "origin":
        affine[0, 3] = 20
    elif difference == "spacing":
        affine[2, 2] = 2
    elif difference == "shear":
        affine[0, 1] = 0.2
    image = nib.Nifti1Image(ct_crop((3, 4, 2)).astype(np.int16), affine)
    if difference == "units":
        image.header.set_xyzt_units("meter")
    nib.save(image, scan)
    with pytest.raises(ValueError, match="affine"):
        medmlx.preview_output(mask, image_path=scan)


@pytest.mark.parametrize(("units", "scale"), [("mm", 1.0), ("meter", 0.001), ("micron", 1000.0)])
def test_output_summary_and_preview_use_physical_millimetres(
    tmp_path: Path, units: str, scale: float,
) -> None:
    mask, scan = tmp_path / "mask.nii", tmp_path / "scan.nii"
    image = nib.Nifti1Image(
        np.ones((2, 2, 2), np.uint8), np.diag([2 * scale, 3 * scale, 4 * scale, 1]),
    )
    image.header.set_xyzt_units(units)
    nib.save(image, mask)
    reference = nib.Nifti1Image(
        ct_crop((2, 2, 2)).astype(np.int16), np.diag([2.0, 3.0, 4.0, 1.0]),
    )
    reference.header.set_xyzt_units("mm")
    nib.save(reference, scan)
    summary = medmlx.summarize_output(mask)
    assert summary["spacing_mm"] == pytest.approx([2, 3, 4], rel=1e-7)
    assert summary["labels"][0]["volume_ml"] == 0.192  # 8 voxels * 24 mm^3 / 1000.
    with Image.open(io.BytesIO(medmlx.preview_output(mask, image_path=scan))) as picture:
        assert picture.format == "PNG"


@given(
    scale=st.tuples(st.integers(1, 8), st.integers(1, 8), st.integers(1, 8)),
    shear=st.integers(-8, 8).filter(lambda value: value != 0),
)
@settings(max_examples=32, deadline=None)
def test_output_summary_uses_voxel_volume_for_sheared_affines(
    scale: tuple[int, int, int], shear: int,
) -> None:
    x, y, z = scale
    affine = np.diag((float(x), float(y), float(z), 1.0))
    affine[0, 1] = shear  # The triangular affine's determinant stays x * y * z.
    with TemporaryDirectory() as directory:
        path = Path(directory) / "sheared-mask.nii"
        nib.save(nib.Nifti1Image(np.ones((2, 2, 2), np.uint8), affine), path)
        row = medmlx.summarize_output(path)["labels"][0]
        assert row["voxels"] == 8
        assert row["volume_ml"] == round(8 * x * y * z / 1000, 3)


@pytest.fixture
def dicom_folder(tmp_path: Path) -> Path:
    return _write_dicom_stack(tmp_path, (0., 2., 4.))


def _write_dicom_stack(tmp_path: Path, positions: tuple[float, ...]) -> Path:
    folder = tmp_path / "dicom"
    folder.mkdir()
    pixels = ct_crop((4, 5, 3)).astype(np.int16)
    for index, z in enumerate(positions):
        plane = sitk.GetImageFromArray(pixels[:, :, index][None])
        plane.SetSpacing((0.5, 0.5, 2.0))
        plane.SetOrigin((0.0, 0.0, z))
        for tag, value in (("0008|0060", "CT"), ("0020|000e", "1.2.3"), ("0020|000d", "1.2"),
                           ("0020|0013", str(index + 1)), ("0008|103e", "Test series")):
            plane.SetMetaData(tag, value)
        writer = sitk.ImageFileWriter()
        writer.KeepOriginalImageUIDOn()  # one series UID across the slices
        writer.SetFileName(str(folder / f"slice{index}.dcm"))
        writer.Execute(plane)
    return folder


def test_dicom_series_converts_to_nifti_once(tmp_path: Path, dicom_folder: Path) -> None:
    listed = medmlx.list_dicom_series(dicom_folder)
    assert [(row["modality"], row["files"]) for row in listed] == [("CT", 3)]
    converted = medmlx.convert_dicom(dicom_folder, tmp_path / "ct.nii.gz")
    assert converted["shape"] == [5, 4, 3] and converted["spacing_mm"] == [0.5, 0.5, 2.0]
    with pytest.raises(FileExistsError):
        medmlx.convert_dicom(dicom_folder, tmp_path / "ct.nii.gz")


def test_dicom_conversion_rejects_displaced_slice(tmp_path: Path) -> None:
    folder = _write_dicom_stack(tmp_path, (0., 1., 4.))
    target = tmp_path / "ct.nii.gz"
    with pytest.raises(ValueError, match="slice"):
        medmlx.convert_dicom(folder, target)
    assert not target.exists()


def test_dicom_conversion_preserves_mixed_integer_ranges(tmp_path: Path) -> None:
    from pydicom.filereader import dcmread

    from tests.dicom import write_ct_stack

    folder = tmp_path / "ct"
    write_ct_stack(folder, num_slices=3, stored_value=-1000)
    for index, bits, value in ((0, 12, 40), (1, 16, 38976)):
        path = folder / f"slice-{index:03}.dcm"
        header = dcmread(path)
        header.BitsStored, header.HighBit, header.PixelRepresentation = bits, bits - 1, 0
        header.PixelData = np.full((10, 12), value, dtype=np.uint16).tobytes()
        header.save_as(path)
    medmlx.convert_dicom(folder, tmp_path / "ct.nii")
    image = nib.load(tmp_path / "ct.nii")
    assert isinstance(image, nib.Nifti1Image)
    assert np.asarray(image.dataobj)[0, 0, :].tolist() == [40, 38976, -1000]


@pytest.mark.parametrize(("tag", "value"), [
    ("PixelSpacing", [2, 2]), ("ImageOrientationPatient", [0, 1, 0, -1, 0, 0]),
    ("PhotometricInterpretation", "MONOCHROME1"),
])
def test_dicom_conversion_checks_every_plane(tmp_path: Path, tag: str, value: object) -> None:
    from pydicom.filereader import dcmread

    from tests.dicom import write_ct_stack

    folder = tmp_path / "ct"
    write_ct_stack(folder)
    path = folder / "slice-002.dcm"
    header = dcmread(path)
    setattr(header, tag, value)
    header.save_as(path)
    if tag == "PhotometricInterpretation":
        row, = medmlx.list_dicom_series(folder)
        assert row["image_input"] is None and "MONOCHROME1" in row["review"][0]
    with pytest.raises(ValueError, match=r"MONOCHROME1|PixelSpacing|ImageOrientationPatient"):
        medmlx.convert_dicom(folder, tmp_path / "ct.nii")
    assert not (tmp_path / "ct.nii").exists()


def test_enhanced_ct_checks_each_frame_position(tmp_path: Path) -> None:
    from pydicom.dataset import Dataset
    from pydicom.filereader import dcmread

    folder = tmp_path / "enhanced"
    folder.mkdir()
    file = folder / "scan.dcm"
    image = sitk.GetImageFromArray(np.arange(60, dtype=np.int16).reshape(3, 4, 5))
    image.SetSpacing((0.5, 0.5, 2.0))
    image.SetMetaData("0008|0060", "CT")
    sitk.WriteImage(image, str(file))
    converted = medmlx.convert_dicom(folder, tmp_path / "regular.nii")
    # One multiframe instance converts to a 3D volume, not (x, y, z, 1).
    assert converted["shape"] == [5, 4, 3] and converted["spacing_mm"] == [0.5, 0.5, 2.0]
    assert cast(nib.Nifti1Image, nib.load(tmp_path / "regular.nii")).shape == (5, 4, 3)
    header = dcmread(file)
    groups = cast(list[Dataset], header.PerFrameFunctionalGroupsSequence)
    measures = Dataset()
    measures.PixelSpacing = [2, 2]
    groups[1].PixelMeasuresSequence = [measures]
    header.save_as(file)
    with pytest.raises(ValueError, match="PixelSpacing"):
        medmlx.convert_dicom(folder, tmp_path / "bad-plane.nii")
    del groups[1].PixelMeasuresSequence
    planes = cast(list[Dataset], groups[1].PlanePositionSequence)
    planes[0].ImagePositionPatient = [0., 0., 1.]
    with file.open("wb") as stream:
        header.save_as(stream)
    target = tmp_path / "uneven.nii"
    with pytest.raises(ValueError, match="slice"):
        medmlx.convert_dicom(folder, target)
    assert not target.exists()


def test_restricted_dicom_conversion(tmp_path: Path, dicom_folder: Path) -> None:
    """Both MCP operations consume the same bounded series and publish the native grid."""
    async def run() -> None:
        async with Client(build_server(tmp_path, restrict_paths=True)) as client:
            listing = await client.call_tool("list_dicom_series", {"directory": dicom_folder.name})
            assert not listing.is_error, listing.content
            result = await client.call_tool("convert_dicom", {
                "directory": dicom_folder.name, "output_path": "converted.nii.gz",
            })
            assert not result.is_error, result.content
    anyio.run(run)
    image = nib.load(tmp_path / "converted.nii.gz")
    assert isinstance(image, nib.Nifti1Image)
    assert image.shape == (5, 4, 3)
    assert image.header.get_zooms() == (0.5, 0.5, 2.0)


@pytest.mark.parametrize("problem", ["writer-failure", "concurrent-output"])
def test_dicom_conversion_preserves_destination_on_write_failure_or_conflict(
    tmp_path: Path, dicom_folder: Path, monkeypatch: pytest.MonkeyPatch, problem: str,
) -> None:
    from medmlx_core import volumes

    target = tmp_path / "ct.nii.gz"
    original = volumes.save_nifti

    def write(image: object, filename: str | Path) -> None:
        if problem == "writer-failure":
            Path(filename).write_bytes(b"partial")
            raise RuntimeError("writer failed")
        target.write_bytes(b"concurrent output")
        original(cast(nib.Nifti1Image, image), filename)

    monkeypatch.setattr(volumes, "save_nifti", write)
    expected = RuntimeError if problem == "writer-failure" else FileExistsError
    with pytest.raises(expected):
        medmlx.convert_dicom(dicom_folder, target)
    if problem == "writer-failure":
        assert not target.exists()
    else:
        assert target.read_bytes() == b"concurrent output"


def test_declared_ct_and_mask_with_identical_voxels(tmp_path: Path, labelled_site: Path) -> None:
    array = np.arange(8, dtype=np.int16).reshape((2, 2, 2))
    nifti = nib.Nifti1Image(array, np.eye(4))
    for filename in ("ct.nii", "mask.nii"):
        nib.save(nifti, tmp_path / filename)
    result = medmlx.run(
        "labelled", root=tmp_path, outputs={"ct": "ct.nii", "mask": "mask.nii"},
        artifacts={
            "ct": {"kind": "synthetic_image", "coordinate_space": "image_physical", "units": "HU"},
            "mask": {"kind": "label_map", "coordinate_space": "image_voxel", "labels": []},
        },
    )
    image = result.summarize("ct")
    assert image["kind"] == "image" and image["value_range"] == [0, 7] and not image["labels"]
    assert len(result.summarize("mask")["labels"]) == 7
    with Image.open(io.BytesIO(result.preview("ct"))) as rendered:
        pixels = np.asarray(rendered)
        assert pixels.max() > pixels.min()
        np.testing.assert_array_equal(pixels[..., 0], pixels[..., 1])
        np.testing.assert_array_equal(pixels[..., 1], pixels[..., 2])


@pytest.mark.parametrize("value", [1, 255])
def test_pixel_mask_counts_and_oriented_overlay(tmp_path: Path, value: int) -> None:
    pixels = np.zeros((20, 40), dtype=np.uint8)
    pixels[:10, :20] = value
    Image.fromarray(pixels).save(tmp_path / "mask.png")
    Image.new("RGB", (40, 20), (20, 40, 60)).save(tmp_path / "frame.png")
    labels = {value: "structure"}
    summary = medmlx.summarize_output("mask.png", root=tmp_path, labels=labels)
    assert summary["shape"] == [20, 40] and summary["spacing_mm"] == []
    assert summary["labels"] == [
        {"value": value, "name": "structure", "pixels": 200, "voxels": None, "volume_ml": None},
    ]
    rendered = medmlx.preview_output(
        "mask.png", image_path="frame.png", root=tmp_path, labels=labels,
    )
    with Image.open(io.BytesIO(rendered)) as preview:
        assert preview.getpixel((100, 60)) != (20, 40, 60)
        assert preview.getpixel((400, 60)) == (20, 40, 60)
        assert preview.getpixel((100, 200)) == (20, 40, 60)
        assert json.loads(preview.info["labels"]) == summary["labels"]


def test_radiograph_overlay_preserves_contrast_above_eight_bits(tmp_path: Path) -> None:
    frame = np.full((16, 16), 512, dtype=np.uint16)
    frame[:, 8:] = 4096
    Image.fromarray(frame).save(tmp_path / "radiograph.png")
    mask = np.zeros(frame.shape, dtype=np.uint8)
    mask[0, 0] = 1
    Image.fromarray(mask).save(tmp_path / "mask.png")
    png = medmlx.preview_output("mask.png", image_path="radiograph.png", root=tmp_path)
    with Image.open(io.BytesIO(png)) as preview:
        assert preview.getpixel((64, 256)) == (0, 0, 0)
        assert preview.getpixel((448, 256)) == (255, 255, 255)


def test_preview_focus_label_zero_handles_empty_and_rejects_nonempty(tmp_path: Path) -> None:
    from medmlx.outputs import preview_with_summary

    affine = np.eye(4)
    ct = np.zeros((8, 8, 4), dtype=np.int16)
    nib.save(nib.Nifti1Image(ct, affine), tmp_path / "ct.nii.gz")
    empty = np.zeros((8, 8, 4), dtype=np.uint8)
    nib.save(nib.Nifti1Image(empty, affine), tmp_path / "empty.nii.gz")
    png, summary = preview_with_summary(
        "empty.nii.gz",
        image_path="ct.nii.gz",
        root=tmp_path,
        labels=None,
        names_from=None,
        artifact_kind="label_map",
        focus_label=0,
    )
    assert summary["labels"] == []
    with Image.open(io.BytesIO(png)) as rendered:
        assert rendered.size[0] == 512

    nonempty = np.zeros((8, 8, 4), dtype=np.uint8)
    nonempty[2:4, 2:4, 2] = 1
    nib.save(nib.Nifti1Image(nonempty, affine), tmp_path / "nonempty.nii.gz")
    with pytest.raises(ValueError, match="Focus label 0"):
        preview_with_summary(
            "nonempty.nii.gz",
            image_path="ct.nii.gz",
            root=tmp_path,
            labels={1: "lesion"},
            names_from="declaration",
            artifact_kind="label_map",
            focus_label=0,
        )


class _DirectedImage(Protocol):
    def SetDirection(self, direction: tuple[float, ...]) -> None: ...


def test_dicom_conversion_matches_sitk_oblique_affine_and_voxels(tmp_path: Path) -> None:
    folder = tmp_path / "oblique"
    folder.mkdir()
    pixels = (np.arange(3 * 4 * 5, dtype=np.int16).reshape(3, 4, 5) * 10) - 200
    theta = np.deg2rad(20.0)
    c, s = float(np.cos(theta)), float(np.sin(theta))
    direction = (c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0)
    for z in range(3):
        plane = sitk.GetImageFromArray(pixels[z : z + 1])
        plane.SetSpacing((0.75, 0.85, 2.5))
        plane.SetOrigin((-10.0, 20.0, -5.0 + z * 2.5))
        cast(_DirectedImage, plane).SetDirection(direction)
        for tag, value in (
            ("0008|0060", "CT"), ("0020|000e", "1.2.99"), ("0020|000d", "1.2.9"),
            ("0020|0013", str(z + 1)), ("0008|103e", "Oblique CT"),
        ):
            plane.SetMetaData(tag, value)
        writer = sitk.ImageFileWriter()
        writer.KeepOriginalImageUIDOn()
        writer.SetFileName(str(folder / f"slice{z}.dcm"))
        writer.Execute(plane)

    # Reference written directly by SimpleITK.
    reader = sitk.ImageSeriesReader()
    files = reader.GetGDCMSeriesFileNames(str(folder), "1.2.99")
    reader.SetFileNames(files)
    sitk_ref_path = tmp_path / "ref.nii.gz"
    sitk.WriteImage(reader.Execute(), str(sitk_ref_path))

    fast_path = tmp_path / "fast.nii.gz"
    medmlx.convert_dicom(folder, fast_path)
    ref = cast(nib.Nifti1Image, nib.load(sitk_ref_path))
    fast = cast(nib.Nifti1Image, nib.load(fast_path))
    assert fast.shape == ref.shape
    assert fast.get_data_dtype() == ref.get_data_dtype()
    assert fast.header.get_zooms() == pytest.approx(ref.header.get_zooms(), rel=1e-6)
    assert ref.affine is not None and fast.affine is not None
    np.testing.assert_allclose(fast.affine, ref.affine, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(fast.dataobj), np.asarray(ref.dataobj))


def test_summarize_output_with_image_path_computes_roi_stats_and_geometry(tmp_path: Path) -> None:
    affine = np.diag([2.0, 3.0, 4.0, 1.0])
    affine[:3, 3] = [10.0, 20.0, 30.0]
    scan = np.zeros((10, 10, 6), dtype=np.float32)
    mask = np.zeros((10, 10, 6), dtype=np.uint8)
    # 3 x 2 x 2 box (12 voxels) at i in [1,4), j in [2,4), k in [1,3)
    mask[1:4, 2:4, 1:3] = 1
    roi_values = np.arange(10, 130, 10, dtype=np.float32).reshape(3, 2, 2)
    scan[1:4, 2:4, 1:3] = roi_values
    nib.save(nib.Nifti1Image(scan, affine), tmp_path / "scan.nii.gz")
    nib.save(nib.Nifti1Image(mask, affine), tmp_path / "mask.nii.gz")

    summary = medmlx.summarize_output(
        "mask.nii.gz", image_path="scan.nii.gz", labels={1: "lesion"}, root=tmp_path,
    )
    row = summary["labels"][0]
    assert row["voxels"] == 12
    assert row["volume_ml"] == round(12 * 24 / 1000.0, 3)
    stats = row.get("intensity")
    assert stats is not None
    assert stats["mean"] == pytest.approx(float(roi_values.mean()))
    assert stats["median"] == pytest.approx(float(np.median(roi_values)))
    assert stats["std"] == pytest.approx(float(roi_values.std()))
    assert stats["iqr"] == pytest.approx(
        float(np.percentile(roi_values, 75) - np.percentile(roi_values, 25))
    )
    assert stats["p5"] == pytest.approx(float(np.percentile(roi_values, 5)))
    assert stats["p95"] == pytest.approx(float(np.percentile(roi_values, 95)))
    assert row.get("bbox_ijk") == [[1, 4], [2, 4], [1, 3]]
    assert row.get("bbox_mm") == [6.0, 6.0, 8.0]
    assert row.get("centroid_ijk") == [2.0, 2.5, 1.5]
    assert row.get("centroid_mm") == [14.0, 27.5, 36.0]
    expected_eq_diam = round(2.0 * (3.0 * (12 * 24.0) / (4.0 * np.pi)) ** (1.0 / 3.0), 3)
    assert row.get("equivalent_diameter_mm") == pytest.approx(expected_eq_diam, abs=1e-3)
    # In-plane center-to-center max distance for i in {1,2,3} (4 mm) x j in {2,3} (3 mm) = 5 mm.
    assert row.get("axial_longest_diameter_mm") == pytest.approx(5.0, abs=1e-3)

    # Also verify via restricted MCP summarize_output.
    async def check_mcp() -> None:
        async with Client(build_server(tmp_path, restrict_paths=True)) as client:
            res = await client.call_tool(
                "summarize_output", {"path": "mask.nii.gz", "image_path": "scan.nii.gz"},
            )
            mcp_summary = tool_json(res, OutputSummary)
            assert mcp_summary["labels"][0].get("axial_longest_diameter_mm") == pytest.approx(5.0)

    anyio.run(check_mcp)


def test_preview_output_axes_montage_windows_focus_and_grid(tmp_path: Path) -> None:
    affine = np.diag([1.0, 1.0, 2.0, 1.0])
    scan = ct_crop((16, 16, 12)).astype(np.int16)
    mask = np.zeros((16, 16, 12), dtype=np.uint8)
    mask[3:8, 3:8, 2:10] = 1
    mask[10:13, 10:13, 4:8] = 2
    nib.save(nib.Nifti1Image(scan, affine), tmp_path / "ct.nii.gz")
    nib.save(nib.Nifti1Image(mask, affine), tmp_path / "mask.nii.gz")

    coronal = medmlx.preview_output(
        "mask.nii.gz", image_path="ct.nii.gz", root=tmp_path, axis="coronal", slice_index=5,
        window="lung", grid_overlay=True,
    )
    sagittal = medmlx.preview_output(
        "mask.nii.gz", image_path="ct.nii.gz", root=tmp_path, axis="sagittal", window="bone",
    )
    ortho = medmlx.preview_output(
        "mask.nii.gz", image_path="ct.nii.gz", root=tmp_path, axis="orthoview",
        window=[-100.0, 200.0], focus_label=1,
    )
    montage = medmlx.preview_output(
        "mask.nii.gz", image_path="ct.nii.gz", root=tmp_path, montage=4, window="liver",
        grid_overlay=True,
    )
    for blob in (coronal, sagittal, ortho, montage):
        with Image.open(io.BytesIO(blob)) as pic:
            assert pic.format == "PNG"
    with Image.open(io.BytesIO(ortho)) as ortho_pic:
        assert ortho_pic.width == 3 * 384 + 16
    with Image.open(io.BytesIO(coronal)) as cor_pic, Image.open(io.BytesIO(sagittal)) as sag_pic:
        assert cor_pic.size != ortho_pic.size and sag_pic.format == "PNG"
    # Window presets alter grayscale intensity mapping, and grid_overlay applies on axial QC panels.
    lung_plain = medmlx.preview_output("ct.nii.gz", root=tmp_path, window="lung", slice_index=6)
    bone_plain = medmlx.preview_output("ct.nii.gz", root=tmp_path, window="bone", slice_index=6)
    assert lung_plain != bone_plain
    focus_plain = medmlx.preview_output(
        "mask.nii.gz", image_path="ct.nii.gz", root=tmp_path, focus_label=1, grid_overlay=False,
    )
    focus_grid = medmlx.preview_output(
        "mask.nii.gz", image_path="ct.nii.gz", root=tmp_path, focus_label=1, grid_overlay=True,
    )
    assert focus_grid != focus_plain

    with pytest.raises(ValueError, match="window"):
        medmlx.preview_output("ct.nii.gz", root=tmp_path, window="bogus_preset")
    with pytest.raises(ValueError, match="slice_index"):
        medmlx.preview_output("ct.nii.gz", root=tmp_path, slice_index=99)
    with pytest.raises(ValueError, match="orthoview"):
        medmlx.preview_output("ct.nii.gz", root=tmp_path, axis="orthoview", slice_index=1)
    with pytest.raises(ValueError, match="montage"):
        medmlx.preview_output("ct.nii.gz", root=tmp_path, slice_index=1, montage=4)
    with pytest.raises(ValueError, match="Focus label 7 is not present"):
        medmlx.preview_output("mask.nii.gz", root=tmp_path, montage=4, focus_label=7)


def test_corrupt_gzip_nifti_raises_clean_value_error(
    model_site: Path, tmp_path: Path,
) -> None:
    from medmlx import grids

    # A .nii.gz whose gzip stream ends before its trailer.
    src = tmp_path / "valid.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((4, 4, 4), dtype=np.uint8), np.eye(4)), src)
    raw = src.read_bytes()
    corrupt = tmp_path / "corrupt.nii.gz"
    corrupt.write_bytes(raw[: max(24, len(raw) - 6)])

    for call in (
        lambda: medmlx.summarize_output(corrupt),
        lambda: medmlx.preview_output(corrupt),
        lambda: grids.check_paths({"scan": corrupt}),
    ):
        with pytest.raises(ValueError):
            call()

    checked = medmlx.check_run(
        "threshold", image_path=corrupt.name, output_path="out.json", root=tmp_path,
    )
    assert checked["image_checks"] and checked["image_checks"][0]["valid"] is False
