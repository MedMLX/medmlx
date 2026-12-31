"""Stored bit depth is read from the file, because Pillow opens 16-bit color as 8-bit RGB."""

import struct
import zlib
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

from medmlx_core.images import exceeds_8_bits

type Pixels = NDArray[np.uint8] | NDArray[np.uint16]


def _write_png(path: Path, pixels: Pixels) -> None:
    height, width = pixels.shape[:2]
    color_type = {1: 0, 2: 4, 3: 2, 4: 6}[pixels.reshape(height, width, -1).shape[2]]
    rows = pixels.astype(pixels.dtype.newbyteorder(">")).reshape(height, -1)
    raw = b"".join(b"\0" + row.tobytes() for row in rows)

    def chunk(name: bytes, body: bytes) -> bytes:
        checksum = zlib.crc32(name + body)
        return struct.pack(">I", len(body)) + name + body + struct.pack(">I", checksum)

    header = struct.pack(">IIBBBBB", width, height, 8 * pixels.itemsize, color_type, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    )


def _write_tiff(path: Path, pixels: Pixels, order: str) -> None:
    """Write one uncompressed strip with the tags Pillow needs, in either byte order."""
    height, width = pixels.shape[:2]
    channels = pixels.reshape(height, width, -1).shape[2]
    data = pixels.astype(pixels.dtype.newbyteorder("<" if order == "<" else ">")).tobytes()
    depths = struct.pack(f"{order}{channels}H", *[8 * pixels.itemsize] * channels)
    offset = 8 + len(depths)
    short, long = 3, 4
    tags = [
        (256, long, 1, width), (257, long, 1, height), (258, short, channels, 8),
        (259, short, 1, 1), (262, short, 1, 2 if channels == 3 else 1),
        (273, long, 1, offset), (277, short, 1, channels), (278, long, 1, height),
        (279, long, 1, len(data)),
    ]
    entries = b""
    for tag, kind, count, value in tags:
        if kind == short and count == 1:
            value = 8 * pixels.itemsize if tag == 258 else value
            entries += struct.pack(f"{order}HHIHH", tag, kind, count, value, 0)
        else:
            entries += struct.pack(f"{order}HHII", tag, kind, count, value)
    mark = b"II" if order == "<" else b"MM"
    path.write_bytes(
        mark + struct.pack(f"{order}HI", 42, offset + len(data)) + depths + data
        + struct.pack(f"{order}H", len(tags)) + entries + struct.pack(f"{order}I", 0)
    )


@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("file_format", ["png", "tiff<", "tiff>"])
def test_only_high_bit_depth_files_exceed_8_bits(
    channels: int, file_format: str, tmp_path: Path
) -> None:
    ramp = np.linspace(0, 4095, 64 * channels).reshape(8, 8, channels)
    shape = (8, 8) if channels == 1 else (8, 8, channels)
    stored: list[Pixels] = [
        (ramp / 16).astype(np.uint8).reshape(shape), ramp.astype(np.uint16).reshape(shape)
    ]
    for pixels in stored:
        path = tmp_path / f"{pixels.dtype}"
        if file_format == "png":
            _write_png(path, pixels)
        else:
            _write_tiff(path, pixels, file_format[-1])
        with Image.open(path) as image:
            assert exceeds_8_bits(image) is (pixels.itemsize == 2)
            if pixels.itemsize == 2 and channels == 3:
                # The failure this check prevents: Pillow keeps only the high byte.
                assert np.asarray(image).max() == 15


@pytest.mark.parametrize(("mode", "expected"), [("RGB", False), ("L", False), ("F", True)])
def test_images_without_a_file_use_their_mode(mode: str, expected: bool) -> None:
    assert exceeds_8_bits(Image.new(mode, (4, 4))) is expected
