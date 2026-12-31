"""Checks on 2D image files opened with Pillow, which the caller installs."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL.Image import Image


def exceeds_8_bits(image: Image) -> bool:
    """Whether an opened image stores more than 8 bits per channel.

    Pillow opens 16-bit color as 8-bit RGB and keeps only the high byte, so a
    12-bit scan becomes almost black. It clips integer and float gray to 255 on
    conversion to RGB, so a 16-bit scan becomes almost white. Neither reports an
    error. Call this right after ``Image.open``: the stored depth of a color PNG
    is lost once its pixels are read.
    """
    from PIL.ImageFile import ImageFile
    from PIL.TiffImagePlugin import BITSPERSAMPLE, TiffImageFile

    if image.mode == "F" or image.mode.startswith("I"):
        return True
    if isinstance(image, TiffImageFile):
        return max(image.tag_v2.get(BITSPERSAMPLE, (1,))) > 8
    return isinstance(image, ImageFile) and any(
        str(tile.args).endswith(";16B") for tile in image.tile
    )


__all__ = ["exceeds_8_bits"]
