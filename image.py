from typing import Any

from PIL import Image

from algorithm import (
    Region,
    applyConvolution,
    averageColor,
    calculateEntropy,
    checkedRegion,
    entropyBins,
    regionAverageAndSSE,
    rgbToGreyscale,
    sobelEdgeStrength,
    sobelHorizontal,
    sobelVertical,
)
from metrics import calculateRegionSSE, mseMax, normalizedMseScore
from renderer import fillRegion

__all__ = [
    "PixImage",
    "Region",
    "normalizedMseScore",
    "applyConvolution",
    "averageColor",
    "calculateEntropy",
    "calculateRegionSSE",
    "checkedRegion",
    "entropyBins",
    "fillRegion",
    "mseMax",
    "regionAverageAndSSE",
    "rgbToGreyscale",
    "rgbUint8FromPil",
    "sobelEdgeStrength",
    "sobelHorizontal",
    "sobelVertical",
]

# =============================================================================
# Shared image and region primitives
# =============================================================================

class PixImage:
    def __init__(self, width, height, pix):
        self.width = width
        self.height = height
        self.pix = pix

    @staticmethod
    def _flatRgb(pilImage):
        return list[Any](pilImage.get_flattened_data())

    @staticmethod
    def fromPil(pilImage):
        rgbImage = pilImage.convert("RGB")
        width, height = rgbImage.size
        flat = PixImage._flatRgb(rgbImage)
        pix = [
            [flat[row * width + col] for col in range(width)]
            for row in range(height)
        ]
        return PixImage(width, height, pix)

    def getPixel(self, row, col):
        return self.pix[row][col]

    def luminance(self, row, col):
        r, g, b = self.getPixel(row, col)
        return int(round(0.299 * r + 0.587 * g + 0.114 * b))

    def toPil(self):
        image = Image.new("RGB", (self.width, self.height))
        pixels = image.load()
        for row in range(self.height):
            for col in range(self.width):
                pixels[col, row] = self.pix[row][col]
        return image

# -----------------------------------------------------------------------------
# RGB uint8 conversion
# Output pixels are RGB uint8, stored as pix[row][column].
# Mode L copies its channel. Mode 1 uses 0 for black and 255 for white.
# An L or 1 transparency value marks that one grey sample as transparent.
# Alpha blends that color over rgbBackground with integer arithmetic.
# Modes other than 1, L, LA, P, RGB, and RGBA are rejected.
# -----------------------------------------------------------------------------

rgbBackground = (255, 255, 255)

def _requireInteger(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value

def _requirePositiveInteger(value, name):
    value = _requireInteger(value, name)
    if value < 1:
        raise ValueError(f"{name} must be at least 1")
    return value

def _requireUint8(value, name):
    value = _requireInteger(value, name)
    if value < 0 or value > 255:
        raise ValueError(f"{name} must be from 0 to 255")
    return value

def _requireRgbColor(color):
    if not isinstance(color, (tuple, list)) or len(color) != 3:
        raise ValueError("background must be RGB uint8")
    return (
        _requireUint8(color[0], "red"),
        _requireUint8(color[1], "green"),
        _requireUint8(color[2], "blue"),
    )

def _blendChannel(source, alpha, background):
    return (source * alpha + background * (255 - alpha) + 127) // 255

def _blendRgb(color, alpha, background):
    if alpha >= 255:
        return color
    if alpha <= 0:
        return background
    return (
        _blendChannel(color[0], alpha, background[0]),
        _blendChannel(color[1], alpha, background[1]),
        _blendChannel(color[2], alpha, background[2]),
    )

def checkedRgbUint8(width, height, pix):
    width = _requirePositiveInteger(width, "width")
    height = _requirePositiveInteger(height, "height")
    if len(pix) != height:
        raise ValueError("image height does not match its pixels")
    rows = []
    for row in pix:
        if len(row) != width:
            raise ValueError("image width does not match its pixels")
        checked = []
        for pixel in row:
            if not isinstance(pixel, (tuple, list)) or len(pixel) != 3:
                raise ValueError("pixel must be RGB uint8")
            checked.append((
                _requireUint8(pixel[0], "red"),
                _requireUint8(pixel[1], "green"),
                _requireUint8(pixel[2], "blue"),
            ))
        rows.append(checked)
    return PixImage(width, height, rows)

def _flatPixels(pilImage):
    width, height = pilImage.size
    flat = list(pilImage.getdata())
    if len(flat) != width * height:
        raise ValueError("image size does not match its pixels")
    return width, height, flat

def _rowsOf(width, height, pixels):
    rows = []
    index = 0
    for row in range(height):
        rows.append(pixels[index:index + width])
        index += width
    return checkedRgbUint8(width, height, rows)

def _bitToUint8(sample, name):
    bit = _requireInteger(sample, name)
    if bit == 0:
        return 0
    if bit == 1 or bit == 255:
        return 255
    raise ValueError(f"{name} must be 0 or 1")

def _greyTransparency(pilImage, mode):
    transparency = pilImage.info.get("transparency")
    if transparency is None:
        return None
    if mode == "1":
        return _bitToUint8(transparency, "grayscale transparency")
    return _requireUint8(transparency, "grayscale transparency")

def _greyPixels(flat, transparency, background, mode):
    pixels = []
    for sample in flat:
        if mode == "1":
            grey = _bitToUint8(sample, "grayscale")
        else:
            grey = _requireUint8(sample, "grayscale")
        color = (grey, grey, grey)
        alpha = 0 if transparency is not None and grey == transparency else 255
        pixels.append(_blendRgb(color, alpha, background))
    return pixels

def _laPixels(flat, background):
    pixels = []
    for sample in flat:
        if not isinstance(sample, tuple) or len(sample) != 2:
            raise ValueError("LA pixel must be grey and alpha")
        grey = _requireUint8(sample[0], "grayscale")
        alpha = _requireUint8(sample[1], "alpha")
        pixels.append(_blendRgb((grey, grey, grey), alpha, background))
    return pixels

def _rgbPixels(flat, background, withAlpha):
    pixels = []
    channels = 4 if withAlpha else 3
    for sample in flat:
        if not isinstance(sample, tuple) or len(sample) != channels:
            raise ValueError("pixel must be RGB uint8")
        color = (
            _requireUint8(sample[0], "red"),
            _requireUint8(sample[1], "green"),
            _requireUint8(sample[2], "blue"),
        )
        alpha = _requireUint8(sample[3], "alpha") if withAlpha else 255
        pixels.append(_blendRgb(color, alpha, background))
    return pixels

def _paletteColor(palette, index):
    start = index * 3
    if start + 2 >= len(palette):
        raise ValueError("palette index is out of bounds")
    return (
        _requireUint8(palette[start], "red"),
        _requireUint8(palette[start + 1], "green"),
        _requireUint8(palette[start + 2], "blue"),
    )

def _paletteAlpha(pilImage, index):
    transparency = pilImage.info.get("transparency")
    if transparency is None:
        return 255
    if isinstance(transparency, (bytes, bytearray)):
        if index >= len(transparency):
            return 255
        return _requireUint8(transparency[index], "alpha")
    if isinstance(transparency, int) and not isinstance(transparency, bool):
        return 0 if index == transparency else 255
    raise ValueError("palette transparency must be an index or uint8 alphas")

def _palettePixels(pilImage, flat, background):
    palette = pilImage.getpalette()
    if not palette:
        raise ValueError("palette image has no palette")
    pixels = []
    for sample in flat:
        index = _requireInteger(sample, "palette index")
        if index < 0:
            raise ValueError("palette index is out of bounds")
        color = _paletteColor(palette, index)
        alpha = _paletteAlpha(pilImage, index)
        pixels.append(_blendRgb(color, alpha, background))
    return pixels

def rgbUint8FromPil(pilImage, background=rgbBackground):
    background = _requireRgbColor(background)
    mode = pilImage.mode
    width, height, flat = _flatPixels(pilImage)
    if mode in ("1", "L"):
        pixels = _greyPixels(
            flat, _greyTransparency(pilImage, mode), background, mode
        )
    elif mode == "LA":
        pixels = _laPixels(flat, background)
    elif mode == "RGB":
        pixels = _rgbPixels(flat, background, withAlpha=False)
    elif mode == "RGBA":
        pixels = _rgbPixels(flat, background, withAlpha=True)
    elif mode == "P":
        pixels = _palettePixels(pilImage, flat, background)
    else:
        raise ValueError(f"mode {mode} has no conversion policy")
    return _rowsOf(width, height, pixels)
