"""Synthetic benchmark images.

These are generated in memory from fixed seeds. They stand in for portraits,
landscapes, architecture, illustrations, and texture. They are not photographs,
and this repository does not download or republish a public image dataset.
"""

import hashlib
import random

from PIL import Image

from image import PixImage

from benchmarks.configurations import canonicalSize

# Lanczos resample of the full canonical frame. The benchmark does not crop.
resizeInterpolation = Image.Resampling.LANCZOS

def _canvas(size, color):
    return [[color for _x in range(size)] for _y in range(size)]

def _fill_rect(pix, x0, y0, x1, y1, color):
    height = len(pix)
    width = len(pix[0])
    for y in range(max(0, y0), min(height, y1)):
        row = pix[y]
        for x in range(max(0, x0), min(width, x1)):
            row[x] = color

def _fill_ellipse(pix, cx, cy, rx, ry, color):
    if rx < 1 or ry < 1:
        return
    height = len(pix)
    width = len(pix[0])
    y0 = max(0, cy - ry)
    y1 = min(height, cy + ry + 1)
    x0 = max(0, cx - rx)
    x1 = min(width, cx + rx + 1)
    for y in range(y0, y1):
        ny = (y - cy) / ry
        row = pix[y]
        for x in range(x0, x1):
            nx = (x - cx) / rx
            if nx * nx + ny * ny <= 1.0:
                row[x] = color

def portrait(size):
    pix = _canvas(size, (36, 64, 112))
    cx = size // 2
    cy = int(size * 0.48)
    _fill_ellipse(pix, cx, cy, int(size * 0.24), int(size * 0.32), (214, 168, 138))
    _fill_ellipse(pix, cx, int(size * 0.30), int(size * 0.26), int(size * 0.16), (92, 58, 42))
    eyeY = int(size * 0.46)
    eyeDx = int(size * 0.08)
    _fill_ellipse(pix, cx - eyeDx, eyeY, max(2, size // 28), max(2, size // 36), (250, 250, 250))
    _fill_ellipse(pix, cx + eyeDx, eyeY, max(2, size // 28), max(2, size // 36), (250, 250, 250))
    _fill_ellipse(pix, cx - eyeDx, eyeY, max(1, size // 55), max(1, size // 55), (40, 40, 40))
    _fill_ellipse(pix, cx + eyeDx, eyeY, max(1, size // 55), max(1, size // 55), (40, 40, 40))
    _fill_rect(
        pix, cx - size // 10, int(size * 0.62), cx + size // 10, int(size * 0.66), (150, 72, 78)
    )
    return PixImage(size, size, pix)

def landscape(size):
    pix = _canvas(size, (0, 0, 0))
    horizon = int(size * 0.62)
    for y in range(size):
        if y < horizon:
            blend = y / max(1, horizon)
            color = (
                int(120 + 80 * blend),
                int(180 - 40 * blend),
                int(230 - 30 * blend),
            )
        else:
            blend = (y - horizon) / max(1, size - horizon)
            color = (int(70 + 40 * blend), int(120 - 30 * blend), int(50 + 20 * blend))
        pix[y] = [color for _x in range(size)]
    _fill_ellipse(pix, int(size * 0.78), int(size * 0.28), size // 10, size // 10, (250, 220, 90))
    _fill_ellipse(pix, int(size * 0.22), horizon - size // 30, size // 7, size // 14, (70, 110, 70))
    _fill_ellipse(pix, int(size * 0.48), horizon - size // 40, size // 5, size // 10, (50, 90, 55))
    return PixImage(size, size, pix)

def architecture(size):
    pix = _canvas(size, (186, 206, 220))
    _fill_rect(pix, 0, int(size * 0.72), size, size, (90, 90, 96))
    left = int(size * 0.18)
    right = int(size * 0.82)
    top = int(size * 0.16)
    _fill_rect(pix, left, top, right, int(size * 0.78), (210, 205, 196))
    _fill_rect(pix, left, top, right, top + max(2, size // 40), (150, 80, 70))
    gap = max(4, size // 12)
    window = max(3, size // 18)
    y = top + gap
    while y + window < int(size * 0.70):
        x = left + gap
        while x + window < right - gap // 2:
            _fill_rect(pix, x, y, x + window, y + window, (70, 110, 150))
            x += window + gap
        y += window + gap
    _fill_rect(
        pix, size // 2 - size // 14, int(size * 0.52), size // 2 + size // 14, int(size * 0.78),
        (96, 64, 48),
    )
    return PixImage(size, size, pix)

def illustration(size):
    pix = _canvas(size, (245, 236, 210))
    _fill_ellipse(pix, int(size * 0.32), int(size * 0.40), size // 5, size // 5, (220, 70, 60))
    _fill_rect(pix, int(size * 0.48), int(size * 0.22), int(size * 0.86), int(size * 0.70), (40, 90, 170))
    _fill_ellipse(pix, int(size * 0.62), int(size * 0.72), size // 4, size // 8, (240, 190, 40))
    _fill_rect(pix, int(size * 0.08), int(size * 0.78), int(size * 0.40), int(size * 0.92), (30, 140, 90))
    return PixImage(size, size, pix)

def texture(size, seed):
    chooser = random.Random(seed)
    pix = _canvas(size, (0, 0, 0))
    cell = max(4, size // 16)
    for y in range(size):
        row = pix[y]
        for x in range(size):
            block = ((x // cell) + (y // cell)) % 2
            base = 40 if block == 0 else 180
            noise = chooser.randrange(-18, 19)
            value = max(0, min(255, base + noise))
            stripe = 30 if (y // max(1, cell // 2)) % 2 == 0 else 0
            row[x] = (value, max(0, min(255, value - stripe)), max(0, min(255, 255 - value)))
    return PixImage(size, size, pix)

_CATALOG = (
    ("portrait", "portrait", "development", 1, portrait),
    ("landscape", "landscape", "development", 2, landscape),
    ("architecture", "architecture", "development", 3, architecture),
    ("illustration", "illustration", "test", 4, illustration),
    ("texture", "texture", "test", 5, texture),
)

def copy_image(image):
    return PixImage(image.width, image.height, [row[:] for row in image.pix])

def image_sha256(image):
    digest = hashlib.sha256()
    digest.update(image.width.to_bytes(4, "little"))
    digest.update(image.height.to_bytes(4, "little"))
    for row in image.pix:
        for red, green, blue in row:
            digest.update(bytes((red, green, blue)))
    return digest.hexdigest()

def _generate(name, seed, size):
    if name == "texture":
        return texture(size, seed)
    if name == "portrait":
        return portrait(size)
    if name == "landscape":
        return landscape(size)
    if name == "architecture":
        return architecture(size)
    if name == "illustration":
        return illustration(size)
    raise ValueError(f"unknown image {name}")

def resize_image(image, size):
    if size == image.width and size == image.height:
        return copy_image(image)
    resized = image.toPil().resize((size, size), resizeInterpolation)
    return PixImage.fromPil(resized)

def load_dataset(size=canonicalSize):
    records = []
    for image_id, category, split, seed, _builder in _CATALOG:
        image = _generate(category, seed, size)
        records.append({
            "image_id": image_id,
            "category": category,
            "split": split,
            "seed": seed,
            "license": "synthetic; generated in this repository; no third-party image",
            "source": "benchmarks/datasets.py",
            "sha256": image_sha256(image),
            "image": image,
        })
    return records

def image_at(record, size):
    return resize_image(record["image"], size)
