import json
import math

import numpy as np

from configuration import ReconstructionConfig
from engine import reconstruct
from image import PixImage
from metrics import (
    calculateRegionSSE,
    evaluate,
    exportMetrics,
    shapeEfficiency,
    ssimWindow,
)

def solid(height, width, color):
    pix = [[color for _col in range(width)] for _row in range(height)]
    return PixImage(width, height, pix)

def test_window_and_identical_images():
    assert ssimWindow(8, 6) == 5
    assert ssimWindow(7, 9) == 7
    assert ssimWindow(4, 4) == 3
    assert ssimWindow(3, 5) == 3
    assert ssimWindow(2, 8) is None

    image = solid(8, 8, (10, 20, 30))
    metrics = evaluate(image, image)
    assert metrics["sse"] == 0.0
    assert metrics["mse"] == 0.0
    assert math.isinf(metrics["psnr"])
    assert metrics["ssim"] == 1.0
    assert metrics["normalizedMseScore"] == 100.0
    assert metrics["edgePreservation"] == 1.0
    exported = exportMetrics(metrics)
    assert exported["psnr"] is None
    json.dumps(exported)

    small = solid(4, 4, (5, 5, 5))
    assert evaluate(small, small)["ssim"] == 1.0
    tiny = evaluate(solid(2, 2, (0, 0, 0)), solid(2, 2, (0, 0, 0)))
    assert tiny["ssim"] is None
    assert math.isinf(tiny["psnr"])
    assert exportMetrics(tiny)["ssim"] is None

def test_known_pixel_error():
    original = solid(8, 8, (0, 0, 0))
    changed = solid(8, 8, (0, 0, 0))
    changed.pix[0][0] = (1, 0, 0)
    metrics = evaluate(original, changed)
    scannedSse, scannedMse = calculateRegionSSE(original, changed, 0, 0, 8, 8)
    assert metrics["sse"] == scannedSse == 1
    assert metrics["mse"] == scannedMse == 1 / (8 * 8 * 3)
    expectedPsnr = 10 * math.log10((255 ** 2) / metrics["mse"])
    assert abs(metrics["psnr"] - expectedPsnr) < 1e-8
    assert metrics["normalizedMseScore"] == 100.0 * (1.0 - metrics["mse"] / (255 ** 2))
    assert 0.0 < metrics["ssim"] < 1.0

    array = np.zeros((8, 8, 3), dtype=np.float64)
    edited = array.copy()
    edited[0, 0, 0] = 1
    fromArray = evaluate(array, edited)
    assert fromArray["sse"] == 1.0
    assert fromArray["mse"] == 1.0 / 192.0

def test_dimension_mismatch():
    try:
        evaluate(solid(4, 4, (0, 0, 0)), solid(4, 5, (0, 0, 0)))
        raise AssertionError("mismatched shapes were accepted")
    except ValueError as error:
        assert str(error) == "Image dimensions must match"

def test_edge_preservation_zero_gradient():
    black = solid(8, 8, (0, 0, 0))
    white = solid(8, 8, (255, 255, 255))
    assert evaluate(black, white)["edgePreservation"] == 1.0
    step = solid(8, 8, (0, 0, 0))
    for y in range(8):
        for x in range(4, 8):
            step.pix[y][x] = (255, 255, 255)
    assert evaluate(step, step)["edgePreservation"] == 1.0
    assert evaluate(black, step)["edgePreservation"] == 0.0

def test_shape_efficiency_is_pixels_per_shape():
    assert shapeEfficiency(8, 6, 4) == 12
    try:
        shapeEfficiency(8, 6, 0)
        raise AssertionError("zero count was accepted")
    except ValueError as error:
        assert "positive" in str(error)

def sampleImage():
    pix = []
    for y in range(6):
        row = []
        for x in range(8):
            row.append(((x * 30) % 256, (y * 40) % 256, (x * 7 + y * 11) % 256))
        pix.append(row)
    return PixImage(8, 6, pix)

def test_reconstruction_uses_rendered_metrics():
    image = sampleImage()
    result = reconstruct(image, ReconstructionConfig(50, "recursive", "square", 1, 1))
    metrics = result.metrics
    assert metrics["sse"] == 3800
    assert metrics["mse"] == 3800 / (8 * 6 * 3)
    assert metrics["count"] == 40
    assert metrics["shapeEfficiency"] == 48 / 40
    assert ssimWindow(image.height, image.width) == 5
    assert metrics["ssim"] is not None
    assert metrics["seconds"] >= 0
    assert metrics["peakBytes"] > 0

    perfect = reconstruct(image, ReconstructionConfig(80, "recursive", "rectangle", 1, 1))
    assert perfect.metrics["sse"] == 0
    assert math.isinf(perfect.metrics["psnr"])
    assert perfect.metrics["ssim"] == 1.0
    assert perfect.metrics["normalizedMseScore"] == 100.0
    assert perfect.metrics["edgePreservation"] == 1.0
    assert exportMetrics(perfect.metrics)["psnr"] is None
