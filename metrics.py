import math
import time
import tracemalloc

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from algorithm import sobelEdgeStrength

# =============================================================================
# Image metrics
# Quality numbers compare the original with the rendered, quantized image.
# Split scoring keeps its own continuous SSE and does not use this module.
# =============================================================================

dataRange = 255
mseMax = dataRange ** 2

def calculateRegionSSE(imageA, imageB, x0, y0, x1, y1):
    sse = 0
    count = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            r1, g1, b1 = imageA.getPixel(y, x)
            r2, g2, b2 = imageB.getPixel(y, x)
            sse += (r1 - r2) ** 2 + (g1 - g2) ** 2 + (b1 - b2) ** 2
            count += 1

    if count == 0:
        return 0, 0.0

    mse = sse / (3 * count)
    return sse, mse

def normalizedMseScore(mse):
    # 100 when the rendered image matches. This is not classification accuracy.
    return 100.0 * (1.0 - (mse / mseMax))

def _asRgb(image):
    pixels = image.pix if hasattr(image, "pix") else image
    array = np.asarray(pixels, dtype=np.float64)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("image must be RGB")
    if array.size == 0:
        raise ValueError("image must contain at least one pixel")
    return array

def ssimWindow(height, width):
    # Default SSIM window is 7. A shorter side uses the largest odd window
    # that fits, and that window is at least 3. Below that, SSIM is unavailable.
    side = min(height, width)
    if side < 3:
        return None
    window = 7 if side >= 7 else side
    if window % 2 == 0:
        window -= 1
    return window

def _structuralSimilarity(original, reconstructed):
    window = ssimWindow(original.shape[0], original.shape[1])
    if window is None:
        return None
    value = structural_similarity(
        original,
        reconstructed,
        channel_axis=-1,
        data_range=dataRange,
        win_size=window,
    )
    return float(value)

def _psnr(original, reconstructed, mse):
    if mse == 0.0:
        return float("inf")
    return float(peak_signal_noise_ratio(original, reconstructed, data_range=dataRange))

class _EdgeView:
    def __init__(self, array):
        self.height = int(array.shape[0])
        self.width = int(array.shape[1])
        self._array = array

    def getPixel(self, row, col):
        pixel = self._array[row, col]
        return int(pixel[0]), int(pixel[1]), int(pixel[2])

def _edgeSource(image, array):
    if hasattr(image, "getPixel"):
        return image
    return _EdgeView(array)

def edgePreservation(original, reconstructed):
    # Cosine similarity of Sobel magnitudes. Both maps zero means there is
    # no edge direction to compare, so the score is 1. One zero map scores 0.
    # Two flat colors of different brightness therefore score 1.
    left = np.asarray(sobelEdgeStrength(original), dtype=np.float64).ravel()
    right = np.asarray(sobelEdgeStrength(reconstructed), dtype=np.float64).ravel()
    if np.array_equal(left, right):
        return 1.0
    leftNorm = float(np.linalg.norm(left))
    rightNorm = float(np.linalg.norm(right))
    if leftNorm == 0.0 or rightNorm == 0.0:
        return 0.0
    cosine = float(np.dot(left, right) / (leftNorm * rightNorm))
    return max(-1.0, min(1.0, cosine))

def evaluate(original, reconstructed):
    left = _asRgb(original)
    right = _asRgb(reconstructed)
    if left.shape != right.shape:
        raise ValueError("Image dimensions must match")
    diff = left - right
    sse = float(np.sum(diff ** 2))
    mse = float(np.mean(diff ** 2))
    return {
        "sse": sse,
        "mse": mse,
        "psnr": _psnr(left, right, mse),
        "ssim": _structuralSimilarity(left, right),
        "normalizedMseScore": normalizedMseScore(mse),
        "edgePreservation": edgePreservation(
            _edgeSource(original, left), _edgeSource(reconstructed, right)
        ),
    }

def compareImages(original, rendered):
    return evaluate(original, rendered)

def shapeEfficiency(height, width, primitiveCount):
    # Pixels per shape. This is not a byte compression ratio.
    if primitiveCount < 1:
        raise ValueError("primitive count must be positive")
    return (height * width) / primitiveCount

def exportMetrics(metrics):
    # JSON has no infinity. null means the rendered images match and PSNR is infinite.
    # ssim null means the image is smaller than a 3x3 window.
    exported = {}
    for key, value in metrics.items():
        if isinstance(value, float) and math.isinf(value):
            exported[key] = None
        else:
            exported[key] = value
    return exported

def measureRun(call):
    # Wall time from perf_counter. peakBytes is tracemalloc's peak for this
    # call, in bytes, not the process resident set.
    tracemalloc.start()
    started = time.perf_counter()
    try:
        value = call()
    finally:
        seconds = time.perf_counter() - started
        _current, peakBytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    return value, {"seconds": seconds, "peakBytes": peakBytes}
