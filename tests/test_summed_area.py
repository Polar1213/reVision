"""Summed-area queries compared with a pixel scan.

Rectangles are generated in memory. The scan is the reference for the same
continuous mean and SSE. Flood-fill masks are not rectangles, so they are not
queried here.
"""

import random
import time

import numpy as np

from algorithm import (
    Region,
    binarySplitOptions,
    quadrantRegions,
    rectangleSum,
    regionStats,
    summedArea,
)
from image import PixImage


def variedImage(width, height, seed):
    chooser = random.Random(seed)
    pix = []
    for row in range(height):
        pix.append([
            (
                chooser.randrange(256),
                chooser.randrange(256),
                chooser.randrange(256),
            )
            for col in range(width)
        ])
    return PixImage(width, height, pix)


def bruteStats(pix, x0, y0, x1, y1):
    totals = [0, 0, 0]
    squares = [0, 0, 0]
    for y in range(y0, y1):
        for x in range(x0, x1):
            for channel in range(3):
                value = pix[y][x][channel]
                totals[channel] += value
                squares[channel] += value * value
    count = (x1 - x0) * (y1 - y0)
    mean = tuple(total / count for total in totals)
    sse = 0.0
    for channel in range(3):
        sse += squares[channel] - (totals[channel] ** 2) / count
    if sse < 0.0:
        sse = 0.0
    return count, mean, sse


def rectangles(image, seed):
    width = image.width
    height = image.height
    found = [(0, 0, width, height)]
    for y in range(height):
        for x in range(width):
            found.append((x, y, x + 1, y + 1))
    region = Region(0, 0, width, height)
    for child in quadrantRegions(region):
        found.append((child.x0, child.y0, child.x1, child.y1))
    for option in binarySplitOptions(region):
        for child in option:
            found.append((child.x0, child.y0, child.x1, child.y1))
    chooser = random.Random(seed)
    for _ in range(80):
        x0 = chooser.randrange(width)
        x1 = chooser.randrange(x0 + 1, width + 1)
        y0 = chooser.randrange(height)
        y1 = chooser.randrange(y0 + 1, height + 1)
        found.append((x0, y0, x1, y1))
    return found


def assertClose(image):
    sums, squares = summedArea(image.pix)
    worst = 0.0
    for x0, y0, x1, y1 in rectangles(image, 3):
        count, mean, sse = regionStats(sums, squares, x0, y0, x1, y1)
        expectedCount, expectedMean, expectedSSE = bruteStats(image.pix, x0, y0, x1, y1)
        assert count == expectedCount
        for channel in range(3):
            worst = max(worst, abs(mean[channel] - expectedMean[channel]))
            assert abs(mean[channel] - expectedMean[channel]) < 1e-6
        worst = max(worst, abs(sse - expectedSSE))
        assert abs(sse - expectedSSE) < 1e-4
        query = rectangleSum(sums, x0, y0, x1, y1)
        bruteSum = [0, 0, 0]
        for y in range(y0, y1):
            for x in range(x0, x1):
                for channel in range(3):
                    bruteSum[channel] += image.pix[y][x][channel]
        assert np.allclose(query, bruteSum)
    return worst


def test_random_rectangles_match_the_scan():
    assert assertClose(variedImage(12, 9, 5)) < 1e-6
    assert assertClose(PixImage(1, 1, [[(4, 9, 2)]])) == 0.0
    flat = PixImage(6, 4, [[(7, 7, 7) for _ in range(6)] for _ in range(4)])
    sums, squares = summedArea(flat.pix)
    count, mean, sse = regionStats(sums, squares, 0, 0, 6, 4)
    assert count == 24
    assert mean == (7.0, 7.0, 7.0)
    assert sse == 0.0


def test_empty_region_and_large_negative_residual():
    sums, squares = summedArea(PixImage(1, 1, [[(1, 2, 3)]]).pix)
    try:
        regionStats(sums, squares, 0, 0, 0, 1)
        raise AssertionError("empty region was accepted")
    except ValueError as error:
        assert "empty" in str(error)

    badSums = np.zeros((2, 2, 3))
    badSquares = np.zeros((2, 2, 3))
    badSums[1, 1] = 100.0
    try:
        regionStats(badSums, badSquares, 0, 0, 1, 1)
        raise AssertionError("large negative SSE was accepted")
    except ValueError as error:
        assert "negative" in str(error)

    tinySquares = np.zeros((2, 2, 3))
    tinySums = np.zeros((2, 2, 3))
    tinySums[1, 1] = 10.0
    tinySquares[1, 1] = 100.0 - 1e-12
    count, mean, sse = regionStats(tinySums, tinySquares, 0, 0, 1, 1)
    assert count == 1
    assert sse == 0.0
    assert mean == (10.0, 10.0, 10.0)


def test_query_time_and_memory():
    image = variedImage(180, 120, 8)
    sums, squares = summedArea(image.pix)
    memory = sums.nbytes + squares.nbytes
    assert memory == 2 * (image.height + 1) * (image.width + 1) * 3 * 8

    chooser = random.Random(21)
    boxes = []
    for _ in range(400):
        x0 = chooser.randrange(image.width)
        x1 = chooser.randrange(x0 + 1, image.width + 1)
        y0 = chooser.randrange(image.height)
        y1 = chooser.randrange(y0 + 1, image.height + 1)
        boxes.append((x0, y0, x1, y1))

    started = time.perf_counter()
    sums, squares = summedArea(image.pix)
    preprocess = time.perf_counter() - started

    started = time.perf_counter()
    integral = []
    for x0, y0, x1, y1 in boxes:
        integral.append(regionStats(sums, squares, x0, y0, x1, y1))
    queries = time.perf_counter() - started

    started = time.perf_counter()
    scanned = []
    for x0, y0, x1, y1 in boxes:
        scanned.append(bruteStats(image.pix, x0, y0, x1, y1))
    scan = time.perf_counter() - started

    worst = 0.0
    for left, right in zip(integral, scanned):
        for channel in range(3):
            worst = max(worst, abs(left[1][channel] - right[1][channel]))
        worst = max(worst, abs(left[2] - right[2]))
    assert worst < 1e-3
    assert queries < scan
    print(
        f"preprocess {preprocess:.4f}s queries {queries:.4f}s "
        f"scan {scan:.4f}s memory {memory} bytes worst {worst:.3e}"
    )
