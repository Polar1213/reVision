"""Optional edge and entropy weights for adaptive splits.

Lambda and alpha both start at zero, which is the unweighted score.
The parameter grid is fit on development images and applied once to a held-out image.
"""

import random

from algorithm import (
    Region,
    ensureImportance,
    ensureSummedArea,
    hybridGain,
    normalizedEdgeStrength,
    normalizedEntropy,
    regionStats,
    weightedRegionStats,
)
from baseline import checksum, sampleImage
from configuration import ReconstructionConfig
from constants import shapeRectangle, shapeSquare
from engine import hybridRun, selectHybridParameters
from image import PixImage


def flatImage(width, height, color=(12, 12, 12)):
    return PixImage(width, height, [[color for _ in range(width)] for _ in range(height)])


def halfDetail(width, height, seed):
    chooser = random.Random(seed)
    pix = []
    for y in range(height):
        row = []
        for x in range(width):
            if x < width // 2:
                row.append((24, 24, 24))
            else:
                row.append((
                    chooser.randrange(256),
                    chooser.randrange(256),
                    chooser.randrange(256),
                ))
        pix.append(row)
    return PixImage(width, height, pix)


def cornerDetail(width, height, seed):
    chooser = random.Random(seed)
    pix = []
    for y in range(height):
        row = []
        for x in range(width):
            if x >= width - 4 and y >= height - 4:
                row.append((
                    chooser.randrange(256),
                    chooser.randrange(256),
                    chooser.randrange(256),
                ))
            else:
                row.append((16, 16, 16))
        pix.append(row)
    return PixImage(width, height, pix)


def test_edge_and_entropy_are_normalized():
    flat = flatImage(8, 8)
    edges = normalizedEdgeStrength(flat)
    assert edges == [[0.0 for _ in range(8)] for _ in range(8)]
    assert normalizedEntropy(flat, Region(0, 0, 8, 8), {}) == 0.0

    step = []
    for _ in range(8):
        step.append([(0, 0, 0)] * 4 + [(255, 255, 255)] * 4)
    image = PixImage(8, 8, step)
    edges = normalizedEdgeStrength(image)
    peak = max(max(row) for row in edges)
    assert peak == 1.0
    assert all(0.0 <= value <= 1.0 for row in edges for value in row)
    assert all(edges[y][0] == 0.0 and edges[y][-1] == 0.0 for y in range(8))
    assert all(value == 0.0 for value in edges[0])
    assert all(value == 0.0 for value in edges[-1])


def test_weighted_sse_matches_the_unweighted_formula_when_lambda_is_zero():
    image = sampleImage()
    importance = ensureImportance(image, 0)
    tables = ensureSummedArea(image)
    count, mean, sse = regionStats(tables.sums, tables.squares, 0, 0, image.width, image.height)
    weight, weightedMean, weighted = weightedRegionStats(
        importance, 0, 0, image.width, image.height
    )
    assert weight == count
    assert all(abs(weightedMean[channel] - mean[channel]) < 1e-6 for channel in range(3))
    assert abs(weighted - sse) < 1e-4
    assert hybridGain(30, 4, 0.5, 0) == 10
    assert hybridGain(30, 4, 0.5, 2) == 20
    try:
        hybridGain(30, 4, 0.0, -1)
        raise AssertionError("negative alpha was accepted")
    except ValueError:
        pass


def test_default_hybrid_matches_the_recorded_square_split():
    result = hybridRun(sampleImage(), 50, shapeSquare, 0, 0)
    assert result["count"] == 40
    assert result["ordinarySSE"] == 3800
    rendered = hybridRun(sampleImage(), 50, shapeSquare, 0, 0)
    assert rendered["ordinarySSE"] == 3800


def test_parameter_grid_is_fit_on_development_images_only():
    development = (halfDetail(12, 8, 1), halfDetail(12, 8, 2))
    heldOut = cornerDetail(12, 8, 9)
    selected = selectHybridParameters(development, 9, shapeRectangle)
    assert len(selected["rows"]) == 16 * len(development)
    assert selected["edgeLambda"] in (0, 0.5, 1, 2)
    assert selected["entropyAlpha"] in (0, 0.5, 1, 2)
    assert selected["edgeLambda"] == 0
    assert selected["entropyAlpha"] == 0
    assert selected["meanOrdinarySSE"] == 562940
    baseline = hybridRun(heldOut, 9, shapeRectangle, 0, 0)
    chosen = hybridRun(
        heldOut, 9, shapeRectangle,
        selected["edgeLambda"], selected["entropyAlpha"],
    )
    assert baseline["ordinarySSE"] == 190393
    assert chosen["ordinarySSE"] == baseline["ordinarySSE"]
    assert baseline["count"] == 9
    assert chosen["count"] == 9
    try:
        ReconstructionConfig(50, "recursive", "square", 1, 1, edgeLambda=-1)
        raise AssertionError("negative lambda was accepted")
    except ValueError:
        pass


def test_zero_weights_do_not_change_the_sample_checksum():
    from renderer import renderQuadTreeLeaves
    from session import SplitSession
    image = sampleImage()
    session = SplitSession(image, 50, shapeSquare, edgeLambda=0, entropyAlpha=0)
    while session.splitOnce():
        pass
    assert checksum(renderQuadTreeLeaves(image, session.root)) == 9757703
