import math
import random

from PIL import Image

from algorithm import (
    Region,
    binarySplitOptions,
    collectLeaves,
    gridRegions,
    quadrantRegions,
    regionAverageAndSSE,
    regionStats,
    summedArea,
)
from configuration import ReconstructionConfig
from constants import shapeRectangle, shapeSquare
from engine import reconstruct, validateImage
from image import PixImage, rgbToGreyscale, rgbUint8FromPil
from intelligent import intelligentReconstruct
from metrics import compareImages
from recursive import adaptiveQuadtreeReconstruct
from renderer import renderFilledRegions, renderFloodRegions, renderQuadTreeLeaves
from session import SplitSession
from uniform import uniformGridReconstruct

def solidImage(width, height, color=(8, 8, 8)):
    pix = [[color for col in range(width)] for row in range(height)]
    return PixImage(width, height, pix)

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

def samePixels(left, right):
    if left.width != right.width or left.height != right.height:
        return False
    for y in range(left.height):
        for x in range(left.width):
            if tuple(left.pix[y][x]) != tuple(right.pix[y][x]):
                return False
    return True

def coveredExactly(parent, children):
    seen = set()
    for child in children:
        if child.width() < 1 or child.height() < 1:
            return False
        if child.x0 < parent.x0 or child.x1 > parent.x1:
            return False
        if child.y0 < parent.y0 or child.y1 > parent.y1:
            return False
        for y in range(child.y0, child.y1):
            for x in range(child.x0, child.x1):
                if (x, y) in seen:
                    return False
                seen.add((x, y))
    expected = {
        (x, y)
        for y in range(parent.y0, parent.y1)
        for x in range(parent.x0, parent.x1)
    }
    return seen == expected

def leafSSE(image, root):
    total = 0
    for leaf in collectLeaves(root):
        region = leaf.region
        color, sse = regionAverageAndSSE(
            image, region.x0, region.y0, region.x1, region.y1
        )
        total += sse
    return total

def continuousSSE(pix, x0, y0, x1, y1):
    count = (x1 - x0) * (y1 - y0)
    if count == 0:
        return 0.0
    totals = [0.0, 0.0, 0.0]
    for y in range(y0, y1):
        for x in range(x0, x1):
            for channel in range(3):
                totals[channel] += pix[y][x][channel]
    means = [total / count for total in totals]
    sse = 0.0
    for y in range(y0, y1):
        for x in range(x0, x1):
            for channel in range(3):
                difference = pix[y][x][channel] - means[channel]
                sse += difference * difference
    return sse

def checkSolidAndSinglePixel():
    color = (8, 8, 8)
    solid = solidImage(4, 5, color)
    for method in ("uniform", "recursive", "intelligent"):
        for shape in (shapeSquare, shapeRectangle):
            result = reconstruct(
                solid, ReconstructionConfig(50, method, shape, 1, 1)
            )
            assert samePixels(result.image, solid), method
            assert result.metrics["sse"] == 0, method
            assert result.metrics["count"] <= 50

    single = solidImage(1, 1, (3, 9, 1))
    assert quadrantRegions(Region(0, 0, 1, 1)) == []
    assert binarySplitOptions(Region(0, 0, 1, 1)) == []
    session = SplitSession(single, 50, shapeSquare)
    assert session.splitOnce() is False
    for method in ("uniform", "recursive", "intelligent"):
        result = reconstruct(
            single, ReconstructionConfig(50, method, shapeSquare, 1, 1)
        )
        assert samePixels(result.image, single)
        assert result.metrics["sse"] == 0
        assert result.metrics["count"] >= 1

def checkTwoValues():
    image = PixImage(2, 1, [[(0, 0, 0), (10, 0, 0)]])
    color, sse = regionAverageAndSSE(image, 0, 0, 2, 1)
    assert color == (5, 0, 0)
    assert sse == 50

def checkOddDimensions():
    sizes = ((5, 3), (7, 5), (3, 5), (9, 4))
    for width, height in sizes:
        parent = Region(0, 0, width, height)
        if width >= 2 and height >= 2:
            children = quadrantRegions(parent)
            assert children
            assert coveredExactly(parent, children)
        for option in binarySplitOptions(parent):
            assert coveredExactly(parent, option)
        for budget in (4, 7, 50):
            for shape in (shapeSquare, shapeRectangle):
                cols, rows, regions = gridRegions(budget, shape, width, height)
                assert cols * rows <= budget
                positive = [
                    region for region in regions
                    if region.width() > 0 and region.height() > 0
                ]
                assert coveredExactly(parent, positive)

def checkBinaryAndQuadSplits():
    parents = (
        Region(0, 0, 5, 3),
        Region(2, 1, 7, 6),
        Region(0, 0, 2, 2),
        Region(0, 0, 8, 3),
    )
    for parent in parents:
        if parent.width() >= 2 and parent.height() >= 2:
            children = quadrantRegions(parent)
            assert coveredExactly(parent, children)
            for child in children:
                assert child.width() >= 1 and child.height() >= 1
        for option in binarySplitOptions(parent):
            assert coveredExactly(parent, option)
            for child in option:
                assert child.width() >= 1 and child.height() >= 1
    narrow = Region(0, 0, 1, 5)
    assert quadrantRegions(narrow) == []
    assert all(len(option) == 2 for option in binarySplitOptions(narrow))
    assert binarySplitOptions(Region(0, 0, 5, 1))

def checkBudgetEdges():
    images = (solidImage(1, 1), solidImage(4, 5), variedImage(5, 3, 1), variedImage(8, 6, 2))
    budgets = (1, 2, 3, 50, 51)
    for image in images:
        for budget in budgets:
            for shape in (shapeSquare, shapeRectangle):
                result, cols, rows = uniformGridReconstruct(image, budget, shape)
                assert cols * rows <= budget
                assert result.width == image.width and result.height == image.height
                rebuilt, root, count = adaptiveQuadtreeReconstruct(image, budget, shape)
                assert count <= budget
                assert rebuilt.width == image.width
                flood, root, count = intelligentReconstruct(image, budget, shape)
                assert count <= budget
                assert flood.width == image.width
    solid = solidImage(4, 5)
    result, root, count = adaptiveQuadtreeReconstruct(solid, 50, shapeSquare)
    assert count == 1
    try:
        ReconstructionConfig(49, "uniform", "square", 1, 1)
        raise AssertionError("budget 49 was accepted")
    except ValueError:
        pass

def checkPureSSESplits():
    image = variedImage(8, 6, 4)
    full = Region(0, 0, image.width, image.height)
    parent = continuousSSE(image.pix, 0, 0, image.width, image.height)
    quads = quadrantRegions(full)
    childTotal = 0.0
    for child in quads:
        childTotal += continuousSSE(image.pix, child.x0, child.y0, child.x1, child.y1)
    assert childTotal <= parent + 1e-6
    for option in binarySplitOptions(full):
        total = 0.0
        for child in option:
            total += continuousSSE(image.pix, child.x0, child.y0, child.x1, child.y1)
        assert total <= parent + 1e-6

    session = SplitSession(image, 50, shapeSquare)
    previous = leafSSE(image, session.root)
    while session.splitOnce():
        assert session.lastGain > 0
        current = leafSSE(image, session.root)
        assert current <= previous + 1e-6
        assert abs(session.totalSSE - current) <= 1e-6
        previous = current
    metrics = compareImages(image, renderQuadTreeLeaves(image, session.root))
    assert metrics["sse"] >= 0
    assert previous <= regionAverageAndSSE(image, 0, 0, image.width, image.height)[1] + 1e-6

def checkIntegralSums():
    image = variedImage(11, 9, 11)
    pix = image.pix
    height = image.height
    width = image.width
    sums = [[[0, 0, 0] for col in range(width + 1)] for row in range(height + 1)]
    squares = [[[0, 0, 0] for col in range(width + 1)] for row in range(height + 1)]
    for y in range(height):
        for x in range(width):
            for channel in range(3):
                value = pix[y][x][channel]
                sums[y + 1][x + 1][channel] = (
                    value
                    + sums[y][x + 1][channel]
                    + sums[y + 1][x][channel]
                    - sums[y][x][channel]
                )
                squares[y + 1][x + 1][channel] = (
                    value * value
                    + squares[y][x + 1][channel]
                    + squares[y + 1][x][channel]
                    - squares[y][x][channel]
                )
    chooser = random.Random(19)
    for _ in range(40):
        x0 = chooser.randrange(width)
        x1 = chooser.randrange(x0 + 1, width + 1)
        y0 = chooser.randrange(height)
        y1 = chooser.randrange(y0 + 1, height + 1)
        bruteSums = [0, 0, 0]
        bruteSquares = [0, 0, 0]
        count = 0
        for y in range(y0, y1):
            for x in range(x0, x1):
                for channel in range(3):
                    value = pix[y][x][channel]
                    bruteSums[channel] += value
                    bruteSquares[channel] += value * value
                count += 1
        for channel in range(3):
            integralSum = (
                sums[y1][x1][channel]
                - sums[y0][x1][channel]
                - sums[y1][x0][channel]
                + sums[y0][x0][channel]
            )
            integralSquare = (
                squares[y1][x1][channel]
                - squares[y0][x1][channel]
                - squares[y1][x0][channel]
                + squares[y0][x0][channel]
            )
            assert integralSum == bruteSums[channel]
            assert integralSquare == bruteSquares[channel]
        count, mean, sse = regionStats(
            *summedArea(pix), x0, y0, x1, y1
        )
        assert count == (x1 - x0) * (y1 - y0)
        expectedMean = tuple(total / count for total in bruteSums)
        for channel in range(3):
            assert abs(mean[channel] - expectedMean[channel]) < 1e-6
        expected = 0.0
        for channel in range(3):
            expected += bruteSquares[channel] - (bruteSums[channel] ** 2) / count
        if expected < 0.0:
            expected = 0.0
        assert abs(sse - expected) < 1e-4
        color, wrapped = regionAverageAndSSE(image, x0, y0, x1, y1)
        assert color == tuple(int(math.floor(channel + 0.5)) for channel in expectedMean)
        assert abs(wrapped - expected) < 1e-4

def checkRgbAndGreyscale():
    grey = Image.new("L", (2, 2))
    grey.putpixel((0, 0), 0)
    grey.putpixel((1, 0), 255)
    grey.putpixel((0, 1), 128)
    grey.putpixel((1, 1), 10)
    converted = rgbUint8FromPil(grey)
    assert converted.pix == [
        [(0, 0, 0), (255, 255, 255)],
        [(128, 128, 128), (10, 10, 10)],
    ]
    assert samePixels(rgbToGreyscale(converted), converted)

    color = Image.new("RGB", (1, 1), (255, 0, 0))
    rgb = rgbUint8FromPil(color)
    assert rgb.pix[0][0] == (255, 0, 0)
    greyPixel = rgbToGreyscale(rgb).pix[0][0]
    assert greyPixel[0] == greyPixel[1] == greyPixel[2]
    assert 0 <= greyPixel[0] <= 255

    blended = Image.new("LA", (1, 1))
    for alpha in (0, 1, 127, 128, 254, 255):
        blended.putpixel((0, 0), (255, alpha))
        pixel = rgbUint8FromPil(blended, background=(0, 0, 0)).pix[0][0]
        assert all(0 <= channel <= 255 for channel in pixel)
    assert rgbUint8FromPil(blended, background=(0, 0, 0)).pix[0][0] == (255, 255, 255)

def checkInvalidInput():
    from algorithm import checkedRegion
    try:
        checkedRegion(4, 4, 1, 1, 1, 2)
        raise AssertionError("empty region was accepted")
    except ValueError as error:
        assert "empty" in str(error)
    try:
        checkedRegion(4, 4, -1, 0, 2, 2)
        raise AssertionError("out of bounds region was accepted")
    except ValueError as error:
        assert "out of bounds" in str(error)
    try:
        checkedRegion(4, 4, True, 0, 2, 2)
        raise AssertionError("boolean coordinate was accepted")
    except ValueError as error:
        assert "integer" in str(error)
    try:
        regionAverageAndSSE(PixImage(1, 1, [[(1, 2, 3)]]), 1, 0, 0, 1)
        raise AssertionError("empty region was accepted")
    except ValueError as error:
        assert "empty" in str(error)
    try:
        validateImage(PixImage(0, 1, [[]]))
        raise AssertionError("empty image was accepted")
    except ValueError:
        pass
    try:
        validateImage(PixImage(1, 1, [[(256, 0, 0)]]))
        raise AssertionError("overflow pixel was accepted")
    except ValueError:
        pass
    try:
        reconstruct(PixImage(1, 1, [[(1, 2)]]), ReconstructionConfig(50, "uniform", "square", 1, 1))
        raise AssertionError("short pixel was accepted")
    except ValueError:
        pass

def _qualityMetrics(metrics):
    return {
        key: value
        for key, value in metrics.items()
        if key not in ("seconds", "peakBytes")
    }

def checkTies():
    block = [[(0, 0, 0), (20, 0, 0)], [(0, 0, 15), (40, 0, 0)]]
    pix = []
    for y in range(4):
        pix.append([block[y % 2][x % 2] for x in range(4)])
    image = PixImage(4, 4, pix)

    def leafBoxes(shape):
        session = SplitSession(image, 50, shape)
        boxes = []
        while session.splitOnce():
            boxes.append(tuple(
                (leaf.region.x0, leaf.region.y0, leaf.region.x1, leaf.region.y1)
                for leaf in collectLeaves(session.root)
            ))
        return boxes

    assert leafBoxes(shapeSquare) == leafBoxes(shapeSquare)
    assert leafBoxes(shapeRectangle) == leafBoxes(shapeRectangle)
    first = reconstruct(image, ReconstructionConfig(50, "recursive", "square", 1, 1))
    second = reconstruct(image, ReconstructionConfig(50, "recursive", "square", 1, 1))
    assert samePixels(first.image, second.image)
    assert _qualityMetrics(first.metrics) == _qualityMetrics(second.metrics)

def checkEndToEnd():
    image = variedImage(6, 5, 8)
    for method in ("uniform", "recursive", "intelligent"):
        for shape in (shapeSquare, shapeRectangle):
            result = reconstruct(
                image, ReconstructionConfig(50, method, shape, 1, 1), snapshots=False
            )
            assert result.image.width == image.width
            assert result.image.height == image.height
            assert result.metrics["count"] == len(result.primitives)
            assert result.metrics["count"] <= 50
            assert result.metrics["normalizedMseScore"] == (
                100.0 * (1.0 - result.metrics["mse"] / (255 ** 2))
            )
            assert result.metrics["sse"] >= 0
            assert result.metrics["psnr"] >= 0
            ssim = result.metrics["ssim"]
            assert ssim is None or -1.0 <= ssim <= 1.0
            assert result.metrics["shapeEfficiency"] > 0
            assert result.metrics["seconds"] >= 0
            assert result.metrics["peakBytes"] > 0
            if method == "intelligent":
                painted = renderFloodRegions(image, result.primitives)
            elif method == "recursive":
                painted = renderQuadTreeLeavesFromPrimitives(image, result.primitives)
            else:
                colored = []
                for primitive in result.primitives:
                    region = Region(
                        primitive["x0"], primitive["y0"],
                        primitive["x1"], primitive["y1"],
                    )
                    colored.append((region, primitive["color"]))
                painted = renderFilledRegions(image, colored, copySource=True)
            assert samePixels(painted, result.image), method

def renderQuadTreeLeavesFromPrimitives(image, primitives):
    colored = []
    for primitive in primitives:
        region = Region(
            primitive["x0"], primitive["y0"], primitive["x1"], primitive["y1"]
        )
        colored.append((region, primitive["color"]))
    return renderFilledRegions(image, colored, copySource=False)

def checkCharacterization():
    checkSolidAndSinglePixel()
    checkTwoValues()
    checkOddDimensions()
    checkBinaryAndQuadSplits()
    checkBudgetEdges()
    checkPureSSESplits()
    checkIntegralSums()
    checkRgbAndGreyscale()
    checkInvalidInput()
    checkTies()
    checkEndToEnd()
    return True

if __name__ == "__main__":
    checkCharacterization()
    print("characterization matches")
