import math

import numpy as np

from constants import shapeRectangle, shapeSquare

# =============================================================================
# Partition decisions and scoring
# =============================================================================

class Region:
    def __init__(self, x0, y0, x1, y1):
        self.x0 = x0
        self.y0 = y0
        self.x1 = x1
        self.y1 = y1

    def width(self):
        return self.x1 - self.x0

    def height(self):
        return self.y1 - self.y0

    def containsPixel(self, x, y):
        return self.x0 <= x < self.x1 and self.y0 <= y < self.y1

# -----------------------------------------------------------------------------
# Coordinate convention
# A region is an integer half-open rectangle [x0, x1) by [y0, y1).
# x is the column and y is the row, so pixel (x, y) is pix[y][x].
# -----------------------------------------------------------------------------

def checkedRegion(width, height, x0, y0, x1, y1):
    coordinates = (
        ("width", width),
        ("height", height),
        ("x0", x0),
        ("y0", y0),
        ("x1", x1),
        ("y1", y1),
    )
    for name, value in coordinates:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")
    if x1 <= x0 or y1 <= y0:
        raise ValueError("region is empty")
    if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
        raise ValueError("region is out of bounds")
    return Region(x0, y0, x1, y1)

# -----------------------------------------------------------------------------
# Summed-area mean and SSE
# sum(R) = S[y1, x1] - S[y0, x1] - S[y1, x0] + S[y0, x0]
# -----------------------------------------------------------------------------

class SummedArea:
    def __init__(self, pix, width, height):
        self.pix = pix
        self.width = width
        self.height = height
        self.sums, self.squares = summedArea(pix)

def summedArea(rgb):
    pixels = np.asarray(rgb, dtype=np.float64)
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("summed area expects RGB pixels")
    squared = pixels * pixels
    sums = np.pad(pixels.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0), (0, 0)))
    squares = np.pad(squared.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0), (0, 0)))
    return sums, squares

def rectangleSum(table, x0, y0, x1, y1):
    return table[y1, x1] - table[y0, x1] - table[y1, x0] + table[y0, x0]

def regionStats(sums, squares, x0, y0, x1, y1):
    if x1 <= x0 or y1 <= y0:
        raise ValueError("region is empty")
    count = (x1 - x0) * (y1 - y0)
    total = rectangleSum(sums, x0, y0, x1, y1)
    totalSquared = rectangleSum(squares, x0, y0, x1, y1)
    mean = total / count
    residual = float(np.sum(totalSquared - (total * total) / count))
    scale = float(np.sum(totalSquared))
    limit = max(1e-6, 1e-8 * scale)
    if residual < -limit:
        raise ValueError(f"SSE residual {residual} is too negative to be rounding")
    if residual < 0.0:
        residual = 0.0
    return count, (float(mean[0]), float(mean[1]), float(mean[2])), residual

def ensureSummedArea(image):
    tables = getattr(image, "summedArea", None)
    if (
        tables is not None
        and tables.pix is image.pix
        and tables.width == image.width
        and tables.height == image.height
    ):
        return tables
    tables = SummedArea(image.pix, image.width, image.height)
    image.summedArea = tables
    return tables

def uint8Mean(mean):
    color = []
    for channel in mean:
        rounded = int(math.floor(float(channel) + 0.5))
        if rounded < 0:
            rounded = 0
        elif rounded > 255:
            rounded = 255
        color.append(rounded)
    return tuple(color)

def regionAverageAndSSE(image, x0, y0, x1, y1):
    if x1 <= x0 or y1 <= y0:
        raise ValueError("region is empty")
    tables = ensureSummedArea(image)
    _count, mean, sse = regionStats(tables.sums, tables.squares, x0, y0, x1, y1)
    return uint8Mean(mean), sse

def averageColor(image, x0, y0, x1, y1):
    if x1 <= x0 or y1 <= y0:
        return (0, 0, 0)
    color, sse = regionAverageAndSSE(image, x0, y0, x1, y1)
    return color

entropyBins = 16

def calculateEntropy(image, region):
    counts = [0] * entropyBins
    total = 0
    for y in range(region.y0, region.y1):
        for x in range(region.x0, region.x1):
            grey = image.luminance(y, x)
            if grey < 0:
                grey = 0
            elif grey > 255:
                grey = 255
            counts[grey * entropyBins // 256] += 1
            total += 1

    if total == 0:
        return 0.0

    entropy = 0.0
    for count in counts:
        if count == 0:
            continue
        probability = count / total
        entropy -= probability * math.log2(probability)
    return entropy

def gridDimensionsForBudget(budget, shapeType, width, height):
    budget = max(1, budget)
    if shapeType == shapeSquare:
        n = int(budget ** 0.5)
        while n > 1 and n * n > budget:
            n -= 1
        n = max(1, n)
        return n, n

    targetCellAspect = 2.0
    rowColRatio = targetCellAspect * height / max(1, width)
    cols = max(1, int((budget / max(rowColRatio, 0.01)) ** 0.5))
    rows = max(1, int(round(cols * rowColRatio)))
    while cols * rows > budget and cols > 1:
        cols -= 1
        rows = max(1, int(round(cols * rowColRatio)))
    while cols * rows > budget and rows > 1:
        rows -= 1
    while (cols + 1) * rows <= budget:
        cols += 1
    while cols * (rows + 1) <= budget and (cols / max(1, rows + 1)) < targetCellAspect * 0.75:
        break
    return cols, rows

def gridRegions(budget, shapeType, width, height):
    cols, rows = gridDimensionsForBudget(budget, shapeType, width, height)
    regions = []
    for row in range(rows):
        y0 = (row * height) // rows
        y1 = ((row + 1) * height) // rows
        for col in range(cols):
            x0 = (col * width) // cols
            x1 = ((col + 1) * width) // cols
            regions.append(Region(x0, y0, x1, y1))
    return cols, rows, regions

def quadrantRegions(region):
    if region.width() < 2 or region.height() < 2:
        return []

    midX = (region.x0 + region.x1) // 2
    midY = (region.y0 + region.y1) // 2
    candidates = [
        Region(region.x0, region.y0, midX, midY),
        Region(midX, region.y0, region.x1, midY),
        Region(region.x0, midY, midX, region.y1),
        Region(midX, midY, region.x1, region.y1),
    ]
    return [q for q in candidates if q.width() > 0 and q.height() > 0]

def binarySplitOptions(region):
    options = []
    if region.width() >= 2:
        midX = (region.x0 + region.x1) // 2
        options.append([
            Region(region.x0, region.y0, midX, region.y1),
            Region(midX, region.y0, region.x1, region.y1),
        ])
    if region.height() >= 2:
        midY = (region.y0 + region.y1) // 2
        options.append([
            Region(region.x0, region.y0, region.x1, midY),
            Region(region.x0, midY, region.x1, region.y1),
        ])
    return options

def scorePartition(image, parentSSE, parts):
    pending = []
    childSSESum = 0
    for part in parts:
        if part.width() <= 0 or part.height() <= 0:
            continue
        color, sse = regionAverageAndSSE(image, part.x0, part.y0, part.x1, part.y1)
        pending.append((part, color, sse))
        childSSESum += sse
    if len(pending) < 2:
        return 0, None
    return parentSSE - childSSESum, pending

def gainPerShape(deltaSSE, childCount):
    added = childCount - 1
    if added <= 0:
        return 0.0
    return deltaSSE / added

def midpointSplits(region, shapeType, minWidth=1, minHeight=1):
    options = []
    if shapeType == shapeRectangle:
        options.extend(binarySplitOptions(region))
    else:
        quads = quadrantRegions(region)
        if len(quads) == 4:
            options.append(quads)
    feasible = []
    for parts in options:
        if all(
            part.width() >= minWidth and part.height() >= minHeight
            for part in parts
        ):
            feasible.append(parts)
    return feasible

class SplitCandidate:
    def __init__(self, gainPerShape, deltaSSE, pending):
        self.gainPerShape = gainPerShape
        self.deltaSSE = deltaSSE
        self.pending = pending
        self.added = len(pending) - 1

def rgbToGreyscale(image):
    from image import PixImage
    greyPix = []
    for row in range(image.height):
        greyRow = []
        for col in range(image.width):
            r, g, b = image.getPixel(row, col)
            y = int(round(0.299 * r + 0.587 * g + 0.114 * b))
            y = max(0, min(255, y))
            greyRow.append((y, y, y))
        greyPix.append(greyRow)
    return PixImage(image.width, image.height, greyPix)

sobelVertical = (
    (-1, 0, 1),
    (-2, 0, 2),
    (-1, 0, 1),
)
sobelHorizontal = (
    (-1, -2, -1),
    (0, 0, 0),
    (1, 2, 1),
)

def applyConvolution(image, kernel):
    height = image.height
    width = image.width
    kernelRows = len(kernel)
    kernelCols = len(kernel[0])
    rowRadius = kernelRows // 2
    colRadius = kernelCols // 2

    response = [[0 for col in range(width)] for row in range(height)]
    for row in range(rowRadius, height - rowRadius):
        for col in range(colRadius, width - colRadius):
            total = 0
            for kernelRow in range(kernelRows):
                sampleRow = row + kernelRow - rowRadius
                greyRow = image.pix[sampleRow]
                weights = kernel[kernelRow]
                for kernelCol in range(kernelCols):
                    sampleCol = col + kernelCol - colRadius
                    grey = greyRow[sampleCol][0]
                    total += grey * weights[kernelCol]
            response[row][col] = total
    return response

def sobelEdgeStrength(image):
    grey = rgbToGreyscale(image)
    vertical = applyConvolution(grey, sobelVertical)
    horizontal = applyConvolution(grey, sobelHorizontal)

    strength = []
    for row in range(grey.height):
        verticalRow = vertical[row]
        horizontalRow = horizontal[row]
        strength.append([
            math.sqrt(verticalRow[col] ** 2 + horizontalRow[col] ** 2)
            for col in range(grey.width)
        ])
    return strength

def edgeWallMask(strength, threshold):
    height = len(strength)
    width = len(strength[0]) if height else 0
    return [
        [strength[y][x] >= threshold for x in range(width)]
        for y in range(height)
    ]

# =============================================================================
# Quadtree
# =============================================================================

class QuadTreeNode:

    def __init__(self, region, averageColor, sse, depth, children=None,
                 splitGain=None):
        self.region = region
        self.averageColor = averageColor
        self.sse = sse
        self.depth = depth
        self.children = [] if children is None else children
        self.splitGain = splitGain
        self._pendingChildren = None
        self._candidates = []

    def isLeaf(self):
        return len(self.children) == 0

    @staticmethod
    def fromImageRegion(image, region, depth=0):
        color, sse = regionAverageAndSSE(
            image, region.x0, region.y0, region.x1, region.y1
        )
        return QuadTreeNode(
            region, color, sse, depth, children=[], splitGain=None
        )

    @staticmethod
    def rootFromImage(image):
        full = Region(0, 0, image.width, image.height)
        return QuadTreeNode.fromImageRegion(image, full, depth=0)

def prepareLeafSplitGain(image, node, shapeType=shapeSquare, minWidth=1, minHeight=1):
    node._candidates = []
    bestDelta = 0
    bestPending = None
    for parts in midpointSplits(node.region, shapeType, minWidth, minHeight):
        delta, pending = scorePartition(image, node.sse, parts)
        if pending is None or delta <= 0:
            continue
        perShape = gainPerShape(delta, len(pending))
        node._candidates.append(SplitCandidate(perShape, delta, pending))
        if delta > bestDelta:
            bestDelta = delta
            bestPending = pending
    node.splitGain = bestDelta
    node._pendingChildren = bestPending
    return node.splitGain

def splitLeafPrepared(node):
    if not node.isLeaf():
        return node.children

    pending = node._pendingChildren
    if not pending:
        return []

    childDepth = node.depth + 1
    children = [
        QuadTreeNode(quad, color, sse, childDepth, children=[], splitGain=None)
        for quad, color, sse in pending
    ]
    node.children = children
    node._pendingChildren = None
    return children

def collectLeaves(node):
    if node.isLeaf():
        return [node]
    leaves = []
    for child in node.children:
        leaves.extend(collectLeaves(child))
    return leaves
