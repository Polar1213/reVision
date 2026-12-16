import math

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

def regionAverageAndSSE(pix, x0, y0, x1, y1):
    totalR = totalG = totalB = 0
    sumR2 = sumG2 = sumB2 = 0
    count = 0
    for y in range(y0, y1):
        row = pix[y]
        for x in range(x0, x1):
            r, g, b = row[x]
            totalR += r
            totalG += g
            totalB += b
            sumR2 += r * r
            sumG2 += g * g
            sumB2 += b * b
            count += 1

    if count == 0:
        return (0, 0, 0), 0

    avgR = totalR // count
    avgG = totalG // count
    avgB = totalB // count
    sse = (
        sumR2 - 2 * avgR * totalR + count * avgR * avgR
        + sumG2 - 2 * avgG * totalG + count * avgG * avgG
        + sumB2 - 2 * avgB * totalB + count * avgB * avgB
    )
    return (avgR, avgG, avgB), sse

def averageColor(image, x0, y0, x1, y1):
    color, sse = regionAverageAndSSE(image.pix, x0, y0, x1, y1)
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

def scorePartition(pix, parentSSE, parts):
    pending = []
    childSSESum = 0
    for part in parts:
        if part.width() <= 0 or part.height() <= 0:
            continue
        color, sse = regionAverageAndSSE(pix, part.x0, part.y0, part.x1, part.y1)
        pending.append((part, color, sse))
        childSSESum += sse
    if len(pending) < 2:
        return 0, None
    return parentSSE - childSSESum, pending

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

    def isLeaf(self):
        return len(self.children) == 0

    @staticmethod
    def fromImageRegion(image, region, depth=0):
        color, sse = regionAverageAndSSE(
            image.pix, region.x0, region.y0, region.x1, region.y1
        )
        return QuadTreeNode(
            region, color, sse, depth, children=[], splitGain=None
        )

    @staticmethod
    def rootFromImage(image):
        full = Region(0, 0, image.width, image.height)
        return QuadTreeNode.fromImageRegion(image, full, depth=0)

def prepareLeafSplitGain(image, node, shapeType=shapeSquare):
    region = node.region
    pix = image.pix

    if shapeType == shapeRectangle:
        bestGain = 0
        bestPending = None
        for parts in binarySplitOptions(region):
            gain, pending = scorePartition(pix, node.sse, parts)
            if pending is not None and gain > bestGain:
                bestGain = gain
                bestPending = pending
        node.splitGain = bestGain if bestPending is not None else 0
        node._pendingChildren = bestPending
        return node.splitGain

    if region.width() < 2 or region.height() < 2:
        node.splitGain = 0
        node._pendingChildren = None
        return 0

    quads = quadrantRegions(region)
    if not quads:
        node.splitGain = 0
        node._pendingChildren = None
        return 0

    gain, pending = scorePartition(pix, node.sse, quads)
    node.splitGain = gain if pending is not None else 0
    node._pendingChildren = pending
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
