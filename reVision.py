from pathlib import Path
import heapq
import math
import sys
from tkinter import Tk, filedialog
from typing import Any

from PIL import Image

cmuGraphicsDir = Path(__file__).resolve().parents[1] / "cmu_graphics-version-2.0.3"
if str(cmuGraphicsDir) not in sys.path:
    sys.path.insert(0, str(cmuGraphicsDir))

from cmu_graphics import (
    CMUImage,
    app,
    drawImage,
    drawLabel,
    drawLine,
    drawRect,
    rgb,
    runApp,
)

# =============================================================================
# Constants - mostly written by Cursor/Grok
# =============================================================================

panelSize = 256
panelGap = 24
MARGIN = 24
labelHeight = 28
buttonArea = 72
controlsArea = 200
accuracyArea = 48
logoSize = 52
headerHeight = logoSize + 20
processCtrlArea = 56
processStepsPerTick = 2
processGridSeconds = 3
processSplitSeconds = 6

processReady = "ready"
processRunning = "running"
processPaused = "paused"
processFinished = "finished"

budgetMin = 50
budgetMax = 2500
budgetStep = 25
budgetDefault = 50
shapeSquare = "square"
shapeRectangle = "rectangle"
shapeTypes = (shapeSquare, shapeRectangle)

engineUniform = "uniform"
engineRecursive = "recursive"
engineIntelligent = "intelligent"
engineTypes = (engineUniform, engineRecursive, engineIntelligent)

colorBg = rgb(18, 18, 18)
colorPanelBg = rgb(12, 12, 12)
colorOutline = "white"
colorText = "white"
colorSelect = rgb(190, 255, 255)
colorLetterbox = (18, 18, 18)

imageFiletypes = [
    ("PNG or JPEG", "*.png *.jpg *.jpeg *.PNG *.JPG *.JPEG"),
    ("PNG", "*.png *.PNG"),
    ("JPEG", "*.jpg *.jpeg *.JPG *.JPEG"),
]

zoomStep = 1.12
minScale = 0.05
maxScale = 20.0

# =============================================================================
# Shared image and region primitives - assisted by Cursor/Grok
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

def rgbToGreyscale(image):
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

def fillRegion(image, x0, y0, x1, y1, color):
    pix = image.pix
    for y in range(y0, y1):
        row = pix[y]
        for x in range(x0, x1):
            row[x] = color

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

mseMax = 255 ** 2

def accuracyFromMSE(mse):
    accuracy = 100.0 * (1.0 - (mse / mseMax))
    return max(0.0, min(100.0, accuracy))

# =============================================================================
# Uniform grid reconstruction - lightly assisted by Cursor/Grok
# =============================================================================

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

def uniformGridReconstruct(image, budget, shapeType=shapeSquare):
    width = image.width
    height = image.height
    cols, rows = gridDimensionsForBudget(budget, shapeType, width, height)

    pix = [[image.getPixel(y, x) for x in range(width)] for y in range(height)]
    result = PixImage(width, height, pix)

    for row in range(rows):
        y0 = (row * height) // rows
        y1 = ((row + 1) * height) // rows
        for col in range(cols):
            x0 = (col * width) // cols
            x1 = ((col + 1) * width) // cols
            color = averageColor(image, x0, y0, x1, y1)
            fillRegion(result, x0, y0, x1, y1, color)

    return result, cols, rows

# =============================================================================
# Recursive reconstruction - assisted by Cursor/Grok
# =============================================================================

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

def _scorePartition(pix, parentSSE, parts):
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
            gain, pending = _scorePartition(pix, node.sse, parts)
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

    gain, pending = _scorePartition(pix, node.sse, quads)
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

def renderQuadTreeLeaves(image, root):
    width = image.width
    height = image.height
    pix = [[(0, 0, 0) for col in range(width)] for row in range(height)]
    result = PixImage(width, height, pix)
    for leaf in collectLeaves(root):
        r = leaf.region
        fillRegion(result, r.x0, r.y0, r.x1, r.y1, leaf.averageColor)
    return result

def renderProcessLeaves(image, root):
    return renderQuadTreeLeaves(image, root)

class AdaptiveSplitSession:
    def __init__(self, image, budget, shapeType=shapeSquare):
        self.image = image
        self.budget = budget
        self.shapeType = shapeType
        self.engine = engineRecursive
        self.root = QuadTreeNode.rootFromImage(image)
        self._prepareLeaf(self.root)
        self.leafCount = 1
        self.totalSSE = self.root.sse
        self.lastGain = None
        self.lastWays = 0
        self.lastParentSSE = self.root.sse
        self.lastChildSSE = self.root.sse
        self.stepsDone = 0
        self.tie = 0
        self.heap = []
        self._pushLeaf(self.root)
        slots = processSplitSeconds * 30 * processStepsPerTick
        self.splitsPerStep = max(1, math.ceil(self.budget / slots))

    def _prepareLeaf(self, node):
        prepareLeafSplitGain(self.image, node, shapeType=self.shapeType)

    def _splitRank(self, node):
        return node.splitGain

    def _pushLeaf(self, node):
        rank = self._splitRank(node)
        if rank is not None and rank > 0:
            heapq.heappush(self.heap, (-rank, self.tie, node))
            self.tie += 1

    def _splitOnce(self):
        while self.heap:
            negRank, tie, node = heapq.heappop(self.heap)
            if not node.isLeaf():
                continue
            rank = self._splitRank(node)
            if rank is None or rank <= 0:
                continue
            if -negRank != rank:
                self._pushLeaf(node)
                continue

            pending = node._pendingChildren
            if not pending:
                continue
            if self.leafCount + len(pending) - 1 > self.budget:
                continue

            children = splitLeafPrepared(node)
            if not children:
                continue

            self.leafCount += len(children) - 1
            self.lastGain = rank
            self.lastWays = len(children)
            self.lastParentSSE = node.sse
            self.lastChildSSE = node.sse - rank
            self.totalSSE -= rank
            self.stepsDone += 1
            for child in children:
                self._prepareLeaf(child)
                self._pushLeaf(child)
            return True
        return False

    def stepOnce(self):
        did = 0
        while did < self.splitsPerStep:
            if not self._splitOnce():
                break
            did += 1
        return did > 0

    def stepMany(self, count):
        done = 0
        while done < count:
            if not self.stepOnce():
                break
            done += 1
        return done

    def hasMoreSteps(self):
        probe = list(self.heap)
        while probe:
            negRank, tie, node = heapq.heappop(probe)
            if not node.isLeaf():
                continue
            rank = self._splitRank(node)
            if rank is None or rank <= 0:
                continue
            if -negRank != rank:
                continue
            pending = node._pendingChildren
            if not pending:
                continue
            if self.leafCount + len(pending) - 1 > self.budget:
                continue
            return True
        return False

    def renderWorking(self):
        return renderProcessLeaves(self.image, self.root)

def adaptiveQuadtreeReconstruct(image, budget, shapeType=shapeSquare):
    session = AdaptiveSplitSession(image, budget, shapeType)
    while session.stepOnce():
        pass
    result = renderQuadTreeLeaves(image, session.root)
    return result, session.root, session.leafCount

# =============================================================================
# Intelligent reconstruction - assisted by Cursor/Grok
# =============================================================================

edgeTraceThreshold = 0.30

# -----------------------------------------------------------------------------
# Flood fill reconstruction - assisted by Cursor/Grok
# -----------------------------------------------------------------------------

_floodSteps = ((-1, 0), (1, 0), (0, -1), (0, 1))
_floodUnvisited = -2
_floodWall = -1

def _edgeWallMask(strength, threshold):
    height = len(strength)
    width = len(strength[0]) if height else 0
    return [
        [strength[y][x] >= threshold for x in range(width)]
        for y in range(height)
    ]

def _entropyOfPixels(image, pixels):
    counts = [0] * entropyBins
    for y, x in pixels:
        grey = image.luminance(y, x)
        if grey < 0:
            grey = 0
        elif grey > 255:
            grey = 255
        counts[grey * entropyBins // 256] += 1
    total = len(pixels)
    if total == 0:
        return 0.0
    entropy = 0.0
    for count in counts:
        if count == 0:
            continue
        probability = count / total
        entropy -= probability * math.log2(probability)
    return entropy

def _floodOpenPixels(image, isOpen):
    height = image.height
    width = image.width
    regions = []
    for y in range(height):
        for x in range(width):
            if not isOpen(y, x):
                continue
            stack = [(y, x)]
            isOpen.claim(y, x)
            pixels = []
            totalR = totalG = totalB = 0
            while stack:
                currentY, currentX = stack.pop()
                r, g, b = image.pix[currentY][currentX]
                totalR += r
                totalG += g
                totalB += b
                pixels.append((currentY, currentX))
                for stepY, stepX in _floodSteps:
                    nextY = currentY + stepY
                    nextX = currentX + stepX
                    if (0 <= nextY < height and 0 <= nextX < width
                            and isOpen(nextY, nextX)):
                        isOpen.claim(nextY, nextX)
                        stack.append((nextY, nextX))
            count = len(pixels)
            regions.append({
                "pixels": pixels,
                "color": (totalR // count, totalG // count, totalB // count),
            })
    return regions

def _floodFillRegions(image, walls):
    height = image.height
    width = image.width
    labels = [
        [_floodWall if walls[y][x] else _floodUnvisited for x in range(width)]
        for y in range(height)
    ]
    regions = _floodOpenPixels(image, _OpenLabels(labels))
    return regions

def _mergeDownToBudget(image, regions, budget):
    labels = _labelsFromRegions(image, regions)
    neighbors = _buildAdjacency(labels)
    alive = len(regions)
    while alive > budget:
        source = None
        for index, region in enumerate(regions):
            if not region["alive"] or not neighbors[index]:
                continue
            if source is None or len(region["pixels"]) < len(regions[source]["pixels"]):
                source = index
        if source is None:
            break
        dest = None
        destDist = None
        for other in neighbors[source]:
            if not regions[other]["alive"]:
                continue
            dist = _colorDistance(regions[source]["color"], regions[other]["color"])
            if destDist is None or dist < destDist:
                destDist = dist
                dest = other
        if dest is None:
            neighbors[source].clear()
            continue
        _mergeInto(image, regions, neighbors, source, dest)
        alive -= 1
    return [region for region in regions if region["alive"] and region["pixels"]]

def _groupsForShape(pixels, shapeType, slotsLeft):
    minY = min(y for y, x in pixels)
    maxY = max(y for y, x in pixels)
    minX = min(x for y, x in pixels)
    maxX = max(x for y, x in pixels)
    if maxX == minX and maxY == minY:
        return None
    midX = (minX + maxX) // 2
    midY = (minY + maxY) // 2
    groups = []
    if (shapeType != shapeRectangle and slotsLeft >= 3
            and maxX > minX and maxY > minY):
        buckets = [[], [], [], []]
        for y, x in pixels:
            col = 0 if x <= midX else 1
            row = 0 if y <= midY else 1
            buckets[row * 2 + col].append((y, x))
        groups = [bucket for bucket in buckets if bucket]
    elif (maxX - minX) >= (maxY - minY) and maxX > minX:
        left, right = [], []
        for y, x in pixels:
            (left if x <= midX else right).append((y, x))
        groups = [side for side in (left, right) if side]
    elif maxY > minY:
        top, bottom = [], []
        for y, x in pixels:
            (top if y <= midY else bottom).append((y, x))
        groups = [side for side in (top, bottom) if side]
    if len(groups) < 2:
        return None
    return groups

def _splitUpToBudget(image, regions, budget, shapeType):
    alive = len(regions)
    while alive < budget:
        slots = budget - alive
        choice = None
        choiceEntropy = -1.0
        choiceSize = -1
        for region in regions:
            if not region["alive"] or len(region["pixels"]) < 2:
                continue
            entropy = _cachedEntropy(image, region)
            if entropy < 0:
                continue
            size = len(region["pixels"])
            if (choice is None or entropy > choiceEntropy
                    or (entropy == choiceEntropy and size > choiceSize)):
                choiceEntropy = entropy
                choiceSize = size
                choice = region
        if choice is None:
            break
        groups = _groupsForShape(choice["pixels"], shapeType, slots)
        if groups is None:
            choice["entropy"] = -1.0
            continue
        choice["alive"] = False
        choice["pixels"] = []
        alive -= 1
        for group in groups:
            totalR = totalG = totalB = 0
            for y, x in group:
                r, g, b = image.pix[y][x]
                totalR += r
                totalG += g
                totalB += b
            count = len(group)
            regions.append({
                "pixels": group,
                "sum": (totalR, totalG, totalB),
                "color": (totalR // count, totalG // count, totalB // count),
                "alive": True,
                "entropy": _entropyOfPixels(image, group),
            })
            alive += 1
    return [region for region in regions if region["alive"] and region["pixels"]]

def _absorbWalls(image, regions):
    if not regions:
        return
    labels = _labelsFromRegions(image, regions)
    height = image.height
    width = image.width
    walls = [
        (y, x)
        for y in range(height)
        for x in range(width)
        if labels[y][x] < 0
    ]
    passesLeft = max(height, width, 1)
    while walls and passesLeft > 0:
        passesLeft -= 1
        remaining = []
        moved = False
        for y, x in walls:
            votes = {}
            for stepY, stepX in _floodSteps:
                nextY = y + stepY
                nextX = x + stepX
                if not (0 <= nextY < height and 0 <= nextX < width):
                    continue
                label = labels[nextY][nextX]
                if label >= 0:
                    votes[label] = votes.get(label, 0) + 1
            if not votes:
                remaining.append((y, x))
                continue
            label = max(votes, key=votes.get)
            regions[label]["pixels"].append((y, x))
            labels[y][x] = label
            moved = True
        walls = remaining
        if not moved:
            break
    if walls and regions:
        host = max(range(len(regions)), key=lambda index: len(regions[index]["pixels"]))
        for y, x in walls:
            regions[host]["pixels"].append((y, x))

def _fitRegionsToBudget(image, regions, budget, shapeType):
    budget = max(1, budget)
    for region in regions:
        _rememberSums(image, region)
    if not regions:
        every = [
            (y, x)
            for y in range(image.height)
            for x in range(image.width)
        ]
        regions = [{
            "pixels": every,
            "color": (0, 0, 0),
            "alive": True,
            "entropy": None,
        }]
        _rememberSums(image, regions[0])
    if len(regions) > budget:
        regions = _mergeDownToBudget(image, regions, budget)
    elif len(regions) < budget:
        regions = _splitUpToBudget(image, regions, budget, shapeType)
    _absorbWalls(image, regions)
    regions.sort(key=lambda region: len(region["pixels"]), reverse=True)
    return regions

def buildFloodFill(image, edgeStrength=None, budget=budgetDefault, shapeType=shapeSquare):
    if edgeStrength is None:
        edgeStrength = edgeStrengthForIntelligent(image)
    peak = max((max(row) for row in edgeStrength), default=0)
    if peak <= 0:
        walls = [
            [False for col in range(image.width)]
            for row in range(image.height)
        ]
    else:
        walls = _edgeWallMask(edgeStrength, peak * edgeTraceThreshold)
    regions = _floodFillRegions(image, walls)
    regions = _fitRegionsToBudget(image, regions, budget, shapeType)

    painted = [
        [image.pix[y][x] for x in range(image.width)]
        for y in range(image.height)
    ]
    for region in regions:
        color = region["color"]
        for y, x in region["pixels"]:
            painted[y][x] = color
    return {
        "regions": regions,
        "image": PixImage(image.width, image.height, painted),
    }

def intelligentReconstruct(image, budget, shapeType=shapeSquare):
    built = buildFloodFill(image, budget=budget, shapeType=shapeType)
    return built["image"], None, len(built["regions"])

# -----------------------------------------------------------------------------
# Hit testing
# -----------------------------------------------------------------------------

def pointInRect(x, y, left, top, width, height):
    return left <= x <= left + width and top <= y <= top + height

def hitButton(button, x, y):
    return pointInRect(x, y, button["left"], button["top"],
                       button["width"], button["height"])

# -----------------------------------------------------------------------------
# App model — budget, shape, engine, and reconstruction
# -----------------------------------------------------------------------------

class ReVisionModel:
    def __init__(self, windowWidth, windowHeight):
        self.windowWidth = windowWidth
        self.windowHeight = windowHeight
        self.screen = "main"
        self.fullScreen = False
        buildInterfaceLayout(self, windowWidth, windowHeight)

        self.budget = budgetDefault
        self.budgetInputText = str(budgetDefault)
        self.budgetInputFocused = False
        self.budgetSliderDragging = False
        self.shapeType = shapeSquare
        self.reconEngine = engineUniform

        self.sourcePath = None
        self.originalImage = None
        self.originalDisplay = None
        self.quadTreeRoot = None
        self.reconstruction = None
        self.reconstructionDisplay = None
        self.reconGridCols = 0
        self.reconGridRows = 0
        self.reconSSE = 0
        self.reconMSE = 0.0
        self.reconAccuracy = None

        self.processState = processReady
        self.processSession = None
        self.processWorkingDisplay = None

        self.pendingPath = None
        self.pendingPil = None
        self.pendingScale = 1.0
        self.pendingOffsetX = 0.0
        self.pendingOffsetY = 0.0
        self.pendingPreview = None
        self.isDragging = False
        self.dragLastX = 0
        self.dragLastY = 0

    # --- Process screen controls ---

    def openProcessTab(self):
        self.screen = "process"
        self.resetProcessAnimation(autoStart=False)

    def closeProcessTab(self):
        self.processState = processReady
        self.processSession = None
        self.screen = "main"

    def resetProcessAnimation(self, autoStart=False):
        self.processSession = None
        self.processWorkingDisplay = None
        if self.originalImage is None:
            self.processState = processReady
            return

        self.processSession = makeProcessSession(
            self.originalImage, self.budget, self.shapeType, self.reconEngine
        )
        self.refreshProcessWorkingDisplay()
        self.processState = processRunning if autoStart else processReady

    def refreshProcessWorkingDisplay(self):
        if self.originalImage is None or self.processSession is None:
            self.processWorkingDisplay = None
            return
        painted = self.processSession.renderWorking()
        self.processWorkingDisplay = CMUImage(painted.toPil())

    def processStart(self):
        if self.originalImage is None:
            return
        if self.processSession is None or self.processState == processFinished:
            self.resetProcessAnimation(autoStart=True)
            return
        if self.processState in (processReady, processPaused):
            self.processState = processRunning

    def processPause(self):
        if self.processState == processRunning:
            self.processState = processPaused

    def processResume(self):
        if self.processState == processPaused:
            self.processState = processRunning

    def processRestart(self):
        if self.originalImage is None:
            return
        self.resetProcessAnimation(autoStart=True)

    def advanceProcessSteps(self, stepCount=processStepsPerTick):
        if self.processState != processRunning:
            return 0
        if self.processSession is None or self.originalImage is None:
            self.processState = processReady
            return 0

        did = self.processSession.stepMany(stepCount)
        self.refreshProcessWorkingDisplay()

        if did == 0 or not self.processSession.hasMoreSteps():
            self.processState = processFinished
        return did

    def advanceProcessAnimation(self):
        if self.processState == processRunning:
            self.advanceProcessSteps(processStepsPerTick)

    # --- Budget, shape, and engine controls ---

    def setBudget(self, value, snap=False):
        value = int(value)
        if snap:
            value = int(round(value / budgetStep) * budgetStep)
        self.budget = max(budgetMin, min(budgetMax, value))
        if not self.budgetInputFocused:
            self.budgetInputText = str(self.budget)

    def budgetToSliderX(self):
        span = budgetMax - budgetMin
        t = 0 if span == 0 else (self.budget - budgetMin) / span
        return self.sliderLeft + t * self.sliderWidth

    def sliderXToBudget(self, mouseX):
        t = (mouseX - self.sliderLeft) / self.sliderWidth
        t = max(0.0, min(1.0, t))
        raw = budgetMin + t * (budgetMax - budgetMin)
        return int(round(raw / budgetStep) * budgetStep)

    def pointInSlider(self, x, y):
        return pointInRect(
            x, y,
            self.sliderLeft - 4,
            self.sliderTop - self.sliderHitPadding,
            self.sliderWidth + 8,
            self.sliderTrackHeight + 2 * self.sliderHitPadding,
        )

    def commitBudgetInput(self):
        text = self.budgetInputText.strip()
        if text.isdigit():
            self.setBudget(int(text), snap=False)
        self.budgetInputText = str(self.budget)
        self.budgetInputFocused = False

    def focusBudgetInput(self):
        self.budgetSliderDragging = False
        self.budgetInputFocused = True
        self.budgetInputText = str(self.budget)

    def handleBudgetInputKey(self, key):
        if key == "enter":
            self.commitBudgetInput()
        elif key == "escape":
            self.budgetInputText = str(self.budget)
            self.budgetInputFocused = False
        elif key == "backspace":
            self.budgetInputText = self.budgetInputText[:-1]
        elif len(key) == 1 and key.isdigit():
            if len(self.budgetInputText) < 4:
                self.budgetInputText += key

    def setShapeType(self, shapeType):
        if shapeType in shapeTypes:
            self.shapeType = shapeType
            if self.budgetInputFocused:
                self.commitBudgetInput()

    def setReconEngine(self, engine):
        if engine in engineTypes:
            self.reconEngine = engine
            if self.budgetInputFocused:
                self.commitBudgetInput()

    # --- Run reconstruction ---

    def _applyReconstructionResult(self, result):
        self.reconstruction = result
        self.reconstructionDisplay = CMUImage(result.toPil())
        self.reconSSE, self.reconMSE = calculateRegionSSE(
            self.originalImage,
            result,
            0, 0,
            self.originalImage.width,
            self.originalImage.height,
        )
        self.reconAccuracy = accuracyFromMSE(self.reconMSE)

    def runUniformGridReconstruction(self):
        if self.originalImage is None:
            return

        result, cols, rows = uniformGridReconstruct(
            self.originalImage, self.budget, self.shapeType
        )
        self.reconGridCols = cols
        self.reconGridRows = rows
        self.quadTreeRoot = QuadTreeNode.rootFromImage(self.originalImage)
        self._applyReconstructionResult(result)

    def runAdaptiveQuadtreeReconstruction(self):
        if self.originalImage is None:
            return

        result, root, leafCount = adaptiveQuadtreeReconstruct(
            self.originalImage, self.budget, self.shapeType
        )
        self.quadTreeRoot = root
        self.reconGridCols = leafCount
        self.reconGridRows = 1
        self._applyReconstructionResult(result)

    def runIntelligentReconstruction(self):
        if self.originalImage is None:
            return

        result, root, leafCount = intelligentReconstruct(
            self.originalImage, self.budget, self.shapeType
        )
        self.quadTreeRoot = root
        self.reconGridCols = leafCount
        self.reconGridRows = 1
        self._applyReconstructionResult(result)

    def runReconstruction(self):
        if self.reconEngine == engineUniform:
            self.runUniformGridReconstruction()
        elif self.reconEngine == engineIntelligent:
            self.runIntelligentReconstruction()
        else:
            self.runAdaptiveQuadtreeReconstruction()

# -----------------------------------------------------------------------------
# Input handlers
# -----------------------------------------------------------------------------

# --- App lifecycle ---

def onAppStart(app):
    app.model = ReVisionModel(app.width, app.height)

def onResize(app):
    app.model.windowWidth = app.width
    app.model.windowHeight = app.height
    buildInterfaceLayout(app.model, app.width, app.height)

# --- Mouse ---

def onMousePress(app, mouseX, mouseY):
    m = app.model

    if hitButton(m.fullScreenButton, mouseX, mouseY):
        toggleFullScreen(app)
        return

    if m.screen == "main":
        clickedBudgetInput = hitButton(m.budgetInputField, mouseX, mouseY)

        if clickedBudgetInput:
            m.focusBudgetInput()
            return

        if m.pointInSlider(mouseX, mouseY):
            if m.budgetInputFocused:
                m.commitBudgetInput()
            m.budgetSliderDragging = True
            m.setBudget(m.sliderXToBudget(mouseX), snap=True)
            return

        if m.budgetInputFocused:
            m.commitBudgetInput()

        if hitButton(m.uploadButton, mouseX, mouseY):
            startUpload(app)
        elif hitButton(m.processButton, mouseX, mouseY):
            m.openProcessTab()
        elif hitButton(m.reconstructButton, mouseX, mouseY):
            m.runReconstruction()
        else:
            handled = False
            for shapeButton in m.shapeButtons.values():
                if hitButton(shapeButton, mouseX, mouseY):
                    m.setShapeType(shapeButton["shape"])
                    handled = True
                    break
            if not handled:
                for engineButton in m.engineButtons.values():
                    if hitButton(engineButton, mouseX, mouseY):
                        m.setReconEngine(engineButton["engine"])
                        break
        return

    if m.screen == "process":
        if hitButton(m.processBackButton, mouseX, mouseY):
            m.closeProcessTab()
            return
        for name, button in m.processControlButtons.items():
            if hitButton(button, mouseX, mouseY):
                if name == "Start":
                    m.processStart()
                elif name == "Pause":
                    m.processPause()
                elif name == "Resume":
                    m.processResume()
                elif name == "Restart":
                    m.processRestart()
                return
        return

    button = m.hitResizeButton(mouseX, mouseY)
    if button == "Zoom -":
        m.zoomPending(1 / zoomStep)
    elif button == "Zoom +":
        m.zoomPending(zoomStep)
    elif button == "Fit":
        m.fitPending()
    elif button == "Fill":
        m.fillPending()
    elif button == "Cancel":
        m.cancelResizeSession()
    elif button == "Confirm":
        m.confirmResizeSession()
    elif m.pointInCropFrame(mouseX, mouseY):
        m.isDragging = True
        m.dragLastX = mouseX
        m.dragLastY = mouseY

def onMouseDrag(app, mouseX, mouseY):
    m = app.model
    if m.screen == "main" and m.budgetSliderDragging:
        m.setBudget(m.sliderXToBudget(mouseX), snap=True)
        return

    if m.screen != "resize" or not m.isDragging:
        return
    view = m.panelSize if m.panelSize else panelSize
    dx = (mouseX - m.dragLastX) * (panelSize / view)
    dy = (mouseY - m.dragLastY) * (panelSize / view)
    m.pendingOffsetX += dx
    m.pendingOffsetY += dy
    m.dragLastX = mouseX
    m.dragLastY = mouseY
    m.refreshPendingPreview()

def onMouseRelease(app, mouseX, mouseY):
    app.model.isDragging = False
    app.model.budgetSliderDragging = False

# --- Keyboard and animation tick ---

def onKeyPress(app, key, modifiers):
    m = app.model

    if m.screen == "main":
        if m.budgetInputFocused:
            m.handleBudgetInputKey(key)
        return

    if m.screen == "process":
        if key == "escape":
            m.closeProcessTab()
        return

    if m.screen != "resize":
        return

    if key in ("+", "="):
        m.zoomPending(zoomStep)
    elif key == "-":
        m.zoomPending(1 / zoomStep)
    elif key.lower() == "f":
        m.fitPending()
    elif key == "enter":
        m.confirmResizeSession()
    elif key == "escape":
        m.cancelResizeSession()

def onStep(app):
    if app.model.screen == "process":
        app.model.advanceProcessAnimation()

# =============================================================================
# Exempt code
# Every function from here until App launch is exempt.
# =============================================================================

# -----------------------------------------------------------------------------
# Intelligent edge contrast
# -----------------------------------------------------------------------------

contrastFactor = 2
strongEdgeFraction = 0.22
weakEdgeFraction = 0.08

def stretchChannel(value, factor):
    stretched = (value - 128) * factor + 128
    if stretched < 0:
        return 0
    if stretched > 255:
        return 255
    return int(round(stretched))

def applyContrast(image, factor=contrastFactor):
    pix = []
    for row in image.pix:
        pix.append([
            (
                stretchChannel(red, factor),
                stretchChannel(green, factor),
                stretchChannel(blue, factor),
            )
            for red, green, blue in row
        ])
    return PixImage(image.width, image.height, pix)

def gradientMagnitudes(image):
    grey = rgbToGreyscale(image)
    vertical = applyConvolution(grey, sobelVertical)
    horizontal = applyConvolution(grey, sobelHorizontal)
    magnitude = []
    for row in range(image.height):
        verticalRow = vertical[row]
        horizontalRow = horizontal[row]
        magnitude.append([
            math.sqrt(verticalRow[col] ** 2 + horizontalRow[col] ** 2)
            for col in range(image.width)
        ])
    return magnitude, vertical, horizontal

def isEdgeRidge(magnitude, vertical, horizontal, row, col):
    height = len(magnitude)
    width = len(magnitude[0]) if height else 0
    mag = magnitude[row][col]
    gx = vertical[row][col]
    gy = horizontal[row][col]
    absX = abs(gx)
    absY = abs(gy)
    if absY <= absX * 0.41421356237:
        neighbors = ((0, -1), (0, 1))
    elif absX <= absY * 0.41421356237:
        neighbors = ((-1, 0), (1, 0))
    elif gx * gy >= 0:
        neighbors = ((-1, 1), (1, -1))
    else:
        neighbors = ((-1, -1), (1, 1))
    for stepRow, stepCol in neighbors:
        nextRow = row + stepRow
        nextCol = col + stepCol
        if 0 <= nextRow < height and 0 <= nextCol < width:
            if magnitude[nextRow][nextCol] > mag:
                return False
    return True

def prioritizeEdges(magnitude, vertical, horizontal):
    height = len(magnitude)
    width = len(magnitude[0]) if height else 0
    peak = 0
    for row in magnitude:
        for value in row:
            if value > peak:
                peak = value
    if peak <= 0:
        return magnitude

    strongCut = peak * strongEdgeFraction
    weakCut = peak * weakEdgeFraction
    strong = []
    weakAt = [[False for col in range(width)] for row in range(height)]
    for row in range(height):
        for col in range(width):
            mag = magnitude[row][col]
            if mag < weakCut:
                continue
            if not isEdgeRidge(magnitude, vertical, horizontal, row, col):
                continue
            if mag >= strongCut:
                strong.append((row, col))
            else:
                weakAt[row][col] = True

    kept = [[0 for col in range(width)] for row in range(height)]
    seen = [[False for col in range(width)] for row in range(height)]
    stack = []
    for row, col in strong:
        kept[row][col] = peak
        seen[row][col] = True
        stack.append((row, col))
    while stack:
        row, col = stack.pop()
        for stepRow in (-1, 0, 1):
            for stepCol in (-1, 0, 1):
                if stepRow == 0 and stepCol == 0:
                    continue
                nextRow = row + stepRow
                nextCol = col + stepCol
                if not (0 <= nextRow < height and 0 <= nextCol < width):
                    continue
                if seen[nextRow][nextCol] or not weakAt[nextRow][nextCol]:
                    continue
                seen[nextRow][nextCol] = True
                kept[nextRow][nextCol] = peak
                stack.append((nextRow, nextCol))
    return kept

def edgeStrengthForIntelligent(image):
    magnitude, vertical, horizontal = gradientMagnitudes(applyContrast(image))
    return prioritizeEdges(magnitude, vertical, horizontal)

# -----------------------------------------------------------------------------
# Flood-fill bookkeeping
# -----------------------------------------------------------------------------

class _OpenLabels:

    def __init__(self, labels):
        self.labels = labels

    def __call__(self, y, x):
        return self.labels[y][x] == _floodUnvisited

    def claim(self, y, x):
        self.labels[y][x] = 0

def _labelsFromRegions(image, regions):
    labels = [
        [_floodWall for col in range(image.width)]
        for row in range(image.height)
    ]
    for index, region in enumerate(regions):
        for y, x in region["pixels"]:
            labels[y][x] = index
    return labels

def _colorDistance(first, second):
    return (
        (first[0] - second[0]) ** 2
        + (first[1] - second[1]) ** 2
        + (first[2] - second[2]) ** 2
    )

def _regionAcross(labels, y, x, stepY, stepX):
    height = len(labels)
    width = len(labels[0]) if height else 0
    nextY = y + stepY
    nextX = x + stepX
    if not (0 <= nextY < height and 0 <= nextX < width):
        return -1
    label = labels[nextY][nextX]
    if label >= 0:
        return label
    nextY += stepY
    nextX += stepX
    if not (0 <= nextY < height and 0 <= nextX < width):
        return -1
    label = labels[nextY][nextX]
    return label if label >= 0 else -1

def _buildAdjacency(labels):
    height = len(labels)
    width = len(labels[0]) if height else 0
    count = 0
    for row in labels:
        for label in row:
            if label + 1 > count:
                count = label + 1
    neighbors = [set() for regionIndex in range(count)]
    for y in range(height):
        for x in range(width):
            here = labels[y][x]
            if here < 0:
                continue
            for stepY, stepX in ((0, 1), (1, 0)):
                other = _regionAcross(labels, y, x, stepY, stepX)
                if other >= 0 and other != here:
                    neighbors[here].add(other)
                    neighbors[other].add(here)
    return neighbors

def _rememberSums(image, region):
    totalR = totalG = totalB = 0
    for y, x in region["pixels"]:
        r, g, b = image.pix[y][x]
        totalR += r
        totalG += g
        totalB += b
    region["sum"] = (totalR, totalG, totalB)
    region["alive"] = True
    region["entropy"] = None

def _refreshColor(region):
    count = len(region["pixels"])
    totalR, totalG, totalB = region["sum"]
    region["color"] = (totalR // count, totalG // count, totalB // count)

def _cachedEntropy(image, region):
    if region["entropy"] is None:
        region["entropy"] = _entropyOfPixels(image, region["pixels"])
    return region["entropy"]

def _mergeInto(image, regions, neighbors, source, dest):
    kept = regions[dest]
    moved = regions[source]
    kept["pixels"].extend(moved["pixels"])
    keptSum = kept["sum"]
    movedSum = moved["sum"]
    kept["sum"] = (
        keptSum[0] + movedSum[0],
        keptSum[1] + movedSum[1],
        keptSum[2] + movedSum[2],
    )
    _refreshColor(kept)
    kept["entropy"] = None
    moved["pixels"] = []
    moved["alive"] = False
    for other in list(neighbors[source]):
        neighbors[other].discard(source)
        if other != dest and regions[other]["alive"]:
            neighbors[dest].add(other)
            neighbors[other].add(dest)
    neighbors[dest].discard(source)
    neighbors[dest].discard(dest)
    neighbors[source].clear()

# -----------------------------------------------------------------------------
# Intelligent process animation
# -----------------------------------------------------------------------------

greySeconds = 5
edgeTraceSeconds = 8
entropySeconds = 4
sseSeconds = 4
floodSeconds = 5
analysisCells = 16
_neighborSteps = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)

def _traceEdgeOrder(strength, threshold):
    height = len(strength)
    width = len(strength[0]) if height else 0
    isEdge = [
        [strength[row][col] >= threshold for col in range(width)]
        for row in range(height)
    ]
    visited = [[False for col in range(width)] for row in range(height)]
    order = []

    def nextStep(row, col, dirRow, dirCol):
        best = None
        bestScore = None
        for stepRow, stepCol in _neighborSteps:
            nextRow = row + stepRow
            nextCol = col + stepCol
            if not (0 <= nextRow < height and 0 <= nextCol < width):
                continue
            if not isEdge[nextRow][nextCol] or visited[nextRow][nextCol]:
                continue
            score = (stepRow * dirRow + stepCol * dirCol, strength[nextRow][nextCol])
            if bestScore is None or score > bestScore:
                bestScore = score
                best = (nextRow, nextCol, stepRow, stepCol)
        return best

    for row in range(height):
        for col in range(width):
            if not isEdge[row][col] or visited[row][col]:
                continue
            visited[row][col] = True
            order.append((row, col))
            step = nextStep(row, col, 0, 0)
            while step is not None:
                nextRow, nextCol, dirRow, dirCol = step
                visited[nextRow][nextCol] = True
                order.append((nextRow, nextCol))
                step = nextStep(nextRow, nextCol, dirRow, dirCol)
    return order

ssePerPixelMax = 3 * 255 * 255

def _analysisBlocks(image):
    across = max(1, min(analysisCells, image.width, image.height))
    entropyCap = math.log2(entropyBins)
    blocks = []
    for row in range(across):
        y0 = (row * image.height) // across
        y1 = ((row + 1) * image.height) // across
        for col in range(across):
            x0 = (col * image.width) // across
            x1 = ((col + 1) * image.width) // across
            if x1 <= x0 or y1 <= y0:
                continue
            region = Region(x0, y0, x1, y1)
            entropy = calculateEntropy(image, region)
            entropyLevel = int(round(255 * min(1.0, entropy / entropyCap)))
            color, sse = regionAverageAndSSE(image.pix, x0, y0, x1, y1)
            pixels = (x1 - x0) * (y1 - y0)
            normSSE = 0.0 if pixels == 0 else min(1.0, sse / (pixels * ssePerPixelMax))
            sseLevel = int(round(255 * normSSE))
            blocks.append((region, entropyLevel, sseLevel, entropy, sse))
    return blocks

class IntelligentProcessSession:
    def __init__(self, image, budget, shapeType=shapeSquare):
        self.image = image
        self.budget = budget
        self.shapeType = shapeType
        self.engine = engineIntelligent
        self.stage = "grey"
        self.stageTitle = "Greyscale"
        self.grey = rgbToGreyscale(image)
        self.edgeStrength = edgeStrengthForIntelligent(image)
        peak = max(max(row) for row in self.edgeStrength) if self.edgeStrength else 0
        self.edgePeak = peak
        self.lastEntropy = None
        self.lastSSE = None
        self.lastFloodColor = None
        self.lastFloodCount = 0
        if peak <= 0:
            self.order = []
        else:
            self.order = _traceEdgeOrder(self.edgeStrength, peak * edgeTraceThreshold)

        blocks = _analysisBlocks(image)
        self.entropyBlocks = sorted(blocks, key=lambda item: item[1], reverse=True)
        self.sseBlocks = sorted(blocks, key=lambda item: item[2], reverse=True)
        self.entropyIndex = 0
        self.sseIndex = 0
        self.floodRegions = None
        self.fillIndex = 0
        self.regionsPerStep = 1

        self.canvas = [row[:] for row in image.pix]
        self.greyRow = 0
        self.edgesStarted = False
        self.revealed = 0
        greyTicks = greySeconds * 30 * processStepsPerTick
        self.rowsPerStep = max(1, math.ceil(image.height / greyTicks))
        traceTicks = edgeTraceSeconds * 30 * processStepsPerTick
        if self.order:
            self.pixelsPerStep = max(1, math.ceil(len(self.order) / traceTicks))
        else:
            self.pixelsPerStep = 1
        measureTicks = entropySeconds * 30 * processStepsPerTick
        blockCount = max(1, len(blocks))
        self.measurePerStep = max(1, math.ceil(blockCount / measureTicks))

    def _dimCanvas(self):
        for rowIndex, row in enumerate(self.canvas):
            self.canvas[rowIndex] = [
                (pixel[0] // 3, pixel[0] // 3, pixel[0] // 3)
                for pixel in row
            ]

    def _showGrey(self):
        self.canvas = [row[:] for row in self.grey.pix]

    def _paintBlocks(self, blocks, start, levelIndex):
        end = min(len(blocks), start + self.measurePerStep)
        for index in range(start, end):
            region, entropyLevel, sseLevel, entropy, sse = blocks[index]
            self.lastEntropy = entropy
            self.lastSSE = sse
            level = entropyLevel if levelIndex == 1 else sseLevel
            color = (level, level, level)
            for y in range(region.y0, region.y1):
                row = self.canvas[y]
                for x in range(region.x0, region.x1):
                    row[x] = color
        return end

    def stepOnce(self):
        if self.stage == "grey":
            end = min(self.image.height, self.greyRow + self.rowsPerStep)
            for row in range(self.greyRow, end):
                self.canvas[row] = list(self.grey.pix[row])
            self.greyRow = end
            if self.greyRow >= self.image.height:
                self.stage = "edge"
            return True

        if self.stage == "edge":
            if not self.edgesStarted:
                self.edgesStarted = True
                self.stageTitle = "Edge Trace"
                self._dimCanvas()
            if self.revealed < len(self.order):
                end = min(len(self.order), self.revealed + self.pixelsPerStep)
                for index in range(self.revealed, end):
                    row, col = self.order[index]
                    self.canvas[row][col] = (255, 255, 255)
                self.revealed = end
                return True
            self.stage = "entropy"
            return True

        if self.stage == "entropy":
            if self.entropyIndex == 0:
                self.stageTitle = "Entropy"
                self._showGrey()
            if self.entropyIndex < len(self.entropyBlocks):
                self.entropyIndex = self._paintBlocks(
                    self.entropyBlocks, self.entropyIndex, 1
                )
                return True
            self.stage = "sse"
            return True

        if self.stage == "sse":
            if self.sseIndex == 0:
                self.stageTitle = "SSE"
                self._showGrey()
            if self.sseIndex < len(self.sseBlocks):
                self.sseIndex = self._paintBlocks(self.sseBlocks, self.sseIndex, 2)
                return True
            self.stage = "flood"
            return True

        if self.floodRegions is None:
            self.stageTitle = "Flood Fill"
            built = buildFloodFill(
                self.image, self.edgeStrength, self.budget, self.shapeType
            )
            self.floodRegions = built["regions"]
            slots = floodSeconds * 30 * processStepsPerTick
            self.regionsPerStep = max(
                1, math.ceil(max(1, len(self.floodRegions)) / slots)
            )
            self._showGrey()
            self._dimCanvas()
        if self.fillIndex < len(self.floodRegions):
            end = min(len(self.floodRegions), self.fillIndex + self.regionsPerStep)
            for region in self.floodRegions[self.fillIndex:end]:
                color = region["color"]
                self.lastFloodColor = color
                self.lastFloodCount = len(region["pixels"])
                for y, x in region["pixels"]:
                    self.canvas[y][x] = color
            self.fillIndex = end
            return True
        return False

    def stepMany(self, count):
        done = 0
        while done < count:
            if not self.stepOnce():
                break
            done += 1
        return done

    def hasMoreSteps(self):
        if self.stage != "flood":
            return True
        if self.floodRegions is None:
            return True
        return self.fillIndex < len(self.floodRegions)

    def renderWorking(self):
        return PixImage(self.image.width, self.image.height, self.canvas)

# -----------------------------------------------------------------------------
# Upload and crop
# -----------------------------------------------------------------------------

def compositeToPanel(pilImage, scale, offsetX, offsetY, size=panelSize):
    rgb = pilImage.convert("RGB")
    srcW, srcH = rgb.size
    scaledW = max(1, int(round(srcW * scale)))
    scaledH = max(1, int(round(srcH * scale)))
    scaled = rgb.resize((scaledW, scaledH), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (size, size), colorLetterbox)
    canvas.paste(scaled, (int(round(offsetX)), int(round(offsetY))))
    return canvas

def chooseImageFile():
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Upload PNG or JPEG",
        filetypes=imageFiletypes,
    )
    root.destroy()
    return path

def refreshPendingPreview(self):
    if self.pendingPil is None:
        self.pendingPreview = None
        return
    fitted = compositeToPanel(
        self.pendingPil,
        self.pendingScale,
        self.pendingOffsetX,
        self.pendingOffsetY,
        panelSize,
    )
    self.pendingPreview = CMUImage(fitted)

def fitPending(self):
    srcW, srcH = self.pendingPil.size
    self.pendingScale = min(panelSize / srcW, panelSize / srcH)
    scaledW = srcW * self.pendingScale
    scaledH = srcH * self.pendingScale
    self.pendingOffsetX = (panelSize - scaledW) / 2
    self.pendingOffsetY = (panelSize - scaledH) / 2
    self.refreshPendingPreview()

def fillPending(self):
    srcW, srcH = self.pendingPil.size
    self.pendingScale = max(panelSize / srcW, panelSize / srcH)
    scaledW = srcW * self.pendingScale
    scaledH = srcH * self.pendingScale
    self.pendingOffsetX = (panelSize - scaledW) / 2
    self.pendingOffsetY = (panelSize - scaledH) / 2
    self.refreshPendingPreview()

def zoomPending(self, factor, anchorX=None, anchorY=None):
    if anchorX is None:
        anchorX = panelSize / 2
    if anchorY is None:
        anchorY = panelSize / 2

    oldScale = self.pendingScale
    newScale = max(minScale, min(maxScale, oldScale * factor))
    if newScale == oldScale:
        return

    imgX = (anchorX - self.pendingOffsetX) / oldScale
    imgY = (anchorY - self.pendingOffsetY) / oldScale
    self.pendingScale = newScale
    self.pendingOffsetX = anchorX - imgX * newScale
    self.pendingOffsetY = anchorY - imgY * newScale
    self.refreshPendingPreview()

def beginResizeSession(self, path):
    suffix = Path(path).suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg"}:
        return False

    with Image.open(path) as img:
        pending = img.convert("RGB").copy()

    self.pendingPath = str(path)
    self.pendingPil = pending
    self.isDragging = False
    self.fitPending()
    self.screen = "resize"
    return True

def cancelResizeSession(self):
    self.pendingPath = None
    self.pendingPil = None
    self.pendingPreview = None
    self.isDragging = False
    self.screen = "main"

def confirmResizeSession(self):
    if self.pendingPil is None:
        return

    fitted = compositeToPanel(
        self.pendingPil,
        self.pendingScale,
        self.pendingOffsetX,
        self.pendingOffsetY,
        panelSize,
    )

    self.sourcePath = self.pendingPath
    self.originalImage = PixImage.fromPil(fitted)
    self.originalDisplay = CMUImage(fitted)
    self.quadTreeRoot = QuadTreeNode.rootFromImage(self.originalImage)

    self.reconstruction = None
    self.reconstructionDisplay = None
    self.reconGridCols = 0
    self.reconGridRows = 0
    self.reconSSE = 0
    self.reconMSE = 0.0
    self.reconAccuracy = None

    self.pendingPath = None
    self.pendingPil = None
    self.pendingPreview = None
    self.isDragging = False
    self.screen = "main"

def hitResizeButton(self, x, y):
    for name, button in self.resizeButtons.items():
        if pointInRect(x, y, button["left"], button["top"],
                       button["width"], button["height"]):
            return name
    return None

def pointInCropFrame(self, x, y):
    return pointInRect(x, y, self.cropLeft, self.cropTop,
                       self.cropSize, self.cropSize)

ReVisionModel.refreshPendingPreview = refreshPendingPreview
ReVisionModel.fitPending = fitPending
ReVisionModel.fillPending = fillPending
ReVisionModel.zoomPending = zoomPending
ReVisionModel.beginResizeSession = beginResizeSession
ReVisionModel.cancelResizeSession = cancelResizeSession
ReVisionModel.confirmResizeSession = confirmResizeSession
ReVisionModel.hitResizeButton = hitResizeButton
ReVisionModel.pointInCropFrame = pointInCropFrame

def startUpload(app):
    path = chooseImageFile()
    if path:
        app.model.beginResizeSession(path)

# -----------------------------------------------------------------------------
# Interface layout
# -----------------------------------------------------------------------------

def designWindowSize():
    width = MARGIN * 2 + panelSize * 2 + panelGap
    mainHeight = (
        MARGIN * 2 + headerHeight + labelHeight
        + panelSize + accuracyArea + buttonArea + controlsArea
    )
    processHeight = (
        MARGIN * 2 + headerHeight + labelHeight
        + panelSize + 16 + processCtrlArea + 24
    )
    return width, max(mainHeight, processHeight)

def desktopSize():
    import pygame  # pyright: ignore[reportMissingImports]
    sizes = pygame.display.get_desktop_sizes()
    if sizes:
        return sizes[0]
    info = pygame.display.Info()
    return info.current_w, info.current_h

def centerOsWindow(width, height):
    import pygame  # pyright: ignore[reportMissingImports]
    deskW, deskH = desktopSize()
    x = max(0, int((deskW - width) / 2))
    y = max(0, int((deskH - height) / 2))
    try:
        from pygame._sdl2.video import Window  # pyright: ignore[reportMissingImports]
        Window.from_display_module().position = (x, y)
        return
    except Exception:
        pass
    try:
        import ctypes
        hwnd = pygame.display.get_wm_info()["window"]
        ctypes.windll.user32.SetWindowPos(
            hwnd, 0, x, y, int(width), int(height), 0x0040
        )
    except Exception:
        pass

def toggleFullScreen(app):
    import pygame  # pyright: ignore[reportMissingImports]
    if app.model.fullScreen:
        width, height = designWindowSize()
        flags = pygame.RESIZABLE
        app.model.fullScreen = False
    else:
        width, height = desktopSize()
        flags = pygame.FULLSCREEN
        app.model.fullScreen = True
    width, height = int(width), int(height)
    screen = pygame.display.set_mode((width, height), flags)
    if not app.model.fullScreen:
        screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)
        centerOsWindow(width, height)
    app._app._screen = screen
    app._app.handleResize(width, height)
    app._app._screen = pygame.display.get_surface()

def shiftBox(box, dx, dy):
    box["left"] += dx
    box["top"] += dy

def centerDesign(self, windowWidth, windowHeight):
    designWidth, designHeight = designWindowSize()
    dx = (windowWidth - designWidth) / 2
    dy = (windowHeight - designHeight) / 2
    self.logoLeft += dx
    self.logoTop += dy
    self.originalPanelLeft += dx
    self.originalPanelTop += dy
    self.reconPanelLeft += dx
    self.reconPanelTop += dy
    self.sliderLeft += dx
    self.sliderTop += dy
    self.budgetLabelX += dx
    self.budgetLabelY += dy
    shiftBox(self.budgetInputField, dx, dy)
    self.shapeTypeLabelX += dx
    self.shapeTypeLabelY += dy
    self.engineTypeLabelX += dx
    self.engineTypeLabelY += dy
    self.processPreviewLeft += dx
    self.processPreviewTop += dy
    self.processPreviewRight += dx
    self.processMathLeft += dx
    self.processMathTop += dy
    self.cropLeft += dx
    self.cropTop += dy
    for button in (
        self.uploadButton,
        self.processButton,
        self.reconstructButton,
        self.processBackButton,
        self.fullScreenButton,
    ):
        shiftBox(button, dx, dy)
    for button in self.shapeButtons.values():
        shiftBox(button, dx, dy)
    for button in self.engineButtons.values():
        shiftBox(button, dx, dy)
    for button in self.processControlButtons.values():
        shiftBox(button, dx, dy)
    for button in self.resizeButtons.values():
        shiftBox(button, dx, dy)

def buildInterfaceLayout(self, windowWidth, windowHeight):
    if self.fullScreen:
        layoutWidth = designWindowSize()[0]
    else:
        layoutWidth = windowWidth
    self.panelSize = panelSize
    self.cropSize = panelSize
    self.logoLeft = MARGIN
    self.logoTop = MARGIN
    self.originalPanelLeft = MARGIN
    self.originalPanelTop = MARGIN + headerHeight + labelHeight
    self.reconPanelLeft = MARGIN + panelSize + panelGap
    self.reconPanelTop = MARGIN + headerHeight + labelHeight

    buttonTop = self.originalPanelTop + panelSize + accuracyArea
    self.uploadButton = {
        "left": MARGIN,
        "top": buttonTop,
        "width": 140,
        "height": 32,
        "label": "Upload Image",
    }
    self.processButton = {
        "left": MARGIN + 140 + 12,
        "top": buttonTop,
        "width": 140,
        "height": 32,
        "label": "Process",
    }
    self.reconstructButton = {
        "left": MARGIN + 2 * (140 + 12),
        "top": buttonTop,
        "width": 140,
        "height": 32,
        "label": "Reconstruct",
    }

    controlsTop = buttonTop + 56
    controlH = 32
    self.sliderLeft = MARGIN
    self.sliderTop = controlsTop + 28
    self.sliderWidth = 220
    self.sliderTrackHeight = 6
    self.sliderHitPadding = 12
    self.budgetLabelX = self.sliderLeft + self.sliderWidth / 2
    self.budgetLabelY = controlsTop + 8
    self.budgetInputField = {
        "left": self.sliderLeft + (self.sliderWidth - 64) / 2,
        "top": self.sliderTop + 18,
        "width": 64,
        "height": 28,
    }

    shapeColLeft = MARGIN + 300
    shapeColWidth = layoutWidth - shapeColLeft - MARGIN
    shapeBtnW, shapeBtnH, shapeGap = 110, controlH, 12
    shapePairW = shapeBtnW * 2 + shapeGap
    shapeBtnStart = shapeColLeft + (shapeColWidth - shapePairW) / 2
    self.shapeTypeLabelX = shapeColLeft + shapeColWidth / 2
    self.shapeTypeLabelY = controlsTop + 8
    self.shapeButtons = {
        shapeSquare: {
            "left": shapeBtnStart,
            "top": controlsTop + 28,
            "width": shapeBtnW,
            "height": shapeBtnH,
            "label": "Square",
            "shape": shapeSquare,
        },
        shapeRectangle: {
            "left": shapeBtnStart + shapeBtnW + shapeGap,
            "top": controlsTop + 28,
            "width": shapeBtnW,
            "height": shapeBtnH,
            "label": "Rectangle",
            "shape": shapeRectangle,
        },
    }

    engineTop = controlsTop + 78
    engineBtnW, engineBtnH, engineGap = 140, controlH, 14
    enginePairW = engineBtnW * 2 + engineGap
    engineStart = (layoutWidth - enginePairW) / 2
    self.engineTypeLabelX = layoutWidth / 2
    self.engineTypeLabelY = engineTop + 8
    self.engineButtons = {
        engineUniform: {
            "left": engineStart,
            "top": engineTop + 28,
            "width": engineBtnW,
            "height": engineBtnH,
            "label": "Uniform Grid",
            "engine": engineUniform,
        },
        engineRecursive: {
            "left": engineStart + engineBtnW + engineGap,
            "top": engineTop + 28,
            "width": engineBtnW,
            "height": engineBtnH,
            "label": "Recursive",
            "engine": engineRecursive,
        },
        engineIntelligent: {
            "left": engineStart,
            "top": engineTop + 28 + engineBtnH + 12,
            "width": enginePairW,
            "height": engineBtnH,
            "label": "Intelligent Reconstruction",
            "engine": engineIntelligent,
        },
    }

    self.processPreviewSize = panelSize
    self.processPreviewLeft = self.originalPanelLeft
    self.processPreviewTop = self.originalPanelTop
    self.processPreviewRight = self.reconPanelLeft

    ctrlTop = self.processPreviewTop + panelSize + 16
    ctrlH = 32
    ctrlW = 100
    ctrlGap = 12
    ctrlLabels = ["Start", "Pause", "Resume", "Restart"]
    ctrlTotal = len(ctrlLabels) * ctrlW + (len(ctrlLabels) - 1) * ctrlGap
    ctrlStart = (layoutWidth - ctrlTotal) / 2
    self.processControlButtons = {}
    for i, label in enumerate(ctrlLabels):
        self.processControlButtons[label] = {
            "left": ctrlStart + i * (ctrlW + ctrlGap),
            "top": ctrlTop,
            "width": ctrlW,
            "height": ctrlH,
            "label": label,
        }

    self.processMathLeft = self.originalPanelLeft
    self.processMathTop = ctrlTop + ctrlH + 16
    self.processMathWidth = panelSize * 2 + panelGap

    self.fullScreenButton = {
        "left": layoutWidth - 12 - 120,
        "top": 12,
        "width": 120,
        "height": 28,
        "label": "Window" if self.fullScreen else "Full Screen",
    }
    self.processBackButton = {
        "left": self.fullScreenButton["left"] - 12 - 90,
        "top": 12,
        "width": 90,
        "height": 28,
        "label": "Back",
    }

    self.cropLeft = (layoutWidth - panelSize) / 2
    self.cropTop = self.originalPanelTop

    buttonTop = self.cropTop + panelSize + 16
    buttonH = 32
    buttonW = 72
    gap = 10
    labels = ["Zoom -", "Zoom +", "Fit", "Fill", "Cancel", "Confirm"]
    totalW = len(labels) * buttonW + (len(labels) - 1) * gap
    startLeft = (layoutWidth - totalW) / 2
    self.resizeButtons = {}
    for i, label in enumerate(labels):
        self.resizeButtons[label] = {
            "left": startLeft + i * (buttonW + gap),
            "top": buttonTop,
            "width": buttonW,
            "height": buttonH,
            "label": label,
        }

    if self.fullScreen:
        centerDesign(self, windowWidth, windowHeight)

# -----------------------------------------------------------------------------
# Drawing — buttons and main controls
# -----------------------------------------------------------------------------

def drawSelectionGlow(left, top, width, height):
    drawRect(left - 4, top - 4, width + 8, height + 8,
             fill=None, border=colorSelect, borderWidth=3,
             opacity=35, align="top-left")
    drawRect(left - 2, top - 2, width + 4, height + 4,
             fill=None, border=colorSelect, borderWidth=2,
             opacity=70, align="top-left")
    drawRect(left, top, width, height,
             fill=None, border=colorSelect, borderWidth=2,
             opacity=100, align="top-left")

def drawButton(button, selected=False, glow=False):
    left, top = button["left"], button["top"]
    width, height = button["width"], button["height"]
    if selected and glow:
        drawSelectionGlow(left, top, width, height)
    drawRect(left, top, width, height,
             fill=None, border=colorOutline,
             borderWidth=4 if selected else 2, align="top-left")
    drawLabel(button["label"],
              left + width / 2, top + height / 2,
              size=13, bold=selected, fill=colorText)

def drawBudgetSlider(m):
    drawLabel("Shape Budget", m.budgetLabelX, m.budgetLabelY,
              size=15, bold=True, fill=colorText)

    trackY = m.sliderTop + m.sliderTrackHeight / 2
    drawRect(m.sliderLeft, m.sliderTop, m.sliderWidth, m.sliderTrackHeight,
             fill=None, border=colorOutline, borderWidth=2, align="top-left")
    knobX = m.budgetToSliderX()
    drawRect(knobX - 6, trackY - 10, 12, 20,
             fill=colorBg, border=colorOutline, borderWidth=2, align="top-left")

    field = m.budgetInputField
    if m.budgetInputFocused:
        drawSelectionGlow(field["left"], field["top"], field["width"], field["height"])
    drawRect(field["left"], field["top"], field["width"], field["height"],
             fill=None, border=colorOutline,
             borderWidth=4 if m.budgetInputFocused else 2,
             align="top-left")
    displayText = m.budgetInputText if m.budgetInputFocused else str(m.budget)
    if m.budgetInputFocused:
        displayText = displayText + "|"
    drawLabel(displayText,
              field["left"] + field["width"] / 2,
              field["top"] + field["height"] / 2,
              size=15, bold=True, fill=colorText)

def drawShapeTypeControls(m):
    drawLabel("Shape Type", m.shapeTypeLabelX, m.shapeTypeLabelY,
              size=15, bold=True, fill=colorText)
    for shape, button in m.shapeButtons.items():
        drawButton(button, selected=(m.shapeType == shape), glow=True)

def drawEngineTypeControls(m):
    drawLabel("Reconstruction Type", m.engineTypeLabelX, m.engineTypeLabelY,
              size=15, bold=True, fill=colorText)
    for engine, button in m.engineButtons.items():
        drawButton(button, selected=(m.reconEngine == engine), glow=True)

def drawMainControls(m):
    drawBudgetSlider(m)
    drawShapeTypeControls(m)
    drawEngineTypeControls(m)

# -----------------------------------------------------------------------------
# Drawing — logo
# -----------------------------------------------------------------------------

def drawOutlineRect(left, top, width, height, borderWidth=1):
    drawRect(left, top, width, height, fill=None, border=colorOutline,
             borderWidth=borderWidth, align="top-left")

def hexVertices(cx, cy, radius):
    verts = []
    for i in range(6):
        angle = math.radians(-90 + i * 60)
        verts.append((cx + radius * math.cos(angle),
                      cy + radius * math.sin(angle)))
    return verts

def clipSegmentToLeft(x1, y1, x2, y2, midX):
    if x1 > midX and x2 > midX:
        return None
    if x1 <= midX and x2 <= midX:
        return (x1, y1, x2, y2)
    if x1 > midX:
        x1, y1, x2, y2 = x2, y2, x1, y1
    t = (midX - x1) / (x2 - x1)
    return (x1, y1, midX, y1 + t * (y2 - y1))

def drawHexLeftHalf(cx, cy, radius, lineWidth=1.5):
    verts = hexVertices(cx, cy, radius)
    for i in range(6):
        x1, y1 = verts[i]
        x2, y2 = verts[(i + 1) % 6]
        clipped = clipSegmentToLeft(x1, y1, x2, y2, cx)
        if clipped is not None:
            ax, ay, bx, by = clipped
            drawLine(ax, ay, bx, by, fill=colorOutline, lineWidth=lineWidth)

def drawReconstructionPatches(cx, cy, outerR, innerR, size):
    s = size
    outerPatches = [
        (0.02, -outerR * 0.95, s * 0.18, s * 0.07),
        (outerR * 0.55, -outerR * 0.55, s * 0.10, s * 0.16),
        (outerR * 0.72, -outerR * 0.08, s * 0.14, s * 0.08),
        (outerR * 0.48, outerR * 0.42, s * 0.12, s * 0.14),
        (0.04, outerR * 0.78, s * 0.22, s * 0.06),
    ]
    innerPatches = [
        (0.03, -innerR * 0.7, s * 0.12, s * 0.05),
        (innerR * 0.55, -innerR * 0.15, s * 0.06, s * 0.12),
        (innerR * 0.25, innerR * 0.45, s * 0.14, s * 0.06),
    ]

    for leftOff, topOff, w, h in outerPatches + innerPatches:
        drawOutlineRect(cx + leftOff, cy + topOff, w, h)

def drawLogoMark(left, top, size):
    cx = left + size / 2
    cy = top + size / 2
    outerR = size * 0.46
    innerR = size * 0.26

    drawHexLeftHalf(cx, cy, outerR, lineWidth=2)
    drawHexLeftHalf(cx, cy, innerR, lineWidth=1.5)

    drawReconstructionPatches(cx, cy, outerR, innerR, size)

def drawBrandHeader(logoLeft, logoTop):
    drawLogoMark(logoLeft, logoTop, logoSize)
    drawLabel(
        "reVision",
        logoLeft + logoSize + 14,
        logoTop + logoSize / 2,
        size=28,
        bold=True,
        fill=colorText,
        align="left",
    )

# -----------------------------------------------------------------------------
# Drawing — panels and screens
# -----------------------------------------------------------------------------

def drawPanelFrame(left, top, size, title):
    drawLabel(title, left + size / 2, top - labelHeight / 2,
              size=16, bold=True, fill=colorText)
    drawRect(left, top, size, size, fill=colorPanelBg,
             border=colorOutline, borderWidth=2, align="top-left")

def drawImagePanel(left, top, size, title, displayImage):
    drawPanelFrame(left, top, size, title)
    if displayImage is not None:
        drawImage(displayImage, left, top, width=size, height=size)

def drawReconstructionAccuracy(m):
    if m.reconstruction is None or m.reconAccuracy is None:
        return
    drawLabel(
        f"Reconstruction Accuracy {m.reconAccuracy:.1f}%",
        m.reconPanelLeft + m.panelSize / 2,
        m.reconPanelTop + m.panelSize + 16,
        size=14, bold=True, fill=colorText,
    )

def redrawMain(app):
    m = app.model
    drawBrandHeader(m.logoLeft, m.logoTop)
    drawButton(m.fullScreenButton)
    drawImagePanel(m.originalPanelLeft, m.originalPanelTop,
                   m.panelSize, "Original Image", m.originalDisplay)
    drawImagePanel(m.reconPanelLeft, m.reconPanelTop,
                   m.panelSize, "Reconstruction", m.reconstructionDisplay)
    drawReconstructionAccuracy(m)
    drawButton(m.uploadButton)
    drawButton(m.processButton)
    drawButton(m.reconstructButton)
    drawMainControls(m)

def redrawResize(app):
    m = app.model
    drawBrandHeader(m.logoLeft, m.logoTop)
    drawButton(m.fullScreenButton)
    drawLabel("Fit & Resize", app.width / 2, m.cropTop - labelHeight / 2,
              size=16, bold=True, fill=colorText)

    drawRect(m.cropLeft, m.cropTop, m.cropSize, m.cropSize,
             fill=colorPanelBg, border=colorOutline, borderWidth=2,
             align="top-left")
    if m.pendingPreview is not None:
        drawImage(m.pendingPreview, m.cropLeft, m.cropTop,
                  width=m.cropSize, height=m.cropSize)
    drawRect(m.cropLeft, m.cropTop, m.cropSize, m.cropSize,
             fill=None, border=colorOutline, borderWidth=2, align="top-left")

    for button in m.resizeButtons.values():
        drawButton(button)

    scalePct = int(round(m.pendingScale * 100))
    drawLabel(f"Scale: {scalePct}%",
              app.width / 2,
              m.resizeButtons["Confirm"]["top"] + 48,
              size=12, fill=colorText)

def accuracyValue(sse, pixels):
    if pixels <= 0:
        return "--"
    mse = sse / (3 * pixels)
    return f"{accuracyFromMSE(mse):.1f}%"

def processMathEntries(m):
    session = m.processSession
    if session is None:
        return [
            ("line", "Upload an image to see how it is rebuilt."),
        ]
    if session.engine == engineUniform:
        accuracy = "--"
        if session.filledPixels > 0:
            accuracy = accuracyValue(session.totalSSE, session.filledPixels)
        return [
            ("line", "Each cell becomes its average color."),
            ("line", "average = sum(R, G, B) / pixel count"),
            ("line", "SSE = sum (pixel - average)^2"),
            ("row", "Grid", f"{session.cols} x {session.rows}"),
            ("row", "Accuracy", accuracy),
        ]
    if session.engine == engineRecursive:
        gain = session.root.splitGain if session.lastGain is None else session.lastGain
        pixels = session.image.width * session.image.height
        return [
            ("line", "The biggest error drop is split next."),
            ("line", "gain = parent SSE - child SSE"),
            ("line", "square -> 4 pieces, rectangle -> 2"),
            ("row", "Leaves", f"{session.leafCount} / {session.budget}"),
            ("row", "Gain", f"{gain:,}"),
            ("row", "Accuracy", accuracyValue(session.totalSSE, pixels)),
        ]
    if session.stage == "grey":
        return [
            ("line", "Brightness is used to find edges."),
            ("line", "Y = 0.299R + 0.587G + 0.114B"),
        ]
    if session.stage == "edge":
        cutoff = session.edgePeak * edgeTraceThreshold
        return [
            ("line", "A strong edge becomes a wall."),
            ("line", "wall if strength >= 0.30 x peak"),
            ("row", "Cutoff", f"{cutoff:,.0f}"),
        ]
    if session.stage == "entropy":
        entropy = "--"
        if session.entropyIndex > 0 and session.lastEntropy is not None:
            entropy = f"{session.lastEntropy:.2f}"
        return [
            ("line", "High entropy fits one color poorly."),
            ("line", "H = -sum p log2(p)"),
            ("row", "Entropy", entropy),
        ]
    if session.stage == "sse":
        sse = "--"
        if session.sseIndex > 0 and session.lastSSE is not None:
            sse = f"{session.lastSSE:,}"
        return [
            ("line", "SSE is the error of one average color."),
            ("line", "SSE = sum (pixel - average)^2"),
            ("row", "SSE", sse),
        ]
    if session.floodRegions is None:
        count = "--"
    else:
        count = f"{len(session.floodRegions)} / {session.budget}"
    return [
        ("line", "Touching open pixels share one average."),
        ("line", "count = min(regions, budget)"),
        ("row", "Regions", count),
    ]

def mathEntrySize(entry):
    if entry[0] == "line":
        return 15, int(len(entry[1]) * 15 * 0.75)
    label, value = entry[1], entry[2]
    return 18, int((len(label) + len(value) + 4) * 18 * 0.75)

def drawProcessMath(m):
    entries = processMathEntries(m)
    padX, padY, gap = 24, 16, 12
    contentWidth = 0
    contentHeight = padY
    for entry in entries:
        size, textWidth = mathEntrySize(entry)
        if textWidth > contentWidth:
            contentWidth = textWidth
        contentHeight += size + gap
    contentHeight += padY - gap

    width = contentWidth + padX * 2
    limitWidth = min(m.processMathWidth, m.windowWidth - 2 * MARGIN)
    if width > limitWidth:
        width = limitWidth
    height = contentHeight
    left = m.processMathLeft + (m.processMathWidth - width) / 2
    top = m.processMathTop
    if left < MARGIN:
        left = MARGIN
    if left + width > m.windowWidth - MARGIN:
        left = max(MARGIN, m.windowWidth - MARGIN - width)
    bottomLimit = m.windowHeight - MARGIN
    if top + height > bottomLimit:
        height = bottomLimit - top
    if height < 36:
        return

    drawRect(left, top, width, height, fill=colorPanelBg,
             border=colorOutline, borderWidth=2, align="top-left")
    y = top + padY
    center = left + width / 2
    for entry in entries:
        size, textWidth = mathEntrySize(entry)
        if y + size > top + height - 8:
            break
        if entry[0] == "line":
            drawLabel(entry[1], center, y + size / 2,
                      size=size, fill=colorText)
        else:
            drawLabel(entry[1], center - 12, y + size / 2,
                      size=size, fill=colorText, align="right")
            drawLabel(entry[2], center + 12, y + size / 2,
                      size=size, bold=True, fill=colorText, align="left")
        y += size + gap

def redrawProcess(app):
    m = app.model
    drawBrandHeader(m.logoLeft, m.logoTop)
    drawButton(m.fullScreenButton)
    drawButton(m.processBackButton)

    drawImagePanel(m.originalPanelLeft, m.originalPanelTop,
                   m.panelSize, "Original", m.originalDisplay)
    if m.reconEngine == engineIntelligent and m.processSession is not None:
        workingTitle = m.processSession.stageTitle
    elif m.reconEngine == engineIntelligent:
        workingTitle = "Greyscale"
    else:
        workingTitle = "Working"
    drawImagePanel(m.reconPanelLeft, m.reconPanelTop,
                   m.panelSize, workingTitle, m.processWorkingDisplay)

    for button in m.processControlButtons.values():
        drawButton(button)
    drawProcessMath(m)

def redrawAll(app):
    drawRect(0, 0, app.width, app.height, fill=colorBg, align="top-left")
    if app.model.screen == "resize":
        redrawResize(app)
    elif app.model.screen == "process":
        redrawProcess(app)
    else:
        redrawMain(app)

# -----------------------------------------------------------------------------
# Uniform grid process animation
# -----------------------------------------------------------------------------

def renderCompletedRegions(image, completed):
    width = image.width
    height = image.height
    pix = [[(0, 0, 0) for col in range(width)] for row in range(height)]
    result = PixImage(width, height, pix)
    for region, color in completed:
        fillRegion(result, region.x0, region.y0, region.x1, region.y1, color)
    return result

class UniformGridSession:
    def __init__(self, image, budget, shapeType=shapeSquare):
        self.image = image
        self.budget = budget
        self.shapeType = shapeType
        self.engine = engineUniform
        width, height = image.width, image.height
        self.cols, self.rows = gridDimensionsForBudget(
            budget, shapeType, width, height
        )
        self.cells = []
        for row in range(self.rows):
            y0 = (row * height) // self.rows
            y1 = ((row + 1) * height) // self.rows
            for col in range(self.cols):
                x0 = (col * width) // self.cols
                x1 = ((col + 1) * width) // self.cols
                self.cells.append(Region(x0, y0, x1, y1))
        self.nextIndex = 0
        self.completed = []
        self.leafCount = 0
        self.totalSSE = 0
        self.filledPixels = 0
        self.lastColor = None
        self.lastSSE = 0
        self.stepsDone = 0
        slots = processGridSeconds * 30 * processStepsPerTick
        self.cellsPerStep = max(1, math.ceil(len(self.cells) / slots))

    def stepOnce(self):
        if self.nextIndex >= len(self.cells):
            return False
        end = min(len(self.cells), self.nextIndex + self.cellsPerStep)
        while self.nextIndex < end:
            region = self.cells[self.nextIndex]
            color, sse = regionAverageAndSSE(
                self.image.pix, region.x0, region.y0, region.x1, region.y1
            )
            self.lastColor = color
            self.lastSSE = sse
            self.totalSSE += sse
            self.filledPixels += region.width() * region.height()
            self.completed.append((region, color))
            self.nextIndex += 1
            self.leafCount = len(self.completed)
            self.stepsDone += 1
        return True

    def stepMany(self, count):
        done = 0
        while done < count:
            if not self.stepOnce():
                break
            done += 1
        return done

    def hasMoreSteps(self):
        return self.nextIndex < len(self.cells)

    def renderWorking(self):
        return renderCompletedRegions(self.image, self.completed)

# =============================================================================
# Process session dispatch
# =============================================================================

def makeProcessSession(image, budget, shapeType, engine):
    if engine == engineIntelligent:
        return IntelligentProcessSession(image, budget, shapeType)
    if engine == engineRecursive:
        return AdaptiveSplitSession(image, budget, shapeType)
    return UniformGridSession(image, budget, shapeType)

# =============================================================================
# App launch
# =============================================================================

windowWidth = MARGIN * 2 + panelSize * 2 + panelGap
mainHeight = (MARGIN * 2 + headerHeight + labelHeight
              + panelSize + accuracyArea + buttonArea + controlsArea)
processHeight = (MARGIN * 2 + headerHeight + labelHeight
                 + panelSize + 16 + processCtrlArea + 24)
windowHeight = max(mainHeight, processHeight)
runApp(width=windowWidth, height=windowHeight)
