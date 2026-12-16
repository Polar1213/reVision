import math

from constants import (
    budgetDefault,
    engineIntelligent,
    processStepsPerTick,
    shapeRectangle,
    shapeSquare,
)
from image import (
    PixImage,
    Region,
    applyConvolution,
    calculateEntropy,
    entropyBins,
    regionAverageAndSSE,
    rgbToGreyscale,
    sobelHorizontal,
    sobelVertical,
)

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

# =============================================================================
# Exempt code
# Every function from here to the end of this file is exempt.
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
