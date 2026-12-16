import math

from constants import (
    engineUniform,
    processGridSeconds,
    processStepsPerTick,
    shapeSquare,
)
from image import (
    PixImage,
    Region,
    averageColor,
    fillRegion,
    regionAverageAndSSE,
)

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
