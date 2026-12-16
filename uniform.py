import math

from algorithm import averageColor, gridRegions, regionAverageAndSSE
from constants import (
    engineUniform,
    processGridSeconds,
    processStepsPerTick,
    shapeSquare,
)
from renderer import renderFilledRegions

# =============================================================================
# Uniform grid reconstruction
# =============================================================================

def uniformGridReconstruct(image, budget, shapeType=shapeSquare):
    width = image.width
    height = image.height
    cols, rows, regions = gridRegions(budget, shapeType, width, height)

    colored = []
    for region in regions:
        color = averageColor(image, region.x0, region.y0, region.x1, region.y1)
        colored.append((region, color))
    return renderFilledRegions(image, colored, copySource=True), cols, rows

# -----------------------------------------------------------------------------
# Uniform grid process animation
# -----------------------------------------------------------------------------

def renderCompletedRegions(image, completed):
    return renderFilledRegions(image, completed, copySource=False)

class UniformGridSession:
    def __init__(self, image, budget, shapeType=shapeSquare):
        self.image = image
        self.budget = budget
        self.shapeType = shapeType
        self.engine = engineUniform
        width, height = image.width, image.height
        self.cols, self.rows, self.cells = gridRegions(
            budget, shapeType, width, height
        )
        self.nextIndex = 0
        self.completed = []
        self.leafCount = 0
        self.totalSSE = 0
        self.filledPixels = 0
        self.lastColor = None
        self.lastSSE = 0
        self.stepsDone = 0
        self.cancelled = False
        slots = processGridSeconds * 30 * processStepsPerTick
        self.cellsPerStep = max(1, math.ceil(len(self.cells) / slots))

    def cancel(self):
        self.cancelled = True

    def stepOnce(self):
        if self.cancelled or self.nextIndex >= len(self.cells):
            return False
        end = min(len(self.cells), self.nextIndex + self.cellsPerStep)
        while self.nextIndex < end:
            region = self.cells[self.nextIndex]
            if region.width() <= 0 or region.height() <= 0:
                color, sse = (0, 0, 0), 0.0
            else:
                color, sse = regionAverageAndSSE(
                    self.image, region.x0, region.y0, region.x1, region.y1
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
        return (not self.cancelled) and self.nextIndex < len(self.cells)

    def renderWorking(self):
        return renderCompletedRegions(self.image, self.completed)
