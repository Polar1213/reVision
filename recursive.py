import math

from algorithm import QuadTreeNode
from constants import (
    engineRecursive,
    processSplitSeconds,
    processStepsPerTick,
    shapeSquare,
)
from renderer import renderProcessLeaves
from session import SplitSession

__all__ = [
    "AdaptiveSplitSession",
    "QuadTreeNode",
    "adaptiveQuadtreeReconstruct",
]

# =============================================================================
# Recursive reconstruction
# =============================================================================

class AdaptiveSplitSession:
    def __init__(self, image, budget, shapeType=shapeSquare):
        self.image = image
        self.budget = budget
        self.shapeType = shapeType
        self.engine = engineRecursive
        self._session = SplitSession(image, budget, shapeType)
        self._copyProgress()
        slots = processSplitSeconds * 30 * processStepsPerTick
        self.splitsPerStep = max(1, math.ceil(self.budget / slots))

    def _copyProgress(self):
        session = self._session
        self.root = session.root
        self.leafCount = session.leafCount
        self.totalSSE = session.totalSSE
        self.lastGain = session.lastGain
        self.lastWays = session.lastWays
        self.lastParentSSE = session.lastParentSSE
        self.lastChildSSE = session.lastChildSSE
        self.stepsDone = session.stepsDone
        self.progress = session.progress

    def stepOnce(self):
        did = 0
        while did < self.splitsPerStep:
            if not self._session.splitOnce():
                break
            did += 1
        self._copyProgress()
        return did > 0

    def stepMany(self, count):
        done = 0
        while done < count:
            if not self.stepOnce():
                break
            done += 1
        return done

    def hasMoreSteps(self):
        return self._session.hasMoreSplits()

    def cancel(self):
        self._session.cancel()

    def renderWorking(self):
        return renderProcessLeaves(self.image, self.root)

def adaptiveQuadtreeReconstruct(image, budget, shapeType=shapeSquare):
    session = AdaptiveSplitSession(image, budget, shapeType)
    while session.stepOnce():
        pass
    result = session.renderWorking()
    return result, session.root, session.leafCount
