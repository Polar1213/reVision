import heapq

from algorithm import QuadTreeNode, prepareLeafSplitGain, splitLeafPrepared
from constants import shapeSquare

# =============================================================================
# Split session
# One queued split at a time. The tie counter keeps the queue order fixed.
# =============================================================================

class SplitProgress:
    def __init__(self, gain, leafCount, totalSSE, budget, stepsDone):
        self.gain = gain
        self.leafCount = leafCount
        self.totalSSE = totalSSE
        self.budget = budget
        self.stepsDone = stepsDone

class SplitSession:
    def __init__(self, image, budget, shapeType=shapeSquare, minWidth=1, minHeight=1,
                 edgeLambda=0, entropyAlpha=0):
        self.image = image
        self.budget = budget
        self.shapeType = shapeType
        self.minWidth = minWidth
        self.minHeight = minHeight
        self.edgeLambda = edgeLambda
        self.entropyAlpha = entropyAlpha
        self.leafCount = 1
        self.totalSSE = 0
        self.lastGain = None
        self.lastWays = 0
        self.lastParentSSE = 0
        self.lastChildSSE = 0
        self.stepsDone = 0
        self.tie = 0
        self.heap = []
        self.cancelled = False
        self.root = QuadTreeNode.rootFromImage(image)
        self._prepareLeaf(self.root)
        self.totalSSE = self.root.sse
        self.lastParentSSE = self.root.sse
        self.lastChildSSE = self.root.sse
        self._pushLeaf(self.root)
        self.progress = self._progress()

    def cancel(self):
        self.cancelled = True

    def _prepareLeaf(self, node):
        prepareLeafSplitGain(
            self.image, node, self.shapeType, self.minWidth, self.minHeight,
            self.edgeLambda, self.entropyAlpha,
        )

    def _pushLeaf(self, node):
        for index, candidate in enumerate(node._candidates):
            if candidate.gainPerShape <= 0:
                continue
            heapq.heappush(
                self.heap, (-candidate.gainPerShape, self.tie, node, index)
            )
            self.tie += 1

    def _candidate(self, node, index):
        candidates = getattr(node, "_candidates", None)
        if not candidates or index >= len(candidates):
            return None
        return candidates[index]

    def _usable(self, node, index, priority):
        if not node.isLeaf():
            return None
        candidate = self._candidate(node, index)
        if candidate is None or candidate.gainPerShape != priority:
            return None
        if candidate.gainPerShape <= 0 or candidate.added < 1:
            return None
        if self.leafCount + candidate.added > self.budget:
            return None
        return candidate

    def _progress(self):
        gain = self.root.splitGain if self.lastGain is None else self.lastGain
        return SplitProgress(
            gain, self.leafCount, self.totalSSE, self.budget, self.stepsDone
        )

    def splitOnce(self):
        if self.cancelled:
            return False
        while self.heap:
            negPriority, _tie, node, index = heapq.heappop(self.heap)
            candidate = self._usable(node, index, -negPriority)
            if candidate is None:
                continue

            node._pendingChildren = candidate.pending
            children = splitLeafPrepared(node)
            if not children:
                continue

            self.leafCount += len(children) - 1
            self.lastGain = candidate.deltaSSE
            self.lastWays = len(children)
            self.lastParentSSE = node.sse
            self.lastChildSSE = node.sse - candidate.deltaSSE
            self.totalSSE -= candidate.deltaSSE
            self.stepsDone += 1
            for child in children:
                self._prepareLeaf(child)
                self._pushLeaf(child)
            self.progress = self._progress()
            return True
        return False

    def hasMoreSplits(self):
        if self.cancelled:
            return False
        probe = list(self.heap)
        while probe:
            negPriority, _tie, node, index = heapq.heappop(probe)
            if self._usable(node, index, -negPriority) is not None:
                return True
        return False
