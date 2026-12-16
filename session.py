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
    def __init__(self, image, budget, shapeType=shapeSquare):
        self.image = image
        self.budget = budget
        self.shapeType = shapeType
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
        prepareLeafSplitGain(self.image, node, shapeType=self.shapeType)

    def _splitRank(self, node):
        return node.splitGain

    def _pushLeaf(self, node):
        rank = self._splitRank(node)
        if rank is not None and rank > 0:
            heapq.heappush(self.heap, (-rank, self.tie, node))
            self.tie += 1

    def _progress(self):
        gain = self.root.splitGain if self.lastGain is None else self.lastGain
        return SplitProgress(
            gain, self.leafCount, self.totalSSE, self.budget, self.stepsDone
        )

    def splitOnce(self):
        if self.cancelled:
            return False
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
            self.progress = self._progress()
            return True
        return False

    def hasMoreSplits(self):
        if self.cancelled:
            return False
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
