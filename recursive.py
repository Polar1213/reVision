import heapq
import math

from constants import (
    engineRecursive,
    processSplitSeconds,
    processStepsPerTick,
    shapeRectangle,
    shapeSquare,
)
from image import PixImage, Region, fillRegion, regionAverageAndSSE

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
