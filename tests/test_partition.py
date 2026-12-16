"""Uniform and adaptive runs share an image, a shape family, and a shape count.

Square mode stays four-way. Rectangle mode stays two-way. Cuts are midpoints.
"""

from algorithm import gainPerShape
from baseline import sampleImage
from constants import shapeRectangle, shapeSquare
from engine import compareUniformAndAdaptive, reconstruct
from configuration import ReconstructionConfig
from session import SplitSession


def covers(width, height, primitives):
    seen = [[False for _ in range(width)] for _ in range(height)]
    for primitive in primitives:
        for y in range(primitive["y0"], primitive["y1"]):
            for x in range(primitive["x0"], primitive["x1"]):
                assert not seen[y][x]
                seen[y][x] = True
    for row in seen:
        assert all(row)


def uint8Color(color):
    return (
        isinstance(color, tuple)
        and len(color) == 3
        and all(isinstance(channel, int) and not isinstance(channel, bool) for channel in color)
        and all(0 <= channel <= 255 for channel in color)
    )


def branchCounts(node):
    if node.isLeaf():
        return []
    found = [len(node.children)]
    for child in node.children:
        found.extend(branchCounts(child))
    return found


def test_gain_per_shape_prefers_the_cheaper_family_when_both_exist():
    assert gainPerShape(30, 4) == 10
    assert gainPerShape(12, 2) == 12
    assert gainPerShape(12, 2) > gainPerShape(30, 4)


def test_square_and_rectangle_keep_their_split_families():
    image = sampleImage()
    square = SplitSession(image, 50, shapeSquare)
    rectangle = SplitSession(image, 50, shapeRectangle)
    assert square.root._candidates
    assert rectangle.root._candidates
    assert all(candidate.added == 3 for candidate in square.root._candidates)
    assert all(candidate.added == 1 for candidate in rectangle.root._candidates)
    assert len(rectangle.root._candidates) == 2
    while square.splitOnce():
        pass
    while rectangle.splitOnce():
        pass
    assert square.leafCount <= 50
    assert rectangle.leafCount <= 50
    assert square.leafCount % 3 == 1
    assert branchCounts(square.root) == [4] * ((square.leafCount - 1) // 3)
    assert branchCounts(rectangle.root) == [2] * (rectangle.leafCount - 1)


def test_budget_minimum_size_and_cancellation():
    image = sampleImage()
    held = SplitSession(image, 3, shapeSquare)
    assert held.splitOnce() is False
    assert held.leafCount == 1
    oneQuad = SplitSession(image, 4, shapeSquare)
    assert oneQuad.splitOnce() is True
    assert oneQuad.leafCount == 4
    blocked = SplitSession(image, 50, shapeSquare, minWidth=5, minHeight=4)
    assert blocked.splitOnce() is False
    assert blocked.leafCount == 1
    running = SplitSession(image, 50, shapeRectangle)
    assert running.splitOnce() is True
    running.cancel()
    assert running.splitOnce() is False
    assert running.hasMoreSplits() is False


def test_uniform_and_adaptive_share_shape_count():
    image = sampleImage()
    for shape in (shapeSquare, shapeRectangle):
        uniform, adaptive = compareUniformAndAdaptive(image, shape, 50)
        assert uniform.image.width == adaptive.image.width == image.width
        assert uniform.image.height == adaptive.image.height == image.height
        assert uniform.metrics["shapes"] <= 50
        assert adaptive.metrics["count"] <= uniform.metrics["shapes"]
        assert adaptive.metrics["shapes"] == adaptive.metrics["count"]
        covers(image.width, image.height, [
            primitive for primitive in uniform.primitives
            if primitive["x1"] > primitive["x0"] and primitive["y1"] > primitive["y0"]
        ])
        covers(image.width, image.height, adaptive.primitives)
        for result in (uniform, adaptive):
            for primitive in result.primitives:
                assert uint8Color(primitive["color"])
        built = reconstruct(
            image, ReconstructionConfig(50, "uniform", shape, 1, 1)
        )
        other = reconstruct(
            image, ReconstructionConfig(50, "recursive", shape, 1, 1)
        )
        assert built.image.width == other.image.width
        assert built.metrics["count"] <= 50
        assert other.metrics["count"] <= 50
