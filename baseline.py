from configuration import ReconstructionConfig
from constants import shapeRectangle, shapeSquare
from engine import reconstruct
from image import (
    PixImage,
    Region,
    calculateEntropy,
    calculateRegionSSE,
    regionAverageAndSSE,
    sobelEdgeStrength,
)
from intelligent import intelligentReconstruct
from recursive import AdaptiveSplitSession, adaptiveQuadtreeReconstruct
from uniform import UniformGridSession, uniformGridReconstruct

def sampleImage():
    pix = []
    for y in range(6):
        row = []
        for x in range(8):
            row.append(((x * 30) % 256, (y * 40) % 256, (x * 7 + y * 11) % 256))
        pix.append(row)
    return PixImage(8, 6, pix)

def checksum(image):
    total = 0
    for y in range(image.height):
        for x in range(image.width):
            r, g, b = image.pix[y][x]
            total = (total * 131 + r * 3 + g * 5 + b * 7) % 10000019
    return total

def sessionFrames(session):
    frames = [checksum(session.renderWorking())]
    while session.stepOnce():
        frames.append(checksum(session.renderWorking()))
    return frames

golden = {
    "entropy": 3.533345,
    "average": [105, 100, 52],
    "regionSSE": 480088,
    "strengthSum": 5102.783492,
    "quads": [(0, 0, 4, 3), (4, 0, 8, 3), (0, 3, 4, 6), (4, 3, 8, 6)],
    "uniform-square-50": {
        "count": 49, "cols": 7, "rows": 7, "sse": 2850,
        "checksum": 8699758,
    },
    "uniform-rectangle-50": {
        "count": 48, "cols": 6, "rows": 8, "sse": 5700,
        "checksum": 9555075,
    },
    "recursive-square-50": {
        "count": 40, "sse": 3800, "checksum": 9757703,
        "finalLeaves": 40, "finalSSE": 3796,
        "gains": [None, 368076, 21714, 21714, 21714, 21714, 2670, 2670, 2670, 2670, 2670, 2670, 2670, 2670],
    },
    "recursive-rectangle-80": {
        "count": 48, "sse": 0, "checksum": 496556,
        "finalLeaves": 48, "finalSSE": 0,
    },
    "intelligent-square-50": {"count": 42, "sse": 10326, "checksum": 9335103},
    "intelligent-rectangle-50": {"count": 42, "sse": 10326, "checksum": 9335103},
}

def checkBaseline():
    from algorithm import quadrantRegions
    image = sampleImage()
    full = Region(0, 0, image.width, image.height)
    color, sse = regionAverageAndSSE(image, 0, 0, image.width, image.height)
    assert list(color) == golden["average"]
    assert sse == golden["regionSSE"]
    assert round(calculateEntropy(image, full), 6) == golden["entropy"]
    strength = sobelEdgeStrength(image)
    assert round(sum(sum(row) for row in strength), 6) == golden["strengthSum"]
    quads = [(q.x0, q.y0, q.x1, q.y1) for q in quadrantRegions(full)]
    assert quads == golden["quads"]

    result, cols, rows = uniformGridReconstruct(image, 50, shapeSquare)
    expect = golden["uniform-square-50"]
    sse, mse = calculateRegionSSE(image, result, 0, 0, image.width, image.height)
    assert (cols, rows, sse, checksum(result)) == (
        expect["cols"], expect["rows"], expect["sse"], expect["checksum"]
    )
    squareSession = UniformGridSession(image, 50, shapeSquare)
    assert sessionFrames(squareSession)[-1] == expect["checksum"]

    result, cols, rows = uniformGridReconstruct(image, 50, shapeRectangle)
    expect = golden["uniform-rectangle-50"]
    sse, mse = calculateRegionSSE(image, result, 0, 0, image.width, image.height)
    assert (cols, rows, sse, checksum(result)) == (
        expect["cols"], expect["rows"], expect["sse"], expect["checksum"]
    )

    result, root, count = adaptiveQuadtreeReconstruct(image, 50, shapeSquare)
    expect = golden["recursive-square-50"]
    sse, mse = calculateRegionSSE(image, result, 0, 0, image.width, image.height)
    assert count == expect["count"] and sse == expect["sse"]
    assert checksum(result) == expect["checksum"]
    session = AdaptiveSplitSession(image, 50, shapeSquare)
    assert session.progress.gain == session.root.splitGain
    assert session.lastGain is None
    gains = [session.lastGain]
    assert not hasattr(session, "heap")
    while session.stepOnce():
        gains.append(session.lastGain)
        assert session.progress.gain == session.lastGain
        assert session.progress.leafCount == session.leafCount
        assert session.progress.totalSSE == session.totalSSE
    assert gains == expect["gains"]
    assert session.leafCount == expect["finalLeaves"]
    assert session.totalSSE == expect["finalSSE"]
    assert checksum(session.renderWorking()) == expect["checksum"]

    result, root, count = adaptiveQuadtreeReconstruct(image, 80, shapeRectangle)
    expect = golden["recursive-rectangle-80"]
    sse, mse = calculateRegionSSE(image, result, 0, 0, image.width, image.height)
    assert count == expect["count"] and sse == expect["sse"]
    assert checksum(result) == expect["checksum"]
    session = AdaptiveSplitSession(image, 80, shapeRectangle)
    while session.stepOnce():
        pass
    assert session.leafCount == expect["finalLeaves"]
    assert session.totalSSE == expect["finalSSE"]

    for shape, key in (
        (shapeSquare, "intelligent-square-50"),
        (shapeRectangle, "intelligent-rectangle-50"),
    ):
        result, root, count = intelligentReconstruct(image, 50, shape)
        expect = golden[key]
        sse, mse = calculateRegionSSE(image, result, 0, 0, image.width, image.height)
        assert count == expect["count"] and sse == expect["sse"]
        assert checksum(result) == expect["checksum"]

    for method, shape, budget, key in (
        ("uniform", shapeSquare, 50, "uniform-square-50"),
        ("uniform", shapeRectangle, 50, "uniform-rectangle-50"),
        ("recursive", shapeSquare, 50, "recursive-square-50"),
        ("recursive", shapeRectangle, 80, "recursive-rectangle-80"),
        ("intelligent", shapeSquare, 50, "intelligent-square-50"),
        ("intelligent", shapeRectangle, 50, "intelligent-rectangle-50"),
    ):
        config = ReconstructionConfig(budget, method, shape, 1, 1)
        built = reconstruct(image, config, snapshots=True)
        expect = golden[key]
        assert built.metrics["count"] == expect["count"]
        assert built.metrics["sse"] == expect["sse"]
        assert checksum(built.image) == expect["checksum"]
        assert checksum(built.snapshots[-1]) == expect["checksum"]
        assert built.primitives

    plain = reconstruct(
        image, ReconstructionConfig(50, "recursive", "square", 1, 1)
    )
    assert plain.snapshots is None
    assert checksum(plain.image) == golden["recursive-square-50"]["checksum"]

    import json
    from session import SplitSession
    config = ReconstructionConfig(50, "uniform", "square", 2, 3, {"edge": 1, "sse": 0})
    restored = ReconstructionConfig.fromDict(json.loads(json.dumps(config.toDict())))
    assert restored.toDict() == config.toDict()
    first = SplitSession(image, 50, shapeSquare)
    second = SplitSession(image, 50, shapeSquare)
    assert first.splitOnce() and second.splitOnce()
    assert first.lastGain == second.lastGain
    assert first.tie == second.tie
    first.cancel()
    assert first.splitOnce() is False
    assert first.leafCount == second.leafCount
    assert [(rank, tie) for rank, tie, node, index in first.heap] == [
        (rank, tie) for rank, tie, node, index in second.heap
    ]
    assert second.splitOnce()
    assert second.leafCount > first.leafCount
    return True

if __name__ == "__main__":
    checkBaseline()
    print("baseline matches")
    from characterization import checkCharacterization
    checkCharacterization()
    print("characterization matches")
