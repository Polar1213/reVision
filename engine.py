from algorithm import (
    averageColor,
    checkedRegion,
    collectLeaves,
    gridRegions,
)
from configuration import ReconstructionConfig
from metrics import compareImages, measureRun, shapeEfficiency

# =============================================================================
# Reconstruction engine
# Validate the inputs, then run one method to primitives, a raster, and metrics.
# =============================================================================

class Reconstruction:
    def __init__(self, primitives, image, metrics, snapshots):
        self.primitives = primitives
        self.image = image
        self.metrics = metrics
        self.snapshots = snapshots

def _requireInteger(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value

def _requireUint8(value, name):
    value = _requireInteger(value, name)
    if value < 0 or value > 255:
        raise ValueError(f"{name} must be from 0 to 255")
    return value

def validateImage(image):
    width = _requireInteger(image.width, "width")
    height = _requireInteger(image.height, "height")
    if width < 1 or height < 1:
        raise ValueError("image must contain at least one pixel")
    pix = image.pix
    if len(pix) != height:
        raise ValueError("image height does not match its pixels")
    for row in pix:
        if len(row) != width:
            raise ValueError("image width does not match its pixels")
        for pixel in row:
            if not isinstance(pixel, (tuple, list)) or len(pixel) != 3:
                raise ValueError("pixel must be RGB uint8")
            _requireUint8(pixel[0], "red")
            _requireUint8(pixel[1], "green")
            _requireUint8(pixel[2], "blue")
    checkedRegion(width, height, 0, 0, width, height)
    return image

def validateReconstruction(image, config):
    if not isinstance(config, ReconstructionConfig):
        raise ValueError("config must be a reconstruction configuration")
    return validateImage(image)

def _actualPrimitiveCount(primitives):
    if not primitives:
        raise ValueError("primitive count must be positive")
    if "x0" in primitives[0]:
        count = positiveShapeCount(primitives)
        if count < 1:
            raise ValueError("primitive count must be positive")
        return count
    return len(primitives)

def _withCount(metrics, count, image, primitives):
    reported = dict(metrics)
    reported["count"] = count
    reported["shapeEfficiency"] = shapeEfficiency(
        image.height, image.width, _actualPrimitiveCount(primitives)
    )
    return reported

def _uniform(image, budget, shape, snapshots):
    from renderer import renderFilledRegions
    from uniform import UniformGridSession
    cols, rows, regions = gridRegions(budget, shape, image.width, image.height)
    colored = []
    primitives = []
    for region in regions:
        color = averageColor(image, region.x0, region.y0, region.x1, region.y1)
        colored.append((region, color))
        primitives.append({
            "x0": region.x0,
            "y0": region.y0,
            "x1": region.x1,
            "y1": region.y1,
            "color": color,
        })
    result = renderFilledRegions(image, colored, copySource=True)
    frames = None
    if snapshots:
        session = UniformGridSession(image, budget, shape)
        frames = [session.renderWorking()]
        while session.stepOnce():
            frames.append(session.renderWorking())
    metrics = _withCount(compareImages(image, result), len(primitives), image, primitives)
    metrics["cols"] = cols
    metrics["rows"] = rows
    return Reconstruction(primitives, result, metrics, frames)

def positiveShapeCount(primitives):
    count = 0
    for primitive in primitives:
        if primitive["x1"] > primitive["x0"] and primitive["y1"] > primitive["y0"]:
            count += 1
    return count

def _recursive(image, budget, shape, snapshots, minWidth=1, minHeight=1,
               edgeLambda=0, entropyAlpha=0):
    from renderer import renderQuadTreeLeaves
    from session import SplitSession
    session = SplitSession(
        image, budget, shape, minWidth, minHeight, edgeLambda, entropyAlpha
    )
    frames = None
    if snapshots:
        frames = [renderQuadTreeLeaves(image, session.root)]
        while session.splitOnce():
            frames.append(renderQuadTreeLeaves(image, session.root))
    else:
        while session.splitOnce():
            pass
    result = renderQuadTreeLeaves(image, session.root)
    primitives = []
    for leaf in collectLeaves(session.root):
        region = leaf.region
        primitives.append({
            "x0": region.x0,
            "y0": region.y0,
            "x1": region.x1,
            "y1": region.y1,
            "color": leaf.averageColor,
            "sse": leaf.sse,
        })
    metrics = _withCount(
        compareImages(image, result), session.leafCount, image, primitives
    )
    return Reconstruction(primitives, result, metrics, frames)

def _intelligent(image, budget, shape, snapshots):
    from intelligent import buildFloodFill
    built = buildFloodFill(image, budget=budget, shapeType=shape)
    result = built["image"]
    primitives = built["regions"]
    frames = [result] if snapshots else None
    metrics = _withCount(compareImages(image, result), len(primitives), image, primitives)
    return Reconstruction(primitives, result, metrics, frames)

def _runMethod(image, config, snapshots):
    from constants import engineIntelligent, engineRecursive, engineUniform
    budget = config.shapeBudget
    shape = config.shapeFamily
    if config.method == engineUniform:
        return _uniform(image, budget, shape, snapshots)
    if config.method == engineRecursive:
        return _recursive(
            image, budget, shape, snapshots,
            config.minRegionWidth, config.minRegionHeight,
            config.edgeLambda, config.entropyAlpha,
        )
    if config.method == engineIntelligent:
        return _intelligent(image, budget, shape, snapshots)
    raise ValueError(
        f"method must be one of: {engineUniform}, {engineRecursive}, {engineIntelligent}"
    )

def reconstruct(image, config, snapshots=False):
    validateReconstruction(image, config)
    result, usage = measureRun(lambda: _runMethod(image, config, snapshots))
    result.metrics.update(usage)
    return result

def compareUniformAndAdaptive(image, shape, budget, minWidth=1, minHeight=1):
    uniform = _uniform(image, budget, shape, snapshots=False)
    shapes = positiveShapeCount(uniform.primitives)
    adaptive = _recursive(
        image, max(1, shapes), shape, snapshots=False, minWidth=minWidth, minHeight=minHeight
    )
    uniform.metrics["shapes"] = shapes
    adaptive.metrics["shapes"] = positiveShapeCount(adaptive.primitives)
    return uniform, adaptive

def hybridRun(image, budget, shape, edgeLambda=0, entropyAlpha=0):
    from renderer import renderQuadTreeLeaves
    from session import SplitSession
    session = SplitSession(
        image, budget, shape, edgeLambda=edgeLambda, entropyAlpha=entropyAlpha
    )
    while session.splitOnce():
        pass
    rendered = renderQuadTreeLeaves(image, session.root)
    metrics = compareImages(image, rendered)
    return {
        "count": session.leafCount,
        "ordinarySSE": metrics["sse"],
        "accountedSSE": session.totalSSE,
        "edgeLambda": edgeLambda,
        "entropyAlpha": entropyAlpha,
    }

def selectHybridParameters(images, budget, shape, grid=(0, 0.5, 1, 2)):
    rows = []
    best = None
    for edgeLambda in grid:
        for entropyAlpha in grid:
            ordinary = 0.0
            for image in images:
                result = hybridRun(image, budget, shape, edgeLambda, entropyAlpha)
                ordinary += result["ordinarySSE"]
                rows.append(result)
            meanSSE = ordinary / len(images)
            choice = (meanSSE, edgeLambda, entropyAlpha)
            if best is None or choice < best[0]:
                best = (choice, edgeLambda, entropyAlpha)
    return {
        "edgeLambda": best[1],
        "entropyAlpha": best[2],
        "meanOrdinarySSE": best[0][0],
        "rows": rows,
    }
