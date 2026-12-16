# =============================================================================
# Renderer
# Primitives become an RGB raster. This does not choose a partition.
# =============================================================================

def fillRegion(image, x0, y0, x1, y1, color):
    pix = image.pix
    for y in range(y0, y1):
        row = pix[y]
        for x in range(x0, x1):
            row[x] = color

def _canvas(image, copySource):
    from image import PixImage
    width = image.width
    height = image.height
    if copySource:
        pix = [
            [image.getPixel(y, x) for x in range(width)]
            for y in range(height)
        ]
    else:
        pix = [[(0, 0, 0) for col in range(width)] for row in range(height)]
    return PixImage(width, height, pix)

def renderFilledRegions(image, coloredRegions, copySource):
    result = _canvas(image, copySource)
    for region, color in coloredRegions:
        fillRegion(result, region.x0, region.y0, region.x1, region.y1, color)
    return result

def renderQuadTreeLeaves(image, root):
    from algorithm import collectLeaves
    result = _canvas(image, copySource=False)
    for leaf in collectLeaves(root):
        region = leaf.region
        fillRegion(
            result, region.x0, region.y0, region.x1, region.y1, leaf.averageColor
        )
    return result

def renderProcessLeaves(image, root):
    return renderQuadTreeLeaves(image, root)

def renderFloodRegions(image, regions):
    result = _canvas(image, copySource=True)
    for region in regions:
        color = region["color"]
        for y, x in region["pixels"]:
            result.pix[y][x] = color
    return result
