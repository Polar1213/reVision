# =============================================================================
# Image metrics
# Compare an original image with the rendered reconstruction.
# =============================================================================

def calculateRegionSSE(imageA, imageB, x0, y0, x1, y1):
    sse = 0
    count = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            r1, g1, b1 = imageA.getPixel(y, x)
            r2, g2, b2 = imageB.getPixel(y, x)
            sse += (r1 - r2) ** 2 + (g1 - g2) ** 2 + (b1 - b2) ** 2
            count += 1

    if count == 0:
        return 0, 0.0

    mse = sse / (3 * count)
    return sse, mse

mseMax = 255 ** 2

def accuracyFromMSE(mse):
    accuracy = 100.0 * (1.0 - (mse / mseMax))
    return max(0.0, min(100.0, accuracy))

def compareImages(original, rendered):
    sse, mse = calculateRegionSSE(
        original, rendered, 0, 0, original.width, original.height
    )
    return {
        "sse": sse,
        "mse": mse,
        "accuracy": accuracyFromMSE(mse),
    }
