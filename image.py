import math
from typing import Any

from PIL import Image

# =============================================================================
# Shared image and region primitives - assisted by Cursor/Grok
# =============================================================================

class PixImage:
    def __init__(self, width, height, pix):
        self.width = width
        self.height = height
        self.pix = pix

    @staticmethod
    def _flatRgb(pilImage):
        return list[Any](pilImage.get_flattened_data())

    @staticmethod
    def fromPil(pilImage):
        rgbImage = pilImage.convert("RGB")
        width, height = rgbImage.size
        flat = PixImage._flatRgb(rgbImage)
        pix = [
            [flat[row * width + col] for col in range(width)]
            for row in range(height)
        ]
        return PixImage(width, height, pix)

    def getPixel(self, row, col):
        return self.pix[row][col]

    def luminance(self, row, col):
        r, g, b = self.getPixel(row, col)
        return int(round(0.299 * r + 0.587 * g + 0.114 * b))

    def toPil(self):
        image = Image.new("RGB", (self.width, self.height))
        pixels = image.load()
        for row in range(self.height):
            for col in range(self.width):
                pixels[col, row] = self.pix[row][col]
        return image

def rgbToGreyscale(image):
    greyPix = []
    for row in range(image.height):
        greyRow = []
        for col in range(image.width):
            r, g, b = image.getPixel(row, col)
            y = int(round(0.299 * r + 0.587 * g + 0.114 * b))
            y = max(0, min(255, y))
            greyRow.append((y, y, y))
        greyPix.append(greyRow)
    return PixImage(image.width, image.height, greyPix)

sobelVertical = (
    (-1, 0, 1),
    (-2, 0, 2),
    (-1, 0, 1),
)
sobelHorizontal = (
    (-1, -2, -1),
    (0, 0, 0),
    (1, 2, 1),
)

def applyConvolution(image, kernel):
    height = image.height
    width = image.width
    kernelRows = len(kernel)
    kernelCols = len(kernel[0])
    rowRadius = kernelRows // 2
    colRadius = kernelCols // 2

    response = [[0 for col in range(width)] for row in range(height)]
    for row in range(rowRadius, height - rowRadius):
        for col in range(colRadius, width - colRadius):
            total = 0
            for kernelRow in range(kernelRows):
                sampleRow = row + kernelRow - rowRadius
                greyRow = image.pix[sampleRow]
                weights = kernel[kernelRow]
                for kernelCol in range(kernelCols):
                    sampleCol = col + kernelCol - colRadius
                    grey = greyRow[sampleCol][0]
                    total += grey * weights[kernelCol]
            response[row][col] = total
    return response

def sobelEdgeStrength(image):
    grey = rgbToGreyscale(image)
    vertical = applyConvolution(grey, sobelVertical)
    horizontal = applyConvolution(grey, sobelHorizontal)

    strength = []
    for row in range(grey.height):
        verticalRow = vertical[row]
        horizontalRow = horizontal[row]
        strength.append([
            math.sqrt(verticalRow[col] ** 2 + horizontalRow[col] ** 2)
            for col in range(grey.width)
        ])
    return strength

def regionAverageAndSSE(pix, x0, y0, x1, y1):
    totalR = totalG = totalB = 0
    sumR2 = sumG2 = sumB2 = 0
    count = 0
    for y in range(y0, y1):
        row = pix[y]
        for x in range(x0, x1):
            r, g, b = row[x]
            totalR += r
            totalG += g
            totalB += b
            sumR2 += r * r
            sumG2 += g * g
            sumB2 += b * b
            count += 1

    if count == 0:
        return (0, 0, 0), 0

    avgR = totalR // count
    avgG = totalG // count
    avgB = totalB // count
    sse = (
        sumR2 - 2 * avgR * totalR + count * avgR * avgR
        + sumG2 - 2 * avgG * totalG + count * avgG * avgG
        + sumB2 - 2 * avgB * totalB + count * avgB * avgB
    )
    return (avgR, avgG, avgB), sse

def averageColor(image, x0, y0, x1, y1):
    color, sse = regionAverageAndSSE(image.pix, x0, y0, x1, y1)
    return color

def fillRegion(image, x0, y0, x1, y1, color):
    pix = image.pix
    for y in range(y0, y1):
        row = pix[y]
        for x in range(x0, x1):
            row[x] = color

class Region:
    def __init__(self, x0, y0, x1, y1):
        self.x0 = x0
        self.y0 = y0
        self.x1 = x1
        self.y1 = y1

    def width(self):
        return self.x1 - self.x0

    def height(self):
        return self.y1 - self.y0

    def containsPixel(self, x, y):
        return self.x0 <= x < self.x1 and self.y0 <= y < self.y1

entropyBins = 16

def calculateEntropy(image, region):
    counts = [0] * entropyBins
    total = 0
    for y in range(region.y0, region.y1):
        for x in range(region.x0, region.x1):
            grey = image.luminance(y, x)
            if grey < 0:
                grey = 0
            elif grey > 255:
                grey = 255
            counts[grey * entropyBins // 256] += 1
            total += 1

    if total == 0:
        return 0.0

    entropy = 0.0
    for count in counts:
        if count == 0:
            continue
        probability = count / total
        entropy -= probability * math.log2(probability)
    return entropy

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
