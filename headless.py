from configuration import ReconstructionConfig
from image import PixImage
from engine import reconstruct

def sampleImage():
    pix = []
    for y in range(6):
        row = []
        for x in range(8):
            row.append(((x * 30) % 256, (y * 40) % 256, (x * 7 + y * 11) % 256))
        pix.append(row)
    return PixImage(8, 6, pix)

def main():
    image = sampleImage()
    config = ReconstructionConfig(50, "recursive", "square", 1, 1)
    result = reconstruct(image, config, snapshots=True)
    print(
        "leaves", result.metrics["count"],
        "sse", result.metrics["sse"],
        "accuracy", round(result.metrics["accuracy"], 4),
        "snapshots", len(result.snapshots),
        "primitives", len(result.primitives),
    )

if __name__ == "__main__":
    main()
