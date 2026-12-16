"""Write the README figures from the reconstruction engine.

The images are the synthetic benchmark set. Nothing here is a photograph.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw  # noqa: E402

from benchmarks.datasets import image_at, load_dataset  # noqa: E402
from configuration import ReconstructionConfig  # noqa: E402
from engine import compareUniformAndAdaptive, reconstruct  # noqa: E402

SCALE = 3
BAR = 22

def _scaled(image):
    return image.toPil().resize(
        (image.width * SCALE, image.height * SCALE),
        Image.Resampling.NEAREST,
    )

def _labeled(picture, text):
    canvas = Image.new("RGB", (picture.width, picture.height + BAR), (24, 24, 24))
    canvas.paste(picture, (0, BAR))
    ImageDraw.Draw(canvas).text((6, 4), text, fill=(255, 255, 255))
    return canvas

def _row(panels):
    width = sum(panel.width for panel in panels)
    height = max(panel.height for panel in panels)
    canvas = Image.new("RGB", (width, height), (24, 24, 24))
    x = 0
    for panel in panels:
        canvas.paste(panel, (x, 0))
        x += panel.width
    return canvas

def _caption(result):
    metrics = result.metrics
    return (
        f"shapes {metrics.get('shapes', metrics['count'])}  "
        f"SSIM {metrics['ssim']:.3f}"
    )

def main():
    dataset = {record["image_id"]: record for record in load_dataset()}
    landscape = image_at(dataset["landscape"], 128)
    architecture = image_at(dataset["architecture"], 128)
    assets = ROOT / "assets"
    screenshots = assets / "screenshots"
    comparisons = assets / "comparisons"
    screenshots.mkdir(parents=True, exist_ok=True)
    comparisons.mkdir(parents=True, exist_ok=True)

    progressive = reconstruct(
        landscape,
        ReconstructionConfig(80, "recursive", "rectangle", 1, 1),
        snapshots=True,
    )
    frames = progressive.snapshots
    indexes = sorted(set(
        round(i * (len(frames) - 1) / 9) for i in range(10)
    ))
    gif_frames = []
    for index in indexes:
        gif_frames.append(_row([
            _labeled(_scaled(landscape), "Original"),
            _labeled(_scaled(frames[index]), f"Adaptive step {index + 1}/{len(frames)}"),
        ]))
    gif_frames[0].save(
        assets / "demo.gif",
        save_all=True,
        append_images=gif_frames[1:],
        duration=180,
        loop=0,
        optimize=True,
    )

    uniform, adaptive = compareUniformAndAdaptive(architecture, "rectangle", 50)
    edge = reconstruct(
        architecture,
        ReconstructionConfig(50, "intelligent", "rectangle", 1, 1),
    )
    adaptive_fixed = reconstruct(
        architecture,
        ReconstructionConfig(50, "recursive", "rectangle", 1, 1),
    )
    uniform_fixed = reconstruct(
        architecture,
        ReconstructionConfig(50, "uniform", "rectangle", 1, 1),
    )
    _row([
        _labeled(_scaled(architecture), "Original"),
        _labeled(_scaled(uniform_fixed.image), "Uniform  " + _caption(uniform_fixed)),
        _labeled(_scaled(adaptive_fixed.image), "Adaptive  " + _caption(adaptive_fixed)),
        _labeled(_scaled(edge.image), "Edge-aware  " + _caption(edge)),
    ]).save(screenshots / "architecture_budget_50.png")
    _row([
        _labeled(_scaled(landscape), "Original"),
        _labeled(_scaled(progressive.image), "Adaptive  " + _caption(progressive)),
    ]).save(screenshots / "landscape_before_after.png")
    _row([
        _labeled(_scaled(architecture), "Original"),
        _labeled(_scaled(uniform.image), "Uniform  " + _caption(uniform)),
        _labeled(_scaled(adaptive.image), "Adaptive  " + _caption(adaptive)),
    ]).save(comparisons / "architecture_matched_budget.png")

    notes = {
        "source": "Synthetic architecture and landscape images from benchmarks/datasets.py.",
        "scale": "Each pixel is drawn 3x3 with nearest-neighbor scaling.",
        "progressive": {
            "image": "landscape",
            "size": 128,
            "method": "recursive",
            "shape_family": "rectangle",
            "requested_budget": 80,
            "actual_shapes": progressive.metrics["count"],
            "ssim": progressive.metrics["ssim"],
            "snapshot_count": len(frames),
            "gif_frames": len(gif_frames),
        },
        "budget_50": {
            "uniform_shapes": uniform_fixed.metrics["count"],
            "uniform_positive_shapes": uniform_fixed.metrics.get("shapes", uniform_fixed.metrics["count"]),
            "uniform_ssim": uniform_fixed.metrics["ssim"],
            "adaptive_shapes": adaptive_fixed.metrics["count"],
            "adaptive_ssim": adaptive_fixed.metrics["ssim"],
            "edge_shapes": edge.metrics["count"],
            "edge_ssim": edge.metrics["ssim"],
        },
        "matched": {
            "uniform_positive_shapes": uniform.metrics["shapes"],
            "uniform_ssim": uniform.metrics["ssim"],
            "adaptive_budget": uniform.metrics["shapes"],
            "adaptive_shapes": adaptive.metrics["shapes"],
            "adaptive_ssim": adaptive.metrics["ssim"],
        },
    }
    (assets / "demo_notes.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    print(json.dumps(notes, indent=2))

if __name__ == "__main__":
    main()
