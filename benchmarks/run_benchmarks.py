"""Run the headless benchmark and write tables under benchmarks/results.

File writes and the rendered-image metrics sit outside the reconstruction timer.
total_ms adds those metric milliseconds back in. It does not include CSV writes.
"""

import csv
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithm import (  # noqa: E402
    averageColor,
    collectLeaves,
    ensureImportance,
    ensureSummedArea,
    gridRegions,
    regionStats,
    summedArea,
)
from benchmarks.configurations import canonicalSize, make_config, settings  # noqa: E402
from benchmarks.datasets import image_at, load_dataset  # noqa: E402
from benchmarks.generate_plots import write_figures  # noqa: E402
from benchmarks.profiling import (  # noqa: E402
    format_float,
    iqr,
    median,
    time_call,
    value_range,
)
from engine import _actualPrimitiveCount  # noqa: E402
from intelligent import buildFloodFill, edgeStrengthForIntelligent  # noqa: E402
from metrics import evaluate  # noqa: E402
from renderer import renderFilledRegions, renderFloodRegions, renderQuadTreeLeaves  # noqa: E402
from session import SplitSession  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
RUN_FIELDS = [
    "image_id", "split", "width", "height", "algorithm", "shape_family",
    "requested_budget", "actual_shapes", "seed", "repeat",
    "preprocess_ms", "reconstruct_ms", "render_ms", "total_ms",
    "mse", "psnr", "ssim", "peak_memory_mb", "commit", "config_id",
]

def clear_caches(image):
    image.summedArea = None
    image.importance = None

def uniform_partition(image, budget, shape_family):
    _cols, _rows, regions = gridRegions(budget, shape_family, image.width, image.height)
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
    return {"primitives": primitives, "colored": colored}

def adaptive_partition(image, budget, shape_family, edge_lambda, entropy_alpha):
    session = SplitSession(
        image, budget, shape_family, 1, 1, edge_lambda, entropy_alpha
    )
    while session.splitOnce():
        pass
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
    return {"primitives": primitives, "root": session.root}

def flood_partition(image, budget, shape_family, strength):
    built = buildFloodFill(
        image,
        edgeStrength=strength,
        budget=budget,
        shapeType=shape_family,
        render=False,
    )
    return {"primitives": built["regions"], "regions": built["regions"]}

def render_partition(image, method, partition):
    if method == "uniform":
        return renderFilledRegions(image, partition["colored"], copySource=True)
    if method in ("adaptive", "hybrid"):
        return renderQuadTreeLeaves(image, partition["root"])
    return renderFloodRegions(image, partition["regions"])

def timed_reconstruct(image, method, budget, shape_family, edge_lambda, entropy_alpha):
    clear_caches(image)
    extra = {}

    def preprocess():
        ensureSummedArea(image)
        if method == "edge-aware":
            extra["strength"] = edgeStrengthForIntelligent(image)
        elif edge_lambda != 0 or entropy_alpha != 0:
            ensureImportance(image, edge_lambda)

    _pre, preprocess_ms, preprocess_peak = time_call(preprocess)

    def reconstruct():
        if method == "uniform":
            return uniform_partition(image, budget, shape_family)
        if method in ("adaptive", "hybrid"):
            return adaptive_partition(
                image, budget, shape_family, edge_lambda, entropy_alpha
            )
        if method == "edge-aware":
            return flood_partition(image, budget, shape_family, extra["strength"])
        raise ValueError(f"unknown method {method}")

    partition, reconstruct_ms, reconstruct_peak = time_call(reconstruct)
    rendered, render_ms, render_peak = time_call(
        lambda: render_partition(image, method, partition)
    )
    metrics, metric_ms, _metric_peak = time_call(lambda: evaluate(image, rendered))
    return {
        "actual_shapes": _actualPrimitiveCount(partition["primitives"]),
        "preprocess_ms": preprocess_ms,
        "reconstruct_ms": reconstruct_ms,
        "render_ms": render_ms,
        "total_ms": preprocess_ms + reconstruct_ms + render_ms + metric_ms,
        "mse": metrics["mse"],
        "psnr": metrics["psnr"],
        "ssim": metrics["ssim"],
        "peak_memory_mb": max(preprocess_peak, reconstruct_peak, render_peak) / (1024 * 1024),
    }

def weights_for(method, config):
    if method == "hybrid":
        return config["hybrid_lambda"], config["hybrid_alpha"]
    return 0.0, 0.0

def brute_stats(pix, x0, y0, x1, y1):
    totals = [0.0, 0.0, 0.0]
    squares = [0.0, 0.0, 0.0]
    for y in range(y0, y1):
        row = pix[y]
        for x in range(x0, x1):
            pixel = row[x]
            for channel in range(3):
                value = float(pixel[channel])
                totals[channel] += value
                squares[channel] += value * value
    count = (x1 - x0) * (y1 - y0)
    mean = tuple(total / count for total in totals)
    sse = 0.0
    for channel in range(3):
        residual = squares[channel] - (totals[channel] ** 2) / count
        if residual < 0.0:
            residual = 0.0
        sse += residual
    return mean, sse

def sample_rectangles(width, height, seed, count=200):
    chooser = random.Random(seed)
    found = [(0, 0, width, height)]
    mid_x = max(1, width // 2)
    mid_y = max(1, height // 2)
    found.append((0, 0, mid_x, mid_y))
    found.append((mid_x, mid_y, width, height))
    for _index in range(count):
        x0 = chooser.randrange(width)
        x1 = chooser.randrange(x0 + 1, width + 1)
        y0 = chooser.randrange(height)
        y1 = chooser.randrange(y0 + 1, height + 1)
        found.append((x0, y0, x1, y1))
    return found

def compare_statistics(image, rectangles, repeats=3):
    tables, preprocess_ms, _peak = time_call(lambda: summedArea(image.pix))
    sums, squares = tables

    def scan():
        for x0, y0, x1, y1 in rectangles:
            brute_stats(image.pix, x0, y0, x1, y1)

    def integral():
        for x0, y0, x1, y1 in rectangles:
            regionStats(sums, squares, x0, y0, x1, y1)

    scan_times = []
    integral_times = []
    for _repeat in range(repeats):
        _scan, scan_ms, _scan_peak = time_call(scan)
        _integral, integral_ms, _integral_peak = time_call(integral)
        scan_times.append(scan_ms)
        integral_times.append(integral_ms)
    scan_ms = median(scan_times)
    integral_ms = median(integral_times)
    worst_mean = 0.0
    worst_sse = 0.0
    for x0, y0, x1, y1 in rectangles:
        mean, sse = brute_stats(image.pix, x0, y0, x1, y1)
        _count, integral_mean, integral_sse = regionStats(sums, squares, x0, y0, x1, y1)
        for channel in range(3):
            worst_mean = max(worst_mean, abs(mean[channel] - integral_mean[channel]))
        worst_sse = max(worst_sse, abs(sse - integral_sse))
    speedup = scan_ms / integral_ms if integral_ms > 0.0 else float("inf")
    return {
        "rectangles": len(rectangles),
        "max_abs_mean": worst_mean,
        "max_abs_sse": worst_sse,
        "preprocess_ms": preprocess_ms,
        "scan_query_ms": scan_ms,
        "integral_query_ms": integral_ms,
        "speedup": speedup,
        "percent_reduction": 100.0 * (scan_ms - integral_ms) / scan_ms if scan_ms > 0.0 else 0.0,
    }

def commit_hash():
    commands = [["git", "rev-parse", "HEAD"]]
    windows_git = Path(r"C:\Program Files\Git\cmd\git.exe")
    if windows_git.exists():
        commands.insert(0, [str(windows_git), "rev-parse", "HEAD"])
    for command in commands:
        try:
            return subprocess.check_output(
                command, cwd=ROOT, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            continue
    return ""

def package_versions():
    import numpy
    from PIL import Image as pil_image
    import matplotlib
    import skimage
    return {
        "numpy": numpy.__version__,
        "pillow": pil_image.__version__,
        "scikit-image": skimage.__version__,
        "matplotlib": matplotlib.__version__,
    }

def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: format_float(row[key]) if isinstance(row.get(key), float) else row.get(key, "")
                for key in fieldnames
            })

def aggregate(rows, fields):
    groups = {}
    for row in rows:
        key = (
            row["image_id"], row["split"], row["width"], row["height"],
            row["algorithm"], row["shape_family"], row["requested_budget"],
            row["seed"], row["config_id"],
        )
        groups.setdefault(key, []).append(row)
    summary = []
    for key, group in groups.items():
        record = {
            "image_id": key[0],
            "split": key[1],
            "width": key[2],
            "height": key[3],
            "algorithm": key[4],
            "shape_family": key[5],
            "requested_budget": key[6],
            "seed": key[7],
            "config_id": key[8],
            "repeats": len(group),
            "actual_shapes": median([row["actual_shapes"] for row in group]),
        }
        for name in fields:
            values = [row[name] for row in group if row[name] is not None]
            record[name] = median(values) if values else None
            record[f"{name}_iqr"] = iqr(values) if values else None
            record[f"{name}_range"] = value_range(values) if values else None
        summary.append(record)
    return summary

def run_matrix(dataset, config, commit):
    shape_family = config["shape_family"]
    rows = []
    planned = (
        len(dataset) * len(config["resolutions"]) * len(config["methods"])
        * len(config["budgets"]) * (config["repetitions"] + config["warmup"])
    )
    done = 0
    for record in dataset:
        for resolution in config["resolutions"]:
            for method in config["methods"]:
                edge_lambda, entropy_alpha = weights_for(method, config)
                make_config(method, config["budgets"][0], shape_family, edge_lambda, entropy_alpha)
                for budget in config["budgets"]:
                    make_config(method, budget, shape_family, edge_lambda, entropy_alpha)
                    for _warm in range(config["warmup"]):
                        timed_reconstruct(
                            image_at(record, resolution),
                            method, budget, shape_family, edge_lambda, entropy_alpha,
                        )
                        done += 1
                        print(f"{done}/{planned} warmup {record['image_id']} {resolution} {method} {budget}", flush=True)
                    for repeat in range(config["repetitions"]):
                        measured = timed_reconstruct(
                            image_at(record, resolution),
                            method, budget, shape_family, edge_lambda, entropy_alpha,
                        )
                        measured.update({
                            "image_id": record["image_id"],
                            "split": record["split"],
                            "width": resolution,
                            "height": resolution,
                            "algorithm": method,
                            "shape_family": shape_family,
                            "requested_budget": budget,
                            "seed": config["seed"],
                            "repeat": repeat,
                            "commit": commit,
                            "config_id": config["config_id"],
                        })
                        rows.append(measured)
                        done += 1
                        print(
                            f"{done}/{planned} {record['image_id']} {resolution} {method} {budget} repeat {repeat}",
                            flush=True,
                        )
    return rows

def run_correctness(dataset, config):
    source = next(record for record in dataset if record["image_id"] == "architecture")
    rows = []
    for resolution in config["resolutions"]:
        image = image_at(source, resolution)
        rectangles = sample_rectangles(resolution, resolution, config["seed"])
        measured = compare_statistics(image, rectangles)
        measured.update({
            "image_id": source["image_id"],
            "width": resolution,
            "height": resolution,
        })
        rows.append(measured)
        print(
            f"correctness {resolution} max mean {measured['max_abs_mean']:.3g} "
            f"max sse {measured['max_abs_sse']:.3g} speedup {measured['speedup']:.3g}",
            flush=True,
        )
    return rows

def run_ablation(dataset, config, commit):
    grid = config["ablation_grid"]
    resolution = config["ablation_resolution"]
    budget = config["ablation_budget"]
    shape_family = config["shape_family"]
    rows = []
    for record in dataset:
        if record["split"] != "development" and record["split"] != "test":
            continue
        variants = [(edge, entropy) for edge in grid for entropy in grid]
        if record["split"] == "test":
            continue
        for edge_lambda, entropy_alpha in variants:
            for _warm in range(config["warmup"]):
                timed_reconstruct(
                    image_at(record, resolution), "hybrid", budget, shape_family,
                    edge_lambda, entropy_alpha,
                )
            for repeat in range(config["repetitions"]):
                measured = timed_reconstruct(
                    image_at(record, resolution), "hybrid", budget, shape_family,
                    edge_lambda, entropy_alpha,
                )
                measured.update({
                    "image_id": record["image_id"],
                    "split": record["split"],
                    "width": resolution,
                    "height": resolution,
                    "edge_lambda": edge_lambda,
                    "entropy_alpha": entropy_alpha,
                    "requested_budget": budget,
                    "seed": config["seed"],
                    "repeat": repeat,
                    "commit": commit,
                })
                rows.append(measured)
                print(
                    f"ablation {record['image_id']} lambda {edge_lambda} alpha {entropy_alpha} repeat {repeat}",
                    flush=True,
                )
    return rows

def choose_variant(rows):
    # Rank the median per-image SSIM difference from the unweighted run.
    # The median of the raw scores can follow whichever image sits in the middle.
    grouped = {}
    for row in rows:
        key = (row["edge_lambda"], row["entropy_alpha"], row["image_id"])
        grouped.setdefault(key, []).append(row)
    per_image = {}
    for (edge_lambda, entropy_alpha, image_id), group in grouped.items():
        per_image[(edge_lambda, entropy_alpha, image_id)] = {
            "ssim": median([row["ssim"] for row in group]),
            "total_ms": median([row["total_ms"] for row in group]),
        }
    images = sorted({key[2] for key in per_image})
    variants = sorted({(key[0], key[1]) for key in per_image})
    ranking = []
    for edge_lambda, entropy_alpha in variants:
        gaps = []
        times = []
        for image_id in images:
            stats = per_image[(edge_lambda, entropy_alpha, image_id)]
            base = per_image[(0.0, 0.0, image_id)]
            gaps.append(stats["ssim"] - base["ssim"])
            times.append(stats["total_ms"])
        ranking.append((-median(gaps), median(times), edge_lambda, entropy_alpha))
    ranking.sort()
    _gap_key, _time_key, edge_lambda, entropy_alpha = ranking[0]
    return edge_lambda, entropy_alpha

def ablation_table(dev_rows, heldout_rows, chosen):
    baseline_key = (0.0, 0.0)
    def per_image(rows):
        grouped = {}
        for row in rows:
            key = (row["image_id"], row["edge_lambda"], row["entropy_alpha"])
            grouped.setdefault(key, []).append(row)
        summary = {}
        for key, group in grouped.items():
            summary[key] = {
                "ssim": median([row["ssim"] for row in group]),
                "total_ms": median([row["total_ms"] for row in group]),
                "split": group[0]["split"],
                "width": group[0]["width"],
                "height": group[0]["height"],
                "requested_budget": group[0]["requested_budget"],
            }
        return summary

    dev = per_image(dev_rows)
    held = per_image(heldout_rows)
    table = []
    for source in (dev, held):
        images = sorted({key[0] for key in source})
        for image_id in images:
            base = source[(image_id, baseline_key[0], baseline_key[1])]
            variants = sorted({(key[1], key[2]) for key in source if key[0] == image_id})
            for edge_lambda, entropy_alpha in variants:
                stats = source[(image_id, edge_lambda, entropy_alpha)]
                table.append({
                    "image_id": image_id,
                    "split": stats["split"],
                    "width": stats["width"],
                    "height": stats["height"],
                    "requested_budget": stats["requested_budget"],
                    "variant": f"lambda={edge_lambda},alpha={entropy_alpha}",
                    "edge_lambda": edge_lambda,
                    "entropy_alpha": entropy_alpha,
                    "ssim": stats["ssim"],
                    "ssim_minus_baseline": stats["ssim"] - base["ssim"],
                    "total_ms": stats["total_ms"],
                    "total_ms_minus_baseline": stats["total_ms"] - base["total_ms"],
                    "selected": int((edge_lambda, entropy_alpha) == chosen),
                    "note": "",
                })
    table.append({
        "image_id": "",
        "split": "",
        "width": "",
        "height": "",
        "requested_budget": "",
        "variant": "shape-normalization",
        "edge_lambda": "",
        "entropy_alpha": "",
        "ssim": "",
        "ssim_minus_baseline": "",
        "total_ms": "",
        "total_ms_minus_baseline": "",
        "selected": 0,
        "note": "Not applicable. Square and rectangle splits are not mixed, so gain is not rescaled across families.",
    })
    return table

def run_heldout(dataset, config, chosen):
    rows = []
    resolution = config["ablation_resolution"]
    budget = config["ablation_budget"]
    shape_family = config["shape_family"]
    variants = [(0.0, 0.0), chosen]
    seen = set()
    unique = []
    for variant in variants:
        if variant not in seen:
            seen.add(variant)
            unique.append(variant)
    for record in dataset:
        if record["split"] != "test":
            continue
        for edge_lambda, entropy_alpha in unique:
            for _warm in range(config["warmup"]):
                timed_reconstruct(
                    image_at(record, resolution), "hybrid", budget, shape_family,
                    edge_lambda, entropy_alpha,
                )
            for repeat in range(config["repetitions"]):
                measured = timed_reconstruct(
                    image_at(record, resolution), "hybrid", budget, shape_family,
                    edge_lambda, entropy_alpha,
                )
                measured.update({
                    "image_id": record["image_id"],
                    "split": record["split"],
                    "width": resolution,
                    "height": resolution,
                    "edge_lambda": edge_lambda,
                    "entropy_alpha": entropy_alpha,
                    "requested_budget": budget,
                    "repeat": repeat,
                })
                rows.append(measured)
                print(
                    f"held-out {record['image_id']} lambda {edge_lambda} alpha {entropy_alpha} repeat {repeat}",
                    flush=True,
                )
    return rows

def save_examples(dataset, config, quality_rows, figures):
    resolution = max(config["resolutions"])
    budget = min(config["budgets"])
    shape_family = config["shape_family"]
    by_id = {record["image_id"]: record for record in dataset}

    def matched(algorithm, split):
        found = []
        for row in quality_rows:
            if (
                row["algorithm"] == algorithm
                and row["width"] == resolution
                and row["requested_budget"] == budget
                and row["split"] == split
                and row["ssim"] is not None
            ):
                found.append(row)
        return found

    adaptive = matched("adaptive", "development")
    if not adaptive:
        return
    ordered = sorted(adaptive, key=lambda row: row["ssim"])
    picks = [("low_ssim", ordered[0]), ("high_ssim", ordered[-1])]
    hybrid = {
        row["image_id"]: row for row in matched("hybrid", "development")
    }
    worst = None
    for row in adaptive:
        other = hybrid.get(row["image_id"])
        if other is None:
            continue
        gap = other["ssim"] - row["ssim"]
        if worst is None or gap < worst[0]:
            worst = (gap, row)
    captions = {
        "rule": (
            "Low and high SSIM are the development images at the smallest budget "
            "and largest resolution in this config, ranked by adaptive SSIM. "
            "The hybrid gap image is the development image where hybrid SSIM "
            "minus adaptive SSIM is smallest. The rule is fixed; the images are not hand-picked."
        ),
        "resolution": resolution,
        "budget": budget,
    }
    figures.mkdir(parents=True, exist_ok=True)
    for label, row in picks:
        record = by_id[row["image_id"]]
        image = image_at(record, resolution)
        rendered = render_saved(image, "adaptive", budget, shape_family, 0.0, 0.0)
        rendered.toPil().save(figures / f"example_{label}.png")
        captions[label] = {
            "image_id": row["image_id"],
            "algorithm": "adaptive",
            "ssim": row["ssim"],
            "actual_shapes": row["actual_shapes"],
        }
    if worst is not None:
        gap, row = worst
        record = by_id[row["image_id"]]
        image = image_at(record, resolution)
        edge_lambda = config["hybrid_lambda"]
        entropy_alpha = config["hybrid_alpha"]
        rendered = render_saved(image, "hybrid", budget, shape_family, edge_lambda, entropy_alpha)
        rendered.toPil().save(figures / "example_hybrid_gap.png")
        captions["hybrid_gap"] = {
            "image_id": row["image_id"],
            "ssim_minus_adaptive": gap,
            "adaptive_ssim": row["ssim"],
            "hybrid_ssim": hybrid[row["image_id"]]["ssim"],
        }
    (figures / "examples.json").write_text(json.dumps(captions, indent=2), encoding="utf-8")

def render_saved(image, method, budget, shape_family, edge_lambda, entropy_alpha):
    clear_caches(image)
    ensureSummedArea(image)
    if method == "edge-aware":
        strength = edgeStrengthForIntelligent(image)
        partition = flood_partition(image, budget, shape_family, strength)
    elif edge_lambda != 0 or entropy_alpha != 0:
        ensureImportance(image, edge_lambda)
        partition = adaptive_partition(image, budget, shape_family, edge_lambda, entropy_alpha)
    elif method == "uniform":
        partition = uniform_partition(image, budget, shape_family)
    else:
        partition = adaptive_partition(image, budget, shape_family, 0.0, 0.0)
    return render_partition(image, method, partition)

def manifest_payload(dataset):
    return [
        {
            "image_id": record["image_id"],
            "category": record["category"],
            "split": record["split"],
            "seed": record["seed"],
            "sha256": record["sha256"],
            "width": record["image"].width,
            "height": record["image"].height,
            "license": record["license"],
            "source": record["source"],
        }
        for record in dataset
    ]

def environment_payload(config, commit):
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": package_versions(),
        "commit": commit,
        "seed": config["seed"],
        "config_id": config["config_id"],
        "shape_family": config["shape_family"],
        "repetitions": config["repetitions"],
        "warmup": config["warmup"],
        "resolutions": config["resolutions"],
        "budgets": config["budgets"],
        "canonical_size": canonicalSize,
        "resize": "Lanczos resample of the full canonical image; no crop",
        "timing": "perf_counter milliseconds",
        "memory": "tracemalloc peak bytes / 1048576 during preprocess, reconstruct, or render; not process RSS",
        "total_ms": "preprocess + reconstruct + render + rendered-metric evaluation; CSV writes excluded",
        "aggregation": "Repeats are collapsed with the median inside each image. Tables then summarize across images. Budgets are not treated as extra images.",
    }

def main(config_name="default"):
    config = settings(config_name)
    dataset = load_dataset(canonicalSize)
    commit = commit_hash()
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "manifest.json").write_text(
        json.dumps(manifest_payload(dataset), indent=2), encoding="utf-8"
    )
    (RESULTS / "environment.json").write_text(
        json.dumps(environment_payload(config, commit), indent=2), encoding="utf-8"
    )
    correctness = run_correctness(dataset, config)
    write_csv(
        RESULTS / "correctness.csv",
        [
            "image_id", "width", "height", "rectangles", "max_abs_mean", "max_abs_sse",
            "preprocess_ms", "scan_query_ms", "integral_query_ms", "speedup", "percent_reduction",
        ],
        correctness,
    )
    runs = run_matrix(dataset, config, commit)
    write_csv(RESULTS / "runs.csv", RUN_FIELDS, runs)
    quality = aggregate(runs, ["mse", "psnr", "ssim"])
    runtime = aggregate(runs, ["preprocess_ms", "reconstruct_ms", "render_ms", "total_ms", "peak_memory_mb"])
    write_csv(
        RESULTS / "quality.csv",
        [
            "image_id", "split", "width", "height", "algorithm", "shape_family",
            "requested_budget", "actual_shapes", "seed", "config_id", "repeats",
            "mse", "mse_iqr", "psnr", "psnr_iqr", "ssim", "ssim_iqr",
        ],
        quality,
    )
    write_csv(
        RESULTS / "runtime.csv",
        [
            "image_id", "split", "width", "height", "algorithm", "shape_family",
            "requested_budget", "seed", "config_id", "repeats",
            "preprocess_ms", "preprocess_ms_iqr", "preprocess_ms_range",
            "reconstruct_ms", "reconstruct_ms_iqr", "reconstruct_ms_range",
            "render_ms", "render_ms_iqr", "render_ms_range",
            "total_ms", "total_ms_iqr", "total_ms_range",
            "peak_memory_mb", "peak_memory_mb_iqr",
        ],
        runtime,
    )
    dev_ablation = run_ablation(dataset, config, commit)
    chosen = choose_variant(dev_ablation)
    heldout = run_heldout(dataset, config, chosen)
    table = ablation_table(dev_ablation, heldout, chosen)
    write_csv(
        RESULTS / "ablation.csv",
        [
            "image_id", "split", "width", "height", "requested_budget", "variant",
            "edge_lambda", "entropy_alpha", "ssim", "ssim_minus_baseline",
            "total_ms", "total_ms_minus_baseline", "selected", "note",
        ],
        table,
    )
    figures = RESULTS / "figures"
    save_examples(dataset, config, quality, figures)
    write_figures(RESULTS)
    print(f"chosen hybrid lambda {chosen[0]} alpha {chosen[1]}", flush=True)
    print(f"wrote {RESULTS}", flush=True)

if __name__ == "__main__":
    requested = "default"
    if len(sys.argv) > 1:
        if sys.argv[1] != "--config" or len(sys.argv) < 3:
            raise SystemExit("usage: python benchmarks/run_benchmarks.py [--config default|expanded]")
        requested = sys.argv[2]
    main(requested)
