"""Plots and the printed summary, read from the stored CSVs.

Each point is one image after repeats have been collapsed to a median.
Budgets are not treated as additional images.
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.profiling import iqr, median, parse_float  # noqa: E402

def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))

def number(row, key):
    return parse_float(row.get(key, ""))

def rows_with_metrics(rows):
    parsed = []
    for row in rows:
        if row.get("image_id", "") == "":
            continue
        item = dict(row)
        if row.get("width", "") != "":
            item["width"] = int(float(row["width"]))
            item["height"] = int(float(row["height"]))
        if row.get("requested_budget", "") != "":
            item["requested_budget"] = int(float(row["requested_budget"]))
        for key in (
            "actual_shapes", "mse", "psnr", "ssim", "total_ms", "preprocess_ms",
            "reconstruct_ms", "render_ms", "peak_memory_mb",
            "ssim_minus_baseline", "total_ms_minus_baseline",
            "max_abs_mean", "max_abs_sse", "speedup", "percent_reduction",
            "scan_query_ms", "integral_query_ms",
        ):
            if key in row:
                item[key] = number(row, key)
        parsed.append(item)
    return parsed

def _across_images(rows, key):
    per_image = {}
    for row in rows:
        per_image[row["image_id"]] = row[key]
    values = [value for value in per_image.values() if value is not None]
    if not values:
        return None, None, 0
    return median(values), iqr(values), len(values)

def write_summary(results):
    quality = rows_with_metrics(read_csv(results / "quality.csv"))
    runtime = rows_with_metrics(read_csv(results / "runtime.csv"))
    correctness = rows_with_metrics(read_csv(results / "correctness.csv"))
    ablation = read_csv(results / "ablation.csv")
    lines = []
    lines.append("Correctness: scan versus integral on the same rectangles.")
    lines.append("Timing is perf_counter. Memory in the other tables is tracemalloc, not RSS.")
    for row in correctness:
        lines.append(
            f"  {row['width']}px  rectangles {row['rectangles']}  "
            f"max |mean| {row['max_abs_mean']:.3g}  max |SSE| {row['max_abs_sse']:.3g}  "
            f"scan {row['scan_query_ms']:.4g} ms  integral {row['integral_query_ms']:.4g} ms  "
            f"speedup {row['speedup']:.3g}  percent_reduction {row['percent_reduction']:.3g}"
        )
    lines.append("")
    lines.append("Quality: median across images of each image's median repeat. n is the image count.")
    budgets = sorted({row["requested_budget"] for row in quality})
    widths = sorted({row["width"] for row in quality})
    algorithms = []
    for row in quality:
        if row["algorithm"] not in algorithms:
            algorithms.append(row["algorithm"])
    for width in widths:
        for budget in budgets:
            lines.append(f"  {width}px  budget {budget}")
            for algorithm in algorithms:
                chosen = [
                    row for row in quality
                    if row["width"] == width
                    and row["requested_budget"] == budget
                    and row["algorithm"] == algorithm
                ]
                ssim, ssim_iqr, count = _across_images(chosen, "ssim")
                psnr, _psnr_iqr, _count = _across_images(chosen, "psnr")
                mse, _mse_iqr, _count = _across_images(chosen, "mse")
                shapes, _shape_iqr, _count = _across_images(chosen, "actual_shapes")
                if ssim is None:
                    continue
                lines.append(
                    f"    {algorithm:12}  n={count}  shapes {shapes:.4g}  "
                    f"SSIM {ssim:.4g} (IQR {ssim_iqr:.4g})  PSNR {psnr:.4g}  MSE {mse:.4g}"
                )
    lines.append("")
    lines.append("Runtime: median total_ms across images, same collapse of repeats.")
    for width in widths:
        for budget in budgets:
            lines.append(f"  {width}px  budget {budget}")
            for algorithm in algorithms:
                chosen = [
                    row for row in runtime
                    if row["width"] == width
                    and row["requested_budget"] == budget
                    and row["algorithm"] == algorithm
                ]
                total, total_iqr, count = _across_images(chosen, "total_ms")
                pre, _pre_iqr, _count = _across_images(chosen, "preprocess_ms")
                recon, _recon_iqr, _count = _across_images(chosen, "reconstruct_ms")
                render, _render_iqr, _count = _across_images(chosen, "render_ms")
                if total is None:
                    continue
                lines.append(
                    f"    {algorithm:12}  n={count}  preprocess {pre:.4g}  "
                    f"reconstruct {recon:.4g}  render {render:.4g}  "
                    f"total {total:.4g} ms (IQR {total_iqr:.4g})"
                )
    lines.append("")
    lines.append(
        "Ablation tuning uses the median per-image SSIM difference from lambda 0, alpha 0, "
        "then the lower median time. selected marks that development winner."
    )
    lines.append("Ablation: SSIM and total time minus the unweighted baseline (lambda 0, alpha 0).")
    lines.append("Positive SSIM difference means that variant scored higher on that image.")
    for row in ablation:
        if row.get("variant") == "shape-normalization":
            lines.append(f"  {row['note']}")
            continue
        if row.get("image_id", "") == "":
            continue
        lines.append(
            f"  {row['split']:12} {row['image_id']:14} {row['variant']:24} "
            f"dSSIM {row['ssim_minus_baseline']}  dms {row['total_ms_minus_baseline']}  "
            f"selected {row['selected']}"
        )
    text = "\n".join(lines) + "\n"
    (results / "summary.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    return text

def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt

def write_figures(results):
    quality = rows_with_metrics(read_csv(results / "quality.csv"))
    runtime = rows_with_metrics(read_csv(results / "runtime.csv"))
    ablation = rows_with_metrics(read_csv(results / "ablation.csv"))
    figures = results / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt = _style()
    _plot_quality(plt, figures, quality)
    _plot_runtime(plt, figures, runtime)
    _plot_tradeoff(plt, figures, quality, runtime)
    _plot_ablation(plt, figures, ablation)
    write_summary(results)

def _plot_quality(plt, figures, quality):
    algorithms = []
    for row in quality:
        if row["algorithm"] not in algorithms:
            algorithms.append(row["algorithm"])
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for algorithm in algorithms:
        chosen = [row for row in quality if row["algorithm"] == algorithm and row["ssim"] is not None]
        axes[0].scatter(
            [row["actual_shapes"] for row in chosen],
            [row["ssim"] for row in chosen],
            label=algorithm,
            alpha=0.85,
        )
        finite = [row for row in chosen if row["psnr"] is not None and row["psnr"] != float("inf")]
        axes[1].scatter(
            [row["actual_shapes"] for row in finite],
            [row["psnr"] for row in finite],
            label=algorithm,
            alpha=0.85,
        )
    axes[0].set_xlabel("Actual shapes")
    axes[0].set_ylabel("SSIM")
    axes[1].set_xlabel("Actual shapes")
    axes[1].set_ylabel("PSNR")
    axes[0].legend(fontsize=8)
    figure.suptitle("Each point is one image, median of repeats. Budgets are separate points.")
    figure.tight_layout()
    figure.savefig(figures / "quality_vs_shapes.png", dpi=120)
    plt.close(figure)

def _plot_runtime(plt, figures, runtime):
    algorithms = []
    for row in runtime:
        if row["algorithm"] not in algorithms:
            algorithms.append(row["algorithm"])
    widths = sorted({row["width"] for row in runtime})
    budgets = sorted({row["requested_budget"] for row in runtime})
    budget = budgets[0]
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for algorithm in algorithms:
        xs = []
        ys = []
        for width in widths:
            chosen = [
                row for row in runtime
                if row["algorithm"] == algorithm
                and row["width"] == width
                and row["requested_budget"] == budget
            ]
            value, _spread, _count = _across_images(chosen, "total_ms")
            if value is None:
                continue
            xs.append(width)
            ys.append(value)
        axis.plot(xs, ys, marker="o", label=algorithm)
    axis.set_xlabel("Resolution")
    axis.set_ylabel("Median total ms across images")
    axis.set_title(f"Budget {budget}. Repeats already collapsed per image. Includes preprocess.")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(figures / "runtime_vs_resolution.png", dpi=120)
    plt.close(figure)

def _plot_tradeoff(plt, figures, quality, runtime):
    by_key = {
        (row["image_id"], row["width"], row["algorithm"], row["requested_budget"]): row
        for row in runtime
    }
    algorithms = []
    for row in quality:
        if row["algorithm"] not in algorithms:
            algorithms.append(row["algorithm"])
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for algorithm in algorithms:
        xs = []
        ys = []
        for row in quality:
            if row["algorithm"] != algorithm or row["ssim"] is None:
                continue
            other = by_key.get((
                row["image_id"], row["width"], row["algorithm"], row["requested_budget"]
            ))
            if other is None or other["total_ms"] is None:
                continue
            xs.append(other["total_ms"])
            ys.append(row["ssim"])
        axis.scatter(xs, ys, label=algorithm, alpha=0.85)
    axis.set_xlabel("Total ms (preprocess + reconstruct + render + metrics)")
    axis.set_ylabel("SSIM")
    axis.set_title("Each point is one image at one budget. Not a fitted frontier.")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(figures / "quality_vs_time.png", dpi=120)
    plt.close(figure)

def _plot_ablation(plt, figures, ablation):
    chosen = [
        row for row in ablation
        if row.get("split") == "development" and row.get("ssim_minus_baseline") is not None
    ]
    if not chosen:
        return
    variants = []
    for row in chosen:
        if row["variant"] not in variants:
            variants.append(row["variant"])
    labels = []
    values = []
    for variant in variants:
        group = [row["ssim_minus_baseline"] for row in chosen if row["variant"] == variant]
        labels.append(variant)
        values.append(median(group))
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.bar(range(len(labels)), values)
    axis.set_xticks(range(len(labels)), labels, rotation=20, ha="right")
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_ylabel("Median SSIM minus unweighted")
    axis.set_title("Development images only. Held-out rows stay in ablation.csv.")
    figure.tight_layout()
    figure.savefig(figures / "ablation_ssim.png", dpi=120)
    plt.close(figure)

def main():
    results = Path(__file__).resolve().parent / "results"
    if not (results / "quality.csv").exists():
        raise SystemExit(f"missing {results / 'quality.csv'}; run benchmarks/run_benchmarks.py first")
    write_figures(results)

if __name__ == "__main__":
    main()
