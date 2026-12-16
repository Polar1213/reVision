# ReVision — Adaptive Image Approximation & Optimization

ReVision approximates an RGB image with a budget of flat colored shapes, paints those shapes, and measures the painting against the original.

[![tests](https://github.com/Polar1213/reVision/actions/workflows/tests.yml/badge.svg)](https://github.com/Polar1213/reVision/actions/workflows/tests.yml)

Version 0.1.0 in `pyproject.toml`. The repository is private and has no license file. Python 3.12 or newer.

## Before and after

The pictures below are outputs of this repository. The sources are the synthetic landscape and architecture images in `benchmarks/datasets.py`, resized to 128×128. Each pixel is drawn 3×3 so the blocks stay visible. Captions are the measured shape counts and SSIM for that single image, not the study median.

![Synthetic landscape: sky, a round sun, two bushes, and a ground plane, beside the same scene painted with 80 adaptive rectangles. The sun becomes a stepped block. SSIM on this image is 0.914.](assets/screenshots/landscape_before_after.png)

![Ten frames of that landscape. The left half stays the original. The right half starts as one average color and adds midpoint rectangle splits until the budget of 80.](assets/demo.gif)

![Architecture at a budget of 50. Left to right: the original building, a uniform grid (SSIM 0.661), adaptive midpoint splits (SSIM 0.688), and edge-aware flood fill (SSIM 0.742). The flood fill keeps the windows and loses most of the facade.](assets/screenshots/architecture_budget_50.png)

![The same building with the uniform and adaptive methods at the same budget. The uniform grid has 50 positive-area rectangles, so the adaptive budget is 50. Both finish with 50 shapes. Adaptive SSIM is 0.688 and uniform SSIM is 0.661 on this image.](assets/comparisons/architecture_matched_budget.png)

Regenerate them with `python benchmarks/make_demo_assets.py`. The counts are also in `assets/demo_notes.json`.

## Features

Implemented now:

- Uniform grid, in square cells or wide rectangle cells.
- Adaptive midpoint splits. Squares split into four. Rectangles split in half horizontally or vertically.
- Edge-aware flood fill, using Sobel walls at 30% of the peak strength.
- Optional edge and entropy weights on the adaptive ranking. The default weights are 0, so the ranking is ordinary error per added shape.
- SSE, MSE, PSNR, SSIM, and a normalized MSE score on the painted image.
- A CMU Graphics window, plus a headless call that does not open one.
- A headless benchmark on the five synthetic images.

Not implemented:

- Cuts that are not at the midpoint.
- Mixing square and rectangle splits in one run.
- Multiscale edge weights, or an exhaustive search over cut positions.
- Shape families other than rectangles and flood-fill masks.
- The expanded benchmark at 256, 512, and 1024. The setting exists. The numbers below are the 64 and 128 run.

## Benchmark highlights

Default run: five synthetic images, rectangle splits, resolutions 64 and 128, budgets 50 and 250, three repeats after one warmup. Repeats collapse to a median per image, then the tables take the median across images. Timing is `perf_counter`. Memory is `tracemalloc`, not resident set size. `total_ms` includes SSIM. Machine: Python 3.14.7, Windows 11, AMD64 Family 26 Model 36, 24 CPUs. Full conditions are in [docs/benchmarks.md](docs/benchmarks.md).

![SSIM and PSNR against the actual shape count. Each point is one synthetic image, the median of its repeats, for uniform, adaptive, edge-aware, and hybrid. Budgets are separate points, not a fitted curve.](benchmarks/results/figures/quality_vs_shapes.png)

At 128×128 and a budget of 50, median SSIM across the five images is 0.6607 for uniform, 0.7313 for adaptive, and 0.7417 for edge-aware. The gaps are smaller than the spread across images (adaptive IQR 0.076). At that same setting, edge-aware's median MSE is 1595 against uniform's 752, so the higher SSIM is not a lower pixel error.

Prefix queries matched a direct scan on 203 rectangles (maximum absolute mean error 0 and SSE error 0). The median speedup was 5.9× at 64×64 and 20.4× at 128×128.

Most of the end-to-end time is the metric. At 128×128 and budget 50, the median totals are 706.5 ms uniform, 756.7 ms adaptive, and 1310 ms edge-aware. The adaptive partition itself is 28.35 ms against 3.096 ms for the uniform grid.

The edge and entropy weights did not help this set. The selected pair is λ = 0, α = 0. On the development images, λ = 1 lowered SSIM by about 0.004 on architecture and landscape and added about 400 ms.

The other plots are [runtime](benchmarks/results/figures/runtime_vs_resolution.png), [quality against time](benchmarks/results/figures/quality_vs_time.png), and [ablation](benchmarks/results/figures/ablation_ssim.png). The written medians are in [summary.txt](benchmarks/results/summary.txt).

## Quickstart

```bash
git clone https://github.com/Polar1213/reVision.git
cd reVision
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
python -m pip install -e ".[dev]"
python headless.py
python -m ruff check .
python -m pytest
```

macOS or Linux: `source .venv/bin/activate`, then the same three commands.

`headless.py` reconstructs an 8×6 sample with square adaptive splits and a budget of 50. It prints SSE, MSE, PSNR, SSIM, the normalized MSE score, and the shape count. It does not open a window.

The window needs the course library in a sibling directory named `cmu_graphics-version-2.0.3`. From this folder, run `python reVision.py`. Tests do not import that library.

## Architecture

```text
RGB image -> configuration -> engine -> primitives -> renderer and metrics -> window or headless result
```

The engine methods are the uniform grid, adaptive midpoint splits, and edge-aware flood fill. The window is a caller of that engine. The benchmark times the stages separately. Details and the file map are in [docs/architecture.md](docs/architecture.md).

## Algorithms

Rectangle error uses a summed-area table: one `O(HW)` pass, then `O(1)` per rectangle. The adaptive search always cuts at a midpoint and spends the budget on the split with the largest error drop per added shape. It is greedy, and a midpoint can miss an edge that does not lie on that cut. Flood fill is a separate pixel scan behind Sobel walls.

Derivations, the heap policy, complexity, and the metric definitions are in [docs/algorithms.md](docs/algorithms.md).

## Reproducing the experiments

```bash
python benchmarks/run_benchmarks.py
python benchmarks/generate_plots.py
```

The first command runs the default matrix and writes `benchmarks/results/`. The second redraws the plots from those tables. `python benchmarks/run_benchmarks.py --config expanded` is the unrun 256 / 512 / 1024 setting. Leave a large expanded log uncommitted.

| Item | Path |
| --- | --- |
| Dataset manifest | [benchmarks/results/manifest.json](benchmarks/results/manifest.json) |
| Machine and packages | [benchmarks/results/environment.json](benchmarks/results/environment.json) |
| Medians | [benchmarks/results/summary.txt](benchmarks/results/summary.txt) |
| Quality, runtime, ablation | [quality.csv](benchmarks/results/quality.csv), [runtime.csv](benchmarks/results/runtime.csv), [ablation.csv](benchmarks/results/ablation.csv) |
| Methodology | [docs/benchmarks.md](docs/benchmarks.md) |

## Limitations

- Published timings and quality are for 64×64 and 128×128 synthetic images. They are not a result on photographs or on 1024×1024.
- Midpoint cuts cannot move onto a feature that misses the midpoint.
- A higher SSIM can come with a worse MSE. Edge preservation is a cosine of edge maps, not a color error. Shape efficiency is pixels per shape, not a compression ratio.
- `tracemalloc` is not the process resident set size. SSIM dominates the recorded end-to-end time.
- SSIM is omitted when a side is shorter than 3 pixels. The 8×6 sample uses a window of 5.
- Hybrid weights raised cost and did not raise quality on this set.

## Roadmap

The unimplemented list in Features is the roadmap: off-midpoint cuts, mixed split families, multiscale weights, and a measured run of the expanded resolutions. Those are not in the engine.

## Citations

- Franklin C. Crow, “Summed-Area Tables for Texture Mapping,” SIGGRAPH, 1984. The rectangle queries follow that prefix construction.
- Sobel and Feldman, “A 3×3 Isotropic Gradient Operator for Image Processing,” 1968. The kernels in `algorithm.py` are that operator. The border is left at 0.
- C. E. Shannon, “A Mathematical Theory of Communication,” Bell System Technical Journal, 1948. Entropy here uses 16 luminance bins.
- Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli, “Image Quality Assessment: From Error Visibility to Structural Similarity,” IEEE Transactions on Image Processing, 2004. The score is scikit-image with a uniform window and `data_range=255`, not the paper's Gaussian window.
- PSNR is `10 log10(255² / MSE)`, through scikit-image. Infinite PSNR is written as JSON `null`.

## License and attribution

This repository does not grant a license. It stays private.

The synthetic images are generated by `benchmarks/datasets.py`. No third-party photograph is included.

ReVision is a project for Carnegie Mellon 15-112. The desktop window uses the course CMU Graphics library, which is not part of this repository. The reconstruction, tests, and benchmark run without it.

An AI coding assistant helped draft parts of the code and this documentation. The tests and the measured benchmark are the check on the behavior.
