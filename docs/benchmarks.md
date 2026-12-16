# Benchmark methodology

The published numbers come from one default run of `python benchmarks/run_benchmarks.py`. The expanded setting is defined in `benchmarks/configurations.py` and was not run. Do not treat a missing expanded table as a result.

## Dataset

`benchmarks/datasets.py` draws five RGB images at 256×256 and resizes them with Pillow's Lanczos filter. When the requested size is 256, the pixels are copied and not resampled. There is no crop.

| Image | Split | Contents |
| --- | --- | --- |
| portrait, landscape, architecture | development | Face-like blocks, a sky and ground, a building |
| illustration, texture | test | Flat poster shapes, a repeating pattern |

The license string on every record is `synthetic; generated in this repository; no third-party image`. The seed is 15. The shape family in the matrix is `rectangle`.

## Matrix

| Setting | Default values |
| --- | --- |
| Resolutions | 64 and 128 |
| Budgets | 50 and 250 |
| Methods | uniform, adaptive, edge-aware, hybrid |
| Repeats | 3, after 1 warmup |
| Hybrid weights | `edgeLambda = 1`, `entropyAlpha = 1`, chosen before looking at the test split |

Adaptive is `recursive` with both weights at 0. Edge-aware is `intelligent`. Hybrid is `recursive` with the weights above. Uniform's positive-area count can be below the requested budget; the tables report the actual count.

## Timing and aggregation

Each stage uses `perf_counter`. `peak_memory_mb` is the largest `tracemalloc` peak among preprocess, partition, and render, divided by `1024²`. It is not resident set size.

`total_ms` is preprocess + partition + render + metric evaluation. Writing a CSV is outside that sum. Preprocess builds the summed-area table and, when the method needs it, the edge or importance map.

Repeats collapse to a median per image. Tables then report the median and interquartile range across the five images. Budgets are not extra images, and repeats are not extra images.

Correctness compares a scan of the same rectangles with the prefix query. The rectangle set is the full frame, two halves, and 200 random rectangles (203 in total). The reported query times are medians of three passes. `speedup = median(scan) / median(integral)` and `percent_reduction = 100 * (scan - integral) / scan`.

## Ablation

On the three development images, at 128×128 and budget 50, the runner scores `λ, α` in `{0, 1} × {0, 1}`. The winner is the largest median of per-image SSIM differences against `λ = 0, α = 0`. Ties break toward the lower median time, then the smaller `λ`, then the smaller `α`. Ranking the raw SSIM values would follow whichever image sits in the middle, so the code does not do that.

The selected pair on this run is `λ = 0, α = 0`. Held-out illustration and texture were also scored at the predeclared `(1, 1)` pair. That pair is not the selected one.

Shape-family normalization is recorded as not applicable. Square and rectangle splits are not mixed, so gain is not rescaled across families.

## Where the files are

| File | What it holds |
| --- | --- |
| [manifest.json](../benchmarks/results/manifest.json) | Dataset ids, hashes, and the license string |
| [environment.json](../benchmarks/results/environment.json) | Python, machine, and package versions |
| [summary.txt](../benchmarks/results/summary.txt) | The medians quoted by the README |
| [quality.csv](../benchmarks/results/quality.csv) | Per-image quality after collapsing repeats |
| [runtime.csv](../benchmarks/results/runtime.csv) | Per-image stage times |
| [ablation.csv](../benchmarks/results/ablation.csv) | Development grid and held-out rows |
| [correctness.csv](../benchmarks/results/correctness.csv) | Scan versus prefix error and time |
| [runs.csv](../benchmarks/results/runs.csv) | One row per repeat |
| [figures/](../benchmarks/results/figures/) | Plots drawn from those tables |

`python benchmarks/generate_plots.py` redraws the figures from the CSVs. It does not rerun the reconstruction.
