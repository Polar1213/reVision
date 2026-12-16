# reVision

Uniform, recursive, and flood-fill reconstruction of an image into colored shapes.

## Reproduce the tests from a fresh clone

These checks use small images generated in memory. They do not open a window, start CMU Graphics, or download files. Python 3.12 or newer is required.

```bash
git clone https://github.com/Polar1213/reVision.git
cd reVision
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
ruff check .
pytest
```

macOS and Linux:

```bash
source .venv/bin/activate
python -m pip install -e ".[dev]"
ruff check .
pytest
```

`pip install -e ".[dev]"` installs the package, NumPy, Pillow, scikit-image, matplotlib, pytest, and ruff. The same commands run in GitHub Actions on Python 3.12, 3.13, and 3.14. The benchmark command needs matplotlib; the tests do not.

Launching the window with `python reVision.py` still needs the CMU Graphics folder next to this project. The tests do not.

## Rendered metrics

Final scores compare the original with the painted image. Split decisions still use the continuous region SSE, before the color is rounded to an integer.

SSE is the sum of squared channel differences. MSE divides that sum by height, width, and 3. PSNR is `10 log10(255^2 / MSE)` for 8-bit RGB. Matching images have infinite PSNR; JSON export writes that as `null`. SSIM uses scikit-image with `data_range=255` and a window of 7. If a side is shorter than 7, the window is the largest odd size that fits and is at least 3. A side shorter than 3 leaves SSIM as `null`. The old percentage is kept as the normalized MSE score, `100 * (1 - MSE / 255^2)`. It is not classification accuracy.

Edge preservation is the cosine similarity of the Sobel magnitude maps. If both maps are all zero, the score is 1. If only one is all zero, the score is 0. Two flat colors of different brightness therefore score 1, because neither has an edge direction.

Shape efficiency is `height * width / actual primitive count`: pixels per shape, not a compression ratio. Rectangular modes count cells with positive area, so an empty grid cell is left out. Flood-fill regions are counted one each.

`seconds` is wall-clock time from `perf_counter` for that reconstruction call, including the rendered-metric pass. `peakBytes` is the tracemalloc peak during the same call. It is Python allocation, not the operating-system resident set. Those two values change from run to run.

## Behavior

Rectangular mean and SSE use a summed-area table. The mean is `sum / n`, and the SSE is `sum(x^2) - sum(x)^2 / n`, with the table built in float64 before any squaring. A query is constant for the three channels after one pass over the image. The painted color is that mean rounded to the nearest uint8. Uniform and adaptive reconstruction use the same image, shape family, and shape budget. Adaptive square splits stay four-way and adaptive rectangle splits stay two-way. The queue orders those splits by error drop per added shape. Flood fill remains its own mode and still averages each mask by scanning its pixels.

## Hybrid score

This is an optional experiment. The default is `lambda = 0` and `alpha = 0`, which is the unweighted error drop per added shape.

Edge strength uses the existing Sobel kernels. The kernel is applied only where it lies inside the image, so the one-pixel border stays 0. The response is divided by its maximum. An all-zero gradient stays all zero. That strength is a stand-in for structure, not for what a person would notice.

Entropy uses 16 grayscale counts. `H = -sum(p log2 p)` over nonzero bins, and `Hnorm = H / 4`. A flat region has entropy 0. Entropy is not an edge detector.

With `lambda >= 0`, pixel weight is `1 + lambda * E`. Weighted SSE is computed per channel from summed-area tables of `w`, `w x`, and `w x²`, then added across channels. The same edge map is kept for the whole run. Region entropy is cached. The split priority is

`hybrid = weighted error drop / added shapes * (1 + alpha * Hnorm of the parent)`

`alpha >= 0`. Painted colors stay the ordinary rounded mean, so ordinary SSE remains comparable.

On two 12×8 development images, the left half is flat and the right half is noise. Rectangle budget is 9. The grid is 0, 0.5, 1, and 2 for both parameters. Mean ordinary SSE is lowest at lambda 0 and alpha 0: 562940. The other pairs are equal or worse. Lambda 2 with alpha 0, 0.5, or 1 is the worst mean, 565628. One held-out 12×8 image has noise only in the bottom-right 4×4 corner. At the chosen parameters its ordinary SSE is 190393 with 9 leaves. Alpha 2 on that image raises ordinary SSE to 201450 and does not place more leaves in the corner.

Failure modes: midpoint cuts do not move to an edge, so extra edge weight can choose a worse ordinary partition. Parent entropy can favor a noisy region whose split does not lower rendered error. The one-pixel border has edge strength 0. Rounded colors can make rendered SSE differ slightly from the accounted continuous SSE. A weighted priority does not guarantee a lower ordinary SSE at the same budget. No new shape family is added.

Choosing a file for upload reads the suffix with `Path`, so an unsupported file is rejected instead of raising `NameError`.

## Benchmark

The benchmark does not open the window. From the repository root:

```bash
python benchmarks/run_benchmarks.py
```

That default config writes `benchmarks/results/` and the plots under `benchmarks/results/figures/`. `python benchmarks/generate_plots.py` redraws the plots and `summary.txt` from the CSVs. `--config expanded` is the larger plan: 256, 512, and 1024, budgets 50, 100, 250, 500, and 1000, and five repeats. The default command does not run that plan.

The five images are synthetic stand-ins for a portrait, landscape, architecture, illustration, and texture. They are generated from fixed seeds in `benchmarks/datasets.py`. There is no downloaded dataset and no third-party license. The canonical frame is 256×256. A smaller resolution is a Lanczos resize of that full frame, with no crop. Portrait, landscape, and architecture are the development split. Illustration and texture are held out. The shared controls are rectangle shapes, seed 15, one warmup, and three timed repeats.

`preprocess_ms` builds the summed-area table, and the edge map when a method needs it. `reconstruct_ms` is the partition only. `render_ms` paints the raster. Metric evaluation is outside those three timers and is included in `total_ms`. CSV writes are not. `peak_memory_mb` is the largest tracemalloc peak among the three stages, in mebibytes. It is not the process resident set. Repeats are collapsed with the median inside each image. Summaries then use the median and IQR across images. Budgets are not treated as extra images.

On this machine (Python 3.14.7, Windows 11, 24 logical processors; see `environment.json`), the default run found:

- Integral rectangle queries match the scan. The maximum absolute mean and SSE differences were 0 on 203 rectangles. Query time is the median of 3 passes on the architecture image. At 128×128 the scan took 214.8 ms and the integral queries 10.54 ms, so speedup = 214.8 / 10.54 = 20.4 and the percent reduction is 95.1. At 64×64 the same formula gives speedup 5.9. That speedup is the query loop, not end-to-end reconstruction.
- End-to-end time is mostly SSIM. At 128×128 and budget 50, uniform reconstruction is about 3 ms and the total is about 707 ms. Adaptive reconstruction is slower than uniform (about 28 ms versus 3 ms at that setting) and its total is higher.
- Across the five images, edge-aware SSIM is higher and its MSE is worse at budget 50 (128×128 median SSIM 0.742 versus adaptive 0.731, median MSE 1595 versus 888). The image IQR on SSIM is large, about 0.08 to 0.23 depending on the method.
- Uniform budget 250 produces 242 positive-area shapes, not 250. Empty grid cells are not counted.
- The development ablation keeps lambda 0 and alpha 0. Entropy alone did not change SSIM and added about 500 ms. Edge weight lowered SSIM on architecture and landscape and added about 400 ms. The full hybrid was also measured on the two held-out images: illustration SSIM changed by about −0.0007 and texture by about −0.012, with about 550 ms more total time. Shape normalization is not applicable, because square and rectangle splits are not mixed.

The low-SSIM example at 128×128 and budget 50 is architecture (adaptive SSIM 0.688). The high-SSIM example is landscape (0.884). The largest hybrid gap on the development images is architecture, about −0.004 SSIM. Those three pictures are chosen by that rule.
