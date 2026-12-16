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

`pip install -e ".[dev]"` installs the package, NumPy, Pillow, scikit-image, pytest, and ruff. The same commands run in GitHub Actions on Python 3.12, 3.13, and 3.14.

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
