# Algorithms

The three reconstruction methods share one budget and one shape family. Square mode and rectangle mode are never mixed in a single run. None of the searches is a claim of a globally best partition.

## Assumptions

- Pixels are RGB integers from 0 to 255.
- Rectangles are half-open: pixel `(x, y)` belongs to `[x0, x1) × [y0, y1)`.
- The painted color of a rectangle is `uint8Mean`: `floor(channel + 0.5)`, then clamped to 0..255.
- Sobel responses on the one-pixel border are 0 because the convolution is valid.
- A weighted split score is only a priority. The recorded gain is the unweighted drop in SSE.
- Final quality is measured on the painted image. Continuous SSE used to choose a split can disagree with that painted error.

## Summed-area tables

`SummedArea` builds two float64 prefix tables, one of pixel values and one of squared pixel values. The tables are padded by one row and one column of zeros. For a rectangle `[x0, x1) × [y0, y1)` with `n = (x1 - x0)(y1 - y0)`:

```text
sum     = S(x1, y1) - S(x0, y1) - S(x1, y0) + S(x0, y0)
mean    = sum / n
SSE     = sum_c (sum(x^2) - sum(x)^2 / n)
```

`SSE` is summed over the three channels. A residual smaller than 0 by a rounding error is clamped to 0. A larger negative residual raises `ValueError`. Building the tables is `O(HW)`. Each rectangle query is `O(1)`.

The same prefix construction, with a per-pixel weight, supports the optional edge-weighted score. Flood-fill masks are not rectangles, so they do not use these tables. Their color is the integer average of the mask.

## Uniform grid

`gridDimensionsForBudget` chooses a column and row count whose product fits the budget. Square mode uses the largest `n` with `n² ≤ budget`. Rectangle mode targets cells that are wider than they are tall and then trims until the cell count fits.

Cell edges are `row * height // rows` and `col * width // cols`. Integer division can leave a cell with an empty side; those cells stay in the grid count and are excluded from the positive-area count. After the prefix tables exist, coloring the grid is one query per cell.

## Adaptive midpoint splits

The search starts from one rectangle, the whole image. A square leaf may split at its midpoint into four children, which adds three shapes. A rectangle leaf may split at a horizontal or vertical midpoint into two children, which adds one shape. Cuts at other positions are not considered. A child smaller than the configured minimum width or height is rejected. The default minimum is 1.

For a parent with continuous SSE `P` and children whose SSE values sum to `C`:

```text
delta = P - C
gain per added shape = delta / (k - 1)
```

`k` is the number of children. The session keeps a heap of `(-gain, tie, leaf, candidate)`. The tie counter makes the order deterministic. A candidate with gain at most 0 is not queued. Each step pops the best remaining leaf that is still a leaf, still has that gain, and still fits in the budget. The children are then scored and queued. The loop stops on cancellation, an empty heap, or a budget that the next split would pass.

This is a greedy policy. A split that looks best now can block a better later cut, and a midpoint cannot land on a feature that does not sit on that midpoint.

With the prefix tables, scoring one midpoint option is `O(1)`. Each accepted split does a constant amount of that work plus `O(log M)` heap updates, where `M` is the number of queued candidates. The number of accepted splits is bounded by the budget.

## Edge weight and entropy

These terms are optional. The window and the default configuration leave both at 0, which is ordinary SSE per added shape.

Greyscale uses the luma weights 0.299, 0.587, and 0.114. Sobel kernels are the usual 3×3 pair:

```text
vertical    -1  0  1      horizontal   -1  -2  -1
            -2  0  2                    0   0   0
            -1  0  1                    1   2   1
```

Edge strength is the Euclidean magnitude of the two responses, divided by the peak so it lies in `[0, 1]`. A weight `1 + λ E` scales the value and square tables. The weighted SSE replaces `P` and `C` when `λ > 0`.

Entropy uses 16 luminance bins. For bin probabilities `p_b` on the parent rectangle:

```text
H = - sum_b p_b log2(p_b)
Hnorm = H / log2(16)
priority = (gain per added shape) * (1 + α Hnorm)
```

`H` requires a scan of the rectangle, so a nonzero `α` is not an `O(1)` query. The stored color and the stored `delta` stay unweighted. A higher priority therefore need not produce a lower ordinary SSE.

## Edge-aware flood fill

`edgeTraceThreshold` is 0.30. Pixels whose Sobel magnitude is at least `0.30 * peak` become walls. Flood fill grows regions on the remaining pixels. Regions are then reduced to the budget. Each region is painted with the integer mean of its own pixels. This path scans masks. It does not query the summed-area table, and it does not apply the hybrid weight.

The wall test and the flood bookkeeping below the exempt marker in `intelligent.py` are course-exempt helpers. The reconstruction entry `buildFloodFill` is part of the program's behavior.

## Rendered quality

On the painted image, with `D` the per-channel difference and `N = H W`:

```text
SSE = sum(D^2)
MSE = SSE / (3 N)
normalized MSE score = 100 * (1 - MSE / 255²)
PSNR = 10 log10(255² / MSE)     (infinite when MSE is 0)
```

SSIM is scikit-image `structural_similarity` with `data_range=255` and a uniform window. The window is 7 when both sides are at least 7. Otherwise it is the largest odd size of at least 3 that fits. Below that, SSIM is absent. This is not the Gaussian window from Wang et al.

Edge preservation is the cosine of the two Sobel-magnitude maps. Two identical maps score 1, including two flat images. One flat map and one edged map score 0. The score is not a color error.

## Complexity summary

| Step | Cost |
| --- | --- |
| Prefix tables or Sobel map | `O(HW)` once |
| One rectangle mean and SSE | `O(1)` |
| Uniform coloring | `O(cells)` queries, then `O(HW)` to paint |
| Adaptive splits, `α = 0` | `O(budget log budget)` heap work, `O(1)` score per option |
| Entropy weight | one rectangle scan per scored leaf |
| Flood fill | a pixel scan, not a prefix query |
| SSIM | a windowed pass over the painted image |

In the published timing, SSIM accounts for most of the end-to-end milliseconds. The partition itself is a smaller part. See [benchmarks.md](benchmarks.md).
