# Architecture

ReVision turns an RGB image and a shape budget into flat colored primitives, paints those primitives, and scores the painting against the original. The desktop window is one caller. The tests, `headless.py`, and the benchmark call the same engine without opening a window.

```text
RGB uint8 image
    -> ReconstructionConfig
    -> engine.reconstruct
    -> primitives (rectangles, or flood-fill masks)
    -> renderer
    -> metrics.evaluate
    -> window (interface.py / model.py) or a headless result
```

## Input

`PixImage` in `image.py` stores width, height, and `pix[y][x] = (red, green, blue)`. Values are integers from 0 to 255. `x` is the column and `y` is the row. A rectangle is the half-open box `[x0, x1) × [y0, y1)`.

`rgbUint8FromPil` accepts Pillow modes `1`, `L`, `LA`, `P`, `RGB`, and `RGBA`. The window's file dialog still converts uploads with Pillow's `convert("RGB")`. The headless path never opens that dialog.

`ReconstructionConfig` in `configuration.py` records the budget, method, shape family, optional edge weight `edgeLambda`, and optional entropy weight `entropyAlpha`. Both weights default to 0. The budget used by the window runs from 50 to 2500 in steps of 25.

## Engine

`engine.reconstruct` checks the image and the configuration, then dispatches one method:

| Method name | Module | Primitives |
| --- | --- | --- |
| `uniform` | `uniform.py` | One rectangle per grid cell |
| `recursive` | `recursive.py`, `session.py` | Midpoint quadtree or binary splits |
| `intelligent` | `intelligent.py` | Flood-fill masks stopped by an edge wall |

The partition decisions live in `algorithm.py`. `session.py` only queues the next adaptive split and can cancel that queue. `engine.py` is the place that turns a finished partition into primitives, a raster, and a metric dictionary.

`compareUniformAndAdaptive` counts the uniform grid's positive-area cells and gives the adaptive method that count as its budget. `hybridRun` is the same adaptive method with nonzero `edgeLambda` and `entropyAlpha`.

## Renderer and metrics

`renderer.py` paints each primitive with one RGB color. Rectangle colors are the rounded mean of the pixels inside the rectangle. Flood-fill colors are the integer mean of the pixels in that mask. Empty grid cells are not given a positive area.

`metrics.evaluate` compares the original with that painted image. It reports SSE, MSE, PSNR, SSIM, the normalized MSE score, and an optional edge-preservation cosine. Split decisions do not use these rendered numbers. Adaptive splits still rank on continuous error inside `algorithm.py`.

`shapeEfficiency` is `height × width / positive primitive count`. It is a pixels-per-shape figure, not a file-size ratio. `measureRun` records `perf_counter` seconds and the `tracemalloc` peak. That peak is not the operating system's resident set size.

## Interface

`model.py` chooses a process session and stores the latest `evaluate` result. `interface.py` draws the CMU Graphics window: upload, budget, shape family, method buttons, and the metric lines. `reVision.py` is the entry point. It inserts the sibling `cmu_graphics-version-2.0.3` directory onto `sys.path` before importing CMU Graphics, and it must import `app` from that library or `runApp` fails. Importing `reVision.py` starts the window, so tests do not import `reVision.py`, `interface.py`, or `model.py`.

## Benchmark path

`benchmarks/run_benchmarks.py` does not time `reconstruct` as one blob. It times preprocessing, the partition, and the render separately, then adds metric evaluation into `total_ms`. The conditions and the published numbers are in [benchmarks.md](benchmarks.md).
