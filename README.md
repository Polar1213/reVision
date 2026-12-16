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

`pip install -e ".[dev]"` installs the package, NumPy, Pillow, pytest, and ruff. The same commands run in GitHub Actions on Python 3.12, 3.13, and 3.14.

Launching the window with `python reVision.py` still needs the CMU Graphics folder next to this project. The tests do not.

## Behavior

Rectangular mean and SSE use a summed-area table. The mean is `sum / n`, and the SSE is `sum(x^2) - sum(x)^2 / n`, with the table built in float64 before any squaring. A query is constant for the three channels after one pass over the image. The painted color is that mean rounded to the nearest uint8. Uniform and adaptive reconstruction use the same image, shape family, and shape budget. Adaptive square splits stay four-way and adaptive rectangle splits stay two-way. The queue orders those splits by error drop per added shape. Flood-fill regions are still averaged by scanning their pixels, because those regions are not rectangles. Choosing a file for upload reads the suffix with `Path`, so an unsupported file is rejected instead of raising `NameError`.
