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

`pip install -e ".[dev]"` installs the package, Pillow, pytest, and ruff. The same commands run in GitHub Actions on Python 3.12, 3.13, and 3.14.

Launching the window with `python reVision.py` still needs the CMU Graphics folder next to this project. The tests do not.

## Behavior

Reconstruction mathematics is unchanged. Choosing a file for upload now reads the suffix with `Path`, so an unsupported file is rejected instead of raising `NameError`.
