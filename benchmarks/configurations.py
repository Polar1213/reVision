"""Benchmark matrix.

The default matrix is the first-release run: five synthetic images, two small
resolutions, two budgets, and three timed repeats. The expanded matrix is the
larger plan and is not what the default command runs.
"""

from configuration import ReconstructionConfig
from constants import shapeRectangle

canonicalSize = 256
defaultSeed = 15
shapeFamily = shapeRectangle

# Full hybrid is a predeclared setting. It is not chosen by looking at the test split.
hybridLambda = 1.0
hybridAlpha = 1.0

default = {
    "config_id": "default",
    "seed": defaultSeed,
    "shape_family": shapeFamily,
    "resolutions": [64, 128],
    "budgets": [50, 250],
    "repetitions": 3,
    "warmup": 1,
    "methods": ["uniform", "adaptive", "edge-aware", "hybrid"],
    "hybrid_lambda": hybridLambda,
    "hybrid_alpha": hybridAlpha,
    "ablation_resolution": 128,
    "ablation_budget": 50,
    "ablation_grid": [0.0, 1.0],
}

expanded = {
    "config_id": "expanded",
    "seed": defaultSeed,
    "shape_family": shapeFamily,
    "resolutions": [256, 512, 1024],
    "budgets": [50, 100, 250, 500, 1000],
    "repetitions": 5,
    "warmup": 1,
    "methods": ["uniform", "adaptive", "edge-aware", "hybrid"],
    "hybrid_lambda": hybridLambda,
    "hybrid_alpha": hybridAlpha,
    "ablation_resolution": 256,
    "ablation_budget": 50,
    "ablation_grid": [0.0, 1.0],
}

configs = {
    "default": default,
    "expanded": expanded,
}

def settings(name):
    if name not in configs:
        allowed = ", ".join(configs)
        raise ValueError(f"config must be one of: {allowed}")
    return dict(configs[name])

def make_config(method, budget, shape_family, edge_lambda=0.0, entropy_alpha=0.0):
    if method == "uniform":
        engine = "uniform"
    elif method in ("adaptive", "hybrid"):
        engine = "recursive"
    elif method == "edge-aware":
        engine = "intelligent"
    else:
        raise ValueError(f"unknown method {method}")
    return ReconstructionConfig(
        budget,
        engine,
        shape_family,
        1,
        1,
        edgeLambda=edge_lambda,
        entropyAlpha=entropy_alpha,
    )
