import math

from constants import (
    budgetMax,
    budgetMin,
    engineTypes,
    shapeTypes,
)

# =============================================================================
# Reconstruction configuration
# =============================================================================

weightEdge = "edge"
weightEntropy = "entropy"
weightSse = "sse"
weightNames = (weightEdge, weightEntropy, weightSse)

def _requireInteger(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value

def _checkedBudget(shapeBudget):
    shapeBudget = _requireInteger(shapeBudget, "shape budget")
    if shapeBudget < budgetMin or shapeBudget > budgetMax:
        raise ValueError(
            f"shape budget must be from {budgetMin} to {budgetMax}"
        )
    return shapeBudget

def _checkedChoice(value, choices, name):
    if value not in choices:
        allowed = ", ".join(choices)
        raise ValueError(f"{name} must be one of: {allowed}")
    return value

def _checkedMinimum(value, name):
    value = _requireInteger(value, name)
    if value < 1:
        raise ValueError(f"{name} must be at least 1")
    return value

def _checkedNonNegative(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be at least 0")
    return number

def _checkedWeights(weights):
    if weights is None:
        return None
    if not isinstance(weights, dict):
        raise ValueError("weights must be a dictionary")
    if len(weights) == 0:
        raise ValueError("weights are empty")
    checked = {}
    for name, value in weights.items():
        if name not in weightNames:
            allowed = ", ".join(weightNames)
            raise ValueError(f"weight must be one of: {allowed}")
        checked[name] = _checkedNonNegative(value, f"{name} weight")
    return checked

class ReconstructionConfig:
    def __init__(
        self,
        shapeBudget,
        method,
        shapeFamily,
        minRegionWidth,
        minRegionHeight,
        weights=None,
        edgeLambda=0,
        entropyAlpha=0,
    ):
        self.shapeBudget = _checkedBudget(shapeBudget)
        self.method = _checkedChoice(method, engineTypes, "method")
        self.shapeFamily = _checkedChoice(shapeFamily, shapeTypes, "shape family")
        self.minRegionWidth = _checkedMinimum(
            minRegionWidth, "minimum region width"
        )
        self.minRegionHeight = _checkedMinimum(
            minRegionHeight, "minimum region height"
        )
        self.weights = _checkedWeights(weights)
        self.edgeLambda = _checkedNonNegative(edgeLambda, "edge lambda")
        self.entropyAlpha = _checkedNonNegative(entropyAlpha, "entropy alpha")

    def toDict(self):
        weights = None
        if self.weights is not None:
            weights = dict(self.weights)
        return {
            "shapeBudget": self.shapeBudget,
            "method": self.method,
            "shapeFamily": self.shapeFamily,
            "minRegionWidth": self.minRegionWidth,
            "minRegionHeight": self.minRegionHeight,
            "weights": weights,
            "edgeLambda": self.edgeLambda,
            "entropyAlpha": self.entropyAlpha,
        }

    @staticmethod
    def fromDict(data):
        if not isinstance(data, dict):
            raise ValueError("configuration must be a dictionary")
        required = (
            "shapeBudget",
            "method",
            "shapeFamily",
            "minRegionWidth",
            "minRegionHeight",
        )
        for name in required:
            if name not in data:
                raise ValueError(f"configuration is missing {name}")
        optional = ("weights", "edgeLambda", "entropyAlpha")
        for name in data:
            if name not in required and name not in optional:
                raise ValueError(f"unknown configuration setting {name}")
        return ReconstructionConfig(
            data["shapeBudget"],
            data["method"],
            data["shapeFamily"],
            data["minRegionWidth"],
            data["minRegionHeight"],
            data.get("weights"),
            data.get("edgeLambda", 0),
            data.get("entropyAlpha", 0),
        )
