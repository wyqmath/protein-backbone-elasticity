"""Frozen ATLAS coefficients; angles are turns divided by pi and radians."""

import copy
import json
from importlib.resources import files
from pathlib import Path

MODEL_NAMES = {
    "no-curvature": "local4",
    "single-state": "product6",
    "curvature-sum": "sum6",
    "minimum-curvature": "min6",
    "linear-shape": "linear8",
    "anisotropic-free": "aniso8_free",
    "anisotropic": "aniso8_psd",
    "two-state": "state2_local",
    "two-state-sequence": "state2_chain",
}


def available_models():
    return dict(MODEL_NAMES)


def load_model(name="two-state"):
    key = MODEL_NAMES.get(str(name), str(name))
    source = files("backbone_elasticity").joinpath("data/models.json")
    data = json.loads(source.read_text(encoding="utf-8"))
    if key in data:
        return copy.deepcopy(data[key])
    path = Path(name)
    if path.is_file():
        fitted = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(fitted, dict) or "model" not in fitted:
            raise ValueError("A parameter file must contain one fitted model")
        return fitted
    raise ValueError("Unknown model or parameter file: " + str(name))
