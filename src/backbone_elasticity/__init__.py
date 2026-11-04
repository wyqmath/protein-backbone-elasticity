"""Conditional torsion statistics of protein backbones."""

from .parameters import available_models, load_model

__version__ = "0.1.0"
__all__ = ["available_models", "load_model", "predict"]


def predict(fitted, x_left, x_right, **kwargs):
    from .elastic import predict as evaluate

    return evaluate(fitted, x_left, x_right, **kwargs)
