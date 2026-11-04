"""Weighted angular scores and sequence-group resampling."""

import numpy as np


def summarize(values, weights=None):
    arrays = {key: np.asarray(value, dtype=float) for key, value in values.items()}
    count = len(next(iter(arrays.values()))) if arrays else 0
    if not count or any(x.shape != (count,) for x in arrays.values()):
        raise ValueError("Summary inputs must be nonempty aligned vectors")
    weight = np.ones(count) if weights is None else np.asarray(weights, dtype=float)
    if weight.shape != (count,) or np.any(weight < 0) or not np.isfinite(weight).all():
        raise ValueError("Weights must be finite and nonnegative")
    if weight.sum() <= 0 or any(not np.isfinite(x).all() for x in arrays.values()):
        raise ValueError("Summary requires positive total weight and finite values")
    weight = weight / weight.sum()
    return {key: float(np.dot(weight, value)) for key, value in arrays.items()}


def group_means(values, labels, weights=None):
    labels = np.asarray(labels).astype(str)
    weight = np.ones(len(labels)) if weights is None else np.asarray(weights, float)
    output = {}
    for label in np.unique(labels):
        selected = labels == label
        output[str(label)] = summarize(
            {key: np.asarray(value)[selected] for key, value in values.items()},
            weight[selected],
        )
    return output


def bootstrap_group_mean(values, groups, *, draws=2000, seed=20261026):
    values = np.asarray(values, float)
    groups = np.asarray(groups).astype(str)
    if values.ndim != 1 or groups.shape != values.shape or not len(values):
        raise ValueError("Values and sequence groups must be aligned vectors")
    if not np.isfinite(values).all() or isinstance(draws, bool) or draws < 1:
        raise ValueError("Use finite values and a positive bootstrap count")
    means = np.array([values[groups == key].mean() for key in np.unique(groups)])
    rng = np.random.default_rng(seed)
    sampled = np.array([rng.choice(means, len(means), replace=True).mean() for _ in range(draws)])
    return {
        "mean": float(means.mean()),
        "lower": float(np.quantile(sampled, 0.025)),
        "upper": float(np.quantile(sampled, 0.975)),
        "groups": len(means),
        "draws": int(draws),
        "seed": int(seed),
    }
