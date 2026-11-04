"""Fixed-parameter conditional scores for all eligible internal four-CA windows.

API: analyze_trajectory(source, fits, *, data_root, output, stride, order, device).
Fits are supplied unchanged to elastic.predict; no fitting or scale estimation
occurs here. A row is one model and one trajectory/window (plus an all-window
row). Every valid window/report contributes its original report-interval overlap
in ns. Thus pooled windows have equal time exposure, and directional circular
moments are summed jointly before division by half-circle mass. Repeats are never
silently combined. At stride > 1 exposure describes retained reports only.
"""
import csv
import json
from pathlib import Path

import numpy as np

from . import geometry, elastic
from .trajectories import Trajectory

METRICS = ("nll", "direction_nll", "within_direction_nll", "observed_negative",
           "predicted_negative", "observed_helix", "predicted_helix", "direction_brier",
           "helix_brier", "observed_cos", "observed_sin", "predicted_cos", "predicted_sin",
           "observed_neg_cos", "observed_neg_sin", "observed_pos_cos", "observed_pos_sin",
           "predicted_neg_cos", "predicted_neg_sin", "predicted_pos_cos", "predicted_pos_sin")


def _numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def score_windows(fit, x_left, x_right, tau, lengths, h, *, sequence=None,
                  window_index=None, order=1024, device="cpu"):
    """One row per valid window; density NLL in radians, bends normalized by pi.

    Direction is tau < 0 versus tau >= 0. Within-direction NLL is total density
    NLL minus the Bernoulli direction NLL. Predicted helix mass integrates the
    existing 0.5-A proper-rotation template mask over the supplied midpoint grid.
    """
    if order < 2 or order % 2:
        raise ValueError("Use an even quadrature order >= 2 for the two half-circles")
    prediction = elastic.predict(fit, x_left, x_right, order=order, tau=tau,
                                     sequence=sequence, window_index=window_index, device=device)
    if isinstance(prediction, dict):
        grid, mass, nll = (prediction[k] for k in ("grid", "mass", "nll"))
    else:
        grid, mass, nll = prediction
    grid, mass = _numpy(grid), _numpy(mass)
    if grid.shape != (order,) or mass.shape != (len(tau), order):
        raise ValueError("elastic.predict returned an unexpected grid/mass shape")
    if not np.isfinite(mass).all() or np.any(mass < 0) or not np.allclose(mass.sum(axis=1), 1, atol=1e-6):
        raise ValueError("Predictions must be normalized nonnegative quadrature masses")
    if nll is None:
        raise ValueError("elastic.predict must supply density NLL when tau is supplied")
    nll = _numpy(nll).reshape(-1)
    if nll.shape != (len(tau),) or not np.isfinite(nll).all():
        raise ValueError("Nonfinite or incorrectly shaped density NLL")
    negative = np.asarray(tau) < 0
    half = grid < 0
    pn = mass[:, half].sum(axis=1)
    direction = -np.log(np.maximum(np.where(negative, pn, 1-pn), np.finfo(float).tiny))
    ph = np.empty(len(tau))
    for lo in range(0, len(tau), 128):
        hi = min(lo + 128, len(tau))
        masks = _numpy(geometry.helix_mask(np.asarray(lengths)[lo:hi, None, :], np.asarray(x_left)[lo:hi, None],
                                           np.asarray(x_right)[lo:hi, None], grid[None, :]))
        if masks.shape != mass[lo:hi].shape:
            raise ValueError("geometry.helix_mask must return [observations, quadrature]")
        ph[lo:hi] = np.sum(mass[lo:hi] * masks, axis=1)
    c, s = np.cos(tau), np.sin(tau)
    pc, ps = mass @ np.cos(grid), mass @ np.sin(grid)
    nc, ns = mass[:, half] @ np.cos(grid[half]), mass[:, half] @ np.sin(grid[half])
    return np.column_stack((nll, direction, nll-direction, negative, pn, h, ph,
                            (pn-negative)**2, (ph-h)**2, c, s, pc, ps,
                            negative*c, negative*s, (~negative)*c, (~negative)*s,
                            nc, ns, pc-nc, ps-ns))


def _finish(identity, model, index, count, weight, sums):
    result = dict(identity, model=model, window_start=index, observations=int(count),
                  window_exposure_ns=float(weight))
    means = sums / weight if weight else np.full(len(METRICS), np.nan)
    result.update({k: float(v) if np.isfinite(v) else None for k, v in zip(METRICS, means)})
    for prefix in ("observed", "predicted"):
        for direction in ("negative", "positive"):
            short = "neg" if direction == "negative" else "pos"
            p = result[prefix + "_negative"]
            normalizer = p if direction == "negative" else 1-p if p is not None else None
            c, s = result[prefix + "_" + short + "_cos"], result[prefix + "_" + short + "_sin"]
            present = normalizer is not None and normalizer > 0
            result[prefix + "_" + direction + "_R"] = float(np.hypot(c, s) / normalizer) if present else None
            result[prefix + "_" + direction + "_mean_rad"] = float(np.arctan2(s, c)) if present else None
    return result


def analyze_trajectory(source, fits, *, data_root=None, output=None, stride=1,
                       start_ns=5.0, stop_ns=500.0, order=1024, device="cpu", batch_size=128):
    """Return JSON-compatible trajectory and window summaries; optionally save.

    ``fits`` maps model names to already fixed parameter dictionaries. All models
    see the same geometry-valid observations. ``output`` is a user-owned directory.
    No cross-trajectory or cross-repeat aggregation is implicit.
    """
    if not fits or batch_size < 1:
        raise ValueError("Supply fixed fits and a positive batch_size")
    trajectory = source if isinstance(source, Trajectory) else Trajectory(source, data_root=data_root)
    windows = len(trajectory.ca_indices) - 3
    counts = np.zeros(windows, dtype=np.int64)
    exposure = np.zeros(windows)
    sums = {name: np.zeros((windows, len(METRICS))) for name in fits}
    selected_frames, valid_observations = 0, 0
    for chunk in trajectory.iter_chunks(start_ns=start_ns, stop_ns=stop_ns, stride=stride):
        selected_frames += len(chunk.time_ns)
        values = geometry.observe(chunk.xyz_nm[:, trajectory.ca_indices], units="nm", device="cpu")
        if isinstance(values, dict):
            xl, xr, tau, valid, h, rmsd, lengths = (values[k] for k in ("x_left", "x_right", "tau", "valid", "h", "rmsd", "lengths"))
        else:
            xl, xr, tau, valid, h, rmsd, lengths = values
        xl, xr, tau, valid, h, lengths = map(_numpy, (xl, xr, tau, valid, h, lengths))
        valid = valid.astype(bool) & np.isfinite(xl) & np.isfinite(xr) & np.isfinite(tau)
        valid &= np.isfinite(lengths).all(axis=-1)
        if valid.shape != (len(chunk.time_ns), windows):
            raise ValueError("geometry.observe must include every internal four-CA window")
        frame, window = np.nonzero(valid)
        valid_observations += len(frame)
        weights = chunk.exposure_ns[frame]
        np.add.at(counts, window, 1)
        np.add.at(exposure, window, weights)
        for lo in range(0, len(frame), batch_size):
            fi, wi = frame[lo:lo+batch_size], window[lo:lo+batch_size]
            for name, fit in fits.items():
                scores = score_windows(fit, xl[fi, wi], xr[fi, wi], tau[fi, wi], lengths[fi, wi], h[fi, wi],
                                       sequence=trajectory.metadata["sequence"], window_index=wi,
                                       order=order, device=device)
                np.add.at(sums[name], wi, scores * weights[lo:lo+batch_size, None])
    rows = []
    for name in fits:
        rows.append(_finish(trajectory.identity, name, 0, counts.sum(), exposure.sum(), sums[name].sum(axis=0)))
        rows.extend(_finish(trajectory.identity, name, i+1, counts[i], exposure[i], sums[name][i])
                    for i in range(windows))
    result = dict(trajectory=trajectory.identity, source=str(trajectory.path), selected_frames=selected_frames,
                  eligible_windows=windows, valid_observations=valid_observations,
                  start_ns=start_ns, stop_ns=stop_ns, stride=int(stride), quadrature_order=order,
                  window_index_convention="zero-based to model; one-based in rows; row 0 pools windows",
                  weighting="Original report-interval overlap per valid window; stride retains sampled exposure only",
                  directional_moments="Sum joint moments before division by summed half-circle mass",
                  fixed_parameters=True, rows=rows)
    if output is not None:
        root = Path(output)
        root.mkdir(parents=True, exist_ok=True)
        tag = "trajectory_" + str(trajectory.identity["task_id"])
        (root / (tag + ".json")).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        with (root / (tag + ".csv")).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return result


analyze = analyze_trajectory
