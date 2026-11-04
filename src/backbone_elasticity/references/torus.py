from __future__ import annotations
import copy
import json
import math
import os
import platform
from pathlib import Path
import re
import subprocess
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Mapping
import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import minimize, minimize_scalar
from scipy.special import i0e, i1e, logsumexp
ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'
STATES = 55
SCHEMA = 'hd_external_torus_v1'
from .paths import reference_file
from .runtime import torus_build_command
_SHAPES = {'start': (55,), 'transition': (55, 55), 'aa': (55, 20), 'ss': (55, 3), 'cis': (55, 2), 'kappa': (55, 3), 'mu': (55, 2)}
_LABELS = {'start': 'DISCRETE_HIDDEN_START', 'transition': 'DISCRETE_HIDDEN_TRANSITION', 'aa': 'DISCRETE_AA_EMISSION', 'ss': 'DISCRETE_SS_EMISSION', 'cis': 'DISCRETE_CIS_EMISSION', 'kappa': 'TORUS_TORUS_KAPPA', 'mu': 'TORUS_TORUS_MU'}

def _logp(p):
    with np.errstate(divide='ignore'):
        return np.log(p)

def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value

def _write_json(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as out:
        json.dump(_jsonable(value), out, indent=2, allow_nan=False)
        out.write('\n')

def _probabilities(p, name, rounding_tolerance=2e-06):
    p = np.asarray(p, dtype=float).copy()
    sums = p.sum(axis=-1, keepdims=True)
    if not np.isfinite(p).all() or (p < 0).any() or (sums <= 0).any():
        raise ValueError(f'Invalid probability table {name}')
    if np.max(np.abs(sums - 1)) > rounding_tolerance:
        raise ValueError(f'{name} is not normalized (beyond public-file rounding)')
    return np.where(np.abs(sums - 1) > 16 * np.finfo(float).eps, p / sums, p)

@dataclass
class TorusParameters:
    start: np.ndarray
    transition: np.ndarray
    aa: np.ndarray
    ss: np.ndarray
    cis: np.ndarray
    kappa: np.ndarray
    mu: np.ndarray
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        for name, shape in _SHAPES.items():
            value = np.array(getattr(self, name), dtype=float, copy=True)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f'{name} must be finite, shape {shape}')
            if name in ('start', 'transition', 'aa', 'ss', 'cis'):
                value = _probabilities(value, name)
            setattr(self, name, value)
        if (self.kappa[:, :2] < 0).any():
            raise ValueError('kappa1 and kappa2 must be nonnegative')
        self.mu = (self.mu + np.pi) % (2 * np.pi) - np.pi
        self.metadata = copy.deepcopy(self.metadata)

    def copy(self):
        return copy.deepcopy(self)

def _read_upstream(path):
    """Parse public labels without constructing a mutating upstream TorusNode."""
    result = {}
    lines = Path(path).read_text(encoding='utf-8').splitlines()
    index = 0
    while index < len(lines):
        match = re.fullmatch('#DOUBLE_(\\d+)x(\\d+)_(.+)', lines[index].strip())
        index += 1
        if match is None:
            continue
        rows, cols, label = (int(match[1]), int(match[2]), match[3])
        if label in result:
            raise ValueError(f'Duplicate upstream label {label}')
        tokens = []
        while index < len(lines) and (not lines[index].lstrip().startswith('#')):
            tokens.extend(lines[index].split())
            index += 1
        if len(tokens) != rows * cols:
            raise ValueError(f'Wrong element count for {label}')
        values = np.asarray([float(x) for x in tokens])
        if not np.isfinite(values).all():
            raise ValueError(f'Nonfinite upstream label {label}')
        result[label] = values if rows == 1 else values.reshape(rows, cols)
    return result

def load_published(path=None):
    path = Path(path) if path is not None else reference_file('parameters_torus_2008.txt')
    raw = _read_upstream(path)
    corrections = {}
    for name in ('start', 'transition', 'aa', 'cis', 'ss'):
        corrections[name] = float(np.max(np.abs(raw[_LABELS[name]].sum(axis=-1) - 1)))
    metadata = {'schema': SCHEMA, 'source': str(path), 'initialization': 'published_2008_55_state', 'origin': 'published', 'probability_row_sum_rounding': corrections, 'ss': 'latent_unobserved', 'public_cached_lognorm': raw.get('TORUS_TORUS_LOGNORMCONST', []).tolist() if 'TORUS_TORUS_LOGNORMCONST' in raw else []}
    sidecar = Path(path).with_suffix(Path(path).suffix + '.json')
    if sidecar.is_file():
        saved = json.loads(sidecar.read_text(encoding='utf-8'))
        if saved.get('schema') == SCHEMA and 'metadata' in saved:
            metadata.update(saved['metadata'])
            metadata['loaded_from_upstream_export'] = str(path)
    return TorusParameters(**{name: raw[label] for name, label in _LABELS.items()}, metadata=metadata)

def _log_i0(x):
    return np.abs(x) + np.log(i0e(x))

def _a_over_r(r):
    """I1(r)/(r I0(r)), including its continuous value 1/2 at zero."""
    r = np.asarray(r, dtype=float)
    return np.divide(i1e(r), r * i0e(r), out=np.full_like(r, 0.5), where=r > 1e-12)

def _mode_candidates(k):
    k1, k2, k3 = k
    candidates = [-1.0, 1.0]
    if k2 > 0 and k1 * k3 > 0:
        radius = k1 * k3 / k2
        cosine = (k1 * k1 + k3 * k3 - radius * radius) / (2 * k1 * k3)
        if -1 < cosine < 1:
            candidates.append(float(cosine))
    return candidates

@lru_cache(maxsize=1024)
def _normalizer_cached(k_tuple, rtol):
    k = np.asarray(k_tuple, dtype=float)
    if k.shape != (3,) or not np.isfinite(k).all() or (k[:2] < 0).any():
        raise ValueError('Invalid bivariate cosine concentrations')
    k1, k2, k3 = k
    candidates = _mode_candidates(k)
    scale = max((k2 * c + np.hypot(k1 - k3 * c, k3 * np.sqrt(max(0, 1 - c * c))) for c in candidates))
    width = 1.0 / np.sqrt(1 + np.sum(np.abs(k)))
    points = []
    for c in candidates:
        mode = np.arccos(c)
        points.extend((mode + n * width for n in (-16, -4, -1, 0, 1, 4, 16) if 0 < mode + n * width < np.pi))

    def integrand(y):
        c, s = (np.cos(y), np.sin(y))
        radius = np.hypot(k1 - k3 * c, k3 * s)
        a = float(_a_over_r(radius))
        mass = np.exp(k2 * c + float(_log_i0(radius)) - scale)
        return mass * np.array([1.0, a * (k1 - k3 * c), c, a * (k3 - k1 * c)])
    integral, error, info = quad_vec(integrand, 0, np.pi, epsabs=rtol * 0.0001, epsrel=rtol * 0.2, points=sorted(set(points)), norm='max', limit=10000, full_output=True)
    mass = integral[0]
    relative_error = float(error / mass) if mass > 0 else math.inf
    if not info.success or mass <= 0 or (not np.isfinite(integral).all()) or (relative_error > rtol):
        raise ArithmeticError(f'Torus normalization failed: {info.message}; relerr={relative_error}')
    return (float(math.log(4 * np.pi) + scale + math.log(mass)), integral[1:] / mass, relative_error)

def normalizer(kappa, *, rtol=2e-10):
    """Return (log Z, d log Z/d[k1,k2,k3], quadrature relative error estimate)."""
    if not 1e-13 <= rtol <= 0.0001:
        raise ValueError('rtol must lie in [1e-13,1e-4]')
    logz, gradient, error = _normalizer_cached(tuple(np.asarray(kappa, float)), float(rtol))
    return (logz, gradient.copy(), error)

def log_normalizers(model, *, rtol=2e-10):
    return np.asarray([normalizer(k, rtol=rtol)[0] for k in model.kappa])

def angle_log_likelihoods(model, angles, mask=None, *, rtol=2e-10):
    """N by 55 log densities, integrating each masked coordinate separately."""
    a = np.asarray(angles, dtype=float)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError('angles must be N by 2')
    m = np.ones(a.shape, bool) if mask is None else np.asarray(mask, bool)
    if m.shape != a.shape or not np.isfinite(a[m]).all():
        raise ValueError('Bad angular mask or nonfinite observed angle')
    a = np.where(m, a, 0.0)
    out = np.zeros((len(a), STATES))
    logz = log_normalizers(model, rtol=rtol)
    k1, k2, k3 = model.kappa.T
    for code in (1, 2, 3):
        select = m[:, 0].astype(int) + 2 * m[:, 1] == code
        if not np.any(select):
            continue
        x = a[select, 0, None] - model.mu[:, 0]
        y = a[select, 1, None] - model.mu[:, 1]
        if code == 3:
            out[select] = k1 * np.cos(x) + k2 * np.cos(y) - k3 * np.cos(x - y) - logz
        elif code == 1:
            radius = np.hypot(k2 - k3 * np.cos(x), k3 * np.sin(x))
            out[select] = math.log(2 * np.pi) + k1 * np.cos(x) + _log_i0(radius) - logz
        else:
            radius = np.hypot(k1 - k3 * np.cos(y), k3 * np.sin(y))
            out[select] = math.log(2 * np.pi) + k2 * np.cos(y) + _log_i0(radius) - logz
    return out

def _record(record):
    seq = record['sequence']
    if not isinstance(seq, str) or not seq or any((a not in ALPHABET for a in seq)):
        raise ValueError('sequence must be nonempty canonical uppercase amino acids')
    a = np.asarray(record['angles'], float)
    m = np.asarray(record['mask'], bool)
    if a.shape != (len(seq), 2) or m.shape != a.shape or (not np.isfinite(a[m]).all()):
        raise ValueError('Invalid angles/mask/sequence lengths')
    weight = float(record.get('weight', 1.0))
    if not np.isfinite(weight) or weight < 0:
        raise ValueError('A sequence weight must be finite and nonnegative')
    cis = np.zeros(len(seq), dtype=np.int64)
    cm = np.zeros(len(seq), dtype=bool)
    if 'cis' in record:
        raw = np.asarray(record['cis'])
        cm = np.asarray(record.get('cis_mask', np.ones(len(seq), bool)), bool)
        if raw.shape != (len(seq),) or cm.shape != raw.shape:
            raise ValueError('Invalid cis array/mask shape')
        if not np.isin(raw[cm], [0, 1]).all():
            raise ValueError('Observed cis must be 0 (trans) or 1 (cis)')
        cis[cm] = raw[cm].astype(np.int64)
    elif 'cis_mask' in record and np.any(record['cis_mask']):
        raise ValueError('Observed cis_mask supplied without cis values')
    return {'sequence': seq, 'aa_index': np.asarray([ALPHABET.index(a) for a in seq]), 'angles': np.where(m, a, 0.0), 'mask': m, 'weight': weight, 'cis': cis, 'cis_mask': cm}

def records_from_dihedrals(sequence, phi, psi, omega=None, *, peptide_connected, omega_convention=None, weight=1.0):
    if not isinstance(sequence, str) or not sequence or any((a not in ALPHABET for a in sequence)):
        raise ValueError('Expected canonical sequence')
    p, q = (np.asarray(phi, float), np.asarray(psi, float))
    if p.ndim == 1:
        p, q = (p[None, :], q[None, :])
    if p.ndim != 2 or p.shape != q.shape or p.shape[1] != len(sequence):
        raise ValueError('phi and psi must have matching [L] or [F,L] shapes')
    if np.isinf(p).any() or np.isinf(q).any():
        raise ValueError('Undefined angles must be NaN, not infinity')
    frames, length = p.shape
    connectivity = np.asarray(peptide_connected, bool)
    if connectivity.shape == (length - 1,):
        connectivity = np.broadcast_to(connectivity, (frames, length - 1))
    if connectivity.shape != (frames, length - 1):
        raise ValueError('peptide_connected must have shape [L-1] or [F,L-1]')
    weights = np.asarray(weight, float)
    if weights.ndim == 0:
        weights = np.full(frames, float(weights))
    if weights.shape != (frames,) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('weight must be a real nonnegative scalar or [F] array')
    incoming = np.full((frames, length), np.nan)
    if omega is not None:
        if omega_convention not in ('incoming', 'outgoing'):
            raise ValueError("Specify omega_convention='incoming' or 'outgoing'")
        w = np.asarray(omega, float)
        if w.ndim == 1:
            w = w[None, :]
        if w.shape != p.shape or np.isinf(w).any():
            raise ValueError('omega must match phi/psi; undefined values must be NaN')
        if omega_convention == 'incoming':
            incoming[:] = w
        else:
            incoming[:, 1:] = w[:, :-1]
    records = []
    for frame in range(frames):
        boundaries = np.r_[0, np.flatnonzero(~connectivity[frame]) + 1, length]
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            angles = np.column_stack((p[frame, start:end], q[frame, start:end]))
            mask = np.isfinite(angles)
            mask[0, 0] = False
            mask[-1, 1] = False
            angle_omega = (incoming[frame, start:end] + np.pi) % (2 * np.pi) - np.pi
            cis_mask = np.isfinite(angle_omega) & (np.abs(np.abs(angle_omega) - np.pi / 2) > 1e-12)
            cis_mask[0] = False
            cis = np.zeros(end - start, dtype=np.int8)
            cis[cis_mask] = (np.abs(angle_omega[cis_mask]) < np.pi / 2).astype(np.int8)
            records.append({'sequence': sequence[start:end], 'angles': angles, 'mask': mask, 'cis': cis, 'cis_mask': cis_mask, 'weight': float(weights[frame]), 'frame_index': frame, 'residue_indices': np.arange(start, end)})
    return records

def _signed_dihedral(points):
    """Standard projected-bond atan2; NaN for undefined/collinear geometry."""
    b0 = points[..., 0, :] - points[..., 1, :]
    b1 = points[..., 2, :] - points[..., 1, :]
    b2 = points[..., 3, :] - points[..., 2, :]
    norm = np.linalg.norm(b1, axis=-1, keepdims=True)
    unit = np.divide(b1, norm, out=np.full_like(b1, np.nan), where=norm > 1e-12)
    v = b0 - np.sum(b0 * unit, axis=-1, keepdims=True) * unit
    w = b2 - np.sum(b2 * unit, axis=-1, keepdims=True) * unit
    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(unit, v) * w, axis=-1)
    result = np.arctan2(y, x)
    valid = np.isfinite(points).all(axis=(-2, -1)) & (np.linalg.norm(v, axis=-1) > 1e-12) & (np.linalg.norm(w, axis=-1) > 1e-12)
    return np.where(valid, result, np.nan)

def records_from_backbone(sequence, bb, *, peptide_connected, weight=1.0):
    xyz = np.asarray(bb, float)
    if xyz.ndim == 3:
        xyz = xyz[None, ...]
    if xyz.ndim != 4 or xyz.shape[1:] != (len(sequence), 3, 3):
        raise ValueError('bb must be [F,L,3,3], atom order N/CA/C')
    frames, length = xyz.shape[:2]
    p = np.full((frames, length), np.nan)
    q = p.copy()
    w = p.copy()
    if length > 1:
        p[:, 1:] = _signed_dihedral(np.stack((xyz[:, :-1, 2], xyz[:, 1:, 0], xyz[:, 1:, 1], xyz[:, 1:, 2]), axis=-2))
        q[:, :-1] = _signed_dihedral(np.stack((xyz[:, :-1, 0], xyz[:, :-1, 1], xyz[:, :-1, 2], xyz[:, 1:, 0]), axis=-2))
        w[:, 1:] = _signed_dihedral(np.stack((xyz[:, :-1, 1], xyz[:, :-1, 2], xyz[:, 1:, 0], xyz[:, 1:, 1]), axis=-2))
    return records_from_dihedrals(sequence, p, q, w, peptide_connected=peptide_connected, omega_convention='incoming', weight=weight)

def _log_emissions(model, r, rtol):
    value = angle_log_likelihoods(model, r['angles'], r['mask'], rtol=rtol)
    value += _logp(model.aa[:, r['aa_index']].T)
    observed = r['cis_mask']
    value[observed] += _logp(model.cis[:, r['cis'][observed]].T)
    return value

def emission_log_likelihoods(model, record, *, rtol=2e-10):
    """L by 55 joint emission log likelihoods, with SS marginalized."""
    return _log_emissions(model, _record(record), rtol)

def hidden_inference(model, log_emissions, *, transitions=True):
    e = np.asarray(log_emissions, float)
    if e.ndim != 2 or e.shape[1] != STATES or (not len(e)) or np.isnan(e).any() or np.isposinf(e).any():
        raise ValueError('Expected nonempty L by 55 log emissions')
    t = _logp(model.transition)
    alpha = np.empty_like(e)
    scales = np.empty(len(e))
    alpha[0] = _logp(model.start) + e[0]
    scales[0] = logsumexp(alpha[0])
    if not np.isfinite(scales[0]):
        raise ArithmeticError('Sequence has zero probability at its first residue')
    alpha[0] -= scales[0]
    for i in range(1, len(e)):
        alpha[i] = e[i] + logsumexp(alpha[i - 1, :, None] + t, axis=0)
        scales[i] = logsumexp(alpha[i])
        if not np.isfinite(scales[i]):
            raise ArithmeticError(f'Sequence has zero probability at residue {i}')
        alpha[i] -= scales[i]
    gamma = np.empty_like(e)
    xi = np.zeros((STATES, STATES))
    beta = np.zeros(STATES)
    for i in range(len(e) - 1, -1, -1):
        g = alpha[i] + beta
        gamma[i] = np.exp(g - logsumexp(g))
        if i > 0:
            log_xi = alpha[i - 1, :, None] + t + e[i, None, :] + beta[None, :]
            if transitions:
                xi += np.exp(log_xi - logsumexp(log_xi))
            beta = logsumexp(t + e[i, None, :] + beta[None, :], axis=1) - scales[i]
    return {'log_likelihood': float(scales.sum()), 'gamma': gamma, 'transition_counts': xi, 'log_filter': alpha}

def infer(model, record, *, rtol=2e-10, transitions=True):
    return hidden_inference(model, emission_log_likelihoods(model, record, rtol=rtol), transitions=transitions)

def score(model, records, *, conditional_on_sequence=False, rtol=2e-10):
    total, per_record = (0.0, [])
    for record in records:
        r = _record(record)
        if r['weight'] == 0:
            per_record.append(None)
            continue
        ll = hidden_inference(model, _log_emissions(model, r, rtol), transitions=False)['log_likelihood']
        if conditional_on_sequence:
            ll -= hidden_inference(model, _logp(model.aa[:, r['aa_index']].T), transitions=False)['log_likelihood']
        total += r['weight'] * ll
        per_record.append(ll)
    return {'weighted_log_likelihood': total, 'per_record': per_record, 'conditional_on_sequence': bool(conditional_on_sequence)}

def _angular_stats(model, r, gamma):
    """State occupancy and six raw circular moments, conditional on observations."""
    m, a = (r['mask'], r['angles'])
    moments = np.zeros((STATES, 6))
    occupancy = np.zeros(STATES)
    complete = m.all(axis=1)
    if np.any(complete):
        p, q = a[complete].T
        features = np.column_stack((np.cos(p), np.sin(p), np.cos(q), np.sin(q), np.cos(p - q), np.sin(p - q)))
        moments += gamma[complete].T @ features
        occupancy += gamma[complete].sum(axis=0)
    k1, k2, k3 = model.kappa.T
    mup, muq = model.mu.T
    for coordinate in (0, 1):
        observed = m[:, coordinate] & ~m[:, 1 - coordinate]
        if not np.any(observed):
            continue
        value = a[observed, coordinate, None]
        if coordinate == 0:
            x = value - mup
            bc, bs = (k2 - k3 * np.cos(x), -k3 * np.sin(x))
            expected_q = (bc + 1j * bs) * _a_over_r(np.hypot(bc, bs)) * np.exp(1j * muq)
            expected_p = np.exp(1j * value) * np.ones_like(expected_q)
            expected_diff = expected_p * np.conj(expected_q)
        else:
            y = value - muq
            bc, bs = (k1 - k3 * np.cos(y), -k3 * np.sin(y))
            expected_p = (bc + 1j * bs) * _a_over_r(np.hypot(bc, bs)) * np.exp(1j * mup)
            expected_q = np.exp(1j * value) * np.ones_like(expected_p)
            expected_diff = expected_p * np.conj(expected_q)
        w = gamma[observed]
        for j, z in enumerate((expected_p, expected_q, expected_diff)):
            moments[:, 2 * j] += (w * z.real).sum(axis=0)
            moments[:, 2 * j + 1] += (w * z.imag).sum(axis=0)
        occupancy += w.sum(axis=0)
    return (occupancy, moments)

def _expectation(model, records, rtol):
    stats = {'start': np.zeros(STATES), 'transition': np.zeros((STATES, STATES)), 'aa': np.zeros((STATES, 20)), 'cis': np.zeros((STATES, 2)), 'angular_occupancy': np.zeros(STATES), 'moments': np.zeros((STATES, 6))}
    total = 0.0
    for r in records:
        weight = r['weight']
        if weight == 0:
            continue
        inference = hidden_inference(model, _log_emissions(model, r, rtol))
        total += weight * inference['log_likelihood']
        g = weight * inference['gamma']
        stats['start'] += g[0]
        stats['transition'] += weight * inference['transition_counts']
        for aa in np.unique(r['aa_index']):
            stats['aa'][:, aa] += g[r['aa_index'] == aa].sum(axis=0)
        for c in (0, 1):
            observed = r['cis_mask'] & (r['cis'] == c)
            stats['cis'][:, c] += g[observed].sum(axis=0)
        occupancy, moments = _angular_stats(model, r, g)
        stats['angular_occupancy'] += occupancy
        stats['moments'] += moments
    return (total, stats)

def _angular_objective(p, moments, rtol):
    k1, k2, k3, mu1, mu2 = p
    c1, s1, c2, s2, cd, sd = moments
    delta = mu1 - mu2
    u = np.array([c1 * np.cos(mu1) + s1 * np.sin(mu1), c2 * np.cos(mu2) + s2 * np.sin(mu2), cd * np.cos(delta) + sd * np.sin(delta)])
    v1 = s1 * np.cos(mu1) - c1 * np.sin(mu1)
    v2 = s2 * np.cos(mu2) - c2 * np.sin(mu2)
    vd = sd * np.cos(delta) - cd * np.sin(delta)
    logz, gradz, _ = normalizer(p[:3], rtol=rtol)
    value = k1 * u[0] + k2 * u[1] - k3 * u[2] - logz
    grad = np.r_[np.array([u[0], u[1], -u[2]]) - gradz, k1 * v1 - k3 * vd, k2 * v2 + k3 * vd]
    return (-float(value), -grad)

def _count_update(counts, previous):
    sums = counts.sum(axis=-1, keepdims=True)
    return np.divide(counts, sums, out=previous.copy(), where=sums > 0)

def _maximization(model, stats, *, rtol, mstep_maxiter, mstep_gtol, max_kappa):
    new = model.copy()
    for name in ('start', 'transition', 'aa', 'cis'):
        setattr(new, name, _count_update(stats[name], getattr(model, name)))
    diagnostics = []
    for state in range(STATES):
        mass = stats['angular_occupancy'][state]
        if mass <= 0:
            diagnostics.append({'state': state, 'status': 'no_angular_information', 'ok': True})
            continue
        mean = stats['moments'][state] / mass
        initial = np.r_[model.kappa[state], model.mu[state]]
        objective = lambda p: _angular_objective(p, mean, rtol)
        result = minimize(objective, initial, jac=True, method='L-BFGS-B', bounds=[(0, max_kappa), (0, max_kappa), (-max_kappa, max_kappa), (None, None), (None, None)], options={'maxiter': mstep_maxiter, 'gtol': mstep_gtol, 'ftol': 1e-13, 'maxls': 40})
        old_value, _ = objective(initial)
        value, gradient = objective(result.x)
        boundary = bool(np.any(np.abs(result.x[:3]) >= max_kappa * (1 - 1e-07)))
        projected = gradient.copy()
        for j in (0, 1):
            if result.x[j] < 1e-09 and projected[j] > 0:
                projected[j] = 0
        gradnorm = float(np.max(np.abs(projected)))
        ok = bool(result.success and gradnorm <= max(10 * mstep_gtol, 1e-06) and (not boundary))
        improved = bool(np.isfinite(value) and value <= old_value + 1e-12)
        if improved:
            new.kappa[state] = result.x[:3]
            new.mu[state] = (result.x[3:] + np.pi) % (2 * np.pi) - np.pi
        diagnostics.append({'state': state, 'angular_mass': float(mass), 'ok': ok and improved, 'optimizer_success': bool(result.success), 'message': str(result.message), 'iterations': int(result.nit), 'projected_gradient': gradnorm, 'Q_gain_per_angular_observation': float(old_value - value), 'accepted_state_update': improved, 'concentration_limit': boundary})
    return (new, diagnostics)

def save_parameters(model, path, *, diagnostics=None):
    """Exclusive .npz + .json write. Caller supplies a new path; no pickle."""
    path = Path(path)
    if path.suffix != '.npz':
        raise ValueError('Parameter path must end in .npz')
    metadata_path = path.with_suffix('.json')
    if path.exists() or metadata_path.exists():
        raise FileExistsError(path)
    with path.open('xb') as out:
        np.savez(out, **{name: getattr(model, name) for name in _SHAPES})
    _write_json(metadata_path, {'schema': SCHEMA, 'metadata': model.metadata, 'diagnostics': diagnostics})
    return path

def load_parameters(path):
    """Read a checkpoint/export NPZ; upstream text is handled by load_published."""
    path = Path(path)
    metadata = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    if metadata['schema'] != SCHEMA:
        raise ValueError('Unknown Torus parameter schema')
    with np.load(path, allow_pickle=False) as archive:
        return TorusParameters(**{name: archive[name] for name in _SHAPES}, metadata=metadata['metadata'])

@dataclass
class FitResult:
    parameters: TorusParameters
    diagnostics: dict

    @property
    def converged(self):
        return bool(self.diagnostics['converged'])

def fit(records, initial=None, *, record_protein_ids, fitting_protein_ids, expected_training_proteins=None, max_iter=200, relative_tolerance=1e-07, parameter_tolerance=0.0001, patience=3, mstep_maxiter=300, mstep_gtol=1e-07, max_kappa=10000.0, rtol=2e-10, checkpoint_dir=None, callback=None, provenance=None):
    original_records = list(records)
    ids = list(record_protein_ids)
    allowed = list(fitting_protein_ids)
    if not original_records or len(ids) != len(original_records) or len(set(allowed)) != len(allowed):
        raise ValueError('Records/protein IDs/unique fitting manifest do not agree')
    if expected_training_proteins is not None and len(allowed) != expected_training_proteins:
        raise ValueError(f'Expected exactly {expected_training_proteins} fitting proteins')
    if set(ids) - set(allowed):
        raise ValueError('A record belongs to a protein outside the fitting manifest')
    for index, (record, protein_id) in enumerate(zip(original_records, ids)):
        if 'protein_id' in record and record['protein_id'] != protein_id:
            raise ValueError(f'record[{index}] protein_id conflicts with record_protein_ids')
    prepared = [_record(r) for r in original_records]
    for record, protein_id in zip(prepared, ids):
        record['protein_id'] = protein_id
    covered = {pid for pid, r in zip(ids, prepared) if r['weight'] > 0}
    if covered != set(allowed):
        raise ValueError('Every fitting protein must have positive-weight data')
    if not isinstance(max_iter, int) or max_iter < 1 or patience < 1 or (relative_tolerance <= 0) or (parameter_tolerance <= 0) or (mstep_maxiter < 1) or (mstep_gtol <= 0) or (not np.isfinite(max_kappa)) or (max_kappa <= 0):
        raise ValueError('Invalid fit convergence settings')
    model = load_published() if initial is None else initial.copy()
    if 'adaptation' in model.metadata and set(model.metadata.get('fitting_protein_ids', [])) != set(allowed):
        raise ValueError('Adapted initialization used a different fitting manifest')
    if np.any(np.abs(model.kappa) >= max_kappa):
        raise ValueError('Initial concentration reaches max_kappa')
    directory = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=False)
    settings = {'max_iter': max_iter, 'relative_tolerance': relative_tolerance, 'parameter_tolerance': parameter_tolerance, 'patience': patience, 'mstep_maxiter': mstep_maxiter, 'mstep_gtol': mstep_gtol, 'max_kappa': max_kappa, 'quadrature_rtol': rtol}
    started = time.monotonic()
    cpu_started = time.process_time()
    diagnostics = {'converged': False, 'status': 'initialized', 'iterations': [], 'settings': settings, 'fitting_protein_ids': allowed, 'record_protein_ids': ids, 'records': len(prepared), 'identity_policy': 'embedded_id_must_equal_external; external_fills_absent', 'weight_sum': float(sum((r['weight'] for r in prepared))), 'weighted_residues': float(sum((r['weight'] * len(r['sequence']) for r in prepared))), 'objective': 'weighted_joint_observed_data_log_likelihood', 'ss_update': 'unidentifiable_without_SS_observations; retained', 'method': 'deterministic_Baum_Welch_full_original_family'}
    import scipy
    diagnostics['environment'] = {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__, 'platform': platform.platform(), 'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'slurm_step_id': os.environ.get('SLURM_STEP_ID')}
    diagnostics['provenance'] = copy.deepcopy(provenance or {})
    model.metadata.update({'origin': 'fitted', 'adaptation': diagnostics['method'], 'fitting_protein_ids': allowed, 'training_only': True, 'converged': False, 'settings': settings, 'provenance': copy.deepcopy(provenance or {})})
    stable = 0

    def publish(iteration):
        diagnostics['wall_seconds'] = time.monotonic() - started
        diagnostics['cpu_seconds'] = time.process_time() - cpu_started
        if directory is not None:
            save_parameters(model, directory / f'iteration_{iteration:05d}.npz', diagnostics=diagnostics)
    current_ll, stats = _expectation(model, prepared, rtol)
    diagnostics['initial_log_likelihood'] = current_ll
    publish(0)
    for iteration in range(1, max_iter + 1):
        candidate, optimizers = _maximization(model, stats, rtol=rtol, mstep_maxiter=mstep_maxiter, mstep_gtol=mstep_gtol, max_kappa=max_kappa)
        candidate_ll, candidate_stats = _expectation(candidate, prepared, rtol)
        gain = candidate_ll - current_ll
        monotonic_slack = 20 * rtol * max(1.0, diagnostics['weighted_residues'])
        accepted = bool(np.isfinite(candidate_ll) and gain >= -monotonic_slack)
        change = max((float(np.max(np.abs(getattr(candidate, n) - getattr(model, n)))) for n in ('start', 'transition', 'aa', 'cis')))
        angle_change = float(np.max(np.abs((candidate.mu - model.mu + np.pi) % (2 * np.pi) - np.pi)))
        concentration_change = float(np.max(np.abs(candidate.kappa - model.kappa) / (1 + np.abs(model.kappa))))
        change = max(change, angle_change, concentration_change)
        all_ok = all((o['ok'] for o in optimizers))
        relative_gain = gain / max(1.0, abs(current_ll))
        entry = {'iteration': iteration, 'log_likelihood': candidate_ll, 'gain': gain, 'relative_gain': relative_gain, 'parameter_change': change, 'accepted': accepted, 'all_angular_msteps_converged': all_ok, 'angular_msteps': optimizers}
        diagnostics['iterations'].append(entry)
        if accepted:
            model, current_ll, stats = (candidate, candidate_ll, candidate_stats)
        else:
            diagnostics['status'] = 'likelihood_decrease_rejected'
        if accepted and all_ok and (-monotonic_slack <= gain) and (relative_gain <= relative_tolerance) and (change <= parameter_tolerance):
            stable += 1
        else:
            stable = 0
        if stable >= patience:
            diagnostics.update(converged=True, status='converged')
        elif accepted:
            diagnostics['status'] = 'running' if iteration < max_iter else 'maximum_iterations'
        diagnostics['final_log_likelihood'] = current_ll
        model.metadata.update(converged=diagnostics['converged'], fit_status=diagnostics['status'])
        publish(iteration)
        if callback is not None and callback(copy.deepcopy(diagnostics)) is False:
            if not diagnostics['converged']:
                diagnostics['status'] = 'callback_stopped'
            break
        if not accepted or diagnostics['converged']:
            break
    model.metadata.update(converged=diagnostics['converged'], fit_status=diagnostics['status'])
    diagnostics['final_log_likelihood'] = current_ll
    diagnostics['wall_seconds'] = time.monotonic() - started
    diagnostics['cpu_seconds'] = time.process_time() - cpu_started
    if directory is not None:
        save_parameters(model, directory / 'final_checkpoint.npz', diagnostics=diagnostics)
    return FitResult(model, diagnostics)
adapt = fit

def _stationary(transition):
    """A normalized stationary distribution, including reducible chains."""
    matrix = np.vstack((transition.T - np.eye(STATES), np.ones(STATES)))
    rhs = np.r_[np.zeros(STATES), 1.0]
    from scipy.optimize import lsq_linear
    solution = lsq_linear(matrix, rhs, bounds=(0, np.inf), tol=1e-13, max_iter=2000, lsmr_tol=1e-13)
    p = np.maximum(solution.x, 0)
    p /= p.sum()
    if not solution.success or np.max(np.abs(p @ transition - p)) > 1e-08:
        raise ArithmeticError('Could not obtain a stationary distribution')
    return p

def _envelope(k, logz, *, grid_size=16384):
    if grid_size < 1024:
        raise ValueError('Envelope grid must have at least 1024 points')
    k1, k2, k3 = k

    def logtarget(y):
        radius = np.hypot(k1 - k3 * np.cos(y), k3 * np.sin(y))
        return math.log(2 * np.pi) + _log_i0(radius) + k2 * np.cos(y) - logz
    coarse = np.linspace(0, np.pi, 257)
    index = int(np.argmax(logtarget(coarse)))
    lo, hi = (coarse[max(0, index - 1)], coarse[min(256, index + 1)])
    optimization = minimize_scalar(lambda x: -float(logtarget(x)), bounds=(lo, hi), method='bounded', options={'xatol': 1e-12})
    modes = [0.0, np.pi, float(optimization.x)]
    mode = max(modes, key=lambda x: float(logtarget(x)))
    h = 0.0001 / np.sqrt(1 + np.sum(np.abs(k)))
    curvature = max(1e-06, -(float(logtarget(mode + h)) - 2 * float(logtarget(mode)) + float(logtarget(mode - h))) / (h * h))
    env_k = np.minimum(250.0, [curvature, curvature, max(0.1, curvature / 8), max(0.1, curvature / 8)])
    env_mu = np.asarray([mode, -mode, mode, -mode])
    prop = np.asarray([0.45, 0.45, 0.05, 0.05])
    grid = np.linspace(-np.pi, np.pi, grid_size, endpoint=False)
    proposal = logsumexp(_logp(prop)[None, :] + env_k * np.cos(grid[:, None] - env_mu) - _log_i0(env_k) - math.log(2 * np.pi), axis=1)
    exact_ratio = logtarget(grid) - proposal
    radius = np.hypot(k1 - k3 * np.cos(grid), k3 * np.sin(grid))
    upstream_target = logtarget(grid).copy()
    select = radius >= 300
    upstream_target[select] = -logz + 0.5 * np.log(2 * np.pi / radius[select]) + radius[select] + k2 * np.cos(grid[select])
    lipschitz = float(abs(k2) + abs(k3) + np.max(env_k))
    margin = lipschitz * np.pi / grid_size
    bound = float(max(np.max(exact_ratio), np.max(upstream_target - proposal)) + margin + 1e-08)
    return {'kappa': env_k, 'mu': env_mu, 'proportion': prop, 'log_scale': bound, 'certificate': {'grid_size': grid_size, 'log_ratio_derivative_bound': lipschitz, 'continuous_domain_margin': margin, 'roundoff_margin': 1e-08, 'expected_proposals_bound': float(np.exp(min(bound, 700)))}}

def export_upstream(model, path, *, require_converged=True, rtol=2e-10, envelope_grid_size=16384):
    if require_converged and 'adaptation' in model.metadata and (not model.metadata.get('converged', False)):
        raise ValueError('Adaptation has not converged; refuse production export')
    path = Path(path)
    metadata_path = path.with_suffix(path.suffix + '.json')
    if path.exists() or metadata_path.exists():
        raise FileExistsError(path)
    zs, errors, envelopes = ([], [], [])
    for k in model.kappa:
        z, _, error = normalizer(k, rtol=rtol)
        zs.append(z)
        errors.append(error)
        envelopes.append(_envelope(k, z, grid_size=envelope_grid_size))
    arrays = {_LABELS[name]: getattr(model, name) for name in _SHAPES}
    arrays.update({'DISCRETE_HIDDEN_DOMINANT-EIGENVECTOR': _stationary(model.transition), 'TORUS_TORUS_LOGNORMCONST': np.asarray(zs), 'TORUS_TORUS_SCALE-ENVELOPE': np.asarray([e['log_scale'] for e in envelopes]), 'TORUS_TORUS_KAPPA-ENVELOPE': np.asarray([e['kappa'] for e in envelopes]), 'TORUS_TORUS_MU-ENVELOPE': np.asarray([e['mu'] for e in envelopes]), 'TORUS_TORUS_PROPORTION-ENVELOPE': np.asarray([e['proportion'] for e in envelopes])})
    with path.open('x', encoding='ascii', newline='\n') as out:
        for label, value in sorted(arrays.items()):
            rows = np.atleast_2d(value)
            out.write(f'#DOUBLE_{rows.shape[0]}x{rows.shape[1]}_{label}\n')
            np.savetxt(out, rows, fmt='%.17e')
            out.write('\n')
    k1, k2, k3 = model.kappa.T
    native_safe = (k1 - np.abs(k3) > 1e-05) & (k1 + np.abs(k3) < 300)
    compatibility = {'unmodified_upstream_exact_sampling_safe_states': np.flatnonzero(native_safe).tolist(), 'controlled_bridge_required_states': np.flatnonzero(~native_safe).tolist(), 'upstream_density_recomputes_normalizer': True, 'controlled_bridge_uses_exact_angular_node_without_upstream_approximation': True}
    _write_json(metadata_path, {'schema': SCHEMA, 'metadata': model.metadata, 'quadrature_rtol': rtol, 'normalizer_relative_error_estimates': errors, 'envelope_certificates': [e['certificate'] for e in envelopes], 'compatibility': compatibility})
    return {'parameters': str(path), 'metadata': str(metadata_path), 'compatibility': compatibility}

def native_build_command(upstream_source, upstream_build, output, *, compiler='g++'):
    return torus_build_command(upstream_source, upstream_build, output, compiler=compiler)

def sample_native(model, sequence, count, seed, output_dir, *, binary, engine='controlled', require_converged=True, probe_angles=None):
    if not sequence or any((a not in ALPHABET for a in sequence)):
        raise ValueError('Expected canonical amino acid sequence')
    if isinstance(count, bool) or int(count) != count or count <= 0:
        raise ValueError('count must be a positive integer')
    if isinstance(seed, bool) or int(seed) != seed or (not 0 <= seed <= 2 ** 32 - 1):
        raise ValueError('seed must be a uint32')
    if engine not in ('controlled', 'upstream'):
        raise ValueError('Unknown native engine')
    directory = Path(output_dir).absolute()
    directory.mkdir(parents=True, exist_ok=False)
    exported = export_upstream(model, directory / 'sampling_parameters.txt', require_converged=require_converged)
    if engine == 'upstream' and exported['compatibility']['controlled_bridge_required_states']:
        raise ValueError('Unmodified upstream sampler has known support restrictions; use controlled')
    command = [str(binary), '--parameters', exported['parameters'], '--sequence', sequence, '--count', str(int(count)), '--seed', str(int(seed)), '--out-prefix', str(directory / 'samples'), '--engine', engine]
    if probe_angles is not None:
        probes = np.asarray(probe_angles, float)
        if probes.ndim != 2 or probes.shape[1] != 2 or (not len(probes)) or (not np.isfinite(probes).all()):
            raise ValueError('probe_angles must be finite nonempty [N,2]')
        with (directory / 'probe_angles.txt').open('x', encoding='ascii') as out:
            np.savetxt(out, probes, fmt='%.17e')
        command += ['--probe-angles', str(directory / 'probe_angles.txt')]
    started = time.monotonic()
    with (directory / 'native.log').open('x', encoding='utf-8') as log:
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    _write_json(directory / 'invocation.json', {'argv': command, 'returncode': process.returncode, 'wall_seconds': time.monotonic() - started, 'export': exported})
    if process.returncode != 0:
        raise RuntimeError(f"Native sampler failed; inspect {directory / 'native.log'}")
    metadata = json.loads((directory / 'samples.json').read_text(encoding='utf-8'))
    if not metadata.get('complete'):
        raise RuntimeError('Native output has no successful completion marker')
    result = {'metadata': metadata, **{name: directory / ('samples_' + name + '.npy') for name in ('ca', 'backbone', 'angles', 'cis', 'hidden', 'ss', 'mask', 'cis_mask')}}
    if probe_angles is not None:
        result['probe'] = directory / 'samples_probe.npy'
    return result
