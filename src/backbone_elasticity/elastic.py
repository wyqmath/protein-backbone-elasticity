"""Conditional circular elastic models, with densities relative to dτ.

Raw beta order is a0,b0,c0,d0,a1,b1,c2,d2. The last two terms use
x_left*x_right for linear8 and x_right**2 for anisotropic models.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

MODELS = ('local4', 'product6', 'sum6', 'min6', 'linear8', 'aniso8_free', 'aniso8_psd')
PARAMETERS = ('a0', 'b0', 'c0', 'd0', 'a1', 'b1', 'c2', 'd2')
LAMBDA = 1e-4


def harmonics(tau):
    t = np.asarray(tau, dtype=float)
    return np.stack((np.cos(t), np.sin(t), np.cos(2*t), np.sin(2*t)), axis=-1)


def circle(order=1024):
    """Midpoint grid on [-pi,pi), with four circular harmonics."""
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)) or order < 32:
        raise ValueError('Circle order must be an integer >=32')
    grid = -np.pi + (np.arange(order)+.5)*(2*np.pi/order)
    return grid, harmonics(grid)


def _rows(x_left, x_right):
    left, right = np.asarray(x_left, float), np.asarray(x_right, float)
    if (left.ndim != 1 or right.shape != left.shape or not np.isfinite(left).all()
            or not np.isfinite(right).all() or np.any((left < 0) | (left > 1))
            or np.any((right < 0) | (right > 1))):
        raise ValueError('Use finite equal-length one-dimensional bends divided by pi in [0,1]')
    return left, right


def _torsions(tau, n):
    if tau is None:
        return None
    t = np.asarray(tau, float)
    if t.shape != (n,) or not np.isfinite(t).all() or np.any(abs(t) > np.pi+1e-8):
        raise ValueError('Use one finite torsion in [-pi,pi] radians per row')
    return t


def features(x_left, x_right, model):
    """Return [rows,4,parameters] raw coefficient design."""
    if model not in MODELS:
        raise ValueError('Unknown elastic model: '+str(model))
    left, right = _rows(x_left, x_right)
    p = 4 if model == 'local4' else 6 if model in ('product6', 'sum6', 'min6') else 8
    design = np.zeros((len(left), 4, p))
    design[:, :4, :4] = np.eye(4)
    if p >= 6:
        summary = left+right if model == 'sum6' else np.minimum(left, right) if model == 'min6' else left*right
        design[:, 0, 4] = summary
        design[:, 1, 5] = summary
    if p == 8:
        shape = left*right if model == 'linear8' else right**2
        design[:, 2, 6] = shape
        design[:, 3, 7] = shape
    return design


def coefficients(fitted, x_left, x_right):
    design = features(x_left, x_right, fitted['model'])
    beta = np.asarray(fitted['beta'], float)
    if beta.shape != (design.shape[-1],) or not np.isfinite(beta).all():
        raise ValueError('Saved elastic parameter shape/values differ')
    return np.einsum('nkp,p->nk', design, beta)


def psd_margin(beta, gradient=False):
    """Smallest eigenvalue of [[a1,-2*d2],[-2*d2,a1+4*c2]]."""
    b = np.asarray(beta, float)
    if b.shape != (8,) or not np.isfinite(b).all():
        raise ValueError('PSD model has exactly eight finite raw coefficients')
    radius = float(np.hypot(b[6], b[7]))
    value = float(b[4]+2*b[6]-2*radius)
    if not gradient:
        return value
    g = np.zeros(8)
    g[4], g[6] = 1., 2.
    if radius > 0:
        g[6] -= 2*b[6]/radius
        g[7] = -2*b[7]/radius
    return value, g


def stiffness(beta):
    b = np.asarray(beta, float)
    if b.shape != (8,) or not np.isfinite(b).all():
        raise ValueError('Stiffness requires eight finite raw coefficients')
    return np.array(((b[4], -2*b[7]), (-2*b[7], b[4]+4*b[6])))


def predict(fitted, x_left, x_right, *, order=1024, tau=None, sequence=None,
            window_index=None, device='cpu'):
    """Return grid[Q], midpoint mass[N,Q], and observed density nll[N] or None.

    Density per radian equals mass/(2*pi/order). Bends are one-dimensional
    arrays divided by pi; tau is in radians. Chain models need complete
    sequence string(s) and one zero-based four-Cα window_index per row.
    """
    if fitted['model'] in ('state2_local', 'state2_chain'):
        from .two_state import predict as predict_states
        return predict_states(fitted, x_left, x_right, order=order, tau=tau,
                              sequence=sequence, window_index=window_index, device=device)
    grid, trig = circle(order)
    cf = coefficients(fitted, x_left, x_right)
    actual = _torsions(tau, len(cf))
    mass = np.empty((len(cf), order))
    nll = None if actual is None else np.empty(len(cf))
    if str(device) == 'cpu':
        for start in range(0, len(cf), 1024):
            stop = min(start+1024, len(cf))
            score = cf[start:stop] @ trig.T
            log_z = logsumexp(score, axis=1)
            mass[start:stop] = np.exp(score-log_z[:, None])
            if nll is not None:
                nll[start:stop] = log_z+np.log(2*np.pi/order)-np.sum(cf[start:stop]*harmonics(actual[start:stop]), axis=1)
    else:
        import torch
        basis = torch.as_tensor(trig.T.copy(), dtype=torch.float64, device=device)
        with torch.inference_mode():
            for start in range(0, len(cf), 1024):
                stop = min(start+1024, len(cf))
                value = torch.as_tensor(cf[start:stop], dtype=torch.float64, device=device)
                score = value @ basis
                log_z = torch.logsumexp(score, dim=1)
                mass[start:stop] = torch.exp(score-log_z[:, None]).cpu().numpy()
                if nll is not None:
                    observed = torch.as_tensor(harmonics(actual[start:stop]), dtype=torch.float64, device=device)
                    nll[start:stop] = (log_z+np.log(2*np.pi/order)-(value*observed).sum(-1)).cpu().numpy()
    return dict(grid=grid, mass=mass, nll=nll)


def probabilities(fitted, x_left, x_right, order=1024, device='cpu'):
    """Return midpoint masses [rows,order]."""
    return predict(fitted, x_left, x_right, order=order, device=device)['mass']
