"""Two-state torsion densities retaining bend constants and angular partitions."""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from . import elastic
from .sequence_prior import ALPHABET, IsingPairs

MODELS = ('state2_local', 'state2_chain')
LAMBDA = 1e-4


def state_parameters(raw):
    """Decode two Cholesky stiffnesses and the relative quadratic bend energy."""
    if type(raw).__module__.startswith('torch'):
        import torch
        states = raw[:16].reshape(2, 8)
        l11, l21, l22 = torch.exp(states[:, 5]), states[:, 6], torch.exp(states[:, 7])
        a1 = l11*l11
        c2, d2 = (l21*l21+l22*l22-a1)/4, -l11*l21/2
        beta = torch.stack((states[:, 0], states[:, 1], states[:, 2], states[:, 3],
                            a1, states[:, 4], c2, d2), dim=1)
    else:
        raw = np.asarray(raw, float)
        states = raw[:16].reshape(2, 8)
        l11, l21, l22 = np.exp(states[:, 5]), states[:, 6], np.exp(states[:, 7])
        a1 = l11*l11
        c2, d2 = (l21*l21+l22*l22-a1)/4, -l11*l21/2
        beta = np.stack((states[:, 0], states[:, 1], states[:, 2], states[:, 3],
                         a1, states[:, 4], c2, d2), axis=1)
    return beta, raw[16:19]


def angular_terms(raw, x, y, log_pair, basis, actual=None):
    """Local edge partition, including state-dependent bend constants."""
    if type(raw).__module__.startswith('torch'):
        return _torch_angular_terms(raw, x, y, log_pair, basis, actual)
    beta, relative_bend = state_parameters(raw)
    r = x*y
    eta = beta[None, :, :4]+np.stack((r[:, None]*beta[None, :, 4],
        r[:, None]*beta[None, :, 5], y[:, None]**2*beta[None, :, 6],
        y[:, None]**2*beta[None, :, 7]), axis=-1)
    constant = x[:, None]**2*beta[None, :, 4]/2 + y[:, None]**2*(beta[None, :, 4]+2*beta[None, :, 6])/2
    delta_left = relative_bend[0]+relative_bend[1]*x+relative_bend[2]*x*x
    delta_right = relative_bend[0]+relative_bend[1]*y+relative_bend[2]*y*y
    left = np.stack((np.zeros_like(x), delta_left), axis=1)
    right = np.stack((np.zeros_like(y), delta_right), axis=1)
    edge_energy = left[:, :, None]+right[:, None, :]+constant[:, None, :]
    log_base = logsumexp(log_pair-edge_energy, axis=1)
    values = eta @ basis.T
    log_z = logsumexp(values, axis=2)+np.log(2*np.pi/basis.shape[0])
    normalizer = logsumexp(log_base+log_z, axis=1)
    answer = dict(eta=eta, edge_energy=edge_energy, log_base=log_base,
                  log_z=log_z, normalizer=normalizer, values=values)
    if actual is not None:
        actual_energy = (eta*actual[:, None, :]).sum(-1)
        answer['nll'] = normalizer-logsumexp(log_base+actual_energy, axis=1)
    return answer


def _torch_angular_terms(raw, x, y, log_pair, basis, actual=None):
    import torch
    beta, relative_bend = state_parameters(raw)
    r = x*y
    eta = beta[None, :, :4]+torch.stack((r[:, None]*beta[None, :, 4],
        r[:, None]*beta[None, :, 5], y[:, None]**2*beta[None, :, 6],
        y[:, None]**2*beta[None, :, 7]), dim=-1)
    constant = x[:, None]**2*beta[None, :, 4]/2 + y[:, None]**2*(beta[None, :, 4]+2*beta[None, :, 6])/2
    delta_left = relative_bend[0]+relative_bend[1]*x+relative_bend[2]*x*x
    delta_right = relative_bend[0]+relative_bend[1]*y+relative_bend[2]*y*y
    left = torch.stack((torch.zeros_like(x), delta_left), dim=1)
    right = torch.stack((torch.zeros_like(y), delta_right), dim=1)
    edge_energy = left[:, :, None]+right[:, None, :]+constant[:, None, :]
    log_base = torch.logsumexp(log_pair-edge_energy, dim=1)
    values = eta @ basis.T
    log_z = torch.logsumexp(values, dim=2)+np.log(2*np.pi/basis.shape[0])
    normalizer = torch.logsumexp(log_base+log_z, dim=1)
    answer = dict(eta=eta, edge_energy=edge_energy, log_base=log_base,
                  log_z=log_z, normalizer=normalizer, values=values)
    if actual is not None:
        actual_energy = (eta*actual[:, None, :]).sum(-1)
        answer['nll'] = normalizer-torch.logsumexp(log_base+actual_energy, dim=1)
    return answer


def _sequence_rows(sequence, window_index, n):
    import operator
    if sequence is None:
        raise ValueError('state2_chain requires complete sequence(s)')
    if isinstance(sequence, str):
        sequences = (sequence,)*n
        if window_index is None and n == len(sequence)-3:
            window_index = np.arange(n)
    else:
        sequences = tuple(sequence)
    if window_index is None:
        raise ValueError('Supply a zero-based window_index for every row')
    indices = tuple(window_index)
    if len(sequences) != n or len(indices) != n:
        raise ValueError('Sequences and window indices must match the number of rows')
    integral = []
    for seq, index in zip(sequences, indices):
        if not isinstance(seq, str):
            raise TypeError('Each row needs a complete sequence string')
        if isinstance(index, (bool, np.bool_)):
            raise TypeError('Boolean window_index is not a residue index')
        index = operator.index(index)
        if not 0 <= index < len(seq)-3:
            raise ValueError('Four-C-alpha window outside complete sequence')
        integral.append(index)
    return sequences, tuple(integral)


def _raw(fitted):
    model = fitted['model']
    if model not in MODELS:
        raise ValueError('Unknown two-state model: '+str(model))
    raw = np.asarray(fitted['raw'], float)
    size = 20 if model == 'state2_local' else 40
    if raw.shape != (size,) or not np.isfinite(raw).all():
        raise ValueError('Saved two-state raw parameter shape/values differ')
    return raw


def predict(fitted, x_left, x_right, *, order=1024, tau=None, sequence=None,
            window_index=None, device='cpu'):
    """Return midpoint masses and posterior right-state weights [N,2].

    State axes are spin_minus, spin_plus. Weights include both the relative
    bend energy and each state's angular partition, conditional on the full
    sequence-only Ising prior. Density nll uses the observed tau in radians.
    """
    x, y = elastic._rows(x_left, x_right)
    actual = elastic._torsions(tau, len(x))
    grid, basis = elastic.circle(order)
    raw = _raw(fitted)
    if fitted['model'] == 'state2_chain':
        sequences, indices = _sequence_rows(sequence, window_index, len(x))
        log_pair = IsingPairs(sequences, indices).evaluate(raw[19:39], raw[39], with_jac=False)[0]
    else:
        h = float(raw[19])
        node = np.array([-h, h])-np.logaddexp(-h, h)
        log_pair = np.broadcast_to(node[:, None]+node[None, :], (len(x), 2, 2))
    mass = np.empty((len(x), order))
    weights = np.empty((len(x), 2))
    nll = None if actual is None else np.empty(len(x))
    for start in range(0, len(x), 512):
        stop = min(start+512, len(x))
        observed = None if actual is None else elastic.harmonics(actual[start:stop])
        if str(device) == 'cpu':
            terms = angular_terms(raw, x[start:stop], y[start:stop], log_pair[start:stop], basis, observed)
            log_density = logsumexp(terms['log_base'][:, :, None]+terms['values'], axis=1)-terms['normalizer'][:, None]
            mass[start:stop] = np.exp(log_density)*(2*np.pi/order)
            weights[start:stop] = np.exp(terms['log_base']+terms['log_z']-terms['normalizer'][:, None])
            if nll is not None:
                nll[start:stop] = terms['nll']
        else:
            import torch
            def tensor(value):
                return torch.tensor(value, dtype=torch.float64, device=device)
            with torch.inference_mode():
                terms = angular_terms(tensor(raw), tensor(x[start:stop]), tensor(y[start:stop]),
                    tensor(log_pair[start:stop]), tensor(basis), None if observed is None else tensor(observed))
                log_density = torch.logsumexp(terms['log_base'][:, :, None]+terms['values'], dim=1)-terms['normalizer'][:, None]
                mass[start:stop] = (torch.exp(log_density)*(2*np.pi/order)).cpu().numpy()
                weights[start:stop] = torch.softmax(terms['log_base']+terms['log_z'], dim=1).cpu().numpy()
                if nll is not None:
                    nll[start:stop] = terms['nll'].cpu().numpy()
    return dict(grid=grid, mass=mass, nll=nll, state_weight=weights)


def component_raw(beta):
    """Map eight harmonic coefficients to one positive-definite raw component."""
    b = np.asarray(beta, float)
    stiffness = elastic.stiffness(b)
    eigen, vectors = np.linalg.eigh(stiffness)
    stiffness = (vectors*np.maximum(eigen, 1e-3)) @ vectors.T
    lower = np.linalg.cholesky(stiffness)
    return [*b[:4], b[5], float(np.log(lower[0, 0])), float(lower[1, 0]), float(np.log(lower[1, 1]))]


def parameter_bounds(kind):
    if kind not in MODELS:
        raise ValueError(kind)
    bounds = [(-100, 100)]*4+[(-250, 250), (-4, 4), (-50, 50), (-4, 4)]
    return bounds*2+[(-500, 500)]*3+([(-4, 4)] if kind == 'state2_local' else [(-4, 4)]*20+[(0, 3)])
