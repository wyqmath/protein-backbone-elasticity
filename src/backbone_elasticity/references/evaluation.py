"""Array-only CPU comparisons: continuous FB5 density and common 36-bin losses."""
from __future__ import annotations
from collections import OrderedDict
from copy import deepcopy
import numpy as np
from scipy.special import logsumexp
from . import fb5

MODES = ('full_standardized', 'full_native', 'common_standardized', 'common_native')

MOMENTS = ('helix', 'x', 'y', 'cosine', 'sine', 'negative', 'positive', 'negative_cosine', 'negative_sine', 'positive_cosine', 'positive_sine')

METRICS = ('nll', 'tv', 'direction_absolute_error', 'helix_absolute_error', 'circular_R_absolute_error', 'sign_moment_error', 'within_sign_R_overlap_error', 'concentration_overlap_mass', 'negative_observed', 'negative_predicted', 'helix_observed', 'helix_predicted', 'circular_R_observed', 'circular_R_predicted', 'x_observed', 'x_predicted', 'y_observed', 'y_predicted', 'x_absolute_error', 'y_absolute_error')

def split_edges(specification):
    edges = {}
    for axis in ('left', 'right'):
        coarse = np.asarray(specification['edges'][axis], dtype=np.float64)
        if coarse.shape != (6,) or not np.isfinite(coarse).all() or coarse[0] != 0 or (coarse[-1] != 1) or np.any(np.diff(coarse) <= 0):
            raise ValueError('Invalid frozen five-interval ' + axis + ' edges')
        fine = np.empty(11, dtype=np.float64)
        fine[::2] = coarse
        fine[1::2] = (coarse[:-1] + coarse[1:]) / 2
        edges[axis] = fine
    return edges

def cells_of(x, y, edges):
    """Half-open intervals, right side at a shared edge; include outer 1."""
    ix = np.searchsorted(edges['left'], x, side='right') - 1
    iy = np.searchsorted(edges['right'], y, side='right') - 1
    return np.minimum(ix, 9) * 10 + np.minimum(iy, 9)

def coarse_index():
    fine = np.arange(100)
    return fine // 10 // 2 * 5 + fine % 10 // 2

def sum_coarse(values):
    result = np.zeros((25,) + values.shape[1:], dtype=np.float64)
    np.add.at(result, coarse_index(), values)
    return result

def bin_index(tau):
    return np.clip(np.searchsorted(np.linspace(-np.pi, np.pi, 37), tau, side='right') - 1, 0, 35)

def empirical(data):
    fine, weight, tau = (data['fine'], data['weight'], data['tau'])
    mass = np.bincount(fine, weights=weight, minlength=100)
    joint = np.zeros((100, 36), dtype=np.float64)
    np.add.at(joint, (fine, bin_index(tau)), weight)
    negative = (tau < 0).astype(np.float64)
    positive = 1 - negative
    values = (data['h'], data['x_left'], data['x_right'], np.cos(tau), np.sin(tau), negative, positive, negative * np.cos(tau), negative * np.sin(tau), positive * np.cos(tau), positive * np.sin(tau))
    sums = np.column_stack([np.bincount(fine, weights=weight * v, minlength=100) for v in values])
    return dict(mass=mass, joint=joint, sums=sums, row_count=np.bincount(fine, minlength=100))

def distributions(observed, prediction, native, support, standardized, batch=None):
    """Return coarse conditional distributions and strict target coverage."""
    target_mass = observed['mass'] * support
    total = float(target_mass.sum())
    obs_joint = sum_coarse(observed['joint'] * support[:, None])
    obs_sums = sum_coarse(observed['sums'] * support[:, None])
    coarse_mass = sum_coarse(target_mass)
    observed_prob = np.divide(obs_joint, coarse_mass[:, None], out=np.zeros_like(obs_joint), where=coarse_mass[:, None] > 0)
    observed_moments = np.divide(obs_sums, coarse_mass[:, None], out=np.zeros_like(obs_sums), where=coarse_mass[:, None] > 0)
    if not native:
        joint = sum_coarse(prediction['joint'] * support[:, None])
        sums = sum_coarse(prediction['sums'] * support[:, None])
        probability = np.divide(joint, coarse_mass[:, None], out=np.zeros_like(joint), where=coarse_mass[:, None] > 0)
        moments = np.divide(sums, coarse_mass[:, None], out=np.zeros_like(sums), where=coarse_mass[:, None] > 0)
        supported_cell = coarse_mass > 0
        supported_mass = total
        covered = target_mass > 0
        native_n = np.full(25, np.nan)
        prior_fraction = np.zeros(25)
        weight_ess = np.full(25, np.nan)
        zero_bins = np.full(25, np.nan)
        zero_bin_observed_mass = np.full(25, np.nan)
    else:
        selector = slice(None) if batch is None else slice(batch, batch + 1)
        n = prediction['mass'][selector].sum(axis=0)
        counts = prediction['counts'][selector].sum(axis=0)
        sums = prediction['sums'][selector].sum(axis=0)
        covered = n > 0
        native_n = sum_coarse(n * support)
        raw_coarse_counts = sum_coarse(counts * support[:, None])
        zero_bins = np.sum(raw_coarse_counts == 0, axis=1)
        zero_bin_observed_mass = np.sum(observed_prob * (raw_coarse_counts == 0), axis=1)
        fine_probability = (counts + 0.5) / (n[:, None] + 18)
        if standardized:
            missing_mass = sum_coarse(target_mass * ~covered)
            supported_cell = (coarse_mass > 0) & (missing_mass == 0)
            supported_mass = float(target_mass[covered].sum())
            fine_moments = np.divide(sums, n[:, None], out=np.zeros_like(sums), where=n[:, None] > 0)
            probability = sum_coarse(fine_probability * target_mass[:, None])
            moments = sum_coarse(fine_moments * target_mass[:, None])
            probability = np.divide(probability, coarse_mass[:, None], out=np.zeros_like(probability), where=coarse_mass[:, None] > 0)
            moments = np.divide(moments, coarse_mass[:, None], out=np.zeros_like(moments), where=coarse_mass[:, None] > 0)
            prior_fraction = sum_coarse(target_mass * (18 / (n + 18)))
            prior_fraction = np.divide(prior_fraction, coarse_mass, out=np.zeros(25), where=coarse_mass > 0)
            squared_weight_mass = sum_coarse(np.divide(target_mass ** 2, n, out=np.zeros(100), where=n > 0))
            weight_ess = np.divide(coarse_mass ** 2, squared_weight_mass, out=np.zeros(25), where=squared_weight_mass > 0)
        else:
            native_joint = sum_coarse(fine_probability * (n * support)[:, None])
            native_sums = sum_coarse(sums * support[:, None])
            supported_cell = (coarse_mass > 0) & (native_n > 0)
            supported_mass = float(coarse_mass[supported_cell].sum())
            probability = np.divide(native_joint, native_n[:, None], out=np.zeros_like(native_joint), where=native_n[:, None] > 0)
            moments = np.divide(native_sums, native_n[:, None], out=np.zeros_like(native_sums), where=native_n[:, None] > 0)
            prior_fraction = sum_coarse(n * support * (18 / (n + 18)))
            prior_fraction = np.divide(prior_fraction, native_n, out=np.zeros(25), where=native_n > 0)
            weight_ess = native_n.copy()
    probability[~supported_cell] = np.nan
    moments[~supported_cell] = np.nan
    weights = coarse_mass / total if total > 0 else np.zeros(25)
    coverage = supported_mass / total if total > 0 else 0.0
    return dict(observed_prob=observed_prob, predicted_prob=probability, observed_moments=observed_moments, predicted_moments=moments, weight=weights, target_mass=total, support_mass=supported_mass, support_fraction=coverage, supported_cell=supported_cell, native_count=native_n, prior_fraction=prior_fraction, weight_ess=weight_ess, native_zero_tau_bins=zero_bins, observed_zero_native_bin_mass=zero_bin_observed_mass)

def metric_values(view):
    """Cell errors are formed first, then observed cell weights form a score."""
    op, pp = (view['observed_prob'], view['predicted_prob'])
    om, pm = (view['observed_moments'], view['predicted_moments'])
    values = np.full((25, len(METRICS)), np.nan)
    extras = {}
    valid = view['supported_cell']
    for label, moments in (('observed', om), ('predicted', pm)):
        extra = {}
        for sign, mass_i, cos_i, sin_i in (('negative', 5, 7, 8), ('positive', 6, 9, 10)):
            sign_mass = moments[:, mass_i]
            resultant = np.hypot(moments[:, cos_i], moments[:, sin_i])
            extra[sign + '_R'] = np.divide(resultant, sign_mass, out=np.full(25, np.nan), where=sign_mass > 0)
        extras[label] = extra
    for cell in np.flatnonzero(valid):
        observed, predicted = (om[cell], pm[cell])
        ro, rp = (np.hypot(observed[3], observed[4]), np.hypot(predicted[3], predicted[4]))
        sign_error, concentration, overlap_mass = (0.0, 0.0, 0.0)
        for sign, mass_i, cos_i, sin_i in (('negative', 5, 7, 8), ('positive', 6, 9, 10)):
            sign_error += np.hypot(observed[cos_i] - predicted[cos_i], observed[sin_i] - predicted[sin_i])
            overlap = min(observed[mass_i], predicted[mass_i])
            overlap_mass += overlap
            if overlap > 0:
                concentration += overlap * abs(extras['observed'][sign + '_R'][cell] - extras['predicted'][sign + '_R'][cell])
        values[cell] = (-np.sum(op[cell] * np.log(np.maximum(pp[cell], np.finfo(np.float64).tiny))), 0.5 * np.sum(np.abs(op[cell] - pp[cell])), abs(observed[5] - predicted[5]), abs(observed[0] - predicted[0]), abs(ro - rp), sign_error, concentration, overlap_mass, observed[5], predicted[5], observed[0], predicted[0], ro, rp, observed[1], predicted[1], observed[2], predicted[2], abs(observed[1] - predicted[1]), abs(observed[2] - predicted[2]))
    occupied = view['weight'] > 0
    complete = view['target_mass'] > 0 and np.all(valid[occupied])
    protein = np.sum(view['weight'][occupied, None] * values[occupied], axis=0) if complete else np.full(len(METRICS), np.nan)
    return (values, protein, extras)

def shared_support(observed_mass, native_predictions):
    """Use the same intersection in evaluation and implementation checks."""
    common = observed_mass > 0
    for prediction in native_predictions.values():
        common &= np.all(prediction['mass'] > 0, axis=0)
    return common

def _logprob(value):
    with np.errstate(divide='ignore'):
        return np.log(value)

def _positions(j0, length):
    raw = np.asarray(j0)
    if raw.ndim != 1 or raw.dtype.kind not in 'iu' or np.any(raw < 0) or np.any(raw > length - 4):
        raise ValueError('positions must be integer [N] first-CA j0 in [0,L-4]')
    return raw.astype(np.int64, copy=False)

class SequenceCache:
    """Sequence-only messages and lazy per-edge joint posteriors for one chain."""

    def __init__(self, model, sequence, *, edge_cache_size=128):
        from . import fb5
        fb5.validate_model(model)
        if not isinstance(sequence, str) or len(sequence) < 4 or any((a not in fb5.ALPHABET for a in sequence)):
            raise ValueError('a complete canonical AA sequence of length >=4 is required')
        if not isinstance(edge_cache_size, int) or edge_cache_size < 0:
            raise ValueError('edge_cache_size must be a nonnegative integer')
        self.model, self.sequence, self.length = (model, sequence, len(sequence))
        self.edge_cache_size, self._edges = (edge_cache_size, OrderedDict())
        self.log_transition = _logprob(model['transition'])
        self.messages, self.gamma, self.log_gamma, self.log_likelihood = ({}, {}, {}, {})
        aa_indices = [fb5.ALPHABET.index(a) for a in sequence]
        for aa_on in (True, False):
            e = _logprob(model['aa'][:, aa_indices].T) if aa_on else np.zeros((self.length, 75))
            a, b = (np.empty_like(e), np.zeros_like(e))
            scales = np.empty(self.length)
            a[0] = _logprob(model['initial']) + e[0]
            scales[0] = logsumexp(a[0])
            if not np.isfinite(scales[0]):
                raise FloatingPointError('sequence has zero initial likelihood')
            a[0] -= scales[0]
            for i in range(1, self.length):
                a[i] = e[i] + logsumexp(a[i - 1, :, None] + self.log_transition, axis=0)
                scales[i] = logsumexp(a[i])
                if not np.isfinite(scales[i]):
                    raise FloatingPointError('sequence has zero/nonfinite likelihood')
                a[i] -= scales[i]
            for i in range(self.length - 2, -1, -1):
                b[i] = logsumexp(self.log_transition + e[i + 1] + b[i + 1], axis=1)
                b[i] -= logsumexp(b[i])
            lg = a + b
            lg -= logsumexp(lg, axis=1, keepdims=True)
            self.messages[aa_on] = (a, e + b)
            self.log_gamma[aa_on], self.gamma[aa_on] = (lg, np.exp(lg))
            self.log_likelihood[aa_on] = float(scales.sum())

    def _log_edge(self, j0, aa_on):
        key = (bool(aa_on), int(j0))
        if key in self._edges:
            self._edges.move_to_end(key)
            return self._edges[key]
        a, eb = self.messages[bool(aa_on)]
        w = a[j0 + 1, :, None] + self.log_transition + eb[j0 + 2, None, :]
        w -= logsumexp(w)
        if self.edge_cache_size:
            self._edges[key] = w
            if len(self._edges) > self.edge_cache_size:
                self._edges.popitem(last=False)
        return w

    def pair_weights(self, positions, *, aa_on=True, pair_on=True, log=False):
        """[N,75,75] W before bending; pair_off = gamma_L outer gamma_R."""
        j0 = _positions(positions, self.length)
        if not len(j0):
            return np.empty((0, 75, 75))
        if pair_on:
            w = np.stack([self._log_edge(int(j), aa_on) for j in j0])
        else:
            g = self.log_gamma[bool(aa_on)]
            w = g[j0 + 1, :, None] + g[j0 + 2, None, :]
        return w if log else np.exp(w)


def _weights(weights, n):
    value = np.ones(n) if weights is None else np.asarray(weights, float)
    if value.shape != (n,) or not np.isfinite(value).all() or np.any(value < 0) or not np.isfinite(value.sum()) or not value.sum() > 0:
        raise ValueError("weights must be nonnegative finite [N] with positive total")
    return value / value.sum()


def fine_bend_edges(left_edges, right_edges):
    """Split each of the five supplied [0,1] bend intervals at its midpoint."""
    return split_edges({"edges": {"left": left_edges, "right": right_edges}})


def balanced_observation_weights(positions, replicas=None):
    """Equal positions, then equal represented replicas, then equal rows."""
    positions = np.asarray(positions)
    if positions.ndim != 1 or not len(positions):
        raise ValueError("positions must be a nonempty [N] label array")
    replicas = np.zeros(len(positions), int) if replicas is None else np.asarray(replicas)
    if replicas.shape != positions.shape:
        raise ValueError("replicas must have the same shape as positions")
    _, index = np.unique(positions, return_inverse=True)
    weight = np.zeros(len(positions))
    unique_positions = np.unique(index)
    for pos in unique_positions:
        rows = np.flatnonzero(index == pos)
        reps = np.unique(replicas[rows])
        for rep in reps:
            selected = rows[replicas[rows] == rep]
            weight[selected] = 1 / (len(unique_positions) * len(reps) * len(selected))
    return weight


def observed_bend_cells(x_left, x_right, tau, h, *, left_edges, right_edges, weights=None):
    """Observed radians tau, bends/pi and binary geometric H; no time or data selection."""
    arrays = [np.asarray(value, float) for value in (x_left, x_right, tau, h)]
    if arrays[0].ndim != 1 or not len(arrays[0]) or any(a.shape != arrays[0].shape or not np.isfinite(a).all() for a in arrays):
        raise ValueError("x_left/x_right/tau/h must be matching nonempty finite [N] arrays")
    x, y, t, helix = arrays
    if np.any((x < 0) | (x > 1) | (y < 0) | (y > 1)) or np.any(np.abs(t) > np.pi):
        raise ValueError("bends/pi must be in [0,1]; tau must be in [-pi,pi]")
    if not np.isin(helix, [0, 1]).all():
        raise ValueError("observed h must be a binary geometric event")
    edges = fine_bend_edges(left_edges, right_edges)
    rows = dict(x_left=x, x_right=y, tau=t, h=helix, weight=_weights(weights, len(t)),
                fine=cells_of(x, y, edges))
    result = empirical(rows)
    result.update(rows=rows, fine_edges=edges)
    return result


def observe_ca(ca, *, units="angstrom", peptide_connected=None):
    """Generated [F,L>=4,3] geometry; H is proper four-Ca RMSD <=0.5 Angstrom."""
    points = np.asarray(ca, float)
    if points.ndim != 3 or points.shape[1] < 4 or points.shape[-1] != 3:
        raise ValueError("ca must have shape [conformations,residues>=4,3]")
    if units not in ("angstrom", "nm"):
        raise ValueError("units must be angstrom or nm")
    if units == "nm":
        points = points * 10
    delta = np.diff(points, axis=1)
    distances = np.linalg.norm(delta, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        tangent = delta / np.maximum(distances[..., None], 1e-300)
        cross = np.cross(tangent[:, :-1], tangent[:, 1:])
        sine = np.linalg.norm(cross, axis=-1)
        bend = np.arctan2(sine, (tangent[:, :-1] * tangent[:, 1:]).sum(-1))
        normals = cross / np.maximum(sine[..., None], 1e-300)
        tau = np.arctan2((np.cross(normals[:, :-1], normals[:, 1:]) * tangent[:, 1:-1]).sum(-1),
                         (normals[:, :-1] * normals[:, 1:]).sum(-1))
    lengths = np.stack((distances[:, :-2], distances[:, 1:-1], distances[:, 2:]), axis=-1)
    valid = np.all((lengths > 2.5) & (lengths < 4.5), axis=-1)
    valid &= (bend[:, :-1] > 1e-6) & (bend[:, :-1] < np.pi - 1e-6)
    valid &= (bend[:, 1:] > 1e-6) & (bend[:, 1:] < np.pi - 1e-6) & np.isfinite(tau)
    if peptide_connected is not None:
        connected = np.asarray(peptide_connected)
        if connected.dtype.kind != "b":
            raise ValueError("peptide_connected must be boolean")
        connected = np.broadcast_to(connected, distances.shape)
        valid &= connected[:, :-2] & connected[:, 1:-1] & connected[:, 2:]
    windows = np.stack((points[:, :-3], points[:, 1:-2], points[:, 2:-1], points[:, 3:]), axis=-2)
    finite = np.isfinite(windows).all(axis=(-2, -1))
    safe = np.where(finite[..., None, None], windows, 0.)
    centered = safe - safe.mean(axis=-2, keepdims=True)
    index = np.arange(4)
    reference = np.column_stack((2.3 * np.cos(index * np.deg2rad(100)),
                                 2.3 * np.sin(index * np.deg2rad(100)), 1.5 * index))
    reference -= reference.mean(axis=0)
    covariance = np.swapaxes(centered, -1, -2) @ reference
    singular = np.linalg.svd(covariance, compute_uv=False)
    sign = np.where(np.linalg.det(covariance) < 0, -1., 1.)
    overlap = singular[..., 0] + singular[..., 1] + sign * singular[..., 2]
    rmsd = np.sqrt(np.maximum(0., (np.sum(centered ** 2, axis=(-2, -1)) + np.sum(reference ** 2) - 2 * overlap) / 4))
    valid &= finite
    return dict(x_left=bend[:, :-1] / np.pi, x_right=bend[:, 1:] / np.pi, tau=tau,
                lengths=lengths, valid=valid, h=(rmsd <= .5) & valid,
                rmsd=np.where(finite, rmsd, np.nan))


def generated_bend_cells(ca_batches, *, left_edges, right_edges, units="angstrom",
                         peptide_connected=None, chunk_size=256):
    """Two independently generated batches; pool integer counts, preserving batch axes."""
    batches = list(ca_batches)
    if len(batches) != 2:
        raise ValueError("Supply exactly two independently generated batches")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    edges = fine_bend_edges(left_edges, right_edges)
    results, conformation_counts = [], []
    chain_shape = None
    for batch in batches:
        ca = np.asarray(batch)
        if ca.ndim != 3 or ca.shape[1] < 4 or ca.shape[2] != 3 or not len(ca):
            raise ValueError("Each generated batch must be nonempty [F,L>=4,3]")
        if chain_shape is not None and ca.shape[1:] != chain_shape:
            raise ValueError("Both batches must describe the same residue chain")
        chain_shape = ca.shape[1:]
        counts = np.zeros((100, 36), dtype=np.int64)
        sums = np.zeros((100, len(MOMENTS)))
        for start in range(0, len(ca), chunk_size):
            stop = min(start + chunk_size, len(ca))
            connected = peptide_connected
            if connected is not None and np.asarray(connected).ndim == 2:
                connected = np.asarray(connected)[start:stop]
            geometry = observe_ca(ca[start:stop], units=units, peptide_connected=connected)
            valid = geometry["valid"]
            x, y, t, h = (geometry[k][valid] for k in ("x_left", "x_right", "tau", "h"))
            fine = cells_of(x, y, edges)
            np.add.at(counts, (fine, bin_index(t)), 1)
            negative, positive = (t < 0).astype(float), (t >= 0).astype(float)
            values = np.column_stack((h, x, y, np.cos(t), np.sin(t), negative, positive,
                                      negative * np.cos(t), negative * np.sin(t),
                                      positive * np.cos(t), positive * np.sin(t)))
            np.add.at(sums, fine, values)
        results.append(dict(counts=counts, mass=counts.sum(axis=1), sums=sums))
        conformation_counts.append(len(ca))
    return dict(counts=np.stack([r["counts"] for r in results]),
                mass=np.stack([r["mass"] for r in results]),
                sums=np.stack([r["sums"] for r in results]), fine_edges=edges,
                metadata=dict(conformations_per_batch=conformation_counts, units="angstrom",
                              independent_batches="caller supplied", helix_rmsd_cutoff_angstrom=.5))


class FB5TorsionConditional:
    """Full-sequence AA context and two bends; right state is H[first-Ca+2]."""
    def __init__(self, model, sequence, *, cache_size=128):
        from .kent_distribution import _KentNormalizer
        self.model = deepcopy(model)
        self.sequence = SequenceCache(self.model, sequence, edge_cache_size=cache_size)
        self.normalizer = _KentNormalizer()
        self.cache_size, self.marginals = cache_size, OrderedDict()

    def _marginal(self, theta):
        key = float(theta)
        if key not in self.marginals:
            value = fb5.angular_log_emissions(self.model, [[key, np.nan]], [[True, False]],
                                               normalizer=self.normalizer)[0]
            if self.cache_size:
                self.marginals[key] = value
                if len(self.marginals) > self.cache_size:
                    self.marginals.popitem(last=False)
            return value
        self.marginals.move_to_end(key)
        return self.marginals[key]

    def predict(self, x_left, x_right, positions, tau, *, paired=False, batch_size=16):
        """tau [G] gives [N,G] per-radian density; paired tau [N] gives [N]."""
        x, y, t = (np.asarray(a, float) for a in (x_left, x_right, tau))
        positions = _positions(positions, self.sequence.length)
        if x.ndim != 1 or not len(x) or y.shape != x.shape or positions.shape != x.shape:
            raise ValueError("bends and integer first-Ca positions must have matching nonempty [N] shape")
        if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any((x <= 0) | (x >= 1) | (y <= 0) | (y >= 1)):
            raise ValueError("bends/pi must lie strictly between zero and one")
        if t.ndim != 1 or not len(t) or not np.isfinite(t).all() or (paired and t.shape != x.shape):
            raise ValueError("tau must be finite [G], or [N] when paired=True")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        out = np.empty((len(x), 1 if paired else len(t)))
        evidence, right_weights = np.empty(len(x)), np.empty((len(x), 75))
        for start in range(0, len(x), batch_size):
            stop = min(start + batch_size, len(x))
            pairs = self.sequence.pair_weights(positions[start:stop], log=True)
            for j, i in enumerate(range(start, stop)):
                left, right = self._marginal(np.pi * (1 - x[i])), self._marginal(np.pi * (1 - y[i]))
                raw = logsumexp(pairs[j] + left[:, None], axis=0) + right
                evidence[i] = logsumexp(raw)
                logweights = raw - evidence[i]
                right_weights[i] = np.exp(logweights)
                grid = t[i:i + 1] if paired else t
                angular = fb5.angular_log_emissions(self.model,
                    np.column_stack((np.full(len(grid), np.pi * (1 - y[i])), grid)),
                    measure="angles", normalizer=self.normalizer)
                out[i] = logsumexp(angular - right[None, :] + logweights[None, :], axis=1)
        if paired:
            out = out[:, 0]
        return dict(log_density=out, density=np.exp(out), log_bending_evidence=evidence,
                    right_state_probability=right_weights,
                    metadata=dict(measure="dtau", density_units="radian^-1", grid_renormalized=False,
                                  conditioning="full AA sequence and both window bends; other geometry marginalized",
                                  positions="zero-based first Ca of four-Ca window; right hidden state j0+2",
                                  bending_evidence_measure="dtheta_left dtheta_right",
                                  parameter_metadata=deepcopy(self.model.get("metadata", {}))))


def fb5_conditional_torsion_density(model, sequence, x_left, x_right, positions, tau,
                                   *, paired=False, batch_size=16):
    """Direct normalized continuous density; use FB5TorsionConditional for repeated calls."""
    return FB5TorsionConditional(model, sequence).predict(x_left, x_right, positions, tau,
                                                        paired=paired, batch_size=batch_size)


def score_fb5_torsions(model, sequence, x_left, x_right, positions, tau, *, weights=None):
    """Mean negative log continuous density (nats per radian), evaluated at observed tau."""
    answer = fb5_conditional_torsion_density(model, sequence, x_left, x_right, positions, tau, paired=True)
    weight = _weights(weights, len(answer["log_density"]))
    nll = -answer["log_density"]
    return dict(row_nll=nll, weighted_mean_nll=float(weight @ nll), weights=weight,
                prediction=answer, measure="continuous_dtau")


def density_bend_cells(observed, density, *, grid=None, helix_mask=None, normalization_tolerance=2e-7):
    """Integrate continuous row densities before cell mixing; never renormalize a grid."""
    density = np.asarray(density, float)
    rows = observed["rows"]
    if density.ndim != 2 or density.shape[0] != len(rows["tau"]) or density.shape[1] < 8 or density.shape[1] % 2:
        raise ValueError("density must be [observed rows,even midpoint order>=8]")
    if not np.isfinite(density).all() or np.any(density < 0):
        raise ValueError("density must be finite and nonnegative, per radian")
    order = density.shape[1]
    delta = 2 * np.pi / order
    expected = -np.pi + (np.arange(order) + .5) * delta
    grid = expected if grid is None else np.asarray(grid, float)
    if grid.shape != expected.shape or not np.allclose(grid, expected, atol=1e-12, rtol=0):
        raise ValueError("grid must use endpoint-free full-circle uniform midpoints")
    if not np.isfinite(normalization_tolerance) or normalization_tolerance <= 0:
        raise ValueError("normalization_tolerance must be finite and positive")
    mass = density * delta
    error = np.abs(mass.sum(axis=1) - 1)
    if np.any(error > normalization_tolerance):
        raise ValueError("continuous density unresolved on requested grid; refine grid without renormalizing")
    grid_edges, tau_edges = np.linspace(-np.pi, np.pi, order + 1), np.linspace(-np.pi, np.pi, 37)
    overlap = np.maximum(0, np.minimum(grid_edges[1:, None], tau_edges[None, 1:]) -
                         np.maximum(grid_edges[:-1, None], tau_edges[None, :-1])) / delta
    row_probability = mass @ overlap
    negative, positive = (grid < 0).astype(float), (grid >= 0).astype(float)
    functions = np.column_stack((np.cos(grid), np.sin(grid), negative, positive,
                                negative * np.cos(grid), negative * np.sin(grid),
                                positive * np.cos(grid), positive * np.sin(grid)))
    if helix_mask is None:
        helix = np.full(len(mass), np.nan)
    else:
        mask = np.asarray(helix_mask)
        if mask.shape != mass.shape or mask.dtype.kind != "b":
            raise ValueError("helix_mask must be boolean [N,order] for each observed geometry")
        helix = (mass * mask).sum(axis=1)
    moments = np.column_stack((helix, rows["x_left"], rows["x_right"], mass @ functions))
    joint, sums = np.zeros((100, 36)), np.zeros((100, len(MOMENTS)))
    np.add.at(joint, rows["fine"], rows["weight"][:, None] * row_probability)
    np.add.at(sums, rows["fine"], rows["weight"][:, None] * moments)
    return dict(joint=joint, sums=sums, fine_edges=observed["fine_edges"],
                metadata=dict(grid_order=order, maximum_mass_error=float(error.max()),
                              grid_renormalized=False, helix_available=helix_mask is not None,
                              source_measure="continuous_dtau", comparison_measure="36_bin_mass"))


def _validate_native(prediction, observed):
    counts, mass, sums = (np.asarray(prediction[k]) for k in ("counts", "mass", "sums"))
    if counts.shape != (2, 100, 36) or counts.dtype.kind not in "iu" or np.any(counts < 0):
        raise ValueError("generated counts must be nonnegative integer [2,100,36]")
    if mass.shape != (2, 100) or not np.array_equal(counts.sum(axis=-1), mass):
        raise ValueError("generated mass must equal the sum of its 36-bin counts")
    if sums.shape != (2, 100, len(MOMENTS)) or not np.isfinite(sums).all():
        raise ValueError("generated sums must be finite [2,100,11]")
    tolerance = 1e-6 + 1e-8 * mass
    for index, key in enumerate(MOMENTS):
        lower = -mass if "cosine" in key or "sine" in key else np.zeros_like(mass)
        if np.any(sums[..., index] < lower - tolerance) or np.any(sums[..., index] > mass + tolerance):
            raise ValueError("generated moment outside count-scaled bounds: " + key)
    for total, left, right in ((3, 7, 9), (4, 8, 10)):
        if not np.allclose(sums[..., total], sums[..., left] + sums[..., right], rtol=1e-8, atol=1e-6):
            raise ValueError("within-sign moments must sum to overall moments")
    if not np.allclose(sums[..., 5] + sums[..., 6], mass, rtol=1e-8, atol=1e-6):
        raise ValueError("negative/positive counts must partition generated mass")
    if not np.allclose(counts[..., :18].sum(axis=-1), sums[..., 5], rtol=1e-8, atol=1e-6):
        raise ValueError("negative counts disagree with [-pi,0) bins")
    if np.any(np.abs(sums[mass == 0]) > 1e-6):
        raise ValueError("empty generated cells must have zero sums")
    for axis in ("left", "right"):
        if not np.array_equal(prediction["fine_edges"][axis], observed["fine_edges"][axis]):
            raise ValueError("generated/observed fine-cell edges differ")
    xlo = np.repeat(observed["fine_edges"]["left"][:-1], 10)
    xhi = np.repeat(observed["fine_edges"]["left"][1:], 10)
    ylo = np.tile(observed["fine_edges"]["right"][:-1], 10)
    yhi = np.tile(observed["fine_edges"]["right"][1:], 10)
    for index, lo, hi in ((1, xlo, xhi), (2, ylo, yhi)):
        if np.any(sums[..., index] < mass * lo - tolerance) or np.any(sums[..., index] > mass * hi + tolerance):
            raise ValueError("generated bend sums contradict cell membership")


def compare_bend_cells(observed, generated, *, conditional_predictions=None):
    """Original common/full, standardized/native 36-bin comparisons for every variant."""
    conditional = dict(conditional_predictions or {})
    generated = dict(generated)
    if set(conditional) & set(generated) or not (conditional or generated):
        raise ValueError("Supply distinct names and at least one prediction")
    if np.asarray(observed["mass"]).shape != (100,) or np.asarray(observed["joint"]).shape != (100, 36) or np.asarray(observed["sums"]).shape != (100, len(MOMENTS)):
        raise ValueError("use observed_bend_cells() for the observed arrays")
    for prediction in generated.values():
        _validate_native(prediction, observed)
    for prediction in conditional.values():
        if np.asarray(prediction["joint"]).shape != (100, 36) or np.asarray(prediction["sums"]).shape != (100, len(MOMENTS)):
            raise ValueError("conditional predictions require joint[100,36], sums[100,11]")
        joint = np.asarray(prediction["joint"])
        if not np.isfinite(joint).all() or np.any(joint < 0):
            raise ValueError("conditional joint masses must be finite and nonnegative")
        if not np.allclose(joint.sum(axis=1), observed["mass"], atol=2e-7, rtol=0):
            raise ValueError("conditional predictions must use the same observed row weights")
        for axis in ("left", "right"):
            if not np.array_equal(prediction["fine_edges"][axis], observed["fine_edges"][axis]):
                raise ValueError("conditional/observed fine-cell edges differ")
    support = shared_support(observed["mass"], generated)
    variants = {}
    for name, prediction in {**generated, **conditional}.items():
        native = name in generated
        modes = {}
        for mode in MODES:
            selected = support if mode.startswith("common") else np.ones(100, bool)
            standardized = mode.endswith("standardized")
            view = distributions(observed, prediction, native, selected, standardized)
            cell_metrics, metrics, extra = metric_values(view)
            batch_metrics = []
            for batch in range(2):
                batch_view = distributions(observed, prediction, native, selected, standardized, batch=batch)
                batch_metrics.append(metric_values(batch_view)[1])
            batch_metrics = np.asarray(batch_metrics)
            modes[mode] = dict(view=view, metrics=dict(zip(METRICS, metrics)),
                               cell_metrics=cell_metrics, sign_concentrations=extra,
                               batch_metrics=batch_metrics,
                               mc_half_batch_contrast=(np.abs(batch_metrics[0] - batch_metrics[1]) / 2
                                                       if native else np.full(len(METRICS), np.nan)))
        variants[name] = modes
    return dict(variants=variants, common_support=support,
                retained_observed_mass=float(observed["mass"][support].sum()),
                metric_names=METRICS, moment_names=MOMENTS, mode_names=MODES,
                metadata=dict(loss_measure="36_bin_cross_entropy_nats", torsion_bins=36,
                              dirichlet_per_bin=.5, pooled_prior_applications=1,
                              common_support="positive observations and both batches of every generated variant",
                              mc_uncertainty="half absolute two-batch contrast; independence supplied by caller"))


def compare_generated_ca(x_left, x_right, tau, h, generated_batches, *, left_edges,
                         right_edges, weights=None, units="angstrom", chunk_size=256,
                         conditional_predictions=None):
    """End-to-end array entry: generated_batches maps variant names to two Ca batches."""
    observed = observed_bend_cells(x_left, x_right, tau, h, left_edges=left_edges,
                                   right_edges=right_edges, weights=weights)
    generated = {name: generated_bend_cells(batches, left_edges=left_edges,
                    right_edges=right_edges, units=units, chunk_size=chunk_size)
                 for name, batches in generated_batches.items()}
    result = compare_bend_cells(observed, generated, conditional_predictions=conditional_predictions)
    result.update(observed=observed, generated=generated)
    return result
