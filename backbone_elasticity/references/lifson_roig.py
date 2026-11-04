from __future__ import annotations
from dataclasses import dataclass, field
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import time
import sys
from typing import Mapping
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
import scipy
AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWY'
SCHEMA = 'standard-residue-lifson-roig/v1'
REFERENCE_BOUNDS_DEG = ((-90.0, -30.0), (-77.0, -17.0))
PAIRS = ((0, 0), (0, 1), (1, 0), (1, 1))

_FITTED_LOG_V = (-1.7945396877022612, -2.6949211247628986, -2.1851388688366074, -1.7182679671233814,
 -2.454342555834974, -3.1519068728007196, -2.49947692900934, -2.3130369682882947,
 -1.9905540979528256, -2.0235505394948152, -2.1014593769730134, -2.607412171432745,
 -1.9291630531296822, -1.9741790850855176, -1.988933375231804, -2.3153423686841323,
 -2.489039793219591, -2.616915580266376, -2.3766091609105024, -2.6290942387759255)
_FITTED_LOG_W = (0.6379689502508286, -0.08493694142301147, -0.3188373970817774, 0.43533248205615327,
 0.11082056804172352, -1.2241325410556363, -0.25069588725448855, 0.3734113401643485,
 0.22564662292465237, 0.6614705786528522, 0.365658110129082, -0.4236744373076431,
 -1.8063352163546655, 0.4698019688696519, 0.401411761116773, -0.34932409077342697,
 -0.30911099925237656, -0.037689869929489715, 0.28396278905891614, -0.14536544529546877)
_FITTED_METADATA = {'schema': 'standard-residue-lifson-roig/v1',
 'mode': 'residue_type',
 'amino_acids': 'ACDEFGHIKLMNPQRSTVWY',
 'model_metadata': {'origin': 'train194_adaptation',
                    'converged': True,
                    'training_protein_ids': ['1ab1_A', '1ail_A', '1aol_A', '1bxy_A', '1bxy_B',
                                             '1ctf_A', '1d3y_A', '1d3y_B', '1dfu_P', '1dtd_B',
                                             '1ef1_C', '1ef1_D', '1egw_B', '1egw_C', '1f3u_E',
                                             '1f3u_G', '1f5n_A', '1fk5_A', '1fs1_A', '1fs1_C',
                                             '1gnt_A', '1h02_B', '1hc9_B', '1hoe_A', '1i2t_A',
                                             '1ifg_A', '1ig0_B', '1ijt_A', '1io1_A', '1jif_A',
                                             '1jo0_A', '1k5n_A', '1k8k_E', '1kgq_A', '1l2p_A',
                                             '1l9l_A', '1lln_A', '1n8o_E', '1o75_A', '1oao_C',
                                             '1ojh_C', '1ojh_D', '1ok0_A', '1qgi_A', '1qhv_A',
                                             '1qnx_A', '1qw2_A', '1rm6_B', '1s9r_A', '1t7v_A',
                                             '1u55_A', '1uwk_B', '1ux6_A', '1v1h_C', '1wd5_A',
                                             '1wui_L', '1wui_S', '1yib_A', '1yqw_B', '1yqw_Q',
                                             '2b0a_A', '2cxi_A', '2cxi_B', '2e5y_B', '2f60_K',
                                             '2f6e_A', '2fb5_A', '2fb5_B', '2gqt_A', '2hu9_A',
                                             '2hu9_B', '2igi_A', '2in8_A', '2jlq_A', '2op6_A',
                                             '2osa_A', '2ovj_A', '2p9x_A', '2p9x_D', '2pag_A',
                                             '2po4_A', '2qp2_A', '2qsa_A', '2rbk_A', '2xqu_A',
                                             '2y20_A', '2yxn_A', '2z0a_B', '2z4u_A', '2zzd_E',
                                             '3bec_A', '3bk5_A', '3bpj_B', '3bpj_C', '3bzl_D',
                                             '3dff_A', '3dha_A', '3djl_A', '3dqy_A', '3e9v_A',
                                             '3ebh_A', '3ehg_A', '3emi_A', '3f4m_A', '3fpu_A',
                                             '3fyb_A', '3g28_A', '3gqh_A', '3gwi_A', '3hvv_A',
                                             '3im1_A', '3kby_A', '3kby_B', '3kz5_B', '3kz5_E',
                                             '3l9a_X', '3lkt_Q', '3lui_B', '3ni2_A', '3nrw_A',
                                             '3o6p_A', '3tdt_A', '3ti2_A', '3u7t_A', '3vjz_A',
                                             '3wur_B', '3wwh_A', '4b6i_D', '4bt9_A', '4bt9_B',
                                             '4dlh_B', '4dol_A', '4eo1_A', '4geh_A', '4geh_C',
                                             '4ke2_B', '4ke2_C', '4mmj_A', '4n67_A', '4ndt_A',
                                             '4oxw_A', '4p3x_A', '4qmd_A', '4qmd_B', '4s39_A',
                                             '4v1g_B', '4wrp_A', '4wrp_B', '4wzg_A', '4xb6_C',
                                             '4xb6_D', '4xb6_E', '4xb6_F', '4xb6_H', '4za9_A',
                                             '4zac_D', '4zds_A', '4zds_B', '5a0d_B', '5b42_A',
                                             '5eqz_A', '5exe_C', '5fbf_A', '5g5g_B', '5hkq_I',
                                             '5jbg_A', '5jx1_A', '5kts_A', '5muy_A', '5muy_B',
                                             '5nir_A', '5ori_A', '5osw_A', '5wvo_C', '5y4z_A',
                                             '5z42_A', '6e33_A', '6mdw_A', '6mdx_A', '6mi3_B',
                                             '6o19_A', '6ono_C', '6onu_C', '6sup_A', '6vjg_A',
                                             '6yud_B', '7asg_A', '7ned_A', '7rm7_A', '7s58_D',
                                             '7snb_A', '7ubj_A', '7ubk_B', '7zkk_B'],
                    'classification_bounds_deg': [[-90.0, -30.0], [-77.0, -17.0]]},
 'diagnostics': {'converged': True,
                 'objective': 52.14000042334586,
                 'message': 'CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL',
                 'iterations': 32},
 'fit_chains': 194}

def _sequence(sequence):
    if not isinstance(sequence, str) or not sequence or set(sequence) - set(AMINO_ACIDS):
        raise ValueError('sequence must be a nonempty canonical amino-acid string')
    return sequence

def _bool_array(value, shape, name):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind != 'b':
        raise ValueError(f'{name} must be boolean with shape {shape}')
    return a.copy()

def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)

def prepare_topology(length, topology):
    length = _integer(length, 'length', 1)
    if not isinstance(topology, Mapping):
        raise ValueError('explicit terminal topology metadata is required')
    if topology.get('cyclic', False):
        raise ValueError('cyclic LR chains are not supported')
    raw = topology.get('segments')
    if raw is None:
        raw = [dict(topology, start=0, stop=length)]
    if not raw:
        raise ValueError('topology segments cannot be empty')
    segments, cursor = ([], 0)
    defined = np.ones((length, 2), dtype=bool)
    for item in raw:
        start = _integer(item['start'], 'segment start')
        stop = _integer(item['stop'], 'segment stop', 1)
        if start != cursor or not start < stop <= length:
            raise ValueError('segments must partition the sequence without gaps or overlap')
        nt, ct = (item.get('n_terminus'), item.get('c_terminus'))
        if nt not in ('free', 'acetyl', 'peptide_cap') or ct not in ('free', 'amide', 'peptide_cap'):
            raise ValueError('declare each segment n_terminus and c_terminus chemistry')
        if item.get('cyclic', False):
            raise ValueError('cyclic LR chains are not supported')
        if nt == 'free':
            defined[start, 0] = False
        if ct == 'free':
            defined[stop - 1, 1] = False
        segments.append((start, stop))
        cursor = stop
    if cursor != length:
        raise ValueError('segments must cover the entire sequence')
    for j, key in enumerate(('phi_defined', 'psi_defined')):
        if key in topology:
            declared = _bool_array(topology[key], (length,), key)
            if np.any(declared & ~defined[:, j]):
                raise ValueError(f'{key} contradicts declared free terminal chemistry')
            defined[:, j] &= declared
    return (segments, defined.all(axis=1), defined)

def classify_residue_states(angles, mask, *, topology, bounds_deg=REFERENCE_BOUNDS_DEG):
    angles = np.asarray(angles, dtype=float)
    if angles.ndim != 2 or angles.shape[1] != 2:
        raise ValueError('angles must have shape (L,2)')
    mask = _bool_array(mask, angles.shape, 'mask')
    _, eligible, defined = prepare_topology(len(angles), topology)
    if np.any(mask & ~defined):
        raise ValueError('observed angular mask contradicts chemically undefined angles')
    if not np.isfinite(angles[mask]).all():
        raise ValueError('masked-in angles must be finite')
    bounds = np.asarray(bounds_deg, dtype=float)
    if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]) or np.any(np.abs(bounds) > 180):
        raise ValueError('bounds_deg must be two increasing intervals within [-180,180]')
    observed = eligible & mask.all(axis=1)
    states = np.full(len(angles), -1, dtype=np.int8)
    deg = np.rad2deg((angles[observed] + np.pi) % (2 * np.pi) - np.pi)
    tolerance = 32 * np.finfo(float).eps * 180
    states[observed] = ((deg >= bounds[:, 0] - tolerance) & (deg <= bounds[:, 1] + tolerance)).all(axis=1)
    return states

def record_from_dihedrals(sequence, phi, psi, *, topology, omega=None, phi_mask=None, psi_mask=None, weight=1.0, protein_id=None):
    n = len(_sequence(sequence))
    phi, psi = (np.asarray(phi, float), np.asarray(psi, float))
    if phi.shape != (n,) or psi.shape != (n,):
        raise ValueError('phi and psi must have one value per sequence residue')
    _, _, defined = prepare_topology(n, topology)
    angles = np.column_stack((phi, psi))
    mask = np.isfinite(angles) & defined
    for j, explicit in enumerate((phi_mask, psi_mask)):
        if explicit is not None:
            mask[:, j] = _bool_array(explicit, (n,), 'angular mask')
    weight = float(weight)
    if not np.isfinite(weight) or weight < 0:
        raise ValueError('weight must be finite and nonnegative')
    record = dict(sequence=sequence, angles=angles.copy(), mask=mask, weight=weight, topology=dict(topology), observation_convention=dict(name='residue_phi_psi_reference_rectangle', units='radians', bounds_deg=REFERENCE_BOUNDS_DEG, inclusive_edges=True, edge_roundoff_tolerance_deg=32 * np.finfo(float).eps * 180, incomplete_pair='unknown', omega_used=False, continuous_angle_density=False))
    if protein_id is not None:
        record['protein_id'] = str(protein_id)
    if omega is not None:
        omega = np.asarray(omega, float)
        if omega.shape != (n,):
            raise ValueError('omega must have one value per sequence residue')
        record['omega'] = omega.copy()
        record['omega_mask'] = np.isfinite(omega)
        record['omega_convention'] = 'preceding_peptide_bond'
    classify_residue_states(angles, mask, topology=topology)
    return record

def emission_log_likelihoods(states, *, eligible=None):
    s = np.asarray(states)
    if s.ndim != 1 or not np.isin(s, (-1, 0, 1)).all():
        raise ValueError('states must be a vector containing only -1,0,1')
    e = np.zeros((len(s), 2))
    e[s == 0, 1] = -np.inf
    e[s == 1, 0] = -np.inf
    if eligible is not None:
        ok = _bool_array(eligible, (len(s),), 'eligible')
        if np.any((s == 1) & ~ok):
            raise ValueError('h observation at a chemically ineligible site')
        e[~ok, 1] = -np.inf
    return e

@dataclass
class LRModel:
    log_v: np.ndarray
    log_w: np.ndarray
    mode: str = 'homogeneous'
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.log_v = np.atleast_1d(np.asarray(self.log_v, dtype=float)).copy()
        self.log_w = np.atleast_1d(np.asarray(self.log_w, dtype=float)).copy()
        if self.mode not in ('homogeneous', 'residue_type', 'position') or self.log_v.ndim != 1 or self.log_v.shape != self.log_w.shape or (not len(self.log_v)) or (not np.isfinite(self.log_v).all()) or (not np.isfinite(self.log_w).all()):
            raise ValueError('invalid LR parameter vectors or mode')
        required = {'homogeneous': 1, 'residue_type': 20}.get(self.mode)
        if required is not None and len(self.log_v) != required:
            raise ValueError(f'{self.mode} needs {required} v and w weights')
        self.metadata = dict(self.metadata)

    @classmethod
    def from_weights(cls, v, w, *, mode='homogeneous', metadata=None):
        v, w = (np.asarray(v, float), np.asarray(w, float))
        if np.any(v <= 0) or np.any(w <= 0):
            raise ValueError('original weights must be strictly positive')
        return cls(np.log(v), np.log(w), mode, metadata or {})

    def indices(self, sequence):
        sequence = _sequence(sequence)
        if self.mode == 'homogeneous':
            return np.zeros(len(sequence), dtype=int)
        if self.mode == 'residue_type':
            return np.array([AMINO_ACIDS.index(a) for a in sequence])
        if len(sequence) != len(self.log_v):
            raise ValueError('position-dependent model length does not match sequence')
        return np.arange(len(sequence))

    def site_parameters(self, sequence):
        idx = self.indices(sequence)
        return (self.log_v[idx], self.log_w[idx])

def load_doig_example(name='doig1994_figure2_reference'):
    if name != 'doig1994_figure2_reference':
        raise ValueError('unknown Doig illustrative preset')
    return LRModel.from_weights(0.048, 1.4, metadata={'origin': 'published_illustrative', 'preset': name, 'citation': '10.1021/bi00177a033', 'n_cap_weight': 1, 'c_cap_weight': 1, 'universal_protein_parameters': False})

def transfer_log_matrices(log_v, log_w, log_emissions=None):
    lv, lw = (np.asarray(log_v, float), np.asarray(log_w, float))
    if lv.ndim != 1 or lw.shape != lv.shape or (not len(lv)) or (not np.isfinite(lv).all()) or (not np.isfinite(lw).all()):
        raise ValueError('log_v/log_w must be finite site vectors of equal positive length')
    n = len(lv)
    e = np.zeros((n, 2)) if log_emissions is None else np.asarray(log_emissions, float)
    if e.shape != (n, 2) or np.isnan(e).any() or np.isposinf(e).any():
        raise ValueError('log_emissions must be (L,2), finite or -inf')
    matrices = np.full((n, 4, 4), -np.inf)
    for p, (a, b) in enumerate(PAIRS):
        for r in (0, 1):
            q = 2 * b + r
            local = np.zeros(n) if not b else lw if a and r else lv
            matrices[:, p, q] = local + e[:, b]
            if r:
                matrices[-1, p, q] = -np.inf
    return matrices

def _messages(matrices):
    n = len(matrices)
    forward = np.full((n + 1, 4), -np.inf)
    forward[0, :2] = 0
    for i in range(n):
        forward[i + 1] = logsumexp(forward[i, :, None] + matrices[i], axis=0)
    log_z = float(logsumexp(forward[n]))
    backward = np.zeros((n + 1, 4))
    for i in range(n - 1, -1, -1):
        backward[i] = logsumexp(matrices[i] + backward[i + 1, None, :], axis=1)
    return (log_z, forward, backward)

def _infer_segment(log_v, log_w, emissions, *, runs=False):
    t = transfer_log_matrices(log_v, log_w, emissions)
    z, f, b = _messages(t)
    if not np.isfinite(z):
        raise ValueError('observations have zero probability under declared chemistry')
    edge = np.exp(f[:-1, :, None] + t + b[1:, None, :] - z)
    h = edge[:, (1, 3), :].sum(axis=(1, 2))
    w = edge[:, 3, 3]
    start = edge[:, 1, :].sum(axis=1)
    end = edge[:, (1, 3), 2].sum(axis=1)
    result = dict(log_z=z, h_probability=h, w_probability=w, v_probability=h - w, start_probability=start, end_probability=end, edge_probability=edge, forward=f, backward=b, log_transfers=t)
    if runs:
        n = len(t)
        joint = np.zeros((n, n))
        for s in range(n):
            prefix, p = (f[s, 1], 1)
            for e in range(s, n):
                joint[s, e] = np.exp(prefix + t[e, p, 2] + b[e + 1, 2] - z)
                prefix += t[e, p, 3]
                p = 3
        result['run_start_end_probability'] = joint
    return result

def _observations(sequence, topology, record=None, states=None):
    n = len(_sequence(sequence))
    segments, eligible, _ = prepare_topology(n, topology)
    if record is not None and states is not None:
        raise ValueError('pass record or states, not both')
    if record is not None:
        if record['sequence'] != sequence:
            raise ValueError('record and requested sequence differ')
        states = classify_residue_states(record['angles'], record['mask'], topology=topology)
    if states is None:
        states = np.full(n, -1, dtype=np.int8)
    e = emission_log_likelihoods(states, eligible=eligible)
    if e.shape != (n, 2):
        raise ValueError('states length differs from sequence')
    return (segments, eligible, e, np.asarray(states))

def infer(model, sequence, *, topology, record=None, states=None, runs=False):
    segments, eligible, emissions, _ = _observations(sequence, topology, record, states)
    lv, lw = model.site_parameters(sequence)
    n, log_z = (len(sequence), 0.0)
    keys = ('h_probability', 'w_probability', 'v_probability', 'start_probability', 'end_probability')
    result = {key: np.zeros(n) for key in keys}
    if runs:
        result['run_start_end_probability'] = np.zeros((n, n))
    segment_results = []
    for s, e in segments:
        one = _infer_segment(lv[s:e], lw[s:e], emissions[s:e], runs=runs)
        log_z += one['log_z']
        for key in keys:
            result[key][s:e] = one[key]
        if runs:
            result['run_start_end_probability'][s:e, s:e] = one['run_start_end_probability']
        segment_results.append(one)
    result.update(log_z=log_z, eligible=eligible, segments=segments, segment_results=segment_results, expected_h_count=float(result['h_probability'].sum()), expected_w_count=float(result['w_probability'].sum()), expected_run_count=float(result['start_probability'].sum()))
    if runs:
        joint = result['run_start_end_probability']
        counts = np.zeros(n + 1)
        for k in range(1, n + 1):
            counts[k] = np.diagonal(joint, offset=k - 1).sum()
        total = counts.sum()
        result.update(length_expected_counts=counts, length_pool_probability=counts / total if total > 0 else counts.copy(), expected_isolated_h_count=float(counts[1]), expected_runs_ge2=float(counts[2:].sum()), expected_runs_ge3=float(counts[3:].sum()))
    return result

def log_partition(model, sequence, *, topology):
    """Unconditional finite-chain logZ, with chemically valid native states."""
    return infer(model, sequence, topology=topology)['log_z']

def log_likelihood(model, record):
    """Marginal mass of the observed binary conformations for one whole record."""
    sequence, topology = (record['sequence'], record.get('topology'))
    prior = log_partition(model, sequence, topology=topology)
    observed = infer(model, sequence, topology=topology, record=record)['log_z']
    return float(observed - prior)

def state_log_probability(model, sequence, states, *, topology):
    """Native state log mass (unknown=-1 marginalized), without angle conversion."""
    observed = infer(model, sequence, topology=topology, states=states)['log_z']
    return float(observed - log_partition(model, sequence, topology=topology))

def native_statistics(states, *, topology):
    states = np.asarray(states)
    segments, eligible, _, states = _observations('A' * len(states), topology, states=states)
    if np.any(eligible & (states == -1)):
        raise ValueError('unknown internal states require posterior inference')
    h = (states == 1) & eligible
    run_pairs = []
    for s, e in segments:
        padded = np.r_[False, h[s:e], False].astype(int)
        starts = np.flatnonzero(np.diff(padded) == 1) + s
        ends = np.flatnonzero(np.diff(padded) == -1) + s - 1
        run_pairs.extend(zip(starts.tolist(), ends.tolist()))
    lengths = np.array([e - s + 1 for s, e in run_pairs], dtype=int)
    counts = np.bincount(lengths, minlength=len(h) + 1)
    valid_runs = []
    for s, e in segments:
        d = np.diff(np.r_[False, eligible[s:e], False].astype(int))
        valid_runs.extend((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).tolist())
    max_w = sum((max(k - 2, 0) for k in valid_runs))
    nw = int(np.maximum(lengths - 2, 0).sum())
    return dict(schema=SCHEMA, classification='residue_phi_psi_reference_rectangle', h_count=int(h.sum()), w_count=nw, v_count=int(h.sum()) - nw, eligible_count=int(eligible.sum()), chemically_ineligible_count=int((~eligible).sum()), run_count=len(lengths), run_lengths=lengths, run_start_end=np.array(run_pairs, int).reshape(-1, 2), length_counts=counts, N1=int((lengths == 1).sum()), Ns=int((lengths >= 2).sum()), Nh=nw, h_fraction=float(h.sum() / eligible.sum()) if eligible.any() else None, w_fraction_of_capacity=float(nw / max_w) if max_w else None, w_capacity=max_w, continuous_angle_density=False)

def sample(model, sequence, n_samples, *, topology, record=None, states=None, seed=None):
    count = _integer(n_samples, 'n_samples')
    inferred = infer(model, sequence, topology=topology, record=record, states=states)
    rng, out = (np.random.default_rng(seed), np.zeros((count, len(sequence)), np.int8))
    for (s, e), one in zip(inferred['segments'], inferred['segment_results']):
        t, b = (one['log_transfers'], one['backward'])
        for row in out:
            logits = b[0, :2]
            p = int(rng.choice(2, p=np.exp(logits - logsumexp(logits))))
            for i in range(e - s):
                row[s + i] = PAIRS[p][1]
                logits = t[i, p] + b[i + 1]
                p = int(rng.choice(4, p=np.exp(logits - logsumexp(logits))))
    return out

def record_nll_gradient(model, record):
    """One-record NLL and exact dNLL/d[log_v,log_w], before record weighting."""
    sequence, topology = (record['sequence'], record.get('topology'))
    prior = infer(model, sequence, topology=topology)
    post = infer(model, sequence, topology=topology, record=record)
    idx, k = (model.indices(sequence), len(model.log_v))
    gradient = np.r_[np.bincount(idx, weights=prior['v_probability'] - post['v_probability'], minlength=k), np.bincount(idx, weights=prior['w_probability'] - post['w_probability'], minlength=k)]
    return (float(prior['log_z'] - post['log_z']), gradient)

def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'not JSON serializable: {type(value)}')

def save_parameters(model, path, *, diagnostics=None, extra_arrays=None, overwrite=False):
    path = Path(path)
    if path.suffix != '.npz':
        raise ValueError('parameter/checkpoint filename must end in .npz')
    if path.exists() and (not overwrite):
        raise FileExistsError(path)
    metadata = dict(schema=SCHEMA, mode=model.mode, amino_acids=AMINO_ACIDS, model_metadata=model.metadata, diagnostics=diagnostics or {})
    arrays = dict(log_v=model.log_v, log_w=model.log_w, metadata_json=np.array(json.dumps(metadata, default=_json_default, allow_nan=False)))
    if extra_arrays:
        if set(arrays) & set(extra_arrays):
            raise ValueError('extra arrays cannot replace parameter fields')
        arrays.update(extra_arrays)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as stream:
            temporary = stream.name
            np.savez_compressed(stream, **arrays)
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)

def load_parameters(path):
    """Load published/exported/adaptation checkpoint; return (LRModel, diagnostics)."""
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive['metadata_json'].item()))
        if meta['schema'] != SCHEMA or meta['amino_acids'] != AMINO_ACIDS:
            raise ValueError('incompatible LR parameter schema')
        model = LRModel(archive['log_v'], archive['log_w'], meta['mode'], meta['model_metadata'])
    return (model, meta.get('diagnostics', {}))

class FitConvergenceError(RuntimeError):
    """Fit did not meet declared convergence; diagnostics and model remain inspectable."""

    def __init__(self, model, diagnostics):
        self.model, self.diagnostics = (model, diagnostics)
        super().__init__('LR adaptation did not converge: ' + diagnostics['message'])

def _grouped_statistics(log_v, log_w, segments, emissions):
    """Original segment DP and site derivatives, shared by both objective paths."""
    z, v, w = (0.0, np.zeros(len(log_v)), np.zeros(len(log_v)))
    for start, stop in segments:
        one = _infer_segment(log_v[start:stop], log_w[start:stop], emissions[start:stop])
        z += one['log_z']
        v[start:stop], w[start:stop] = (one['v_probability'], one['w_probability'])
    return (z, v, w)

def _prepare_objective_groups(model, prepared, total_weight, *, complete_observations, empirical_features):
    k = len(model.log_v)
    complete_features = np.asarray(empirical_features, float).copy() if complete_observations else np.zeros(2 * k)
    groups = []
    for source in prepared.values():
        idx, eligible = (model.indices(source['sequence']), source['eligible'])
        group = dict(indices=idx, segments=source['segments'], weight=0.0, partial=[], prior_emissions=emission_log_likelihoods(np.full(len(idx), -1), eligible=eligible))
        for pattern, (emissions, weight) in source['observations'].items():
            scaled = weight / total_weight
            group['weight'] += scaled
            if complete_observations:
                continue
            states = np.frombuffer(pattern, dtype=np.int8)
            if np.all(states[eligible] >= 0):
                h = ((states == 1) & eligible).astype(float)
                w = np.zeros(len(idx))
                for start, stop in source['segments']:
                    if stop - start >= 3:
                        w[start + 1:stop - 1] = h[start:stop - 2] * h[start + 1:stop - 1] * h[start + 2:stop]
                complete_features[:k] += scaled * np.bincount(idx, weights=h - w, minlength=k)
                complete_features[k:] += scaled * np.bincount(idx, weights=w, minlength=k)
            else:
                group['partial'].append((emissions, scaled))
        groups.append(group)
    return (groups, complete_features)

def _objective_from_groups(theta, mode, groups, complete_features, l2):
    k = len(theta) // 2
    model = LRModel(theta[:k], theta[k:], mode)
    value, gradient = (-float(theta @ complete_features), -complete_features.copy())
    for group in groups:
        idx = group['indices']
        lv, lw = (model.log_v[idx], model.log_w[idx])
        zp, vp, wp = _grouped_statistics(lv, lw, group['segments'], group['prior_emissions'])
        value += group['weight'] * zp
        gradient[:k] += group['weight'] * np.bincount(idx, weights=vp, minlength=k)
        gradient[k:] += group['weight'] * np.bincount(idx, weights=wp, minlength=k)
        for emissions, weight in group['partial']:
            zo, vo, wo = _grouped_statistics(lv, lw, group['segments'], emissions)
            value -= weight * zo
            gradient[:k] -= weight * np.bincount(idx, weights=vo, minlength=k)
            gradient[k:] -= weight * np.bincount(idx, weights=wo, minlength=k)
    return (float(value + 0.5 * l2 * (theta @ theta)), gradient + l2 * theta)

def fit(records, *, training_protein_ids, record_protein_ids=None, initial=None, mode='residue_type', l2=0.0, maxiter=500, gradient_tolerance=1e-06, checkpoint_path=None, resume_path=None, input_provenance=None, require_convergence=True, expected_training_proteins=None):
    wall_started, cpu_started = (time.monotonic(), time.process_time())
    records = list(records)
    allow = list(training_protein_ids)
    if not allow or len(set(allow)) != len(allow) or (not all((isinstance(x, str) and x for x in allow))):
        raise ValueError('training_protein_ids must name distinct fitting proteins')
    if expected_training_proteins is not None and len(allow) != expected_training_proteins:
        raise ValueError('fitting manifest has wrong number of proteins')
    if not records:
        raise ValueError('empty fitting records')
    ids = [r.get('protein_id') for r in records]
    if record_protein_ids is not None:
        external_ids = list(record_protein_ids)
        if len(external_ids) != len(records):
            raise ValueError('record_protein_ids must have one entry per record')
        for row, (record_id, external_id) in enumerate(zip(ids, external_ids)):
            if record_id is not None and external_id is not None and (record_id != external_id):
                raise ValueError(f'protein identity mismatch at record row {row}')
            if record_id is None:
                ids[row] = external_id
    if len(ids) != len(records) or any((x not in set(allow) for x in ids)):
        raise ValueError('every record must identify one of the declared fitting proteins')
    weights = np.asarray([r['weight'] for r in records], float)
    if weights.shape != (len(records),) or not np.isfinite(weights).all() or np.any(weights < 0) or (not np.isfinite(weights.sum())) or (not weights.sum() > 0):
        raise ValueError('record weights must be finite nonnegative scalars with positive total')
    present = {x for x, w in zip(ids, weights) if w > 0}
    if present != set(allow):
        raise ValueError('all declared fitting proteins require positive-weight observations')
    l2 = float(l2)
    maxiter = _integer(maxiter, 'maxiter', 1)
    if not np.isfinite(l2) or l2 < 0 or (not np.isfinite(gradient_tolerance)) or (gradient_tolerance <= 0):
        raise ValueError('l2 >= 0 and gradient_tolerance > 0 must be finite')
    if mode not in ('homogeneous', 'residue_type'):
        raise ValueError('transferable fitting supports homogeneous or residue_type parameters')
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        if resume_path is None or os.path.abspath(checkpoint_path) != os.path.abspath(resume_path):
            raise FileExistsError('existing checkpoint can only be overwritten by explicit resume from that path')
    sequences, protein_summary, informative, prepared = ({}, {}, 0, {})
    observed_values = set()
    for r, pid, weight in zip(records, ids, weights):
        sequence = _sequence(r['sequence'])
        if pid in sequences and sequences[pid] != sequence:
            raise ValueError('one fitting protein ID maps to differing sequences')
        sequences[pid] = sequence
        segments, eligible, emissions, states = _observations(sequence, r.get('topology'), record=r)
        summary = protein_summary.setdefault(pid, dict(sequence=sequence, frames=0, weight_sum=0.0, observed_sites=0, topology=r.get('topology')))
        if json.dumps(summary['topology'], sort_keys=True, default=_json_default) != json.dumps(r.get('topology'), sort_keys=True, default=_json_default):
            raise ValueError('one protein ID has inconsistent chemical topology')
        summary['frames'] += 1
        summary['weight_sum'] += float(weight)
        summary['observed_sites'] += int(((states >= 0) & eligible).sum())
        if weight > 0:
            informative += int(((states >= 0) & eligible).sum())
            observed_values.update(states[(states >= 0) & eligible].tolist())
            key = (sequence, json.dumps(r['topology'], sort_keys=True, default=_json_default))
            group = prepared.setdefault(key, dict(sequence=sequence, segments=segments, eligible=eligible, observations={}))
            pattern = np.asarray(states, np.int8).tobytes()
            if pattern not in group['observations']:
                group['observations'][pattern] = [emissions, 0.0]
            group['observations'][pattern][1] += float(weight)
    if not informative:
        raise ValueError('no observed eligible residue states for fitting')
    protocol = dict(training_protein_ids=sorted(allow), protein_summary=protein_summary, classification_bounds_deg=REFERENCE_BOUNDS_DEG, l2=l2, record_count=len(records), total_record_weight=float(weights.sum()), observation_construction='full_selected_conformations_of_training_manifest', input_provenance=input_provenance, common_CA_density=False)
    protocol = json.loads(json.dumps(protocol, default=_json_default))
    if resume_path is not None:
        if initial is not None:
            raise ValueError('choose initial or resume_path')
        initial, old = load_parameters(resume_path)
        prior_protocol = dict(old.get('protocol') or {})
        if prior_protocol.get('observation_construction') == 'full_selected_conformations_of_same_train194':
            prior_protocol['observation_construction'] = 'full_selected_conformations_of_training_manifest'
        if prior_protocol != protocol:
            raise ValueError('restart protocol or fitting identity differs')
    k = 1 if mode == 'homogeneous' else 20
    if initial is None:
        initial = LRModel(np.full(k, np.log(0.048)), np.full(k, np.log(1.4)), mode)
    if initial.mode != mode:
        raise ValueError('initial/resumed parameter mode differs from requested mode')
    theta0 = np.r_[initial.log_v, initial.log_w]
    total_weight = float(weights.sum())
    history, iteration = ([], 0)
    boundary_reason = None
    feature_capacity, empirical_features = (np.zeros(2 * k), np.zeros(2 * k))
    complete_observations = True
    for group in prepared.values():
        idx, eligible = (initial.indices(group['sequence']), group['eligible'])
        possible_w = np.zeros(len(idx), dtype=float)
        for start, stop in group['segments']:
            if stop - start >= 3:
                possible_w[start + 1:stop - 1] = eligible[start:stop - 2] & eligible[start + 1:stop - 1] & eligible[start + 2:stop]
        for pattern, (_, weight) in group['observations'].items():
            observed = np.frombuffer(pattern, dtype=np.int8)
            complete_observations &= bool(np.all(observed[eligible] >= 0))
            h = ((observed == 1) & eligible).astype(float)
            w = np.zeros(len(idx))
            for start, stop in group['segments']:
                if stop - start >= 3:
                    w[start + 1:stop - 1] = h[start:stop - 2] * h[start + 1:stop - 1] * h[start + 2:stop]
            scaled = weight / total_weight
            feature_capacity[:k] += scaled * np.bincount(idx, weights=eligible, minlength=k)
            feature_capacity[k:] += scaled * np.bincount(idx, weights=possible_w, minlength=k)
            empirical_features[:k] += scaled * np.bincount(idx, weights=h - w, minlength=k)
            empirical_features[k:] += scaled * np.bincount(idx, weights=w, minlength=k)
    parameter_names = [f'log_v:{a}' for a in AMINO_ACIDS] + [f'log_w:{a}' for a in AMINO_ACIDS] if mode == 'residue_type' else ['log_v', 'log_w']
    unsupported = [name for name, capacity in zip(parameter_names, feature_capacity) if capacity == 0]
    if l2 == 0 and len(observed_values) == 1:
        boundary_reason = 'all observed eligible states are ' + str(next(iter(observed_values))) + '; increasing or decreasing all log weights has no finite ML optimum'
    if l2 == 0 and complete_observations:
        zero_features = [name for name, capacity, empirical in zip(parameter_names, feature_capacity, empirical_features) if capacity > 0 and empirical == 0]
        if zero_features:
            boundary_reason = 'fully observed training data have zero count for possible features ' + ', '.join(zero_features) + '; no finite unpenalized ML optimum'
    objective_groups, complete_features = _prepare_objective_groups(initial, prepared, total_weight, complete_observations=complete_observations, empirical_features=empirical_features)
    evaluations, cache_hits = (0, 0)
    cached_theta, cached_value, cached_gradient = (None, None, None)

    def objective(theta):
        nonlocal evaluations, cache_hits, cached_theta, cached_value, cached_gradient
        if cached_theta is not None and np.array_equal(theta, cached_theta):
            cache_hits += 1
            return (cached_value, cached_gradient.copy())
        value, gradient = _objective_from_groups(theta, mode, objective_groups, complete_features, l2)
        evaluations += 1
        cached_theta, cached_value, cached_gradient = (theta.copy(), value, gradient.copy())
        return (value, gradient)

    def checkpoint(theta, *, final=None):
        value, gradient = objective(theta)
        diag = dict(converged=False, iteration=iteration, objective=value, gradient_inf_norm=float(np.max(np.abs(gradient))), protocol=protocol, history=history.copy(), message='optimization in progress', optimizer='L-BFGS-B', restart='parameter restart' if resume_path else None, wall_seconds=time.monotonic() - wall_started, process_cpu_seconds=time.process_time() - cpu_started, environment=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__), parameter_names=parameter_names, unsupported_parameters=unsupported, complete_observations=complete_observations, weighted_feature_capacity=feature_capacity.tolist(), weighted_observed_feature_counts=empirical_features.tolist() if complete_observations else None, objective_implementation='exact_complete_sufficient_statistics_plus_partial_DP', objective_evaluations=evaluations, objective_cache_hits=cache_hits, prior_groups_per_objective=len(objective_groups), partial_patterns_per_objective=sum((len(g['partial']) for g in objective_groups)), complete_pattern_conditional_DP_calls=0, controls=dict(maxiter=maxiter, gradient_tolerance=gradient_tolerance, ftol=1e-14, maxls=40, maximum_usable_abs_log_weight=50))
        if final:
            diag.update(final)
        model = LRModel(theta[:k], theta[k:], mode, dict(origin='fitted', converged=diag['converged'], training_protein_ids=sorted(allow), classification_bounds_deg=REFERENCE_BOUNDS_DEG))
        if checkpoint_path is not None:
            save_parameters(model, checkpoint_path, diagnostics=diag, overwrite=True)
        return (model, diag)

    def callback(theta):
        nonlocal iteration
        iteration += 1
        value, gradient = objective(theta)
        history.append(dict(iteration=iteration, objective=value, gradient_inf_norm=float(np.max(np.abs(gradient)))))
        if checkpoint_path is not None:
            checkpoint(theta)
    if boundary_reason is not None:
        model, diagnostics = checkpoint(theta0, final=dict(converged=False, message=boundary_reason, finite_ML_obstructed=True, optimizer_success=False, optimizer_run=False))
        if require_convergence:
            raise FitConvergenceError(model, diagnostics)
        return (model, diagnostics)
    checkpoint(theta0)
    try:
        result = minimize(objective, theta0, jac=True, method='L-BFGS-B', callback=callback, options=dict(maxiter=maxiter, gtol=gradient_tolerance, ftol=1e-14, maxls=40))
    except Exception as exc:
        raise RuntimeError('LR optimization failed; last accepted checkpoint is retained') from exc
    value, gradient = objective(result.x)
    finite = bool(np.isfinite(value) and np.isfinite(result.x).all() and np.isfinite(gradient).all())
    stationary = finite and float(np.max(np.abs(gradient))) <= gradient_tolerance
    runaway = bool(np.max(np.abs(result.x)) > 50)
    converged = bool(result.success and stationary and (not runaway))
    final = dict(converged=converged, optimizer_success=bool(result.success), optimizer_status=int(result.status), message=str(result.message), optimizer_run=True, finite_ML_obstructed=False, iterations=int(result.nit), function_evaluations=int(result.nfev), stationary=bool(stationary), runaway_log_weight=runaway, max_abs_log_weight=float(np.max(np.abs(result.x))), gradient_tolerance=float(gradient_tolerance), objective_kind='mean_weighted_ML' if l2 == 0 else 'mean_weighted_penalized_ML', global_optimum_certified=False, identifiability_certified=False, missing_observations_marginalized=True, distinct_observation_patterns=sum((len(g['observations']) for g in prepared.values())), prior_groups=len(prepared))
    model, diagnostics = checkpoint(result.x, final=final)
    if not converged and require_convergence:
        raise FitConvergenceError(model, diagnostics)
    return (model, diagnostics)
adapt = fit

def export_parameters(model, path, *, sequence=None, topology=None, diagnostics=None, overwrite=False):
    if model.metadata.get('origin') in ('fitted', 'train194_adaptation') and (not model.metadata.get('converged', False)):
        raise ValueError('cannot export an unconverged adaptation as usable parameters')
    arrays = {}
    if sequence is not None:
        segments, eligible, e, _ = _observations(sequence, topology)
        lv, lw = model.site_parameters(sequence)
        matrices = transfer_log_matrices(lv, lw, e)
        for _, stop in segments:
            for p, (_, centre) in enumerate(PAIRS):
                matrices[stop - 1, p, 2 * centre + 1] = -np.inf
        arrays = dict(sequence=np.array(sequence), segments=np.asarray(segments, int), eligible=eligible, log_transfers=matrices, log_initial=np.array([0.0, 0.0, -np.inf, -np.inf]), log_final=np.zeros(4))
    save_parameters(model, path, diagnostics=diagnostics, extra_arrays=arrays, overwrite=overwrite)

def load_published(name='doig1994_figure2_reference'):
    """Compatibility alias for the illustrative Doig example; not pretrained weights."""
    return load_doig_example(name)

def load_fitted(path=None):
    """Load embedded or external fitted LR weights with their training diagnostics."""
    if path is None:
        meta = deepcopy(_FITTED_METADATA)
        if meta['schema'] != SCHEMA or meta['amino_acids'] != AMINO_ACIDS:
            raise ValueError('incompatible LR parameter schema')
        model = LRModel(_FITTED_LOG_V, _FITTED_LOG_W, meta['mode'], meta['model_metadata'])
        diagnostics = meta['diagnostics']
    else:
        model, diagnostics = load_parameters(path)
    if model.metadata.get('origin') not in ('fitted', 'train194_adaptation'):
        raise ValueError('expected fitted LR weights, not illustrative or unspecified parameters')
    if not model.metadata.get('converged') or diagnostics.get('converged') is False:
        raise ValueError('fitted LR weights are not converged')
    return (model, diagnostics)

def forward_backward(model, sequence, *, topology, record=None, states=None, runs=False):
    """Exact occupancy and optional maximal-segment statistics; angles are radians."""
    return infer(model, sequence, topology=topology, record=record, states=states, runs=runs)
