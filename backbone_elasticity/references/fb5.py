from __future__ import annotations
from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, roots_legendre
from .kent_distribution import _KentNormalizer, _kent_objective, _rotation
ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'
SS_ALPHABET = 'HEC'
STATES = 75
_ARRAYS = ('initial', 'transition', 'aa', 'ss', 'concentration', 'beta', 'axes')
from .paths import reference_file
from .runtime import fb5_build_command
_K_BOUNDS = (1e-08, 1000000.0)
_RHO_MAX = 1.0 - 1e-10

def _normalize(p):
    p = np.asarray(p, float)
    if np.any(~np.isfinite(p)) or np.any(p < 0) or np.any(p.sum(-1) <= 0):
        raise ValueError('invalid categorical probability table')
    return p / p.sum(-1, keepdims=True)

def validate_model(model):
    """Validate without repairing or mutating fitted parameters."""
    shapes = dict(initial=(75,), transition=(75, 75), aa=(75, 20), ss=(75, 3), concentration=(75,), beta=(75,), axes=(75, 3, 3))
    if model.get('alphabet') != ALPHABET or model.get('support') != 'full_sphere':
        raise ValueError('expected canonical 75-state, full-sphere FB5 model')
    for key, shape in shapes.items():
        value = np.asarray(model[key])
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError('invalid model array: ' + key)
    for key in ('initial', 'transition', 'aa', 'ss'):
        p = model[key]
        if np.any(p < 0) or not np.allclose(p.sum(-1), 1.0, atol=2e-10, rtol=0):
            raise ValueError('unnormalized probability table: ' + key)
    k, b, axes = (model['concentration'], model['beta'], model['axes'])
    if np.any(b < 0) or np.any(k <= 2 * b):
        raise ValueError('Kent parameters must satisfy kappa>2*beta>=0')
    if np.max(np.abs(axes @ axes.transpose(0, 2, 1) - np.eye(3))) > 2e-09:
        raise ValueError('Kent ROW axes must be orthonormal')
    return model

def _upstream_sections(path):
    sections = {}
    key, lines = (None, [])
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if line.startswith('#'):
            if key is not None:
                sections[key] = np.fromstring(' '.join(lines).replace(',', ' '), sep=' ')
            key, lines = (line[1:].strip(), [])
        elif line.strip():
            lines.append(line)
    if key is not None:
        sections[key] = np.fromstring(' '.join(lines).replace(',', ' '), sep=' ')
    return sections

def load_published(path=None):
    path = Path(path) if path is not None else reference_file('journal.pcbi.0020131.sd001.txt')
    mean_angles = None
    if path.read_text(encoding='utf-8').lstrip().startswith('<'):
        root = ET.parse(path).getroot()
        if int(root.findtext('Size')) != STATES:
            raise ValueError('published FB5 requires exactly 75 states')
        m = dict(initial=np.zeros(75), transition=np.zeros((75, 75)), aa=np.zeros((75, 20)), ss=np.zeros((75, 3)), concentration=np.zeros(75), beta=np.zeros(75), axes=np.zeros((75, 3, 3)))
        for node in root.find('HiddenNode_Initialisation').findall('H'):
            m['initial'][int(node.attrib['h'])] = float(node.text)
        for node in root.find('HiddenNode_Transition').findall('HPrev'):
            for child in node.findall('HNext'):
                m['transition'][int(node.attrib['h']), int(child.attrib['h'])] = float(child.text)
        for name, field, tag, attr, alphabet in (('AminoAcid_Emission', 'aa', 'AA', 'type', ALPHABET), ('SecondaryStructure_Emission', 'ss', 'SS', 'class', SS_ALPHABET)):
            for node in root.find(name).findall('H'):
                for child in node.findall(tag):
                    m[field][int(node.attrib['h']), alphabet.index(child.attrib[attr])] = float(child.text)
        for node in root.find('FB5_Emission').findall('H'):
            j = int(node.attrib['h'])
            m['concentration'][j] = float(node.findtext('Kappa'))
            m['beta'][j] = float(node.findtext('Beta'))
            for child in node.findall('Gamma'):
                m['axes'][j, int(child.attrib['n'])] = np.fromstring(child.text, sep=' ')
        mean_angles = np.empty((75, 2))
        for node in root.find('FB5_Emission').findall('H'):
            mean_angles[int(node.attrib['h'])] = np.deg2rad(np.fromstring(node.findtext('Mean_Theta_Tau'), sep=' '))
        source_format = '2006_Dataset_S1_XML'
    else:
        s = _upstream_sections(path)

        def field(suffix, shape):
            found = [v for k, v in s.items() if k.endswith('_' + suffix)]
            if len(found) != 1:
                raise ValueError('missing/ambiguous upstream field: ' + suffix)
            return found[0].reshape(shape).copy()
        m = dict(initial=field('DISCRETE_HIDDEN_START', (75,)), transition=field('DISCRETE_HIDDEN_TRANSITION', (75, 75)), aa=field('DISCRETE_AA_EMISSION', (75, 20)), ss=field('DISCRETE_SS_EMISSION', (75, 3)), concentration=field('FB5_FB5_KAPPA', (75,)), beta=field('FB5_FB5_BETA', (75,)), axes=np.stack([field('FB5_FB5_E' + str(i), (75, 3)) for i in (1, 2, 3)], 1))
        source_format = 'BackboneDBN_0.24_parameter_text'
    repairs = {}
    for name in ('initial', 'transition', 'aa', 'ss'):
        old = m[name]
        m[name] = _normalize(old)
        repairs[name + '_maximum_change'] = float(np.max(np.abs(old - m[name])))
    axes = m['axes']
    u, _, vh = np.linalg.svd(axes)
    m['axes'] = u @ vh
    repairs['axes_maximum_change'] = float(np.max(np.abs(axes - m['axes'])))
    if mean_angles is not None:
        means = np.stack((np.arccos(np.clip(m['axes'][:, 0, 0], -1, 1)), np.arctan2(m['axes'][:, 0, 2], m['axes'][:, 0, 1])), -1)
        error = float(np.rad2deg(np.max(np.abs(np.angle(np.exp(1j * (means - mean_angles)))))))
        repairs['published_mean_angle_max_error_degrees'] = error
        if error > 0.011:
            raise ValueError('loaded axes disagree with published theta/tau mean-angle convention')
    m.update(alphabet=ALPHABET, support='full_sphere', metadata=dict(origin='published', source=str(path.absolute()), source_format=source_format, paper_doi='10.1371/journal.pcbi.0020131', rounding_repairs=repairs, normalization='exact_scaled_quadrature', ss_alphabet=SS_ALPHABET, sampler_support='full sphere, no theta truncation'))
    sidecar = path.with_suffix(path.suffix + '.json')
    if sidecar.is_file():
        saved = json.loads(sidecar.read_text(encoding='utf-8'))
        if saved.get('model') == 'FB5_HMM_75':
            m['metadata'].update(saved.get('metadata', {}))
            m['metadata']['loaded_from_upstream_export'] = str(path)
    return validate_model(m)

def canonical_angles(angles, convention='paper'):
    a = np.array(angles, float, copy=True)
    if a.ndim < 2 or a.shape[-1] != 2:
        raise ValueError('angles must end in length,2')
    if convention == 'curvature':
        a[..., 0] = np.pi - a[..., 0]
    elif convention not in ('paper', 'native'):
        raise ValueError('angle_convention must be paper/native/curvature')
    a[..., 1] = (a[..., 1] + np.pi) % (2 * np.pi) - np.pi
    return a

def angle_vectors(angles):
    a = np.asarray(angles, float)
    t, p = (a[..., 0], a[..., 1])
    return np.stack((np.cos(t), np.sin(t) * np.cos(p), np.sin(t) * np.sin(p)), -1)

def _log_kernel(model, vectors):
    dots = np.einsum('...d,kad->...ka', vectors, model['axes'])
    return model['concentration'] * (dots[..., 0] - 1) + model['beta'] * (dots[..., 1] ** 2 - dots[..., 2] ** 2)

def log_normalizers(model, normalizer=None, shifted=False):
    """Exact log C, or log C-kappa for stable concentrated-state arithmetic."""
    norm = normalizer or _KentNormalizer()
    values = np.array([norm.evaluate(float(k), float(b))[0] for k, b in zip(model['concentration'], model['beta'])])
    return values if shifted else values + model['concentration']

class PartialAngleQuadratureError(FloatingPointError):
    """Partial-angle integration failure with reproducible state/angle context."""

    def __init__(self, message, context):
        super().__init__(message)
        self.check_context = context

def _partial_harmonics(model, state, angle, observed):
    axes, k, beta = (model['axes'][state], model['concentration'][state], model['beta'][state])
    quadratic = beta * (np.outer(axes[1], axes[1]) - np.outer(axes[2], axes[2]))
    if observed == 0:
        co, si = (math.cos(angle), math.sin(angle))
        return np.array((k * axes[0, 1] * si + 2 * quadratic[0, 1] * co * si, k * axes[0, 2] * si + 2 * quadratic[0, 2] * co * si, 0.5 * si * si * (quadratic[1, 1] - quadratic[2, 2]), si * si * quadratic[1, 2]))
    direction = np.array((0.0, math.cos(angle), math.sin(angle)))
    return np.array((k * axes[0, 0], k * float(axes[0] @ direction), 0.5 * (quadratic[0, 0] - float(direction @ quadratic @ direction)), float(quadratic[0] @ direction)))

def _partial_peak_partition(coefficients, observed):
    a, b, c, d = coefficients
    lower, upper = (-np.pi, np.pi) if observed == 0 else (0.0, np.pi)
    polynomial = np.array((d + 1j * c, 0.5 * (b + 1j * a), 0.0, 0.5 * (b - 1j * a), d - 1j * c))
    scale = float(np.max(np.abs(polynomial)))
    points = {float(lower), float(upper)}
    if scale > 0:
        for root in np.roots(np.trim_zeros(polynomial / scale, 'f')):
            q = float(np.angle(root))
            if observed == 1 and q < 0:
                q += 2 * np.pi
            if lower <= q <= upper:
                points.add(q)
    critical = sorted(points)
    values = [a * math.cos(q) + b * math.sin(q) + c * math.cos(2 * q) + d * math.sin(2 * q) for q in critical]
    anchor = critical[int(np.argmax(values))]
    curvature_bound = abs(a) + abs(b) + 4 * (abs(c) + abs(d))
    for q in critical:
        slope = -a * math.sin(q) + b * math.cos(q) - 2 * c * math.sin(2 * q) + 2 * d * math.cos(2 * q)
        width = 1 / max(1.0, math.sqrt(curvature_bound), abs(slope))
        for multiplier in (1.0, 4.0, 16.0, 64.0):
            for sign in (-1.0, 1.0):
                point = q + sign * multiplier * width
                if observed == 0:
                    point = (point + np.pi) % (2 * np.pi) - np.pi
                if lower < point < upper:
                    points.add(float(point))
    return (anchor, np.array(sorted(points)))

def _refined_partial_state(model, state, angle, observed, tol):
    """Resolve a difficult state by peak-partitioned, centered quadrature."""
    coefficients = _partial_harmonics(model, state, angle, observed)
    a, b, c, d = coefficients
    anchor, points = _partial_peak_partition(coefficients, observed)
    pair = np.array(((angle, anchor),)) if observed == 0 else np.array(((anchor, angle),))
    origin = angle_vectors(pair)[0]
    axes = model['axes'][state]
    dots = axes @ origin
    base = float(model['concentration'][state] * (dots[0] - 1) + model['beta'][state] * (dots[1] ** 2 - dots[2] ** 2))
    previous, history = (None, [])
    result = None
    for order in (16, 32, 64, 128, 256, 512):
        nodes, weights = roots_legendre(order)
        halves = 0.5 * np.diff(points)
        midpoints = 0.5 * (points[:-1] + points[1:])
        q = (midpoints[:, None] + halves[:, None] * nodes).ravel()
        quadrature_weights = (halves[:, None] * weights).ravel()
        half_delta = 0.5 * (q - anchor)
        middle = 0.5 * (q + anchor)
        delta = -2 * a * np.sin(middle) * np.sin(half_delta) + 2 * b * np.cos(middle) * np.sin(half_delta) - 2 * c * np.sin(q + anchor) * np.sin(q - anchor) + 2 * d * np.cos(q + anchor) * np.sin(q - anchor)
        if observed == 0:
            vectors = angle_vectors(np.column_stack((np.full(len(q), angle), q)))
            measure = np.full(len(q), math.sin(angle))
        else:
            vectors = angle_vectors(np.column_stack((q, np.full(len(q), angle))))
            measure = np.sin(q)
        terms = delta + np.log(quadrature_weights) + np.log(measure)
        shift = float(np.max(terms))
        scaled = np.exp(terms - shift)
        mass = float(scaled.sum())
        if not np.isfinite(mass) or mass <= 0:
            break
        probabilities = scaled / mass
        log_relative = shift + math.log(mass)
        mean = probabilities @ vectors
        second = np.einsum('n,ni,nj->ij', probabilities, vectors, vectors)
        result = (base + log_relative, mean, second)
        current = (log_relative, mean, second)
        entry = dict(order=order, nodes=len(q), log_total=float(result[0]), log_integral_relative_to_anchor=log_relative)
        if previous is not None:
            entry.update(log_mass_difference=abs(log_relative - previous[0]), log_total_difference=abs(result[0] - (base + previous[0])), mean_difference=float(np.max(np.abs(mean - previous[1]))), second_difference=float(np.max(np.abs(second - previous[2]))))
            history.append(entry)
            if max(entry['log_mass_difference'], entry['log_total_difference'], entry['mean_difference'], entry['second_difference']) < tol:
                return (result, dict(anchor=anchor, kernel_at_anchor=base, coefficients=coefficients.tolist(), breakpoints=points.tolist(), history=history))
        else:
            history.append(entry)
        previous = current
    context = dict(state=int(state), kappa=float(model['concentration'][state]), beta=float(model['beta'][state]), axes=model['axes'][state].tolist(), observed_coordinate='theta' if observed == 0 else 'tau', observed_angle_radians=float(angle), tolerance=tol, anchor=anchor, kernel_at_anchor=base, coefficients=coefficients.tolist(), breakpoints=points.tolist(), refined_history=history)
    raise PartialAngleQuadratureError('peak-partitioned partial-angle quadrature did not converge', context)

def _curve_integral(model, angle, observed, shifted_norm, moments=False, tol=2e-09, diagnostics=None):
    previous, history = (None, [])
    for order in (64, 128, 256, 512, 1024, 2048, 4096):
        nodes, weights = roots_legendre(order)
        if observed == 0:
            theta = np.full(order, angle)
            tau = np.pi * nodes
            measure = weights * np.pi * math.sin(angle)
        else:
            theta = 0.5 * np.pi * (nodes + 1)
            tau = np.full(order, angle)
            measure = weights * 0.5 * np.pi * np.sin(theta)
        if np.any(measure <= 0):
            raise ValueError('a theta observation at a pole has zero angular density')
        vectors = angle_vectors(np.column_stack((theta, tau)))
        terms = _log_kernel(model, vectors) + np.log(measure[:, None])
        shift = np.max(terms, axis=0)
        scaled = np.exp(terms - shift)
        mass = scaled.sum(0)
        total = shift + np.log(mass)
        probs = scaled / mass
        mean = probs.T @ vectors
        second = np.einsum('nk,ni,nj->kij', probs, vectors, vectors)
        current = (total, mean, second)
        item = dict(order=order, log_total=total.copy())
        if previous is not None:
            delta_log = np.abs(total - previous[0])
            delta_mean = np.max(np.abs(mean - previous[1]), axis=-1)
            delta_second = np.max(np.abs(second - previous[2]), axis=(-2, -1))
            item.update(log_mass_difference=delta_log, mean_difference=delta_mean, second_difference=delta_second)
            state_error = np.maximum(np.maximum(delta_log, delta_mean), delta_second)
            if np.all(state_error < tol):
                return (total - shifted_norm, mean if moments else None, second if moments else None)
        history.append(item)
        previous = current
    unresolved = np.flatnonzero(~(state_error < tol))
    event = dict(method='peak_partition_after_global_order_4096', tolerance=tol, observed_coordinate='theta' if observed == 0 else 'tau', observed_angle_radians=float(angle), states=[])
    for state in unresolved:
        info = dict(state=int(state), kappa=float(model['concentration'][state]), beta=float(model['beta'][state]), axes=model['axes'][state].tolist(), shifted_log_normalizer=float(shifted_norm[state]), global_history=[{key: int(value) if key == 'order' else float(value[state]) for key, value in row.items()} for row in history])
        try:
            (value, first, covariance), detail = _refined_partial_state(model, int(state), angle, observed, tol)
        except PartialAngleQuadratureError as error:
            info.update(error.check_context)
            event['states'].append(info)
            error.check_context = event
            raise
        total[state], mean[state], second[state] = (value, first, covariance)
        info.update(status='resolved', refined=detail)
        event['states'].append(info)
    if diagnostics is not None:
        diagnostics.append(event)
    return (total - shifted_norm, mean if moments else None, second if moments else None)

def _record(record, angle_convention):
    sequence = record['sequence']
    if not isinstance(sequence, str) or not sequence or any((a not in ALPHABET for a in sequence)):
        raise ValueError('sequence must contain canonical uppercase amino acids')
    a = canonical_angles(record['angles'], angle_convention)
    mask = np.asarray(record['mask'])
    if a.shape != (len(sequence), 2) or mask.shape != a.shape or mask.dtype.kind != 'b':
        raise ValueError('angles/mask must be float[L,2]/bool[L,2]')
    if not np.isfinite(a[mask]).all():
        raise ValueError('observed angles must be finite')
    if np.any(mask[:, 0] & ((a[:, 0] <= 0) | (a[:, 0] >= np.pi))):
        raise ValueError('observed theta must lie strictly between 0 and pi')
    weight = float(record.get('weight', 1.0))
    if not np.isfinite(weight) or weight < 0:
        raise ValueError('record weight must be finite and nonnegative')
    return dict(sequence=sequence, angles=a, mask=mask.copy(), weight=weight, protein_id=record.get('protein_id'))

def angular_log_emissions(model, angles, mask=None, *, angle_convention='paper', measure='sphere', normalizer=None, return_moments=False, quadrature_diagnostics=None):
    if measure not in ('sphere', 'angles'):
        raise ValueError('measure must be sphere or angles')
    a = canonical_angles(angles, angle_convention)
    mask = np.ones_like(a, bool) if mask is None else np.asarray(mask, bool)
    if a.ndim != 2 or mask.shape != a.shape:
        raise ValueError('expected angles/mask [L,2]')
    if not np.isfinite(a[mask]).all() or np.any(mask[:, 0] & ((a[:, 0] <= 0) | (a[:, 0] >= np.pi))):
        raise ValueError('invalid observed angle')
    norm = log_normalizers(model, normalizer, shifted=True)
    out = np.zeros((len(a), STATES))
    first = np.zeros((len(a), STATES, 3)) if return_moments else None
    second = np.zeros((len(a), STATES, 3, 3)) if return_moments else None
    full = mask.all(-1)
    x = angle_vectors(a[full])
    out[full] = _log_kernel(model, x) - norm
    if measure == 'angles':
        out[full] += np.log(np.sin(a[full, 0]))[:, None]
    if return_moments:
        first[full] = x[:, None]
        second[full] = np.einsum('ni,nj->nij', x, x)[:, None]
    for i in np.flatnonzero(mask.any(-1) & ~full):
        observed = int(not mask[i, 0])
        detail = []
        try:
            out[i], mean, covariance = _curve_integral(model, a[i, observed], observed, norm, return_moments, diagnostics=detail)
        except PartialAngleQuadratureError as error:
            error.check_context = dict(error.check_context, residue_position=int(i))
            raise
        if quadrature_diagnostics is not None:
            quadrature_diagnostics.extend((dict(event, residue_position=int(i)) for event in detail))
        if return_moments:
            first[i], second[i] = (mean, covariance)
    return (out, first, second) if return_moments else out

def log_emissions(model, record, *, angle_convention='paper', measure='sphere', normalizer=None):
    """Joint amino-acid and observed-geometry log emission; SS sums to one."""
    r = _record(record, angle_convention)
    indices = [ALPHABET.index(a) for a in r['sequence']]
    with np.errstate(divide='ignore'):
        aa = np.log(model['aa'][:, indices].T)
    return aa + angular_log_emissions(model, r['angles'], r['mask'], measure=measure, normalizer=normalizer)

def forward_backward(model, log_emission):
    e = np.asarray(log_emission, float)
    if e.ndim != 2 or e.shape[0] == 0 or e.shape[1] != STATES or np.isnan(e).any() or np.isposinf(e).any():
        raise ValueError('invalid log emission array')
    with np.errstate(divide='ignore'):
        lt = np.log(model['transition'])
        start = np.log(model['initial'])
    alpha, beta = (np.empty_like(e), np.zeros_like(e))
    alpha[0] = start + e[0]
    for i in range(1, len(e)):
        alpha[i] = logsumexp(alpha[i - 1, :, None] + lt, axis=0) + e[i]
    ll = float(logsumexp(alpha[-1]))
    if not np.isfinite(ll):
        raise FloatingPointError('observations have zero/nonfinite likelihood')
    xi = np.zeros((STATES, STATES))
    for i in range(len(e) - 2, -1, -1):
        beta[i] = logsumexp(lt + e[i + 1] + beta[i + 1], axis=1)
        z = alpha[i, :, None] + lt + e[i + 1] + beta[i + 1]
        xi += np.exp(z - logsumexp(z))
    lg = alpha + beta
    gamma = np.exp(lg - logsumexp(lg, axis=1, keepdims=True))
    return dict(log_likelihood=ll, gamma=gamma, xi=xi, log_alpha=alpha)

def infer_hidden(model, record, *, angle_convention='paper', measure='sphere'):
    return forward_backward(model, log_emissions(model, record, angle_convention=angle_convention, measure=measure))

def conditional_log_likelihood(model, record, *, angle_convention='paper', measure='angles'):
    """log p(observed angles | AA), using the SAME emissions and boundaries."""
    joint = infer_hidden(model, record, angle_convention=angle_convention, measure=measure)['log_likelihood']
    with np.errstate(divide='ignore'):
        aa = np.log(model['aa'][:, [ALPHABET.index(a) for a in record['sequence']]].T)
    return joint - forward_backward(model, aa)['log_likelihood']

def sample_hidden(model, sequence, count=1, seed=0, record=None):
    """Independent forward-backtrack draws, optionally conditioned on geometry."""
    rng = np.random.default_rng(seed)
    if not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError('count must be a positive integer')
    if record is None:
        record = dict(sequence=sequence, angles=np.zeros((len(sequence), 2)), mask=np.zeros((len(sequence), 2), bool))
    elif record['sequence'] != sequence:
        raise ValueError('record sequence differs from requested sequence')
    result = infer_hidden(model, record)
    alpha = result['log_alpha']
    h = np.empty((count, len(sequence)), np.int32)
    h[:, -1] = rng.choice(STATES, size=count, p=np.exp(alpha[-1] - logsumexp(alpha[-1])))
    with np.errstate(divide='ignore'):
        lt = np.log(model['transition'])
    for i in range(len(sequence) - 2, -1, -1):
        p = alpha[i][None, :] + lt[:, h[:, i + 1]].T
        p = np.exp(p - logsumexp(p, axis=1, keepdims=True))
        h[:, i] = np.minimum((rng.random((count, 1)) > np.cumsum(p, axis=1)).sum(1), STATES - 1)
    return h

def ca_coordinates(angles, bond_length=3.8):
    a = np.asarray(angles, float)
    if a.ndim < 2 or a.shape[-1] != 2 or a.shape[-2] < 1 or (not np.isfinite(bond_length)) or (bond_length <= 0):
        raise ValueError('invalid angles or bond length')
    xyz = np.zeros(a.shape[:-1] + (3,))
    length = a.shape[-2]
    if length > 1:
        xyz[..., 1, 0] = bond_length
    if length > 2:
        t = a[..., 1, 0]
        xyz[..., 2, 0] = bond_length * (1 - np.cos(t))
        xyz[..., 2, 1] = bond_length * np.sin(t)
    for i in range(3, length):
        t, p = (a[..., i - 1, 0], a[..., i - 1, 1])
        tangent = (xyz[..., i - 1, :] - xyz[..., i - 2, :]) / bond_length
        normal = np.cross(xyz[..., i - 2, :] - xyz[..., i - 3, :], tangent)
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
        inplane = np.cross(normal, tangent)
        xyz[..., i, :] = xyz[..., i - 1, :] + bond_length * (-np.cos(t)[..., None] * tangent + np.sin(t)[..., None] * (np.cos(p)[..., None] * inplane + np.sin(p)[..., None] * normal))
    if not np.isfinite(xyz).all():
        raise FloatingPointError('degenerate CA reconstruction')
    return xyz

def angles_from_ca(coordinates):
    """Independent signed geometric extraction, returning angles and masks."""
    xyz = np.asarray(coordinates, float)
    if xyz.ndim < 2 or xyz.shape[-1] != 3 or (not np.isfinite(xyz).all()):
        raise ValueError('expected finite [...,L,3] coordinates')
    out = np.full(xyz.shape[:-1] + (2,), np.nan)
    mask = np.zeros(out.shape, bool)
    v = np.diff(xyz, axis=-2)
    u = v / np.linalg.norm(v, axis=-1, keepdims=True)
    if xyz.shape[-2] >= 3:
        out[..., 1:-1, 0] = np.arccos(np.clip(-np.sum(u[..., :-1, :] * u[..., 1:, :], -1), -1, 1))
        mask[..., 1:-1, 0] = True
    if xyz.shape[-2] >= 4:
        n1 = np.cross(u[..., :-2, :], u[..., 1:-1, :])
        n2 = np.cross(u[..., 1:-1, :], u[..., 2:, :])
        out[..., 2:-1, 1] = np.arctan2(np.sum(np.cross(n1, n2) * u[..., 1:-1, :], -1), np.sum(n1 * n2, -1))
        mask[..., 2:-1, 1] = True
    return (out, mask)

def observations_from_ca(coordinates, peptide_connected=None):
    xyz = np.asarray(coordinates, float)
    if xyz.ndim < 2 or xyz.shape[-1] != 3 or xyz.shape[-2] < 1:
        raise ValueError('expected CA [...,L,3]')
    length = xyz.shape[-2]
    shape = xyz.shape[:-2] + (max(0, length - 1),)
    if peptide_connected is None:
        connected = np.ones(shape, bool)
    else:
        raw = np.asarray(peptide_connected)
        if raw.dtype.kind != 'b':
            raise ValueError('peptide_connected must be boolean')
        connected = np.broadcast_to(raw, shape).copy()
    finite = np.isfinite(xyz).all(-1)
    valid_bond = connected & finite[..., :-1] & finite[..., 1:]
    safe = np.where(np.isfinite(xyz), xyz, 0.0)
    v = np.diff(safe, axis=-2)
    norms = np.linalg.norm(v, axis=-1)
    valid_bond &= norms > 1e-10
    u = np.divide(v, norms[..., None], out=np.zeros_like(v), where=norms[..., None] > 1e-10)
    out = np.full(xyz.shape[:-1] + (2,), np.nan)
    mask = np.zeros(out.shape, bool)
    if length >= 3:
        ok = valid_bond[..., :-1] & valid_bond[..., 1:]
        cosine = np.clip(-np.sum(u[..., :-1, :] * u[..., 1:, :], -1), -1, 1)
        ok &= np.abs(cosine) < 1 - 1e-14
        out[..., 1:-1, 0] = np.where(ok, np.arccos(cosine), np.nan)
        mask[..., 1:-1, 0] = ok
    if length >= 4:
        n1 = np.cross(u[..., :-2, :], u[..., 1:-1, :])
        n2 = np.cross(u[..., 1:-1, :], u[..., 2:, :])
        ok = valid_bond[..., :-2] & valid_bond[..., 1:-1] & valid_bond[..., 2:]
        ok &= (np.linalg.norm(n1, axis=-1) > 1e-07) & (np.linalg.norm(n2, axis=-1) > 1e-07)
        values = np.arctan2(np.sum(np.cross(n1, n2) * u[..., 1:-1, :], -1), np.sum(n1 * n2, -1))
        out[..., 2:-1, 1] = np.where(ok, values, np.nan)
        mask[..., 2:-1, 1] = ok
    return (out, mask)

def observations_from_backbone(bb, peptide_connected=None):
    bb = np.asarray(bb, float)
    if bb.ndim < 3 or bb.shape[-2:] != (3, 3):
        raise ValueError('expected N/CA/C backbone [...,L,3,3]')
    return observations_from_ca(bb[..., 1, :], peptide_connected)

def _expectation(model, records, normalizer):
    stats = dict(initial=np.zeros(75), transition=np.zeros((75, 75)), aa=np.zeros((75, 20)), weight=np.zeros(75), first=np.zeros((75, 3)), second=np.zeros((75, 3, 3)), loglik=0.0, total_weight=0.0, weighted_residues=0.0, weighted_angular_sites=0.0, partial_angle_quadrature=[])
    for record_index, r in enumerate(records):
        w = r['weight']
        if w == 0:
            continue
        detail = []
        try:
            geo, first, second = angular_log_emissions(model, r['angles'], r['mask'], normalizer=normalizer, return_moments=True, quadrature_diagnostics=detail)
        except PartialAngleQuadratureError as error:
            error.check_context = dict(error.check_context, record_index=record_index, protein_id=r.get('protein_id'), sequence=r['sequence'])
            raise
        stats['partial_angle_quadrature'].extend((dict(event, record_index=record_index, protein_id=r.get('protein_id')) for event in detail))
        indices = np.array([ALPHABET.index(a) for a in r['sequence']])
        with np.errstate(divide='ignore'):
            e = geo + np.log(model['aa'][:, indices].T)
        result = forward_backward(model, e)
        gamma = w * result['gamma']
        stats['loglik'] += w * result['log_likelihood']
        stats['initial'] += gamma[0]
        stats['transition'] += w * result['xi']
        np.add.at(stats['aa'].T, indices, gamma)
        observed = r['mask'].any(-1)
        g = gamma[observed]
        stats['weight'] += g.sum(0)
        stats['first'] += np.einsum('nk,nkd->kd', g, first[observed])
        stats['second'] += np.einsum('nk,nkij->kij', g, second[observed])
        stats['total_weight'] += w
        stats['weighted_residues'] += w * len(indices)
        stats['weighted_angular_sites'] += w * observed.sum()
    expected = (stats['total_weight'], stats['weighted_residues'] - stats['total_weight'], stats['weighted_residues'], stats['weighted_angular_sites'])
    actual = tuple((stats[k].sum() for k in ('initial', 'transition', 'aa', 'weight')))
    if max((abs(a - b) / max(1.0, b) for a, b in zip(actual, expected))) > 2e-09:
        raise FloatingPointError('weighted posterior count/boundary mass check failed')
    return stats

def _categorical_mle(counts, previous):
    total = counts.sum(-1, keepdims=True)
    return np.divide(counts, total, out=previous.copy(), where=total > 0)

def _kent_initial_coordinates(kappa, beta):
    """Accept roundoff from our own bounded update, preserving the same bounds."""
    kappa, beta = (float(kappa), float(beta))
    lower, upper = _K_BOUNDS
    epsilon = 32 * np.finfo(float).eps
    if not np.isfinite(kappa) or not np.isfinite(beta) or kappa <= 0:
        raise ValueError('Kent initialization is outside disclosed numeric search bounds')
    rho = 2 * beta / kappa
    if kappa < lower * (1 - epsilon) or kappa > upper * (1 + epsilon) or rho < -epsilon or (rho > _RHO_MAX + epsilon):
        raise ValueError('Kent initialization is outside disclosed numeric search bounds')
    kappa = min(upper, max(lower, kappa))
    rho = min(_RHO_MAX, max(0.0, rho))
    return np.array((math.log(kappa), rho))

def _maximize(model, stats, normalizer, optimizer_maxiter, gtol):
    fitted = deepcopy(model)
    for name in ('initial', 'transition', 'aa'):
        fitted[name] = _categorical_mle(stats[name], model[name])
    reports = []
    for state, weight in enumerate(stats['weight']):
        if weight == 0:
            reports.append(dict(state=state, occupied=False, converged=True, status='unidentified_no_geometry'))
            continue
        base = model['axes'][state]
        k, b = (model['concentration'][state], model['beta'][state])
        p0 = np.r_[np.zeros(3), _kent_initial_coordinates(k, b)]
        mean, second = (stats['first'][state] / weight, stats['second'][state] / weight)
        bounds = [(None, None)] * 3 + [(math.log(_K_BOUNDS[0]), math.log(_K_BOUNDS[1])), (0.0, _RHO_MAX)]

        def objective(p):
            v, g = _kent_objective(p, base, mean, second, normalizer)
            if not np.isfinite(v) or not np.isfinite(g).all():
                raise FloatingPointError('nonfinite exact Kent objective/gradient')
            return (v, g)
        before, _ = objective(p0)
        result = minimize(objective, p0, method='L-BFGS-B', jac=True, bounds=bounds, options=dict(maxiter=optimizer_maxiter, maxls=40, ftol=1e-14, gtol=gtol * 0.25))
        value, _ = objective(result.x)
        rotation, _ = _rotation(result.x[:3])
        candidate_axes = base @ rotation
        fresh = result.x.copy()
        fresh[:3] = 0.0
        _, gradient = _kent_objective(fresh, candidate_axes, mean, second, normalizer)
        projected = gradient.copy()
        for j in (3, 4):
            low, high = bounds[j]
            if result.x[j] <= low + 1e-09 and gradient[j] > 0 or (result.x[j] >= high - 1e-09 and gradient[j] < 0):
                projected[j] = 0.0
        gradmax = float(np.max(np.abs(projected)))
        numeric_bound = bool(result.x[3] <= bounds[3][0] + 1e-07 or result.x[3] >= bounds[3][1] - 1e-07 or result.x[4] >= _RHO_MAX - 1e-07)
        accepted = bool(value <= before)
        if accepted:
            fitted['axes'][state] = candidate_axes
            fitted['concentration'][state] = math.exp(result.x[3])
            fitted['beta'][state] = 0.5 * fitted['concentration'][state] * result.x[4]
        reports.append(dict(state=state, occupied=True, weight=float(weight), accepted=accepted, converged=bool(accepted and result.success and (gradmax <= gtol) and (not numeric_bound)), optimizer_success=bool(result.success), projected_gradient=gradmax, numeric_bound=numeric_bound, status=str(result.message), nit=int(result.nit), nfev=int(result.nfev), q_gain=float(weight * (before - value))))
    validate_model(fitted)
    return (fitted, reports)

def _parameter_change(old, new):
    changes = [float(np.max(np.abs(old[k] - new[k]))) for k in ('initial', 'transition', 'aa')]
    changes.append(float(np.max(np.abs(np.log(old['concentration'] / new['concentration'])))))
    changes.append(float(np.max(np.abs(2 * old['beta'] / old['concentration'] - 2 * new['beta'] / new['concentration']))))
    for m in (old, new):
        if m is old:
            a0 = m['concentration'][:, None] * m['axes'][:, 0]
            b0 = m['beta'][:, None, None] * (np.einsum('ki,kj->kij', m['axes'][:, 1], m['axes'][:, 1]) - np.einsum('ki,kj->kij', m['axes'][:, 2], m['axes'][:, 2]))
        else:
            a1 = m['concentration'][:, None] * m['axes'][:, 0]
            b1 = m['beta'][:, None, None] * (np.einsum('ki,kj->kij', m['axes'][:, 1], m['axes'][:, 1]) - np.einsum('ki,kj->kij', m['axes'][:, 2], m['axes'][:, 2]))
    changes.extend([float(np.max(np.abs(a1 - a0) / (1 + np.abs(a0)))), float(np.max(np.abs(b1 - b0) / (1 + np.abs(b0))))])
    return max(changes)

def _prepare_fit_records(records, angle_convention, training_protein_ids=None, expected_proteins=None, record_protein_ids=None):

    def identifier(value):
        if value is None:
            return None
        text = str(value)
        if not text or text != text.strip():
            raise ValueError('protein IDs must be nonempty without surrounding whitespace')
        return text
    rs = [_record(r, angle_convention) for r in records]
    for r in rs:
        r['protein_id'] = identifier(r['protein_id'])
    if record_protein_ids is not None:
        provided = [identifier(value) for value in record_protein_ids]
        if len(provided) != len(rs) or any((value is None for value in provided)):
            raise ValueError('record_protein_ids must provide one nonmissing ID per conformation')
        for index, (r, supplied) in enumerate(zip(rs, provided)):
            existing = r['protein_id']
            if existing is not None and existing != supplied:
                raise ValueError('protein identity mismatch at record %d: record=%r, provided=%r' % (index, existing, supplied))
            r['protein_id'] = supplied
    if not rs or sum((r['weight'] for r in rs)) <= 0:
        raise ValueError('at least one positive-weight record is required')
    ids = None
    if training_protein_ids is not None:
        manifest = [identifier(value) for value in training_protein_ids]
        if any((value is None for value in manifest)) or len(set(manifest)) != len(manifest):
            raise ValueError('training manifest must contain unique, nonmissing protein IDs')
        ids = sorted(manifest)
        if expected_proteins is not None and len(ids) != expected_proteins:
            raise ValueError('fitting manifest has wrong number of proteins')
        present = {r['protein_id'] for r in rs if r['weight'] > 0}
        all_ids = {r['protein_id'] for r in rs}
        if present != set(ids) or not all_ids <= set(ids):
            raise ValueError('records must cover exactly the approved fitting protein IDs')
    return (rs, ids)

def fit_adapt(model, records, *, max_iter=200, optimizer_maxiter=400, likelihood_tol=1e-07, parameter_tol=0.0002, gradient_tol=2e-05, zero_floor=1e-10, angle_convention='paper', checkpoint_dir=None, callback=None, training_protein_ids=None, record_protein_ids=None, expected_proteins=None, resume=None):
    for name, value in (('max_iter', max_iter), ('optimizer_maxiter', optimizer_maxiter)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(name + ' must be a positive integer')
    if any((not np.isfinite(x) or x <= 0 for x in (likelihood_tol, parameter_tol, gradient_tol))):
        raise ValueError('convergence tolerances must be positive finite values')
    if not np.isfinite(zero_floor) or not 0 <= zero_floor < 0.001:
        raise ValueError('zero_floor must be in [0,1e-3)')
    rs, ids = _prepare_fit_records(records, angle_convention, training_protein_ids, expected_proteins, record_protein_ids)
    summary = dict(records=len(rs), sequences=[r['sequence'] for r in rs], lengths=[len(r['sequence']) for r in rs], weights=[r['weight'] for r in rs], total_weight=sum((r['weight'] for r in rs)), protein_ids=ids, record_protein_ids=[r['protein_id'] for r in rs], geometry_observations=[r['mask'].sum(0).tolist() for r in rs])
    options = dict(likelihood_tol=likelihood_tol, parameter_tol=parameter_tol, gradient_tol=gradient_tol, optimizer_maxiter=optimizer_maxiter, zero_floor=zero_floor, angle_convention=angle_convention)
    if resume is None:
        current = deepcopy(validate_model(model))
        for key in ('initial', 'transition', 'aa'):
            current[key] = _normalize(np.maximum(current[key], zero_floor))
        history, offset = ([], 0)
    else:
        current, prior = deepcopy(resume)
        validate_model(current)
        if prior['training'] != summary or prior['options'] != options:
            raise ValueError('resume input summary/options differ; preserve the original run')
        history = prior['history']
        offset = history[-1]['iteration'] if history else prior.get('start_iteration', 0)
    norm, started = (_KentNormalizer(), time.monotonic())
    stats = _expectation(current, rs, norm)
    diagnostics = dict(converged=False, status='iteration_limit', training=summary, options=options, objective='weighted joint AA/observed geometry ML; full-sphere Kent', ss='unobserved, marginalized, unidentified table retained', cis='not part of published FB5 model', history=history, numeric_bounds=dict(kappa=list(_K_BOUNDS), rho_max=_RHO_MAX), initial_log_likelihood=float(stats['loglik']), final_log_likelihood=float(stats['loglik']), initial_partial_angle_quadrature=stats['partial_angle_quadrature'], requested_iterations=max_iter, start_iteration=offset, split_enforced=ids is not None)
    current.setdefault('metadata', {}).update(origin='fitted', adaptation_converged=False)
    if checkpoint_dir is not None:
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        if resume is None:
            save_checkpoint(current, diagnostics, Path(checkpoint_dir) / 'iteration_00000.npz')
    for iteration in range(offset + 1, offset + max_iter + 1):
        phase, candidate = ('kent_maximization', None)
        try:
            candidate, reports = _maximize(current, stats, norm, optimizer_maxiter, gradient_tol)
            phase = 'candidate_expectation'
            proposed = _expectation(candidate, rs, norm)
        except Exception as error:
            diagnostics.update(converged=False, status='computation_failed', failure=dict(iteration=iteration, phase=phase, type=type(error).__name__, message=str(error), context=getattr(error, 'check_context', {})), elapsed_seconds=time.monotonic() - started)
            current['metadata']['adaptation_converged'] = False
            if checkpoint_dir is not None:
                save_checkpoint(current, diagnostics, Path(checkpoint_dir) / ('failure_%05d.npz' % iteration))
                if candidate is not None:
                    failed = deepcopy(candidate)
                    failed.setdefault('metadata', {})['adaptation_converged'] = False
                    candidate_diagnostics = dict(diagnostics, checkpoint_role='failed_unaccepted_candidate', kent_m_steps=reports)
                    save_checkpoint(failed, candidate_diagnostics, Path(checkpoint_dir) / ('failure_candidate_%05d.npz' % iteration))
            raise
        gain = proposed['loglik'] - stats['loglik']
        change = _parameter_change(current, candidate)
        decreasing = gain < -1e-09 * (1 + abs(stats['loglik']))
        accepted = bool(gain >= 0)
        m_ok = all((r['converged'] for r in reports))
        stable = bool(0 <= gain / stats['total_weight'] <= likelihood_tol and change <= parameter_tol)
        converged = bool(accepted and stable and m_ok)
        record = dict(iteration=iteration, log_likelihood=float(proposed['loglik']), gain=float(gain), gain_per_weighted_chain=float(gain / stats['total_weight']), maximum_parameter_change=change, accepted=accepted, kent_m_steps=reports, converged=converged, elapsed_seconds=time.monotonic() - started)
        if proposed['partial_angle_quadrature']:
            record['partial_angle_quadrature'] = proposed['partial_angle_quadrature']
        history.append(record)
        if accepted:
            current, stats = (candidate, proposed)
        diagnostics.update(converged=converged, final_log_likelihood=float(stats['loglik']), elapsed_seconds=time.monotonic() - started, status='converged' if converged else 'likelihood_decrease' if decreasing else 'numerical_stall' if not accepted else 'iteration_limit')
        current.setdefault('metadata', {})['adaptation_converged'] = converged
        callback_stop = callback is not None and callback(deepcopy(record)) is False
        if callback_stop:
            diagnostics.update(converged=False, status='callback_stop')
            current['metadata']['adaptation_converged'] = False
        diagnostics['normalizer_evaluations'] = norm.evaluations
        diagnostics['normalizer_max_reference_error'] = norm.max_reference_error
        if checkpoint_dir is not None:
            save_checkpoint(current, diagnostics, Path(checkpoint_dir) / ('iteration_%05d.npz' % iteration))
        if callback_stop:
            break
        if converged or not accepted:
            break
    diagnostics['normalizer_evaluations'] = norm.evaluations
    diagnostics['normalizer_max_reference_error'] = norm.max_reference_error
    return (current, diagnostics)
adapt = fit_adapt

def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)

def _write_json(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as out:
        json.dump(value, out, default=_json_default, ensure_ascii=False, indent=2, allow_nan=False)
        out.write('\n')

def save_checkpoint(model, diagnostics, path):
    validate_model(model)
    path = Path(path)
    if path.suffix != '.npz':
        raise ValueError('checkpoint path must end in .npz')
    info = dict(schema=1, alphabet=ALPHABET, support='full_sphere', metadata=model.get('metadata', {}), diagnostics=diagnostics)
    if path.exists() or path.with_suffix('.json').exists():
        raise FileExistsError(path)
    with path.open('xb') as out:
        np.savez(out, **{k: model[k] for k in _ARRAYS}, metadata_json=np.asarray(json.dumps(info, default=_json_default, allow_nan=False)))
    _write_json(path.with_suffix('.json'), info)
    return path

def load_checkpoint(path):
    with np.load(path, allow_pickle=False) as data:
        info = json.loads(str(data['metadata_json']))
        m = {key: data[key].copy() for key in _ARRAYS}
    if info['schema'] != 1:
        raise ValueError('unknown checkpoint schema')
    m.update(alphabet=info['alphabet'], support=info['support'], metadata=info['metadata'])
    return (validate_model(m), info['diagnostics'])

def export_upstream(model, path, *, diagnostics=None):
    validate_model(model)
    a = model['transition'].T - np.eye(75)
    a[-1] = 1.0
    rhs = np.zeros(75)
    rhs[-1] = 1.0
    stationary = np.linalg.lstsq(a, rhs, rcond=None)[0]
    if stationary.min() < -1e-09 or np.max(np.abs(stationary @ model['transition'] - stationary)) > 1e-09:
        raise FloatingPointError('stationary probability solve failed')
    stationary = _normalize(np.maximum(stationary, 0))
    fields = [('INT_1_DISCRETE2D_HIDDEN_SIZE', 75), ('DOUBLE_1x75_DISCRETE_HIDDEN_START', model['initial']), ('DOUBLE_75x75_DISCRETE_HIDDEN_TRANSITION', model['transition']), ('DOUBLE_1x75_DISCRETE_HIDDEN_DOMINANT-EIGENVECTOR', stationary), ('INT_1_DISCRETE_AA_SIZE', 20), ('DOUBLE_75x20_DISCRETE_AA_EMISSION', model['aa']), ('INT_1_DISCRETE_SS_SIZE', 3), ('DOUBLE_75x3_DISCRETE_SS_EMISSION', model['ss']), ('DOUBLE_1x75_FB5_FB5_KAPPA', model['concentration']), ('DOUBLE_1x75_FB5_FB5_BETA', model['beta'])]
    fields += [('DOUBLE_75x3_FB5_FB5_E' + str(i + 1), model['axes'][:, i]) for i in range(3)]
    path = Path(path)
    if path.exists() or path.with_suffix(path.suffix + '.json').exists():
        raise FileExistsError(path)
    with path.open('x', encoding='ascii', newline='\n') as out:
        for key, value in fields:
            out.write('#' + key + '\n')
            for row in np.atleast_2d(value):
                out.write(', '.join((format(float(v), '.17g') for v in row)) + '\n')
            out.write('\n')
    _write_json(path.with_suffix(path.suffix + '.json'), dict(model='FB5_HMM_75', metadata=model.get('metadata', {}), diagnostics=diagnostics, support='full_sphere', native_sampler='author_full (corrected support)', likelihood='exact quadrature in backbone_elasticity.references.fb5; upstream density remains asymptotic', angles='theta inner CA angle; tau upstream signed dihedral; centered residue indexing'))
    return path

def export_adapted(model, diagnostics, path):
    """Export a converged adaptation with an enforced training manifest."""
    if not diagnostics.get('converged') or diagnostics.get('status') != 'converged' or (not model.get('metadata', {}).get('adaptation_converged')):
        raise RuntimeError('adaptation has not converged; use save_checkpoint for unfinished work')
    if not diagnostics.get('split_enforced') or not diagnostics['training']['protein_ids']:
        raise RuntimeError('adapted export requires an enforced nonempty training manifest')
    return export_upstream(model, path, diagnostics=diagnostics)

def native_build_command(binary, *, vendor=None, upstream_source=None, compiler='g++', extra_flags=()):
    return fb5_build_command(binary, upstream_build=vendor, upstream_source=upstream_source, compiler=compiler, extra_flags=extra_flags)

def sample_native(binary, parameter_file, sequence, *, count, seed, out_prefix, sampler='author_full', fixed_state=None):
    if not sequence or any((a not in ALPHABET for a in sequence)):
        raise ValueError('invalid canonical sequence')
    if count < 1 or int(count) != count or (not 0 <= seed <= 2 ** 32 - 1) or (int(seed) != seed):
        raise ValueError('invalid count/uint32 seed')
    if sampler not in ('author_full', 'upstream'):
        raise ValueError('unknown native sampler')
    prefix = Path(out_prefix)
    for suffix in ('.angles.npy', '.ca.npy', '.hidden.npy', '.ss.npy', '.json'):
        if Path(str(prefix) + suffix).exists():
            raise FileExistsError(str(prefix) + suffix)
    command = [str(binary), '--parameters', str(parameter_file), '--sequence', sequence, '--count', str(int(count)), '--seed', str(int(seed)), '--out', str(prefix), '--sampler', sampler]
    if fixed_state is not None:
        command += ['--fixed-state', str(int(fixed_state))]
    subprocess.run(command, check=True)
    metadata = json.loads(Path(str(prefix) + '.json').read_text(encoding='utf-8'))
    if not metadata.get('complete'):
        raise RuntimeError('native sampling did not save complete outputs')
    return dict(angles=np.load(str(prefix) + '.angles.npy', mmap_mode='r'), coordinates=np.load(str(prefix) + '.ca.npy', mmap_mode='r'), hidden=np.load(str(prefix) + '.hidden.npy', mmap_mode='r'), ss=np.load(str(prefix) + '.ss.npy', mmap_mode='r'), metadata=metadata)
