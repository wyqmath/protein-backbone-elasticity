import importlib.util
import itertools
import json
import os
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.integrate import quad
from scipy.special import logsumexp

from backbone_elasticity import available_models, elastic, fitting, load_model, two_state
from backbone_elasticity.sequence_prior import ALPHABET, IsingPairs


@pytest.fixture(scope='module')
def models():
    return {kind: load_model(name) for name, kind in available_models().items()}


@pytest.mark.parametrize(('name', 'kind', 'count'), [
    ('no-curvature', 'local4', 4),
    ('single-state', 'product6', 6),
    ('curvature-sum', 'sum6', 6),
    ('minimum-curvature', 'min6', 6),
    ('linear-shape', 'linear8', 8),
    ('anisotropic-free', 'aniso8_free', 8),
    ('anisotropic', 'aniso8_psd', 8),
    ('smooth-angular', 'smooth20', 20),
    ('bend-weighted', 'state2_noz', 20),
    ('two-state', 'state2_local', 20),
    ('two-state-sequence', 'state2_chain', 40),
])
def test_public_fitted_model_loading(name, kind, count):
    fitted = load_model(name)
    assert available_models()[name] == kind
    assert fitted == load_model(kind)
    assert fitted['model'] == kind
    assert fitted['parameter_count'] == count
    assert fitted['training_count'] == 9894
    assert len(fitted['raw'] if 'raw' in fitted else fitted['beta']) == count
    if name == 'two-state':
        assert load_model() == fitted

    original = load_model(kind)
    vector = 'raw' if 'raw' in fitted else 'beta'
    matrix = 'component_beta' if 'component_beta' in fitted else 'gram'
    fitted[vector][0] += 1.
    if matrix in fitted:
        fitted[matrix][0][0] += 1.
    fitted['model'] = 'changed'
    assert load_model(name) == original
    assert load_model(kind) == original


def test_available_models_returns_copy():
    original = available_models()
    changed = available_models()
    changed.clear()
    assert available_models() == original


@pytest.mark.parametrize('as_string', [False, True])
def test_custom_parameter_file(tmp_path, as_string):
    fitted = {'model': 'product6', 'beta': [1., -2., 3., -4., 5., -6.],
              'metadata': {'values': [[1, 2], [3, 4]], 'enabled': True, 'optional': None}}
    path = tmp_path / 'custom.json'
    path.write_text(json.dumps(fitted), encoding='utf-8')
    argument = str(path) if as_string else path
    loaded = load_model(argument)
    assert loaded == fitted
    loaded['metadata']['values'][0][0] = 99
    assert load_model(argument) == fitted


@pytest.mark.parametrize('payload', [[], {'beta': [1., 2.]}])
def test_custom_parameter_file_requires_fitted_model(tmp_path, payload):
    path = tmp_path / 'invalid.json'
    path.write_text(json.dumps(payload), encoding='utf-8')
    with pytest.raises(ValueError, match='must contain one fitted model'):
        load_model(path)


def test_unknown_model_or_parameter_file(tmp_path):
    with pytest.raises(ValueError, match='Unknown model or parameter file'):
        load_model(tmp_path / 'missing.json')


def enumerate_prior(sequence, j0, fields, coupling):
    spins = np.asarray(list(itertools.product((-1., 1.), repeat=len(sequence))))
    h = np.array([fields[ALPHABET.index(a)] if a in ALPHABET else 0. for a in sequence])
    score = spins @ h+coupling*(spins[:, :-1]*spins[:, 1:]).sum(axis=1)
    p = np.exp(score-logsumexp(score))
    pair = np.empty((2, 2))
    for a, b in itertools.product(range(2), repeat=2):
        pair[a, b] = p[(spins[:, j0+1] == 2*a-1) & (spins[:, j0+2] == 2*b-1)].sum()
    return pair


def scalar_coefficients(fit, x, y):
    beta = fit['beta']
    if fit['model'] == 'smooth20':
        return np.reshape(beta, (4, 5)) @ [1., x, y, x*y, y*y]
    cf = np.array(beta[:4], float)
    if len(beta) >= 6:
        summary = {'sum6': x+y, 'min6': min(x, y)}.get(fit['model'], x*y)
        cf[:2] += np.asarray(beta[4:6])*summary
    if len(beta) == 8:
        cf[2:] += np.asarray(beta[6:8])*(x*y if fit['model'] == 'linear8' else y*y)
    return cf


def scalar_score(cf, t):
    return cf[0]*np.cos(t)+cf[1]*np.sin(t)+cf[2]*np.cos(2*t)+cf[3]*np.sin(2*t)


@pytest.mark.parametrize('kind', elastic.MODELS)
def test_frozen_single_density_against_adaptive_integral(models, kind):
    fit = models[kind]
    x, y, tau = [.21, .49, .73], [.66, .34, .58], [-2.1, .7, 2.3]
    result = elastic.predict(fit, x, y, tau=tau)
    assert_allclose(result['mass'].sum(axis=1), 1., atol=3e-14)
    assert result['mass'].shape == (3, 1024)
    for row in range(3):
        cf = scalar_coefficients(fit, x[row], y[row])
        offset = sum(abs(cf))
        z = quad(lambda t: np.exp(scalar_score(cf, t)-offset), -np.pi, np.pi, epsabs=1e-12)[0]
        log_z = np.log(z)+offset
        assert_allclose(result['nll'][row], log_z-scalar_score(cf, tau[row]), atol=3e-11)
        expected = np.exp([scalar_score(cf, t)-log_z for t in result['grid']])
        assert_allclose(result['mass'][row]/(2*np.pi/1024), expected, rtol=5e-11, atol=1e-13)


def test_fixed_bends_von_mises_limit_and_zero_curvature():
    from scipy.special import i0e
    beta = [0., 0., 0., 0., 7., -3.]
    fit = dict(model='product6', beta=beta)
    result = elastic.predict(fit, [0., .4, .4], [.8, 0., .7], tau=[-.5, .7, 1.2])
    assert_allclose(result['mass'][:2], 1./1024, atol=1e-16)
    assert_allclose(result['nll'][:2], np.log(2*np.pi), atol=1e-14)
    a, b = .4*.7*np.array([7., -3.])
    kappa = np.hypot(a, b)
    expected = np.log(2*np.pi)+np.log(i0e(kappa))+kappa-a*np.cos(1.2)-b*np.sin(1.2)
    assert_allclose(result['nll'][2], expected, atol=1e-13)


@pytest.mark.parametrize('coupling', [-.63, 0., .82])
def test_ising_complete_sequence_edges_and_unknowns(coupling):
    sequences = ['AC', 'AWX?C', 'ADEC', 'AWX?C']
    indices = [-1, 0, 1, 1]
    fields = np.linspace(-.73, .91, 20)
    engine = IsingPairs(sequences, indices)
    log_pair, jac = engine.evaluate(fields, coupling)
    expected = np.array([enumerate_prior(seq, j, fields, coupling) for seq, j in zip(sequences, indices)])
    assert_allclose(np.exp(log_pair), expected, atol=3e-14)
    assert_allclose(np.exp(log_pair).sum(axis=(1, 2)), 1., atol=1e-14)
    assert_allclose((np.exp(log_pair)[..., None]*jac).sum(axis=(1, 2)), 0., atol=5e-14)
    assert engine.n_unique_sequences == 3
    assert len(engine.unknown_records) == 2
    assert not log_pair.flags.writeable
    step = 1e-6
    for parameter in (0, 18, 20):
        theta = np.r_[fields, coupling]
        plus, minus = theta.copy(), theta.copy()
        plus[parameter] += step
        minus[parameter] -= step
        numerical = (engine.evaluate(plus[:20], plus[20], with_jac=False)[0]
                     - engine.evaluate(minus[:20], minus[20], with_jac=False)[0])/(2*step)
        assert_allclose(jac[..., parameter], numerical, atol=2e-8)


def test_sequence_context_beyond_four_ca_window():
    fields = np.linspace(-1.2, .9, 20)
    pair = IsingPairs(['AAAAAC', 'WAAAAC'], [1, 1]).evaluate(fields, 1.1, with_jac=False)[0]
    assert np.max(abs(pair[0]-pair[1])) > 1e-4


@pytest.mark.parametrize('kind', two_state.MODELS)
def test_frozen_two_state_against_full_pair_partition(models, kind):
    fit = models[kind]
    x, y, observed, sequence, index = .32, .58, .77, 'AWXGDC', 1
    result = elastic.predict(fit, [x], [y], tau=[observed], sequence=sequence, window_index=[index])
    beta = np.asarray(fit['component_beta'])
    relative = np.asarray(fit['relative_bend'])
    if kind == 'state2_chain':
        pair = enumerate_prior(sequence, index, fit['raw'][19:39], fit['raw'][39])
    else:
        h = fit['raw'][19]
        node = np.exp(np.array([-h, h])-np.logaddexp(-h, h))
        pair = node[:, None]*node[None, :]

    log_z = np.zeros(2)
    if kind == 'state2_noz':
        for b in range(2):
            c = beta[b, :4] + beta[b, 4:]*[x*y, x*y, y*y, y*y]
            shift = sum(abs(c))
            value = quad(lambda t: np.exp(scalar_score(c, t)-shift), -np.pi, np.pi,
                         epsabs=1e-13, epsrel=1e-11)[0]
            log_z[b] = np.log(value)+shift

    def components(t):
        result = np.zeros(2)
        for a, b in itertools.product(range(2), repeat=2):
            rb = a*(relative[0]+relative[1]*x+relative[2]*x*x)
            rb += b*(relative[0]+relative[1]*y+relative[2]*y*y)
            cf = beta[b, :4].copy()
            cf[:2] += beta[b, 4:6]*x*y
            cf[2:] += beta[b, 6:8]*y*y
            bend = (beta[b, 4]*x*x+(beta[b, 4]+2*beta[b, 6])*y*y)/2
            result[b] += pair[a, b]*np.exp(scalar_score(cf, t)-bend-rb-log_z[b])
        return result

    partitions = np.array([quad(lambda t: components(t)[s], -np.pi, np.pi,
                                epsabs=1e-10, epsrel=1e-11)[0] for s in range(2)])
    expected = np.array([components(t).sum() for t in result['grid']])/partitions.sum()
    assert_allclose(result['mass'][0]/(2*np.pi/1024), expected, rtol=1e-9, atol=1e-12)
    assert_allclose(result['state_weight'][0], partitions/partitions.sum(), atol=1e-10)
    assert_allclose(result['nll'][0], np.log(partitions.sum())-np.log(components(observed).sum()), atol=1e-9)
    assert_allclose(result['mass'].sum(axis=1), 1., atol=5e-14)
    decoded, relative_decoded = two_state.state_parameters(fit['raw'])
    assert_allclose(decoded, beta, atol=1e-13)
    assert_allclose(relative_decoded, relative, atol=1e-13)
    for component in decoded:
        assert np.linalg.eigvalsh(elastic.stiffness(component)).min() > -1e-12


def test_identical_state_limit_and_partition_weight():
    beta = [1.1, -.2, .3, .4, 2., 1., .5, -.1]
    component = two_state.component_raw(beta)
    raw = component*2+[0., 0., 0., .7]
    states = elastic.predict(dict(model='state2_local', raw=raw), [.25, .55], [.42, .67])
    single = elastic.predict(dict(model='aniso8_psd', beta=beta), [.25, .55], [.42, .67])
    assert_allclose(states['mass'], single['mass'], atol=1e-15)
    expected = np.exp(np.array([-.7, .7])-np.logaddexp(-.7, .7))
    assert_allclose(states['state_weight'], np.broadcast_to(expected, (2, 2)), atol=1e-14)
    raw[8] += 1.8
    changed = elastic.predict(dict(model='state2_local', raw=raw), [.25], [.42])
    assert np.max(abs(changed['state_weight'][0]-expected)) > .01


def balanced_training():
    grid = -np.pi+(np.arange(32)+.5)*2*np.pi/32
    return dict(x_left=np.repeat([.15, .4, .7, .4, .15, .7], 32),
                x_right=np.repeat([.2, .65, .85, .2, .85, .65], 32),
                tau=np.tile(grid, 6), weight=np.repeat([1., 2., 3., 2., 3., 1.], 32))


@pytest.mark.parametrize('kind', elastic.MODELS)
def test_weighted_fit_known_uniform_optimum(kind):
    fit = fitting.fit_model(kind, balanced_training(), maxiter=30)
    assert fit['status'] == 'COMPLETE'
    assert fit['lambda_value'] == 1e-4
    assert_allclose(fit['beta'], 0., atol=1e-8)
    assert_allclose(fit['training_nll_1024'], np.log(2*np.pi), atol=1e-12)
    if kind == 'aniso8_psd':
        assert elastic.psd_margin(fit['beta']) >= -1e-7


def test_single_objective_weighting_penalty_and_gradient():
    data = balanced_training()
    data['tau'] = data['tau']*.7
    obj = fitting.SingleObjective('aniso8_free', data['x_left'], data['x_right'], data['tau'], data['weight'])
    theta = np.linspace(-.3, .4, 8)
    loss, gradient = obj(theta)
    beta = obj.transform @ theta
    predicted = elastic.predict(dict(model='aniso8_free', beta=beta), data['x_left'], data['x_right'], tau=data['tau'], order=512)
    cf = elastic.coefficients(dict(model='aniso8_free', beta=beta), data['x_left'], data['x_right'])
    expected = np.average(predicted['nll'], weights=data['weight'])+1e-4/4*np.average((cf*cf).sum(axis=1), weights=data['weight'])
    assert_allclose(loss, expected, atol=1e-13)
    step = 1e-6
    for j in range(8):
        delta = np.eye(8)[j]*step
        assert_allclose(gradient[j], (obj(theta+delta)[0]-obj(theta-delta)[0])/(2*step), atol=2e-8)
    margin, analytic = elastic.psd_margin(beta, gradient=True)
    assert_allclose(margin, np.linalg.eigvalsh(elastic.stiffness(beta))[0], atol=1e-14)
    for j in (4, 6, 7):
        delta = np.eye(8)[j]*step
        assert_allclose(analytic[j], (elastic.psd_margin(beta+delta)-elastic.psd_margin(beta-delta))/(2*step), atol=1e-8)


@pytest.mark.parametrize('kind', two_state.MODELS)
def test_two_state_objective_gradient_and_fit_schema(models, kind):
    pytest.importorskip('torch')
    data = dict(x_left=[.22, .43, .61], x_right=[.64, .31, .52],
                tau=[-1.2, .6, 1.4], weight=[1., 3., 2.],
                sequence=['AWXGDC']*3, window_index=[0, 1, 2])
    normalized = fitting._training(data, kind)
    obj = fitting.TwoStateObjective(kind, normalized)
    raw = np.asarray(models[kind]['raw'])
    value, gradient = obj.evaluate(raw)
    assert np.isfinite(value)
    for j in [0, 5, 6, 7, 16, 18, 19]+([38, 39] if kind == 'state2_chain' else []):
        delta = np.eye(len(raw))[j]*1e-6
        numeric = (obj.evaluate(raw+delta, return_gradient=False)['loss']
                   -obj.evaluate(raw-delta, return_gradient=False)['loss'])/2e-6
        assert_allclose(gradient[j], numeric, atol=2e-6, rtol=2e-6)
    fit = fitting.fit_model(kind, data, maxiter=1)
    assert fit['model'] == kind
    assert len(fit['raw']) == (20 if kind in two_state.LOCAL else 40)
    assert fit['state_order'] == ['spin_minus', 'spin_plus']
    assert fit['training_count'] == 3
    assert fit['status'] in ('COMPLETE', 'NOT_CONVERGED')
    elastic.predict(fit, data['x_left'], data['x_right'], sequence=data['sequence'], window_index=data['window_index'])


def test_ising_torch_gradient_survives_cache_eviction():
    torch = pytest.importorskip('torch')
    engine = IsingPairs(['AWXGDC', 'AWXGDC'], [0, 2])
    h = torch.tensor(np.linspace(-.4, .6, 20), dtype=torch.float64, requires_grad=True)
    coupling = torch.tensor([.45], dtype=torch.float64, requires_grad=True)
    answer = engine.differentiable_log_pair(h, coupling)
    weights = np.linspace(-.5, .8, 8).reshape(2, 2, 2)
    _, jac = engine.evaluate(h.detach().numpy(), .45)
    engine.evaluate(np.zeros(20), -.2)
    (answer*torch.tensor(weights)).sum().backward()
    expected = np.einsum('nab,nabp->p', weights, jac)
    assert_allclose(h.grad.numpy(), expected[:20], atol=2e-13)
    assert_allclose(coupling.grad.numpy(), expected[20:21], atol=2e-13)


@pytest.mark.parametrize('kind', ['local4', 'state2_local', 'state2_chain'])
def test_empty_predictions_and_invalid_rows(models, kind):
    kwargs = dict(sequence='AWXGDC', window_index=[]) if kind == 'state2_chain' else {}
    answer = elastic.predict(models[kind], [], [], **kwargs)
    assert answer['mass'].shape == (0, 1024)
    assert answer['nll'] is None
    with pytest.raises(ValueError):
        elastic.predict(models[kind], [np.nan], [.4])
    with pytest.raises(ValueError):
        elastic.predict(models[kind], [.3], [.4], tau=[180.])


def test_chain_window_index_validation(models):
    with pytest.raises((ValueError, TypeError)):
        elastic.predict(models['state2_chain'], [.3], [.4], sequence='AWXGDC', window_index=[1.5])
    with pytest.raises(ValueError):
        elastic.predict(models['state2_chain'], [.3], [.4], sequence='AWXGDC', window_index=[3])


def test_training_prefers_full_sequence_j0():
    training = dict(x_left=[.3, .4], x_right=[.4, .5], tau=[-.5, .8],
                    weight=[1., 2.], sequence=['AWXGDC', 'AWXGDC'],
                    window_index=[0, 1], j0=[1, 2])
    prepared = fitting._training(training, 'state2_chain')
    assert prepared['j0'] == (1, 2)
    fields = np.linspace(-.5, .7, 20)
    actual = IsingPairs(prepared['sequence'], prepared['j0']).evaluate(fields, .8, with_jac=False)[0]
    expected = np.log([enumerate_prior('AWXGDC', j, fields, .8) for j in (1, 2)])
    assert_allclose(actual, expected, atol=2e-14)


def test_cpu_core_needs_no_torch(models, monkeypatch):
    import builtins
    from backbone_elasticity import geometry
    original_import = builtins.__import__

    def without_torch(name, *args, **kwargs):
        if name == 'torch' or name.startswith('torch.'):
            raise ImportError('Torch deliberately unavailable')
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', without_torch)
    for kind in models:
        result = elastic.predict(models[kind], [.3], [.5], sequence='AWXGDC', window_index=[1])
        assert_allclose(result['mass'].sum(), 1., atol=5e-14)
    observed = geometry.observe(geometry.ideal_helix()[None], units='angstrom')
    assert observed['h'].all()


def load_original(filename):
    root = os.environ.get('BACKBONE_ELASTICITY_REFERENCE_SOURCE')
    if not root:
        pytest.skip('Set BACKBONE_ELASTICITY_REFERENCE_SOURCE to the original code_tmp directory')
    path = Path(root)/filename
    spec = importlib.util.spec_from_file_location('_reference_'+path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_original_single_kernel_regression(models):
    original = load_original('hd_upgrade_models.py')
    x, y = np.array([.2, .45, .7]), np.array([.8, .35, .6])
    for kind in original.MODELS:
        assert_allclose(elastic.coefficients(models[kind], x, y), original.coefficients(models[kind], x, y), atol=0., rtol=0.)


@pytest.mark.parametrize('kind', ['state2_local', 'state2_chain'])
def test_original_two_state_kernel_regression(models, kind):
    torch = pytest.importorskip('torch')
    original = load_original('hd_upgrade_states.py')
    raw = np.array(models[kind]['raw'])
    x, y, observed = np.array([.22, .54]), np.array([.63, .39]), np.array([-.6, 1.1])
    if kind == 'state2_chain':
        pair = np.array([enumerate_prior('AWXGDC', i, raw[19:39], raw[39]) for i in (0, 2)])
    else:
        node = np.exp(np.array([-raw[19], raw[19]])-np.logaddexp(-raw[19], raw[19]))
        pair = np.broadcast_to(node[:, None]*node[None, :], (2, 2, 2))
    grid, basis = elastic.circle()
    tensors = [torch.tensor(a, dtype=torch.float64) for a in (raw, x, y, np.log(pair), basis, elastic.harmonics(observed))]
    terms = original.angular_terms(*tensors)
    logdensity = torch.logsumexp(terms['log_base'][:, :, None]+terms['values'], dim=1)-terms['normalizer'][:, None]
    expected = torch.exp(logdensity).numpy()*(2*np.pi/len(grid))
    answer = elastic.predict(models[kind], x, y, tau=observed, sequence='AWXGDC', window_index=[0, 2])
    assert_allclose(answer['mass'], expected, rtol=3e-12, atol=1e-14)
    assert_allclose(answer['nll'], terms['nll'].numpy(), atol=3e-12)
    assert_allclose(answer['state_weight'], torch.softmax(terms['log_base']+terms['log_z'], dim=1).numpy(), atol=3e-12)
