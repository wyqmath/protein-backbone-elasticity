from __future__ import annotations

import time

import numpy as np
from scipy.special import logsumexp

from . import elastic, two_state
from .elastic import PARAMETERS, psd_margin, stiffness
from .two_state import ALPHABET, LAMBDA, angular_terms, parameter_bounds, state_parameters


def _training(training, kind):
    data = dict(training)
    x, y = elastic._rows(data['x_left'], data['x_right'])
    if not len(x):
        raise ValueError('Empty fitting data')
    tau = elastic._torsions(data['tau'], len(x))
    if tau is None:
        raise ValueError('Training requires observed torsions')
    weight = np.asarray(data.get('weight', np.ones(len(x))), float)
    if (weight.shape != x.shape or not np.isfinite(weight).all()
            or np.any(weight < 0) or weight.sum() <= 0):
        raise ValueError('Invalid fitting weights')
    data.update(x_left=x, x_right=y, tau=tau, weight=weight/weight.sum())
    if kind == 'state2_chain':
        from .two_state import _sequence_rows
        sequence, indices = _sequence_rows(data.get('sequence'),
            data.get('j0', data.get('window_index')), len(x))
        data.update(sequence=sequence, j0=indices)
    return data


class SingleObjective:

    def __init__(self, model, x_left, x_right, tau=None, weight=None, moments=None,
                 lam=LAMBDA, batch_size=1024, device='cpu'):
        if float(lam) != LAMBDA:
            raise ValueError('Keep the original coefficient-function penalty')
        self.design_raw = elastic.features(x_left, x_right, model)
        self.n, _, self.p = self.design_raw.shape
        if self.n < 1:
            raise ValueError('Empty fitting data')
        self.weight = np.ones(self.n)/self.n if weight is None else np.asarray(weight, float)
        if (self.weight.shape != (self.n,) or not np.isfinite(self.weight).all()
                or np.any(self.weight < 0) or self.weight.sum() <= 0):
            raise ValueError('Invalid fitting weights')
        self.weight = self.weight/self.weight.sum()
        if moments is None:
            tau = elastic._torsions(tau, self.n)
            if tau is None:
                raise ValueError('Training requires torsions or four circular moments')
            self.observed = elastic.harmonics(tau)
        else:
            self.observed = np.asarray(moments, float)
            if (self.observed.shape != (self.n, 4) or not np.isfinite(self.observed).all()
                    or np.any(abs(self.observed) > 1+1e-10)):
                raise ValueError('Four finite target circular moments required')
        self.gram = np.einsum('n,nkp,nkq->pq', self.weight, self.design_raw, self.design_raw)
        eigen, vectors = np.linalg.eigh(self.gram)
        if eigen.min() <= 1e-13:
            raise ValueError('Singular training coefficient-function Gram')
        self.transform = (vectors/np.sqrt(eigen)) @ vectors.T
        self.design = self.design_raw @ self.transform
        self.empirical = np.einsum('n,nkp,nk->p', self.weight, self.design, self.observed)
        self.lam, self.batch_size, self.device = lam, batch_size, str(device)
        self.trig = {o: elastic.circle(o)[1].T.copy() for o in (512, 1024)}
        self.calls = {512: 0, 1024: 0}
        if self.device != 'cpu':
            import torch
            self.torch = torch
            self.design = torch.as_tensor(self.design, dtype=torch.float64, device=device)
            self.weights_tensor = torch.as_tensor(self.weight, dtype=torch.float64, device=device)
            self.trig = {o: torch.as_tensor(t, dtype=torch.float64, device=device) for o, t in self.trig.items()}

    def __call__(self, theta, order=512):
        theta = np.asarray(theta, float)
        if theta.shape != (self.p,) or not np.isfinite(theta).all():
            raise ValueError('Invalid whitened optimization point')
        trig = self.trig[order]
        if self.device == 'cpu':
            loss, gradient = 0., np.zeros(self.p)
            for start in range(0, self.n, self.batch_size):
                d = self.design[start:start+self.batch_size]
                w = self.weight[start:start+self.batch_size]
                score = (d @ theta) @ trig
                lp = logsumexp(score, axis=1)
                prob = np.exp(score-lp[:, None])
                loss += np.sum(w*(lp+np.log(2*np.pi/order)))
                gradient += np.einsum('n,nkp,nk->p', w, d, prob @ trig.T)
        else:
            torch = self.torch
            value = torch.as_tensor(theta, dtype=torch.float64, device=self.device)
            loss = torch.zeros((), dtype=torch.float64, device=self.device)
            gradient = torch.zeros(self.p, dtype=torch.float64, device=self.device)
            for start in range(0, self.n, self.batch_size):
                d = self.design[start:start+self.batch_size]
                w = self.weights_tensor[start:start+self.batch_size]
                score = (d @ value) @ trig
                lp = torch.logsumexp(score, dim=1)
                prob = torch.exp(score-lp[:, None])
                loss += torch.sum(w*(lp+np.log(2*np.pi/order)))
                gradient += torch.einsum('n,nkp,nk->p', w, d, prob @ trig.T)
            loss, gradient = float(loss.cpu()), gradient.cpu().numpy()
        result = float(loss)-float(theta @ self.empirical)+self.lam*float(theta@theta)/4
        grad = gradient-self.empirical+self.lam*theta/2
        self.calls[order] += 1
        return result, grad


class TwoStateObjective:

    def __init__(self, kind, data, order=512, device='cpu'):
        import torch
        from .sequence_prior import IsingPairs
        if kind not in two_state.MODELS:
            raise ValueError(kind)
        self.torch, self.kind, self.data = torch, kind, data
        self.device, self.order = device, order
        self.raw_size = 20 if kind in two_state.LOCAL else 40
        self.x = torch.as_tensor(data['x_left'], dtype=torch.float64, device=device)
        self.y = torch.as_tensor(data['x_right'], dtype=torch.float64, device=device)
        self.actual = torch.as_tensor(elastic.harmonics(data['tau']), dtype=torch.float64, device=device)
        weight = np.asarray(data['weight'], float)
        self.weight = torch.as_tensor(weight/weight.sum(), dtype=torch.float64, device=device)
        self.bases = {o: torch.as_tensor(elastic.circle(o)[1], dtype=torch.float64, device=device) for o in (512, 1024)}
        self.engine = IsingPairs(data['sequence'], data['j0']) if kind == 'state2_chain' else None
        self.calls = 0

    def evaluate(self, value, order=None, return_gradient=True):
        torch = self.torch
        raw = torch.tensor(value, dtype=torch.float64, device=self.device, requires_grad=return_gradient)
        if self.engine is not None:
            pairs = self.engine.differentiable_log_pair(raw[19:39], raw[39])
        else:
            pairs = None
        basis = self.bases[order or self.order]
        nll, penalty = 0., 0.
        batch = 512 if pairs is None else len(self.x)
        for start in range(0, len(self.x), batch):
            s = slice(start, start + batch)
            terms = angular_terms(raw, self.x[s], self.y[s], None if pairs is None else pairs[s],
                                  basis, self.actual[s], bend_only=self.kind == 'state2_noz')
            loss = (self.weight[s]*terms['nll']).sum()
            w = self.weight[s, None, None]
            edge = terms['edge_energy']
            centered = edge - edge.mean(dim=(1, 2), keepdim=True)
            reg = LAMBDA/4*((w*terms['eta'].square()).sum()/2 + (w*centered.square()).sum()/4)
            if return_gradient:
                (loss + reg).backward()
            nll += float(loss.detach())
            penalty += float(reg.detach())
        fields = raw[19:39] if self.kind == 'state2_chain' else raw[19:20]
        prior_penalty = fields.square().mean() + (raw[39].square() if self.kind == 'state2_chain' else 0)
        reg = LAMBDA/4*prior_penalty
        penalty += float(reg.detach())
        self.calls += 1
        if not return_gradient:
            return dict(loss=nll+penalty, nll=nll, penalty=penalty)
        reg.backward()
        return nll+penalty, raw.grad.detach().cpu().numpy()


def fit_model(kind, training, *, initial=None, maxiter=500, device='cpu'):
    if kind not in elastic.MODELS+two_state.MODELS:
        raise ValueError('Unknown elastic model: '+str(kind))
    if isinstance(maxiter, bool) or not isinstance(maxiter, (int, np.integer)) or maxiter < 1:
        raise ValueError('maxiter must be a positive integer')
    data = _training(training, kind)
    if kind in elastic.MODELS:
        return _fit_single(kind, data['x_left'], data['x_right'], data['tau'],
                           weight=data['weight'], warm_start=initial, maxiter=maxiter, device=device)
    return _fit_two(kind, data, initial, maxiter=maxiter, device=device)


def _fit_single(model, x_left, x_right, tau=None, weight=None, warm_start=None,
        moments=None, lam=LAMBDA, maxiter=500, device='cpu'):
    import numpy as np
    from scipy.optimize import minimize
    wall, cpu = time.monotonic(), time.process_time()
    obj = SingleObjective(model, x_left, x_right, tau, weight, moments, lam, device=device)
    initial_beta = np.zeros(obj.p)
    if warm_start is not None:
        beta = np.asarray(warm_start['beta'], float)
        if model == 'smooth20' and beta.shape != (20,):
            raise ValueError('The smooth angular model requires a 20-coefficient start')
        if len(beta) > obj.p:
            raise ValueError('Warm start cannot drop parameters implicitly')
        initial_beta[:len(beta)] = beta
    if model == 'aniso8_psd' and psd_margin(initial_beta) < 0:
        raise ValueError('PSD fit requires a feasible nested start')
    initial = np.linalg.solve(obj.transform, initial_beta)
    history = []
    began = time.monotonic()
    def callback(point):
        value, gradient = obj(point)
        history.append(dict(iteration=len(history)+1, objective=value,
            gradient_inf=float(abs(gradient).max()), wall_seconds=time.monotonic()-began,
            beta=(obj.transform@point).tolist()))
    def constraint(point):
        return psd_margin(obj.transform @ point)
    def jac_constraint(point):
        return obj.transform.T @ psd_margin(obj.transform @ point, gradient=True)[1]
    constrained = model == 'aniso8_psd'
    settings = dict(maxiter=maxiter, ftol=1e-13)
    if not constrained:
        settings.update(gtol=2e-7, maxls=40, maxcor=20)
    initial_loss = obj(initial)[0]
    opt = minimize(obj, initial, jac=True, callback=callback,
        method='SLSQP' if constrained else 'L-BFGS-B', options=settings,
        constraints=({'type': 'ineq', 'fun': constraint, 'jac': jac_constraint},) if constrained else ())
    loss, gradient = obj(opt.x, 512)
    refined, refined_gradient = obj(opt.x, 1024)
    beta = obj.transform @ opt.x
    multiplier = 0.
    margin = constraint(opt.x) if constrained else None
    residual = gradient.copy()
    if constrained and margin < 1e-5:
        normal = jac_constraint(opt.x)
        multiplier = max(0., float(gradient@normal)/(float(normal@normal)+1e-300))
        residual -= multiplier*normal
    stationary = float(abs(residual).max())
    check = dict(stationarity_inf=stationary, stationarity_tolerance=2e-5,
        raw_gradient_inf=float(abs(gradient).max()), multiplier=multiplier, psd_margin=margin,
        feasible=bool(not constrained or margin >= -1e-7),
        loss_order_difference=abs(loss-refined),
        gradient_order_difference=float(abs(gradient-refined_gradient).max()),
        quadrature_loss_tolerance=1e-6, quadrature_gradient_tolerance=1e-6,
        initial_objective=initial_loss, objective=loss, fit_order=512, check_order=1024)
    check['passed'] = bool(check['feasible'] and stationary <= 2e-5
        and check['loss_order_difference'] <= 1e-6 and check['gradient_order_difference'] <= 1e-6
        and np.isfinite(beta).all() and loss <= initial_loss+1e-8)
    penalty = lam*float(opt.x@opt.x)/4
    names = list(PARAMETERS[:obj.p])
    if model == 'smooth20':
        names = [f'{h}_{term}' for h in ('cos1', 'sin1', 'cos2', 'sin2')
                 for term in ('1', 'x_left', 'x_right', 'x_left*x_right', 'x_right^2')]
    return dict(status='COMPLETE' if check['passed'] else 'NOT_CONVERGED', model=model,
        beta=beta.tolist(), parameter_names=names, parameter_count=obj.p,
        target='MD torsions' if moments is None else 'Fixed FB5 four circular moments',
        numerical_check=check, optimizer_success=bool(opt.success), optimizer_message=str(opt.message),
        iterations=int(opt.nit), evaluations=obj.calls, lambda_value=lam,
        loss=loss, loss_1024=refined, training_nll_512=loss-penalty,
        training_nll_1024=refined-penalty, penalty=penalty, training_count=obj.n,
        weight='Explicit normalized fitting weights; original sample rows retained',
        gram=obj.gram.tolist(), raw_to_white=obj.transform.tolist(),
        stiffness=stiffness(beta).tolist() if model.startswith('aniso8') else None,
        history=history, timing=dict(wall_seconds=time.monotonic()-wall,cpu_seconds=time.process_time()-cpu))


def _two_start(kind, initial):
    from .two_state import component_raw
    size = 20 if kind in two_state.LOCAL else 40
    if initial is None or isinstance(initial, dict) and 'beta' in initial:
        beta = np.zeros(8)
        if initial is not None:
            supplied = np.asarray(initial['beta'], float)
            if supplied.shape not in ((4,), (6,), (8,)) or not np.isfinite(supplied).all():
                raise ValueError('Initial beta must have 4, 6, or 8 finite entries')
            beta[:len(supplied)] = supplied
        raw = np.asarray(component_raw(beta)*2+[0., 0., 0.])
        raw[1] -= .25
        raw[9] += .25
    else:
        raw = np.asarray(initial['raw'] if isinstance(initial, dict) else initial, float)
    if raw.shape == (19,):
        raw = np.concatenate((raw, [0.])) if size == 20 else np.concatenate((raw, np.zeros(20), [.3]))
    if raw.shape != (size,) or not np.isfinite(raw).all():
        raise ValueError('Initial two-state raw vector must have length 19 or '+str(size))
    return raw.copy()


def _fit_two(kind, data, initial, maxiter=500, device='cpu'):
    import numpy as np
    from scipy.optimize import minimize
    wall, cpu = time.monotonic(), time.process_time()
    objective = TwoStateObjective(kind, data, device=device)
    start = _two_start(kind, initial)
    bounds = parameter_bounds(kind)
    start = np.clip(start, np.asarray(bounds)[:, 0], np.asarray(bounds)[:, 1])
    history = []
    def callback(point):
        loss, gradient = objective.evaluate(point)
        history.append(dict(iteration=len(history)+1, loss=loss, gradient_inf=float(abs(gradient).max()),
            wall_seconds=time.monotonic()-wall))
    result = minimize(objective.evaluate, start, jac=True, method='L-BFGS-B', callback=callback,
        bounds=bounds, options=dict(maxiter=maxiter, maxls=40, maxcor=30, ftol=2e-12, gtol=1e-5))
    loss, gradient = objective.evaluate(result.x)
    refined = objective.evaluate(result.x, order=1024, return_gradient=False)
    projected = gradient.copy()
    for j, (lo, hi) in enumerate(bounds):
        if result.x[j] <= lo+1e-7 and gradient[j] > 0 or result.x[j] >= hi-1e-7 and gradient[j] < 0:
            projected[j] = 0.
    stationarity = float(np.max(np.abs(projected)))
    passed = stationarity < 2e-4 and abs(loss-refined['loss']) < 1e-6
    beta, relative = state_parameters(objective.torch.as_tensor(result.x, dtype=objective.torch.float64))
    return dict(status='COMPLETE' if passed else 'NOT_CONVERGED', model=kind, state_count=2,
        parameter_count=len(result.x), raw=result.x.tolist(), component_beta=beta.numpy().tolist(),
        relative_bend=relative.numpy().tolist(), alphabet=ALPHABET,
        state_order=['spin_minus', 'spin_plus'], bounds=bounds, lambda_value=LAMBDA,
        partition_in_weights=kind != 'state2_noz',
        fit_order=512, check_order=1024, loss=loss, training_nll=refined['nll'],
        penalty=refined['penalty'], stationarity_inf=stationarity, quadrature_loss_delta=abs(loss-refined['loss']),
        optimizer_success=bool(result.success), optimizer_message=str(result.message), iterations=int(result.nit),
        history=history, evaluations=objective.calls, training_count=len(data['tau']),
        timing=dict(wall_seconds=time.monotonic()-wall, cpu_seconds=time.process_time()-cpu))


def _mixture_starts(data, single, maxiter, device):
    warm = list(single['beta'])
    warm[4] = max(warm[4], 0.)
    components = []
    energy = []
    for mask in (data['tau'] < 0, data['tau'] >= 0):
        group = {k: data[k][mask] for k in ('x_left', 'x_right', 'tau', 'weight')}
        y, w = group['x_right'], group['weight']
        if w.sum() <= 0:
            raise ValueError('Each torsion sign group needs positive training weight')
        mu = np.average(y, weights=w)
        var = np.average((y-mu)**2, weights=w)
        k = 1/max(var, .05**2)
        energy.append(k*np.array([.5*mu**2, -mu, .5]))
        fit = fit_model('aniso8_psd', group, initial=dict(beta=warm), maxiter=maxiter, device=device)
        components.extend(two_state.component_raw(fit['beta']))
    delta = energy[1] - energy[0]
    split = np.r_[components, delta, 0.]
    copied = _two_start('state2_local', single)
    copied[16:19] = delta
    return split, copied


def fit_local_models(training, *, maxiter=500, device='cpu'):
    data = _training(training, 'product6')
    single = fit_model('product6', data, maxiter=maxiter, device=device)
    smooth = fit_model('smooth20', data, maxiter=maxiter, device=device)
    if any(fit['status'] != 'COMPLETE' for fit in (single, smooth)):
        raise ValueError('A single-distribution fit did not converge')
    starts = _mixture_starts(data, single, maxiter, device)
    models = {'single-state': single, 'smooth-angular': smooth}
    for name, kind in (('bend-weighted', 'state2_noz'), ('two-state', 'state2_local')):
        fits = [_fit_two(kind, data, initial, maxiter=maxiter, device=device) for initial in starts]
        valid = [fit for fit in fits if fit['status'] == 'COMPLETE']
        if not valid:
            raise ValueError(f'Neither start converged for {name}')
        models[name] = min(valid, key=lambda fit: fit['loss'])
    return models
