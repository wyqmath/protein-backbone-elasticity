from functools import lru_cache
import math
import numpy as np
from scipy.integrate import quad_vec
from scipy.special import i0e, i1e, roots_legendre
_NORM_TOL = 3e-10
_TAIL_EXPONENT = 64.0

class _KentNormalizer:

    def __init__(self):
        self.rules = {}
        self.evaluations = 0
        self.refinements = 0
        self.fallbacks = 0
        self.max_order_error = 0.0
        self.max_reference_error = 0.0
        self.max_tail_relative_bound = 0.0
        self.evaluate = lru_cache(maxsize=4096)(self._evaluate)

    @staticmethod
    def _domain(k, b):
        if not (np.isfinite(k) and np.isfinite(b) and (k > 2 * b >= 0)):
            raise ValueError('invalid Kent concentration / ellipticity')
        s = max(1.0, k - 2 * b, math.sqrt(b))
        upper = math.sqrt(min(2 * s, _TAIL_EXPONENT))
        return (s, upper)

    @staticmethod
    def _integrand(u, k, b, s):
        v = np.asarray(u) ** 2 / s
        z = b * v * (2 - v)
        common = 2 * np.asarray(u) * np.exp(-(k - 2 * b) * v - b * v * v)
        zero = common * i0e(z)
        return np.stack((zero, zero * v, common * i1e(z) * v * (2 - v)), axis=-1)

    def _finish(self, integral, k, b, s, upper):
        if not np.all(np.isfinite(integral)) or integral[0] <= 0:
            raise FloatingPointError('Kent partition integral failed')
        result = np.array((math.log(2 * np.pi) + math.log(integral[0]) - math.log(s), integral[1] / integral[0], integral[2] / integral[0]))
        vmax = upper * upper / s
        if 2 * s > _TAIL_EXPONENT:
            exponent = (k - 2 * b) * vmax + b * vmax * vmax
            log_bound = math.log(2.0) - exponent - math.log(integral[0]) + math.log(s)
            bound = math.exp(log_bound)
            self.max_tail_relative_bound = max(self.max_tail_relative_bound, bound)
            if bound > 1e-12:
                raise FloatingPointError('Kent truncation bound is too large')
        return result

    def _fixed(self, k, b, order):
        s, upper = self._domain(k, b)
        if order not in self.rules:
            self.rules[order] = roots_legendre(order)
        nodes, weights = self.rules[order]
        u = 0.5 * upper * (nodes + 1)
        integral = 0.5 * upper * (weights @ self._integrand(u, k, b, s))
        return self._finish(integral, k, b, s, upper)

    def reference(self, k, b):
        """Independent adaptive rule, with an explicit I0-layer breakpoint."""
        s, upper = self._domain(k, b)
        layer = math.sqrt(s / (2 * b)) if b > 0 else upper
        points = sorted({min(upper, 1.0), min(upper, layer)})
        integral, error = quad_vec(lambda u: self._integrand(u, k, b, s), 0.0, upper, points=[p for p in points if 0 < p < upper], epsabs=1e-13, epsrel=2e-11, limit=250)
        if error > 2e-09 * float(integral[0]):
            raise FloatingPointError('adaptive Kent quadrature error too large')
        return self._finish(integral, k, b, s, upper)

    def _evaluate(self, k, b):
        self.evaluations += 1
        self._domain(k, b)
        if b == 0.0:
            lc = math.log(2 * np.pi) + math.log(-math.expm1(-2 * k)) - math.log(k)
            if k < 0.001:
                ev = 1 - k / 3 + k ** 3 / 45 - 2 * k ** 5 / 945
            else:
                ev = 1 / k - (2 / math.expm1(2 * k) if k < 350 else 0.0)
            return np.array((lc, ev, 0.0))
        previous = self._fixed(k, b, 64)
        for order in (128, 256, 512, 1024):
            current = self._fixed(k, b, order)
            error = float(np.max(np.abs(current - previous)))
            if error <= _NORM_TOL:
                self.max_order_error = max(self.max_order_error, error)
                return current
            self.refinements += 1
            previous = current
        self.fallbacks += 1
        current = self.reference(k, b)
        error = float(np.max(np.abs(current - previous)))
        self.max_reference_error = max(self.max_reference_error, error)
        if error > 2e-08:
            raise FloatingPointError('Kent quadrature rules disagree')
        return current

    def audit(self, model, all_states=False):
        k, b = (model['concentration'], model['beta'])
        indices = range(len(k)) if all_states else sorted({int(np.argmax(k)), int(np.argmax(b)), int(np.argmax(2 * b / k)), int(np.argmin(k))})
        error = 0.0
        for j in indices:
            error = max(error, float(np.max(np.abs(self.evaluate(float(k[j]), float(b[j])) - self.reference(k[j], b[j])))))
        self.max_reference_error = max(self.max_reference_error, error)
        if error > 2e-08:
            raise FloatingPointError('independent Kent normalizer audit failed')
        return error

    def self_check(self):
        errors = []
        for k, b in ((1e-06, 0.0), (20.0, 0.0), (1000000.0, 0.0), (40.0, 12.0), (10000.0, 4999.999), (1000000.0, 499999.9)):
            actual = self.evaluate(k, b)
            reference = self.reference(k, b)
            errors.append(float(np.max(np.abs(actual - reference))))
            if b == 0:
                errors.append(float(np.max(np.abs(self._fixed(k, b, 256) - actual))))
        if max(errors) > 2e-08:
            raise FloatingPointError('Kent analytic / concentrated-state check failed')
        return dict(normalizer_selfcheck_max_abs_error=max(errors), stress_kappa_max=1000000.0, stress_rho_max=2 * 499999.9 / 1000000.0)

def _rotation(angles):
    """R=Rx Ry Rz and its explicit derivatives; ROW axes use A=A0 @ R."""
    ca, cb, cc = np.cos(angles)
    sa, sb, sc = np.sin(angles)
    rx = np.array(((1, 0, 0), (0, ca, -sa), (0, sa, ca)), float)
    ry = np.array(((cb, 0, sb), (0, 1, 0), (-sb, 0, cb)), float)
    rz = np.array(((cc, -sc, 0), (sc, cc, 0), (0, 0, 1)), float)
    dx = np.array(((0, 0, 0), (0, -sa, -ca), (0, ca, -sa)), float)
    dy = np.array(((-sb, 0, cb), (0, 0, 0), (-cb, 0, -sb)), float)
    dz = np.array(((-sc, -cc, 0), (cc, -sc, 0), (0, 0, 0)), float)
    return (rx @ ry @ rz, (dx @ ry @ rz, rx @ dy @ rz, rx @ ry @ dz))

def _kent_objective(p, base, mean, second, normalizer):
    rotation, derivatives = _rotation(p[:3])
    axes = base @ rotation
    k = math.exp(float(p[3]))
    b = 0.5 * k * float(p[4])
    lc, ev, ed = normalizer.evaluate(k, b)
    dot = float(axes[0] @ mean)
    sa = axes @ second
    anisotropy = float(sa[1] @ axes[1] - sa[2] @ axes[2])
    value = lc + k * (1 - dot) - b * anisotropy
    gradient = np.empty(5)
    for j, dr in enumerate(derivatives):
        da = base @ dr
        gradient[j] = -k * float(da[0] @ mean) - 2 * b * float(da[1] @ sa[1] - da[2] @ sa[2])
    dk = 1 - dot - ev
    db = ed - anisotropy
    gradient[3] = k * dk + b * db
    gradient[4] = 0.5 * k * db
    return (float(value), gradient)
