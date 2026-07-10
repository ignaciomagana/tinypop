from __future__ import annotations
from typing import Callable, Mapping, Sequence
import numpy as np
from scipy.special import logsumexp, ndtr


class PopulationModel:
    def __init__(
        self,
        log_prob: Callable[[Mapping[str, np.ndarray], Mapping[str, float]], np.ndarray],
        required_columns: Sequence[str],
        name="custom",
        parameter_names: Sequence[str] | None = None,
        backend_spec: tuple[str, tuple[str, ...]] | None = None,
    ):
        self._log_prob = log_prob
        self.required_columns = tuple(dict.fromkeys(required_columns))
        self.name = name
        self.parameter_names = tuple(parameter_names or ())
        # Built-in factories populate this small, array-backend-neutral descriptor.
        # Optional backends can evaluate the model without tracing NumPy callables;
        # custom PopulationModel callables intentionally remain NumPy-only.
        self.backend_spec = backend_spec

    def log_prob(self, theta, params):
        n = len(next(iter(theta.values()))) if theta else 0
        out = np.asarray(self._log_prob(theta, params), dtype=float)
        if out.shape != (n,):
            raise ValueError(f"model {self.name} returned shape {out.shape}, expected {(n,)}")
        if np.isnan(out).any():
            raise ValueError(f"model {self.name} returned nan")
        return out

    def __call__(self, theta, params):
        return self.log_prob(theta, params)

    def __mul__(self, other):
        return ProductModel([self, other])


class ProductModel(PopulationModel):
    def __init__(self, models):
        self.models = []
        for m in models:
            if isinstance(m, ProductModel):
                self.models.extend(m.models)
            else:
                self.models.append(m)
        cols = []
        pars = []
        for m in self.models:
            cols += list(m.required_columns)
            pars += list(m.parameter_names)
        super().__init__(
            self._lp, tuple(dict.fromkeys(cols)), "product", tuple(dict.fromkeys(pars))
        )

    def _lp(self, theta, params):
        vals = [m.log_prob(theta, params) for m in self.models]
        return np.sum(vals, axis=0)

    def __mul__(self, other):
        return ProductModel(self.models + [other])


def _param(params, name):
    try:
        return float(params[name])
    except KeyError as e:
        raise KeyError(f"missing model parameter {name}") from e


def Uniform(column, minimum_param, maximum_param, name=None):
    def lp(theta, p):
        x = theta[column]
        lo = _param(p, minimum_param)
        hi = _param(p, maximum_param)
        if not hi > lo:
            return np.full_like(x, -np.inf, dtype=float)
        return np.where((x >= lo) & (x <= hi), -np.log(hi - lo), -np.inf)

    return PopulationModel(
        lp,
        [column],
        name or f"uniform_{column}",
        [minimum_param, maximum_param],
        ("uniform", (column, minimum_param, maximum_param)),
    )


def PowerLaw(column, alpha_param, minimum_param, maximum_param, name=None):
    def lp(theta, p):
        x = theta[column]
        a = _param(p, alpha_param)
        lo = _param(p, minimum_param)
        hi = _param(p, maximum_param)
        if not (lo > 0 and hi > lo):
            return np.full_like(x, -np.inf, dtype=float)
        if abs(a - 1.0) < 1e-8:
            logc = -np.log(np.log(hi / lo))
        else:
            c = (1 - a) / (hi ** (1 - a) - lo ** (1 - a))
            if c <= 0 or not np.isfinite(c):
                return np.full_like(x, -np.inf, dtype=float)
            logc = np.log(c)
        return np.where((x >= lo) & (x <= hi), logc - a * np.log(x), -np.inf)

    return PopulationModel(
        lp,
        [column],
        name or f"powerlaw_{column}",
        [alpha_param, minimum_param, maximum_param],
        ("powerlaw", (column, alpha_param, minimum_param, maximum_param)),
    )


def Gaussian(column, mu_param, sigma_param, name=None):
    def lp(theta, p):
        x = theta[column]
        mu = _param(p, mu_param)
        sig = _param(p, sigma_param)
        if sig <= 0:
            return np.full_like(x, -np.inf, dtype=float)
        return -0.5 * ((x - mu) / sig) ** 2 - np.log(sig) - 0.5 * np.log(2 * np.pi)

    return PopulationModel(
        lp,
        [column],
        name or f"gaussian_{column}",
        [mu_param, sigma_param],
        ("gaussian", (column, mu_param, sigma_param)),
    )


def TruncatedGaussian(column, mu_param, sigma_param, minimum_param, maximum_param, name=None):
    def lp(theta, p):
        x = theta[column]
        mu = _param(p, mu_param)
        sig = _param(p, sigma_param)
        lo = _param(p, minimum_param)
        hi = _param(p, maximum_param)
        if sig <= 0 or hi <= lo:
            return np.full_like(x, -np.inf, dtype=float)
        z = ndtr((hi - mu) / sig) - ndtr((lo - mu) / sig)
        if z <= 0:
            return np.full_like(x, -np.inf, dtype=float)
        base = -0.5 * ((x - mu) / sig) ** 2 - np.log(sig) - 0.5 * np.log(2 * np.pi) - np.log(z)
        return np.where((x >= lo) & (x <= hi), base, -np.inf)

    return PopulationModel(
        lp,
        [column],
        name or f"truncgaussian_{column}",
        [mu_param, sigma_param, minimum_param, maximum_param],
        (
            "truncated_gaussian",
            (column, mu_param, sigma_param, minimum_param, maximum_param),
        ),
    )


class MixtureModel(PopulationModel):
    def __init__(self, components, weight_params):
        self.components = list(components)
        self.weight_params = tuple(weight_params)
        if len(self.components) != len(self.weight_params):
            raise ValueError("MixtureModel requires one weight parameter per component")
        cols = []
        pars = list(weight_params)
        for c in self.components:
            cols += list(c.required_columns)
            pars += list(c.parameter_names)
        super().__init__(
            self._lp, tuple(dict.fromkeys(cols)), "mixture", tuple(dict.fromkeys(pars))
        )

    def _lp(self, theta, params):
        w = np.array([_param(params, k) for k in self.weight_params], dtype=float)
        n = len(next(iter(theta.values())))
        if (
            len(w) != len(self.components)
            or np.any(w <= 0)
            or not np.all(np.isfinite(w))
            or np.sum(w) <= 0
        ):
            return np.full(n, -np.inf)
        lw = np.log(w) - np.log(np.sum(w))
        vals = np.vstack([c.log_prob(theta, params) + lw[i] for i, c in enumerate(self.components)])
        return logsumexp(vals, axis=0)


def RedshiftPowerLaw(column="z", kappa_param="kappa", zmax_param="zmax"):
    """Toy normalized density proportional to (1+z)^kappa on [0,zmax]; not cosmological."""

    def lp(theta, p):
        z = theta[column]
        k = _param(p, kappa_param)
        zmax = _param(p, zmax_param)
        if zmax <= 0:
            return np.full_like(z, -np.inf)
        if abs(k + 1) < 1e-8:
            norm = np.log1p(zmax)
        else:
            norm = ((1 + zmax) ** (k + 1) - 1) / (k + 1)
        if norm <= 0:
            return np.full_like(z, -np.inf)
        return np.where((z >= 0) & (z <= zmax), k * np.log1p(z) - np.log(norm), -np.inf)

    return PopulationModel(
        lp,
        [column],
        f"redshift_powerlaw_{column}",
        [kappa_param, zmax_param],
        ("redshift_powerlaw", (column, kappa_param, zmax_param)),
    )
