"""Optional JAX kernels for differentiable population likelihoods.

Importing tinypop never imports JAX. This module also delays importing JAX
until a kernel or likelihood is constructed, so JAX remains optional.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np

from .models import MixtureModel, PopulationModel, ProductModel

if TYPE_CHECKING:
    from .data import EventSet, InjectionSet
    from .likelihood import HyperLikelihood as NumPyHyperLikelihood

__all__ = ["available", "log_prob", "HyperLikelihood", "JAXHyperLikelihood"]


def available() -> bool:
    """Return whether JAX can be imported in the current environment."""

    try:
        importlib.import_module("jax")
        importlib.import_module("jax.numpy")
        importlib.import_module("jax.scipy.special")
    except ImportError:
        return False
    return True


def _require_jax() -> tuple[Any, Any, Any]:
    try:
        jax_module = importlib.import_module("jax")
        jnp = importlib.import_module("jax.numpy")
        special = importlib.import_module("jax.scipy.special")
    except ImportError as error:
        raise ImportError(
            "tinypop's JAX backend requires the optional 'jax' dependency; "
            "install tinypop with its JAX extra or install jax directly"
        ) from error
    return jax_module, jnp, special


def _parameter(params: Mapping[str, Any], name: str, jnp: Any) -> Any:
    try:
        value = jnp.asarray(params[name])
    except KeyError as error:
        raise KeyError(f"missing model parameter {name}") from error
    if value.ndim != 0:
        raise ValueError(f"model parameter {name} must be scalar, got shape {value.shape}")
    return value


def _ndim(value: Any) -> int:
    ndim = getattr(value, "ndim", None)
    return int(np.ndim(value) if ndim is None else ndim)


def _sample_count(theta: Mapping[str, Any]) -> int:
    if not theta:
        return 0
    first = next(iter(theta.values()))
    if _ndim(first) != 1:
        raise ValueError("model sample columns must be one-dimensional")
    return len(first)


def _exprel(value: Any, jnp: Any) -> Any:
    """Stable expm1(x) / x with a smooth series around zero."""

    near_zero = jnp.abs(value) < 1e-4
    safe_value = jnp.where(near_zero, jnp.ones_like(value), value)
    general = jnp.expm1(value) / safe_value
    square = value * value
    series = 1 + value / 2 + square / 6 + square * value / 24 + square * square / 120
    return jnp.where(near_zero, series, general)


def _builtin_log_prob(
    model: PopulationModel,
    theta: Mapping[str, Any],
    params: Mapping[str, Any],
    jnp: Any,
    special: Any,
) -> Any:
    spec = model.backend_spec
    if spec is None:
        raise TypeError(
            f"model {model.name!r} is a custom NumPy model and has no JAX kernel; "
            "use a tinypop built-in model"
        )
    kind, names = spec

    if kind == "uniform":
        column, minimum_param, maximum_param = names
        x = jnp.asarray(theta[column])
        lo = _parameter(params, minimum_param, jnp)
        hi = _parameter(params, maximum_param, jnp)
        valid = hi > lo
        width = jnp.where(valid, hi - lo, jnp.ones_like(hi))
        support = (x >= lo) & (x <= hi)
        return jnp.where(valid & support, -jnp.log(width), -jnp.inf)

    if kind == "powerlaw":
        column, alpha_param, minimum_param, maximum_param = names
        x = jnp.asarray(theta[column])
        alpha = _parameter(params, alpha_param, jnp)
        lo = _parameter(params, minimum_param, jnp)
        hi = _parameter(params, maximum_param, jnp)
        valid_bounds = (lo > 0) & (hi > lo)
        safe_lo = jnp.where(valid_bounds, lo, jnp.ones_like(lo))
        safe_hi = jnp.where(valid_bounds, hi, 2 * jnp.ones_like(hi))
        exponent = 1.0 - alpha
        log_ratio = jnp.log(safe_hi / safe_lo)
        integral = safe_lo**exponent * log_ratio * _exprel(exponent * log_ratio, jnp)
        valid_integral = (integral > 0) & jnp.isfinite(integral)
        safe_integral = jnp.where(valid_integral, integral, jnp.ones_like(integral))
        valid = valid_bounds & valid_integral
        support = (x >= lo) & (x <= hi)
        safe_x = jnp.where(x > 0, x, jnp.ones_like(x))
        base = -jnp.log(safe_integral) - alpha * jnp.log(safe_x)
        return jnp.where(valid & support, base, -jnp.inf)

    if kind == "gaussian":
        column, mu_param, sigma_param = names
        x = jnp.asarray(theta[column])
        mu = _parameter(params, mu_param, jnp)
        sigma = _parameter(params, sigma_param, jnp)
        valid = sigma > 0
        safe_sigma = jnp.where(valid, sigma, jnp.ones_like(sigma))
        base = -0.5 * ((x - mu) / safe_sigma) ** 2 - jnp.log(safe_sigma) - 0.5 * jnp.log(2 * jnp.pi)
        return jnp.where(valid, base, -jnp.inf)

    if kind == "truncated_gaussian":
        column, mu_param, sigma_param, minimum_param, maximum_param = names
        x = jnp.asarray(theta[column])
        mu = _parameter(params, mu_param, jnp)
        sigma = _parameter(params, sigma_param, jnp)
        lo = _parameter(params, minimum_param, jnp)
        hi = _parameter(params, maximum_param, jnp)
        valid_bounds = (sigma > 0) & (hi > lo)
        safe_sigma = jnp.where(valid_bounds, sigma, jnp.ones_like(sigma))
        safe_lo = jnp.where(valid_bounds, lo, jnp.zeros_like(lo))
        safe_hi = jnp.where(valid_bounds, hi, jnp.ones_like(hi))
        normalization = special.ndtr((safe_hi - mu) / safe_sigma) - special.ndtr(
            (safe_lo - mu) / safe_sigma
        )
        valid_normalization = (normalization > 0) & jnp.isfinite(normalization)
        safe_normalization = jnp.where(
            valid_normalization, normalization, jnp.ones_like(normalization)
        )
        base = (
            -0.5 * ((x - mu) / safe_sigma) ** 2
            - jnp.log(safe_sigma)
            - 0.5 * jnp.log(2 * jnp.pi)
            - jnp.log(safe_normalization)
        )
        valid = valid_bounds & valid_normalization
        support = (x >= lo) & (x <= hi)
        return jnp.where(valid & support, base, -jnp.inf)

    if kind == "redshift_powerlaw":
        column, kappa_param, zmax_param = names
        z = jnp.asarray(theta[column])
        kappa = _parameter(params, kappa_param, jnp)
        zmax = _parameter(params, zmax_param, jnp)
        valid_zmax = zmax > 0
        safe_zmax = jnp.where(valid_zmax, zmax, jnp.ones_like(zmax))
        log_range = jnp.log1p(safe_zmax)
        normalization = log_range * _exprel((kappa + 1) * log_range, jnp)
        valid_normalization = (normalization > 0) & jnp.isfinite(normalization)
        safe_normalization = jnp.where(
            valid_normalization, normalization, jnp.ones_like(normalization)
        )
        safe_z = jnp.where(z >= 0, z, jnp.zeros_like(z))
        support = (z >= 0) & (z <= zmax)
        valid = valid_zmax & valid_normalization
        base = kappa * jnp.log1p(safe_z) - jnp.log(safe_normalization)
        return jnp.where(valid & support, base, -jnp.inf)

    raise TypeError(f"model {model.name!r} has unknown backend kernel {kind!r}")


def _log_prob(
    model: PopulationModel,
    theta: Mapping[str, Any],
    params: Mapping[str, Any],
    jnp: Any,
    special: Any,
) -> Any:
    if isinstance(model, ProductModel):
        if not model.models:
            return jnp.zeros((_sample_count(theta),))
        values = [_log_prob(child, theta, params, jnp, special) for child in model.models]
        return jnp.sum(jnp.stack(values), axis=0)

    if isinstance(model, MixtureModel):
        n_samples = _sample_count(theta)
        if not model.components:
            return jnp.full((n_samples,), -jnp.inf)
        weights = jnp.stack([_parameter(params, name, jnp) for name in model.weight_params])
        total_weight = jnp.sum(weights)
        valid_weights = (
            jnp.all((weights > 0) & jnp.isfinite(weights))
            & (total_weight > 0)
            & jnp.isfinite(total_weight)
        )
        safe_weights = jnp.where(valid_weights, weights, jnp.ones_like(weights))
        log_weights = jnp.log(safe_weights) - jnp.log(jnp.sum(safe_weights))
        values = jnp.stack(
            [
                _log_prob(component, theta, params, jnp, special) + log_weights[index]
                for index, component in enumerate(model.components)
            ]
        )
        mixed = special.logsumexp(values, axis=0)
        return jnp.where(valid_weights, mixed, -jnp.inf)

    return _builtin_log_prob(model, theta, params, jnp, special)


def log_prob(
    model: PopulationModel,
    theta: Mapping[str, Any],
    params: Mapping[str, Any],
) -> Any:
    """Evaluate a built-in population model with JAX arrays and tracers."""

    _, jnp, special = _require_jax()
    missing = [column for column in model.required_columns if column not in theta]
    if missing:
        raise KeyError(f"missing required model columns: {', '.join(missing)}")
    n_samples = _sample_count(theta)
    for column in model.required_columns:
        values = theta[column]
        if _ndim(values) != 1:
            raise ValueError(f"model sample column {column} must be one-dimensional")
        if len(values) != n_samples:
            raise ValueError("model sample columns must have matching lengths")
    result = _log_prob(model, theta, params, jnp, special)
    if result.shape != (n_samples,):
        raise ValueError(
            f"model {model.name} returned shape {result.shape}, expected {(n_samples,)}"
        )
    return result


class JAXHyperLikelihood:
    """JAX-native counterpart of tinypop.HyperLikelihood.

    Data are copied to device arrays once. Parameter mappings remain pytrees,
    so log_likelihood can be differentiated and JIT-compiled directly.
    """

    def __init__(
        self,
        events: EventSet,
        injections: InjectionSet,
        model: PopulationModel,
        rate_mode: str = "marginalized",
        observing_time: float = 1.0,
        rate_parameter: str = "rate",
    ):
        if rate_mode not in {"marginalized", "explicit"}:
            raise ValueError("rate_mode must be 'marginalized' or 'explicit'")
        if observing_time <= 0 or not np.isfinite(observing_time):
            raise ValueError("observing_time must be positive and finite")
        events.require_columns(model.required_columns)
        injections.theta(model.required_columns)
        _, jnp, _ = _require_jax()

        self.events = events
        self.injections = injections
        self.model = model
        self.rate_mode = rate_mode
        self.observing_time = float(observing_time)
        self.rate_parameter = rate_parameter
        self._event_data = tuple(
            (
                event.name,
                {
                    column: jnp.asarray(value)
                    for column, value in event.theta(model.required_columns).items()
                },
                jnp.asarray(event.log_ref_prior),
            )
            for event in events.events
        )
        self._injection_theta = {
            column: jnp.asarray(value)
            for column, value in injections.theta(model.required_columns).items()
        }
        self._injection_log_draw_pdf = jnp.asarray(injections.log_draw_pdf)

    @classmethod
    def from_likelihood(cls, likelihood: NumPyHyperLikelihood) -> JAXHyperLikelihood:
        """Construct from an existing NumPy HyperLikelihood instance."""

        return cls(
            likelihood.events,
            likelihood.injections,
            likelihood.model,
            likelihood.rate_mode,
            likelihood.observing_time,
            likelihood.rate_parameter,
        )

    @staticmethod
    def _logmeanexp(values: Any, jnp: Any, special: Any) -> Any:
        return special.logsumexp(values) - jnp.log(values.size)

    def event_log_terms(self, params: Mapping[str, Any]) -> dict[str, Any]:
        _, jnp, special = _require_jax()
        return {
            name: self._logmeanexp(
                _log_prob(self.model, theta, params, jnp, special) - log_ref_prior,
                jnp,
                special,
            )
            for name, theta, log_ref_prior in self._event_data
        }

    def selection_log_beta(self, params: Mapping[str, Any]) -> Any:
        _, jnp, special = _require_jax()
        log_weights = (
            _log_prob(self.model, self._injection_theta, params, jnp, special)
            - self._injection_log_draw_pdf
        )
        return special.logsumexp(log_weights) - jnp.log(self.injections.n_generated)

    def selection_beta(self, params: Mapping[str, Any]) -> Any:
        _, jnp, _ = _require_jax()
        log_beta = self.selection_log_beta(params)
        return jnp.where(jnp.isfinite(log_beta), jnp.exp(log_beta), 0.0)

    def log_likelihood(self, params: Mapping[str, Any]) -> Any:
        _, jnp, _ = _require_jax()
        term_values = jnp.stack(tuple(self.event_log_terms(params).values()))
        total = jnp.sum(term_values)
        log_beta = self.selection_log_beta(params)
        beta = jnp.where(jnp.isfinite(log_beta), jnp.exp(log_beta), 0.0)
        valid = jnp.all(jnp.isfinite(term_values)) & (beta > 0) & jnp.isfinite(beta)

        if self.rate_mode == "marginalized":
            result = total - self.events.n_events * log_beta
        else:
            if self.rate_parameter not in params:
                raise KeyError(f"missing rate parameter {self.rate_parameter}")
            rate = _parameter(params, self.rate_parameter, jnp)
            valid_rate = (rate > 0) & jnp.isfinite(rate)
            safe_rate = jnp.where(valid_rate, rate, jnp.ones_like(rate))
            result = (
                self.events.n_events * jnp.log(safe_rate)
                + total
                - rate * self.observing_time * beta
            )
            valid = valid & valid_rate
        return jnp.where(valid, result, -jnp.inf)

    def __call__(self, params: Mapping[str, Any]) -> Any:
        return self.log_likelihood(params)

    def as_logposterior(self, prior_fn: Any) -> Any:
        def log_posterior(params: Mapping[str, Any]) -> Any:
            _, jnp, _ = _require_jax()
            prior = jnp.asarray(prior_fn(params))
            if prior.ndim != 0:
                raise ValueError(f"prior must return a scalar, got shape {prior.shape}")
            return jnp.where(jnp.isfinite(prior), prior + self.log_likelihood(params), -jnp.inf)

        return log_posterior


# The short name reads naturally when imported from the backend module, while
# JAXHyperLikelihood stays explicit when imported alongside the NumPy class.
HyperLikelihood = JAXHyperLikelihood
