from __future__ import annotations

from typing import Literal, Mapping

import numpy as np
from scipy.special import logsumexp

from .data import EventSet, InjectionSet
from .diagnostics import (
    DiagnosticsReport,
    EventDiagnostics,
    SelectionDiagnostics,
    effective_sample_size_from_log_weights,
    finite_fraction,
    logmeanexp,
    max_weight_fraction_from_log_weights,
    relative_mc_error_from_log_weights,
)
from .models import PopulationModel


class HyperLikelihood:
    """Selection-corrected hierarchical likelihood.

    Constants independent of population hyperparameters are intentionally omitted.
    The marginalized mode computes sum_i log L_i - N_obs log beta. The explicit
    rate mode computes N_obs log R + sum_i log L_i - R T beta.
    """

    def __init__(
        self,
        events: EventSet,
        injections: InjectionSet,
        model: PopulationModel,
        rate_mode: Literal["marginalized", "explicit"] = "marginalized",
        observing_time: float = 1.0,
        rate_parameter: str = "rate",
    ):
        if rate_mode not in {"marginalized", "explicit"}:
            raise ValueError("rate_mode must be 'marginalized' or 'explicit'")
        if observing_time <= 0 or not np.isfinite(observing_time):
            raise ValueError("observing_time must be positive and finite")
        events.require_columns(model.required_columns)
        injections.theta(model.required_columns)
        self.events = events
        self.injections = injections
        self.model = model
        self.rate_mode = rate_mode
        self.observing_time = float(observing_time)
        self.rate_parameter = rate_parameter

    def _event_log_weights(self, event, params: Mapping[str, float]) -> np.ndarray:
        return (
            self.model.log_prob(event.theta(self.model.required_columns), params)
            - event.log_ref_prior
        )

    def _selection_log_weights(self, params: Mapping[str, float]) -> np.ndarray:
        inj = self.injections
        return (
            self.model.log_prob(inj.theta(self.model.required_columns), params) - inj.log_draw_pdf
        )

    def event_log_terms(self, params: Mapping[str, float]) -> dict[str, float]:
        return {e.name: logmeanexp(self._event_log_weights(e, params)) for e in self.events.events}

    def selection_log_beta(self, params: Mapping[str, float]) -> float:
        lw = self._selection_log_weights(params)
        if np.isnan(lw).any():
            raise ValueError("selection weights contain NaN")
        return float(logsumexp(lw) - np.log(self.injections.n_generated))

    def selection_beta(self, params: Mapping[str, float]) -> float:
        logb = self.selection_log_beta(params)
        return float(np.exp(logb)) if np.isfinite(logb) else 0.0

    def log_likelihood(self, params: Mapping[str, float]) -> float:
        terms = self.event_log_terms(params)
        if any(not np.isfinite(v) for v in terms.values()):
            return -np.inf
        logb = self.selection_log_beta(params)
        beta = float(np.exp(logb)) if np.isfinite(logb) else 0.0
        if beta <= 0 or not np.isfinite(beta):
            return -np.inf
        total = float(sum(terms.values()))
        if self.rate_mode == "marginalized":
            out = total - self.events.n_events * logb
        else:
            if self.rate_parameter not in params:
                raise KeyError(f"missing rate parameter {self.rate_parameter}")
            rate = float(params[self.rate_parameter])
            if rate <= 0 or not np.isfinite(rate):
                return -np.inf
            out = self.events.n_events * np.log(rate) + total - rate * self.observing_time * beta
        if np.isnan(out):
            raise ValueError("likelihood evaluated to NaN")
        return float(out)

    def __call__(self, params: Mapping[str, float]) -> float:
        return self.log_likelihood(params)

    def as_logposterior(self, prior_fn):
        def lp(params):
            prior = float(prior_fn(params))
            if np.isnan(prior):
                raise ValueError("prior returned NaN")
            return -np.inf if not np.isfinite(prior) else prior + self.log_likelihood(params)

        return lp

    def diagnostics(
        self,
        params: Mapping[str, float],
        min_event_ess: float = 100,
        min_event_ess_fraction: float = 0.05,
        max_event_weight_fraction: float = 0.2,
        max_selection_relerr: float = 0.1,
        min_selection_ess: float = 100,
        max_selection_weight_fraction: float = 0.2,
    ) -> DiagnosticsReport:
        evs = []
        warnings: list[str] = []
        for e in self.events.events:
            lw = self._event_log_weights(e, params)
            ess = effective_sample_size_from_log_weights(lw)
            mw = max_weight_fraction_from_log_weights(lw)
            ff = finite_fraction(lw)
            lt = logmeanexp(lw)
            ew = []
            if ff < 1:
                ew.append("nonfinite event weights")
            if ess < min_event_ess or ess / e.n_samples < min_event_ess_fraction:
                ew.append("low event ESS")
            if mw > max_event_weight_fraction:
                ew.append("single posterior sample dominates event weight")
            warnings.extend(f"{e.name}: {w}" for w in ew)
            evs.append(
                EventDiagnostics(e.name, e.n_samples, ff, ess, ess / e.n_samples, mw, lt, ew)
            )
        lw = self._selection_log_weights(params)
        logb = float(logsumexp(lw) - np.log(self.injections.n_generated))
        beta = float(np.exp(logb)) if np.isfinite(logb) else 0.0
        ess = effective_sample_size_from_log_weights(lw)
        mw = max_weight_fraction_from_log_weights(lw)
        rel = relative_mc_error_from_log_weights(lw)
        sw = []
        if beta <= 0 or not np.isfinite(beta):
            sw.append("beta is zero or nonfinite")
        if rel > max_selection_relerr:
            sw.append("selection beta has high relative MC error")
        if ess < min_selection_ess:
            sw.append("low selection ESS")
        if mw > max_selection_weight_fraction:
            sw.append("single injection dominates selection estimate")
        if finite_fraction(lw) < 1:
            sw.append("nonfinite selection weights")
        warnings.extend(f"selection: {w}" for w in sw)
        sd = SelectionDiagnostics(
            self.injections.n_detected,
            self.injections.n_generated,
            finite_fraction(lw),
            ess,
            ess / max(self.injections.n_detected, 1),
            mw,
            beta,
            logb,
            rel,
            sw,
        )
        return DiagnosticsReport(evs, sd, warnings)
