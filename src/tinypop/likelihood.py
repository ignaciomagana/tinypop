from __future__ import annotations
from typing import Literal, Mapping
import numpy as np
from scipy.special import logsumexp
from .data import EventSet, InjectionSet
from .models import PopulationModel
from .diagnostics import *

class HyperLikelihood:
    """Selection-corrected hierarchical likelihood, omitting constants independent of parameters."""
    def __init__(self, events: EventSet, injections: InjectionSet, model: PopulationModel, rate_mode: Literal["marginalized","explicit"]="marginalized", observing_time: float=1.0, rate_parameter: str="rate"):
        if rate_mode not in {"marginalized","explicit"}: raise ValueError("rate_mode must be 'marginalized' or 'explicit'")
        if observing_time<=0: raise ValueError("observing_time must be > 0")
        events.require_columns(model.required_columns); injections.theta(model.required_columns)
        self.events=events; self.injections=injections; self.model=model; self.rate_mode=rate_mode; self.observing_time=float(observing_time); self.rate_parameter=rate_parameter
    def event_log_terms(self, params):
        out={}
        for e in self.events.events:
            lw=self.model.log_prob(e.theta(self.model.required_columns), params)-e.log_ref_prior
            out[e.name]=logmeanexp(lw)
        return out
    def selection_log_beta(self, params):
        inj=self.injections; lw=self.model.log_prob(inj.theta(self.model.required_columns), params)-inj.log_draw_pdf
        return float(logsumexp(lw)-np.log(inj.n_generated))
    def selection_beta(self, params): return float(np.exp(self.selection_log_beta(params)))
    def log_likelihood(self, params):
        terms=self.event_log_terms(params); logb=self.selection_log_beta(params); beta=float(np.exp(logb))
        if beta<=0 or not np.isfinite(beta): return -np.inf
        s=float(sum(terms.values()))
        if self.rate_mode=="marginalized": return s - self.events.n_events*logb
        if self.rate_parameter not in params: raise KeyError(f"missing rate parameter {self.rate_parameter}")
        r=float(params[self.rate_parameter])
        if r<=0 or not np.isfinite(r): return -np.inf
        return self.events.n_events*np.log(r)+s-r*self.observing_time*beta
    def __call__(self, params): return self.log_likelihood(params)
    def as_logposterior(self, prior_fn):
        def lp(params):
            p=float(prior_fn(params))
            return -np.inf if not np.isfinite(p) else p + self.log_likelihood(params)
        return lp
    def diagnostics(self, params, min_event_ess=100, min_event_ess_fraction=0.05, max_event_weight_fraction=0.2, max_selection_relerr=0.1, min_selection_ess=100, max_selection_weight_fraction=0.2):
        evs=[]; warns=[]
        for e in self.events.events:
            lw=self.model.log_prob(e.theta(self.model.required_columns), params)-e.log_ref_prior
            ed=[]; ess=effective_sample_size_from_log_weights(lw); mw=max_weight_fraction_from_log_weights(lw); ff=finite_fraction(lw); lt=logmeanexp(lw)
            if ff<1: ed.append("nonfinite event weights")
            if ess<min_event_ess or ess/e.n_samples<min_event_ess_fraction: ed.append("low event ESS")
            if mw>max_event_weight_fraction: ed.append("single posterior sample dominates event weight")
            warns += [f"{e.name}: {w}" for w in ed]
            evs.append(EventDiagnostics(e.name,e.n_samples,ff,ess,ess/e.n_samples,mw,lt,ed))
        inj=self.injections; lw=self.model.log_prob(inj.theta(self.model.required_columns), params)-inj.log_draw_pdf
        logb=float(logsumexp(lw)-np.log(inj.n_generated)); beta=float(np.exp(logb)) if np.isfinite(logb) else 0.0
        ess=effective_sample_size_from_log_weights(lw); mw=max_weight_fraction_from_log_weights(lw); rel=relative_mc_error_from_log_weights(lw); sw=[]
        if beta<=0 or not np.isfinite(beta): sw.append("beta is zero or nonfinite")
        if rel>max_selection_relerr: sw.append("selection beta has high relative MC error")
        if ess<min_selection_ess: sw.append("low selection ESS")
        if mw>max_selection_weight_fraction: sw.append("single injection dominates selection estimate")
        if finite_fraction(lw)<1: sw.append("nonfinite selection weights")
        warns += [f"selection: {w}" for w in sw]
        sd=SelectionDiagnostics(inj.n_detected, inj.n_generated, finite_fraction(lw), ess, ess/max(inj.n_detected,1), mw, beta, logb, rel, sw)
        return DiagnosticsReport(evs, sd, warns)
