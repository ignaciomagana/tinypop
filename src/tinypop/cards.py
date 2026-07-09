from __future__ import annotations
from typing import Any, Mapping
from . import __version__
from .io import save_yaml


def make_likelihood_card(
    likelihood,
    params: Mapping[str, float] | None = None,
    diagnostics=None,
    extra: Mapping[str, Any] | None = None,
):
    card = {
        "schema_version": "0.1",
        "package": {"name": "tinypop", "version": __version__},
        "data": {
            "n_events": likelihood.events.n_events,
            "event_names": likelihood.events.names,
            "event_columns": list(likelihood.events.columns),
            "injection_columns": list(likelihood.injections.columns),
            "n_detected_injections": likelihood.injections.n_detected,
            "n_generated_injections": likelihood.injections.n_generated,
        },
        "model": {
            "name": likelihood.model.name,
            "required_columns": list(likelihood.model.required_columns),
            "parameter_names": list(likelihood.model.parameter_names),
        },
        "likelihood": {
            "rate_mode": likelihood.rate_mode,
            "observing_time": likelihood.observing_time,
            "rate_parameter": likelihood.rate_parameter,
        },
    }
    if params is not None:
        card["params"] = dict(params)
    if diagnostics is not None:
        card["diagnostics"] = diagnostics.to_dict()
    if extra:
        card["extra"] = dict(extra)
    return card


def write_likelihood_card(path, likelihood, params=None, diagnostics=None, extra=None):
    card = make_likelihood_card(likelihood, params, diagnostics, extra)
    save_yaml(card, path)
    return card
