"""Readable, deterministic provenance records for likelihood preflight runs."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import yaml

from . import __version__
from .io import save_yaml

if TYPE_CHECKING:
    from .diagnostics import DiagnosticsReport
    from .evaluate import EvaluationResult
    from .likelihood import HyperLikelihood


def _evaluation_dict(
    params: Mapping[str, float],
    evaluation: EvaluationResult | Mapping[str, Any] | None,
) -> dict[str, Any]:
    if evaluation is None:
        return {"params": dict(params)}
    if isinstance(evaluation, Mapping):
        result = dict(evaluation)
    else:
        result = {
            "params": dict(evaluation.params),
            "log_likelihood": evaluation.log_likelihood,
            "selection_log_beta": evaluation.selection_log_beta,
            "selection_beta": evaluation.selection_beta,
            "verdict": evaluation.verdict,
        }
    result["params"] = dict(params)
    return result


def make_likelihood_card(
    likelihood: HyperLikelihood,
    params: Mapping[str, float] | None = None,
    diagnostics: DiagnosticsReport | Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
    *,
    data_file: str | Path | None = None,
    data_format: str | None = None,
    evaluation: EvaluationResult | Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a schema-0.2 card while preserving the v0.1 call signature.

    The extra mapping is retained as a compatibility alias and is merged into
    top-level metadata. Explicit extra values take precedence.
    """

    data: dict[str, Any] = {}
    if data_file is not None:
        data["file"] = str(data_file)
    if data_format is not None:
        data["format"] = data_format
    data.update(
        {
            "n_events": likelihood.events.n_events,
            "event_names": likelihood.events.names,
            "event_columns": list(likelihood.events.columns),
            "injection_columns": list(likelihood.injections.columns),
            "n_detected_injections": likelihood.injections.n_detected,
            "n_generated_injections": likelihood.injections.n_generated,
        }
    )
    card: dict[str, Any] = {
        "schema_version": "0.2",
        "package": {"name": "tinypop", "version": __version__},
        "data": data,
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
        card["evaluation"] = _evaluation_dict(params, evaluation)
    if diagnostics is not None:
        card["diagnostics"] = (
            dict(diagnostics) if isinstance(diagnostics, Mapping) else diagnostics.to_dict()
        )
    merged_metadata = dict(metadata or {})
    merged_metadata.update(extra or {})
    if merged_metadata:
        card["metadata"] = merged_metadata
    return card


def write_likelihood_card(
    path: str | Path,
    likelihood: HyperLikelihood,
    params: Mapping[str, float] | None = None,
    diagnostics: DiagnosticsReport | Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Write a likelihood card and return the exact serialized mapping."""

    card = make_likelihood_card(likelihood, params, diagnostics, extra, **kwargs)
    save_yaml(card, path)
    return card


def load_likelihood_card(path: str | Path) -> dict[str, Any]:
    """Load a likelihood card without imposing a versioned schema validator."""

    with Path(path).open(encoding="utf-8") as stream:
        card = yaml.safe_load(stream)
    if not isinstance(card, dict):
        raise ValueError("likelihood card must be a YAML mapping")
    return card
