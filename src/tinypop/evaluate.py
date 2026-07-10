from __future__ import annotations

import csv
import math
import operator
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from os import PathLike
from pathlib import Path
from typing import Any, Literal, TextIO, Union

from .likelihood import HyperLikelihood


DEFAULT_MAX_GRID_POINTS = 10_000

Verdict = Literal["invalid likelihood", "warnings present", "safe to sample"]
RowValue = Union[str, int, float, bool, None]


def _json_safe(value: Any) -> Any:
    """Return builtin containers/scalars accepted by strict JSON encoders."""

    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None

    # Diagnostics currently contain builtin scalars. Supporting scalar objects
    # with ``item`` keeps rows robust to NumPy-backed implementations without
    # making NumPy part of this small serialization layer.
    item = getattr(value, "item", None)
    if callable(item):
        return _json_safe(item())
    return str(value)


@dataclass(frozen=True)
class EvaluationResult:
    params: dict[str, float]
    log_likelihood: float
    selection_log_beta: float
    selection_beta: float
    verdict: Verdict
    warnings: list[str]
    diagnostics: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        """Return a structured representation safe for strict JSON encoding."""

        return {
            "params": {name: _json_safe(value) for name, value in sorted(self.params.items())},
            "log_likelihood": _json_safe(self.log_likelihood),
            "selection_log_beta": _json_safe(self.selection_log_beta),
            "selection_beta": _json_safe(self.selection_beta),
            "verdict": self.verdict,
            "warnings": list(self.warnings),
            "diagnostics": _json_safe(self.diagnostics),
        }

    def to_row(self) -> dict[str, RowValue]:
        """Flatten this result into deterministic JSON- and CSV-safe fields."""

        row: dict[str, RowValue] = {
            f"param_{name}": _json_safe(value) for name, value in sorted(self.params.items())
        }
        row.update(
            {
                "log_likelihood": _json_safe(self.log_likelihood),
                "selection_log_beta": _json_safe(self.selection_log_beta),
                "selection_beta": _json_safe(self.selection_beta),
                "verdict": self.verdict,
                "n_warnings": len(self.warnings),
                "warnings": "; ".join(self.warnings),
                "selection_ess": None,
                "selection_relerr": None,
                "worst_event_ess_fraction": None,
            }
        )
        if self.diagnostics is not None:
            selection = self.diagnostics.get("selection")
            if isinstance(selection, Mapping):
                row["selection_ess"] = _json_safe(selection.get("ess"))
                row["selection_relerr"] = _json_safe(selection.get("relative_mc_error"))
            events = self.diagnostics.get("events")
            if isinstance(events, list) and events:
                ess_fractions = [
                    float(value)
                    for event in events
                    if isinstance(event, Mapping)
                    and (value := event.get("ess_fraction")) is not None
                ]
                if ess_fractions:
                    row["worst_event_ess_fraction"] = _json_safe(min(ess_fractions))
        return row


def _finite_float(value: Any, description: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{description} must be a finite number, not a boolean")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{description} must be a finite number, got {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"{description} must be finite, got {value!r}")
    return result


def _positive_int(value: Any, description: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{description} must be a positive integer, not a boolean")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{description} must be a positive integer, got {value!r}") from exc
    if result < 1:
        raise ValueError(f"{description} must be at least 1, got {result}")
    return result


def _normalise_params(params: Mapping[str, float]) -> dict[str, float]:
    if not isinstance(params, Mapping):
        raise TypeError("params must be a mapping of parameter names to numbers")
    normalised: dict[str, float] = {}
    for name, value in params.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"parameter names must be non-empty strings, got {name!r}")
        normalised[name] = _finite_float(value, f"parameter {name!r}")
    return dict(sorted(normalised.items()))


def _log_likelihood_from_diagnostics(
    like: HyperLikelihood, params: Mapping[str, float], diagnostics: Mapping[str, Any]
) -> tuple[float, float, float]:
    """Reconstruct HyperLikelihood's formula from its one diagnostics pass."""

    event_diagnostics = diagnostics["events"]
    selection = diagnostics["selection"]
    event_terms = [float(event["log_term"]) for event in event_diagnostics]
    log_beta = float(selection["log_beta"])
    beta = float(selection["beta"])

    if any(not math.isfinite(term) for term in event_terms):
        return -math.inf, log_beta, beta
    if beta <= 0.0 or not math.isfinite(beta):
        return -math.inf, log_beta, beta

    total = float(sum(event_terms))
    if like.rate_mode == "marginalized":
        log_likelihood = total - like.events.n_events * log_beta
    else:
        if like.rate_parameter not in params:
            raise KeyError(f"missing rate parameter {like.rate_parameter}")
        rate = float(params[like.rate_parameter])
        if rate <= 0.0 or not math.isfinite(rate):
            return -math.inf, log_beta, beta
        log_likelihood = (
            like.events.n_events * math.log(rate) + total - rate * like.observing_time * beta
        )
    if math.isnan(log_likelihood):
        raise ValueError("likelihood evaluated to NaN")
    return float(log_likelihood), log_beta, beta


def evaluate_point(like: HyperLikelihood, params: Mapping[str, float]) -> EvaluationResult:
    """Evaluate a point once, including likelihood diagnostics and verdict."""

    normalised_params = _normalise_params(params)
    if like.rate_mode == "explicit" and like.rate_parameter not in normalised_params:
        raise KeyError(f"missing rate parameter {like.rate_parameter}")
    report = like.diagnostics(normalised_params)
    diagnostics = report.to_dict()
    log_likelihood, log_beta, beta = _log_likelihood_from_diagnostics(
        like, normalised_params, diagnostics
    )
    warnings = list(report.warnings)
    verdict: Verdict
    if not math.isfinite(log_likelihood):
        verdict = "invalid likelihood"
    elif warnings:
        verdict = "warnings present"
    else:
        verdict = "safe to sample"
    return EvaluationResult(
        params=normalised_params,
        log_likelihood=log_likelihood,
        selection_log_beta=log_beta,
        selection_beta=beta,
        verdict=verdict,
        warnings=warnings,
        diagnostics=_json_safe(diagnostics),
    )


def linear_values(minimum: float, maximum: float, n: int) -> tuple[float, ...]:
    """Return ``n`` evenly spaced finite values, including both endpoints."""

    low = _finite_float(minimum, "linear minimum")
    high = _finite_float(maximum, "linear maximum")
    count = _positive_int(n, "linear point count")
    if high < low:
        raise ValueError(
            f"linear maximum must be greater than or equal to minimum ({high} < {low})"
        )
    if count == 1:
        return (low,)
    values = tuple(
        low * (1.0 - index / (count - 1)) + high * index / (count - 1) for index in range(count)
    )
    # Preserve the user-supplied endpoints exactly rather than their arithmetic
    # reconstructions.
    return (low, *values[1:-1], high)


def log_values(minimum: float, maximum: float, n: int) -> tuple[float, ...]:
    """Return ``n`` logarithmically spaced positive values, endpoints included."""

    low = _finite_float(minimum, "log minimum")
    high = _finite_float(maximum, "log maximum")
    count = _positive_int(n, "log point count")
    if low <= 0.0 or high <= 0.0:
        raise ValueError("log scale requires positive minimum and maximum")
    if high < low:
        raise ValueError(f"log maximum must be greater than or equal to minimum ({high} < {low})")
    if count == 1:
        return (low,)
    log_low = math.log(low)
    log_high = math.log(high)
    values = tuple(
        math.exp(log_low + (log_high - log_low) * index / (count - 1)) for index in range(count)
    )
    return (low, *values[1:-1], high)


def explicit_values(values: str | Iterable[float]) -> tuple[float, ...]:
    """Parse comma-separated or iterable explicit parameter values."""

    if isinstance(values, str):
        parts: Iterable[Any] = values.split(",")
    else:
        try:
            parts = iter(values)
        except TypeError as exc:
            raise ValueError("explicit values must be comma-separated or iterable") from exc

    parsed: list[float] = []
    for index, value in enumerate(parts, start=1):
        if isinstance(value, str):
            value = value.strip()
            if not value:
                raise ValueError(f"explicit value {index} is empty")
        parsed.append(_finite_float(value, f"explicit value {index}"))
    if not parsed:
        raise ValueError("at least one explicit value is required")
    return tuple(parsed)


def parameter_values(
    minimum: float, maximum: float, n: int, *, scale: str = "linear"
) -> tuple[float, ...]:
    """Build a linear or logarithmic scan axis."""

    normalised_scale = scale.strip().lower() if isinstance(scale, str) else ""
    if normalised_scale == "linear":
        return linear_values(minimum, maximum, n)
    if normalised_scale == "log":
        return log_values(minimum, maximum, n)
    raise ValueError(f"scale must be 'linear' or 'log', got {scale!r}")


def parameter_values_from_spec(spec: str) -> tuple[str, tuple[float, ...]]:
    """Parse ``name=v1,v2`` or ``name:scale:min:max:n`` grid syntax."""

    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("parameter specification must be a non-empty string")
    text = spec.strip()
    if "=" in text:
        if text.count("=") != 1:
            raise ValueError(f"invalid parameter specification {spec!r}; expected name=v1,v2,v3")
        raw_name, raw_values = text.split("=", 1)
        name = raw_name.strip()
        if not name:
            raise ValueError(f"invalid parameter specification {spec!r}: name is empty")
        return name, explicit_values(raw_values)

    parts = [part.strip() for part in text.split(":")]
    if len(parts) != 5:
        raise ValueError(
            f"invalid parameter specification {spec!r}; expected "
            "name=v1,v2,v3 or name:linear:min:max:n"
        )
    name, scale, raw_minimum, raw_maximum, raw_n = parts
    if not name:
        raise ValueError(f"invalid parameter specification {spec!r}: name is empty")
    try:
        n = int(raw_n)
    except ValueError as exc:
        raise ValueError(f"point count in {spec!r} must be an integer") from exc
    minimum = _finite_float(raw_minimum, f"minimum in {spec!r}")
    maximum = _finite_float(raw_maximum, f"maximum in {spec!r}")
    return name, parameter_values(minimum, maximum, n, scale=scale)


def allowed_parameter_names(
    like: HyperLikelihood, base_params: Mapping[str, float]
) -> tuple[str, ...]:
    """Return parameter names that may be varied for this likelihood/config."""

    names = set(base_params)
    names.update(like.model.parameter_names)
    if like.rate_mode == "explicit":
        names.add(like.rate_parameter)
    return tuple(sorted(names))


def validate_parameter_names(
    like: HyperLikelihood,
    base_params: Mapping[str, float],
    names: str | Iterable[str],
) -> None:
    """Validate varied names and reject duplicates with actionable messages."""

    requested = [names] if isinstance(names, str) else list(names)
    if not requested:
        raise ValueError("at least one parameter name is required")
    seen: set[str] = set()
    for name in requested:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"parameter names must be non-empty strings, got {name!r}")
        if name in seen:
            raise ValueError(f"parameter {name!r} is varied more than once")
        seen.add(name)
    allowed = allowed_parameter_names(like, base_params)
    unknown = sorted(seen.difference(allowed))
    if unknown:
        expected = ", ".join(allowed) if allowed else "<none>"
        joined = ", ".join(repr(name) for name in unknown)
        raise ValueError(f"unknown parameter name(s): {joined}; expected one of: {expected}")


def _normalise_dimensions(
    dimensions: Mapping[str, Iterable[float]],
) -> dict[str, tuple[float, ...]]:
    if not isinstance(dimensions, Mapping) or not dimensions:
        raise ValueError("grid dimensions must be a non-empty mapping")
    normalised: dict[str, tuple[float, ...]] = {}
    for name, values in dimensions.items():
        if isinstance(values, (str, bytes)):
            raise ValueError(
                f"grid values for {name!r} must be numeric; use explicit_values to parse text"
            )
        normalised[name] = explicit_values(values)
    return normalised


def grid_size(dimensions: Mapping[str, Sequence[Any]]) -> int:
    """Return the Cartesian point count for non-empty grid dimensions."""

    if not isinstance(dimensions, Mapping) or not dimensions:
        raise ValueError("grid dimensions must be a non-empty mapping")
    sizes: list[int] = []
    for name, values in dimensions.items():
        if isinstance(values, (str, bytes)):
            raise ValueError(f"grid values for {name!r} must be a sequence, not text")
        try:
            size = len(values)
        except TypeError as exc:
            raise ValueError(f"grid values for {name!r} must be a sized sequence") from exc
        if size == 0:
            raise ValueError(f"grid parameter {name!r} has no values")
        sizes.append(size)
    return math.prod(sizes)


def ensure_grid_size(
    dimensions: Mapping[str, Sequence[Any]],
    *,
    max_points: int = DEFAULT_MAX_GRID_POINTS,
    force: bool = False,
) -> int:
    """Enforce the default grid safety limit and return its point count."""

    if not isinstance(force, bool):
        raise ValueError("force must be a boolean")
    limit = _positive_int(max_points, "maximum grid point count")
    count = grid_size(dimensions)
    if count > limit and not force:
        raise ValueError(
            f"grid has {count} points, exceeding the safety limit of {limit}; "
            "pass force=True (CLI: --force) to continue"
        )
    return count


def evaluate_grid(
    like: HyperLikelihood,
    base_params: Mapping[str, float],
    dimensions: Mapping[str, Iterable[float]],
    *,
    max_points: int = DEFAULT_MAX_GRID_POINTS,
    force: bool = False,
) -> list[EvaluationResult]:
    """Evaluate the Cartesian product of named parameter dimensions."""

    base = _normalise_params(base_params)
    axes = _normalise_dimensions(dimensions)
    validate_parameter_names(like, base, axes)
    ensure_grid_size(axes, max_points=max_points, force=force)

    names = tuple(axes)
    results: list[EvaluationResult] = []
    for values in product(*(axes[name] for name in names)):
        params = dict(base)
        params.update(zip(names, values))
        results.append(evaluate_point(like, params))
    return results


def _csv_fieldnames(results: Sequence[EvaluationResult]) -> list[str]:
    parameter_names = sorted({name for result in results for name in result.params})
    return [
        *(f"param_{name}" for name in parameter_names),
        "log_likelihood",
        "selection_log_beta",
        "selection_beta",
        "verdict",
        "n_warnings",
        "warnings",
        "selection_ess",
        "selection_relerr",
        "worst_event_ess_fraction",
    ]


def write_csv(
    destination: str | PathLike[str] | TextIO,
    results: Iterable[EvaluationResult],
) -> None:
    """Write evaluation rows with deterministic columns using stdlib ``csv``."""

    materialised = list(results)
    if not materialised:
        raise ValueError("cannot write CSV without evaluation results")
    fieldnames = _csv_fieldnames(materialised)

    def write(file: TextIO) -> None:
        writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for result in materialised:
            writer.writerow(result.to_row())

    if isinstance(destination, (str, PathLike)):
        with Path(destination).open("w", encoding="utf-8", newline="") as file:
            write(file)
    else:
        write(destination)
