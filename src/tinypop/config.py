from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field
from numbers import Real
from os import PathLike
from pathlib import Path
from typing import Any, Literal, Mapping, cast

import yaml

DataFormat = Literal["auto", "hdf5", "npz"]
RateMode = Literal["marginalized", "explicit"]


@dataclass(frozen=True)
class DataConfig:
    file: str
    format: DataFormat = "auto"


@dataclass(frozen=True)
class LikelihoodConfig:
    rate_mode: RateMode = "marginalized"
    observing_time: float = 1.0
    rate_parameter: str = "rate"


@dataclass(frozen=True)
class TinyPopConfig:
    data: DataConfig
    model: Mapping[str, Any]
    likelihood: LikelihoodConfig = field(default_factory=LikelihoodConfig)
    params: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    extras: Mapping[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Return the validated config using the legacy plain-dict shape."""

        plain: dict[str, Any] = {
            "data": {"file": self.data.file, "format": self.data.format},
            "model": deepcopy(dict(self.model)),
            "likelihood": {
                "rate_mode": self.likelihood.rate_mode,
                "observing_time": self.likelihood.observing_time,
                "rate_parameter": self.likelihood.rate_parameter,
            },
            "params": dict(self.params),
            "metadata": deepcopy(self.metadata),
        }
        for key in sorted(self.extras):
            plain[key] = deepcopy(self.extras[key])
        return plain


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be a mapping")
    bad_keys = [key for key in value if not isinstance(key, str)]
    if bad_keys:
        raise ValueError(f"{path} keys must be strings")
    return cast(Mapping[str, Any], value)


def _reject_unknown(mapping: Mapping[str, Any], allowed: set[str], path: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        key = unknown[0]
        raise ValueError(f"{path}.{key} is not supported")


def _nonempty_string(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path} must be a non-empty string")
    return value


def _numeric(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{path} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{path} must be finite")
    return number


def _data_config(raw: Any) -> DataConfig:
    data = _mapping(raw, "data")
    _reject_unknown(data, {"file", "format"}, "data")
    if "file" not in data:
        raise ValueError("data.file is required")
    file_value = data["file"]
    if isinstance(file_value, PathLike):
        file_value = str(file_value)
    file_name = _nonempty_string(file_value, "data.file")
    format_value = data.get("format", "auto")
    if format_value not in {"auto", "hdf5", "npz"}:
        raise ValueError("data.format must be one of 'auto', 'hdf5', or 'npz'")
    return DataConfig(file=file_name, format=cast(DataFormat, format_value))


def _model_config(raw: Any) -> dict[str, Any]:
    model = _mapping(raw, "model")
    factors = model.get("factors")
    if not isinstance(factors, list) or not factors:
        raise ValueError("model.factors must be a non-empty list")
    for index, factor in enumerate(factors):
        _mapping(factor, f"model.factors[{index}]")
    return deepcopy(dict(model))


def _likelihood_config(raw: Any) -> LikelihoodConfig:
    likelihood = _mapping(raw, "likelihood")
    _reject_unknown(
        likelihood,
        {"rate_mode", "observing_time", "rate_parameter"},
        "likelihood",
    )
    rate_mode = likelihood.get("rate_mode", "marginalized")
    if rate_mode not in {"marginalized", "explicit"}:
        raise ValueError("likelihood.rate_mode must be 'marginalized' or 'explicit'")
    observing_time = _numeric(likelihood.get("observing_time", 1.0), "likelihood.observing_time")
    if observing_time <= 0:
        raise ValueError("likelihood.observing_time must be positive")
    rate_parameter = _nonempty_string(
        likelihood.get("rate_parameter", "rate"), "likelihood.rate_parameter"
    )
    return LikelihoodConfig(
        rate_mode=cast(RateMode, rate_mode),
        observing_time=observing_time,
        rate_parameter=rate_parameter,
    )


def _params_config(raw: Any) -> dict[str, float]:
    params = _mapping(raw, "params")
    return {name: _numeric(value, f"params.{name}") for name, value in params.items()}


def _metadata_config(raw: Any) -> dict[str, Any]:
    return deepcopy(dict(_mapping(raw, "metadata")))


def parse_config(raw: Mapping[str, Any]) -> TinyPopConfig:
    """Validate a plain config mapping and return its small typed representation."""

    config = _mapping(raw, "config")
    known = {"data", "model", "likelihood", "params", "metadata"}
    extras = {key: deepcopy(value) for key, value in config.items() if key not in known}
    return TinyPopConfig(
        data=_data_config(config.get("data", {})),
        model=_model_config(config.get("model", {})),
        likelihood=_likelihood_config(config.get("likelihood", {})),
        params=_params_config(config.get("params", {})),
        metadata=_metadata_config(config.get("metadata", {})),
        extras=extras,
    )


def load_tinypop_config(path: str | Path) -> TinyPopConfig:
    """Load and validate a YAML config without changing relative data paths."""

    with open(path, encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, Mapping):
        raise ValueError("config must be a YAML mapping")
    return parse_config(raw)


def to_plain_dict(config: TinyPopConfig) -> dict[str, Any]:
    """Compatibility helper for callers that prefer the legacy mapping API."""

    return config.to_dict()
