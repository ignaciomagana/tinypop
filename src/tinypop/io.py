from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Mapping, cast

import h5py
import numpy as np
import yaml

from .config import TinyPopConfig, load_tinypop_config, parse_config
from .data import EventSet, InjectionSet
from .likelihood import HyperLikelihood
from .models import (
    Gaussian,
    MixtureModel,
    PopulationModel,
    PowerLaw,
    ProductModel,
    RedshiftPowerLaw,
    TruncatedGaussian,
    Uniform,
)


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a validated config while preserving the historical dict API."""

    return load_tinypop_config(path).to_dict()


def save_yaml(obj: Mapping[str, Any], path: str | Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(obj, f, sort_keys=False)


def load_hdf5_eventset(path: str | Path) -> EventSet:
    return EventSet.from_hdf5(str(path))


def load_hdf5_injections(path: str | Path) -> InjectionSet:
    return InjectionSet.from_hdf5(str(path))


def load_npz_eventset(path: str | Path) -> EventSet:
    return EventSet.from_npz(str(path))


def load_npz_injections(path: str | Path) -> InjectionSet:
    return InjectionSet.from_npz(str(path))


ResolvedDataFormat = Literal["hdf5", "npz"]


def resolve_data_format(path: str | Path, format: str = "auto") -> ResolvedDataFormat:
    """Resolve an explicit or filename-derived dataset format."""

    if format == "hdf5":
        return "hdf5"
    if format == "npz":
        return "npz"
    if format != "auto":
        raise ValueError(f"unsupported data format {format!r}; expected 'auto', 'hdf5', or 'npz'")
    suffix = Path(path).suffix.lower()
    if suffix in {".h5", ".hdf5"}:
        return "hdf5"
    if suffix == ".npz":
        return "npz"
    extension = suffix or "<none>"
    raise ValueError(
        f"cannot infer data format from extension {extension!r} for {str(path)!r}; "
        "set data.format explicitly to 'hdf5' or 'npz'"
    )


def load_eventset(path: str | Path, format: str = "auto") -> EventSet:
    resolved = resolve_data_format(path, format)
    if resolved == "hdf5":
        return load_hdf5_eventset(path)
    return load_npz_eventset(path)


def load_injections(path: str | Path, format: str = "auto") -> InjectionSet:
    resolved = resolve_data_format(path, format)
    if resolved == "hdf5":
        return load_hdf5_injections(path)
    return load_npz_injections(path)


def load_dataset(path: str | Path, format: str = "auto") -> tuple[EventSet, InjectionSet]:
    resolved = resolve_data_format(path, format)
    return load_eventset(path, resolved), load_injections(path, resolved)


def write_hdf5(path: str | Path, events: EventSet, injections: InjectionSet) -> None:
    with h5py.File(path, "w") as f:
        eg = f.create_group("events")
        for e in events.events:
            g = eg.create_group(e.name)
            for c in e.columns:
                g.create_dataset(c, data=e.samples[c])
            g.create_dataset("log_ref_prior", data=e.log_ref_prior)
        ig = f.create_group("injections")
        ig.attrs["n_generated"] = injections.n_generated
        for c in injections.columns:
            ig.create_dataset(c, data=injections.samples[c])
        ig.create_dataset("log_draw_pdf", data=injections.log_draw_pdf)


def write_npz(path: str | Path, events: EventSet, injections: InjectionSet) -> None:
    d: dict[str, Any] = {}
    for e in events.events:
        for c in e.columns:
            d[f"event__{e.name}__{c}"] = e.samples[c]
        d[f"event__{e.name}__log_ref_prior"] = e.log_ref_prior
    for c in injections.columns:
        d[f"inj__{c}"] = injections.samples[c]
    d["inj__log_draw_pdf"] = injections.log_draw_pdf
    d["inj__n_generated"] = np.array(injections.n_generated)
    np.savez(path, **d)


def _string(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path} must be a non-empty string")
    return value


def _need(factor: Mapping[str, Any], path: str, *keys: str) -> list[str]:
    missing = [key for key in keys if key not in factor]
    if missing:
        raise ValueError(f"{path}.{missing[0]} is required")
    return [_string(factor[key], f"{path}.{key}") for key in keys]


def _optional_string(
    factor: Mapping[str, Any],
    path: str,
    key: str,
    default: str,
) -> str:
    return _string(factor.get(key, default), f"{path}.{key}")


def _factor(factor: Mapping[str, Any], path: str) -> PopulationModel:
    if "type" not in factor:
        raise ValueError(f"{path}.type is required")
    factor_type = _string(factor["type"], f"{path}.type").lower()
    if factor_type == "uniform":
        return Uniform(*_need(factor, path, "column", "minimum", "maximum"))
    if factor_type == "powerlaw":
        return PowerLaw(*_need(factor, path, "column", "alpha", "minimum", "maximum"))
    if factor_type == "gaussian":
        return Gaussian(*_need(factor, path, "column", "mu", "sigma"))
    if factor_type == "truncated_gaussian":
        return TruncatedGaussian(
            *_need(
                factor,
                path,
                "column",
                "mu",
                "sigma",
                "minimum",
                "maximum",
            )
        )
    if factor_type == "redshift_powerlaw":
        return RedshiftPowerLaw(
            _optional_string(factor, path, "column", "z"),
            _optional_string(factor, path, "kappa", "kappa"),
            _optional_string(factor, path, "zmax", "zmax"),
        )
    if factor_type == "mixture":
        components = factor.get("components")
        weights = factor.get("weights")
        if not isinstance(components, list) or not isinstance(weights, list):
            raise ValueError(f"{path}.components and {path}.weights must be lists")
        if not components:
            raise ValueError(f"{path}.components must be a non-empty list")
        if len(components) != len(weights):
            raise ValueError(f"{path} requires one weight for each component")
        weight_names = [
            _string(weight, f"{path}.weights[{index}]") for index, weight in enumerate(weights)
        ]
        models = []
        for index, component in enumerate(components):
            component_path = f"{path}.components[{index}]"
            if not isinstance(component, Mapping):
                raise ValueError(f"{component_path} must be a mapping")
            models.append(_factor(cast(Mapping[str, Any], component), component_path))
        return MixtureModel(models, weight_names)
    raise ValueError(f"{path}.type has unsupported value {factor_type!r}")


def model_from_config(config: Mapping[str, Any] | TinyPopConfig) -> PopulationModel:
    model_config: Any
    if isinstance(config, TinyPopConfig):
        model_config = config.model
    else:
        model_config = config.get("model", {})
    if not isinstance(model_config, Mapping):
        raise ValueError("model must be a mapping")
    factors = model_config.get("factors", [])
    if not isinstance(factors, list) or not factors:
        raise ValueError("model.factors must be a non-empty list")
    models = []
    for index, factor in enumerate(factors):
        path = f"model.factors[{index}]"
        if not isinstance(factor, Mapping):
            raise ValueError(f"{path} must be a mapping")
        models.append(_factor(cast(Mapping[str, Any], factor), path))
    return models[0] if len(models) == 1 else ProductModel(models)


def likelihood_from_config(config: Mapping[str, Any] | TinyPopConfig) -> HyperLikelihood:
    validated = config if isinstance(config, TinyPopConfig) else parse_config(config)
    events, injections = load_dataset(validated.data.file, validated.data.format)
    like_cfg = validated.likelihood
    return HyperLikelihood(
        events,
        injections,
        model_from_config(validated),
        like_cfg.rate_mode,
        like_cfg.observing_time,
        like_cfg.rate_parameter,
    )
