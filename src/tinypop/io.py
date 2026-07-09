from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import h5py
import numpy as np
import yaml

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
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("config must be a YAML mapping")
    return cfg


def save_yaml(obj: Mapping[str, Any], path: str | Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(obj, f, sort_keys=False)


def load_hdf5_eventset(path: str | Path) -> EventSet:
    return EventSet.from_hdf5(str(path))


def load_hdf5_injections(path: str | Path) -> InjectionSet:
    return InjectionSet.from_hdf5(str(path))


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


def _need(f: Mapping[str, Any], *keys: str) -> list[Any]:
    missing = [k for k in keys if k not in f]
    if missing:
        raise ValueError(
            f"model factor {f.get('type', '<unknown>')} missing required keys: {', '.join(missing)}"
        )
    return [f[k] for k in keys]


def _factor(f: Mapping[str, Any]) -> PopulationModel:
    if "type" not in f:
        raise ValueError("model factor missing required key: type")
    t = str(f["type"]).lower()
    if t == "uniform":
        return Uniform(*_need(f, "column", "minimum", "maximum"))
    if t == "powerlaw":
        return PowerLaw(*_need(f, "column", "alpha", "minimum", "maximum"))
    if t == "gaussian":
        return Gaussian(*_need(f, "column", "mu", "sigma"))
    if t == "truncated_gaussian":
        return TruncatedGaussian(*_need(f, "column", "mu", "sigma", "minimum", "maximum"))
    if t == "redshift_powerlaw":
        return RedshiftPowerLaw(
            f.get("column", "z"), f.get("kappa", "kappa"), f.get("zmax", "zmax")
        )
    if t == "mixture":
        comps = f.get("components")
        weights = f.get("weights")
        if not isinstance(comps, list) or not isinstance(weights, list):
            raise ValueError("mixture requires list keys 'components' and 'weights'")
        return MixtureModel([_factor(c) for c in comps], weights)
    raise ValueError(f"unknown model factor type {t!r}")


def model_from_config(config: Mapping[str, Any]) -> PopulationModel:
    factors = config.get("model", {}).get("factors", [])
    if not isinstance(factors, list) or not factors:
        raise ValueError("config model requires a non-empty factors list")
    models = [_factor(f) for f in factors]
    return models[0] if len(models) == 1 else ProductModel(models)


def likelihood_from_config(config: Mapping[str, Any]) -> HyperLikelihood:
    data = config.get("data", {})
    if "file" not in data:
        raise ValueError("config data.file is required")
    events = load_hdf5_eventset(data["file"])
    injections = load_hdf5_injections(data["file"])
    like_cfg = config.get("likelihood", {})
    return HyperLikelihood(
        events,
        injections,
        model_from_config(config),
        like_cfg.get("rate_mode", "marginalized"),
        like_cfg.get("observing_time", 1.0),
        like_cfg.get("rate_parameter", "rate"),
    )
