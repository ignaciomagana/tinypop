from pathlib import Path

import numpy as np
import pytest

from tinypop.config import parse_config
from tinypop.examples import simulate_example
from tinypop.io import (
    likelihood_from_config,
    load_dataset,
    load_eventset,
    load_injections,
    model_from_config,
    resolve_data_format,
    write_npz,
)


def test_model_from_config_simple_and_mixture():
    for t, extra in [
        ("uniform", {"minimum": "lo", "maximum": "hi"}),
        ("powerlaw", {"alpha": "a", "minimum": "lo", "maximum": "hi"}),
        ("gaussian", {"mu": "m", "sigma": "s"}),
        ("truncated_gaussian", {"mu": "m", "sigma": "s", "minimum": "lo", "maximum": "hi"}),
        ("redshift_powerlaw", {"column": "x", "kappa": "k", "zmax": "zmax"}),
    ]:
        assert model_from_config(
            {"model": {"factors": [dict({"type": t, "column": "x"}, **extra)]}}
        ).required_columns
    mix = {
        "model": {
            "factors": [
                {
                    "type": "mixture",
                    "weights": ["w1", "w2"],
                    "components": [
                        {"type": "gaussian", "column": "x", "mu": "m1", "sigma": "s"},
                        {"type": "gaussian", "column": "x", "mu": "m2", "sigma": "s"},
                    ],
                }
            ]
        }
    }
    assert model_from_config(mix).name == "mixture"
    with pytest.raises(ValueError):
        model_from_config({"model": {"factors": [{"type": "nope"}]}})


def test_likelihood_from_config(tmp_path):
    h = tmp_path / "ex.h5"
    simulate_example(h)
    cfg = {
        "data": {"file": str(h)},
        "model": {
            "factors": [{"type": "uniform", "column": "m1", "minimum": "lo", "maximum": "hi"}]
        },
        "params": {"lo": 5, "hi": 80},
    }
    assert likelihood_from_config(cfg).log_likelihood(cfg["params"]) < 1e9


def _uniform_config(path: Path, format_name: str) -> dict:
    return {
        "data": {"file": str(path), "format": format_name},
        "model": {
            "factors": [
                {
                    "type": "uniform",
                    "column": "m1",
                    "minimum": "lo",
                    "maximum": "hi",
                }
            ]
        },
        "params": {"lo": 5.0, "hi": 80.0},
    }


def test_hdf5_and_npz_loaders_and_config_likelihoods_match(tmp_path: Path):
    hdf5_path = tmp_path / "example.hdf5"
    npz_path = tmp_path / "example.npz"
    events, injections = simulate_example(hdf5_path, seed=17)
    write_npz(npz_path, events, injections)

    hdf5_events, hdf5_injections = load_dataset(hdf5_path)
    npz_events = load_eventset(npz_path, "npz")
    npz_injections = load_injections(npz_path, "npz")
    assert hdf5_events.names == npz_events.names
    assert hdf5_injections.n_generated == npz_injections.n_generated
    np.testing.assert_allclose(
        hdf5_events.events[0].samples["m1"],
        npz_events.events[0].samples["m1"],
    )

    values = []
    for path, format_name in [
        (hdf5_path, "hdf5"),
        (npz_path, "npz"),
        (hdf5_path, "auto"),
        (npz_path, "auto"),
    ]:
        config = parse_config(_uniform_config(path, format_name))
        values.append(likelihood_from_config(config).log_likelihood(config.params))
    np.testing.assert_allclose(values, values[0], rtol=0.0, atol=0.0)


def test_auto_format_unknown_extension_fails_clearly(tmp_path: Path):
    path = tmp_path / "dataset.unknown"
    with pytest.raises(ValueError, match=r"cannot infer data format.*set data\.format explicitly"):
        load_dataset(path, "auto")


def test_unsupported_explicit_format_fails_clearly(tmp_path: Path):
    path = tmp_path / "dataset.h5"
    with pytest.raises(ValueError, match=r"unsupported data format 'fits'"):
        load_eventset(path, "fits")


def test_resolve_data_format_is_case_insensitive_for_extensions():
    assert resolve_data_format("dataset.H5") == "hdf5"
    assert resolve_data_format("dataset.HDF5") == "hdf5"
    assert resolve_data_format("dataset.NPZ") == "npz"
    assert resolve_data_format("dataset.anything", "npz") == "npz"


def test_model_config_reports_nonstring_parameter_path():
    config = {
        "model": {
            "factors": [
                {
                    "type": "powerlaw",
                    "column": "x",
                    "alpha": 2.0,
                    "minimum": "lo",
                    "maximum": "hi",
                }
            ]
        }
    }
    with pytest.raises(ValueError, match=r"model\.factors\[0\]\.alpha.*string"):
        model_from_config(config)
