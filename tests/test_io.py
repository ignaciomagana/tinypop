import pytest
from tinypop.examples import simulate_example
from tinypop.io import likelihood_from_config, model_from_config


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
