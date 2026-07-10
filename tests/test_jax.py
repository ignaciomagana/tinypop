import importlib
import os
import subprocess
import sys

import numpy as np
import pytest

from tinypop.data import Event, EventSet, InjectionSet
from tinypop.jax import JAXHyperLikelihood, available, log_prob
from tinypop.likelihood import HyperLikelihood
from tinypop.models import (
    Gaussian,
    MixtureModel,
    PopulationModel,
    PowerLaw,
    RedshiftPowerLaw,
    TruncatedGaussian,
    Uniform,
)


@pytest.fixture(scope="module")
def jax_modules():
    try:
        jax = importlib.import_module("jax")
        jnp = importlib.import_module("jax.numpy")
    except ImportError as error:
        pytest.skip(f"JAX is not importable: {error}")
    assert available()
    return jax, jnp


def test_normal_package_import_does_not_import_jax():
    environment = dict(os.environ)
    source = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
    environment["PYTHONPATH"] = os.pathsep.join(
        part for part in (source, environment.get("PYTHONPATH", "")) if part
    )
    code = (
        "import sys; import tinypop; "
        "assert not any(name == 'jax' or name.startswith('jax.') for name in sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], env=environment, check=True)


def test_missing_jax_has_friendly_error(monkeypatch):
    backend = importlib.import_module("tinypop.jax")
    real_import = backend.importlib.import_module

    def import_without_jax(name):
        if name == "jax" or name.startswith("jax."):
            raise ModuleNotFoundError("No module named 'jax'", name="jax")
        return real_import(name)

    monkeypatch.setattr(backend.importlib, "import_module", import_without_jax)
    assert not backend.available()
    with pytest.raises(ImportError, match="optional 'jax' dependency"):
        backend.log_prob(
            Gaussian("x", "mu", "sigma"),
            {"x": np.array([0.0])},
            {"mu": 0.0, "sigma": 1.0},
        )


@pytest.mark.parametrize(
    ("model", "theta", "params"),
    [
        (
            Uniform("x", "lo", "hi"),
            {"x": np.array([-0.2, 0.0, 0.4, 1.0, 1.2])},
            {"lo": 0.0, "hi": 1.0},
        ),
        (
            PowerLaw("x", "alpha", "lo", "hi"),
            {"x": np.array([0.5, 1.0, 2.0, 4.0, 5.0])},
            {"alpha": 2.0, "lo": 1.0, "hi": 4.0},
        ),
        (
            PowerLaw("x", "alpha", "lo", "hi"),
            {"x": np.array([1.0, 2.0, 4.0])},
            {"alpha": 1.0, "lo": 1.0, "hi": 4.0},
        ),
        (
            Gaussian("x", "mu", "sigma"),
            {"x": np.array([-1.0, 0.0, 0.7])},
            {"mu": 0.2, "sigma": 0.8},
        ),
        (
            TruncatedGaussian("x", "mu", "sigma", "lo", "hi"),
            {"x": np.array([-0.1, 0.0, 0.5, 1.0, 1.1])},
            {"mu": 0.4, "sigma": 0.3, "lo": 0.0, "hi": 1.0},
        ),
        (
            RedshiftPowerLaw(),
            {"z": np.array([-0.1, 0.0, 0.5, 1.0, 1.1])},
            {"kappa": -1.0, "zmax": 1.0},
        ),
    ],
)
def test_builtin_model_parity(jax_modules, model, theta, params):
    result = np.asarray(log_prob(model, theta, params))
    expected = model.log_prob(theta, params)
    np.testing.assert_allclose(result, expected, rtol=3e-6, atol=3e-6)


def test_product_mixture_jit_and_gradient(jax_modules):
    jax, jnp = jax_modules
    theta = {"x": jnp.array([0.1, 0.4, 0.8])}
    component_a = Gaussian("x", "mu_a", "sigma")
    component_b = Gaussian("x", "mu_b", "sigma")
    mixture = MixtureModel([component_a, component_b], ["weight_a", "weight_b"])
    model = Uniform("x", "lo", "hi") * mixture
    params = {
        "lo": 0.0,
        "hi": 1.0,
        "mu_a": 0.2,
        "mu_b": 0.7,
        "sigma": 0.3,
        "weight_a": 1.0,
        "weight_b": 2.0,
    }

    expected = model.log_prob({"x": np.asarray(theta["x"])}, params)
    compiled = jax.jit(lambda values: log_prob(model, theta, values))
    np.testing.assert_allclose(np.asarray(compiled(params)), expected, rtol=3e-6, atol=3e-6)

    def total_log_prob(mu_a):
        values = dict(params)
        values["mu_a"] = mu_a
        return jnp.sum(log_prob(model, theta, values))

    gradient = jax.grad(total_log_prob)(jnp.asarray(params["mu_a"]))
    assert jnp.isfinite(gradient)


def _likelihood_inputs():
    events = EventSet(
        [
            Event(
                "event-a",
                {"x": np.array([0.05, 0.2, 0.45, 0.7])},
                np.array([-0.1, 0.0, 0.1, -0.05]),
            ),
            Event(
                "event-b",
                {"x": np.array([0.3, 0.55, 0.75])},
                np.array([0.0, -0.1, 0.05]),
            ),
        ]
    )
    injections = InjectionSet(
        {"x": np.linspace(-0.2, 1.2, 17)},
        np.linspace(-0.2, 0.2, 17),
        40,
    )
    model = MixtureModel(
        [Gaussian("x", "mu_a", "sigma_a"), Gaussian("x", "mu_b", "sigma_b")],
        ["weight_a", "weight_b"],
    )
    params = {
        "mu_a": 0.2,
        "sigma_a": 0.25,
        "mu_b": 0.75,
        "sigma_b": 0.35,
        "weight_a": 1.0,
        "weight_b": 1.7,
    }
    return events, injections, model, params


@pytest.mark.parametrize("rate_mode", ["marginalized", "explicit"])
def test_hyperlikelihood_parity_from_likelihood_and_jit(jax_modules, rate_mode):
    jax, _ = jax_modules
    events, injections, model, params = _likelihood_inputs()
    if rate_mode == "explicit":
        params = dict(params, rate=2.3)
    numpy_likelihood = HyperLikelihood(
        events,
        injections,
        model,
        rate_mode=rate_mode,
        observing_time=1.7,
    )
    jax_likelihood = JAXHyperLikelihood.from_likelihood(numpy_likelihood)

    expected_terms = numpy_likelihood.event_log_terms(params)
    result_terms = jax_likelihood.event_log_terms(params)
    assert result_terms.keys() == expected_terms.keys()
    for name, expected in expected_terms.items():
        assert float(result_terms[name]) == pytest.approx(expected, rel=3e-6, abs=3e-6)
    assert float(jax_likelihood.selection_log_beta(params)) == pytest.approx(
        numpy_likelihood.selection_log_beta(params), rel=3e-6, abs=3e-6
    )
    assert float(jax_likelihood.selection_beta(params)) == pytest.approx(
        numpy_likelihood.selection_beta(params), rel=3e-6, abs=3e-6
    )

    compiled = jax.jit(jax_likelihood.log_likelihood)
    assert float(compiled(params)) == pytest.approx(
        numpy_likelihood.log_likelihood(params), rel=5e-6, abs=5e-6
    )


def test_hyperlikelihood_gradient_matches_finite_difference(jax_modules):
    jax, jnp = jax_modules
    events, injections, model, params = _likelihood_inputs()
    numpy_likelihood = HyperLikelihood(events, injections, model)
    jax_likelihood = JAXHyperLikelihood(events, injections, model)

    def objective(mu_a):
        values = dict(params)
        values["mu_a"] = mu_a
        return jax_likelihood.log_likelihood(values)

    gradient = float(jax.jit(jax.grad(objective))(jnp.asarray(params["mu_a"])))
    step = 1e-4
    upper = numpy_likelihood.log_likelihood(dict(params, mu_a=params["mu_a"] + step))
    lower = numpy_likelihood.log_likelihood(dict(params, mu_a=params["mu_a"] - step))
    finite_difference = (upper - lower) / (2 * step)
    assert np.isfinite(gradient)
    assert gradient == pytest.approx(finite_difference, rel=3e-3, abs=3e-3)


def test_invalid_parameters_and_custom_model(jax_modules):
    invalid = log_prob(
        Uniform("x", "lo", "hi"),
        {"x": np.array([0.2, 0.5])},
        {"lo": 1.0, "hi": 0.0},
    )
    assert np.isneginf(np.asarray(invalid)).all()

    custom = PopulationModel(lambda theta, params: np.zeros(2), ["x"])
    with pytest.raises(TypeError, match="custom NumPy model"):
        log_prob(custom, {"x": np.array([0.2, 0.5])}, {})
