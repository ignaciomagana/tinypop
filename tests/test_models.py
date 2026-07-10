import numpy as np
import pytest
from tinypop.models import (
    Gaussian,
    MixtureModel,
    PopulationModel,
    PowerLaw,
    ProductModel,
    TruncatedGaussian,
    Uniform,
)


def integ(model, params, col="x", lo=0, hi=1):
    x = np.linspace(lo, hi, 40000)
    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is None:
        trapezoid = np.trapz
    return trapezoid(np.exp(model.log_prob({col: x}, params)), x)


def test_normalized_models():
    assert abs(integ(Uniform("x", "lo", "hi"), {"lo": 0, "hi": 1}) - 1) < 1e-3
    assert (
        abs(integ(PowerLaw("x", "a", "lo", "hi"), {"a": 2, "lo": 1, "hi": 10}, lo=1, hi=10) - 1)
        < 1e-3
    )
    assert (
        abs(
            integ(PowerLaw("x", "a", "lo", "hi"), {"a": 1 + 1e-10, "lo": 1, "hi": 10}, lo=1, hi=10)
            - 1
        )
        < 1e-3
    )
    assert (
        abs(
            integ(
                TruncatedGaussian("x", "m", "s", "lo", "hi"), {"m": 0.5, "s": 0.2, "lo": 0, "hi": 1}
            )
            - 1
        )
        < 1e-3
    )


def test_gaussian_product_mixture_invalids():
    th = {"x": np.array([0.2, 0.5])}
    p = {"lo": 0, "hi": 1, "m": 0, "s": 1}
    assert np.isfinite(Gaussian("x", "m", "s").log_prob({"x": np.array([0.0])}, p)).all()
    u = Uniform("x", "lo", "hi")
    g = Gaussian("x", "m", "s")
    prod = ProductModel([u * g, u])
    assert len(prod.models) == 3
    assert np.allclose((u * g).log_prob(th, p), u.log_prob(th, p) + g.log_prob(th, p))
    mix = MixtureModel([Gaussian("x", "m1", "s"), Gaussian("x", "m2", "s")], ["w1", "w2"])
    assert np.isfinite(mix.log_prob(th, {"m1": 0, "m2": 1, "s": 1, "w1": 1, "w2": 2})).all()
    assert np.isneginf(mix.log_prob(th, {"m1": 0, "m2": 1, "s": 1, "w1": 1, "w2": 0})).all()
    with pytest.raises(ValueError):
        MixtureModel([g], ["w1", "w2"])
    assert np.isneginf(Uniform("x", "lo", "hi").log_prob(th, {"lo": 2, "hi": 1})).all()
    with pytest.raises(ValueError):
        PopulationModel(lambda theta, params: np.array([np.nan]), ["x"]).log_prob(
            {"x": np.array([1.0])}, {}
        )
