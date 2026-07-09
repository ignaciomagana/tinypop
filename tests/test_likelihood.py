import numpy as np
import pytest
from scipy.special import logsumexp
from tinypop.data import Event, EventSet, InjectionSet
from tinypop.likelihood import HyperLikelihood
from tinypop.models import Uniform


def basic():
    e = Event("e", {"x": np.array([0.2, 0.4, 0.6])}, np.zeros(3))
    return (
        EventSet([e]),
        InjectionSet({"x": np.array([0.2, 0.4, 0.6, 0.8])}, np.zeros(4), 8),
        Uniform("x", "lo", "hi"),
    )


def test_terms_and_formulas():
    ev, inj, model = basic()
    params = {"lo": 0, "hi": 1}
    like = HyperLikelihood(ev, inj, model)
    lw = model.log_prob(ev.events[0].theta(["x"]), params) - ev.events[0].log_ref_prior
    assert like.event_log_terms(params)["e"] == pytest.approx(logsumexp(lw) - np.log(3))
    ilw = model.log_prob(inj.theta(["x"]), params) - inj.log_draw_pdf
    assert like.selection_beta(params) == pytest.approx(np.exp(logsumexp(ilw) - np.log(8)))
    assert like.log_likelihood(params) == pytest.approx(
        sum(like.event_log_terms(params).values()) - ev.n_events * like.selection_log_beta(params)
    )
    ex = HyperLikelihood(ev, inj, model, "explicit", 2.0)
    pp = dict(params, rate=3)
    assert ex.log_likelihood(pp) == pytest.approx(
        np.log(3) + sum(ex.event_log_terms(pp).values()) - 3 * 2 * ex.selection_beta(pp)
    )


def test_invalids_and_invariance():
    ev, inj, model = basic()
    params = {"lo": 0, "hi": 1}
    assert HyperLikelihood(ev, inj, model).log_likelihood({"lo": 2, "hi": 3}) == -np.inf
    all_bad = EventSet([Event("e", {"x": [2, 3]}, [0, 0])])
    assert HyperLikelihood(all_bad, inj, model).log_likelihood(params) == -np.inf
    with pytest.raises(KeyError):
        HyperLikelihood(ev, inj, model, "explicit").log_likelihood(params)
    assert (
        HyperLikelihood(ev, inj, model, "explicit").log_likelihood(dict(params, rate=0)) == -np.inf
    )
    assert HyperLikelihood(EventSet(list(reversed(ev.events))), inj, model).log_likelihood(
        params
    ) == pytest.approx(HyperLikelihood(ev, inj, model).log_likelihood(params))
    e2 = Event("e", {"x": ev.events[0].samples["x"][::-1]}, ev.events[0].log_ref_prior[::-1])
    assert HyperLikelihood(EventSet([e2]), inj, model).event_log_terms(params)[
        "e"
    ] == pytest.approx(HyperLikelihood(ev, inj, model).event_log_terms(params)["e"])
    inj2 = InjectionSet({"x": np.tile(inj.samples["x"], 2)}, np.tile(inj.log_draw_pdf, 2), 16)
    assert HyperLikelihood(ev, inj2, model).selection_beta(params) == pytest.approx(
        HyperLikelihood(ev, inj, model).selection_beta(params)
    )
