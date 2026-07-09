import numpy as np
import pytest
from tinypop.diagnostics import (
    effective_sample_size_from_log_weights,
    logmeanexp,
    max_weight_fraction_from_log_weights,
    normalized_weights_from_log,
    relative_mc_error_from_log_weights,
)
from tinypop.data import Event, EventSet, InjectionSet
from tinypop.likelihood import HyperLikelihood
from tinypop.models import Gaussian


def test_weight_edge_cases():
    assert effective_sample_size_from_log_weights(np.zeros(10)) == pytest.approx(10)
    assert effective_sample_size_from_log_weights([0, -1000, -1000]) < 1.01
    assert max_weight_fraction_from_log_weights([0, -1000]) > 0.99
    assert np.all(normalized_weights_from_log([-np.inf, -np.inf]) == 0)
    assert effective_sample_size_from_log_weights([-np.inf, -np.inf]) == 0
    assert max_weight_fraction_from_log_weights([]) == 0
    assert relative_mc_error_from_log_weights([-np.inf, -np.inf]) == float("inf")
    with pytest.raises(ValueError):
        logmeanexp([])
    with pytest.raises(ValueError):
        logmeanexp([np.nan])


def test_diagnostics_warnings_and_text():
    ev = EventSet([Event("e", {"x": np.r_[0, np.ones(20)]}, np.zeros(21))])
    inj = InjectionSet({"x": np.r_[0, np.ones(20)]}, np.zeros(21), 1000)
    rep = HyperLikelihood(ev, inj, Gaussian("x", "m", "s")).diagnostics({"m": 0, "s": 0.001})
    assert rep.warnings
    assert "Warnings" in rep.to_text()
    assert rep.worst_events(1)[0].name == "e"
