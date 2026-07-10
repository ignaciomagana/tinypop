import csv
import json
import math

import pytest

from tinypop.data import Event, EventSet, InjectionSet
from tinypop.evaluate import (
    DEFAULT_MAX_GRID_POINTS,
    ensure_grid_size,
    evaluate_grid,
    evaluate_point,
    explicit_values,
    grid_size,
    linear_values,
    log_values,
    parameter_values,
    parameter_values_from_spec,
    validate_parameter_names,
    write_csv,
)
from tinypop.likelihood import HyperLikelihood
from tinypop.models import PopulationModel, Uniform


def basic_likelihood(*, explicit_rate=False):
    events = EventSet([Event("e", {"x": [0.2, 0.4, 0.6]}, [0.0, 0.0, 0.0])])
    injections = InjectionSet({"x": [0.2, 0.4, 0.6, 0.8]}, [0.0, 0.0, 0.0, 0.0], 8)
    return HyperLikelihood(
        events,
        injections,
        Uniform("x", "lo", "hi"),
        rate_mode="explicit" if explicit_rate else "marginalized",
    )


def test_evaluate_point_matches_likelihood_and_serializes_strict_json():
    like = basic_likelihood()
    params = {"hi": 1, "lo": 0}
    result = evaluate_point(like, params)

    assert result.log_likelihood == pytest.approx(like.log_likelihood(params))
    assert result.selection_log_beta == pytest.approx(like.selection_log_beta(params))
    assert result.selection_beta == pytest.approx(like.selection_beta(params))
    assert list(result.to_row())[:2] == ["param_hi", "param_lo"]
    assert result.to_row()["selection_ess"] == pytest.approx(4)
    json.dumps(result.to_dict(), allow_nan=False)
    json.dumps(result.to_row(), allow_nan=False)


def test_evaluate_point_computes_each_weight_set_once():
    calls = []

    def log_prob(theta, params):
        calls.append(len(theta["x"]))
        return [0.0] * len(theta["x"])

    events = EventSet([Event("e", {"x": [1.0, 2.0, 3.0]}, [0.0, 0.0, 0.0])])
    injections = InjectionSet({"x": [1.0, 2.0, 3.0, 4.0]}, [0.0] * 4, 8)
    like = HyperLikelihood(events, injections, PopulationModel(log_prob, ["x"]))

    evaluate_point(like, {})

    assert calls == [3, 4]


def test_invalid_finite_region_is_a_result_but_missing_rate_is_an_error():
    result = evaluate_point(basic_likelihood(), {"lo": 2, "hi": 3})
    assert result.log_likelihood == -math.inf
    assert result.verdict == "invalid likelihood"
    assert result.to_row()["log_likelihood"] is None

    with pytest.raises(KeyError, match="missing rate parameter rate"):
        evaluate_point(basic_likelihood(explicit_rate=True), {"lo": 0, "hi": 1})


def test_linear_log_and_explicit_value_helpers():
    assert linear_values(0, 1, 3) == pytest.approx((0, 0.5, 1))
    assert log_values(0.1, 10, 3) == pytest.approx((0.1, 1, 10))
    assert parameter_values(0, 2, 3, scale="linear") == pytest.approx((0, 1, 2))
    assert explicit_values(" 1, -2.5,3e1 ") == (1.0, -2.5, 30.0)
    assert explicit_values([1, 2]) == (1.0, 2.0)

    with pytest.raises(ValueError, match="positive"):
        log_values(0, 10, 3)
    with pytest.raises(ValueError, match="positive"):
        log_values(1, -10, 3)
    with pytest.raises(ValueError, match="at least 1"):
        linear_values(0, 1, 0)
    with pytest.raises(ValueError, match="scale must"):
        parameter_values(0, 1, 2, scale="geometric")
    with pytest.raises(ValueError, match="empty"):
        explicit_values("1,,2")


def test_parameter_spec_parsing_and_errors():
    assert parameter_values_from_spec("alpha=0,1,2") == ("alpha", (0.0, 1.0, 2.0))
    name, values = parameter_values_from_spec("rate:log:0.1:100:4")
    assert name == "rate"
    assert values == pytest.approx((0.1, 1, 10, 100))

    for bad_spec in ("alpha", "=1,2", "alpha:linear:0:1", "alpha:linear:0:1:2.5"):
        with pytest.raises(ValueError, match="parameter specification|point count"):
            parameter_values_from_spec(bad_spec)


def test_parameter_name_validation_includes_model_config_and_explicit_rate():
    like = basic_likelihood()
    validate_parameter_names(like, {"config_only": 2}, ["lo", "config_only"])
    with pytest.raises(ValueError, match="unknown parameter.*typo"):
        validate_parameter_names(like, {"config_only": 2}, ["typo"])
    with pytest.raises(ValueError, match="more than once"):
        validate_parameter_names(like, {}, ["lo", "lo"])

    explicit = basic_likelihood(explicit_rate=True)
    validate_parameter_names(explicit, {"lo": 0, "hi": 1}, ["rate"])


def test_grid_cartesian_product_order_plateau_and_safety():
    like = basic_likelihood()
    dimensions = {"lo": (0, 0.1), "hi": (0.6, 0.8, 1.0)}
    results = evaluate_grid(like, {}, dimensions)

    assert grid_size(dimensions) == 6
    assert [(r.params["lo"], r.params["hi"]) for r in results] == [
        (0.0, 0.6),
        (0.0, 0.8),
        (0.0, 1.0),
        (0.1, 0.6),
        (0.1, 0.8),
        (0.1, 1.0),
    ]
    # For lo=0, the normalization cancels between event and selection terms;
    # the likelihood is highest when hi includes all event samples but only
    # three detected injections.
    assert results[0].log_likelihood > results[1].log_likelihood
    assert results[1].log_likelihood == pytest.approx(results[2].log_likelihood)

    too_large = {"lo": range(DEFAULT_MAX_GRID_POINTS + 1)}
    with pytest.raises(ValueError, match="10001 points.*safety limit"):
        ensure_grid_size(too_large)
    assert ensure_grid_size(too_large, force=True) == DEFAULT_MAX_GRID_POINTS + 1


def test_evaluate_grid_rejects_bad_names_before_evaluation():
    with pytest.raises(ValueError, match="unknown parameter.*typo"):
        evaluate_grid(basic_likelihood(), {"lo": 0, "hi": 1}, {"typo": [1]})


def test_write_csv_has_deterministic_columns_and_rows(tmp_path):
    results = evaluate_grid(basic_likelihood(), {"lo": 0}, {"hi": [0.6, 0.8, 1.0]})
    output = tmp_path / "scan.csv"
    write_csv(output, results)

    with output.open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 3
    assert list(rows[0])[:2] == ["param_hi", "param_lo"]
    assert rows[0]["verdict"]
    assert rows[0]["selection_ess"]

    with pytest.raises(ValueError, match="without evaluation results"):
        write_csv(tmp_path / "empty.csv", [])
