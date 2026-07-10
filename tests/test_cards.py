import yaml

from tinypop.cards import (
    load_likelihood_card,
    make_likelihood_card,
    write_likelihood_card,
)
from tinypop.data import Event, EventSet, InjectionSet
from tinypop.evaluate import evaluate_point
from tinypop.likelihood import HyperLikelihood
from tinypop.models import Uniform


def _likelihood():
    events = EventSet([Event("event", {"x": [0.25, 0.75]}, [0.0, 0.0])])
    injections = InjectionSet({"x": [0.25, 0.75]}, [0.0, 0.0], 4)
    return HyperLikelihood(events, injections, Uniform("x", "lo", "hi"))


def test_schema_02_card_contains_evaluation_provenance_and_metadata(tmp_path):
    likelihood = _likelihood()
    result = evaluate_point(likelihood, {"lo": 0.0, "hi": 1.0})
    path = tmp_path / "card.yaml"

    written = write_likelihood_card(
        path,
        likelihood,
        result.params,
        result.diagnostics,
        {"owner": "cli", "run": "one"},
        data_file="input.npz",
        data_format="npz",
        evaluation=result,
        metadata={"project": "toy", "owner": "config"},
    )

    assert written["schema_version"] == "0.2"
    assert written["data"]["file"] == "input.npz"
    assert written["data"]["format"] == "npz"
    assert written["evaluation"]["log_likelihood"] == result.log_likelihood
    assert written["evaluation"]["selection_log_beta"] == result.selection_log_beta
    assert written["diagnostics"] == result.diagnostics
    assert written["metadata"] == {
        "project": "toy",
        "owner": "cli",
        "run": "one",
    }
    assert load_likelihood_card(path) == written
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == written


def test_card_reader_rejects_non_mapping_and_legacy_signature_stays_valid(tmp_path):
    likelihood = _likelihood()
    legacy = make_likelihood_card(
        likelihood,
        {"lo": 0.0, "hi": 1.0},
        extra={"note": "legacy positional argument"},
    )
    assert legacy["evaluation"]["params"]["hi"] == 1.0
    assert legacy["metadata"]["note"] == "legacy positional argument"

    path = tmp_path / "bad.yaml"
    path.write_text("- not\n- a\n- mapping\n", encoding="utf-8")
    try:
        load_likelihood_card(path)
    except ValueError as exc:
        assert "YAML mapping" in str(exc)
    else:
        raise AssertionError("non-mapping card was accepted")
