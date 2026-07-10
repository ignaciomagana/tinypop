import csv
import json

import numpy as np
import yaml
from typer.testing import CliRunner

from tinypop.cli import app
from tinypop.data import Event, EventSet, InjectionSet
from tinypop.examples import simulate_example
from tinypop.io import write_hdf5


runner = CliRunner()


def _write_config(
    tmp_path,
    data_file,
    *,
    params=None,
    factors=None,
    metadata=None,
    likelihood=None,
):
    config = {
        "data": {"file": str(data_file), "format": "auto"},
        "model": {
            "factors": factors
            or [
                {
                    "type": "uniform",
                    "column": "m1",
                    "minimum": "lo",
                    "maximum": "hi",
                }
            ]
        },
        "likelihood": likelihood or {"rate_mode": "marginalized"},
        "params": params or {"lo": 5.0, "hi": 80.0},
        "metadata": metadata or {},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def _example_config(tmp_path):
    data_file = tmp_path / "example.h5"
    simulate_example(
        data_file,
        seed=7,
        n_events=2,
        n_samples=128,
        n_detected=256,
        n_generated=10_000,
    )
    return _write_config(tmp_path, data_file), data_file


def test_version_simulate_and_inspect_npz_json(tmp_path):
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == "0.2.0"

    data_file = tmp_path / "example.npz"
    result = runner.invoke(
        app,
        ["simulate-example", str(data_file), "--seed", "7"],
    )
    assert result.exit_code == 0, result.output

    result = runner.invoke(app, ["inspect-data", str(data_file), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["ok"] is True
    assert payload["format"] == "npz"
    assert payload["n_events"] == 3
    assert payload["event_log_ref_prior"] == {
        "EV0001": True,
        "EV0002": True,
        "EV0003": True,
    }
    assert payload["injections_have_log_draw_pdf"] is True


def test_validate_config_success_and_path_error(tmp_path):
    config, _ = _example_config(tmp_path)
    result = runner.invoke(app, ["validate-config", str(config), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["ok"] is True
    assert payload["required_columns"] == ["m1"]

    bad = yaml.safe_load(config.read_text(encoding="utf-8"))
    del bad["params"]["hi"]
    config.write_text(yaml.safe_dump(bad), encoding="utf-8")
    result = runner.invoke(app, ["validate-config", str(config)])
    assert result.exit_code != 0
    assert "params.hi" in result.output


def test_check_json_card_and_metadata(tmp_path):
    config, _ = _example_config(tmp_path)
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    raw["metadata"] = {"project": "preflight", "owner": "config"}
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    card_path = tmp_path / "card.yaml"

    result = runner.invoke(
        app,
        [
            "check",
            str(config),
            "--json",
            "--write-card",
            str(card_path),
            "--extra-card-metadata",
            "owner=cli",
            "--extra-card-metadata",
            "run=smoke",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    required = {
        "ok",
        "verdict",
        "event_count",
        "detected_injections",
        "generated_injections",
        "log_likelihood",
        "selection_log_beta",
        "selection_beta",
        "rate_mode",
        "model_name",
        "required_columns",
        "parameter_names",
        "diagnostics",
    }
    assert required <= payload.keys()
    assert payload["ok"] is True

    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    assert card["schema_version"] == "0.2"
    assert card["data"]["format"] == "hdf5"
    assert card["evaluation"]["log_likelihood"] == payload["log_likelihood"]
    assert card["metadata"] == {
        "project": "preflight",
        "owner": "cli",
        "run": "smoke",
    }


def test_check_fail_on_warnings_and_bad_metadata(tmp_path):
    x = np.r_[0.0, np.ones(20)]
    events = EventSet([Event("warning", {"x": x}, np.zeros_like(x))])
    injections = InjectionSet({"x": x}, np.zeros_like(x), 1_000)
    data_file = tmp_path / "warning.h5"
    write_hdf5(data_file, events, injections)
    config = _write_config(
        tmp_path,
        data_file,
        factors=[
            {
                "type": "gaussian",
                "column": "x",
                "mu": "mu",
                "sigma": "sigma",
            }
        ],
        params={"mu": 0.0, "sigma": 0.001},
    )

    default = runner.invoke(app, ["check", str(config), "--json"])
    assert default.exit_code == 0, default.output
    assert json.loads(default.output)["verdict"] == "warnings present"

    strict = runner.invoke(
        app,
        ["check", str(config), "--json", "--fail-on-warnings"],
    )
    assert strict.exit_code != 0
    assert json.loads(strict.output)["ok"] is False

    bad = runner.invoke(
        app,
        ["check", str(config), "--extra-card-metadata", "missing-equals"],
    )
    assert bad.exit_code != 0
    assert "KEY=VALUE" in bad.output


def test_scan_linear_explicit_log_validation_and_json(tmp_path):
    config, _ = _example_config(tmp_path)
    output = tmp_path / "scan.csv"
    result = runner.invoke(
        app,
        [
            "scan",
            str(config),
            "--param",
            "hi",
            "--min",
            "60",
            "--max",
            "80",
            "--n",
            "3",
            "--out",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    with output.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3
    assert {"param_lo", "param_hi", "selection_log_beta"} <= rows[0].keys()

    result = runner.invoke(
        app,
        [
            "scan",
            str(config),
            "--param",
            "hi",
            "--values",
            "60,70,80",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["metadata"]["points"] == 3
    assert len(payload["rows"]) == 3

    bad = runner.invoke(
        app,
        [
            "scan",
            str(config),
            "--param",
            "hi",
            "--min",
            "0",
            "--max",
            "80",
            "--n",
            "3",
            "--scale",
            "log",
        ],
    )
    assert bad.exit_code != 0
    assert "positive" in bad.output


def test_grid_cartesian_product_safety_and_unknown_parameter(tmp_path):
    config, _ = _example_config(tmp_path)
    output = tmp_path / "grid.csv"
    result = runner.invoke(
        app,
        [
            "grid",
            str(config),
            "--vary",
            "lo=0,5",
            "--vary",
            "hi:linear:60:80:3",
            "--out",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    with output.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6

    too_large = runner.invoke(
        app,
        [
            "grid",
            str(config),
            "--vary",
            "lo:linear:0:5:101",
            "--vary",
            "hi:linear:60:80:101",
        ],
    )
    assert too_large.exit_code != 0
    assert "10201 points" in too_large.output
    assert "--force" in too_large.output

    unknown = runner.invoke(
        app,
        ["scan", str(config), "--param", "typo", "--values", "1,2"],
    )
    assert unknown.exit_code != 0
    assert "unknown parameter" in unknown.output


def test_no_args_help_invalid_scale_and_card_write_error(tmp_path):
    help_result = runner.invoke(app, [])
    assert help_result.exit_code == 0
    assert "inspect-data" in help_result.output

    config, _ = _example_config(tmp_path)
    invalid_scale = runner.invoke(
        app,
        [
            "scan",
            str(config),
            "--param",
            "hi",
            "--values",
            "60,80",
            "--scale",
            "geometric",
        ],
    )
    assert invalid_scale.exit_code != 0
    assert "--scale must be" in invalid_scale.output

    card_error = runner.invoke(
        app,
        [
            "check",
            str(config),
            "--write-card",
            str(tmp_path / "missing" / "card.yaml"),
        ],
    )
    assert card_error.exit_code != 0
    assert "Error:" in card_error.output
