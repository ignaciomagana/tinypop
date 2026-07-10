from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tinypop.config import DataConfig, TinyPopConfig, load_tinypop_config, parse_config
from tinypop.io import load_config


def _valid_config() -> dict:
    return {
        "data": {"file": "relative/data.h5"},
        "model": {
            "factors": [
                {
                    "type": "uniform",
                    "column": "x",
                    "minimum": "minimum",
                    "maximum": "maximum",
                }
            ]
        },
        "params": {"minimum": 0, "maximum": 1.0},
    }


def test_parse_config_defaults_and_plain_dict_compatibility():
    config = parse_config(_valid_config())

    assert isinstance(config, TinyPopConfig)
    assert config.data == DataConfig(file="relative/data.h5", format="auto")
    assert config.likelihood.rate_mode == "marginalized"
    assert config.likelihood.observing_time == 1.0
    assert config.params == {"minimum": 0.0, "maximum": 1.0}
    assert config.to_dict()["data"] == {
        "file": "relative/data.h5",
        "format": "auto",
    }


def test_load_tinypop_config_and_legacy_load_config(tmp_path: Path):
    raw = _valid_config()
    raw["workflow"] = {"label": "preserved extension"}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    typed = load_tinypop_config(path)
    plain = load_config(path)

    assert typed.data.file == "relative/data.h5"
    assert plain == typed.to_dict()
    assert plain["workflow"] == {"label": "preserved extension"}


def test_missing_data_file_fails_with_path():
    raw = _valid_config()
    raw["data"] = {}
    with pytest.raises(ValueError, match=r"^data\.file is required$"):
        parse_config(raw)


@pytest.mark.parametrize("factors", [[], None, "not-a-list"])
def test_empty_or_invalid_model_factors_fail_with_path(factors):
    raw = _valid_config()
    raw["model"] = {"factors": factors}
    with pytest.raises(ValueError, match=r"^model\.factors must be a non-empty list$"):
        parse_config(raw)


@pytest.mark.parametrize("value", ["one", None, True])
def test_nonnumeric_params_fail_with_parameter_path(value):
    raw = _valid_config()
    raw["params"]["alpha"] = value
    with pytest.raises(ValueError, match=r"^params\.alpha must be numeric$"):
        parse_config(raw)


def test_invalid_rate_mode_fails_with_path():
    raw = _valid_config()
    raw["likelihood"] = {"rate_mode": "profiled"}
    with pytest.raises(ValueError, match=r"^likelihood\.rate_mode must be"):
        parse_config(raw)


@pytest.mark.parametrize("value", [0, -1.0])
def test_nonpositive_observing_time_fails_with_path(value):
    raw = _valid_config()
    raw["likelihood"] = {"observing_time": value}
    with pytest.raises(ValueError, match=r"^likelihood\.observing_time must be positive$"):
        parse_config(raw)


@pytest.mark.parametrize("value", ["one", float("nan"), float("inf")])
def test_invalid_observing_time_fails_with_path(value):
    raw = _valid_config()
    raw["likelihood"] = {"observing_time": value}
    with pytest.raises(ValueError, match=r"^likelihood\.observing_time must be"):
        parse_config(raw)


@pytest.mark.parametrize("format_name", ["auto", "hdf5", "npz"])
def test_supported_data_formats(format_name):
    raw = _valid_config()
    raw["data"]["format"] = format_name
    assert parse_config(raw).data.format == format_name


def test_invalid_data_format_fails_with_path():
    raw = _valid_config()
    raw["data"]["format"] = "fits"
    with pytest.raises(ValueError, match=r"^data\.format must be one of"):
        parse_config(raw)


def test_metadata_passthrough_is_copied():
    raw = _valid_config()
    raw["metadata"] = {"project": "toy", "nested": {"run": 7}}

    config = parse_config(raw)
    plain = config.to_dict()

    assert config.metadata == raw["metadata"]
    assert plain["metadata"] == raw["metadata"]
    plain["metadata"]["nested"]["run"] = 8
    assert config.metadata["nested"]["run"] == 7
