import json
import yaml
from typer.testing import CliRunner
from tinypop.cli import app


def test_cli_simulate_check_card_json(tmp_path):
    r = CliRunner()
    h = tmp_path / "ex.h5"
    res = r.invoke(app, ["simulate-example", str(h), "--seed", "7"])
    assert res.exit_code == 0, res.output
    cfg = yaml.safe_load(open("examples/config_minimal.yaml"))
    cfg["data"]["file"] = str(h)
    c = tmp_path / "c.yaml"
    card = tmp_path / "card.yaml"
    yaml.safe_dump(cfg, open(c, "w"))
    res = r.invoke(app, ["check", str(c), "--write-card", str(card)])
    assert res.exit_code == 0, res.output
    assert card.exists() and yaml.safe_load(open(card))["schema_version"] == "0.1"
    res = r.invoke(app, ["check", str(c), "--json"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["verdict"]
