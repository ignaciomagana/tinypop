from __future__ import annotations
from pathlib import Path
import json, numpy as np, typer
from rich.console import Console
from .io import load_config, model_from_config, load_hdf5_eventset, load_hdf5_injections
from .likelihood import HyperLikelihood
from .cards import write_likelihood_card
from .examples import simulate_example

app=typer.Typer(help="tinypop likelihood preflight tools")
console=Console()

@app.command()
def check(config: Path, write_card: Path|None=typer.Option(None, "--write-card"), json_output: bool=typer.Option(False, "--json")):
    cfg=load_config(config); data_file=cfg["data"]["file"]
    events=load_hdf5_eventset(data_file); inj=load_hdf5_injections(data_file); model=model_from_config(cfg)
    lc=cfg.get("likelihood",{})
    like=HyperLikelihood(events, inj, model, lc.get("rate_mode","marginalized"), lc.get("observing_time",1.0), lc.get("rate_parameter","rate"))
    params=cfg["params"]; logl=like.log_likelihood(params); diag=like.diagnostics(params)
    verdict="invalid likelihood" if not np.isfinite(logl) else ("warnings present" if diag.warnings else "safe to sample")
    if write_card: write_likelihood_card(write_card, like, params, diag)
    if json_output:
        console.print(json.dumps({"log_likelihood":logl,"selection_beta":like.selection_beta(params),"verdict":verdict,"diagnostics":diag.to_dict()}, indent=2))
    else:
        console.print("tinypop check\n")
        console.print(f"Events: {events.n_events}")
        console.print(f"Detected injections: {inj.n_detected}")
        console.print(f"Generated injections: {inj.n_generated}\n")
        console.print(f"logL(params): {logl:.8g}")
        console.print(f"selection beta: {like.selection_beta(params):.8g}\n")
        console.print(diag.to_text())
        console.print(f"Verdict: {verdict}")

@app.command("simulate-example")
def simulate_example_cmd(outfile: Path):
    simulate_example(outfile)
    console.print(f"wrote {outfile}")
