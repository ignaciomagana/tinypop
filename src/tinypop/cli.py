from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import typer
from rich.console import Console
from .io import load_config, likelihood_from_config
from .cards import write_likelihood_card
from .examples import simulate_example

app = typer.Typer(help="tinypop likelihood preflight tools")
console = Console()


@app.command()
def check(
    config: Path,
    write_card: Path | None = typer.Option(None, "--write-card"),
    json_output: bool = typer.Option(False, "--json"),
):
    cfg = load_config(config)
    like = likelihood_from_config(cfg)
    events = like.events
    inj = like.injections
    params = cfg["params"]
    logl = like.log_likelihood(params)
    diag = like.diagnostics(params)
    verdict = (
        "invalid likelihood"
        if not np.isfinite(logl)
        else ("warnings present" if diag.warnings else "safe to sample")
    )
    if write_card:
        write_likelihood_card(write_card, like, params, diag)
    if json_output:
        typer.echo(
            json.dumps(
                {
                    "event_count": events.n_events,
                    "detected_injections": inj.n_detected,
                    "generated_injections": inj.n_generated,
                    "log_likelihood": logl,
                    "selection_beta": like.selection_beta(params),
                    "verdict": verdict,
                    "diagnostics": diag.to_dict(),
                },
                indent=2,
            )
        )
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
def simulate_example_cmd(outfile: Path, seed: int = typer.Option(123, "--seed")):
    events, injections = simulate_example(outfile, seed=seed)
    console.print(
        f"wrote {outfile} with {events.n_events} events and {injections.n_detected}/{injections.n_generated} detected/generated injections"
    )
