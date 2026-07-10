"""Command-line likelihood preflight workflows."""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NoReturn

import typer
import yaml
from rich.console import Console

from . import __version__
from .cards import write_likelihood_card
from .config import load_tinypop_config
from .evaluate import (
    EvaluationResult,
    evaluate_grid,
    evaluate_point,
    explicit_values,
    parameter_values,
    parameter_values_from_spec,
    write_csv,
)
from .examples import simulate_example
from .io import likelihood_from_config, resolve_data_format, write_npz
from .likelihood import HyperLikelihood
from .preflight import DataSummary, summarize_dataset

app = typer.Typer(
    help="tinypop likelihood preflight tools",
    context_settings={"help_option_names": ["-h", "--help"]},
    invoke_without_command=True,
)
console = Console()


@app.callback()
def main(
    context: typer.Context,
    version: bool = typer.Option(
        False,
        "--version",
        help="Show the tinypop version and exit.",
        is_eager=True,
    ),
) -> None:
    if version:
        typer.echo(__version__)
        raise typer.Exit()
    if context.invoked_subcommand is None:
        typer.echo(context.get_help())


def _message(exc: BaseException) -> str:
    if isinstance(exc, KeyError) and exc.args:
        return str(exc.args[0])
    return str(exc)


def _fail(message: str, *, json_output: bool = False) -> NoReturn:
    if json_output:
        typer.echo(
            json.dumps(
                {"ok": False, "error": message, "version": __version__},
                indent=2,
                allow_nan=False,
            )
        )
    else:
        typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(code=2)


def _emit_json(payload: Mapping[str, Any]) -> None:
    typer.echo(json.dumps(dict(payload), indent=2, allow_nan=False))


def _format_number(value: Any) -> str:
    if value is None:
        return "null"
    number = float(value)
    return f"{number:.8g}" if math.isfinite(number) else str(number)


def _parse_metadata(items: Sequence[str] | None) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"invalid metadata {item!r}; expected KEY=VALUE")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"invalid metadata {item!r}; KEY must not be empty")
        metadata[key] = value
    return metadata


def _print_diagnostics(diagnostics: Mapping[str, Any] | None) -> None:
    if diagnostics is None:
        console.print("Diagnostics unavailable")
        return
    console.print("Diagnostics:")
    events = diagnostics.get("events", [])
    if isinstance(events, list):
        for event in events:
            if not isinstance(event, Mapping):
                continue
            warning_text = "; ".join(str(item) for item in event.get("warnings", []))
            warning_suffix = f" warnings={warning_text}" if warning_text else ""
            console.print(
                "  Event "
                f"{event.get('name')}: "
                f"ESS={_format_number(event.get('ess'))}/"
                f"{event.get('n_samples')} "
                f"max_w={_format_number(event.get('max_weight_fraction'))} "
                f"logL_i={_format_number(event.get('log_term'))}"
                f"{warning_suffix}"
            )
    selection = diagnostics.get("selection")
    if isinstance(selection, Mapping):
        warning_text = "; ".join(str(item) for item in selection.get("warnings", []))
        warning_suffix = f" warnings={warning_text}" if warning_text else ""
        console.print(
            "  Selection: "
            f"beta={_format_number(selection.get('beta'))} "
            f"ESS={_format_number(selection.get('ess'))}/"
            f"{selection.get('n_detected')} "
            f"relerr={_format_number(selection.get('relative_mc_error'))} "
            f"max_w={_format_number(selection.get('max_weight_fraction'))}"
            f"{warning_suffix}"
        )


def _print_data_summary(summary: DataSummary) -> None:
    console.print("tinypop data inspection")
    console.print(f"File: {summary.file}")
    console.print(f"Format: {summary.format}")
    console.print(f"Events: {summary.n_events} ({', '.join(summary.event_names)})")
    for name, count in summary.samples_per_event.items():
        console.print(f"  {name}: {count} posterior samples")
    console.print(f"Event columns: {', '.join(summary.event_columns)}")
    console.print(f"Injection columns: {', '.join(summary.injection_columns)}")
    console.print(
        "Injections: "
        f"{summary.detected_injections}/{summary.generated_injections} "
        "detected/generated"
    )
    ref_status = ", ".join(
        f"{name}={'yes' if present else 'no'}"
        for name, present in summary.event_log_ref_prior.items()
    )
    console.print(f"Event log_ref_prior: {ref_status}")
    draw_status = "yes" if summary.injections_have_log_draw_pdf else "no"
    console.print(f"Injection log_draw_pdf: {draw_status}")
    if summary.warnings:
        console.print("Warnings:")
        for warning in summary.warnings:
            console.print(f"  - {warning}")


def _evaluation_payload(
    result: EvaluationResult,
    *,
    like: HyperLikelihood,
    fail_on_warnings: bool,
) -> dict[str, Any]:
    ok = result.verdict != "invalid likelihood"
    if fail_on_warnings and result.warnings:
        ok = False
    serialized = result.to_dict()
    return {
        "ok": ok,
        "version": __version__,
        "verdict": result.verdict,
        "event_count": like.events.n_events,
        "detected_injections": like.injections.n_detected,
        "generated_injections": like.injections.n_generated,
        "log_likelihood": serialized["log_likelihood"],
        "selection_log_beta": serialized["selection_log_beta"],
        "selection_beta": serialized["selection_beta"],
        "rate_mode": like.rate_mode,
        "model_name": like.model.name,
        "required_columns": list(like.model.required_columns),
        "parameter_names": list(like.model.parameter_names),
        "diagnostics": result.diagnostics,
    }


def _evaluation_output(
    command: str,
    config: Path,
    varied_parameters: Sequence[str],
    results: Sequence[EvaluationResult],
    *,
    out: Path | None,
    json_output: bool,
) -> None:
    try:
        if out is not None:
            write_csv(out, results)
        if json_output:
            _emit_json(
                {
                    "metadata": {
                        "command": command,
                        "config": str(config),
                        "points": len(results),
                        "varied_parameters": list(varied_parameters),
                        "version": __version__,
                    },
                    "rows": [result.to_row() for result in results],
                }
            )
        elif out is None:
            write_csv(sys.stdout, results)
        else:
            console.print(f"Wrote {len(results)} evaluation rows to {out}")
    except (ValueError, OSError) as exc:
        _fail(_message(exc), json_output=json_output)


@app.command("inspect-data")
def inspect_data(
    datafile: Path,
    format: str = typer.Option("auto", "--format"),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Summarize an HDF5/NPZ event and injection dataset."""

    try:
        summary = summarize_dataset(datafile, format)
    except (ValueError, KeyError, OSError) as exc:
        _fail(_message(exc), json_output=json_output)
    if json_output:
        payload = summary.to_dict()
        payload["ok"] = True
        payload["version"] = __version__
        _emit_json(payload)
    else:
        _print_data_summary(summary)


@app.command("validate-config")
def validate_config(
    config: Path,
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Validate schema, data, model columns, and required parameters."""

    try:
        cfg = load_tinypop_config(config)
        like = likelihood_from_config(cfg)
        missing = sorted(set(like.model.parameter_names) - set(cfg.params))
        if like.rate_mode == "explicit" and like.rate_parameter not in cfg.params:
            missing.append(like.rate_parameter)
        if missing:
            joined = ", ".join(f"params.{name}" for name in sorted(set(missing)))
            raise ValueError(f"missing required parameter values: {joined}")
    except (ValueError, KeyError, OSError, yaml.YAMLError) as exc:
        _fail(_message(exc), json_output=json_output)

    payload = {
        "ok": True,
        "version": __version__,
        "config": str(config),
        "data_file": cfg.data.file,
        "data_format": resolve_data_format(cfg.data.file, cfg.data.format),
        "event_count": like.events.n_events,
        "detected_injections": like.injections.n_detected,
        "generated_injections": like.injections.n_generated,
        "model_name": like.model.name,
        "required_columns": list(like.model.required_columns),
        "parameter_names": list(like.model.parameter_names),
        "rate_mode": like.rate_mode,
    }
    if json_output:
        _emit_json(payload)
    else:
        console.print(f"Valid config: {config}")
        console.print(
            f"Data: {cfg.data.file} ({payload['data_format']}), {like.events.n_events} events"
        )
        console.print(f"Model: {like.model.name}; columns={', '.join(like.model.required_columns)}")
        console.print(
            "Parameters: "
            + (", ".join(like.model.parameter_names) if like.model.parameter_names else "<none>")
        )


@app.command()
def check(
    config: Path,
    write_card: Path | None = typer.Option(None, "--write-card"),
    json_output: bool = typer.Option(False, "--json"),
    fail_on_warnings: bool = typer.Option(False, "--fail-on-warnings"),
    extra_card_metadata: list[str] | None = typer.Option(
        None,
        "--extra-card-metadata",
        help="Additional card metadata as KEY=VALUE; repeat as needed.",
    ),
) -> None:
    """Evaluate and diagnose the configured base parameter point."""

    try:
        cfg = load_tinypop_config(config)
        like = likelihood_from_config(cfg)
        metadata = _parse_metadata(extra_card_metadata)
        result = evaluate_point(like, cfg.params)
    except (ValueError, KeyError, OSError, yaml.YAMLError) as exc:
        _fail(_message(exc), json_output=json_output)

    if write_card is not None:
        try:
            write_likelihood_card(
                write_card,
                like,
                result.params,
                result.diagnostics,
                metadata,
                data_file=cfg.data.file,
                data_format=resolve_data_format(
                    cfg.data.file,
                    cfg.data.format,
                ),
                evaluation=result,
                metadata=cfg.metadata,
            )
        except (ValueError, OSError, yaml.YAMLError) as exc:
            _fail(_message(exc), json_output=json_output)

    payload = _evaluation_payload(
        result,
        like=like,
        fail_on_warnings=fail_on_warnings,
    )
    if json_output:
        _emit_json(payload)
    else:
        console.print("tinypop check")
        console.print(f"Events: {like.events.n_events}")
        console.print(
            "Injections: "
            f"{like.injections.n_detected}/{like.injections.n_generated} "
            "detected/generated"
        )
        console.print(f"logL(params): {_format_number(result.log_likelihood)}")
        console.print(f"selection log(beta): {_format_number(result.selection_log_beta)}")
        console.print(f"selection beta: {_format_number(result.selection_beta)}")
        _print_diagnostics(result.diagnostics)
        if result.warnings:
            console.print("Warnings:")
            for warning in result.warnings:
                console.print(f"  - {warning}")
        console.print(f"Verdict: {result.verdict}")

    if not payload["ok"]:
        raise typer.Exit(code=1)


@app.command()
def scan(
    config: Path,
    param: str = typer.Option(..., "--param"),
    minimum: float | None = typer.Option(None, "--min"),
    maximum: float | None = typer.Option(None, "--max"),
    n: int | None = typer.Option(None, "--n"),
    values: str | None = typer.Option(None, "--values"),
    scale: str = typer.Option("linear", "--scale"),
    out: Path | None = typer.Option(None, "--out"),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Evaluate a one-dimensional hyperparameter scan."""

    try:
        cfg = load_tinypop_config(config)
        like = likelihood_from_config(cfg)
        normalized_scale = scale.strip().lower()
        if normalized_scale not in {"linear", "log"}:
            raise ValueError(f"--scale must be 'linear' or 'log', got {scale!r}")
        if values is not None:
            if minimum is not None or maximum is not None or n is not None:
                raise ValueError("--values is mutually exclusive with --min, --max, and --n")
            axis = explicit_values(values)
        else:
            if minimum is None or maximum is None:
                raise ValueError("--min and --max are required when --values is not used")
            axis = parameter_values(
                minimum,
                maximum,
                51 if n is None else n,
                scale=normalized_scale,
            )
        results = evaluate_grid(like, cfg.params, {param: axis})
    except (ValueError, KeyError, OSError, yaml.YAMLError) as exc:
        _fail(_message(exc), json_output=json_output)
    _evaluation_output(
        "scan",
        config,
        [param],
        results,
        out=out,
        json_output=json_output,
    )


@app.command()
def grid(
    config: Path,
    vary: list[str] | None = typer.Option(
        None,
        "--vary",
        help="name=v1,v2 or name:linear|log:min:max:n; repeat by dimension.",
    ),
    out: Path | None = typer.Option(None, "--out"),
    json_output: bool = typer.Option(False, "--json"),
    force: bool = typer.Option(False, "--force"),
) -> None:
    """Evaluate a Cartesian grid over one or more hyperparameters."""

    try:
        if not vary:
            raise ValueError("at least one --vary specification is required")
        dimensions: dict[str, tuple[float, ...]] = {}
        for spec in vary:
            name, axis = parameter_values_from_spec(spec)
            if name in dimensions:
                raise ValueError(f"parameter {name!r} is varied more than once")
            dimensions[name] = axis
        cfg = load_tinypop_config(config)
        like = likelihood_from_config(cfg)
        results = evaluate_grid(
            like,
            cfg.params,
            dimensions,
            force=force,
        )
    except (ValueError, KeyError, OSError, yaml.YAMLError) as exc:
        _fail(_message(exc), json_output=json_output)
    _evaluation_output(
        "grid",
        config,
        list(dimensions),
        results,
        out=out,
        json_output=json_output,
    )


@app.command("simulate-example")
def simulate_example_cmd(
    outfile: Path,
    seed: int = typer.Option(123, "--seed"),
) -> None:
    """Write a deterministic example dataset in HDF5 or NPZ format."""

    try:
        format = resolve_data_format(outfile)
        if format == "hdf5":
            events, injections = simulate_example(outfile, seed=seed)
        else:
            events, injections = simulate_example(seed=seed)
            write_npz(outfile, events, injections)
    except (ValueError, KeyError, OSError) as exc:
        _fail(_message(exc))
    console.print(
        f"wrote {outfile} with {events.n_events} events and "
        f"{injections.n_detected}/{injections.n_generated} "
        "detected/generated injections"
    )
