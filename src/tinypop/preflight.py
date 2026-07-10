"""Dataset summaries used by CLI preflight commands and downstream tooling."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .io import load_dataset, resolve_data_format


@dataclass(frozen=True)
class DataSummary:
    """Small, JSON-friendly description of a tinypop dataset."""

    file: str
    format: str
    n_events: int
    event_names: list[str]
    samples_per_event: dict[str, int]
    event_columns: list[str]
    event_columns_by_name: dict[str, list[str]]
    injection_columns: list[str]
    detected_injections: int
    generated_injections: int
    event_log_ref_prior: dict[str, bool]
    injections_have_log_draw_pdf: bool
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_dataset(
    path: str | Path,
    format: str = "auto",
    *,
    small_injection_threshold: int = 100,
) -> DataSummary:
    """Load and summarize one HDF5 or NPZ dataset.

    Structural requirements such as log-reference-prior and draw-density arrays
    are enforced by the normal data loaders. A malformed file therefore fails
    with the same direct error as likelihood construction.
    """

    resolved_format = resolve_data_format(path, format)
    events, injections = load_dataset(path, resolved_format)
    event_columns = set(events.columns)
    injection_columns = set(injections.columns)
    warnings: list[str] = []
    if not event_columns.intersection(injection_columns):
        warnings.append("event and injection columns do not overlap")
    if injections.n_detected < small_injection_threshold:
        warnings.append(
            f"very few detected injections ({injections.n_detected} < {small_injection_threshold})"
        )
    return DataSummary(
        file=str(path),
        format=resolved_format,
        n_events=events.n_events,
        event_names=events.names,
        samples_per_event={event.name: event.n_samples for event in events.events},
        event_columns=list(events.columns),
        event_columns_by_name={event.name: list(event.columns) for event in events.events},
        injection_columns=list(injections.columns),
        detected_injections=injections.n_detected,
        generated_injections=injections.n_generated,
        event_log_ref_prior={event.name: True for event in events.events},
        injections_have_log_draw_pdf=True,
        warnings=warnings,
    )
