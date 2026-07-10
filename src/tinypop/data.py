from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import h5py
import numpy as np


def _arr(x: Any, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {a.shape}")
    if np.isnan(a).any():
        raise ValueError(f"{name} must not contain NaN")
    return a


def _sorted_keys(d: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(sorted(d))


@dataclass
class Event:
    name: str
    samples: dict[str, np.ndarray]
    log_ref_prior: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.samples = {
            str(k): _arr(v, f"event {self.name} samples[{k!r}]") for k, v in self.samples.items()
        }
        self.log_ref_prior = _arr(self.log_ref_prior, f"event {self.name} log_ref_prior")
        if self.log_ref_prior.size == 0:
            raise ValueError(f"event {self.name} requires at least one sample")
        if not self.samples:
            raise ValueError(f"event {self.name} requires at least one sample column")
        bad = [
            f"{k}={len(v)}" for k, v in self.samples.items() if len(v) != len(self.log_ref_prior)
        ]
        if bad:
            raise ValueError(
                f"event {self.name} sample column lengths must match log_ref_prior "
                f"length {len(self.log_ref_prior)}; mismatches: {', '.join(bad)}"
            )

    @property
    def n_samples(self) -> int:
        return int(self.log_ref_prior.size)

    @property
    def columns(self) -> tuple[str, ...]:
        return _sorted_keys(self.samples)

    def theta(self, columns: Sequence[str]) -> dict[str, np.ndarray]:
        missing = [c for c in columns if c not in self.samples]
        if missing:
            raise KeyError(f"event {self.name} missing required columns: {', '.join(missing)}")
        return {c: self.samples[c] for c in columns}


@dataclass
class EventSet:
    events: list[Event]

    def __post_init__(self) -> None:
        if not self.events:
            raise ValueError("EventSet requires at least one event")

    @property
    def n_events(self) -> int:
        return len(self.events)

    @property
    def names(self) -> list[str]:
        return [e.name for e in self.events]

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(sorted({c for e in self.events for c in e.columns}))

    def require_columns(self, columns: Sequence[str]) -> None:
        missing = {e.name: [c for c in columns if c not in e.samples] for e in self.events}
        missing = {k: v for k, v in missing.items() if v}
        if missing:
            details = "; ".join(f"{name}: {', '.join(cols)}" for name, cols in missing.items())
            raise KeyError(f"missing required event columns: {details}")

    @classmethod
    def from_arrays(cls, mapping: Mapping[str, Mapping[str, Any]]) -> EventSet:
        return cls(
            [
                Event(name, dict(d["samples"]), d["log_ref_prior"], dict(d.get("metadata", {})))
                for name, d in mapping.items()
            ]
        )

    @classmethod
    def from_hdf5(cls, path: str) -> EventSet:
        with h5py.File(path, "r") as f:
            if "events" not in f:
                raise ValueError("HDF5 file missing /events group")
            events = []
            for name in sorted(f["events"]):
                g = f["events"][name]
                if "log_ref_prior" not in g:
                    raise ValueError(f"event {name} missing log_ref_prior")
                samples = {k: np.asarray(g[k]) for k in sorted(g) if k != "log_ref_prior"}
                events.append(Event(name, samples, np.asarray(g["log_ref_prior"])))
        return cls(events)

    @classmethod
    def from_npz(cls, path: str) -> EventSet:
        with np.load(path, allow_pickle=False) as archive:
            event_keys = sorted(key for key in archive.files if key.startswith("event__"))
            if not event_keys:
                raise ValueError("NPZ file missing event__<name>__<column> arrays")
            data: dict[str, dict[str, Any]] = {}
            for key in event_keys:
                parts = key.split("__", 2)
                if len(parts) != 3 or not parts[1] or not parts[2]:
                    raise ValueError(f"invalid NPZ event key {key!r}")
                _, name, column = parts
                event = data.setdefault(name, {"samples": {}})
                if column == "log_ref_prior":
                    event["log_ref_prior"] = archive[key]
                else:
                    event["samples"][column] = archive[key]
            for name, event in data.items():
                if "log_ref_prior" not in event:
                    raise ValueError(f"event {name} missing log_ref_prior")
        return cls.from_arrays(data)


@dataclass
class InjectionSet:
    samples: dict[str, np.ndarray]
    log_draw_pdf: np.ndarray
    n_generated: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.samples = {
            str(k): _arr(v, f"injection samples[{k!r}]") for k, v in self.samples.items()
        }
        self.log_draw_pdf = _arr(self.log_draw_pdf, "injection log_draw_pdf")
        if self.n_generated <= 0:
            raise ValueError("n_generated must be > 0")
        if self.n_generated < self.n_detected:
            raise ValueError(
                f"n_generated ({self.n_generated}) must be >= n_detected ({self.n_detected})"
            )
        if not self.samples:
            raise ValueError("InjectionSet requires at least one sample column")
        bad = [
            f"{key}={len(value)}"
            for key, value in self.samples.items()
            if len(value) != len(self.log_draw_pdf)
        ]
        if bad:
            raise ValueError(
                "injection column lengths must match log_draw_pdf length "
                f"{len(self.log_draw_pdf)}; mismatches: {', '.join(bad)}"
            )

    @property
    def n_detected(self) -> int:
        return int(self.log_draw_pdf.size)

    @property
    def columns(self) -> tuple[str, ...]:
        return _sorted_keys(self.samples)

    def theta(self, columns: Sequence[str]) -> dict[str, np.ndarray]:
        missing = [c for c in columns if c not in self.samples]
        if missing:
            raise KeyError(f"injections missing required columns: {', '.join(missing)}")
        return {c: self.samples[c] for c in columns}

    @classmethod
    def from_arrays(
        cls,
        samples: Mapping[str, Any],
        log_draw_pdf: Any,
        n_generated: int,
        metadata: Mapping[str, Any] | None = None,
    ) -> InjectionSet:
        return cls(dict(samples), log_draw_pdf, int(n_generated), dict(metadata or {}))

    @classmethod
    def from_hdf5(cls, path: str) -> InjectionSet:
        with h5py.File(path, "r") as file:
            if "injections" not in file:
                raise ValueError("HDF5 file missing /injections group")
            group = file["injections"]
            if "log_draw_pdf" not in group:
                raise ValueError("HDF5 /injections group missing log_draw_pdf")
            if "n_generated" not in group.attrs:
                raise ValueError("HDF5 /injections group missing n_generated attribute")
            samples = {
                key: np.asarray(group[key]) for key in sorted(group) if key != "log_draw_pdf"
            }
            return cls(
                samples,
                np.asarray(group["log_draw_pdf"]),
                int(group.attrs["n_generated"]),
            )

    @classmethod
    def from_npz(cls, path: str) -> InjectionSet:
        with np.load(path, allow_pickle=False) as archive:
            if "inj__log_draw_pdf" not in archive:
                raise ValueError("NPZ file missing inj__log_draw_pdf")
            if "inj__n_generated" not in archive:
                raise ValueError("NPZ file missing inj__n_generated")
            samples = {
                key[5:]: archive[key]
                for key in sorted(archive.files)
                if key.startswith("inj__") and key not in {"inj__log_draw_pdf", "inj__n_generated"}
            }
            log_draw_pdf = archive["inj__log_draw_pdf"]
            n_generated = int(np.asarray(archive["inj__n_generated"]).item())
        return cls(samples, log_draw_pdf, n_generated)
