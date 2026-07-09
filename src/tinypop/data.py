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
        z = np.load(path, allow_pickle=False)
        names = sorted({k.split("__", 2)[1] for k in z.files if k.startswith("event__")})
        data: dict[str, dict[str, Any]] = {n: {"samples": {}} for n in names}
        for key in z.files:
            if key.startswith("event__"):
                _, name, col = key.split("__", 2)
                if col == "log_ref_prior":
                    data[name]["log_ref_prior"] = z[key]
                else:
                    data[name]["samples"][col] = z[key]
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
        bad = [f"{k}={len(v)}" for k, v in self.samples.items() if len(v) != len(self.log_draw_pdf)]
        if bad:
            raise ValueError(
                f"injection column lengths must match log_draw_pdf length {len(self.log_draw_pdf)}; mismatches: {', '.join(bad)}"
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
        with h5py.File(path, "r") as f:
            if "injections" not in f:
                raise ValueError("HDF5 file missing /injections group")
            g = f["injections"]
            samples = {k: np.asarray(g[k]) for k in sorted(g) if k != "log_draw_pdf"}
            return cls(samples, np.asarray(g["log_draw_pdf"]), int(g.attrs["n_generated"]))

    @classmethod
    def from_npz(cls, path: str) -> InjectionSet:
        z = np.load(path, allow_pickle=False)
        samples = {
            k[5:]: z[k]
            for k in sorted(z.files)
            if k.startswith("inj__") and k not in {"inj__log_draw_pdf", "inj__n_generated"}
        }
        return cls(samples, z["inj__log_draw_pdf"], int(np.asarray(z["inj__n_generated"]).item()))
