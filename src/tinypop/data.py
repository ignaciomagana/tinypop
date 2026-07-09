from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence
import h5py, numpy as np


def _arr(x, name):
    a = np.asarray(x, dtype=float)
    if a.ndim != 1: raise ValueError(f"{name} must be one-dimensional")
    if np.isnan(a).any(): raise ValueError(f"{name} must not contain nan")
    return a

@dataclass
class Event:
    name: str
    samples: dict[str, np.ndarray]
    log_ref_prior: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)
    def __post_init__(self):
        self.samples = {k: _arr(v, f"samples[{k}]") for k,v in self.samples.items()}
        self.log_ref_prior = _arr(self.log_ref_prior, "log_ref_prior")
        if self.log_ref_prior.size == 0: raise ValueError("Event requires at least one sample")
        for k,v in self.samples.items():
            if len(v) != len(self.log_ref_prior): raise ValueError(f"sample column {k} length mismatch")
    @property
    def n_samples(self): return int(self.log_ref_prior.size)
    @property
    def columns(self): return tuple(self.samples.keys())
    def theta(self, columns: Sequence[str]):
        missing = [c for c in columns if c not in self.samples]
        if missing: raise KeyError(f"event {self.name} missing columns: {missing}")
        return {c: self.samples[c] for c in columns}
    def as_structured_array(self):
        arr = np.empty(self.n_samples, dtype=[(c, float) for c in self.columns] + [("log_ref_prior", float)])
        for c in self.columns: arr[c] = self.samples[c]
        arr["log_ref_prior"] = self.log_ref_prior
        return arr

@dataclass
class EventSet:
    events: list[Event]
    def __post_init__(self):
        if not self.events: raise ValueError("EventSet requires at least one event")
    @property
    def n_events(self): return len(self.events)
    @property
    def names(self): return [e.name for e in self.events]
    @property
    def columns(self): return tuple(sorted(set().union(*(set(e.columns) for e in self.events))))
    def require_columns(self, columns):
        for e in self.events: e.theta(columns)
    @classmethod
    def from_arrays(cls, mapping: Mapping[str, Mapping[str, Any]]):
        return cls([Event(name, dict(d["samples"]), d["log_ref_prior"], dict(d.get("metadata", {}))) for name,d in mapping.items()])
    @classmethod
    def from_hdf5(cls, path):
        with h5py.File(path, "r") as f:
            if "events" not in f: raise ValueError("HDF5 file missing /events")
            ev=[]
            for name,g in f["events"].items():
                samples={k: np.asarray(v) for k,v in g.items() if k != "log_ref_prior"}
                ev.append(Event(name, samples, np.asarray(g["log_ref_prior"])))
        return cls(ev)
    @classmethod
    def from_npz(cls, path):
        z=np.load(path, allow_pickle=False); names=sorted({k.split("__")[1] for k in z.files if k.startswith("event__")})
        data={}
        for n in names:
            pref=f"event__{n}__"; data[n]={"samples":{}, "log_ref_prior":None}
            for k in z.files:
                if k.startswith(pref):
                    col=k[len(pref):]
                    if col=="log_ref_prior": data[n]["log_ref_prior"]=z[k]
                    else: data[n]["samples"][col]=z[k]
        return cls.from_arrays(data)

@dataclass
class InjectionSet:
    samples: dict[str, np.ndarray]
    log_draw_pdf: np.ndarray
    n_generated: int
    metadata: dict[str, Any] = field(default_factory=dict)
    def __post_init__(self):
        self.samples={k:_arr(v, f"samples[{k}]") for k,v in self.samples.items()}
        self.log_draw_pdf=_arr(self.log_draw_pdf, "log_draw_pdf")
        if self.n_generated <= 0: raise ValueError("n_generated must be > 0")
        if self.n_generated < self.n_detected: raise ValueError("n_generated must be >= n_detected")
        for k,v in self.samples.items():
            if len(v)!=len(self.log_draw_pdf): raise ValueError(f"injection column {k} length mismatch")
    @property
    def n_detected(self): return int(self.log_draw_pdf.size)
    @property
    def columns(self): return tuple(self.samples.keys())
    def theta(self, columns):
        missing=[c for c in columns if c not in self.samples]
        if missing: raise KeyError(f"injections missing columns: {missing}")
        return {c:self.samples[c] for c in columns}
    @classmethod
    def from_arrays(cls, samples, log_draw_pdf, n_generated, metadata=None):
        return cls(dict(samples), log_draw_pdf, int(n_generated), dict(metadata or {}))
    @classmethod
    def from_hdf5(cls, path):
        with h5py.File(path,"r") as f:
            g=f["injections"]; samples={k:np.asarray(v) for k,v in g.items() if k!="log_draw_pdf"}
            return cls(samples, np.asarray(g["log_draw_pdf"]), int(g.attrs["n_generated"]))
    @classmethod
    def from_npz(cls, path):
        z=np.load(path, allow_pickle=False); samples={k[5:]:z[k] for k in z.files if k.startswith("inj__") and k not in ("inj__log_draw_pdf","inj__n_generated")}
        return cls(samples, z["inj__log_draw_pdf"], int(np.asarray(z["inj__n_generated"]).item()))
