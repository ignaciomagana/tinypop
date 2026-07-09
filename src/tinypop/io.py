from __future__ import annotations
from pathlib import Path
import h5py, numpy as np, yaml
from .data import EventSet, InjectionSet
from .models import Uniform, PowerLaw, Gaussian, TruncatedGaussian, RedshiftPowerLaw, MixtureModel, ProductModel

def load_config(path):
    with open(path) as f: return yaml.safe_load(f)
def save_yaml(obj, path):
    with open(path,"w") as f: yaml.safe_dump(obj, f, sort_keys=False)
def load_hdf5_eventset(path): return EventSet.from_hdf5(path)
def load_hdf5_injections(path): return InjectionSet.from_hdf5(path)
def write_hdf5(path, events, injections):
    with h5py.File(path,"w") as f:
        eg=f.create_group("events")
        for e in events.events:
            g=eg.create_group(e.name)
            for c,a in e.samples.items(): g.create_dataset(c, data=a)
            g.create_dataset("log_ref_prior", data=e.log_ref_prior)
        ig=f.create_group("injections"); ig.attrs["n_generated"]=injections.n_generated
        for c,a in injections.samples.items(): ig.create_dataset(c, data=a)
        ig.create_dataset("log_draw_pdf", data=injections.log_draw_pdf)
def write_npz(path, events, injections):
    d={}
    for e in events.events:
        for c,a in e.samples.items(): d[f"event__{e.name}__{c}"]=a
        d[f"event__{e.name}__log_ref_prior"]=e.log_ref_prior
    for c,a in injections.samples.items(): d[f"inj__{c}"]=a
    d["inj__log_draw_pdf"]=injections.log_draw_pdf; d["inj__n_generated"]=np.array(injections.n_generated)
    np.savez(path, **d)
def model_from_config(config):
    factors=[]
    for f in config.get("model",{}).get("factors",[]):
        t=f["type"].lower()
        if t=="uniform": factors.append(Uniform(f["column"], f["minimum"], f["maximum"]))
        elif t=="powerlaw": factors.append(PowerLaw(f["column"], f["alpha"], f["minimum"], f["maximum"]))
        elif t=="gaussian": factors.append(Gaussian(f["column"], f["mu"], f["sigma"]))
        elif t=="truncated_gaussian": factors.append(TruncatedGaussian(f["column"], f["mu"], f["sigma"], f["minimum"], f["maximum"]))
        elif t=="redshift_powerlaw": factors.append(RedshiftPowerLaw(f.get("column","z"), f.get("kappa","kappa"), f.get("zmax","zmax")))
        else: raise ValueError(f"unknown model factor type {t}")
    if not factors: raise ValueError("config model requires at least one factor")
    return factors[0] if len(factors)==1 else ProductModel(factors)
