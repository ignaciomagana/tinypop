from __future__ import annotations
import numpy as np
from .data import Event, EventSet, InjectionSet
from .io import write_hdf5


def simulate_example(
    path=None, seed=123, n_events=3, n_samples=512, n_detected=1000, n_generated=100000
):
    rng = np.random.default_rng(seed)
    events = []
    for i in range(n_events):
        m1 = np.clip(rng.normal(30 + 5 * i, 5, n_samples), 5, 80)
        q = rng.uniform(0.1, 1, n_samples)
        z = rng.uniform(0, 1, n_samples)
        log_ref = np.log(1 / 75) + np.log(1 / 0.9) + np.log(1.0) + np.zeros(n_samples)
        events.append(Event(f"EV{i + 1:04d}", {"m1": m1, "q": q, "z": z}, log_ref))
    evs = EventSet(events)
    inj = InjectionSet(
        {
            "m1": rng.uniform(5, 80, n_detected),
            "q": rng.uniform(0.1, 1, n_detected),
            "z": rng.uniform(0, 1, n_detected),
        },
        np.full(n_detected, np.log(1 / 75) + np.log(1 / 0.9)),
        n_generated,
    )
    # include z draw pdf too
    inj.log_draw_pdf = np.full(n_detected, np.log(1 / 75) + np.log(1 / 0.9) + np.log(1.0))
    if path is not None:
        write_hdf5(path, evs, inj)
    return evs, inj
