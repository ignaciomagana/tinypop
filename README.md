# tinypop

tinypop is a small reference implementation for selection-corrected hierarchical inference from posterior samples and injections. It is designed for transparency, testing, teaching, and rapid method development. It is not a replacement for full production pipelines.

## Installation

```bash
python -m pip install -e ".[dev]"
```

## Core math

For event samples drawn under a reference prior, tinypop computes `logmeanexp(log p_pop - log pi_ref)`. For detected injections it estimates `beta = sum(exp(log p_pop - log p_draw)) / N_generated`. Marginalized likelihoods use `sum_i log L_i - N_obs log beta`; explicit-rate likelihoods use `N_obs log R + sum_i log L_i - R T beta`. Constants independent of hyperparameters are omitted.

## Quickstart

```python
from tinypop.examples import simulate_example
from tinypop.models import PowerLaw, RedshiftPowerLaw
from tinypop.likelihood import HyperLikelihood

events, injections = simulate_example()
model = PowerLaw("m1", "alpha", "mmin", "mmax") * PowerLaw("q", "beta", "qmin", "qmax") * RedshiftPowerLaw()
params = {"alpha": 2, "mmin": 5, "mmax": 80, "beta": 0, "qmin": 0.1, "qmax": 1, "kappa": 2, "zmax": 1}
like = HyperLikelihood(events, injections, model)
print(like.log_likelihood(params))
print(like.diagnostics(params).to_text())
```

## CLI

```bash
tinypop simulate-example /tmp/tinypop_example.h5
tinypop check /tmp/tinypop_config.yaml --write-card run.card.yaml
```

## Diagnostics

Diagnostics report finite-weight fractions, effective sample size, maximum normalized weight, and a relative Monte Carlo error estimate for selection. Warnings flag low ESS, dominant samples/injections, nonfinite weights, and invalid beta estimates.

## File formats

HDF5 uses `/events/<event>/<column>`, `/events/<event>/log_ref_prior`, `/injections/<column>`, `/injections/log_draw_pdf`, and `/injections` attribute `n_generated`. NPZ uses keys `event__<event>__<column>`, `event__<event>__log_ref_prior`, `inj__<column>`, `inj__log_draw_pdf`, and `inj__n_generated`.

## Roadmap

Adapters for external posterior formats, richer population factors, more card metadata, and sampler examples may be added later without making the MVP GW-specific.
