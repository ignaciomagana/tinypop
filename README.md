# tinypop

tinypop is a tiny, auditable Python package for selection-corrected hierarchical population inference from posterior samples and detected injections. It aims to be a readable reference implementation with explicit diagnostics and controlled failure modes.

## What it is not

It is not a full production inference pipeline, not GW-specific in v0, not a sampler, and not a cosmology package. The `RedshiftPowerLaw` factor is a toy normalized density proportional to `(1 + z)^kappa` on `[0, zmax]`, not a `dVc/dz` model.

## Install

```bash
python -m pip install -e ".[dev]"
```

Runtime dependencies are light: NumPy, SciPy, h5py, PyYAML, Typer, and Rich. v0 uses NumPy/SciPy, not JAX, while keeping array kernels backend-light enough for a later JAX backend.

## Core math

For event posterior samples `theta_is` drawn under reference prior `pi_ref(theta)`, tinypop computes

```text
log L_i(Lambda) = logmeanexp_s[log p_pop(theta_is | Lambda) - log pi_ref(theta_is)]
```

For detected injections,

```text
log beta(Lambda) = logsumexp_j[log p_pop(theta_j | Lambda) - log p_draw(theta_j)] - log N_generated
```

The rate-marginalized shape likelihood is

```text
log L(Lambda) = sum_i log L_i(Lambda) - N_obs log beta(Lambda)
```

The explicit-rate likelihood is

```text
log L(R, Lambda) = N_obs log R + sum_i log L_i(Lambda) - R T beta(Lambda)
```

Constants independent of hyperparameters are omitted.

## Python quickstart

```python
from tinypop.examples import simulate_example
from tinypop.likelihood import HyperLikelihood
from tinypop.models import PowerLaw, RedshiftPowerLaw

events, injections = simulate_example()
model = PowerLaw("m1", "alpha", "mmin", "mmax") * PowerLaw("q", "beta", "qmin", "qmax") * RedshiftPowerLaw()
params = {"alpha": 2, "mmin": 5, "mmax": 80, "beta": 0, "qmin": 0.1, "qmax": 1, "kappa": 2, "zmax": 1}
like = HyperLikelihood(events, injections, model)
print(like.log_likelihood(params))
print(like.diagnostics(params).to_text())
```

## CLI quickstart

```bash
tinypop simulate-example /tmp/tinypop_example.h5
tinypop check /tmp/tinypop_config.yaml --write-card /tmp/tinypop.card.yaml
tinypop check /tmp/tinypop_config.yaml --json
```

## Diagnostics

Diagnostics report finite-weight fractions, effective sample sizes, maximum normalized weight fractions, and selection relative Monte Carlo error. Warnings flag low event ESS, dominant samples/injections, nonfinite weights, high selection MC error, and invalid beta estimates. A finite likelihood with no warnings is reported as `safe to sample`; finite likelihood with warnings is `warnings present`; nonfinite likelihood is `invalid likelihood`.

## File formats

HDF5:

```text
/events/<event_name>/<column>
/events/<event_name>/log_ref_prior
/injections/<column>
/injections/log_draw_pdf
/injections attrs: n_generated
```

NPZ:

```text
event__<event_name>__<column>
event__<event_name>__log_ref_prior
inj__<column>
inj__log_draw_pdf
inj__n_generated
```

## Likelihood cards

`tinypop check --write-card card.yaml` writes a YAML card with schema version, package version, data summary, model columns/parameters, rate-mode settings, optional evaluated parameters, diagnostics, and optional extra metadata. Cards are intended as lightweight provenance records.

## Roadmap

- External posterior/injection format adapters.
- More population factors and richer config validation.
- Sampler examples.
- Optional JAX backend without making JAX required.
- Mixture config support is present but intentionally simple; richer nested schemas may be added later.
