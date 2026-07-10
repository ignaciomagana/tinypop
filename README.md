# tinypop

tinypop is a tiny, auditable likelihood engine for selection-corrected
hierarchical population inference from posterior samples and detected
injections. Its main job is preflight: determine whether a hyperlikelihood is
sane enough to sample and expose obviously unreliable parameter regions.

## What it is not

tinypop is not a sampler, a full production inference pipeline, a
gravitational-wave-specific package, a plotting package, or a cosmology
library. The `RedshiftPowerLaw` factor is a toy normalized density
proportional to `(1 + z)^kappa` on `[0, zmax]`, not a `dVc/dz` model.

## Install

The default NumPy/SciPy backend and CLI stay lightweight:

```bash
python -m pip install -e ".[dev]"
```

JAX is an optional extra, never imported by the default package path:

```bash
python -m pip install -e ".[dev,jax]"
```

## Core math

For event posterior samples `theta_is` drawn under reference prior
`pi_ref(theta)`, tinypop computes

```text
log L_i(Lambda) = logmeanexp_s[
    log p_pop(theta_is | Lambda) - log pi_ref(theta_is)
]
```

For detected injections,

```text
log beta(Lambda) = logsumexp_j[
    log p_pop(theta_j | Lambda) - log p_draw(theta_j)
] - log N_generated
```

The rate-marginalized shape likelihood is

```text
log L(Lambda) = sum_i log L_i(Lambda) - N_obs log beta(Lambda)
```

The explicit-rate likelihood is

```text
log L(R, Lambda) =
    N_obs log R + sum_i log L_i(Lambda) - R T beta(Lambda)
```

Constants independent of hyperparameters are omitted.

## Likelihood preflight workflow

Generate the data file referenced by the included config, then inspect,
validate, evaluate, and scan it:

```bash
tinypop simulate-example examples/minimal_data.h5 --seed 7
tinypop inspect-data examples/minimal_data.h5
tinypop validate-config examples/config_minimal.yaml
tinypop check examples/config_minimal.yaml \
  --write-card /tmp/tinypop.card.yaml
tinypop scan examples/config_minimal.yaml \
  --param alpha --min 0 --max 5 --n 51 \
  --out /tmp/alpha_scan.csv
tinypop grid examples/config_minimal.yaml \
  --vary alpha=0,1,2 --vary kappa=-2,0,2 \
  --out /tmp/grid.csv
```

Use `--json` with `inspect-data`, `validate-config`, `check`, `scan`,
or `grid` for machine-readable output. Scan/grid CSVs contain every
parameter value, the likelihood and selection estimate, verdict, warnings,
selection ESS/relative error, and worst event ESS fraction. Grids above 10,000
points require `--force`.

A finite point with diagnostics warnings exits successfully by default and is
reported as `warnings present`. Use `check --fail-on-warnings` in strict
automation. Invalid likelihoods and inconsistent configs/data exit nonzero
with path-specific messages.

See [examples/preflight_workflow.md](examples/preflight_workflow.md) for
interpretation guidance.

## Python API

```python
from tinypop.examples import simulate_example
from tinypop.likelihood import HyperLikelihood
from tinypop.models import PowerLaw, RedshiftPowerLaw

events, injections = simulate_example()
model = (
    PowerLaw("m1", "alpha", "mmin", "mmax")
    * PowerLaw("q", "beta", "qmin", "qmax")
    * RedshiftPowerLaw()
)
params = {
    "alpha": 2.0,
    "mmin": 5.0,
    "mmax": 80.0,
    "beta": 0.0,
    "qmin": 0.1,
    "qmax": 1.0,
    "kappa": 2.0,
    "zmax": 1.0,
}

likelihood = HyperLikelihood(events, injections, model)
print(likelihood.log_likelihood(params))
print(likelihood.diagnostics(params).to_text())
```

Reusable preflight helpers live in `tinypop.config`, `tinypop.evaluate`,
and `tinypop.io`.

## Optional JAX backend

The optional backend uses the same data objects and built-in population models
without changing the default dependency path:

```python
import jax
from tinypop.jax import JAXHyperLikelihood

jax_likelihood = JAXHyperLikelihood.from_likelihood(likelihood)
compiled_log_likelihood = jax.jit(jax_likelihood.log_likelihood)
gradient = jax.grad(
    lambda alpha: jax_likelihood.log_likelihood(
        {**params, "alpha": alpha}
    )
)(params["alpha"])
```

It supports `Uniform`, `PowerLaw`, `Gaussian`, `TruncatedGaussian`,
`RedshiftPowerLaw`, products, and mixtures. Custom NumPy
`PopulationModel` callables remain NumPy-only and fail clearly if passed to
the JAX evaluator. The CLI deliberately remains on the diagnostic-rich NumPy
backend.

## Diagnostics

Diagnostics report finite-weight fractions, effective sample sizes, maximum
normalized weight fractions, and selection relative Monte Carlo error.
Warnings identify low event/selection ESS, dominant samples or injections,
nonfinite weights, high selection Monte Carlo error, and invalid beta
estimates. These are numerical preflight checks, not scientific validation.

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

Set `data.format` to `auto`, `hdf5`, or `npz`. Auto mode recognizes
`.h5`, `.hdf5`, and `.npz` and rejects ambiguous extensions.

## Likelihood cards

`tinypop check --write-card card.yaml` writes a deterministic schema-0.2
YAML card containing package version, data/model/rate provenance, evaluated
parameters, likelihood and selection values, diagnostics, config metadata, and
optional repeated `--extra-card-metadata KEY=VALUE` entries.

## Intentional boundaries

There is no MCMC or nested sampling, no posterior plotting, no cosmology, no
GW-specific adapter, and no claim of real-science validation. Future work can
add narrow format adapters and additional auditable population factors without
turning tinypop into a framework.
