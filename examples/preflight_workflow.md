# Likelihood preflight workflow

tinypop answers a deliberately narrow question: is a selection-corrected
hyperlikelihood numerically credible enough to hand to a sampler, and where
are its obvious failure regions?

## 1. Simulate and inspect data

The included config expects `examples/minimal_data.h5`:

```bash
tinypop simulate-example examples/minimal_data.h5 --seed 7
tinypop inspect-data examples/minimal_data.h5
tinypop inspect-data examples/minimal_data.h5 --json
```

Inspection reports event names and sample counts, event/injection columns,
detected and generated injection counts, required weight arrays, and basic
structural warnings.

NPZ is equivalent:

```bash
tinypop simulate-example /tmp/tinypop_example.npz --seed 7
tinypop inspect-data /tmp/tinypop_example.npz
```

## 2. Validate the complete config

```bash
tinypop validate-config examples/config_minimal.yaml
```

Validation checks the YAML schema, loads the selected file format, constructs
the model and likelihood, verifies every required column in every event and in
the injections, and checks that configured values cover all model parameters.

Errors name their location, for example `data.file`,
`model.factors[0].alpha`, or `params.alpha`.

## 3. Evaluate the base point

```bash
tinypop check examples/config_minimal.yaml \
  --write-card /tmp/tinypop.card.yaml
tinypop check examples/config_minimal.yaml --json
```

Use strict warning handling in automation:

```bash
tinypop check examples/config_minimal.yaml --fail-on-warnings
```

The likelihood card records the package version, data and model shape, rate
settings, evaluated parameters, likelihood/selection values, diagnostics, and
config metadata. Add run-specific provenance without editing the config:

```bash
tinypop check examples/config_minimal.yaml \
  --write-card /tmp/tinypop.card.yaml \
  --extra-card-metadata run=preflight-01 \
  --extra-card-metadata analyst=example
```

## 4. Scan suspicious regions

A one-dimensional linear scan:

```bash
tinypop scan examples/config_minimal.yaml \
  --param alpha --min 0 --max 5 --n 51 \
  --out /tmp/alpha_scan.csv
```

Explicit and logarithmic axes:

```bash
tinypop scan examples/config_minimal.yaml \
  --param alpha --values 0,1,2,3 --json
```

For an explicit-rate config, a positive rate axis can use
`--scale log --min 0.1 --max 100 --n 50`.

A Cartesian grid:

```bash
tinypop grid examples/config_minimal.yaml \
  --vary alpha=0,1,2 \
  --vary kappa:linear:-2:2:3 \
  --out /tmp/grid.csv
```

The default 10,000-point limit prevents accidental expensive grids. Review the
point count before using `--force`.

## Reading diagnostics

- Low event ESS means only a small effective subset of posterior samples
  supports the proposed population. The event integral may be unstable.
- High selection relative Monte Carlo error means the detected injections do
  not estimate selection efficiency precisely at that point.
- A high maximum weight fraction means one posterior sample or injection
  dominates an importance-sampling estimate.
- `warnings present` means the likelihood is finite but at least one
  diagnostic threshold failed. It exits zero unless warnings are promoted.
- `invalid likelihood` means an event term, selection estimate, rate, or
  model domain makes the point unusable. It exits nonzero.

Warnings are evidence to inspect more samples, injections, priors, bounds, or
model support. They are not automated scientific decisions.

## Scope

This workflow does not run a sampler, produce posterior plots, supply
cosmology, adapt GW/LVK files, or validate a scientific model. The optional JAX
backend provides JIT and gradients for built-in models after preflight; it
does not change those boundaries.
