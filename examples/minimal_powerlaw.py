from tinypop.examples import simulate_example
from tinypop.models import PowerLaw, RedshiftPowerLaw
from tinypop.likelihood import HyperLikelihood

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
like = HyperLikelihood(events, injections, model)
print("logL", like.log_likelihood(params))
print(like.diagnostics(params).to_text())
