import numpy as np
from tinypop.data import Event, EventSet, InjectionSet
from tinypop.models import Gaussian
from tinypop.likelihood import HyperLikelihood

x = np.linspace(-1, 1, 200)
events = EventSet([Event("bad", {"x": x}, np.zeros_like(x))])
injections = InjectionSet({"x": np.r_[0.0, np.full(99, 10.0)]}, np.zeros(100), 100000)
like = HyperLikelihood(events, injections, Gaussian("x", "mu", "sigma"))
print(like.diagnostics({"mu": 0.0, "sigma": 0.01}).to_text())
