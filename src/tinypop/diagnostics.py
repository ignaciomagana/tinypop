from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np
from scipy.special import logsumexp


def logmeanexp(logw):
    x = np.asarray(logw, dtype=float)
    if x.size == 0:
        raise ValueError("logmeanexp requires at least one value")
    if np.isnan(x).any():
        raise ValueError("log weights contain nan")
    return float(logsumexp(x) - np.log(x.size))


def normalized_weights_from_log(logw):
    x = np.asarray(logw, dtype=float)
    if np.isnan(x).any():
        raise ValueError("log weights contain nan")
    lse = logsumexp(x)
    if not np.isfinite(lse):
        return np.zeros_like(x, dtype=float)
    return np.exp(x - lse)


def effective_sample_size_from_log_weights(logw):
    p = normalized_weights_from_log(logw)
    s = float(np.sum(p * p))
    return 0.0 if s <= 0 else 1.0 / s


def max_weight_fraction_from_log_weights(logw):
    p = normalized_weights_from_log(logw)
    return float(np.max(p)) if p.size else 0.0


def finite_fraction(x):
    a = np.asarray(x, dtype=float)
    return float(np.mean(np.isfinite(a))) if a.size else 0.0


def relative_mc_error_from_log_weights(logw):
    x = np.asarray(logw, dtype=float)
    if x.size < 2:
        return float("inf")
    if np.isnan(x).any():
        raise ValueError("log weights contain nan")
    m = np.max(x)
    if not np.isfinite(m):
        return float("inf")
    w = np.exp(x - m)
    mean = np.mean(w)
    if mean <= 0 or not np.isfinite(mean):
        return float("inf")
    var_mean = np.sum((w - mean) ** 2) / (x.size * (x.size - 1))
    return float(np.sqrt(max(var_mean, 0.0)) / mean)


@dataclass
class EventDiagnostics:
    name: str
    n_samples: int
    finite_fraction: float
    ess: float
    ess_fraction: float
    max_weight_fraction: float
    log_term: float
    warnings: list[str]


@dataclass
class SelectionDiagnostics:
    n_detected: int
    n_generated: int
    finite_fraction: float
    ess: float
    ess_fraction_detected: float
    max_weight_fraction: float
    beta: float
    log_beta: float
    relative_mc_error: float
    warnings: list[str]


@dataclass
class DiagnosticsReport:
    events: list[EventDiagnostics]
    selection: SelectionDiagnostics
    warnings: list[str]

    def worst_events(self, n=5):
        return sorted(self.events, key=lambda e: (e.ess_fraction, -e.max_weight_fraction, e.name))[
            :n
        ]

    def to_dict(self):
        return asdict(self)

    def to_text(self):
        lines = ["Diagnostics:"]
        for e in self.events:
            warn = f" warnings={'; '.join(e.warnings)}" if e.warnings else ""
            lines.append(
                f"  Event {e.name}: ESS={e.ess:.1f}/{e.n_samples} max_w={e.max_weight_fraction:.3g} logL_i={e.log_term:.6g}{warn}"
            )
        s = self.selection
        warn = f" warnings={'; '.join(s.warnings)}" if s.warnings else ""
        lines.append(
            f"  Selection: beta={s.beta:.6g} ESS={s.ess:.1f}/{s.n_detected} relerr={s.relative_mc_error:.3g} max_w={s.max_weight_fraction:.3g}{warn}"
        )
        if self.warnings:
            lines.append("Warnings:")
            lines.extend(f"  - {w}" for w in self.warnings)
        return "\n".join(lines)
