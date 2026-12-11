"""Per-checkpoint temperature scaling on validation logits (approved E9).

The paper (p22): fit tau per checkpoint by minimising validation cross-entropy
with L-BFGS, then apply 1/tau to the test logits. This module implements that
as a 1-D convex problem in beta = 1/tau, with an analytic gradient.

Decisions honoured here:
    E9  convex 1-D solve in beta by L-BFGS-B (ftol disabled so it stops on
        |f'| <= 1e-8), `converged` requires |f'| <= 1e-8 exactly, log T is
        reported, a Brent root of f' cross-checks the optimum, and boundary
        cases are flagged.
    E7  logits and all reductions in float64.

Guard rail: `fit_temperature` accepts *validation* labels only. There is no
code path in this module that sees test labels, and `apply_temperature` takes
logits alone.

Unresolved and deliberately not decided here: whether the authors bounded the
search, its initial value, or its tolerance (Stage 2, question 9). The defaults
below are this implementation's, recorded in every fit result so a run can be
labelled with what it actually did.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize


__all__ = [
    "CalibrationError",
    "TemperatureFit",
    "softmax",
    "log_softmax",
    "nll",
    "fit_temperature",
    "apply_temperature",
    "DEFAULT_BETA_BOUNDS",
    "DEFAULT_GTOL",
]

DEFAULT_BETA_BOUNDS: tuple[float, float] = (0.0, 1e4)
DEFAULT_GTOL: float = 1e-8


class CalibrationError(ValueError):
    """Raised when a fit cannot be defined without inventing a protocol detail."""


@dataclass(frozen=True, eq=False)
class TemperatureFit:
    """Result of one per-checkpoint fit.

    `temperature` is None exactly when the optimum is the degenerate limit
    beta -> 0 (T -> infinity, i.e. the uniform predictor). Keeping it explicit
    avoids storing inf in JSON.
    """

    beta: float
    temperature: float | None
    nll_before: float
    nll_after: float
    grad_abs: float
    n_iter: int
    converged: bool
    at_bound: bool
    degenerate: bool
    n_val: int
    beta_bounds: tuple[float, float]
    gtol: float
    brent_beta: float | None = None
    cross_check_agrees: bool | None = None

    @property
    def log_temperature(self) -> float | None:
        """log T = -log beta (E9 reports log T); None in the degenerate limit."""
        return None if self.temperature is None else float(np.log(self.temperature))

    def describe(self) -> dict:
        return {
            "beta": self.beta,
            "temperature": self.temperature,
            "log_temperature": self.log_temperature,
            "nll_before": self.nll_before,
            "nll_after": self.nll_after,
            "grad_abs": self.grad_abs,
            "n_iter": self.n_iter,
            "converged": self.converged,
            "at_bound": self.at_bound,
            "degenerate": self.degenerate,
            "n_val": self.n_val,
            "beta_bounds": list(self.beta_bounds),
            "gtol": self.gtol,
            "brent_beta": self.brent_beta,
            "cross_check_agrees": self.cross_check_agrees,
        }


def _prepare(logits, labels) -> tuple[np.ndarray, np.ndarray]:
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 2:
        raise CalibrationError(f"logits must be 2-D (n, k), got shape {z.shape}")
    n, k = z.shape
    if n == 0 or k < 2:
        raise CalibrationError("need at least one row and two classes")
    if not np.all(np.isfinite(z)):
        raise CalibrationError("logits contain non-finite values")
    y = np.asarray(labels)
    if y.shape != (n,):
        raise CalibrationError(f"labels must have shape ({n},), got {y.shape}")
    if not np.issubdtype(y.dtype, np.integer):
        if not np.all(np.mod(y, 1) == 0):
            raise CalibrationError("labels must be integral class indices")
    y = y.astype(np.int64)
    if np.any(y < 0) or np.any(y >= k):
        raise CalibrationError(f"labels must lie in [0, {k})")
    return z, y


def log_softmax(logits) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    m = np.max(z, axis=1, keepdims=True)
    s = z - m
    return s - np.log(np.sum(np.exp(s), axis=1, keepdims=True))


def softmax(logits) -> np.ndarray:
    return np.exp(log_softmax(logits))


def _nll_and_grad(beta: float, z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Validation NLL and d/dbeta, both O(nk). Convex in beta (C11)."""
    n = z.shape[0]
    rows = np.arange(n)
    s = beta * z
    m = np.max(s, axis=1, keepdims=True)
    e = np.exp(s - m)
    denom = np.sum(e, axis=1, keepdims=True)
    lse = m[:, 0] + np.log(denom[:, 0])
    f = float(np.mean(lse - s[rows, y]))
    p = e / denom
    g = float(np.mean(np.sum(p * z, axis=1) - z[rows, y]))
    return f, g


def nll(logits, labels, beta: float = 1.0) -> float:
    """Validation negative log-likelihood at beta = 1/temperature."""
    z, y = _prepare(logits, labels)
    return _nll_and_grad(float(beta), z, y)[0]


def fit_temperature(
    val_logits,
    val_labels,
    *,
    beta_bounds: tuple[float, float] = DEFAULT_BETA_BOUNDS,
    gtol: float = DEFAULT_GTOL,
    maxiter: int = 500,
) -> TemperatureFit:
    """Fit beta = 1/T by L-BFGS-B on validation cross-entropy (E9).

    `val_labels` only. Passing test labels here would be a protocol violation;
    the function has no other label argument, and callers that need test data
    use `apply_temperature` afterwards.
    """
    z, y = _prepare(val_logits, val_labels)
    lo, hi = (float(beta_bounds[0]), float(beta_bounds[1]))
    if not (0.0 <= lo < hi):
        raise CalibrationError(f"beta_bounds must satisfy 0 <= lo < hi, got {beta_bounds}")
    if gtol <= 0:
        raise CalibrationError(f"gtol must be positive, got {gtol}")

    f0, g0 = _nll_and_grad(0.0, z, y)

    if g0 >= 0.0:
        # No finite positive optimum: f is non-decreasing from beta = 0 (C11).
        return TemperatureFit(
            beta=0.0,
            temperature=None,
            nll_before=_nll_and_grad(1.0, z, y)[0],
            nll_after=f0,
            grad_abs=abs(g0),
            n_iter=0,
            converged=True,
            at_bound=True,
            degenerate=True,
            n_val=int(z.shape[0]),
            beta_bounds=(lo, hi),
            gtol=float(gtol),
            brent_beta=None,
            cross_check_agrees=None,
        )

    def objective(x):
        f, g = _nll_and_grad(float(x[0]), z, y)
        return f, np.array([g], dtype=np.float64)

    res = minimize(
        objective,
        x0=np.array([1.0], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=[(lo, hi)],
        # ftol = 0 disables SciPy's relative-reduction stop, so the run ends on
        # the approved E9 criterion |f'| <= gtol rather than earlier.
        options={"gtol": float(gtol), "ftol": 0.0, "maxiter": int(maxiter)},
    )

    beta = float(res.x[0])
    f_at, g_at = _nll_and_grad(beta, z, y)
    at_bound = bool(beta <= lo + 1e-12 or beta >= hi * (1.0 - 1e-12))
    # E9: converged means |f'| < gtol (1e-8) at the returned beta, no slack.
    converged = bool(getattr(res, "success", False) and abs(g_at) <= gtol)
    brent_beta, agrees = _brent_cross_check(z, y, lo, hi, beta, f_at)

    return TemperatureFit(
        beta=beta,
        temperature=(None if beta == 0.0 else float(1.0 / beta)),
        nll_before=_nll_and_grad(1.0, z, y)[0],
        nll_after=f_at,
        grad_abs=abs(g_at),
        n_iter=int(getattr(res, "nit", 0)),
        converged=converged,
        at_bound=at_bound,
        degenerate=beta == 0.0,
        n_val=int(z.shape[0]),
        beta_bounds=(lo, hi),
        gtol=float(gtol),
        brent_beta=brent_beta,
        cross_check_agrees=agrees,
    )


def _brent_cross_check(z, y, lo, hi, beta, f_at) -> tuple[float | None, bool | None]:
    """E9 cross-check: the root of f'(beta) by Brent's method.

    f is convex in beta, so f' is monotone and a sign change on [lo, hi]
    brackets the unique minimiser. Without a sign change the minimiser is at a
    bound and there is nothing to cross-check (None). The L-BFGS-B beta is
    kept either way; this only records whether the two methods agree, either
    in beta (relative 1e-6) or in the objective (1e-9, for flat optima).
    """
    g_lo = _nll_and_grad(lo, z, y)[1]
    g_hi = _nll_and_grad(hi, z, y)[1]
    if not (g_lo < 0.0 < g_hi):
        return None, None
    root = float(brentq(lambda b: _nll_and_grad(b, z, y)[1], lo, hi, xtol=1e-15,
                        rtol=4 * np.finfo(np.float64).eps, maxiter=500))
    f_root = _nll_and_grad(root, z, y)[0]
    agrees = bool(abs(beta - root) <= 1e-6 * max(1.0, abs(root)) or abs(f_at - f_root) <= 1e-9)
    return root, agrees


def apply_temperature(logits, temperature: float | None) -> np.ndarray:
    """softmax(logits / T) in float64. `None` means the degenerate uniform limit."""
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 2:
        raise CalibrationError(f"logits must be 2-D (n, k), got shape {z.shape}")
    if temperature is None:
        return np.full(z.shape, 1.0 / z.shape[1], dtype=np.float64)
    t = float(temperature)
    if not np.isfinite(t) or t <= 0.0:
        raise CalibrationError(f"temperature must be finite and positive, got {t}")
    return softmax(z / t)
