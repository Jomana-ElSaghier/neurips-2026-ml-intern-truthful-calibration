"""E13 (approved 2026-12-12): uncertainty of a pooled Spearman correlation.

The paper states only that its ± "denote 1.96 standard deviations" (Table 1
caption, PDF p22). The procedure behind them is not recoverable (Stage 10,
results/final/methodology_decisions.md section 2). This module implements the
project's own, approved convention. It is never presented as the authors' method.

Primary (E13): ± = 1.96 x SD of a trace-cluster bootstrap. Traces (training
runs) are the independent units; within a trace, consecutive checkpoints are
strongly dependent, so resampling checkpoints independently understates the
run-to-run uncertainty.

Sensitivity ("paper-comparable"): ± = 1.96 x SD of a checkpoint-iid bootstrap,
which treats every pooled checkpoint as independent (the reading most
consistent with the size of the printed ±).

Both: B = 2000 replicates; one generator per Table 1 row, seeded with
(BOOT_SEED, row_index), so any row reproduces on its own; Spearman with
mid-ranks (identical to scipy.stats.spearmanr).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

__all__ = [
    "Z",
    "N_BOOT",
    "BOOT_SEED",
    "METHODS",
    "PRIMARY_METHOD",
    "spearman_rho",
    "bootstrap_sd",
    "pm",
]

Z = 1.96
N_BOOT = 2000
BOOT_SEED = 20261212
PRIMARY_METHOD = "trace_cluster_bootstrap"
METHODS = ("trace_cluster_bootstrap", "checkpoint_bootstrap")


def spearman_rho(x, y) -> float:
    rx, ry = rankdata(x), rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def bootstrap_sd(x, y, traces, *, method: str = PRIMARY_METHOD, n_boot: int = N_BOOT,
                 seed: int = BOOT_SEED, row_index: int = 0) -> float:
    """SD (ddof=1) of the pooled Spearman over bootstrap replicates."""
    if method not in METHODS:
        raise ValueError(f"unknown E13 method {method!r}; expected one of {METHODS}")
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1 or x.size < 3:
        raise ValueError("x and y must be equal-length 1-D arrays with at least 3 values")
    rng = np.random.default_rng([int(seed), int(row_index)])
    stats = np.empty(int(n_boot))
    if method == "checkpoint_bootstrap":
        n = x.size
        for b in range(n_boot):
            i = rng.integers(0, n, n)
            stats[b] = spearman_rho(x[i], y[i])
    else:
        traces = np.asarray(traces)
        if traces.shape != x.shape:
            raise ValueError("traces must label every value")
        groups = [np.flatnonzero(traces == t) for t in sorted(set(traces.tolist()))]
        if len(groups) < 2:
            raise ValueError("a trace-cluster bootstrap needs at least 2 traces")
        g = len(groups)
        for b in range(n_boot):
            sel = np.concatenate([groups[k] for k in rng.integers(0, g, g)])
            stats[b] = spearman_rho(x[sel], y[sel])
    return float(np.std(stats, ddof=1))


def pm(x, y, traces, **kwargs) -> float:
    """The reported ± : Z x bootstrap SD."""
    return Z * bootstrap_sd(x, y, traces, **kwargs)
