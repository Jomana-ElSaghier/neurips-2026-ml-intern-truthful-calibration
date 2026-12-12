"""E13 (approved 2026-12-12): bootstrap uncertainty of a pooled Spearman."""

import numpy as np
import pytest
from scipy.stats import spearmanr

from src import uncertainty as U


def _pool(n_traces=12, per=40, seed=0, trace_effect=1.0):
    rng = np.random.default_rng(seed)
    xs, ys, ts = [], [], []
    for t in range(n_traces):
        shift = rng.normal(0, trace_effect)  # shared within a trace -> clustered data
        x = np.linspace(0, 1, per) + rng.normal(0, 0.05, per)
        y = x + shift * x + rng.normal(0, 0.05, per)
        xs.append(x); ys.append(y); ts += [f"t{t}"] * per
    return np.concatenate(xs), np.concatenate(ys), np.array(ts)


def test_spearman_matches_scipy_with_ties():
    x = np.array([1, 2, 2, 3, 4, 4, 4, 5.0])
    y = np.array([2, 1, 3, 3, 5, 4, 6, 6.0])
    assert U.spearman_rho(x, y) == pytest.approx(spearmanr(x, y).statistic, abs=1e-15)


def test_bootstrap_is_deterministic_per_row():
    x, y, t = _pool()
    a = U.bootstrap_sd(x, y, t, n_boot=200, row_index=3)
    b = U.bootstrap_sd(x, y, t, n_boot=200, row_index=3)
    c = U.bootstrap_sd(x, y, t, n_boot=200, row_index=4)
    assert a == b and a != c


def test_cluster_bootstrap_is_wider_on_clustered_data():
    x, y, t = _pool(trace_effect=1.5)
    cl = U.bootstrap_sd(x, y, t, method="trace_cluster_bootstrap", n_boot=300)
    iid = U.bootstrap_sd(x, y, t, method="checkpoint_bootstrap", n_boot=300)
    assert cl > iid > 0


def test_pm_is_z_times_sd_and_primary_is_cluster():
    x, y, t = _pool()
    assert U.PRIMARY_METHOD == "trace_cluster_bootstrap" == U.METHODS[0]
    assert U.pm(x, y, t, n_boot=100) == pytest.approx(1.96 * U.bootstrap_sd(x, y, t, n_boot=100))
    assert (U.Z, U.N_BOOT, U.BOOT_SEED) == (1.96, 2000, 20261212)


@pytest.mark.parametrize("bad", [
    dict(method="median"),
])
def test_bad_method_is_refused(bad):
    x, y, t = _pool()
    with pytest.raises(ValueError):
        U.bootstrap_sd(x, y, t, n_boot=10, **bad)


def test_cluster_bootstrap_needs_two_traces():
    x, y, _ = _pool(n_traces=1)
    with pytest.raises(ValueError, match="2 traces"):
        U.bootstrap_sd(x, y, np.array(["a"] * x.size), n_boot=10)
