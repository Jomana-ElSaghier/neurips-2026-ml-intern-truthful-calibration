"""Leakage audit (2026-12-12): pin down which split each step reads.

* E12's warm-up filter reads the record's err, which is the TEST-split error
  (test labels select checkpoints). This test documents that behaviour so the
  documentation can never drift from the code again.
* Temperature fitting reads validation data only (also covered by the Stage 6
  leakage tests).
* experiments/compute_validation_error.err_of equals the pipeline's own
  prediction rule, so the validation-split variant uses the same argmax as E6.
"""

import importlib.util
from pathlib import Path

import numpy as np

from src import data as D
from src import evaluation as E
from src import protocol as P

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rt = _load("rt_leak", "experiments/reproduce_table1.py")
K, N = 10, 2000


def _logits(labels, acc, rng):
    z = rng.standard_normal((labels.size, K))
    right = rng.random(labels.size) < acc
    z[np.arange(labels.size)[right], labels[right]] += 8.0
    return z.astype(np.float32)


def _pool(tmp_path):
    rng = np.random.default_rng(0)
    yv, yt = rng.integers(0, K, N), rng.integers(0, K, N)
    # (validation accuracy, test accuracy) per epoch: epoch 1 is good on
    # validation but bad on test, epoch 2 the reverse.
    plan = {1: (0.9, 0.2), 2: (0.2, 0.9), 3: (0.9, 0.9), 4: (0.5, 0.95)}
    for tr in ("a", "b"):
        for e, (av, at) in plan.items():
            cp = D.Checkpoint(f"{tr}__epoch{e:03d}", _logits(yv, av, rng), yv, _logits(yt, at, rng), yt)
            D.save_checkpoint(tmp_path / f"{tr}__epoch{e:03d}.npz", cp)
    return plan


def test_e12_filter_reads_test_split_error(tmp_path):
    plan = _pool(tmp_path)
    res = rt.run(tmp_path, tmp_path / "out", aggregation="pooled", warmup=P.warmup_err_threshold(0.6),
                 expect_classes=K, expect_val=N, expect_test=N, synthetic=True, quiet=True)
    kept_epochs = {r.epoch for r in res["records"]}
    # epoch 1 has low validation error but high test error: dropped -> test labels decide.
    assert kept_epochs == {e for e, (_, at) in plan.items() if at > 0.5} == {2, 3, 4}
    for r in res["records"]:
        assert r.err <= 0.6


def test_validation_error_helper_matches_pipeline_argmax(tmp_path):
    ve = _load("ve_leak", "experiments/compute_validation_error.py")
    _pool(tmp_path)
    for f in sorted(tmp_path.glob("*.npz")):
        cp = D.load_checkpoint(f, name=f.stem)
        probs = np.exp(cp.val_logits - cp.val_logits.max(1, keepdims=True))
        probs /= probs.sum(1, keepdims=True)
        # mean(r != y) vs the pipeline's 1 - mean(z): equal up to float rounding
        assert abs(ve.err_of(cp.val_logits, cp.val_labels) - E.predict(probs, cp.val_labels).err) < 1e-12
