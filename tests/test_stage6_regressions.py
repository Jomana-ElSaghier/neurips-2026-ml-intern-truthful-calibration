"""Regression tests for the Stage 6 audit findings B1-B6 and the leakage gaps.

Each test names the finding it pins. They use synthetic arrays only: they
check pipeline behaviour, never a paper result.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from src import calibration as C
from src import data as D
from src import evaluation as E
from src import protocol as P

ROOT = Path(__file__).resolve().parents[1]
K, NV, NT = 100, 5000, 5000  # the paper's real-data contract


def _load_cli():
    spec = importlib.util.spec_from_file_location(
        "reproduce_table1_stage6", ROOT / "experiments" / "reproduce_table1.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rt = _load_cli()


def _write_trace(directory, *, trace="tr", epochs=3, seed=0, degenerate_epoch=None,
                 test_labels=None, test_logits=None):
    """Write `epochs` 100-class checkpoints with 5000/5000 rows.

    Validation and test labels are drawn once per trace, like a fixed split.
    `degenerate_epoch` gets validation logits whose true-class logit is the
    minimum, so the beta = 0 gradient is positive and the fit is degenerate.
    `test_labels` / `test_logits` (callables) override the test arrays only.
    """
    rng = np.random.default_rng(seed)
    val_y = rng.integers(0, K, NV)
    test_y = rng.integers(0, K, NT)
    directory.mkdir(parents=True, exist_ok=True)
    for e in range(epochs):
        scale = 1.0 + e
        val_z = rng.standard_normal((NV, K)) * scale
        val_z[np.arange(NV), val_y] += 3.0 + e
        if e == degenerate_epoch:
            val_z[np.arange(NV), val_y] = val_z.min(axis=1) - 1.0
        test_z = rng.standard_normal((NT, K)) * scale
        test_z[np.arange(NT), test_y] += 3.0 + e
        ty = test_y if test_labels is None else test_labels(test_y)
        tz = test_z if test_logits is None else test_logits(test_z, e)
        name = f"{trace}__epoch{e:03d}"
        cp = D.Checkpoint(name, val_z.astype(np.float32), val_y, tz.astype(np.float32), ty)
        D.save_checkpoint(directory / f"{name}.npz", cp)


def _run(logits, out, **kw):
    args = dict(aggregation="pooled", warmup=P.warmup_none(), expect_classes=K,
                expect_val=NV, expect_test=NT, synthetic=False, quiet=True)
    args.update(kw)
    return rt.run(logits, out, **args)


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    root = tmp_path_factory.mktemp("baseline")
    _write_trace(root / "logits", trace="a", seed=1)
    _write_trace(root / "logits", trace="b", seed=2)
    return root, _run(root / "logits", root / "out")


# --- leakage: test data must never reach the temperature fit ---------------------


def _temperatures(result):
    return {f["name"]: f["temperature"] for f in result["fits"]}


def test_leakage_test_labels_cannot_change_temperature(tmp_path, baseline):
    _, base = baseline
    logits = tmp_path / "logits"
    _write_trace(logits, trace="a", seed=1, test_labels=lambda y: (y + 37) % K)
    _write_trace(logits, trace="b", seed=2, test_labels=lambda y: (y + 37) % K)
    changed = _run(logits, tmp_path / "out")
    assert _temperatures(changed) == _temperatures(base)
    # ...while the test-side metrics do change, so the run really used new labels.
    assert [r.err for r in changed["records"]] != [r.err for r in base["records"]]


def test_leakage_test_logits_cannot_change_temperature(tmp_path, baseline):
    _, base = baseline
    logits = tmp_path / "logits"
    noise = np.random.default_rng(99)
    swap = lambda z, e: noise.standard_normal(z.shape) * 9.0  # noqa: E731
    _write_trace(logits, trace="a", seed=1, test_logits=swap)
    _write_trace(logits, trace="b", seed=2, test_logits=swap)
    assert _temperatures(_run(logits, tmp_path / "out")) == _temperatures(base)


def test_leakage_temperature_equals_a_fit_on_validation_arrays_only(baseline):
    root, base = baseline
    for name, temperature in _temperatures(base).items():
        cp = D.load_checkpoint(root / "logits" / f"{name}.npz")
        assert temperature == C.fit_temperature(cp.val_logits, cp.val_labels).temperature


def test_pipeline_applies_the_fitted_temperature_as_logits_over_t(baseline):
    # Catches "skip temperature scaling" and "multiply by T" in the CLI.
    root, base = baseline
    for rec in base["records"]:
        cp = D.load_checkpoint(root / "logits" / f"{rec.name}.npz")
        assert rec.temperature is not None and abs(rec.temperature - 1.0) > 1e-3
        probs = C.softmax(np.asarray(cp.test_logits, dtype=np.float64) / rec.temperature)
        expected = E.evaluate_checkpoint(probs, cp.test_labels, specs=P.METRIC_SPECS)
        assert rec.values == expected.values


def test_apply_temperature_divides_logits_by_t():
    z = np.array([[2.0, 0.0, -1.0]])
    assert np.array_equal(C.apply_temperature(z, 2.0), C.softmax(z / 2.0))
    assert not np.allclose(C.apply_temperature(z, 2.0), C.softmax(z * 2.0))


# --- B1: degenerate temperature keeps the classifier's argmax ----------------------


def test_b1_predict_uses_logit_argmax_only_when_given():
    logits = np.array([[0.0, 3.0, 1.0], [2.0, 0.0, 5.0]])
    uniform = np.full((2, 3), 1.0 / 3.0)
    y = np.array([1, 2])
    default = E.predict(uniform, y)
    assert default.r.tolist() == [0, 0] and default.err == 1.0  # the pre-fix failure
    fixed = E.predict(uniform, y, argmax_logits=logits)
    assert fixed.r.tolist() == [1, 2]
    assert fixed.err == 0.0
    assert np.allclose(fixed.c, 1.0 / 3.0)  # confidence stays the uniform limit


def test_b1_predict_argmax_logits_tie_rule_and_validation():
    uniform = np.full((1, 3), 1.0 / 3.0)
    assert E.predict(uniform, [0], argmax_logits=[[1.0, 1.0, 0.0]]).r.tolist() == [0]
    with pytest.raises(E.EvaluationError, match="does not match"):
        E.predict(uniform, [0], argmax_logits=[[1.0, 0.0]])
    with pytest.raises(E.EvaluationError, match="non-finite"):
        E.predict(uniform, [0], argmax_logits=[[np.nan, 0.0, 0.0]])


def test_b1_degenerate_checkpoint_err_is_the_classifier_error(tmp_path):
    logits = tmp_path / "logits"
    _write_trace(logits, trace="d", seed=5, degenerate_epoch=1)
    result = _run(logits, tmp_path / "out")
    fits = {f["name"]: f for f in result["fits"]}
    assert fits["d__epoch001"]["degenerate"] is True
    assert fits["d__epoch000"]["degenerate"] is False

    rec = next(r for r in result["records"] if r.name == "d__epoch001")
    cp = D.load_checkpoint(logits / "d__epoch001.npz")
    expected_err = float(np.mean(np.argmax(cp.test_logits, axis=1) != cp.test_labels))
    assert rec.temperature is None
    assert rec.err == expected_err
    always_class_0 = float(np.mean(cp.test_labels != 0))  # the pre-fix value
    assert rec.err < always_class_0 - 0.2

    fs = result["manifest"]["fit_settings"]
    assert fs["n_degenerate"] == 1
    assert fs["degenerate_checkpoints"] == ["d__epoch001"]


def test_b1_non_degenerate_path_is_unchanged(baseline):
    root, base = baseline
    for rec in base["records"]:
        cp = D.load_checkpoint(root / "logits" / f"{rec.name}.npz")
        probs = C.apply_temperature(cp.test_logits, rec.temperature)
        assert rec.err == E.predict(probs, cp.test_labels).err


# --- B2: every pipeline error is a clean exit code, never a traceback ---------------


def _main(logits, out, aggregation="pooled", warmup="none"):
    # warm-up is pinned to the `none` arm: these fixtures are random-logit
    # traces (err ~ 0.9) and the regressions below are about error mapping,
    # not about the E12 filter, which would otherwise empty the pool.
    return rt.main(["--logits-dir", str(logits), "--out", str(out),
                    "--aggregation", aggregation, "--warmup", warmup, "--quiet"])


def test_b2_constant_err_trace_exits_4_not_traceback(tmp_path, capsys):
    # Test logits only rescaled per epoch: argmax and err are constant in the
    # trace, so per-trace Spearman is undefined.
    logits = tmp_path / "logits"
    _write_trace(logits, trace="flat", seed=3)
    rng = np.random.default_rng(3)
    base = rng.standard_normal((NT, K))
    for e in range(3):
        cp = D.load_checkpoint(logits / f"flat__epoch{e:03d}.npz")
        cp = D.Checkpoint(cp.name, cp.val_logits, cp.val_labels, base * (1.0 + e), cp.test_labels)
        D.save_checkpoint(logits / f"flat__epoch{e:03d}.npz", cp)
    code = _main(logits, tmp_path / "out", aggregation="per_trace_mean")
    err = capsys.readouterr().err
    assert code == rt.EXIT_EVALUATION == 4
    assert "EvaluationError" in err and "constant" in err


@pytest.mark.parametrize(
    "exc",
    [
        E.EvaluationError("e"),
        C.CalibrationError("c"),
        rt.metrics.MetricsError("m"),
        rt.reporting.ReportingError("r"),
    ],
)
def test_b2_each_evaluation_error_maps_to_exit_4(tmp_path, monkeypatch, capsys, exc):
    def boom(*a, **k):
        raise exc

    monkeypatch.setattr(rt, "run", boom)
    tmp_path.joinpath("logits").mkdir()
    assert _main(tmp_path / "logits", tmp_path / "out") == rt.EXIT_EVALUATION
    assert type(exc).__name__ in capsys.readouterr().err


def test_b2_protocol_drift_maps_to_exit_2(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise P.ProtocolDrift("drift")

    monkeypatch.setattr(rt, "run", boom)
    tmp_path.joinpath("logits").mkdir()
    assert _main(tmp_path / "logits", tmp_path / "out") == rt.EXIT_PROTOCOL


def test_b2_unexpected_bugs_are_not_swallowed(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise KeyError("a programming error must still surface")

    monkeypatch.setattr(rt, "run", boom)
    tmp_path.joinpath("logits").mkdir()
    with pytest.raises(KeyError):
        _main(tmp_path / "logits", tmp_path / "out")


# --- B3: the real-data path requires the paper's exact sizes -------------------------


def test_b3_real_path_rejects_non_paper_test_size():
    with pytest.raises(P.UnresolvedDecision, match="5000 test examples; got n_test=2000"):
        P.validate_evaluation_config(n_test=2000, n_classes=100)
    with pytest.raises(P.UnresolvedDecision, match="got n_test=6000"):
        P.validate_evaluation_config(n_test=6000, n_classes=100)


def test_b3_real_path_rejects_non_paper_validation_size():
    with pytest.raises(P.UnresolvedDecision, match="got n_val=2000"):
        P.validate_evaluation_config(n_val=2000)


def test_b3_real_path_still_rejects_non_paper_class_count():
    with pytest.raises(P.UnresolvedDecision, match="100 classes; got n_classes=10"):
        P.validate_evaluation_config(n_classes=10)


def test_b3_synthetic_path_may_use_fixture_sizes():
    P.validate_evaluation_config(n_test=2000, n_val=2000, n_classes=10,
                                 enforce_paper_contract=False)
    with pytest.raises(P.UnresolvedDecision, match="needs at least"):
        P.validate_evaluation_config(n_test=100, enforce_paper_contract=False)


def test_b3_cli_rejects_2000_row_real_checkpoints(tmp_path, capsys):
    logits = tmp_path / "logits"
    rt._synthetic_checkpoints(logits, n_traces=1, epochs=3, k=100, n_val=2000, n_test=2000)
    code = rt.main(["--logits-dir", str(logits), "--out", str(tmp_path / "o"),
                    "--aggregation", "pooled", "--expect-test", "2000",
                    "--expect-val", "2000", "--quiet"])
    assert code == rt.EXIT_PROTOCOL
    assert "got n_test=2000" in capsys.readouterr().err
    # ...and with the default expectations the data check rejects them too.
    code = rt.main(["--logits-dir", str(logits), "--out", str(tmp_path / "o2"),
                    "--aggregation", "pooled", "--quiet"])
    assert code == rt.EXIT_MISSING_ARTIFACTS
    assert "expected 5000" in capsys.readouterr().err


# --- B4: per-trace aggregation reports skipped traces ---------------------------------


def _rec(trace, epoch, x, y):
    return E.CheckpointRecord(f"{trace}{epoch}", trace, epoch, 1.0, float(x), 10, {"M": float(y)}, {})


def test_b4_per_trace_mean_reports_skipped_short_traces():
    recs = ([_rec("A", i, i, i) for i in range(5)]
            + [_rec("B", i, i, -i) for i in range(5)]
            + [_rec("C", i, i, i) for i in range(2)])
    res = E.correlate(recs, "err", "M", aggregation="per_trace_mean")
    assert res.rho == 0.0 and res.units == 2
    assert res.skipped_traces == ("C",)
    assert any("skipped 1 trace(s)" in n and "C" in n for n in res.notes)
    assert res.describe()["skipped_traces"] == ["C"]


def test_b4_no_skips_means_no_skip_note():
    recs = [_rec("A", i, i, i) for i in range(4)] + [_rec("B", i, i, i) for i in range(4)]
    res = E.correlate(recs, "err", "M", aggregation="per_trace_mean")
    assert res.skipped_traces == () and len(res.notes) == 1


def test_b4_all_traces_too_short_names_them():
    recs = [_rec("A", 0, 0, 0), _rec("A", 1, 1, 1), _rec("B", 0, 0, 0), _rec("B", 1, 1, 1)]
    with pytest.raises(E.EvaluationError, match="skipped: A, B"):
        E.correlate(recs, "err", "M", aggregation="per_trace_mean", min_n=3)


def test_b4_skip_note_reaches_correlations_csv(tmp_path):
    from src import reporting as R

    recs = ([_rec("A", i, i, i) for i in range(4)] + [_rec("Z", i, i, i) for i in range(2)])
    row = E.correlate(recs, "err", "M", aggregation="per_trace_mean")
    R.write_correlations_csv(tmp_path / "c.csv", [row])
    assert "skipped 1 trace(s) with fewer than 3 checkpoints: Z" in (tmp_path / "c.csv").read_text()


# --- B5: the approved-decision digest is a stored literal ----------------------------


def _load_protocol_from_source(text, name):
    import sys
    import types

    module = types.ModuleType(name)
    module.__file__ = str(ROOT / "src" / "protocol.py")
    sys.modules[name] = module  # dataclasses resolve their module by name
    try:
        exec(compile(text, module.__file__, "exec"), module.__dict__)
    finally:
        del sys.modules[name]
    return module


def test_b5_digest_is_a_literal_in_the_source():
    import re

    source = (ROOT / "src" / "protocol.py").read_text()
    match = re.search(r'^DECISIONS_SHA256 = "([0-9a-f]{64})"$', source, re.MULTILINE)
    assert match, "DECISIONS_SHA256 must be a 64-hex string literal"
    assert match.group(1) == P.DECISIONS_SHA256 == P.decisions_fingerprint()


@pytest.mark.parametrize(
    "old,new",
    [
        ('"ConfECE = (1/n) sum_B |sum_{i in B}(c_i - z_i)|, fixed bins"',
         '"ConfECE on quantile bins"'),
        ('"LinECE is the norm of the per-bin sum"', '"LinECE is the sum of per-sample norms"'),
        ('"E8": ("approved", "empty bins contribute 0")',
         '"E8": ("approved", "empty bins are dropped")'),
        # E11/E12 joined the pinned set on 2026-12-12; editing them must also drift.
        ('"pooled Spearman is the primary aggregation; per-trace mean kept as sensitivity "',
         '"per-trace mean Spearman is the primary aggregation; pooled kept as sensitivity "'),
        ('"warm-up: drop checkpoints with test classification error above 0.6 "',
         '"warm-up: drop checkpoints with test classification error above 0.5 "'),
        # E13-E16 joined the pinned set on 2026-12-12 (owner's authorisation).
        ('"(B=2000, seed 20261212, per-row generator) is primary; the checkpoint-iid "',
         '"(B=200, seed 20261212, per-row generator) is primary; the checkpoint-iid "'),
        ('"pm_E13^2); table reproduced iff >= 20/24 rows consistent; strict "',
         '"pm_E13^2); table reproduced iff >= 12/24 rows consistent; strict "'),
    ],
)
def test_b5_source_edit_of_an_approved_decision_is_detected(old, new):
    source = (ROOT / "src" / "protocol.py").read_text()
    assert old in source
    edited = _load_protocol_from_source(source.replace(old, new, 1), "protocol_edited")
    with pytest.raises(edited.ProtocolDrift, match="E1-E16 changed"):
        edited.verify_decisions()


def test_b5_unedited_source_verifies():
    source = (ROOT / "src" / "protocol.py").read_text()
    clean = _load_protocol_from_source(source, "protocol_clean")
    assert clean.verify_decisions() == P.DECISIONS_SHA256


# --- B6: manifest records input hashes and is machine-independent ---------------------


def test_b6_manifest_lists_every_input_with_its_file_hash(baseline):
    root, base = baseline
    man = json.loads((root / "out" / "manifest.json").read_text())
    files = sorted((root / "logits").glob("*.npz"))
    assert [i["file"] for i in man["inputs"]] == [f.name for f in files]
    for entry, path in zip(man["inputs"], files):
        assert entry["source_sha256"] == D.sha256_file(path)
        assert len(entry["fingerprint"]) == 64
        assert entry["kept"] is True
        assert (entry["n_val"], entry["n_test"], entry["n_classes"]) == (NV, NT, K)
    assert len(man["inputs_sha256"]) == 64


def test_b6_manifest_has_no_absolute_paths(baseline):
    root, _ = baseline
    text = (root / "out" / "manifest.json").read_text()
    assert str(root) not in text
    assert json.loads(text)["logits_dir_name"] == "logits"
    assert "logits_dir" not in json.loads(text)


def test_b6_same_inputs_in_different_directories_give_identical_outputs(tmp_path, baseline):
    import shutil

    root, base = baseline
    moved = tmp_path / "elsewhere" / "logits"
    shutil.copytree(root / "logits", moved)
    other = _run(moved, tmp_path / "out")
    assert other["outputs"]["content_sha256"] == base["outputs"]["content_sha256"]
    for f in ("manifest.json", "metrics.csv", "correlations.csv"):
        assert (tmp_path / "out" / f).read_bytes() == (root / "out" / f).read_bytes()


def test_b6_changed_input_changes_the_input_digest(tmp_path, baseline):
    import shutil

    root, base = baseline
    logits = tmp_path / "logits"
    shutil.copytree(root / "logits", logits)
    cp = D.load_checkpoint(logits / "a__epoch000.npz")
    labels = cp.test_labels.copy()
    labels[0] = (labels[0] + 1) % K
    D.save_checkpoint(logits / "a__epoch000.npz",
                      D.Checkpoint(cp.name, cp.val_logits, cp.val_labels, cp.test_logits, labels))
    other = _run(logits, tmp_path / "out")
    assert other["manifest"]["inputs_sha256"] != base["manifest"]["inputs_sha256"]


def test_b6_warmup_dropped_inputs_are_listed_as_not_kept(tmp_path, baseline):
    root, _ = baseline
    res = _run(root / "logits", tmp_path / "out", warmup=P.warmup_drop_first(1))
    kept = {i["name"]: i["kept"] for i in res["manifest"]["inputs"]}
    assert kept["a__epoch000"] is False and kept["a__epoch001"] is True
    assert res["manifest"]["n_checkpoints_kept"] == sum(kept.values())


# --- E9 as approved: |f'| < 1e-8, log T, Brent cross-check ----------------------------


def _hard_val(seed=0, scale=3.0, shift=2.0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, K, NV)
    z = rng.standard_normal((NV, K)) * scale
    z[np.arange(NV), y] += shift
    return z.astype(np.float32), y


@pytest.mark.parametrize("seed,scale,shift", [(0, 3.0, 2.0), (1, 0.7, 4.0), (2, 5.0, 6.0), (3, 1.5, 1.0)])
def test_e9_converged_means_gradient_below_1e_8(seed, scale, shift):
    z, y = _hard_val(seed, scale, shift)
    fit = C.fit_temperature(z, y)
    assert fit.converged is True
    assert fit.grad_abs <= 1e-8
    assert fit.gtol == 1e-8


def test_e9_converged_flag_has_no_slack():
    # Force an early stop: a fit that ends with |f'| > gtol must not be "converged",
    # even when |f'| is below the old 1e-6 slack.
    z, y = _hard_val()
    fit = C.fit_temperature(z, y, maxiter=1)
    assert fit.grad_abs > fit.gtol
    assert fit.converged is False
    loose = C.fit_temperature(z, y, gtol=1e-3)
    assert loose.grad_abs > 1e-8
    assert C.fit_temperature(z, y, gtol=1e-3).converged == (loose.grad_abs <= 1e-3)


def test_e9_log_temperature_is_reported():
    z, y = _hard_val()
    fit = C.fit_temperature(z, y)
    assert fit.log_temperature == pytest.approx(np.log(fit.temperature), abs=0)
    assert fit.describe()["log_temperature"] == fit.log_temperature


def test_e9_brent_cross_check_agrees_with_lbfgs():
    z, y = _hard_val()
    fit = C.fit_temperature(z, y)
    assert fit.cross_check_agrees is True
    assert fit.brent_beta == pytest.approx(fit.beta, rel=1e-6)


def test_e9_degenerate_fit_has_no_cross_check():
    rng = np.random.default_rng(4)
    z = rng.standard_normal((500, 5))
    fit = C.fit_temperature(z, z.argmin(axis=1))
    assert fit.degenerate and fit.log_temperature is None
    assert fit.brent_beta is None and fit.cross_check_agrees is None


def test_e9_manifest_records_every_fit(baseline):
    _, base = baseline
    man = base["manifest"]
    assert [f["name"] for f in man["temperature_fits"]] == [r.name for r in base["records"]]
    assert all(f["converged"] and f["cross_check_agrees"] for f in man["temperature_fits"])
    assert man["fit_settings"]["n_cross_check_disagree"] == 0
    assert man["fit_settings"]["n_not_converged"] == 0


def test_e9_success_with_gradient_between_1e_8_and_1e_6_is_not_converged(monkeypatch):
    # Pins the removal of the old max(gtol, 1e-6) slack: an optimiser that
    # reports success at |f'| ~ 1e-7 must yield converged=False.
    from types import SimpleNamespace

    z, y = _hard_val()
    zz, yy = np.asarray(z, dtype=np.float64), np.asarray(y)
    best = C.fit_temperature(z, y).beta
    h = C._nll_and_grad(best + 1e-3, zz, yy)[1] / 1e-3  # curvature estimate
    off = best + 1e-7 / h
    g_off = abs(C._nll_and_grad(off, zz, yy)[1])
    assert 1e-8 < g_off < 1e-6

    monkeypatch.setattr(
        C, "minimize",
        lambda *a, **k: SimpleNamespace(x=np.array([off]), success=True, nit=3),
    )
    fit = C.fit_temperature(z, y)
    assert fit.beta == off
    assert fit.converged is False
