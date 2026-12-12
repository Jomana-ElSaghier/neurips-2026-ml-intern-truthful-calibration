"""Tests for paper constants, the metric grid and the unresolved-decision gate."""

import json

import pytest

from src import protocol as P
from src.evaluation import CheckpointRecord

# --- constants --------------------------------------------------------------


def test_paper_constants():
    assert P.PAPER["n_test"] == 5000
    assert P.PAPER["n_val"] == 5000
    assert P.PAPER["n_classes"] == 100
    assert P.PAPER["split_seed"] == 42
    assert P.PAPER["within_traces"] == 40
    assert P.PAPER["epochs"] == 100
    assert P.PAPER["bin_counts"] == (5, 20, 2000)
    assert len(P.PAPER["architectures"]) == 9


def test_metric_specs_are_table1_columns():
    assert len(P.METRIC_SPECS) == 12
    assert P.METRIC_SPECS["ConfECE(fix,5)"][1] == "fixed"
    assert P.METRIC_SPECS["ConfCE(qua,5)"][1] == "quantile"
    assert P.METRIC_SPECS["ConfCEcorr(qua,5)"][1] == "quantile"
    assert P.METRIC_SPECS["LinCEcw(qua,5)"][1] == "quantile"
    for name in P.METRIC_SPECS:
        assert P.METRIC_SPECS[name][2] in (5, 20, 2000)


def test_reference_table_has_twenty_four_rows():
    assert len(P.TABLE1_WITHIN) == 24
    assert len(P.TABLE1_PAIRS) == 24
    for (rho, pm) in P.TABLE1_WITHIN.values():
        assert -1.0 <= rho <= 1.0 and pm >= 0.0
    assert P.TABLE1_WITHIN[("err", "LinCEcw(qua,5)")] == (0.884, 0.007)
    assert P.TABLE1_WITHIN[("ConfECE(fix,2000)", "ConfECE(fix,20)")] == (-0.006, 0.033)
    assert P.TABLE1_WITHIN[("err", "ConfCEcorr(qua,2000)")] == (0.998, 0.000)


def test_decision_status_covers_e1_to_e16():
    assert set(P.DECISION_STATUS) == {f"E{i}" for i in range(1, 17)}
    approved = {k for k, v in P.DECISION_STATUS.items() if v[0] == "approved"}
    unresolved = {k for k, v in P.DECISION_STATUS.items() if v[0] == "unresolved"}
    # E1-E10 approved 2026-12-10; E11 (pooled), E12 (err <= 0.6) and E13-E16
    # approved 2026-12-12 as project conventions (owner's authorisation).
    assert approved == {f"E{i}" for i in range(1, 17)}
    assert unresolved == set()


def test_e1_e12_subset_is_unchanged_by_the_e13_e16_approval():
    import hashlib

    sub = {k: v for k, v in P.APPROVED_DECISIONS.items() if int(k[1:]) <= 12}
    digest = hashlib.sha256(json.dumps(sub, sort_keys=True).encode()).hexdigest()
    assert digest == P.E1_E12_SHA256 == "e456be51cee7f20a4062ca5020085168fa720019a6cc6830b29fbcda83d1d8c4"


@pytest.mark.parametrize("e_id,needle", [("E13", "trace-cluster bootstrap"),
                                         ("E14", "C3 identity"),
                                         ("E15", "partial Spearman"),
                                         ("E16", "post hoc")])
def test_e13_e16_texts_name_the_approved_choice(e_id, needle):
    status, text = P.DECISION_STATUS[e_id]
    assert status == "approved" and needle in text


# --- guards -----------------------------------------------------------------


def test_bin_kind_guard_rejects_the_table1_swap():
    P.assert_bin_kind("ConfECE(fix,5)", "fixed")
    P.assert_bin_kind("ConfCE(qua,5)", "quantile")
    with pytest.raises(P.UnresolvedDecision, match="defined on fixed"):
        P.assert_bin_kind("ConfECE(fix,5)", "quantile")
    with pytest.raises(P.UnresolvedDecision, match="defined on quantile"):
        P.assert_bin_kind("ConfCE(qua,5)", "fixed")


def test_unknown_metric_rejected():
    with pytest.raises(P.UnresolvedDecision, match="unknown metric"):
        P.assert_bin_kind("LinECE(fix,5)", "fixed")


# --- config gate -------------------------------------------------------------


def test_require_raises_with_decision_ids():
    # The approved E11/E12 defaults satisfy the gate ...
    P.ProtocolConfig().require("aggregation", "warmup")
    # ... but clearing them explicitly must still be refused, naming the ids.
    cfg = P.ProtocolConfig(aggregation=None, warmup=None)
    with pytest.raises(P.UnresolvedDecision) as err:
        cfg.require("aggregation", "warmup")
    msg = str(err.value)
    assert "E11" in msg and "E12" in msg
    assert "unresolved protocol decisions" in msg


def test_default_config_carries_the_approved_e11_e12_values():
    cfg = P.ProtocolConfig()
    assert cfg.aggregation == "pooled"
    assert cfg.warmup.kind == "err_threshold"
    assert cfg.warmup.max_err == P.WARMUP_THRESHOLD == 0.6
    assert cfg.uncertainty == "trace_cluster_bootstrap" == P.UNCERTAINTY_METHODS[0]
    assert cfg.warmup.keep_record(0.60) and cfg.warmup.keep_record(0.59)
    assert not cfg.warmup.keep_record(0.61)
    assert P.warmup_none().keep_record(0.99)


def test_require_passes_when_set():
    cfg = P.ProtocolConfig(aggregation="pooled", warmup=P.warmup_none())
    cfg.require("aggregation", "warmup")


def test_validate_values_rejects_unknown_aggregation():
    with pytest.raises(P.UnresolvedDecision, match="aggregation"):
        P.ProtocolConfig(aggregation="mean").validate_values()


def test_validate_values_rejects_changed_bin_counts():
    with pytest.raises(P.UnresolvedDecision, match="bin counts"):
        P.ProtocolConfig(aggregation="pooled", bin_counts=(5, 20)).validate_values()


def test_validate_values_rejects_unknown_tie_policy():
    with pytest.raises(P.UnresolvedDecision, match="tie_policy"):
        P.ProtocolConfig(aggregation="pooled", tie_policy="first").validate_values()


def test_config_describe_roundtrips_through_json():
    cfg = P.ProtocolConfig(aggregation="pooled", warmup=P.warmup_drop_first(3), seed=1)
    desc = json.loads(json.dumps(cfg.describe()))
    assert desc["aggregation"] == "pooled"
    assert desc["warmup"]["drop_first"] == 3
    assert desc["uncertainty"] == "trace_cluster_bootstrap"


# --- warm-up policies -------------------------------------------------------


def test_warmup_none_keeps_everything_and_is_flagged():
    pol = P.warmup_none()
    assert pol.keep(0, 0) and pol.keep(99, 99)
    assert pol.describe()["is_assumption"] is True


def test_warmup_drop_first_boundary():
    pol = P.warmup_drop_first(5)
    assert not pol.keep(4, 4)
    assert pol.keep(5, 5)
    assert pol.drop_first == 5


def test_warmup_drop_first_rejects_negative():
    with pytest.raises(P.UnresolvedDecision):
        P.warmup_drop_first(-1)


# --- E1-E16 drift detection --------------------------------------------------


def test_decisions_fingerprint_matches_its_literal():
    assert P.decisions_fingerprint() == P.DECISIONS_SHA256
    assert P.verify_decisions() == P.DECISIONS_SHA256


def test_verify_decisions_detects_an_edited_decision(monkeypatch):
    mutated = dict(P.APPROVED_DECISIONS)
    mutated["E10"] = "LinECE is the sum of per-sample norms"  # the Stage 1 error
    monkeypatch.setattr(P, "APPROVED_DECISIONS", mutated, raising=False)
    with pytest.raises(P.ProtocolDrift, match="E1-E16 changed"):
        P.verify_decisions()


@pytest.mark.parametrize("e_id", ["E11", "E12", "E13", "E14", "E15", "E16"])
def test_verify_decisions_detects_an_edited_e11_or_e12(monkeypatch, e_id):
    mutated = dict(P.APPROVED_DECISIONS)
    mutated[e_id] = mutated[e_id] + " (edited)"
    monkeypatch.setattr(P, "APPROVED_DECISIONS", mutated, raising=False)
    with pytest.raises(P.ProtocolDrift, match="E1-E16 changed"):
        P.verify_decisions()


def test_approved_and_unresolved_partition_e1_to_e16():
    assert set(P.APPROVED_DECISIONS) | set(P.UNRESOLVED_DECISIONS) == {
        f"E{i}" for i in range(1, 17)
    }
    assert not set(P.APPROVED_DECISIONS) & set(P.UNRESOLVED_DECISIONS)


# --- metric grid verification ------------------------------------------------


def test_verify_metric_grid_accepts_the_default_grid():
    P.verify_metric_grid()
    P.verify_metric_grid(P.METRIC_SPECS)


def test_verify_metric_grid_rejects_the_confece_quantile_swap():
    bad = dict(P.METRIC_SPECS)
    bad["ConfECE(fix,5)"] = ("confece", "quantile", 5)
    with pytest.raises(P.UnresolvedDecision, match="must use fixed"):
        P.verify_metric_grid(bad)


def test_verify_metric_grid_rejects_a_missing_bin_count():
    bad = {k: v for k, v in P.METRIC_SPECS.items() if k != "ConfCE(qua,20)"}
    with pytest.raises(P.UnresolvedDecision, match="12 metric columns"):
        P.verify_metric_grid(bad)


def test_verify_metric_grid_rejects_unknown_family_name():
    bad = dict(P.METRIC_SPECS)
    bad["LinECE(fix,5)"] = bad.pop("ConfECE(fix,5)")
    with pytest.raises(P.UnresolvedDecision, match="unknown metric family"):
        P.verify_metric_grid(bad)


def test_verify_metric_grid_rejects_name_spec_disagreement():
    bad = dict(P.METRIC_SPECS)
    bad["ConfCE(qua,5)"] = ("confce", "quantile", 20)
    with pytest.raises(P.UnresolvedDecision, match="encodes m=5"):
        P.verify_metric_grid(bad)


def test_validate_evaluation_config_accepts_defaults():
    P.validate_evaluation_config()
    P.validate_evaluation_config(P.METRIC_SPECS, n_test=5000, n_classes=100)


def test_validate_evaluation_config_rejects_non_table1_metric():
    with pytest.raises(P.UnresolvedDecision, match="not a Table 1 column"):
        P.validate_evaluation_config({"LinECE(fix,5)": ("confece", "fixed", 5)})


def test_validate_evaluation_config_rejects_small_test_split():
    with pytest.raises(P.UnresolvedDecision, match="needs at least"):
        P.validate_evaluation_config(n_test=100)


# --- record metadata validation ----------------------------------------------


def _rec(name="c", trace="t", epoch=0, err=0.1, values=None, n=5000):
    return CheckpointRecord(
        name,
        trace,
        epoch,
        1.0,
        err,
        n,
        {"ConfCE(qua,5)": 0.01} if values is None else values,
        {},
    )


def test_validate_records_accepts_a_normal_pool():
    recs = [_rec(f"c{i}", "a", i) for i in range(3)] + [_rec("d", "b", 0)]
    assert P.validate_records(recs, max_traces=40) == 4


def test_validate_records_rejects_duplicate_identity():
    with pytest.raises(P.UnresolvedDecision, match="duplicate checkpoint"):
        P.validate_records([_rec("c1", "a", 3), _rec("c2", "a", 3)])


@pytest.mark.parametrize("epoch", [-1, 101, 1000])
def test_validate_records_rejects_out_of_range_epoch(epoch):
    with pytest.raises(P.UnresolvedDecision, match="expected 0..100"):
        P.validate_records([_rec("c", "a", epoch)])


def test_validate_records_accepts_both_epoch_bases():
    assert P.validate_records([_rec("z", "a", 0), _rec("o", "a", 1)]) == 2
    assert P.validate_records([_rec("h", "a", 100)]) == 1


def test_validate_records_rejects_bad_err_and_n():
    with pytest.raises(P.UnresolvedDecision, match=r"outside \[0, 1\]"):
        P.validate_records([_rec("c", "a", 0, err=1.2)])
    with pytest.raises(P.UnresolvedDecision, match="n=0"):
        P.validate_records([_rec("c", "a", 0, n=0)])


def test_validate_records_rejects_undefined_and_nonfinite_metrics():
    with pytest.raises(P.UnresolvedDecision, match="undefined metric"):
        P.validate_records([_rec("c", "a", 0, values={"ConfCE(qua,5)": None})])
    with pytest.raises(P.UnresolvedDecision, match="non-finite"):
        P.validate_records([_rec("c", "a", 0, values={"ConfCE(qua,5)": float("nan")})])


def test_validate_records_requires_trace_when_asked():
    with pytest.raises(P.UnresolvedDecision, match="no trace label"):
        P.validate_records([_rec("c", None, 0)], require_trace=True)


def test_validate_records_enforces_pool_caps():
    recs = [_rec(f"c{i}", "a", i) for i in range(4)] + [_rec("d", "b", 0)]
    with pytest.raises(P.UnresolvedDecision, match="exceeds the paper"):
        P.validate_records(recs, max_traces=1)
    with pytest.raises(P.UnresolvedDecision, match="exceeds the allowed"):
        P.validate_records(recs, max_checkpoints=2)


def test_validate_records_rejects_empty_pool():
    with pytest.raises(P.UnresolvedDecision, match="no checkpoints"):
        P.validate_records([])


# --- E13 uncertainty: only approved methods; drivers write point estimates ---


def test_unapproved_uncertainty_method_is_refused():
    cfg = P.ProtocolConfig(aggregation="pooled", uncertainty="bootstrap")
    with pytest.raises(P.UnresolvedDecision, match="E13"):
        cfg.validate_values()


@pytest.mark.parametrize("method", ["trace_cluster_bootstrap", "checkpoint_bootstrap", None])
def test_approved_uncertainty_methods_validate(method):
    P.ProtocolConfig(aggregation="pooled", uncertainty=method).validate_values()


def test_drivers_must_pass_uncertainty_none():
    with pytest.raises(P.UnresolvedDecision, match="point estimates"):
        P.ProtocolConfig().assert_uncertainty_disabled()
    cfg = P.ProtocolConfig(aggregation="pooled", uncertainty=None)
    cfg.assert_uncertainty_disabled()
    assert cfg.describe()["uncertainty"] is None


def test_require_treats_missing_uncertainty_as_unresolved():
    P.ProtocolConfig().require("uncertainty")
    with pytest.raises(P.UnresolvedDecision, match="E13"):
        P.ProtocolConfig(uncertainty=None).require("uncertainty")


# --- assumption registry -----------------------------------------------------


def test_assumption_registry_is_well_formed_and_json_safe():
    P.verify_assumptions()
    records = P.assumption_records()
    assert len(records) >= 10
    assert len({r["id"] for r in records}) == len(records)
    assert all(r["status"] in {"approved", "assumption", "unresolved"} for r in records)
    assert json.loads(json.dumps(records)) == records


def test_assumptions_pin_the_known_unknowns():
    unresolved = {r["id"] for r in P.ASSUMPTIONS if r["status"] == "unresolved"}
    # E1-E16 are all approved; the only open items are Stage 2 questions that
    # are not E-decisions (figure x-axis, pool composition).
    assert unresolved == {"U-XAXIS", "U-POOL-COMPOSITION"}


def test_e11_to_e16_are_approved_entries_not_open_questions():
    by_id = {r["id"]: r for r in P.ASSUMPTIONS}
    for e_id in ("E11", "E12", "E13", "E14", "E15", "E16"):
        assert by_id[e_id]["status"] == "approved"
    for u_id in ("U-POOLING", "U-WARMUP", "U-UNCERTAINTY", "U-VALIDATION-GATES",
                 "U-SECONDARY", "U-THRESHOLDS"):
        assert u_id not in by_id


def test_assumption_records_are_copies():
    first = P.assumption_records()
    first[0]["text"] = "tampered"
    assert P.assumption_records()[0]["text"] != "tampered"


def test_verify_assumptions_detects_duplicate_ids(monkeypatch):
    broken = P.ASSUMPTIONS + (
        {"id": "A-SPLIT-RNG", "status": "assumption", "text": "dup"},
    )
    monkeypatch.setattr(P, "ASSUMPTIONS", broken)
    with pytest.raises(P.ProtocolDrift, match="unique"):
        P.verify_assumptions()


@pytest.mark.parametrize(
    "u_id,e_id",
    [
        ("U-UNCERTAINTY", "E13"),
        ("U-VALIDATION-GATES", "E14"),
        ("U-SECONDARY", "E15"),
        ("U-THRESHOLDS", "E16"),
    ],
)
def test_verify_assumptions_detects_a_reopened_decision_without_its_question(monkeypatch, u_id, e_id):
    # If a decision is ever set back to unresolved, its open question must be
    # registered too; the gate and the registry may not disagree.
    monkeypatch.setattr(P, "UNRESOLVED_DECISIONS", {e_id: "reopened"})
    with pytest.raises(P.ProtocolDrift, match=f"E13-E16.*{e_id}"):
        P.verify_assumptions()
    fixed = P.ASSUMPTIONS + ({"id": u_id, "status": "unresolved", "text": "reopened"},)
    monkeypatch.setattr(P, "ASSUMPTIONS", fixed)
    with pytest.raises(P.ProtocolDrift, match="still listed as open"):
        P.verify_assumptions()  # it is also still approved in APPROVED_DECISIONS


@pytest.mark.parametrize("e_id", ["E11", "E12", "E13", "E14", "E15", "E16"])
def test_verify_assumptions_detects_a_missing_approved_entry(monkeypatch, e_id):
    broken = tuple(a for a in P.ASSUMPTIONS if a["id"] != e_id)
    monkeypatch.setattr(P, "ASSUMPTIONS", broken)
    with pytest.raises(P.ProtocolDrift, match=f"E11-E16.*{e_id}"):
        P.verify_assumptions()


def test_verify_assumptions_detects_an_approved_decision_listed_as_open(monkeypatch):
    stale = P.ASSUMPTIONS + ({"id": "U-THRESHOLDS", "status": "unresolved", "text": "stale"},)
    monkeypatch.setattr(P, "ASSUMPTIONS", stale)
    with pytest.raises(P.ProtocolDrift, match="still listed as open"):
        P.verify_assumptions()


@pytest.mark.parametrize("bad", [True, False, 3.0, "3", None.__class__])
def test_validate_records_rejects_non_integer_epoch_types(bad):
    # bool is an int subclass in Python; it must still be rejected, not silently
    # read as epoch 0 or 1.
    with pytest.raises(P.UnresolvedDecision, match="non-integer epoch"):
        P.validate_records([_rec("c", "t", bad)])


def test_validate_records_accepts_numpy_integer_epochs():
    import numpy as np

    recs = [
        _rec(f"c{i}", "t", np.int64(i), err=0.2, values={"m": 0.1})
        for i in range(3)
    ]
    assert P.validate_records(recs) == 3
