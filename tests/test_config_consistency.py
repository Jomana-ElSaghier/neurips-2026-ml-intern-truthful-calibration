"""configs/*.yaml are human-readable mirrors of the code; keep them in sync.

No module reads these files, so nothing else would notice them drifting (the
Stage 6 audit found 13 of 24 Table 1 rows and wrong temperature settings).
"""

from pathlib import Path

import yaml

from src import calibration as C
from src import evaluation as E
from src import metrics as M
from src import protocol as P

ROOT = Path(__file__).resolve().parents[1]
TABLE1 = yaml.safe_load((ROOT / "configs" / "table1.yaml").read_text())
PROTO = yaml.safe_load((ROOT / "configs" / "protocol.yaml").read_text())


def test_table1_yaml_mirrors_all_24_reference_rows_in_order():
    rows = TABLE1["rows"]
    assert len(rows) == 24
    assert [(r["a"], r["b"]) for r in rows] == list(P.TABLE1_PAIRS)
    for r in rows:
        assert (r["paper_rho"], r["paper_pm"]) == P.TABLE1_WITHIN[(r["a"], r["b"])]
    assert len({r["id"] for r in rows}) == 24


def test_table1_yaml_names_are_metric_spec_keys():
    allowed = {"err", *P.METRIC_SPECS}
    assert all(r["a"] in allowed and r["b"] in allowed for r in TABLE1["rows"])


def test_protocol_yaml_bins_and_kinds_match_code():
    d = PROTO["decisions"]
    assert d["E1"]["bins"] == "fixed" and d["E2"]["bins"] == "quantile"
    for name, (family, kind, m) in P.METRIC_SPECS.items():
        if family == "confece":
            assert kind == d["E1"]["bins"]
        if family == "confce":
            assert kind == d["E2"]["bins"]
    assert d["E4"]["quantile_ties"]["policy"] == "seeded_uniform"
    assert tuple(P.PAPER["bin_counts"]) == M.TABLE1_BIN_COUNTS == E.DEFAULT_BIN_COUNTS


def test_protocol_yaml_temperature_settings_match_calibration():
    t = PROTO["decisions"]["E9"]["temperature"]
    assert tuple(t["bounds_beta"]) == C.DEFAULT_BETA_BOUNDS
    assert t["gtol"] == C.DEFAULT_GTOL
    assert t["optimizer"] == "L-BFGS-B"
    assert t["cross_check"] == "brent_root_of_gradient"
    assert t["report_log_T"] is True
    import inspect

    params = inspect.signature(C.fit_temperature).parameters
    assert params["maxiter"].default == t["maxiter"]


def test_protocol_yaml_open_decisions_match_code():
    # E11/E12 approved 2026-12-12 as team conventions; their history stays in the yaml.
    d = PROTO["decisions"]
    assert d["E11"]["status"] == d["E12"]["status"] == "approved"
    assert str(d["E11"]["approved_on"]) == str(d["E12"]["approved_on"]) == "2026-12-12"
    assert d["E11"]["aggregation"] == P.ProtocolConfig().aggregation == "pooled"
    assert d["E11"]["label"] == d["E12"]["label"] == "team_convention"
    for e_id in ("E11", "E12"):
        assert d[e_id]["provenance"] and d[e_id]["rationale"] and d[e_id]["history"]
    w = d["E12"]["warmup"]
    assert w["kind"] == P.ProtocolConfig().warmup.kind == "err_threshold"
    assert w["max_err"] == P.ProtocolConfig().warmup.max_err == P.WARMUP_THRESHOLD
    assert PROTO["pooling"]["default"] == "pooled"
    assert tuple(PROTO["pooling"]["options"]) == E.AGGREGATIONS
    assert PROTO["pooling"]["asserted"] is False
    assert PROTO["warmup"]["default"] == P.DEFAULT_WARMUP_SPEC
    assert P.UNRESOLVED_DECISIONS == {}


def test_protocol_yaml_e13_to_e16_match_code():
    from src import uncertainty as U

    d = PROTO["decisions"]
    for e_id in ("E13", "E14", "E15", "E16"):
        assert d[e_id]["status"] == "approved", e_id
        assert str(d[e_id]["approved_on"]) == "2026-12-12"
        assert d[e_id]["label"].startswith("project_convention")
        assert d[e_id]["rationale"] and d[e_id]["evidence"] and d[e_id]["alternatives"]
        assert P.DECISION_STATUS[e_id][0] == "approved"
    assert d["E16"]["label"] == "project_convention_post_hoc"
    u = d["E13"]["uncertainty"]
    assert u["primary"] == U.PRIMARY_METHOD == P.ProtocolConfig().uncertainty
    assert u["sensitivity"] == "checkpoint_bootstrap"
    assert (u["z"], u["n_boot"], u["seed"]) == (U.Z, U.N_BOOT, U.BOOT_SEED)
    assert tuple(PROTO["uncertainty"]["methods"]) == P.UNCERTAINTY_METHODS == U.METHODS
    g = d["E14"]["gates"]
    assert g["c3_rel_tol"] == 1e-9 and g["c7_violations"] == 0
    assert g["temperature_gtol"] == C.DEFAULT_GTOL
    r = d["E16"]["rule"]
    assert r["rows_needed"] == 20 and r["of"] == 24
    assert PROTO["decisions_digest"] == P.DECISIONS_SHA256


def test_protocol_yaml_real_data_contract_matches_paper_constants():
    c = PROTO["real_data_contract"]
    assert (c["n_classes"], c["n_val"], c["n_test"]) == (
        P.PAPER["n_classes"], P.PAPER["n_val"], P.PAPER["n_test"]
    )


def test_protocol_yaml_exit_codes_match_cli():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "rt_cfg", ROOT / "experiments" / "reproduce_table1.py"
    )
    rt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rt)
    codes = PROTO["exit_codes"]
    assert (codes["ok"], codes["protocol"], codes["missing_artifacts"], codes["evaluation"]) == (
        rt.EXIT_OK, rt.EXIT_PROTOCOL, rt.EXIT_MISSING_ARTIFACTS, rt.EXIT_EVALUATION
    )
