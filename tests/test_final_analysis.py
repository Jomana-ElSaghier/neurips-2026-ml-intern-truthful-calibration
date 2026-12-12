"""Smoke and consistency tests for experiments/final_analysis.py (Stage 10)."""

import csv
import json

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from experiments import final_analysis as FA  # noqa: E402
from src import evaluation as E  # noqa: E402
from src import protocol as P  # noqa: E402


def _write_metrics(path, n_traces=6, epochs=20, seed=0):
    rng = np.random.default_rng(seed)
    cols = ["name", "trace", "epoch", "temperature", "err", "n", *sorted(P.METRIC_SPECS)]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for t in range(n_traces):
            for e in range(1, epochs + 1):
                err = min(0.97, 0.9 - 0.6 * (e / epochs) + 0.01 * t + rng.normal(0, 0.01))
                vals = {k: abs(rng.normal(err, 0.1)) * 1e-3 for k in P.METRIC_SPECS}
                # keep the C3 identity so the fixture looks like real output
                for m in P.PAPER["bin_counts"]:
                    vals[f"ConfCEcorr(qua,{m})"] = vals[f"ConfCE(qua,{m})"] + err / 5000
                w.writerow([f"t{t}__epoch{e:03d}", f"t{t}", e, 1.5, repr(err), 5000,
                            *[repr(vals[k]) for k in sorted(P.METRIC_SPECS)]])


def test_final_analysis_runs_and_arms_are_row_filters(tmp_path):
    metrics = tmp_path / "metrics.csv"
    _write_metrics(metrics)
    out = tmp_path / "out"
    assert FA.main(["--metrics", str(metrics), "--out", str(out), "--n-boot", "20",
                    "--allow-unpinned-input"]) == 0
    for name in ("arms_correlations.csv", "arms_summary.csv", "table1_comparison.csv",
                 "e13_candidates.csv", "e13_summary.json", "analysis_manifest.json"):
        assert (out / name).is_file()
    recs = FA.load_records(metrics)
    kept = [r for r in recs if r.err <= 0.6]
    with open(out / "arms_correlations.csv") as fh:
        rows = [r for r in csv.DictReader(fh) if r["arm"] == "primary_pooled_err0.60"]
    assert len(rows) == 24
    for row, (a, b) in zip(rows, P.TABLE1_PAIRS):
        assert int(row["n"]) == len(kept)
        assert float(row["rho"]) == E.correlate(kept, a, b, aggregation="pooled").rho
    man = json.loads((out / "analysis_manifest.json").read_text())
    assert man["primary_protocol"]["warmup"]["max_err"] == 0.6
    assert man["uncertainty_in_primary_table"]["method"] == "trace_cluster_bootstrap"
    assert man["unresolved_decisions"] == []
    verdict = json.loads((out / "e16_verdict.json").read_text())
    assert verdict["quantitative_verdict"] in ("REPRODUCED", "NOT REPRODUCED")
    with open(out / "table1_comparison.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert sum(r["e16_row_status"] == "PASS" for r in rows) == verdict["rows_consistent"]
    assert man["decisions_sha256"] == P.DECISIONS_SHA256


def test_final_analysis_refuses_an_unpinned_input(tmp_path):
    metrics = tmp_path / "metrics.csv"
    _write_metrics(metrics)
    with pytest.raises(SystemExit, match="not the published"):
        FA.main(["--metrics", str(metrics), "--out", str(tmp_path / "o")])


def test_fisher_feasibility_recovers_a_known_n():
    rhos = [0.0, 0.3, 0.6, 0.9, -0.2]
    pairs = [(r, round(1.96 * (1 - r * r) / np.sqrt(3500 - 3), 3)) for r in rhos]
    ns = FA.feasible_n(pairs, FA.FORMULAS["fisher_delta"])
    assert ns.min() <= 3500 <= ns.max()
