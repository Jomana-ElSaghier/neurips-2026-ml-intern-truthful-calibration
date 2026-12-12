"""Leakage audit: the approved E12 warm-up filter selects checkpoints by TEST error.

This prepares, separately and without replacing anything published, the same
Table 1 analysis with the warm-up filter applied to VALIDATION error instead,
so that no test label influences which checkpoints are pooled. Metrics,
temperature fits, aggregation (E11), the threshold value 0.60, E13 uncertainty
and the E16 rule are unchanged; only the split the filter reads changes.

Inputs:
  --metrics     published Stage 8 per-checkpoint metrics (test split; pinned blob)
  --val-err     output of experiments/compute_validation_error.py
  --manifest    logits_manifest_v3.json (sha256 cross-check)
Outputs (--out, default results/final/leakage_correction/):
  table1_comparison_valfilter.csv, arms_valfilter.csv, selection_overlap.json,
  summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.final_analysis import (  # noqa: E402
    EXPECTED_BLOB, _write_csv, agreement, bootstrap_sd, file_hashes, load_records,
)
from src import evaluation, protocol  # noqa: E402

THRESHOLDS = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--val-err", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "final" / "leakage_correction")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    protocol.verify_decisions()
    h = file_hashes(a.metrics)
    if h["git_blob_sha1"] != EXPECTED_BLOB:
        raise SystemExit("metrics.csv is not the published Stage 8 file")
    recs = load_records(a.metrics)
    with open(a.val_err, newline="") as fh:
        val = {r["name"]: r for r in csv.DictReader(fh)}
    man = {r["name"][:-4]: r["sha256"] for r in json.loads(a.manifest.read_text())["records"]}
    # integrity: every checkpoint present once, file hashes equal the manifest,
    # and the independently recomputed test error equals the published err.
    assert set(val) == {r.name for r in recs} and len(val) == 4000
    assert all(val[n]["source_sha256"] == man[n] for n in val)
    # err_of computes mean(r != y); the pipeline computes 1 - mean(z): equal up to rounding
    test_err_mismatch = sum(1 for r in recs if abs(float(val[r.name]["test_err_check"]) - r.err) > 1e-12)
    assert test_err_mismatch == 0, test_err_mismatch
    assert all(int(val[n]["val_n"]) == 5000 for n in val)
    verr = {n: float(v["val_err"]) for n, v in val.items()}
    # rounding cannot move a checkpoint across the 0.60 line unless it sits within 1e-12 of it
    near = [n for n, e in verr.items() if abs(e - 0.6) < 1e-9] + [r.name for r in recs if abs(r.err - 0.6) < 1e-9]

    a.out.mkdir(parents=True, exist_ok=True)
    rows, summaries = [], []
    arms = {}
    for t in THRESHOLDS:
        for split in ("test", "validation"):
            kept = [r for r in recs if (r.err if split == "test" else verr[r.name]) <= t]
            cors = [evaluation.correlate(kept, x, y, aggregation="pooled") for x, y in protocol.TABLE1_PAIRS]
            name = f"pooled_{split}err{t:.2f}"
            arms[name] = (kept, cors)
            summaries.append({"arm": name, "filter_split": split, "max_err": t, "n_checkpoints": len(kept),
                              "traces": len({r.trace for r in kept}), **agreement([c.rho for c in cors])})
            for (x, y), c in zip(protocol.TABLE1_PAIRS, cors):
                rows.append({"arm": name, "a": x, "b": y, "rho": c.rho, "n": c.n})
    _write_csv(a.out / "arms_valfilter.csv", rows)
    _write_csv(a.out / "arms_valfilter_summary.csv", summaries)

    kept_v, cors_v = arms["pooled_validationerr0.60"]
    kept_t, cors_t = arms["pooled_testerr0.60"]
    sv, st = {r.name for r in kept_v}, {r.name for r in kept_t}
    overlap = {
        "threshold": 0.60,
        "n_kept_test_filter": len(st), "n_kept_validation_filter": len(sv),
        "n_both": len(sv & st), "only_test_filter": sorted(st - sv), "only_validation_filter": sorted(sv - st),
        "traces_test_filter": len({r.trace for r in kept_t}), "traces_validation_filter": len({r.trace for r in kept_v}),
        "val_vs_test_err_spearman_all_4000": evaluation.spearman([verr[r.name] for r in recs], [r.err for r in recs])[0],
        "max_abs_val_minus_test_err": max(abs(verr[r.name] - r.err) for r in recs),
        "checkpoints_within_1e-9_of_threshold": near,
    }
    (a.out / "selection_overlap.json").write_text(json.dumps(overlap, indent=2) + "\n")

    comp = []
    for i, ((x, y), cv, ct) in enumerate(zip(protocol.TABLE1_PAIRS, cors_v, cors_t)):
        r_p, pm_p = protocol.TABLE1_WITHIN[(x, y)]
        cl = 1.96 * bootstrap_sd(kept_v, x, y, cluster=True, row_index=i, n_boot=a.n_boot)
        d = cv.rho - r_p
        comp.append({"row": i + 1, "a": x, "b": y, "paper_rho": r_p, "paper_pm": pm_p,
                     "ours_rho_valfilter": round(cv.rho, 6), "ours_rho_testfilter": round(ct.rho, 6),
                     "rho_change_val_minus_test": round(cv.rho - ct.rho, 6),
                     "signed_delta_valfilter": round(d, 6), "abs_delta_valfilter": round(abs(d), 6),
                     "ours_pm_trace_cluster_bootstrap": round(cl, 4),
                     "within_paper_pm": abs(d) <= pm_p + 1e-12,
                     "e16_row_status": "PASS" if abs(d) <= math.hypot(pm_p, cl) else "FAIL"})
    _write_csv(a.out / "table1_comparison_valfilter.csv", comp)
    s_v = next(s for s in summaries if s["arm"] == "pooled_validationerr0.60")
    s_t = next(s for s in summaries if s["arm"] == "pooled_testerr0.60")
    n_pass = sum(c["e16_row_status"] == "PASS" for c in comp)
    summary = {
        "what": "Table 1 with the E12 warm-up filter read from the validation split (no test labels in selection)",
        "inputs": {"metrics_csv": h, "val_err_csv": file_hashes(a.val_err)},
        "validation_filter_err_le_0.60": {k: s_v[k] for k in ("n_checkpoints", "traces", "mean_abs_delta",
                                                              "max_abs_delta", "within_pm", "within_pm_rounding_aware",
                                                              "rank_agreement_spearman", "pearson")},
        "test_filter_err_le_0.60_published": {k: s_t[k] for k in ("n_checkpoints", "traces", "mean_abs_delta",
                                                                  "max_abs_delta", "within_pm",
                                                                  "within_pm_rounding_aware",
                                                                  "rank_agreement_spearman", "pearson")},
        "max_abs_rho_change_val_vs_test_filter": max(abs(c["rho_change_val_minus_test"]) for c in comp),
        "e16_rows_pass_valfilter": n_pass,
        "e16_quantitative_verdict_valfilter": "REPRODUCED" if n_pass >= 20 else "NOT REPRODUCED",
        "bootstrap": {"method": "trace_cluster_bootstrap", "n_boot": a.n_boot, "seed": 20261212},
    }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
