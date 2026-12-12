"""Stage 10 final analysis: approved-protocol Table 1, sensitivity arms and E13.

Input: the published Stage 8 per-checkpoint metrics for all 4,000 checkpoints
(`results/table1/pooled_none/metrics.csv` on the HF dataset, git blob
153b053a...). Every metric in that file was produced by the pinned src/ path
(Stage 8 acceptance: rho recomputed exactly; CLI == streaming driver). A
checkpoint's metrics do not depend on which other checkpoints are pooled, so
every warm-up / aggregation arm is an exact row filter of this file, followed by
the same `evaluation.correlate` used by both drivers. No metric is recomputed
and no logits are needed.

Outputs (under --out):
  arms_correlations.csv     rho for every arm x 24 pairs
  arms_summary.csv          agreement statistics per arm
  table1_comparison.csv     primary arm vs paper, all 24 pairs (+ sensitivity columns)
  e13_paper_pm_feasibility.csv, e13_implied_n.csv, e13_candidates.csv, e13_summary.json
  figures/*.png
  analysis_manifest.json    input hashes, protocol, decisions digest, versions

Usage:
  python experiments/final_analysis.py --metrics <pooled_none/metrics.csv> --out results/final
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import evaluation, protocol, uncertainty  # noqa: E402

#: git blob id (HF tree API) and size of the published Stage 8 per-checkpoint file.
EXPECTED_BLOB = "153b053a5f0c40643978f5524c63f186f342b31a"
EXPECTED_SIZE = 1_365_123

#: Cross-model column of Table 1 (appendix.tex lines 896-922), only used for E13.
TABLE1_CROSS_PM = [
    (0.974, 0.002), (0.654, 0.018), (0.604, 0.020), (0.672, 0.018), (0.624, 0.020),
    (0.841, 0.009), (0.976, 0.002), (0.639, 0.019), (0.582, 0.021), (0.662, 0.018),
    (0.608, 0.020), (0.828, 0.010), (0.999, 0.000), (0.891, 0.007), (0.753, 0.014),
    (0.895, 0.006), (0.760, 0.014), (0.884, 0.007), (0.992, 0.000), (0.875, 0.008),
    (0.873, 0.008), (0.910, 0.006), (0.907, 0.006), (0.997, 0.000),
]

BOOT_SEED = uncertainty.BOOT_SEED
N_BOOT = uncertainty.N_BOOT


# --------------------------------------------------------------------------- io


def file_hashes(path: Path) -> dict:
    raw = path.read_bytes()
    return {
        "size": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "git_blob_sha1": hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest(),
    }


def load_records(path: Path) -> list[evaluation.CheckpointRecord]:
    recs = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            values = {k: float(row[k]) for k in protocol.METRIC_SPECS}
            t = row["temperature"]
            recs.append(
                evaluation.CheckpointRecord(
                    name=row["name"], trace=row["trace"], epoch=int(row["epoch"]),
                    temperature=float(t) if t else None, err=float(row["err"]),
                    n=int(row["n"]), values=values, diagnostics={},
                )
            )
    return recs


# ------------------------------------------------------------------------- arms


def arm_filter(recs, warmup: protocol.WarmupPolicy):
    return [
        r for r in recs
        if warmup.keep(r.epoch, protocol.PAPER["epochs"]) and warmup.keep_record(r.err)
    ]


def arm_correlations(recs, aggregation):
    out = []
    for a, b in protocol.TABLE1_PAIRS:
        res = evaluation.correlate(recs, a, b, aggregation=aggregation)
        out.append(res)
    return out


def agreement(rhos: list[float]) -> dict:
    paper = np.array([protocol.TABLE1_WITHIN[p][0] for p in protocol.TABLE1_PAIRS])
    pm = np.array([protocol.TABLE1_WITHIN[p][1] for p in protocol.TABLE1_PAIRS])
    ours = np.array(rhos)
    d = ours - paper
    rank = float(np.corrcoef(rankdata(ours), rankdata(paper))[0, 1])
    return {
        "mean_abs_delta": float(np.mean(np.abs(d))),
        "median_abs_delta": float(np.median(np.abs(d))),
        "max_abs_delta": float(np.max(np.abs(d))),
        "within_pm": int(np.sum(np.abs(d) <= pm + 1e-12)),
        "within_pm_rounding_aware": int(np.sum(np.abs(d) <= pm + 0.001 + 1e-12)),
        "within_0.05": int(np.sum(np.abs(d) <= 0.05)),
        "rank_agreement_spearman": rank,
        "pearson": float(np.corrcoef(ours, paper)[0, 1]),
        "sign_agreement": int(np.sum(np.sign(ours) == np.sign(paper))),
    }


# ------------------------------------------------------------------------- E13


def fisher_pm(r, n, factor=1.0):
    return 1.96 * (1 - r * r) * math.sqrt(factor / (n - 3))


def feasible_n(pairs, formula, ns=np.arange(10, 20001)):
    """Integer N for which round(1.96*SE) reproduces every printed +/- (rho rounded too)."""
    ok = np.ones(ns.shape, dtype=bool)
    for r, pm in pairs:
        vals = np.stack([formula(rr, ns) for rr in (r - 5e-4, r, r + 5e-4)])
        ok &= (vals.max(0) >= pm - 5e-4 - 1e-12) & (vals.min(0) <= pm + 5e-4 + 1e-12)
    return ns[ok]


def row_feasible_interval(r, pm, formula, ns=np.arange(10, 200001)):
    vals = np.stack([formula(rr, ns) for rr in (r - 5e-4, r, r + 5e-4)])
    ok = (vals.max(0) >= pm - 5e-4 - 1e-12) & (vals.min(0) <= pm + 5e-4 + 1e-12)
    sel = ns[ok]
    return (int(sel.min()), int(sel.max())) if sel.size else (None, None)


FORMULAS = {
    "fisher_delta": lambda r, n: 1.96 * (1 - r * r) / np.sqrt(n - 3),
    "fieller_1.06": lambda r, n: 1.96 * (1 - r * r) * np.sqrt(1.06 / (n - 3)),
    "bonett_wright": lambda r, n: 1.96 * (1 - r * r) * np.sqrt((1 + r * r / 2) / (n - 3)),
    "t_style": lambda r, n: 1.96 * np.sqrt((1 - r * r) / (n - 2)),
    "naive_sqrt_n": lambda r, n: 1.96 * (1 - r * r) / np.sqrt(n),
}


def _spearman_fast(x, y):
    rx, ry = rankdata(x), rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def bootstrap_sd(recs, a, b, *, cluster: bool, row_index: int, n_boot=N_BOOT):
    """E13 bootstrap via the pinned src/uncertainty.py (per-row seeded generator)."""
    x = np.array([evaluation.record_value(r, a) for r in recs])
    y = np.array([evaluation.record_value(r, b) for r in recs])
    t = np.array([r.trace for r in recs])
    sd = uncertainty.bootstrap_sd(
        x, y, t, method="trace_cluster_bootstrap" if cluster else "checkpoint_bootstrap",
        n_boot=n_boot, seed=BOOT_SEED, row_index=row_index,
    )
    if not np.isfinite(sd):
        raise SystemExit(f"non-finite bootstrap SD for {a} vs {b}")
    return sd


def per_trace_sd(recs, a, b):
    groups: dict[str, list] = {}
    for r in recs:
        groups.setdefault(r.trace, []).append(r)
    rhos = []
    for _, rs in sorted(groups.items()):
        if len(rs) < 3:
            continue
        try:
            rhos.append(evaluation.correlate(rs, a, b, aggregation="pooled").rho)
        except evaluation.EvaluationError:
            continue
    rhos = np.array(rhos)
    return float(np.std(rhos, ddof=1)), len(rhos)


# ------------------------------------------------------------------------ main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/final"))
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--stage9-variants", type=Path, default=None,
                    help="results/stage9/variants_per_checkpoint.csv, for the Stage 9 reconciliation")
    ap.add_argument("--allow-unpinned-input", action="store_true",
                    help="skip the published-blob check (tests only)")
    args = ap.parse_args(argv)

    digest = protocol.verify_decisions()
    protocol.verify_assumptions()
    hashes = file_hashes(args.metrics)
    if not args.allow_unpinned_input and (
        hashes["git_blob_sha1"] != EXPECTED_BLOB or hashes["size"] != EXPECTED_SIZE
    ):
        raise SystemExit(f"input is not the published Stage 8 metrics.csv: {hashes}")

    out = args.out
    (out / "figures").mkdir(parents=True, exist_ok=True)
    recs = load_records(args.metrics)
    protocol.validate_records(
        recs, max_traces=protocol.PAPER["within_traces"],
        max_checkpoints=protocol.PAPER["within_traces"] * protocol.PAPER["epochs"],
        require_trace=True,
    )

    primary = protocol.ProtocolConfig()  # E11 pooled, E12 err <= 0.6
    primary.validate_values()

    arms = [
        ("primary_pooled_err0.60", "pooled", primary.warmup),
        ("pooled_none", "pooled", protocol.warmup_none()),
        ("pooled_drop5", "pooled", protocol.warmup_drop_first(5)),
        ("pooled_drop10", "pooled", protocol.warmup_drop_first(10)),
        ("per_trace_mean_err0.60", "per_trace_mean", primary.warmup),
        ("per_trace_mean_none", "per_trace_mean", protocol.warmup_none()),
    ]
    for t in (0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.55, 0.5, 0.45, 0.4):
        arms.append((f"pooled_err{t:.2f}", "pooled", protocol.warmup_err_threshold(t)))

    arm_rows, summaries, arm_rhos, arm_n = [], [], {}, {}
    for name, agg, warm in arms:
        kept = arm_filter(recs, warm)
        cors = arm_correlations(kept, agg)
        arm_rhos[name] = [c.rho for c in cors]
        arm_n[name] = len(kept)
        s = {"arm": name, "aggregation": agg, "warmup": warm.describe()["kind"],
             "max_err": warm.max_err, "drop_first": warm.drop_first,
             "n_checkpoints": len(kept), "units": cors[0].units,
             "skipped_traces": ";".join(cors[0].skipped_traces), **agreement(arm_rhos[name])}
        summaries.append(s)
        for (a, b), c in zip(protocol.TABLE1_PAIRS, cors):
            arm_rows.append({"arm": name, "a": a, "b": b, "rho": c.rho, "n": c.n,
                             "units": c.units})

    _write_csv(out / "arms_correlations.csv", arm_rows)
    _write_csv(out / "arms_summary.csv", summaries)

    # ---------------------------------------------------------------- E13
    prim_recs = arm_filter(recs, primary.warmup)
    n_prim = len(prim_recs)
    within = [protocol.TABLE1_WITHIN[p] for p in protocol.TABLE1_PAIRS]

    feas_rows = []
    for fname, f in FORMULAS.items():
        for col, pairs in (("within", within), ("cross", TABLE1_CROSS_PM)):
            ns = feasible_n(pairs, f)
            feas_rows.append({
                "formula": fname, "column": col, "n_feasible": int(ns.size),
                "n_min": int(ns.min()) if ns.size else "", "n_max": int(ns.max()) if ns.size else "",
            })
    _write_csv(out / "e13_paper_pm_feasibility.csv", feas_rows)

    implied_rows = []
    for (a, b), (r, pm), (rc, pmc) in zip(protocol.TABLE1_PAIRS, within, TABLE1_CROSS_PM):
        lo, hi = row_feasible_interval(r, pm, FORMULAS["fisher_delta"])
        loc, hic = row_feasible_interval(rc, pmc, FORMULAS["fisher_delta"])
        implied_rows.append({
            "a": a, "b": b, "paper_rho": r, "paper_pm": pm,
            "within_fisher_N_min": lo, "within_fisher_N_max": hi if hi and hi < 200000 else "inf",
            "cross_rho": rc, "cross_pm": pmc,
            "cross_fisher_N_min": loc, "cross_fisher_N_max": hic if hic and hic < 200000 else "inf",
        })
    _write_csv(out / "e13_implied_n.csv", implied_rows)

    cand_rows = []
    for k, ((a, b), (r_p, pm_p), rho) in enumerate(zip(protocol.TABLE1_PAIRS, within,
                                                        arm_rhos["primary_pooled_err0.60"])):
        boot_ck = bootstrap_sd(prim_recs, a, b, cluster=False, row_index=k, n_boot=args.n_boot)
        boot_cl = bootstrap_sd(prim_recs, a, b, cluster=True, row_index=k, n_boot=args.n_boot)
        sd_tr, n_tr = per_trace_sd(prim_recs, a, b)
        cand_rows.append({
            "a": a, "b": b, "paper_rho": r_p, "paper_pm": pm_p, "our_rho": rho, "n": n_prim,
            "pm_fisher_ours": fisher_pm(rho, n_prim),
            "pm_fieller_ours": fisher_pm(rho, n_prim, 1.06),
            "pm_checkpoint_bootstrap": 1.96 * boot_ck,
            "pm_trace_cluster_bootstrap": 1.96 * boot_cl,
            "pm_per_trace_sd": 1.96 * sd_tr,
            "pm_per_trace_se": 1.96 * sd_tr / math.sqrt(n_tr),
            "n_traces_per_trace": n_tr,
            "pm_fisher_at_paper_rho": fisher_pm(r_p, n_prim),
        })
    _write_csv(out / "e13_candidates.csv", cand_rows)

    # Which pool size does the paper's +/- imply under each analytic formula, and
    # which err threshold yields that pool size on our 4,000 checkpoints?
    errs = np.array([r.err for r in recs])
    thr_grid = np.round(np.arange(0.30, 1.0001, 0.01), 2)
    kept_by_thr = {float(t): int(np.sum(errs <= t)) for t in thr_grid}

    def thr_for_n(n):
        best = min(kept_by_thr.items(), key=lambda kv: abs(kv[1] - n))
        return best[0]

    implied_within = [
        (r, pm) for r, pm in within if pm >= 0.010
    ]
    point_n = [((1.96 * (1 - r * r) / pm) ** 2 + 3) for r, pm in implied_within]
    summary = {
        "paper_statement": (
            "Table 1 caption (appendix.tex l.926, PDF p22): 'The reported ± values denote "
            "1.96 standard deviations for confidence estimation.'"
        ),
        "n_primary": n_prim,
        "kept_by_threshold": kept_by_thr,
        "fisher_point_N_within": {
            "median": float(np.median(point_n)), "min": float(np.min(point_n)),
            "max": float(np.max(point_n)), "rows_used": len(point_n),
        },
        "threshold_matching_median_fisher_N": thr_for_n(float(np.median(point_n))),
        "fieller_median_N": float(np.median([(1.06 * (1.96 * (1 - r * r) / pm) ** 2 + 3)
                                             for r, pm in implied_within])),
        "threshold_matching_median_fieller_N": thr_for_n(float(np.median(
            [(1.06 * (1.96 * (1 - r * r) / pm) ** 2 + 3) for r, pm in implied_within]))),
        "feasibility": feas_rows,
        "bootstrap": {"seed": BOOT_SEED, "n_boot": args.n_boot},
    }

    def ratio(col):
        return float(np.median([row[col] / row["paper_pm"] for row in cand_rows
                                if row["paper_pm"] >= 0.010]))

    summary["median_ratio_candidate_over_paper_pm"] = {
        c: ratio(c) for c in ("pm_fisher_ours", "pm_checkpoint_bootstrap",
                              "pm_trace_cluster_bootstrap", "pm_per_trace_sd",
                              "pm_per_trace_se", "pm_fisher_at_paper_rho")
    }
    (out / "e13_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # ---------------------------------------------------------- comparison
    comp = []
    for i, (a, b) in enumerate(protocol.TABLE1_PAIRS):
        r_p, pm_p = protocol.TABLE1_WITHIN[(a, b)]
        ours = arm_rhos["primary_pooled_err0.60"][i]
        d = ours - r_p
        cand = cand_rows[i]
        comp.append({
            "row": i + 1, "family": _family(a, b), "a": a, "b": b,
            "paper_rho": r_p, "paper_pm": pm_p,
            "ours_rho": round(ours, 6), "signed_delta": round(d, 6), "abs_delta": round(abs(d), 6),
            # relative difference only where the paper value is not near zero
            "rel_delta_pct": round(100 * abs(d) / abs(r_p), 1) if abs(r_p) >= 0.1 else "",
            "within_paper_pm": abs(d) <= pm_p + 1e-12,
            # printed rho and +/- are each rounded to 3 decimals: allow 0.0005 for each
            "within_paper_pm_rounding_aware": abs(d) <= pm_p + 0.001 + 1e-12,
            "within_0.05": abs(d) <= 0.05,
            "ours_pm_trace_cluster_bootstrap": round(cand["pm_trace_cluster_bootstrap"], 4),
            "ours_pm_checkpoint_bootstrap": round(cand["pm_checkpoint_bootstrap"], 4),
            "within_combined_cluster_pm": abs(d) <= math.hypot(pm_p, cand["pm_trace_cluster_bootstrap"]),
            # E16 (approved, post hoc): row consistent iff |d| <= sqrt(pm_paper^2 + pm_E13^2)
            "e16_row_status": ("PASS" if abs(d) <= math.hypot(pm_p, cand["pm_trace_cluster_bootstrap"])
                               else "FAIL"),
            "n_checkpoints": n_prim,
            "rho_pooled_none": round(arm_rhos["pooled_none"][i], 6),
            "rho_pooled_drop5": round(arm_rhos["pooled_drop5"][i], 6),
            "rho_pooled_drop10": round(arm_rhos["pooled_drop10"][i], 6),
            "rho_per_trace_mean_err0.60": round(arm_rhos["per_trace_mean_err0.60"][i], 6),
            "rho_per_trace_mean_none": round(arm_rhos["per_trace_mean_none"][i], 6),
            "rho_pooled_err0.50": round(arm_rhos["pooled_err0.50"][i], 6),
            "rho_pooled_err0.70": round(arm_rhos["pooled_err0.70"][i], 6),
        })
    _write_csv(out / "table1_comparison.csv", comp)

    n_pass = sum(c["e16_row_status"] == "PASS" for c in comp)
    prim_summary = next(s for s in summaries if s["arm"] == "primary_pooled_err0.60")
    cross_bin = {}
    for fam in ("ConfECE", "ConfCE", "ConfCEcorr", "LinCEcw"):
        ours = [c["ours_rho"] for c in comp if c["family"] == fam and c["a"] != "err"]
        paper_v = [c["paper_rho"] for c in comp if c["family"] == fam and c["a"] != "err"]
        cross_bin[fam] = {"ours_mean": float(np.mean(ours)), "paper_mean": float(np.mean(paper_v))}
    truthful = min(cross_bin[f]["ours_mean"] for f in ("ConfCEcorr", "LinCEcw"))
    non_truthful = max(cross_bin[f]["ours_mean"] for f in ("ConfECE", "ConfCE"))
    verdict = {
        "rule": "E16 (approved 2026-12-12, post hoc): row consistent iff |delta| <= "
                "sqrt(pm_paper^2 + pm_E13^2); table reproduced iff >= 20/24 rows consistent",
        "rows_consistent": n_pass,
        "rows_within_printed_pm_strict": int(prim_summary["within_pm"]),
        "rows_within_printed_pm_rounding_aware": int(prim_summary["within_pm_rounding_aware"]),
        "quantitative_verdict": "REPRODUCED" if n_pass >= 20 else "NOT REPRODUCED",
        # Overall verdict for the claim (hackathon scale verified / falsified / inconclusive):
        # the printed values are not reproduced, but an independent re-training with
        # unstated protocol details cannot show the authors' values are wrong.
        "overall_verdict": "INCONCLUSIVE",
        "overall_reason": (
            "Qualitative pattern reproduced (truthful > non-truthful cross-bin agreement; truthful "
            "fine-bin rows match); printed Table 1 values not reproduced (E16 rows below). Not "
            "falsified: independent re-training (authors' checkpoints and scripts unreleased), "
            "unstated protocol details (warm-up threshold and split, aggregation, +/- procedure, "
            "L-BFGS settings), largest gaps in temperature-sensitive rows."
        ),
        "selection_note": (
            "E12 selects checkpoints by test-split error (test-label leakage in selection); a "
            "validation-split filter gives the same verdict (results/final/leakage_correction/)."
        ),
        "qualitative_check": {
            "claim": "truthful errors agree across bin counts more than non-truthful ones "
                     "(Table 1 caption, p22)",
            "mean_cross_bin_rho_by_family": cross_bin,
            "holds_in_reproduction": bool(truthful > non_truthful),
        },
    }
    (out / "e16_verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")

    _figures(out / "figures", comp, summaries, cand_rows)

    stage9 = None
    if args.stage9_variants is not None:
        stage9 = _stage9_reconciliation(args.stage9_variants, recs, out)

    manifest = {
        "script": "experiments/final_analysis.py",
        "input": {"path_in_dataset": "results/table1/pooled_none/metrics.csv",
                  "dataset": "JomanaElsaghier/s7-cifar100-table1-checkpoints",
                  "dataset_revision": "3f6d77e96ebb9e6ec06d9d1a1c5223af888ef79b", **hashes},
        "n_checkpoints_in_input": len(recs),
        "primary_protocol": primary.describe(),
        "decisions_sha256": digest,
        "unresolved_decisions": sorted(protocol.UNRESOLVED_DECISIONS),
        "uncertainty_in_primary_table": {
            "method": uncertainty.PRIMARY_METHOD, "z": uncertainty.Z, "n_boot": args.n_boot,
            "seed": BOOT_SEED, "generator": "numpy default_rng([seed, row_index])",
            "column": "ours_pm_trace_cluster_bootstrap", "approved": "E13, 2026-12-12",
        },
        "stage9_input": stage9,
        "note": ("No ± here is attributed to the paper. The E13 interval is the project's "
                 "approved convention; the other ± columns are E13 diagnostics."),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__},
    }
    (out / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({s["arm"]: {k: s[k] for k in ("n_checkpoints", "mean_abs_delta",
                                                    "within_pm", "rank_agreement_spearman")}
                      for s in summaries}, indent=1))
    return 0


STAGE9_BLOB = "c95cdd9beae193bf819bb14a2dcc4b35caf15202"
_S9_PREFIX = {"ConfECE": "fix_rc_", "ConfCE": "qua_", "ConfCEcorr": "confcorr_qua_",
              "LinCEcw": "lincecw_"}


def _s9_col(name):
    if name == "err":
        return "err"
    fam = name.split("(", 1)[0]
    return _S9_PREFIX[fam] + name.split(",")[1].rstrip(")")


def _stage9_reconciliation(path, recs, out):
    """Compare Stage 9's per-checkpoint 'baseline' values with the pinned src values.

    Same 840 checkpoints, same err; the question is whether Stage 9's baseline is
    the approved pipeline. Writes stage9_reconciliation.csv / .json.
    """
    hashes = file_hashes(path)
    if hashes["git_blob_sha1"] != STAGE9_BLOB:
        raise SystemExit(f"stage 9 input is not the published file: {hashes}")
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    by_name = {r.name: r for r in recs}
    pinned = [by_name[r["name"]] for r in rows]
    s9_err = np.array([float(r["err"]) for r in rows])
    pin_err = np.array([r.err for r in pinned])
    t9 = np.array([float(r["temperature"]) if r["temperature"] else np.nan for r in rows])
    t8 = np.array([r.temperature if r.temperature is not None else np.nan for r in pinned])
    ratio = t9 / t8

    metric_rows = []
    for name in protocol.METRIC_SPECS:
        a = np.array([float(r[_s9_col(name)]) for r in rows])
        b = np.array([r.values[name] for r in pinned])
        rel = np.abs(a - b) / np.maximum(np.abs(b), 1e-300)
        metric_rows.append({"metric": name, "stage9_column": _s9_col(name),
                            "median_rel_diff": float(np.median(rel)),
                            "p90_rel_diff": float(np.quantile(rel, 0.9))})

    paper = np.array([protocol.TABLE1_WITHIN[p][0] for p in protocol.TABLE1_PAIRS])
    out_rows, summary = [], {}
    for thr in (None, 0.6, 0.5):
        keep = np.ones(len(rows), bool) if thr is None else pin_err <= thr
        sub9 = [r for r, k in zip(rows, keep) if k]
        sub8 = [r for r, k in zip(pinned, keep) if k]
        r9 = np.array([_spearman_fast([float(r[_s9_col(a)]) for r in sub9],
                                      [float(r[_s9_col(b)]) for r in sub9])
                       for a, b in protocol.TABLE1_PAIRS])
        r8 = np.array([evaluation.correlate(sub8, a, b, aggregation="pooled").rho
                       for a, b in protocol.TABLE1_PAIRS])
        label = "none" if thr is None else f"err<={thr}"
        summary[label] = {
            "n": int(keep.sum()),
            "stage9_values_mean_abs_delta": float(np.mean(np.abs(r9 - paper))),
            "pinned_values_mean_abs_delta": float(np.mean(np.abs(r8 - paper))),
            "stage9_rank_agreement": float(np.corrcoef(rankdata(r9), rankdata(paper))[0, 1]),
            "pinned_rank_agreement": float(np.corrcoef(rankdata(r8), rankdata(paper))[0, 1]),
        }
        for (a, b), x, y, p in zip(protocol.TABLE1_PAIRS, r9, r8, paper):
            out_rows.append({"warmup": label, "a": a, "b": b, "rho_stage9_values": x,
                             "rho_pinned_values": y, "paper_rho": p})
    _write_csv(out / "stage9_reconciliation.csv", out_rows)
    _write_csv(out / "stage9_metric_value_diffs.csv", metric_rows)
    rec = {
        "input": {"path_in_dataset": "results/stage9/variants_per_checkpoint.csv", **hashes},
        "n_checkpoints": len(rows),
        "err_identical": bool(np.array_equal(s9_err, pin_err)),
        "temperature_ratio_stage9_over_pinned_quantiles": {
            q: float(np.nanquantile(ratio, q)) for q in (0.0, 0.1, 0.5, 0.9, 1.0)
        },
        "correlation_summary": summary,
    }
    (out / "stage9_reconciliation.json").write_text(json.dumps(rec, indent=2) + "\n")
    return {"sha256": hashes["sha256"], "git_blob_sha1": hashes["git_blob_sha1"]}


def _family(a, b):
    name = b if a == "err" else a
    return name.split("(", 1)[0]


def _write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _figures(fig_dir, comp, summaries, cand_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fams = sorted({c["family"] for c in comp})
    colors = dict(zip(fams, ["tab:blue", "tab:orange", "tab:green", "tab:red"]))
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    for c in comp:
        ax.errorbar(c["paper_rho"], c["ours_rho"], xerr=c["paper_pm"],
                    yerr=c["ours_pm_trace_cluster_bootstrap"], fmt="o",
                    color=colors[c["family"]], ms=4, lw=0.8)
    for f in fams:
        ax.plot([], [], "o", color=colors[f], label=f)
    ax.plot([-0.5, 1], [-0.5, 1], "k--", lw=0.8)
    ax.set_xlabel("paper rho (Table 1, within-model)")
    ax.set_ylabel("ours rho (pooled, err <= 0.6)")
    ax.set_title("Table 1 within-model: approved protocol")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_paper_vs_ours.png", dpi=150)
    plt.close(fig)

    thr = [s for s in summaries if s["arm"].startswith("pooled_err") or
           s["arm"] in ("primary_pooled_err0.60", "pooled_none")]
    pts = sorted(((s["max_err"] if s["max_err"] is not None else 1.0), s["mean_abs_delta"],
                  s["rank_agreement_spearman"], s["n_checkpoints"]) for s in thr)
    fig, ax1 = plt.subplots(figsize=(6.5, 4))
    ax1.plot([p[0] for p in pts], [p[1] for p in pts], "o-", label="mean |delta|")
    ax1.set_xlabel("warm-up threshold: keep err <= x (1.0 = no filter)")
    ax1.set_ylabel("mean |ours - paper|")
    ax2 = ax1.twinx()
    ax2.plot([p[0] for p in pts], [p[2] for p in pts], "s--", color="tab:green",
             label="rank agreement")
    ax2.set_ylabel("Spearman(ours, paper) over 24 rows")
    ax1.axvline(0.6, color="grey", lw=0.8)
    ax1.set_title("Warm-up threshold sensitivity, full 4,000-checkpoint pool")
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.88), fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_warmup_threshold.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(cand_rows))
    for col, mk in (("paper_pm", "k*"), ("pm_fisher_ours", "o"),
                    ("pm_checkpoint_bootstrap", "s"), ("pm_trace_cluster_bootstrap", "^"),
                    ("pm_per_trace_se", "v")):
        ax.plot(x, [r[col] for r in cand_rows], mk, label=col, ms=5)
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_xlabel("Table 1 row")
    ax.set_ylabel("± (1.96 x SD)")
    ax.set_title("E13: paper ± vs candidate procedures on our primary pool")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_e13_pm_candidates.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
