"""Independent audit of the Stage 10 numbers (does not import src/).

Re-derives everything from raw inputs with its own code (pandas/numpy/scipy only):
  A. the 24 within-model Table 1 values, parsed from the paper's TeX source,
     against configs/table1.yaml and results/final/table1_comparison.csv
  B. checkpoint identities and hashes from the end-to-end run against
     logits_manifest_v3.json; the combined inputs digest against Stage 8
  C. the end-to-end per-checkpoint metrics against the Stage 8 metrics.csv
  D. all 408 arm x pair correlations against results/final/arms_correlations.csv,
     from both metric tables
  E. the 24-row comparison (deltas, rule outcomes) against table1_comparison.csv
  F. pooled-set membership and warm-up filtering

Writes one JSON report and exits non-zero if any check fails.

Usage:
  python experiments/independent_audit.py --tex appendix.tex --manifest logits_manifest_v3.json \
     --stage8-metrics pooled_none/metrics.csv --e2e-metrics results/final/e2e/metrics_from_logits.csv \
     --e2e-inputs results/final/e2e/inputs_from_logits.json --out results/final/audit/independent_audit.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
STAGE8_INPUTS_SHA256 = "4194a705a33050df51f76ba67906adae7ebed914fd932b45215ef48d206d8da9"

TEX_NAME = {
    r"\mathrm{ConfECE}_{(\mathrm{fix}, %s)}": "ConfECE(fix,%s)",
    r"\mathrm{ConfCE}_{(\mathrm{qua}, %s)}": "ConfCE(qua,%s)",
    r"\mathrm{ConfCE}^{\mathrm{corr}}_{(\mathrm{qua}, %s)}": "ConfCEcorr(qua,%s)",
    r"\mathrm{LinCE}^{\mathrm{cw}}_{(\mathrm{qua}, %s)}": "LinCEcw(qua,%s)",
}


def tex_item(s: str) -> str:
    s = s.strip().strip("$")
    if s == "Classification Error":
        return "err"
    for k in ("2k", "20", "5"):
        for tex, name in TEX_NAME.items():
            if s == tex % k:
                return name % ("2000" if k == "2k" else k)
    raise ValueError(f"unparsed item {s!r}")


def parse_table1(tex_path: Path):
    lines = tex_path.read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if "Within-Model Spearman" in l)
    rows = []
    for l in lines[start + 1:]:
        if r"\label{tab:trend-spearman}" in l:
            break
        if "$\\pm$" not in l:
            continue
        cells = [c.strip() for c in l.rstrip("\\ ").split("&")]
        if len(cells) != 5:  # the caption also mentions $\pm$
            continue
        a, b = tex_item(cells[1]), tex_item(cells[2])
        m = re.match(r"(-?[\d.]+) \$\\pm\$ ([\d.]+)", cells[3])
        rows.append({"a": a, "b": b, "rho": float(m.group(1)), "pm": float(m.group(2)),
                     "rho_str": m.group(1), "pm_str": m.group(2)})
    return rows


def spear(x, y):
    return float(spearmanr(x, y).statistic)


def arm_rows(df: pd.DataFrame, arm: str) -> pd.DataFrame:
    if arm.startswith("primary_pooled_err") or arm.startswith("per_trace_mean_err") or arm.startswith("pooled_err"):
        t = float(arm.rsplit("err", 1)[1])
        return df[df.err <= t]
    if arm.endswith("_none"):
        return df
    if arm == "pooled_drop5":
        return df[df.epoch >= 5]
    if arm == "pooled_drop10":
        return df[df.epoch >= 10]
    raise ValueError(arm)


def arm_rho(df, arm, a, b):
    d = arm_rows(df, arm)
    if arm.startswith("per_trace_mean"):
        vals = []
        for _, g in d.groupby("trace"):
            if len(g) >= 3:
                vals.append(spear(g[a], g[b]))
        return float(np.mean(vals)), len(d), len(vals)
    return spear(d[a], d[b]), len(d), 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--stage8-metrics", type=Path, required=True)
    ap.add_argument("--e2e-metrics", type=Path, required=True)
    ap.add_argument("--e2e-inputs", type=Path, required=True)
    ap.add_argument("--final", type=Path, default=ROOT / "results" / "final")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    rep, ok = {}, True

    def check(name, cond, **detail):
        nonlocal ok
        ok &= bool(cond)
        rep[name] = {"pass": bool(cond), **detail}

    # A. paper values ---------------------------------------------------------
    paper = parse_table1(a.tex)
    yml = yaml.safe_load((ROOT / "configs" / "table1.yaml").read_text())["rows"]
    comp = pd.read_csv(a.final / "table1_comparison.csv")
    check("A_tex_has_24_rows", len(paper) == 24, n=len(paper),
          tex_sha256=hashlib.sha256(a.tex.read_bytes()).hexdigest())
    check("A_yaml_matches_tex", [(r["a"], r["b"], r["paper_rho"], r["paper_pm"]) for r in yml]
          == [(p["a"], p["b"], p["rho"], p["pm"]) for p in paper])
    check("A_comparison_matches_tex",
          list(zip(comp.a, comp.b, comp.paper_rho, comp.paper_pm))
          == [(p["a"], p["b"], p["rho"], p["pm"]) for p in paper])
    owner_list = {("err", "LinCEcw(qua,2000)"): (0.994, 0.000), ("err", "LinCEcw(qua,20)"): (0.887, 0.007),
                  ("err", "LinCEcw(qua,5)"): (0.884, 0.007), ("err", "ConfECE(fix,2000)"): (0.972, 0.002),
                  ("err", "ConfECE(fix,20)"): (-0.009, 0.033), ("err", "ConfECE(fix,5)"): (-0.277, 0.030),
                  ("err", "ConfCE(qua,2000)"): (0.966, 0.002), ("err", "ConfCE(qua,20)"): (0.045, 0.033),
                  ("err", "ConfCE(qua,5)"): (-0.121, 0.032),
                  ("LinCEcw(qua,2000)", "LinCEcw(qua,5)"): (0.895, 0.007),
                  ("ConfECE(fix,2000)", "ConfECE(fix,5)"): (-0.285, 0.030)}
    tex_map = {(p["a"], p["b"]): (p["rho"], p["pm"]) for p in paper}
    check("A_owner_listed_11_values_match_tex", all(tex_map[k] == v for k, v in owner_list.items()))

    # B. inputs -----------------------------------------------------------------
    man = json.loads(a.manifest.read_text())
    msha = {r["path"].split("/")[-1]: r["sha256"] for r in man["records"]}
    inp = json.loads(a.e2e_inputs.read_text())
    files = [i["file"] for i in inp]
    check("B_4000_unique_inputs", len(files) == 4000 == len(set(files)), n=len(files))
    check("B_input_sha256_equal_manifest", all(msha[i["file"]] == i["source_sha256"] for i in inp)
          and set(files) == set(msha))
    order = sorted(inp, key=lambda i: (i["file"].split("__")[0], int(i["file"].split("epoch")[1][:3])))
    digest = hashlib.sha256("\n".join(f"{i['file']} {i['source_sha256']}" for i in order).encode()).hexdigest()
    check("B_inputs_digest_equals_stage8", digest == STAGE8_INPUTS_SHA256, digest=digest)

    # C. metrics ----------------------------------------------------------------
    s8 = pd.read_csv(a.stage8_metrics).sort_values("name").reset_index(drop=True)
    e2 = pd.read_csv(a.e2e_metrics).sort_values("name").reset_index(drop=True)
    metric_cols = [c for c in s8.columns if "(" in c]
    check("C_same_checkpoints", list(s8.name) == list(e2.name) and s8.name.is_unique)
    trace_epochs = s8.groupby("trace").epoch.apply(lambda e: sorted(e) == list(range(1, 101)))
    check("C_40_traces_x_epochs_1_100", len(trace_epochs) == 40 and trace_epochs.all())
    check("C_err_identical", np.array_equal(s8.err.values, e2.err.values))
    rel = {c: float(np.max(np.abs(e2[c] - s8[c]) / np.abs(s8[c]))) for c in metric_cols}
    tdiff = (e2.temperature - s8.temperature).abs() / s8.temperature
    check("C_metrics_close", max(rel.values()) < 1e-6, max_rel_by_metric=rel,
          temperature_max_rel=float(np.nanmax(tdiff)),
          degenerate_same=bool(np.array_equal(s8.temperature.isna(), e2.temperature.isna())))

    # D. 408 correlations ---------------------------------------------------------
    arms = pd.read_csv(a.final / "arms_correlations.csv")
    worst8 = worst2 = 0.0
    n_bad = 0
    for _, r in arms.iterrows():
        r8, n8, u8 = arm_rho(s8, r.arm, r.a, r.b)
        r2, _, _ = arm_rho(e2, r.arm, r.a, r.b)
        worst8 = max(worst8, abs(r8 - r.rho))
        worst2 = max(worst2, abs(r2 - r.rho))
        n_bad += (n8 != r.n) or (u8 != r.units)
    check("D_408_correlations", len(arms) == 408 and worst8 < 1e-12 and worst2 < 1e-12 and n_bad == 0,
          n=len(arms), max_abs_diff_vs_stage8_metrics=worst8, max_abs_diff_vs_e2e_metrics=worst2,
          n_or_units_mismatches=int(n_bad))

    # E. 24-row comparison ---------------------------------------------------------
    cand = pd.read_csv(a.final / "e13_candidates.csv")
    errs = []
    for i, p in enumerate(paper):
        ours, _, _ = arm_rho(e2, "primary_pooled_err0.60", p["a"], p["b"])
        d = ours - p["rho"]
        row = comp.iloc[i]
        cl = cand.iloc[i].pm_trace_cluster_bootstrap
        errs.append(abs(round(ours, 6) - row.ours_rho) > 1e-6 or abs(round(d, 6) - row.signed_delta) > 1e-6
                    or bool(row.within_paper_pm) != (abs(d) <= p["pm"] + 1e-12)
                    or bool(row.within_combined_cluster_pm) != (abs(d) <= math.hypot(p["pm"], cl)))
    check("E_24_rows_recomputed", not any(errs), mismatching_rows=[i + 1 for i, e in enumerate(errs) if e])

    # F. membership ---------------------------------------------------------------
    kept = e2[e2.err <= 0.6]
    per_trace = kept.groupby("trace").size()
    dropped = sorted(set(e2.trace) - set(per_trace.index))
    check("F_primary_pool", len(kept) == 3210 and not kept.name.duplicated().any(),
          n=len(kept), traces_contributing=int(len(per_trace)), traces_fully_excluded=dropped,
          min_per_contributing_trace=int(per_trace.min()),
          frac_175_kept=int(per_trace.get("frac_175", 0)),
          boundary_err_eq_0_6=int((e2.err == 0.6).sum()))

    rep["all_pass"] = bool(ok)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps({k: v["pass"] if isinstance(v, dict) else v for k, v in rep.items()}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
