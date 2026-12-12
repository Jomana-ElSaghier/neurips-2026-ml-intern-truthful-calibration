"""E14/E15 evidence from the published per-checkpoint metrics (no logits needed).

E14 (validation gates on real data; approved 2026-12-12) - checks proposed in Stage 2 (RECONCILIATION_REPORT
section E) that can be evaluated from metrics.csv alone:
  C3  ConfCEcorr(qua,m) - ConfCE(qua,m) == err / n, exactly, for every checkpoint and m
  C7  LinCEcw(qua,m) <= ceil(n/m)/n ;  ConfCEcorr(qua,m) <= ceil(n/m)/n + 1/n
  finiteness, 4,000 unique (trace, epoch) identities, n == 5000
Gates needing logits (C5 identity at m = n, the scale checks against the mean
confidence / Brier loss) are listed as NOT RUN.

E15 (controlled secondary analyses; approved 2026-12-12) - exploratory only, never part of the Table 1
comparison: partial Spearman of each within-family calibration-error pair
controlling for err, on the primary pool (pooled, err <= 0.6).

Usage: python experiments/e14_e15_diagnostics.py --metrics <metrics.csv> --out results/final
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.final_analysis import arm_filter, file_hashes, load_records  # noqa: E402
from src import protocol  # noqa: E402


def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    c = np.corrcoef(np.vstack([rx, ry, rz]))
    rxy, rxz, ryz = c[0, 1], c[0, 2], c[1, 2]
    return float((rxy - rxz * ryz) / math.sqrt((1 - rxz ** 2) * (1 - ryz ** 2)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/final"))
    ap.add_argument("--driver-manifests", type=Path, nargs="*", default=[],
                    help="manifest.json files of driver runs covering the pool (fit gates)")
    ap.add_argument("--manifest", type=Path, default=None, help="logits_manifest_v3.json")
    ap.add_argument("--e9-impact", type=Path, default=None,
                    help="output of experiments/e9_nonconvergence_impact.py")
    ap.add_argument("--equivalence", type=Path, default=None,
                    help="CLI vs streaming equivalence JSON (Stage 10 audit)")
    a = ap.parse_args(argv)
    recs = load_records(a.metrics)
    n_test = protocol.PAPER["n_test"]

    gates = {}
    c3 = []
    for r in recs:
        for m in protocol.PAPER["bin_counts"]:
            diff = r.values[f"ConfCEcorr(qua,{m})"] - r.values[f"ConfCE(qua,{m})"]
            c3.append(abs(diff - r.err / r.n) / (r.err / r.n))
    gates["C3_identity_max_rel_error"] = float(max(c3))
    gates["C3_identity_pass"] = bool(max(c3) < 1e-9)

    viol = 0
    worst = 0.0
    for r in recs:
        for m in protocol.PAPER["bin_counts"]:
            cap = math.ceil(n_test / m) / n_test
            worst = max(worst, r.values[f"LinCEcw(qua,{m})"] / cap,
                        r.values[f"ConfCEcorr(qua,{m})"] / (cap + 1 / n_test))
            viol += r.values[f"LinCEcw(qua,{m})"] > cap * (1 + 1e-12)
            viol += r.values[f"ConfCEcorr(qua,{m})"] > (cap + 1 / n_test) * (1 + 1e-12)
    gates["C7_bound_violations"] = int(viol)
    gates["C7_max_fraction_of_bound"] = worst
    gates["C7_bound_pass"] = viol == 0
    gates["all_n_equal_5000"] = all(r.n == n_test for r in recs)
    gates["unique_identities"] = len({(r.trace, r.epoch) for r in recs}) == len(recs) == 4000
    gates["all_finite"] = all(np.isfinite(list(r.values.values())).all() for r in recs)
    if a.driver_manifests:
        fits, inputs = [], []
        import gzip

        for m in a.driver_manifests:
            raw = gzip.decompress(m.read_bytes()) if m.suffix == ".gz" else m.read_bytes()
            body = json.loads(raw)
            fits.extend(body["temperature_fits"])
            inputs.extend(body["inputs"])
        gates["fits_total"] = len(fits)
        gates["fits_not_converged"] = sum(1 for f in fits if not f["converged"])
        gates["fits_degenerate"] = sorted(f["name"] for f in fits if f["degenerate"])
        nonconv = sorted(f["name"] for f in fits if not f["converged"])
        gates["fits_not_converged_names"] = nonconv
        impact_ok = gates["fits_not_converged"] == 0
        if a.e9_impact is not None and not impact_ok:
            imp = json.loads(a.e9_impact.read_text())
            gates["e9_impact"] = {k: imp[k] for k in ("n_not_converged_strict_e9", "max_abs_grad_at_fit",
                                                     "max_beta_rel_diff", "max_metric_rel_change",
                                                     "max_abs_rho_change")}
            impact_ok = (sorted(r["name"] for r in imp["rows"]) == nonconv
                         and imp["max_abs_rho_change"] == 0.0)
        gates["fit_gate_pass"] = bool(impact_ok and len(fits) == 4000)
        if a.manifest is not None:
            man = {r["path"].split("/")[-1]: r["sha256"] for r in json.loads(a.manifest.read_text())["records"]}
            files = [i["file"] for i in inputs]
            gates["inputs_gate_pass"] = (len(files) == len(set(files)) == 4000 and set(files) == set(man)
                                         and all(man[i["file"]] == i["source_sha256"] for i in inputs))
    if a.equivalence is not None:
        eq = json.loads(a.equivalence.read_text())
        gates["equivalence_gate_pass"] = all(
            v["max_metric_abs_diff"] == 0.0 and v["max_rho_abs_diff"] == 0.0 and v["kept_flags_equal"]
            and v["inputs_sha256_equal"] for v in eq.values())
    gates["not_run_need_logits"] = [
        "C5 identity at m = n (ConfCEcorr vs mean confidence loss)",
        "scale check n*ConfCEcorr(qua,2000) ~ mean confidence loss",
        "scale check k*n*LinCEcw(qua,2000) ~ mean Brier loss",
        "test-example bootstrap / C6 null band",
    ]

    prim = arm_filter(recs, protocol.ProtocolConfig().warmup)
    err = np.array([r.err for r in prim])
    rows = []
    for x, y in protocol.TABLE1_PAIRS:
        if x == "err":
            continue
        xv = np.array([r.values[x] for r in prim])
        yv = np.array([r.values[y] for r in prim])
        rho = float(np.corrcoef(rankdata(xv), rankdata(yv))[0, 1])
        rows.append({"a": x, "b": y, "rho": rho,
                     "partial_rho_given_err": partial_spearman(xv, yv, err),
                     "n": len(prim)})
    with open(a.out / "e15_partial_spearman.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    body = {"input": file_hashes(a.metrics), "e14_gates": gates,
            "e15_note": "E15 (approved 2026-12-12): exploratory; not part of the Table 1 verdict"}
    (a.out / "e14_gates.json").write_text(json.dumps(body, indent=2) + "\n")
    gate_keys = [k for k in gates if k.endswith("_pass") or k in ("all_n_equal_5000", "unique_identities", "all_finite")]
    gates["all_gates_pass"] = all(bool(gates[k]) for k in gate_keys)
    gates["gates_evaluated"] = gate_keys
    body["e14_gates"] = gates
    (a.out / "e14_gates.json").write_text(json.dumps(body, indent=2) + "\n")
    print(json.dumps(gates, indent=1))
    for r in rows:
        print(f"{r['a']:22s} {r['b']:22s} rho={r['rho']:+.3f} partial|err={r['partial_rho_given_err']:+.3f}")
    return 0 if gates["all_gates_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
