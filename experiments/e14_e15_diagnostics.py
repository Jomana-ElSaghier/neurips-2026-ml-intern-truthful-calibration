"""E14/E15 evidence from the published per-checkpoint metrics (no logits needed).

E14 (validation gates on real data) - checks proposed in Stage 2 (RECONCILIATION_REPORT
section E) that can be evaluated from metrics.csv alone:
  C3  ConfCEcorr(qua,m) - ConfCE(qua,m) == err / n, exactly, for every checkpoint and m
  C7  LinCEcw(qua,m) <= ceil(n/m)/n ;  ConfCEcorr(qua,m) <= ceil(n/m)/n + 1/n
  finiteness, 4,000 unique (trace, epoch) identities, n == 5000
Gates needing logits (C5 identity at m = n, the scale checks against the mean
confidence / Brier loss) are listed as NOT RUN.

E15 (controlled secondary analyses) - exploratory only, never part of the Table 1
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
            "e15_note": "exploratory; not part of the Table 1 comparison; E15 unresolved"}
    (a.out / "e14_gates.json").write_text(json.dumps(body, indent=2) + "\n")
    print(json.dumps(gates, indent=1))
    for r in rows:
        print(f"{r['a']:22s} {r['b']:22s} rho={r['rho']:+.3f} partial|err={r['partial_rho_given_err']:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
