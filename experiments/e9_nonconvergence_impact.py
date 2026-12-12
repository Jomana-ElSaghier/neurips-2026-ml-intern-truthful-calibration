"""Impact of temperature fits that missed the strict E9 criterion (audit, CPU).

Some L-BFGS-B fits stop with |f'| slightly above gtol = 1e-8 (flag
`converged: false` in the driver manifests). For each such checkpoint this
re-scores the test metrics at the Brent root of f' (the cross-check the fit
already records), substitutes them into the per-checkpoint table, and recomputes
every arm x pair correlation with final_analysis's own arm logic. Reports the
largest change in any metric and in any rho.

Usage: python experiments/e9_nonconvergence_impact.py --logits-dir DIR \
   --metrics results/final/e2e/metrics_from_logits.csv \
   --driver-manifests results/final/e2e/driver_manifests/*.gz --out impact.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.final_analysis import arm_filter, load_records  # noqa: E402
from src import calibration as C, data, evaluation, protocol  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits-dir", type=Path, required=True)
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--driver-manifests", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    fits = {}
    for m in a.driver_manifests:
        raw = gzip.decompress(m.read_bytes()) if m.suffix == ".gz" else m.read_bytes()
        for f in json.loads(raw)["temperature_fits"]:
            fits[f["name"]] = f
    bad = sorted(n for n, f in fits.items() if not f["converged"])
    recs = load_records(a.metrics)
    by_name = {r.name: i for i, r in enumerate(recs)}
    fixed = list(recs)
    rows, worst_metric_rel = [], 0.0
    for name in bad:
        path = a.logits_dir / f"{name}.npz"
        if not path.is_file():
            raise SystemExit(f"missing logits for {name}")
        cp = data.load_checkpoint(path, name=name)
        f = fits[name]
        z, y = C._prepare(cp.val_logits, cp.val_labels)
        g_fit = C._nll_and_grad(f["beta"], z, y)[1]
        g_brent = C._nll_and_grad(f["brent_beta"], z, y)[1]
        t_new = 1.0 / f["brent_beta"]
        probs = C.apply_temperature(cp.test_logits, t_new)
        old = recs[by_name[name]]
        rec = evaluation.evaluate_checkpoint(
            probs, cp.test_labels, specs=protocol.METRIC_SPECS, tie_policy="seeded_uniform",
            seed=0, name=name, trace=old.trace, epoch=old.epoch, temperature=t_new,
        )
        rel = max(abs(rec.values[k] - old.values[k]) / abs(old.values[k]) for k in protocol.METRIC_SPECS)
        worst_metric_rel = max(worst_metric_rel, rel)
        assert rec.err == old.err
        fixed[by_name[name]] = rec
        rows.append({"name": name, "beta_fit": f["beta"], "beta_brent": f["brent_beta"],
                     "beta_rel_diff": abs(f["beta"] - f["brent_beta"]) / f["brent_beta"],
                     "grad_at_fit": g_fit, "grad_at_brent": g_brent, "max_metric_rel_change": rel})

    arms = [("primary_pooled_err0.60", "pooled", protocol.ProtocolConfig().warmup),
            ("pooled_none", "pooled", protocol.warmup_none()),
            ("per_trace_mean_err0.60", "per_trace_mean", protocol.ProtocolConfig().warmup),
            ("per_trace_mean_none", "per_trace_mean", protocol.warmup_none())]
    worst_rho = 0.0
    for _, agg, warm in arms:
        ka, kb = arm_filter(recs, warm), arm_filter(fixed, warm)
        for x, yk in protocol.TABLE1_PAIRS:
            r0 = evaluation.correlate(ka, x, yk, aggregation=agg).rho
            r1 = evaluation.correlate(kb, x, yk, aggregation=agg).rho
            worst_rho = max(worst_rho, abs(r0 - r1))
    res = {"n_fits": len(fits), "n_not_converged_strict_e9": len(bad),
           "max_abs_grad_at_fit": max(abs(r["grad_at_fit"]) for r in rows) if rows else 0.0,
           "max_abs_grad_at_brent": max(abs(r["grad_at_brent"]) for r in rows) if rows else 0.0,
           "max_beta_rel_diff": max(r["beta_rel_diff"] for r in rows) if rows else 0.0,
           "max_metric_rel_change": worst_metric_rel,
           "arms_checked": [x[0] for x in arms],
           "max_abs_rho_change": worst_rho, "rows": rows}
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
