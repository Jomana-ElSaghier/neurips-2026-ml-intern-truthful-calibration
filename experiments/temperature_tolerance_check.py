"""Explain the Stage 8 vs Stage 10 temperature differences (audit, CPU).

For every checkpoint in --logits-dir whose fitted temperature differs between the
Stage 8 metrics.csv and the Stage 10 end-to-end metrics, evaluate the validation
NLL gradient d NLL / d beta (beta = 1/T) at both temperatures with the pinned
`src.calibration._nll_and_grad`. If both satisfy |f'| <= gtol (1e-8, E9), both are
valid solutions of the same convex problem and the difference is solver/build
round-off, not a methodological change.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import calibration as C, data  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits-dir", type=Path, required=True)
    ap.add_argument("--stage8-metrics", type=Path, required=True)
    ap.add_argument("--e2e-metrics", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    s8 = pd.read_csv(a.stage8_metrics).set_index("name")
    e2 = pd.read_csv(a.e2e_metrics).set_index("name")
    rows = []
    for path in sorted(a.logits_dir.glob("*.npz")):
        name = path.stem
        t8, t2 = s8.at[name, "temperature"], e2.at[name, "temperature"]
        if (np.isnan(t8) and np.isnan(t2)) or t8 == t2:
            continue
        cp = data.load_checkpoint(path, name=name)
        z, y = C._prepare(cp.val_logits, cp.val_labels)
        g8 = C._nll_and_grad(1.0 / t8, z, y)[1]
        g2 = C._nll_and_grad(1.0 / t2, z, y)[1]
        rows.append({"name": name, "T_stage8": t8, "T_stage10": t2, "rel_diff": abs(t2 - t8) / t8,
                     "grad_at_stage8_T": g8, "grad_at_stage10_T": g2})
    res = {
        "n_checkpoints_scanned": len(list(a.logits_dir.glob("*.npz"))),
        "n_with_temperature_difference": len(rows),
        "gtol": C.DEFAULT_GTOL,
        "all_within_gtol": all(abs(r["grad_at_stage8_T"]) <= C.DEFAULT_GTOL * 1.0000001
                               and abs(r["grad_at_stage10_T"]) <= C.DEFAULT_GTOL * 1.0000001 for r in rows),
        "max_abs_grad": max([max(abs(r["grad_at_stage8_T"]), abs(r["grad_at_stage10_T"])) for r in rows], default=0.0),
        "rows": rows,
    }
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
    return 0 if res["all_within_gtol"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
