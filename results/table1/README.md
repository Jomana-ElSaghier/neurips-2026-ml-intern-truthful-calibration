# Table 1 reproduction — within-model column

**Verdict: NOT REPRODUCED (values disagree at the reported tolerance)**

Paper: arXiv:2510.06388v2, Table 1 (p22) — MobileNetV3-Small-1.0, CIFAR-100, 40 traces × 100 epochs = 4,000 checkpoints.

## Headline numbers

| quantity | value |
| --- | --- |
| pairs compared | 24 |
| mean \|Δρ\| | 0.2471 |
| max \|Δρ\| | 0.8464 |
| within paper's ±pm | 1 / 24 |
| rank agreement (Spearman of the 24 values) | 0.6754 |
| Pearson of the 24 values | 0.7022 |

## Where it agrees and where it does not

Near-exact (the identity-adjacent metrics):

- `err` vs `ConfCEcorr(qua,2000)`: 0.99825 vs 0.998
- `err` vs `LinCEcw(qua,2000)`: 0.99666 vs 0.994
- `LinCEcw(qua,20)` vs `LinCEcw(qua,5)`: 0.98555 vs 0.997

Gross divergence, concentrated in the fixed-bin ECE family:

- `err` vs `ConfECE(fix,2000)`: 0.1256 vs 0.972 (Δ = −0.846)
- `err` vs `ConfCE(qua,2000)`: 0.3637 vs 0.966 (Δ = −0.602)
- `ConfECE(fix,2000)` vs `ConfECE(fix,5)`: 0.4413 vs −0.285 (Δ = +0.726)

The pattern is structural, not noise: two metrics reproduce to ~2×10⁻⁴ while the whole `ConfECE(fix,·)` block is displaced. An implementation consistent with the definitions stated in the paper does not reproduce the printed values.

## Arms (E11/E12 unresolved, so all four are reported)

| arm | checkpoints | aggregation |
| --- | --- | --- |
| `pooled_none` (primary) | 4,000 | pooled Spearman |
| `per_trace_mean_none` | 4,000 | per-trace Spearman, mean over 40 |
| `pooled_drop5` | 3,840 | pooled, first 4 epochs dropped |
| `pooled_drop10` | 3,640 | pooled, first 9 epochs dropped |

Sensitivity to the unresolved choices: `per_trace_mean` moves ρ by mean 0.233 (max 0.586); warm-up arms move it by 0.023–0.033. So the aggregation choice matters more than warm-up, and neither explains the gap to the paper.

## Validation

- Streaming driver vs the authors' CLI on 300 checkpoints: **max metric diff 0.0, max ρ diff 0.0**, identical `inputs_sha256`.
- All four arms share one `inputs_sha256` over the 4,000 files.
- Warm-up arms differ from the primary **only by row filtering** (max metric diff on shared rows: 0.0).
- Every reported ρ recomputed from `metrics.csv` reproduces exactly, pooled and per-trace alike.
- Dataset integrity: 4,000 `.npz`, 40 traces × epochs 1–100, 90 additive commits, no rewrites.

## Artifacts

Published on the Hugging Face dataset (private to the account that owns it):

- `results/table1/{pooled_none,per_trace_mean_none,pooled_drop5,pooled_drop10}/{metrics.csv,correlations.csv,manifest.json}`
- `results/table1/table1_reproduction.csv`, `table1_comparison.csv`, `sensitivity_analysis.csv`
- `results/table1/reproduction_report.md`, `reproduction_manifest.json`, `ACCEPTANCE.json`, `equivalence.json`
- `results/table1/reproduction_figures/fig{1,2,3}_*.png`

`ACCEPTANCE.json` records `all_passed: true`; `reproduction_manifest.json` carries the `decisions_sha256`, per-arm `inputs_sha256`, code commit `2b8b638`, and SHA-256 of every artifact.

## Limitations

- E11 (aggregation) and E12 (warm-up) are unresolved in the paper; four arms are reported rather than one hypothesis.
- No error-threshold warm-up filter: the paper states none, and inventing one would be fabrication.
- E13 unresolved: the paper's interval method is unknown. Intervals in `sensitivity_analysis.csv` are **our** cluster bootstrap over traces (500 replicates, seed 20261211), not the paper's.
- Within-model column only; one architecture; binning conventions inferred from prose.
- One checkpoint has a degenerate temperature fit (identity fallback); `temperature` is NaN there, no metric affected.
- This report does not assert the paper is wrong. It records that an implementation faithful to the stated definitions does not reproduce the printed values, and documents every choice that could explain the gap.
