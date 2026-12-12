# Reproduction report — Table 1, within-model column, arXiv:2510.06388v2

*Truthful Calibration Errors for Multi-Class Prediction* (arXiv:2510.06388v2), Table 1
(`tab:trend-spearman`, PDF p22) and Appendix F (PDF p21–22). Final audited report, 2026-12-12.
Code: `Jomana-ElSaghier/neurips-2026-ml-intern-truthful-calibration`, branch `recovery/crash-safe-trainer`.
Data: `JomanaElsaghier/s7-cifar100-table1-checkpoints` (checkpoints unchanged since revision
`3f6d77e96ebb9e6ec06d9d1a1c5223af888ef79b`). The previous version of this report is in
`archive/2026-12-12_fe1dfbb/`.

## Verdict: **INCONCLUSIVE**

The paper's claim is neither verified nor falsified by this experiment.

- **Reproduced (qualitative):** truthful errors agree across bin counts more than non-truthful ones (mean cross-bin ρ:
  ConfECE 0.45, ConfCE 0.48 vs ConfCEcorr 0.71, LinCEcw 0.79; paper 0.12, 0.20 vs 0.54, 0.93). The two truthful
  fine-binned rows match (err vs ConfCEcorr(qua,2000): 0.997 vs 0.998; err vs LinCEcw(qua,2000): 0.994 vs 0.994).
- **Not reproduced (quantitative):** under the approved protocol (E1–E16), **2 of 24** reproduced correlations agree with
  the paper within the combined paper + reproduction uncertainty (E16 rule, which needs ≥ 20/24). 0/24 lie within the
  printed ± alone, 1/24 with a rounding allowance, and 3/24 within 0.05. Mean |Δρ| = 0.205, max 0.568. The ordering
  of the 24 values agrees well (Spearman 0.887, Pearson 0.943).
- **Why not falsified:** this is an independent re-training; the authors' checkpoints and scripts are unreleased. The
  protocol details the table depends on are unstated (warm-up threshold and split, aggregation, ± procedure, L-BFGS
  settings). The largest gaps are in rows that react strongly to the temperature fit (§7). The experiment cannot show
  that the authors' numbers are wrong.
- **Engineering:** independently verified. An end-to-end re-run from all 4,000 checkpoints gives every published
  correlation exactly, and an audit that imports nothing from `src/` re-derives all 408.
- **Test-label use in selection (audit finding, §3a):** the approved warm-up filter (E12) reads **test-split** error,
  so test labels decide which checkpoints are pooled. With the same filter on the validation split, 14 of 4,000
  selections change, no ρ moves by more than 0.0037, and the verdict is identical.

## 1. Objective and paper methodology

Objective: independently reproduce the within-model column of Table 1. It reports Spearman correlations
between classification error and four calibration-error families (ConfECE on fixed bins; ConfCE,
ConfCEcorr and LinCEcw on quantile bins; m ∈ {5, 20, 2000}) and among bin counts within a family, over
training checkpoints of `mobilenetv3_small_100` on CIFAR-100.

Stated in the paper (Appendix F, p21–22) **[Paper]**: CIFAR-100 via torchvision; official 50k training
split; the 10k test split partitioned into 5,000 validation and 5,000 test examples with seed 42.
Validation is used only for post-hoc scaling; all tables are on the test split. ImageNet-pretrained timm
models, 224×224, SGD momentum 0.9, lr 1e-3, weight decay 5e-4, cosine schedule, batch 256, 100 epochs,
mixed precision. Within-model: 40 traces (full data plus 2.5 %…97.5 % subsets). Per-epoch temperature
scaling fitted on validation logits with L-BFGS. "All available epochs except warm-up epochs (filtered
by classification error)". The ± "denote 1.96 standard deviations for confidence estimation" (Table 1
caption).

Not stated, and therefore decided by this project (`methodology_decisions.md`): the ConfECE/ConfCE
formulas (E1/E2, inferred), bin conventions (E3–E5), argmax ties (E6), precision (E7), L-BFGS settings
(E9), aggregation (E11), warm-up threshold (E12), the ± procedure (E13), validation gates (E14),
secondary analyses (E15) and the success rule (E16).

## 2. Data, checkpoints and setup

| item | value | evidence |
|---|---|---|
| checkpoints | 40 traces × epochs 1–100 = 4,000 NPZ (val + test logits and labels), 16.32 GB | `logits_manifest_v3.json`; `audit/independent_audit.json` (C) |
| integrity | every file's sha256, computed locally from its bytes, equals the manifest; combined inputs digest `4194a705…` equals Stage 8's | `e2e/inputs_from_logits.json`; `audit/independent_audit.json` (B) |
| provenance | a re-training with the paper's recipe, **not the authors' checkpoints** (none are released). 11 traces were generated in Stage 7 by the crash-safe trainer (`96b3159`; its 3-epoch GPU exactness test is recorded in that commit, not re-run here) | Stage 4/7 records |
| evaluation | pinned `src/` (E1–E10); temperature fitted on validation logits only; metrics on test logits | `src/`, `tests/test_calibration.py` (leakage tests) |
| approved pool | pooled, test err ≤ 0.60 → **3,210** checkpoints from 34 traces (≥ 79 per contributing trace); `frac_025`…`frac_150` contribute none; no checkpoint has err exactly 0.6 | `audit/independent_audit.json` (F) |
| compute | CPU only (2 vCPU sandbox); no training, no GPU; 0 USD in this stage | `PROJECT_STATE.json` |

## 3. Evaluation pipeline and its verification

`reproduce_table1_streaming.py` (one checkpoint in memory at a time) and `reproduce_table1.py` (CLI)
call the same functions in the same order: load → `fit_temperature` (validation) → `apply_temperature`
(test) → `evaluate_checkpoint` → `correlate` → `write_run`. Each checkpoint's metrics depend only on its
own logits, so every warm-up and aggregation arm is an exact row filter of one per-checkpoint table
(`experiments/final_analysis.py`).

| claim | how verified | result |
|---|---|---|
| CLI ≡ streaming driver | both run on `frac_175` + `full` (200 ckpts), warm-up `err_threshold:0.6` and `none` | `metrics.csv` byte-identical; max Δρ 0.0; same input digest and kept flags (`audit/cli_streaming_equivalence.json`) |
| end-to-end from logits | all 4,000 NPZ re-scored in 8 batches (67.5 min) | `e2e/` |
| e2e vs Stage 8 metrics | element-wise | err identical; metrics ≤ 2.7e-7 relative; temperatures ≤ 7.3e-9 relative; same degenerate fit |
| all 408 correlations (17 arms × 24 pairs) | independent code (pandas/scipy, no `src/`) from both the Stage 8 and the e2e metric tables | max \|Δρ\| = **0.0** against `arms_correlations.csv`; every N and unit count matches (`audit/independent_audit.json` D) |
| 24 paper values | parsed from the v2 TeX source (`appendix.tex`, sha256 `55405359…`) | equal to `configs/table1.yaml`, `src/protocol.py` and `table1_comparison.csv`; your 11 listed values also match (A) |
| 24-row comparison | deltas and E16 outcomes recomputed independently | all match (E) |
| warm-up filter | driver default on real data | `frac_175`: 79/100 kept = {err ≤ 0.6}; across both drivers |
| floating-point differences | gradient at both temperatures for all 61 checkpoints whose T differs | the differences come from L-BFGS-B stopping points within ~1e-8 of the optimum (`audit/temperature_diff_61_checkpoints.json`); see next row |
| strict E9 convergence | 31/4,000 fits (29 in Stage 8) stop at \|f′\| ≤ 2.9e-8, above the 1e-8 criterion | re-scored at the Brent root: β ≤ 1.2e-8 rel., metrics ≤ 6.7e-7 rel., **no ρ changes** in any arm (`audit/e9_nonconvergence_impact.json`) |

## 3a. Test-data leakage in checkpoint selection

`src/evaluation.py: predict` computes `err` from the **test** labels, and `WarmupPolicy.keep_record(rec.err)` applies
the E12 threshold in both drivers and in `final_analysis.py`. Test labels therefore select the pool. Temperature
fitting uses validation data only. Validation error for all 4,000 checkpoints was computed from their validation logits
(`leakage_correction/validation_error_4000.csv`; file hashes re-verified). With the threshold applied to the validation
split, 3,222 checkpoints are kept (3,209 in common with the test filter). Mean |Δ| = 0.2058 vs 0.2052, rank agreement
0.887 in both, E16 2/24 in both, and the largest change in any ρ is 0.0037. Full audit:
`audit/test_leakage_audit.md`; tables: `leakage_correction/`.

## 4. All 24 Table 1 comparisons (approved protocol)

± (ours) = E13 trace-cluster bootstrap (1.96 × SD, B = 2000). Relative difference is shown only where
|paper ρ| ≥ 0.1. "Printed ±" uses the paper's ± alone; E16 uses √(pm_paper² + pm_ours²). Full table with
sensitivity columns: `table1_comparison.csv`.

| # | item 1 | item 2 | paper ρ ± | ours ρ ± | \|Δ\| | rel. | within printed ± | E16 |
|---|---|---|---|---|---|---|---|---|
| 1 | err | ConfECE(fix,2000) | +0.972 ± 0.002 | +0.884 ± 0.046 | 0.088 | 9 % | no | **FAIL** |
| 2 | err | ConfECE(fix,20) | −0.009 ± 0.033 | +0.182 ± 0.162 | 0.191 | — | no | **FAIL** |
| 3 | err | ConfECE(fix,5) | −0.277 ± 0.030 | +0.188 ± 0.210 | 0.465 | 168 % | no | **FAIL** |
| 4 | ConfECE(fix,2000) | ConfECE(fix,20) | −0.006 ± 0.033 | +0.281 ± 0.160 | 0.287 | — | no | **FAIL** |
| 5 | ConfECE(fix,2000) | ConfECE(fix,5) | −0.285 ± 0.030 | +0.283 ± 0.190 | 0.568 | 199 % | no | **FAIL** |
| 6 | ConfECE(fix,20) | ConfECE(fix,5) | +0.660 ± 0.019 | +0.784 ± 0.047 | 0.124 | 19 % | no | **FAIL** |
| 7 | err | ConfCE(qua,2000) | +0.966 ± 0.002 | +0.914 ± 0.030 | 0.052 | 5 % | no | **FAIL** |
| 8 | err | ConfCE(qua,20) | +0.045 ± 0.033 | +0.301 ± 0.156 | 0.256 | — | no | **FAIL** |
| 9 | err | ConfCE(qua,5) | −0.121 ± 0.032 | +0.248 ± 0.199 | 0.369 | 305 % | no | **FAIL** |
| 10 | ConfCE(qua,2000) | ConfCE(qua,20) | +0.070 ± 0.033 | +0.353 ± 0.157 | 0.283 | — | no | **FAIL** |
| 11 | ConfCE(qua,2000) | ConfCE(qua,5) | −0.115 ± 0.032 | +0.319 ± 0.191 | 0.434 | 377 % | no | **FAIL** |
| 12 | ConfCE(qua,20) | ConfCE(qua,5) | +0.652 ± 0.019 | +0.775 ± 0.056 | 0.123 | 19 % | no | **FAIL** |
| 13 | err | ConfCEcorr(qua,2000) | +0.998 ± 0.000 | +0.997 ± 0.003 | 0.001 | 0 % | no | **PASS** |
| 14 | err | ConfCEcorr(qua,20) | +0.691 ± 0.017 | +0.789 ± 0.076 | 0.098 | 14 % | no | **FAIL** |
| 15 | err | ConfCEcorr(qua,5) | +0.272 ± 0.031 | +0.518 ± 0.162 | 0.246 | 90 % | no | **FAIL** |
| 16 | ConfCEcorr(qua,2000) | ConfCEcorr(qua,20) | +0.695 ± 0.017 | +0.795 ± 0.076 | 0.100 | 14 % | no | **FAIL** |
| 17 | ConfCEcorr(qua,2000) | ConfCEcorr(qua,5) | +0.272 ± 0.031 | +0.530 ± 0.157 | 0.258 | 95 % | no | **FAIL** |
| 18 | ConfCEcorr(qua,20) | ConfCEcorr(qua,5) | +0.642 ± 0.020 | +0.804 ± 0.067 | 0.162 | 25 % | no | **FAIL** |
| 19 | err | LinCEcw(qua,2000) | +0.994 ± 0.000 | +0.994 ± 0.006 | 0.000 | 0 % | no* | **PASS** |
| 20 | err | LinCEcw(qua,20) | +0.887 ± 0.007 | +0.660 ± 0.107 | 0.227 | 26 % | no | **FAIL** |
| 21 | err | LinCEcw(qua,5) | +0.884 ± 0.007 | +0.713 ± 0.084 | 0.171 | 19 % | no | **FAIL** |
| 22 | LinCEcw(qua,2000) | LinCEcw(qua,20) | +0.899 ± 0.006 | +0.668 ± 0.100 | 0.231 | 26 % | no | **FAIL** |
| 23 | LinCEcw(qua,2000) | LinCEcw(qua,5) | +0.895 ± 0.007 | +0.719 ± 0.073 | 0.176 | 20 % | no | **FAIL** |
| 24 | LinCEcw(qua,20) | LinCEcw(qua,5) | +0.997 ± 0.000 | +0.985 ± 0.007 | 0.012 | 1 % | no | **FAIL** |

\*Row 19: |Δ| = 0.00025 against a printed 0.000, which is within the rounding of the printed values
(the rounding-aware count is 1/24).

![paper vs ours](figures/fig1_paper_vs_ours.png)

## 5. Sensitivity (aggregation and warm-up; all 4,000 checkpoints)

| arm | N | mean \|Δ\| | max \|Δ\| | within printed ± (strict / +0.001) | rank agr. |
|---|---|---|---|---|---|
| **pooled, err ≤ 0.60 (approved)** | 3210 | **0.2052** | 0.568 | 0 / 1 | **0.887** |
| pooled, no filter (Stage 8 primary) | 4000 | 0.2471 | 0.846 | 1 / 2 | 0.675 |
| pooled, drop first 4 / 9 epochs | 3840 / 3640 | 0.2363 / 0.2321 | 0.736 / 0.704 | 0 / 1 | 0.703 / 0.718 |
| per-trace mean, err ≤ 0.60 | 3210 (34 traces) | 0.2326 | 0.838 | 1 / 1 | 0.834 |
| per-trace mean, no filter | 4000 (40 traces) | 0.2422 | 1.078 | 1 / 1 | 0.674 |
| pooled, err ≤ 0.70 / 0.50 / 0.45 | 3499 / 2768 / 2468 | 0.2047 / 0.1854 / 0.1709 | 0.585 / 0.524 / 0.503 | 0 / ≤ 1 | 0.837 / 0.888 / 0.888 |

Full grid in `arms_summary.csv`; see also `figures/fig2_warmup_threshold.png`. No arm gets more than 2/24
rows within the rounding-aware printed ±, so the verdict does not depend on E11 or E12.

## 6. Statistical methodology

- **Point estimates:** Spearman ρ with mid-ranks (`scipy.stats.spearmanr`), pooled over kept checkpoints (E11).
- **Uncertainty (E13, project convention):** 1.96 × SD of a trace-cluster bootstrap (B = 2000, seed
  20261212, one generator per row; `src/uncertainty.py`). Sensitivity: checkpoint-iid bootstrap. The
  paper's procedure is not recoverable. Its printed ± behave like a checkpoint-level SD with
  N ≈ 3.3k–3.7k: our iid bootstrap matches them to a median 0.93×, while the cluster bootstrap is
  ~4.9× wider (`e13_*.csv`, `figures/fig3_e13_pm_candidates.png`). Within-trace dependence is therefore
  material, and the printed ± are a very narrow tolerance for an independent re-training.
- **Success rule (E16, post hoc):** see §4. The verdict is the same under every rule considered.
- **Exploratory (E15):** partial Spearman given err (`e15_partial_spearman.csv`). The truthful metrics'
  cross-bin agreement is mostly their shared dependence on err.

## 7. Why the values differ (explanation, with confidence levels)

1. **Non-truthful coarse-bin rows (2–5, 8–12; the largest gaps).** The paper has ≈ 0 or negative ρ;
   ours are +0.18 to +0.35. These rows depend strongly on the temperature fit. Per-checkpoint values from
   a non-pinned path with ~2 % higher temperatures (Stage 9) moved them most of the way to the paper
   (e.g. err vs ConfECE(fix,5): −0.177 vs pinned +0.177; paper −0.277), while the truthful rows moved
   ≤ 0.01 (`stage9_reconciliation.csv`). **Inference, not tested:** much of this gap is temperature-fit
   sensitivity, the fragility the paper attributes to non-truthful errors. The authors' L-BFGS settings
   are unknown.
2. **LinCEcw coarse rows (20–23).** Ours are 0.66–0.72, the paper's 0.88–0.90. They are insensitive to
   temperature and stay at 0.60–0.78 in every arm. **Unexplained.** Candidates, all untested: differences
   between our re-trained pool and the authors' runs, the classwise quantile-binning convention, or the
   checkpoint population.
3. **ConfCEcorr coarse rows (14–18).** Ours are higher (e.g. 0.52 vs 0.27). These metrics differ from
   ConfCE exactly by err/n (C3, verified to 4.3e-16), so they inherit the ConfCE behaviour plus err's own
   ranking.
4. **Pool provenance.** This is an independent re-training; seeds, checkpoints and evaluation scripts
   were not released. Run-to-run variation (our cluster ±) is several times larger than the printed ±.

## 8. Deviations from the paper

| aspect | paper | this reproduction |
|---|---|---|
| checkpoints | authors' runs (unreleased) | re-trained with the stated recipe |
| ConfECE/ConfCE formulas, bin conventions, ties | not fully specified | inferred / project conventions E1–E8 |
| L-BFGS settings | "L-BFGS" | β-parameterised L-BFGS-B, \|f′\| ≤ 1e-8, Brent cross-check (E9) |
| aggregation | not stated | pooled (E11) |
| warm-up threshold | "filtered by classification error", no value or split | err ≤ 0.60 on the **test** split (E12, project-selected; validation-split variant in §3a) |
| ± procedure | "1.96 standard deviations" | trace-cluster bootstrap (E13, project convention) |
| success criteria | none | E16 rule (post hoc) |

## 9. Limitations

- Not the authors' checkpoints; one training run per trace; within-model column only.
- E1/E2 are inferred definitions; E3–E9 settings and E11–E16 are project conventions. 0.60 (E12) and the
  E13 procedure are **not** author-specified.
- E14's temperature gate and E16's rule were fixed after the data were seen (labelled post hoc).
- The approved warm-up filter uses test labels to select checkpoints (§3a). This is disclosed, and a validation-split
  variant is reported. The published approved-arm numbers are not an evaluation on a test set untouched by selection.
- 31 temperature fits miss the strict E9 criterion by < 3e-8. This is immaterial (no ρ changes), but E9's
  solver could be tightened, e.g. with a Brent polish.
- Not run: the logit-dependent C5 identity, the loss-scale checks, a test-example bootstrap, the C6 noise
  band; the OpenReview supplementary material was not inspected (automated access is blocked).
- Disagreement does not show the paper is wrong. It shows that an implementation consistent with the
  stated definitions and recipe, trained independently, does not reproduce the printed values at their
  stated precision.

## 10. Reproducibility

Step-by-step commands: `reproducibility_instructions.md`. Artifact sha256s: `PROJECT_STATE.json` →
`artifacts`. Audit evidence: `audit/`. End-to-end evidence: `e2e/`.
