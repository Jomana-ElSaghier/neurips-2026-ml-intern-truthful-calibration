# Reproduction report — Table 1, within-model column, arXiv:2510.06388v2

*Truthful Calibration Errors for Multi-Class Prediction*, Table 1 (`tab:trend-spearman`, PDF p22).
Final report, Stage 10, 2026-12-12. Code: `Jomana-ElSaghier/neurips-2026-ml-intern-truthful-calibration`
branch `recovery/crash-safe-trainer`. Data: `JomanaElsaghier/s7-cifar100-table1-checkpoints`
revision `3f6d77e96ebb9e6ec06d9d1a1c5223af888ef79b`.

## Verdict

**Not reproduced quantitatively; the paper's qualitative pattern is reproduced.**

Under the approved protocol (E1–E12: pooled Spearman, warm-up keeps test err ≤ 0.60; 3,210 of
4,000 checkpoints), **0 of 24** reproduced correlations fall within the paper's printed ±, 1/24 with
a rounding allowance, 2/24 within the combined paper + our trace-level uncertainty, and 3/24 within
0.05. Mean |Δρ| = 0.205, max 0.568; the ordering of the 24 values agrees well (Spearman 0.887,
Pearson 0.943). No aggregation or warm-up arm tested gets more than 2/24 rows within the
rounding-aware ±, so the verdict does not depend on the open decisions E13 or E16.

What does reproduce: the two truthful fine-binned rows (err vs ConfCEcorr(qua,2000): 0.997 vs 0.998;
err vs LinCEcw(qua,2000): 0.994 vs 0.994), and the paper's central qualitative claim that truthful
errors agree across bin counts more than non-truthful ones (mean cross-bin ρ: ConfECE 0.45,
ConfCE 0.48, ConfCEcorr 0.71, LinCEcw 0.79; paper 0.12, 0.20, 0.54, 0.93).

## 1. What was run

| item | value |
|---|---|
| model / data | `mobilenetv3_small_100` (timm, ImageNet-pretrained), CIFAR-100; 50k train, 5k val / 5k test (seed 42) |
| pool | 40 traces (full + 2.5 %…97.5 % subsets) × 100 epochs = 4,000 checkpoints, 16.32 GB; paths and sizes match `logits_manifest_v3.json` (4,000/4,000, checked against the HF tree at the revision above) |
| provenance | Not the authors' checkpoints (none are released; Stage 4 class D). Re-trained with the paper's recipe (App. F p22); 11 traces were generated in Stage 7 with the crash-safe trainer (`96b3159`), which per the `96b3159` commit record matched the original trainer bit-for-bit in a 3-epoch A10G test (not re-run here) |
| metrics | pinned `src/` (E1–E10), temperature fitted on validation logits only (E9), metrics on test logits |
| per-checkpoint values | Stage 8 `results/table1/pooled_none/metrics.csv`; independently re-scored from the 4,000 NPZ files in Stage 10 (`e2e/`), identical correlations; `src/` metric/evaluation code unchanged since `2b8b638` |
| approved arm | pooled (E11), err ≤ 0.60 (E12): 3,210 checkpoints; traces `frac_025`…`frac_150` (six traces) have no epoch with err ≤ 0.60 and drop out entirely |
| analysis | `experiments/final_analysis.py`: each arm is an exact row filter of the per-checkpoint file followed by the drivers' own `evaluation.correlate`. It reproduces the four published Stage 8 arms to max |Δρ| = 0.0 |

## 2. All 24 rows (approved arm)

± (ours) = 1.96 × SD of a trace-cluster bootstrap (B = 2000); our own diagnostic, not the paper's
method (E13 is open). Full table: `table1_comparison.csv`.

| # | item 1 | item 2 | paper ρ ± | ours ρ | Δ | ± ours | pooled, no filter | per-trace, err ≤ 0.6 |
|---|---|---|---|---|---|---|---|---|
| 1 | err | ConfECE(fix,2000) | +0.972 ± 0.002 | +0.884 | −0.088 | 0.047 | +0.126 | +0.134 |
| 2 | err | ConfECE(fix,20) | −0.009 ± 0.033 | +0.182 | +0.191 | 0.168 | −0.194 | −0.212 |
| 3 | err | ConfECE(fix,5) | −0.277 ± 0.030 | +0.188 | +0.465 | 0.212 | −0.143 | −0.240 |
| 4 | ConfECE(fix,2000) | ConfECE(fix,20) | −0.006 ± 0.033 | +0.281 | +0.287 | 0.158 | +0.475 | +0.062 |
| 5 | ConfECE(fix,2000) | ConfECE(fix,5) | −0.285 ± 0.030 | +0.283 | +0.568 | 0.191 | +0.441 | +0.029 |
| 6 | ConfECE(fix,20) | ConfECE(fix,5) | +0.660 ± 0.019 | +0.784 | +0.124 | 0.046 | +0.814 | +0.598 |
| 7 | err | ConfCE(qua,2000) | +0.966 ± 0.002 | +0.914 | −0.052 | 0.030 | +0.364 | +0.220 |
| 8 | err | ConfCE(qua,20) | +0.045 ± 0.033 | +0.301 | +0.256 | 0.157 | +0.058 | −0.066 |
| 9 | err | ConfCE(qua,5) | −0.121 ± 0.032 | +0.248 | +0.369 | 0.202 | +0.014 | −0.157 |
| 10 | ConfCE(qua,2000) | ConfCE(qua,20) | +0.070 ± 0.033 | +0.353 | +0.283 | 0.156 | +0.340 | +0.095 |
| 11 | ConfCE(qua,2000) | ConfCE(qua,5) | −0.115 ± 0.032 | +0.319 | +0.434 | 0.201 | +0.308 | +0.060 |
| 12 | ConfCE(qua,20) | ConfCE(qua,5) | +0.652 ± 0.019 | +0.775 | +0.123 | 0.052 | +0.796 | +0.581 |
| 13 | err | ConfCEcorr(qua,2000) | +0.998 ± 0.000 | +0.997 | −0.001 | 0.003 | +0.998 | +0.782 |
| 14 | err | ConfCEcorr(qua,20) | +0.691 ± 0.017 | +0.789 | +0.098 | 0.076 | +0.876 | +0.152 |
| 15 | err | ConfCEcorr(qua,5) | +0.272 ± 0.031 | +0.518 | +0.246 | 0.156 | +0.574 | −0.065 |
| 16 | ConfCEcorr(qua,2000) | ConfCEcorr(qua,20) | +0.695 ± 0.017 | +0.795 | +0.100 | 0.075 | +0.880 | +0.172 |
| 17 | ConfCEcorr(qua,2000) | ConfCEcorr(qua,5) | +0.272 ± 0.031 | +0.530 | +0.258 | 0.162 | +0.582 | −0.034 |
| 18 | ConfCEcorr(qua,20) | ConfCEcorr(qua,5) | +0.642 ± 0.020 | +0.804 | +0.162 | 0.067 | +0.792 | +0.554 |
| 19 | err | LinCEcw(qua,2000) | +0.994 ± 0.000 | +0.994 | −0.000 | 0.006 | +0.997 | +0.706 |
| 20 | err | LinCEcw(qua,20) | +0.887 ± 0.007 | +0.660 | −0.227 | 0.106 | +0.695 | +0.765 |
| 21 | err | LinCEcw(qua,5) | +0.884 ± 0.007 | +0.713 | −0.171 | 0.083 | +0.746 | +0.778 |
| 22 | LinCEcw(qua,2000) | LinCEcw(qua,20) | +0.899 ± 0.006 | +0.668 | −0.231 | 0.100 | +0.702 | +0.724 |
| 23 | LinCEcw(qua,2000) | LinCEcw(qua,5) | +0.895 ± 0.007 | +0.719 | −0.176 | 0.078 | +0.752 | +0.725 |
| 24 | LinCEcw(qua,20) | LinCEcw(qua,5) | +0.997 ± 0.000 | +0.985 | −0.012 | 0.007 | +0.986 | +0.971 |

![paper vs ours](figures/fig1_paper_vs_ours.png)

## 3. Sensitivity: aggregation and warm-up

Full grid in `arms_summary.csv` / `arms_correlations.csv` (all 4,000 checkpoints, pinned values).

| arm | N | mean \|Δ\| | max \|Δ\| | within ± (strict / +0.001) | within 0.05 | rank agr. | Pearson |
|---|---|---|---|---|---|---|---|
| **pooled, err ≤ 0.60 (approved)** | 3210 | **0.2052** | 0.568 | 0 / 1 | 3 | **0.887** | 0.943 |
| pooled, no filter (Stage 8 primary) | 4000 | 0.2471 | 0.846 | 1 / 2 | 4 | 0.675 | 0.702 |
| pooled, drop first 4 epochs | 3840 | 0.2363 | 0.736 | 0 / 1 | 3 | 0.703 | 0.754 |
| pooled, drop first 9 epochs | 3640 | 0.2321 | 0.704 | 0 / 1 | 3 | 0.718 | 0.775 |
| per-trace mean, err ≤ 0.60 | 3210 (34 traces) | 0.2326 | 0.838 | 1 / 1 | 4 | 0.834 | 0.813 |
| per-trace mean, no filter | 4000 (40 traces) | 0.2422 | 1.078 | 1 / 1 | 5 | 0.674 | 0.732 |
| pooled, err ≤ 0.70 | 3499 | 0.2047 | 0.585 | 0 / 1 | 3 | 0.837 | 0.925 |
| pooled, err ≤ 0.50 | 2768 | 0.1854 | 0.524 | 0 / 0 | 5 | 0.888 | 0.939 |
| pooled, err ≤ 0.45 (best mean \|Δ\|) | 2468 | 0.1709 | 0.503 | 0 / 0 | 5 | 0.888 | 0.936 |

![warm-up threshold](figures/fig2_warmup_threshold.png)

- Warm-up filtering helps: rank agreement rises from 0.675 (no filter) to 0.887–0.902 for any
  threshold ≤ 0.65, and mean |Δ| falls by ~17 %. Below 0.65 the curve is flat or noisy (0.17–0.22),
  so the threshold is not identifiable from Table 1, and none of these thresholds reproduces the table.
- Pooled beats per-trace mean under the approved filter (0.205 vs 0.233; rank 0.887 vs 0.834).
  Without a filter the two tie (0.247 vs 0.242).
- **Correction to Stage 9.** Stage 9 reported err ≤ 0.6 halving the gap (0.2032 → 0.1011) and
  rank agreement 0.955. Those values came from per-checkpoint metrics computed outside the pinned
  pipeline, with temperatures ~2 % higher than the pinned E9 fit. With pinned values the same
  840-checkpoint sample gives 0.2617 → 0.2090 (rank 0.651 → 0.900). See
  `stage9_reconciliation.json` and `methodology_decisions.md` §1.1. E11/E12 are unchanged.

## 4. The ± values (E13)

The caption says the ± are "1.96 standard deviations" (p22) and says nothing more. No single-N
analytic formula fits the within-model column; the cross-model column fits Fisher-delta with
N ≈ 3,685–3,777. On our pool, an iid bootstrap over pooled checkpoints (or Fisher at N = 3,210)
reproduces the printed ± to a median 0.93× (row range 0.65–1.13), while trace-level resampling gives
4.8× and per-trace statistics 2.6–15×. **Inference:** the authors' ± treat the ~3.3k–3.7k pooled
checkpoints as independent draws. Their procedure cannot be pinned down exactly. Because
checkpoints within a trace are strongly dependent, those ± are about 5× narrower than run-to-run
variability, which makes "within ±" a very strict test for an independent re-training. Details:
`methodology_decisions.md` §2, `e13_*.csv`.

![E13 candidates](figures/fig3_e13_pm_candidates.png)

## 5. Why the numbers still differ

1. **Non-truthful coarse-bin rows (2–5, 8–12; the largest gaps).** The paper reports ≈ 0 or
   negative ρ; we get +0.18 to +0.35. These rows depend strongly on the fitted temperature. Stage 9's
   ~2 % different temperatures moved them most of the way to the paper (e.g. err vs ConfECE(fix,5):
   −0.177 with Stage 9 temperatures, +0.177 with pinned ones; paper −0.277), while the truthful rows
   barely moved (LinCEcw ≤ 0.01). The paper says only "L-BFGS" (p22): parameterisation, tolerance and
   stopping rule are unknown (E9 settings are ours). **Inference:** much of the non-truthful
   disagreement is likely temperature-fit sensitivity, which is the fragility the paper attributes to
   non-truthful errors. It cannot be tested without the authors' fit or the logits.
2. **LinCEcw coarse-bin rows (20–23).** Ours 0.66–0.72 vs paper 0.88–0.90. These rows are
   insensitive to temperature and stay far below the paper in every warm-up and aggregation arm (0.60–0.78), so they are
   **unexplained**. Candidates (untested): differences between our re-trained pool and the authors'
   runs (our six smallest-data traces never reach err ≤ 0.6), the classwise quantile-binning
   convention, or a different checkpoint population.
3. **ConfCEcorr coarse rows (14–18).** Ours are higher than the paper's (e.g. 0.52 vs 0.27). Under the
   C3 identity these differ from the ConfCE rows only by err/n, so they inherit the ConfCE behaviour
   plus err's own ranking.
4. **Pool provenance.** The pool is a re-training, not the authors' checkpoints; no seeds,
   checkpoints or evaluation scripts were released. Some disagreement is expected from this alone, and
   the paper's ± (checkpoint-level, §4) do not account for it.

Exploratory (E15, not part of the verdict): controlling for err, the cross-bin agreement of the
truthful metrics mostly vanishes (ConfCEcorr 2k-vs-20: 0.795 → partial 0.173; LinCEcw 2k-vs-20:
0.668 → 0.147). Their "binning robustness" here is largely their shared tracking of classification
error (`e15_partial_spearman.csv`).

## 6. Validation performed

- Test suite: 302 passed, 2 skipped (GPU-only trainer exactness harness; stale CPU harness for the
  superseded 7bf907d trainer), on commit with E1–E12 fingerprint `e456be51…`.
- Stage 8 arms recomputed from the per-checkpoint file: max |Δρ| = 0.0 for all four arms.
- End-to-end from the 4,000 checkpoints: every correlation identical (max |Δρ| = 0.0); see §7.
- Stage 9 values reproduced exactly from its own file (0.2032 / 0.1011 / 0.0973).
- E14 gates on all 4,000 checkpoints: C3 identity max relative error 4.3e-16; C7 bounds 0 violations;
  n = 5000 everywhere; 4,000 unique (trace, epoch); all finite (`e14_gates.json`).
- Analysis is deterministic: a second run into a fresh directory produced byte-identical CSV/JSON
  (seeded bootstrap; verified in Stage 10).

## 7. Limitations and reproducibility statement

- **End-to-end re-run from the logits (done 2026-12-12, after `HF_TOKEN_JOMANA` was provided).**
  All 4,000 NPZ files were re-scored with the pinned pipeline (`run_streaming_in_batches.py` →
  `reproduce_table1_streaming.py`, 8 batches, 68 min on 2 vCPU). The input digest equals Stage 8's
  (`4194a705…`), and every file's sha256 equals `logits_manifest_v3.json`. Metrics agree with Stage 8
  to ≤ 2.7e-7 relative (temperatures ≤ 7.3e-9, within the E9 tolerance on a different build). All
  408 arm × pair correlations are identical (max |Δρ| = 0.0). With the default
  `--warmup err_threshold:0.6`, the driver kept exactly the error ≤ 0.6 checkpoints on `frac_175`
  (79/100). Evidence: `e2e/e2e_from_logits.json`, `e2e/metrics_from_logits.csv`.
- Within-model column only; one architecture; one training run per trace; ConfECE/ConfCE
  definitions inferred (E1/E2); temperature-fit settings assumed (E9); E11/E12 are team conventions;
  E13–E16 are unapproved.
- Logit-dependent checks (C5 identity, loss-scale checks, test-example bootstrap) were not run;
  they need decisions under E14/E15 first.
- The OpenReview supplementary material (said in v1 to contain code) was not inspected (OpenReview
  blocks automated access).
- Disagreement is not evidence that the paper is wrong. It shows that an implementation consistent
  with the paper's stated definitions and recipe, trained independently, does not reproduce the
  printed values at their stated precision.

Artifact hashes: `PROJECT_STATE.json` → `artifacts`.
