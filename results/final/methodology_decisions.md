# Methodology decisions — final (E1–E16 approved)

Paper: arXiv:2510.06388v2, *Truthful Calibration Errors for Multi-Class Prediction*, Table 1
(`tab:trend-spearman`, `appendix.tex` l.886–928, PDF p22), within-model column; Appendix F
"Experimental Details and Reproducibility" (PDF p21–22).
Repository: `Jomana-ElSaghier/neurips-2026-ml-intern-truthful-calibration`, branch
`recovery/crash-safe-trainer`. Final version: 2026-12-12. The previous version of this file (E13–E16
still open) is kept in `archive/2026-12-12_fe1dfbb/methodology_decisions.md`.

**Approval.** E1–E10 were approved 2026-12-10 and E11–E12 on 2026-12-12 by the owner. E13–E16 were
approved 2026-12-12 by the auditor, under the owner's explicit written authorisation to finalise all of
E1–E16. Approval adopts a convention; it does not make anything author-specified.

Labels: **[Paper]** stated in v2 at the cited page · **[Inf]** inference from the paper · **[Team]**
convention chosen by this project · **[Post hoc]** fixed after the data were seen.

Pinned by `DECISIONS_SHA256 = e16c4607b9697982bab4cddc93183c9d38678c8fb9167a31ccfff8e07c6843c8`
(`src/protocol.py`; mirrored in `configs/protocol.yaml: decisions_digest`). The E1–E12 subset still
hashes to the previously published `e456be51…` (`E1_E12_SHA256`, tested), so no earlier decision changed.
A source edit to any E1–E16 text fails `verify_decisions()` and the build
(`tests/test_stage6_regressions.py`, `tests/test_protocol.py`).

## 1. Registry

| ID | Decision (approved value) | Basis | Impact on the reproduction |
|---|---|---|---|
| E1 | ConfECE = (1/n) Σ_B \|Σ_{i∈B}(c_i − z_i)\|, **fixed** bins | [Inf] Fig. 1 caption p3, p6, Fig. 3a magnitudes | defines rows 1–6 |
| E2 | ConfCE = (1/n²) Σ_B (Σ_{i∈B}(c_i − z_i))², **quantile** bins | [Inf] Def. 3.2 p6 first term | rows 7–12; with C3 also 13–18 |
| E3 | fixed bins right-closed ((j−1)/m, j/m], 0 ∈ I₁, float64 edges | [Team] over a [Paper] option (p5) | Stage 9: boundary conventions inert (identical ρ) |
| E4 | quantile ties in seeded uniform order (seed 0); `stable_index` as sensitivity | [Team]; tie order unknown | quantile rows |
| E5 | rank rule bin = ⌈i·m/n⌉ − 1 | [Paper] p5 | quantile rows |
| E6 | argmax lowest index; one float64 array gives r, c, z, err; logit argmax for a degenerate fit | [Team]; rule needed (p4) | err column; 1 degenerate fit (`frac_025` epoch 2) |
| E7 | float64 metrics; AMP off at evaluation | [Team] | numeric stability |
| E8 | empty bins contribute 0 | [Proof] | ConfECE(fix,2000): ≥ 19 guaranteed empty bins |
| E9 | temperature: convex 1-D solve in β = 1/T, L-BFGS-B, \|f′\| ≤ 1e-8, Brent cross-check, β ∈ [0, 1e4], start β = 1, maxiter 500 | objective/method [Paper] p22; settings [Team] | see §3: 31/4,000 fits stop at \|f′\| ≤ 2.9e-8, which changes no ρ |
| E10 | LinECE = norm of the per-bin sum | [Paper] Def. 2.1 p5 | LinCEcw rows |
| E11 | **pooled** Spearman over all kept checkpoints (primary); `per_trace_mean` sensitivity | [Team]; the paper never states its aggregation | primary vs per-trace: mean \|Δ\| 0.205 vs 0.233 |
| E12 | warm-up: keep a checkpoint iff **test error ≤ 0.60**; `none`, `drop_first:<n>`, other thresholds as sensitivity | mechanism [Paper] p22; **0.60 and the test split are [Team]**, not the authors' | 3,210/4,000 kept; six low-data traces drop out entirely; **test labels select checkpoints** (validation variant: same verdict) |
| E13 | ± = 1.96 × SD of a **trace-cluster bootstrap** of the pooled Spearman (B = 2000, seed 20261212, one generator per row); checkpoint-iid bootstrap as the paper-comparable sensitivity | [Team]; the paper's procedure is not recoverable | `ours_pm_trace_cluster_bootstrap` in `table1_comparison.csv` |
| E14 | validation gates (§4) | [Team]; the temperature gate is [Post hoc] | all gates pass (`e14_gates.json`) |
| E15 | secondary analyses: C3 identity, partial Spearman given err; exploratory, outside the verdict | [Team] (Stage 2 proposals) | `e15_partial_spearman.csv` |
| E16 | row PASS iff \|Δ\| ≤ √(pm_paper² + pm_E13²); table **reproduced iff ≥ 20/24**; strict and rounding-aware counts reported alongside | [Team], [Post hoc] | 2/24 → NOT REPRODUCED (same under every rule tried) |

Full E1–E10 wording and history: `docs/DECISIONS.md`.

## 2. E11 and E12 (re-verified)

**E11 — pooled.** Appendix F (p22) gives the trace counts (40 within-model) and the column is headed
"Within-Model Spearman"; neither says whether ρ is computed over the pooled checkpoints or averaged over
traces. Evidence on the pinned pipeline (`arms_summary.csv`): under the E12 filter, pooled agrees better
with the printed values than per-trace mean (mean |Δ| 0.2052 vs 0.2326; rank agreement 0.887 vs 0.834).
The E13 analysis (§3) also indicates that the printed ± were computed at the level of individual
checkpoints (N ≈ 3.3k–3.7k), which fits a pooled computation. *Alternatives:* per-trace mean
(kept as sensitivity). Not author-confirmed.

**E12 — err ≤ 0.60.** The paper states only: "use all available epochs except warm-up epochs (filtered
by classification error)" (p22). **0.60 is a project-selected threshold.** On all 4,000 checkpoints,
rank agreement with the 24 printed values is 0.675 with no filter and 0.887–0.902 for any threshold
≤ 0.65; mean |Δ| is flat (0.17–0.22) below 0.65 (`arms_summary.csv`, `figures/fig2_warmup_threshold.png`).
The threshold is therefore not identifiable from Table 1, and 0.60 lies on that plateau.
*Consequences recorded:* six low-data traces (`frac_025`–`frac_150`) never reach err ≤ 0.6 and contribute
nothing, which goes beyond filtering "warm-up epochs". If the printed ± are Fisher-like, they imply
N ≈ 3,530, i.e. err ≤ ~0.71 on our pool (§3). The verdict is NOT REPRODUCED for every threshold.
*Alternatives:* no filter; drop first k epochs; 0.50/0.70; a per-trace relative rule (not used, because
it would be new methodology).

*Leakage (audit 2026-12-12):* E12 reads **test-split** error, so test labels select checkpoints
(`audit/test_leakage_audit.md`). E12 is kept as approved and published, with this disclosed. A validation-split variant
(`leakage_correction/`) changes 14/4,000 selections and at most 0.0037 in any ρ, and gives the same verdict.
Recommendation for future use: filter on the validation split.

*Correction carried forward:* the Stage 9 numbers originally cited for E11/E12 (0.2032 → 0.1011) came
from per-checkpoint values computed outside the pinned pipeline (temperatures ~2 % higher). Pinned
values give 0.2471 → 0.2052 (`stage9_reconciliation.json`).

## 3. E13 — uncertainty

**Author statement (only one):** Table 1 caption, p22: *"The reported ± values denote 1.96 standard
deviations for confidence estimation."* arXiv v1 has no Table 1. The table-generating script named in
the TeX source (`scripts/generate_trend_spearman_table.py`) is not public. The OpenReview supplement was
not retrievable (OpenReview blocks automated access).

**Evidence** (`e13_*.csv`, `e13_summary.json`):
- No single-N closed form (Fisher-delta, Fieller 1.06, Bonett–Wright, t-style, (1−ρ²)/√N) fits all 24
  within-model ± once rounding is allowed for. The cross-model column fits Fisher-delta with N ∈ [3685, 3777].
- On our approved pool (N = 3,210), the checkpoint-iid bootstrap reproduces the printed ± to a median of
  0.93× (row range 0.64–1.08). The trace-cluster bootstrap is ~4.9× wider, the per-trace SE 2.6× and
  the per-trace SD 15×.
- Inference: the authors' SD treats pooled checkpoints as independent. Their exact procedure
  (bootstrap or analytic, B, seed, per-row N) cannot be identified.

**Approved:** primary ± = 1.96 × SD of a **trace-cluster bootstrap** (`src/uncertainty.py`). Traces are
the independent units of a re-training; checkpoints within a trace are strongly dependent, so an iid SD
understates run-to-run variability (~4.9× here). Sensitivity: checkpoint-iid bootstrap
(`ours_pm_checkpoint_bootstrap`), reported only to show comparability with the printed values.
*Alternatives rejected as primary:* checkpoint-iid (ignores dependence), Fisher analytic (same problem,
and does not fit the printed values), per-trace SE (it measures a different estimand, the per-trace
mean), no interval. The evaluation drivers write point estimates; intervals are computed from their
`metrics.csv` by `experiments/final_analysis.py`. Every driver manifest states this.

## 4. E14 — validation gates (all pass; `e14_gates.json`, `audit/`)

| gate | threshold | result |
|---|---|---|
| real-data contract | 100 classes, 5,000/5,000 val/test | enforced by `validate_evaluation_config` |
| decision digest | `verify_decisions()` | pass |
| inputs | 4,000 unique files, sha256 = `logits_manifest_v3.json` | pass; combined digest = Stage 8 `4194a705…` |
| C3 identity | ConfCEcorr − ConfCE = err/n, relative error ≤ 1e-9 | 4.3e-16 |
| C7 bounds | 0 violations | 0 (largest value 25 % of its bound) |
| temperature fits | strict-E9 non-convergences counted; each re-scored at its Brent root; pass iff no ρ changes | 31/4,000 with \|f′\| ≤ 2.9e-8; β off by ≤ 1.2e-8 relative; metrics ≤ 6.7e-7; **max \|Δρ\| = 0.0** |
| driver equivalence | CLI ≡ streaming, max difference 0.0 | 200 checkpoints × 2 warm-up arms: byte-identical `metrics.csv`, Δρ = 0.0 |

The temperature gate is **[Post hoc]**: it was set after the audit found that L-BFGS-B stops slightly
short of 1e-8 for 31 fits (29 in Stage 8). The code always flagged them (`converged: false`), but no gate
acted on the flag. E9 is unchanged. Gates that need logits beyond those above (the C5 identity,
loss-scale checks, a test-example bootstrap) were not adopted.

## 5. E15 — secondary analyses (exploratory)

(i) The C3 identity holds exactly (E14). (ii) Partial Spearman given err (`e15_partial_spearman.csv`):
the truthful metrics' cross-bin agreement is mostly their shared dependence on err (ConfCEcorr
2k-vs-20: 0.795 → 0.173; LinCEcw 2k-vs-20: 0.668 → 0.147); the non-truthful partials barely move.
These results inform interpretation only and are not part of the verdict.

## 6. E16 — success rule ([Post hoc])

Row PASS iff |ours − paper| ≤ √(pm_paper² + pm_E13²); the table counts as **reproduced** iff ≥ 20/24 rows
pass; a qualitative check (truthful families have higher mean cross-bin ρ than non-truthful ones) is
reported separately. Result (`e16_verdict.json`): 2/24 rows pass → quantitatively **NOT REPRODUCED**; the overall verdict on the claim is **INCONCLUSIVE**; strict printed ±
0/24, rounding-aware 1/24, |Δ| ≤ 0.05 3/24; qualitative pattern **holds**. The rule was fixed after the
results were known. That does not bias the verdict: no candidate rule gives more than 3/24.

## 7. Consistency

`src/protocol.py`, `configs/protocol.yaml`, `docs/DECISIONS.md`, this file, `PROJECT_STATE.json` and
`reproduction_report.md` carry the same statuses and values. `tests/test_config_consistency.py`
checks YAML against code (E11–E16 values, E13 settings, E14 thresholds, the E16 rule and the digest), and
`tests/test_protocol.py` checks that no decision is unresolved.
