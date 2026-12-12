# Test-data leakage audit: checkpoint selection (E12 warm-up filter)

Date: 2026-12-12. Code audited at `c1e1738` (`recovery/crash-safe-trainer`). Evidence was read from the code itself,
not from variable names or documentation.

## Finding

**Test labels are used to select checkpoints. This is test-data leakage in the selection step.**
The approved E12 rule keeps a checkpoint when its **test-split** classification error is ≤ 0.60. The documentation
said so (`A-WARMUP-SPLIT`: "E12's filter uses test-split classification error … mildly optimistic"), but it was
never called leakage. The Table 1 comparison therefore is not an evaluation on a test set left untouched by selection.

Measured impact: negligible. A leakage-free variant that reads the same threshold from the validation split changes
14 of 4,000 inclusion decisions and no ρ by more than 0.0037. The verdict is unchanged.

## Where each quantity comes from

| step | file : function (line) | split / labels | evidence |
|---|---|---|---|
| data split | `experiments/make_split.py: split_eval_split` (l.43–51) | official 10k CIFAR-100 test set → seed-42 permutation: first 5,000 = **validation**, last 5,000 = **test** (disjoint) | code |
| training | `experiments/train_pool.py: main` (l.231–236, 299–342) | 50k training images only; validation and test logits are written every epoch; no early stopping, no checkpoint selection | code |
| temperature fit | `src/calibration.py: fit_temperature(val_logits, val_labels)`, called from `reproduce_table1.py` l.156 and `reproduce_table1_streaming.py` l.116 | **validation only** | `tests/test_stage6_regressions.py::test_leakage_*` (changing test labels or logits leaves T unchanged) |
| metrics | `src/evaluation.py: evaluate_checkpoint(test_probs, cp.test_labels)` (l.196–273) | test | code |
| `err` used by the filter | `src/evaluation.py: predict` (l.105–146): `err = 1 − mean(r == y)`, with `y = test_labels` passed from the driver | **test** | code; `tests/test_leakage_split.py::test_e12_filter_reads_test_split_error` |
| threshold 0.60 applied | `src/protocol.py: WarmupPolicy.keep_record` (l.259–272); called as `warmup.keep_record(rec.err)` in `experiments/reproduce_table1.py` l.175, `experiments/reproduce_table1_streaming.py` l.125 and `experiments/final_analysis.py: arm_filter` l.96 | **test** | code |
| order of operations | every checkpoint is fitted and scored, *then* filtered; the filtered records feed `correlate` | selection uses the same test labels that are evaluated | code |

## Consistency across stages

| stage / artifact | selection rule | uses test labels? |
|---|---|---|
| Stage 8 published arms (`pooled_none`, `per_trace_mean_none`, `pooled_drop5`, `pooled_drop10`) | none, or by epoch number | **no** |
| Stage 9 warm-up grid (840-checkpoint sample) | err threshold; its `err` column equals the test error exactly (`stage9_reconciliation.json: err_identical`) | **yes** |
| Stage 10 final release (`results/final`, approved arm) | E12, test err ≤ 0.60 | **yes** |
| streaming driver and CLI | the same `keep_record(rec.err)` call; byte-identical outputs (`audit/cli_streaming_equivalence.json`) | **yes** (identically) |
| E13 bootstrap, E16 verdict | computed on the selected pool | inherit the selection |

No test information reaches temperature fitting or the metric definitions. The other protocol decisions (E11 pooled,
E13, E16) were *chosen* partly by comparing arms against the paper's printed values. That is tuning to the paper's
table, not to test labels; it is disclosed and labelled post hoc where it applies.

## Corrective analysis (no retraining; separate, published outputs unchanged)

Validation error was not stored anywhere, so it was computed for all 4,000 checkpoints from their validation logits
and labels (`experiments/compute_validation_error.py`, CPU, 11 min wall clock; batches downloaded and deleted). The run
re-hashed every file (all 4,000 sha256 equal `logits_manifest_v3.json`) and recomputed the test error as a
cross-check (equal to the published `err` within 1e-12 for all 4,000). Then `experiments/leakage_corrected_analysis.py`
re-ran the approved analysis with the filter reading **validation** error. Metrics, temperatures, E11, the 0.60 value,
E13 and E16 are unchanged.

| err ≤ 0.60 filter on | checkpoints | traces | mean \|Δ\| | within printed ± (strict / +0.001) | rank agr. | E16 rows | verdict |
|---|---|---|---|---|---|---|---|
| test split (published E12) | 3,210 | 34 | 0.2052 | 0 / 1 | 0.887 | 2/24 | NOT REPRODUCED |
| **validation split (leakage-free)** | 3,222 | 34 | 0.2058 | 0 / 1 | 0.887 | 2/24 | NOT REPRODUCED |

- 3,209 checkpoints are selected by both filters; 1 only by the test filter, 13 only by the validation filter.
  Validation and test error correlate at Spearman 0.997 across the 4,000 checkpoints; the largest single difference is
  0.039. No checkpoint lies within 1e-9 of 0.60 on either split, so rounding cannot flip a decision.
- Largest change in any of the 24 ρ: **0.0037**. Full results: `leakage_correction/table1_comparison_valfilter.csv`,
  `arms_valfilter_summary.csv` (thresholds 0.40–0.95 on both splits), `selection_overlap.json`, `summary.json`.

## Scientific implications

1. The published approved-arm numbers come from a selection that used test labels. They should not be described as
   an unbiased held-out test evaluation. Because the reported quantity is a correlation *across checkpoints* and not a
   test-set performance estimate, the leakage cannot inflate a score. It can only change which checkpoints are
   correlated. Measured, that change is ≤ 0.004 in ρ.
2. The verdict (INCONCLUSIVE: qualitative pattern reproduced, printed values not) holds under both splits.
3. The paper's own Appendix F does not say which split its warm-up filter uses. If the authors also filtered on
   test error, our E12 matches them more closely; that is unknown.

## Corrective actions taken

- This audit, the validation-error table and the leakage-free analysis are published alongside, not instead of, the
  original outputs (nothing overwritten).
- `tests/test_leakage_split.py` pins the behaviour: E12 reads test error (so docs cannot drift from the code), and the
  validation helper uses the pipeline's argmax rule.
- The reports, README, Space and dataset cards state the leakage and the validation-split result.
- Recommendation for any future use of this pipeline: filter warm-up on the validation split (a one-line change to
  which `err` `keep_record` reads). The approved E12 was not silently changed; it remains as published and disclosed.
