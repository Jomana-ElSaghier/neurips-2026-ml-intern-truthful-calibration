# Implementation decisions

**Paper:** arXiv:2510.06388v2, *Truthful Calibration Errors for Multi-Class Prediction*.
**Repository:** `Jomana-ElSaghier/neurips-2026-ml-intern-truthful-calibration`, default branch `main`.
**Approved:** E1-E10 on 2026-12-10 (Stage 5 authorisation). E11-E12 on 2026-12-12 (Stage 10
authorisation). E13-E16 on 2026-12-12 by the auditor under the owner's written authorisation to
finalise all decisions. **No decision is open.** Full final record with evidence, alternatives and
impact: `results/final/methodology_decisions.md`. Digest of E1-E16: `e16c4607...`; the E1-E12
subset still hashes to `e456be51...`.

Status labels: **[Paper]** stated in v2 at the cited page; **[Inf]** strong inference, not written in the paper; **[Assume]** chosen by the team.

## Metric library (approved, binding)

| ID | Decision | Value | Status | Source of the value |
|---|---|---|---|---|
| E1 | ConfECE definition | `(1/n) * sum_B abs(sum_{i in B}(c_i - z_i))`, built on **fixed** bins | [Inf] | Fig. 1 caption p3; p6 "usual confidence aggregation"; Fig. 3a magnitudes |
| E2 | ConfCE definition | `(1/n^2) * sum_B (sum_{i in B}(c_i - z_i))^2`, built on **quantile** bins | [Inf] | Def. 3.2 p6 first term; Fig. 3b magnitudes |
| E3 | Fixed-bin boundaries | right-closed `((j-1)/m, j/m]`, `0 in I_1`; edges `arange(1,m+1)/m` in float64; clip to `[0,1]` and count; `c = 1.0` goes to the last bin | [Assume] over a [Paper] option (p5) |
| E4 | Quantile tie order | `seeded_uniform` (primary); `stable_index` available as a sensitivity arm | [Assume]; tie order is [Unknown] in the paper |
| E5 | Quantile index arithmetic | 1-based rank `i`; `bin = (i*m - 1) // n`, i.e. `ceil(i*m/n) - 1` | [Paper] p5 `(j-1)n/m < i <= jn/m` |
| E6 | Argmax tie rule | lowest index; **one** float64 probability array yields `r`, `c`, `z` and `err`. Only for a degenerate temperature fit (`beta = 0`, uniform limit) is `r` taken from the logits, since every finite positive `T` preserves the logit argmax (Stage 6, B1) | [Assume]; the rule is [Unknown], but must be fixed (p4) |
| E7 | Precision | logits stored fp32 or better; softmax / temperature / metrics in float64; AMP off at evaluation | [Assume] |
| E8 | Empty bins | contribute `0` (empty sum); never used as a denominator | [Proof] |
| E9 | Temperature fit | 1-D convex solve in `beta = 1/T`; L-BFGS-B (SciPy, `ftol` disabled); Brent root of `f'` as cross-check (recorded, not substituted); convergence `|f'| <= 1e-8`; report `log T`; flag bound hits. Settings: `beta in [0, 1e4]` (so `T >= 1e-4`; `beta = 0` is the degenerate uniform limit), start `beta = 1`, `maxiter = 500` | [Paper] p22 for the objective and method; settings [Assume] |
| E10 | Correct S1-1 LinECE | `(1/n) * sum_B ||sum_{i in B}(u_i - phi(y_i))||_1` - **norm of the per-bin sum** | [Paper] Def. 2.1 p5 |

## Pooling and warm-up (approved 2026-12-12, team conventions)

These two are **not** author-confirmed. They are our conventions, chosen from evidence gathered in
Stage 9 (`docs/STAGE9_BINNING_SENSITIVITY.md`) and pinned by `DECISIONS_SHA256` with E1-E10. Both
must be labelled as ours in every table, manifest and caption.

| ID | Decision | Value | Status | Why this value |
|---|---|---|---|---|
| E11 | Aggregation | **pooled** Spearman is the primary default; `per_trace_mean` retained as a sensitivity arm | [Assume] | Pooled agreed better with the printed values for all six Stage 9 convention families (mean abs delta 0.2032 vs 0.2581). The paper never says which it used. |
| E12 | Warm-up filter | drop checkpoints with **test-split classification error `> 0.6`**; `--warmup none` and `--warmup drop_first` survive as sensitivity arms | [Assume] mechanism [Paper], threshold ours | Appendix F p22 says warm-up epochs are filtered by classification error but names no threshold. Stage 9 grid: mean abs delta falls 0.2032 -> 0.0973 and rank agreement with the 24 printed values rises 0.760 -> 0.955 across thresholds 0.5-0.6. |

Both drivers implement E12 as `--warmup err_threshold:0.6` (the default since Stage 10). The
filter reads each record's own `err` (test split, logit argmax, unaffected by `T`), so the filtered
quantity and the correlated `err` column cannot disagree; `manifest.json` marks every input
`kept: true/false`.

> **Stage 10 correction (evidence only; E11/E12 unchanged).** The Stage 9 numbers in the table
> above were computed from per-checkpoint values produced outside the pinned `src/` pipeline
> (temperatures ~2 % above the pinned E9 fit). With pinned values on all 4,000 checkpoints: no
> filter mean abs delta 0.2471 / rank agreement 0.675; `err <= 0.6` 0.2052 / 0.887; pooled vs
> per-trace under the filter 0.2052 vs 0.2326. See `results/final/methodology_decisions.md` §1.1.

Filtering on the **test** split is mildly optimistic; that choice is recorded separately as
`A-WARMUP-SPLIT` so it can be swapped for a validation-split arm without touching E12.

## E13-E16 (approved 2026-12-12, project conventions)

| ID | Decision | Status |
|---|---|---|
| E13 | ± = 1.96 x SD of a **trace-cluster bootstrap** of the pooled Spearman (B=2000, seed 20261212, one generator per row; `src/uncertainty.py`); checkpoint-iid bootstrap is the paper-comparable sensitivity. The paper says only "1.96 standard deviations" (p22); its procedure is not recoverable | [Assume] |
| E14 | validation gates: real-data contract; digest; 4,000 unique inputs with manifest sha256; C3 identity (rel 1e-9); C7 bounds (0 violations); temperature fits: strict-E9 misses counted and re-scored at the Brent root with no rho change (set after observing 31 misses: post hoc); CLI == streaming (max diff 0.0). `experiments/e14_e15_diagnostics.py` exits 1 on failure | [Assume] |
| E15 | secondary analyses: C3 identity, partial Spearman given err; exploratory, outside the verdict | [Assume] |
| E16 | row PASS iff \|delta\| <= sqrt(pm_paper^2 + pm_E13^2); table reproduced iff >= 20/24; strict and rounding-aware counts reported (post hoc) | [Assume] |

The evaluation drivers still write point estimates (`uncertainty: null` in their manifests);
E13 intervals are computed from their `metrics.csv` by `experiments/final_analysis.py`.

## Real-data contract and exit codes (Stage 6)

The reproduction path (`--logits-dir` without `--self-check`) requires 100
classes and a 5,000 / 5,000 validation / test split (Appendix F, p22); anything
else is rejected before evaluation. Exit codes: `0` ok, `2` unresolved decision
or approved-decision drift, `3` missing or malformed checkpoints, `4` a metric,
temperature fit, correlation or report could not be computed.

`src/protocol.py` stores the SHA-256 of the approved E1-E16 texts as a literal
(`DECISIONS_SHA256`). Editing an approved decision fails `verify_decisions()`
until the literal is updated in the same reviewed change.

> Stage 10 note: `src/protocol.py` was re-emitted in commit `17038c3` with uniform 4-space
> indentation while adding E11/E12 (an earlier attempt in `042efc1` did not import). The semantic
> change is the E11/E12 rows, `WARMUP_THRESHOLD`, `warmup_err_threshold`, `WarmupPolicy.keep_record`,
> the `ProtocolConfig` defaults and the assumption registry; the pinned digest is `e456be51...`.
