# Implementation decisions

**Paper:** arXiv:2510.06388v2, *Truthful Calibration Errors for Multi-Class Prediction*.
**Repository:** `Jomana-ElSaghier/neurips-2026-ml-intern-truthful-calibration`, default branch `main`.
**Approved:** E1-E10 on 2026-12-10 (Stage 5 authorisation). E11-E16 remain open.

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

## Explicitly not implemented

- **E13, the +/- uncertainty procedure.** Not approved, not guessed. There is no `--pm` flag and no computed interval. `manifest.json` records `uncertainty: null` and `contains_uncertainty: false`; the only +/- in any output is the paper's printed value, in `correlations.csv` column `paper_pm`.
- **E12, the warm-up filter.** Default `--warmup none`, recorded as an assumption in every manifest. The only other option is `drop_first:<n>`. The paper filters by classification error, but gives no threshold, so an error-threshold filter is **not** implemented: picking a threshold is a methodology decision.
- **E11, pooling.** No default. The CLI requires `--aggregation pooled` or `--aggregation per_trace_mean`, and every correlation row is labelled with the choice. `per_trace_mean` lists any trace it skips (fewer than 3 checkpoints) in the row's notes.

## Still open (do not implement as if known)

| ID | Question |
|---|---|
| E11 | pooled vs per-trace Spearman |
| E12 | warm-up rule and the split it uses |
| E13 | +/- method and resampling unit |
| E14 | validation gates (implemented as tests; acceptance thresholds pending) |
| E15 | secondary analyses |
| E16 | success / falsification thresholds |

## Real-data contract and exit codes (Stage 6)

The reproduction path (`--logits-dir` without `--self-check`) requires 100
classes and a 5,000 / 5,000 validation / test split (Appendix F, p22); anything
else is rejected before evaluation. Exit codes: `0` ok, `2` unresolved decision
or approved-decision drift, `3` missing or malformed checkpoints, `4` a metric,
temperature fit, correlation or report could not be computed.

`src/protocol.py` stores the SHA-256 of the approved E1-E10 texts as a literal
(`DECISIONS_SHA256`). Editing an approved decision fails `verify_decisions()`
until the literal is updated in the same reviewed change.
