# Confirmed definitions vs implementation assumptions

Behaviours tagged here are encoded in code docstrings and recorded in every run's
`manifest.json` (protocol metadata, assumption registry, fit settings and every
temperature fit), so no result can be read without them.

## Confirmed [Paper] - implemented verbatim

| Object | Formula | Location |
|---|---|---|
| LinCE | `(1/n^2) * sum_B ||sum_{i in B}(u_i - phi(y_i))||_2^2` | Def. 2.1, p5 |
| LinECE | `(1/n) * sum_B ||sum_{i in B}(u_i - phi(y_i))||_1` | Def. 2.1, p5 |
| LinCE^cw | `(1/k) * sum_r LinCE_{phi_r, B_r}(P[:,r]; 1[y=r])`, binning recomputed per class over all n samples | p6 |
| ConfCE^corr | `ConfCE + (1/n)(1 - mean(z))` | Def. 3.2, p6 |
| Classification error | `1 - mean(z)`, `z_i = 1[y_i = argmax_r p_i]` | Def. B.6, p14 |
| Fixed binning | intervals on report space, outcome-independent | p5 |
| Quantile binning | by 1-based rank over the n reports | p5 |
| Temperature scaling | per checkpoint, fit on **validation** CE by L-BFGS, applied to test logits | p22 |
| Sizes | `n = 5000`, `k = 100` | p21 |
| Bin counts | `m in {5, 20, 2000}`; "2k" = 2000 | p22 |
| Rank statistic | Spearman | p22 |

## Inferred [Inf] - never presented as quoted

- `ConfCE` = first term of Def. 3.2 with the same bins (E2).
- `ConfECE` = the L1 analogue of LinCE on confidence (E1).
- The experiments used equal-width fixed bins (E3).
- "2k" in Table 1 means 2000 (same convention as the Fig. 1 caption).
- The quantile rule is stated as a rank rule over the n reports, not as quantile edges.

## Assumptions [Assume] - config-switchable, printed per run

- tie policy (E4), boundary convention (E3), argmax rule (E6);
- L-BFGS-B on `beta = 1/T` with bounds `beta in [0, 1e4]` (`T >= 1e-4`), init `beta = 1`, convergence `|f'| <= 1e-8`, Brent cross-check, `log T` reported (E9);
- degenerate fit (`beta = 0`): probabilities are the uniform limit and the predicted class is the logit argmax (E6, Stage 6 B1). Its confidence and classwise metrics are computed on fully tied reports, so their quantile bins depend on the tie policy (open question below);
- float64 compute, logits fp32-or-better (E7);
- for d>1 reports the caller supplies the `BinAssignment`; the project only bins scalar columns, so no canonical vector binning is invented.

## Unknown - deliberately not fabricated

- the warm-up rule and the split it uses (D4);
- the +/- procedure, its resampling unit and N per row (D6);
- pooled vs per-trace Spearman (D5);
- the identity of the Fig. 2 / Fig. 4 x-axis (D7);
- whether the plotted pool equals Table 1's pool;
- whether degenerate (uniform-limit) checkpoints belong in the Table 1 pool at all, or are removed by the paper's warm-up filter.

## Out of scope for this stage

- `+/-` column, warm-up rule, cross-model weights, L3 figure-data recovery, training.
