# Stage 9 - binning-convention and warm-up sensitivity (exploratory)

**Status:** exploratory analysis only. The approved library (E1-E10) was not modified, no default was
changed, and no decision below is adopted without approval. Everything here is a labelled variant,
not a replacement.

**Inputs:** `JomanaElsaghier/s7-cifar100-table1-checkpoints`, 40 within-model traces x 21 epochs
(1, 6, ..., 96, 100) = **840 checkpoints**. Artefacts:
`results/stage9/{variants_per_checkpoint,family_comparison,pairwise_all,warmup_grid}.csv`,
`results/stage9/stage9_report.md`, `results/stage9/validation.json`.

**Reference values:** the 24 correlations printed in Table 1 of arXiv:2510.06388v2 with their printed
`+/-`. Agreement is summarised by (a) count within the printed `+/-`, (b) mean |delta|, (c) Spearman
between our 24 values and the paper's 24 values (`rho_of_values`). Because several printed `+/-` are
0.000-0.007, (a) is a very strict test on a 21-epoch subsample; (b) and (c) carry the signal.

## 1. Binning-convention families (pooled)

| family | what it changes | within +/- | mean abs | max abs | rho_of_values |
|---|---|---|---|---|---|
| baseline (E1/E2/E3) | - | 1/24 | 0.2032 | 0.9434 | 0.7602 |
| `fixed_leftclosed` | fixed bins left-closed instead of right-closed | 1/24 | **0.2032** | 0.9434 | **0.7602** |
| `zero_in_last_bin` | `c = 0` routed to the last bin | 1/24 | **0.2032** | 0.9434 | **0.7602** |
| `confece_unweighted` | ConfECE as mean bin-level |gap| instead of |bin sum|/n | 1/24 | 0.2515 | 1.5145 | 0.6401 |
| `confece_quantile_bins` | ConfECE on quantile bins | 1/24 | 0.1801 | 0.6866 | 0.8071 |
| `confce_fixed_bins` | ConfCE on fixed bins | 3/24 | 0.1890 | 0.9434 | 0.7641 |

Two of the candidate explanations are **not merely weak, they are inert**: switching the fixed-bin
boundary convention, or routing `c = 0` into the last bin, reproduces the baseline to every printed
digit. On 5,000 test confidences no sample lands exactly on a bin edge or at exactly 0.0, so E3's
boundary choice cannot be the source of the disagreement. The two substantive swaps move mean |delta|
from 0.2032 only to 0.1801 / 0.1890.

This matches the paper's own claim (Sec. 5.1, p.8): *"Empirically, we find that fixed-bin and
quantile-binned evaluations give very similar trends in our experiments. Their main difference is
therefore theoretical rather than empirical."* Binning convention is therefore the wrong place to look.

## 2. Warm-up by classification-error threshold

| max err kept | rows kept | frac | within +/- | mean abs | max abs | rho_of_values |
|---|---|---|---|---|---|---|
| none (1.01) | 840 | 1.000 | 1 | 0.2032 | 0.9434 | 0.7602 |
| 0.95 | 830 | 0.988 | 2 | 0.1942 | 0.9058 | 0.7636 |
| 0.90 | 817 | 0.973 | 1 | 0.1871 | 0.8606 | 0.7771 |
| 0.85 | 793 | 0.944 | 0 | 0.1708 | 0.7566 | 0.8032 |
| 0.80 | 772 | 0.919 | 0 | 0.1569 | 0.6547 | 0.8406 |
| 0.70 | 719 | 0.856 | 2 | 0.1137 | 0.3425 | 0.9189 |
| **0.60** | 663 | 0.789 | 2 | **0.1011** | 0.2466 | **0.9554** |
| 0.50 | 571 | 0.680 | **6** | **0.0973** | 0.2914 | 0.9346 |

Dropping high-error (early) checkpoints is the dominant effect: mean |delta| falls 0.2032 -> 0.0973
and rank agreement with the paper's 24 printed values rises 0.760 -> 0.955. The paper states that this
filter exists but never gives the threshold (Appendix F, p.22): *"The paper presets use all available
epochs except warm-up epochs (filtered by classification error) when generating the figures and
tables."* Our grid shows the threshold is around **err <= 0.5-0.6** for the within-model pool; it is
not identifiable more precisely from public text.

## 3. Where the residual disagreement actually lives

Baseline, pooled, per pair (`pairwise_all.csv`):

| pair | ours | paper | abs delta |
|---|---|---|---|
| err vs ConfCEcorr(qua,2000) | 0.99824 | 0.998 | **0.00024** |
| err vs LinCEcw(qua,2000) | 0.99660 | 0.994 | **0.00260** |
| err vs ConfCE(qua,20) | 0.08883 | 0.045 | 0.04383 |
| err vs ConfECE(fix,20) | -0.20909 | -0.009 | 0.20009 |
| err vs ConfCE(qua,2000) | 0.27936 | 0.966 | **0.68664** |
| err vs ConfECE(fix,2000) | 0.02862 | 0.972 | **0.94338** |

The truthful metrics at m = 2000 are reproduced almost exactly (0.0002 and 0.0026), so temperature
scaling, the truthful estimators, Spearman and the data contract are all sound. The disagreement is
concentrated in the two **non-truthful** fine-binned estimators, where the paper reports near-perfect
monotonicity and we see a flat or non-monotone curve. That is the behaviour the paper itself predicts
as the fragility of non-truthful measures (Sec. 1), and it is not repairable by any convention tested
here.

## 4. Consequences for open decisions

- **E12 (warm-up):** now the only well-supported explanation, and the paper's Appendix F confirms the
  mechanism while leaving the threshold open. Recommended preset (needs approval):
  `--warmup err_threshold` with threshold **0.6** as the default, recorded in every manifest.
- **E11 (aggregation):** pooled beats per-trace-mean for every family (0.2032 vs 0.2581 baseline), so
  pooled remains the better reproduction arm; still not adopted as a default.
- **E3/E4:** demoted. Boundary convention and zero-routing are empirically inert here; tie policy stays
  as-is.
- Nothing in this study changes E1-E10, and no printed Table 1 value should be regenerated from these
  exploratory settings without sign-off.
