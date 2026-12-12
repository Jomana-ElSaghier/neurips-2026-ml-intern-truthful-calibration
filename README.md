# neurips-2026-ml-intern-truthful-calibration

Reproduction scaffold for **“Truthful Calibration Errors for Multi-Class
Prediction”** (arXiv:2510.06388v2), specifically the within-model column of
Table 1 (p22).

## Current, verified status

- The reference table now contains all **24** within-model rows printed in
  Table 1. The earlier 13-row subset was incomplete; three of its values were
  also transcribed incorrectly.
- The CPU pipeline (metrics → temperature scaling → correlations → CSV/JSON)
  runs end to end on **synthetic** checkpoints.
- The full suite passes in the pinned Python 3.12 environment.
- **No real paper checkpoints or logits are present.** The paper does not link
  a public checkpoint release, and no public repository with the trained
  logits was found on 2026-12-10. The default run therefore refuses to produce
  a number; it exits 3 and explains what is missing.
- The synthetic self-check is always stamped `synthetic: true` and
  `mode: self-check ...`. Its numbers are plumbing tests, **not** a
  reproduction of Table 1.

## Environment

The audited interpreter is CPython **3.12** (the lock was generated with
3.12.16). The code imports only NumPy and SciPy. PyYAML is listed in the
runtime requirements but is used only by `tests/test_config_consistency.py`,
which keeps `configs/*.yaml` in sync with the code; tests additionally need
pytest and Hypothesis.

```bash
python -m pip install -r requirements-lock.txt   # exact test environment
python -m pytest -q
```

or, equivalently:

```bash
python -m pip install -r requirements-test.txt
python -m pytest -q
```

`requirements-test.txt` is intentionally separate from `requirements.txt`:
installing runtime dependencies must not be required to pull in Hypothesis or
pytest, and vice versa.

## Run

```bash
# Plumbing check only; synthetic fixture, 10 classes, labelled as such
python experiments/reproduce_table1.py \
  --self-check --out results/self-check --aggregation pooled

# Real evaluation: supply '<trace>__epochNNN.npz' checkpoints with
# val_logits, val_labels, test_logits and test_labels. The real path requires
# exactly 100 classes, 5000 validation and 5000 test rows; other sizes are
# rejected.
python experiments/reproduce_table1.py \
  --logits-dir data/checkpoints --out results/table1 --aggregation pooled
```

Exit codes: `0` ok, `2` unresolved decision or approved-decision drift, `3`
missing or malformed checkpoints, `4` a metric, fit, correlation or report
could not be computed.

Outputs: `metrics.csv` (one row per checkpoint), `correlations.csv` (24 rows,
reproduced rho beside the paper's rho and +/-), and `manifest.json` (protocol,
assumptions, every temperature fit with log T and a Brent cross-check, and the
SHA-256 of every input checkpoint; no absolute paths).

The temperature is fitted on validation logits and labels only; tests check
that changing test labels or test logits leaves every fitted temperature
unchanged.

`--aggregation` must be named explicitly. The approved project default (E11,
2026-12-12) is `pooled`; `per_trace_mean` is a sensitivity arm. The paper does
not state which it used, so `pooled` is a team convention, not the authors'.
`--warmup` defaults to `err_threshold:0.6` (E12, approved 2026-12-12): a
checkpoint enters the pool only if its test classification error is `<= 0.6`.
Appendix F (p22) confirms warm-up epochs are filtered by classification error
but gives no threshold; 0.6 is our operational choice. `--warmup none` and
`--warmup drop_first:<n>` remain as sensitivity arms. No uncertainty interval
is emitted by the drivers; E13 intervals (trace-cluster bootstrap, approved 2026-12-12) are
computed by `experiments/final_analysis.py`.

## Final results (Stage 10)

**Verdict: INCONCLUSIVE.** The qualitative pattern of Table 1 is reproduced (truthful calibration
errors agree across bin counts more than non-truthful ones), but the printed values are not (2/24 rows
within combined uncertainty). This is an independent re-training with several unstated protocol
details, so it neither verifies nor falsifies the paper. The approved warm-up filter selects checkpoints
by test-split error; a validation-split variant gives the same verdict (`results/final/audit/test_leakage_audit.md`).
Public explainer Space: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/truthful-calibration-reproduction ·
artifact dataset: https://huggingface.co/datasets/JomanaElsaghier/truthful-calibration-2510.06388-table1-artifact ·
agent trace: https://huggingface.co/datasets/JomanaElsaghier/truthful-calibration-2510.06388-lor-agent-trace

`results/final/` holds the final, audited package: `reproduction_report.md`, `table1_comparison.csv` (all 24 rows
under the approved protocol, E13 ± and E16 status), `methodology_decisions.md` (E1-E16, all
approved), `reproducibility_instructions.md`, `PROJECT_STATE.json` (artifact hashes), `e2e/`
(end-to-end re-run from the 4,000 checkpoints), `audit/` (independent verification) and
`archive/` (superseded versions).

## Scope and non-goals

This repository implements the **within-model** Table 1 evaluation. The
cross-model experiment, retraining, and any claim about the paper's printed
± values are outside the current implementation. See
[`docs/ARTIFACTS.md`](docs/ARTIFACTS.md) for the artifact audit.

## Layout

```
src/                 metrics, calibration, checkpoint I/O, evaluation, reporting
experiments/         reproduce_table1.py CLI (evaluation only; no training)
tests/               unit, protocol, reporting and synthetic CLI integration tests
docs/                artifact and reproduction notes
requirements*.txt    runtime / test / exact lock
```
