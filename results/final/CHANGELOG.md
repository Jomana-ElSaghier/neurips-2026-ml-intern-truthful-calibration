# results/final changelog

## 2026-12-12 (later) — leakage audit and hackathon release

- **Leakage audit:** `audit/test_leakage_audit.md`. The E12 warm-up filter selects checkpoints by **test-split**
  error. Validation error was computed for all 4,000 checkpoints (`leakage_correction/validation_error_4000.csv`), and
  the approved analysis was re-run with the filter on the validation split (`leakage_correction/`). 14/4,000 selections
  change, max |Δρ| 0.0037, same verdict. No published file was replaced by these results.
- **Overall verdict wording:** INCONCLUSIVE (qualitative pattern reproduced; printed values not; not falsified).
  `e16_verdict.json` gains `overall_verdict`, `overall_reason` and `selection_note`. All numbers are unchanged
  (the regenerated CSVs are byte-identical).
- `reproduction_report.md` and `methodology_decisions.md` updated accordingly; the previous versions are in the
  git history and in `archive/2026-12-12_c1e1738/`.

## 2026-12-12 — final audited release (GitHub `dcf5dc9` code + this deliverables commit)

Superseded files are preserved byte-for-byte in `archive/2026-12-12_fe1dfbb/` (= git `fe1dfbb:results/final`,
also on the HF dataset).

- **Decisions:** E13–E16 approved (owner's authorisation); all of E1–E16 are final. New digest `e16c4607…`;
  the E1–E12 subset is unchanged (`e456be51…`).
- **E13:** bootstrap moved into the pinned `src/uncertainty.py`, with one seeded generator per row. The ± values
  in `e13_candidates.csv` / `table1_comparison.csv` therefore shift by Monte-Carlo noise (≤ 0.01). Point
  estimates are unchanged: every ρ is identical to the previous release.
- **`table1_comparison.csv`:** adds `rel_delta_pct`, `ours_pm_checkpoint_bootstrap` and `e16_row_status`.
- **New:** `e16_verdict.json`; `audit/` (start state, independent re-derivation, CLI≡streaming, temperature
  differences, strict-E9 impact); `e2e/inputs_from_logits.json`, `e2e/driver_manifests/`, `e2e/run_log.txt`.
- **E14 gates:** `e14_gates.json` now covers fit convergence, input hashes and driver equivalence (all pass).
  31/4,000 fits miss the strict E9 criterion by < 3e-8; this is documented as immaterial (no ρ change).
- **Reports:** `reproduction_report.md` and `methodology_decisions.md` rewritten for the final state;
  `reproducibility_instructions.md` adds the audit commands.
- **Verdict:** unchanged — not reproduced quantitatively (E16: 2/24 rows); qualitative pattern reproduced.

## 2026-12-12 — `fe1dfbb` (archived)
End-to-end re-run from the 4,000 checkpoints; E13–E16 were still proposals at that point.

## 2026-12-12 — `7a77872`
First `results/final` package (Stage 10).
