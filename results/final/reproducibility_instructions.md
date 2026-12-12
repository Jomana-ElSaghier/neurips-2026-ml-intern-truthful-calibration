# Reproducibility instructions

Everything below runs on CPU. No step trains a model. Secrets are read from the environment and
never printed: the gated dataset needs a Hugging Face token with read access to
`JomanaElsaghier/s7-cifar100-table1-checkpoints`. This project names that token `HF_TOKEN_JOMANA`
(do not rename it; it avoids collisions with other credentials).

## 0. Environment

```bash
git clone -b recovery/crash-safe-trainer \
  https://github.com/Jomana-ElSaghier/neurips-2026-ml-intern-truthful-calibration.git
cd neurips-2026-ml-intern-truthful-calibration
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements-lock.txt -r requirements-test.txt   # numpy 2.5.5, scipy 1.18.1, PyYAML 6.0.4
pip install huggingface_hub                                     # only for steps 2-3
# optional, for the trainer tests: pip install torch torchvision timm (CPU wheels are enough)
```

Stage 10 used CPython 3.12.3, numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2, PyYAML 6.0.4 and pytest 9.2.0.

## 1. Tests and protocol fingerprint (no data needed)

```bash
python -m pytest                     # expect: 302 passed, 2 skipped
python -c "from src import protocol as P; print(P.verify_decisions()); P.verify_assumptions(); print(P.ProtocolConfig().describe())"
# expect e456be51cee7f20a4062ca5020085168fa720019a6cc6830b29fbcda83d1d8c4,
#        aggregation='pooled', warmup err_threshold max_err 0.6, uncertainty None
python experiments/reproduce_table1.py --self-check --out /tmp/tc-self --aggregation pooled --quiet
python experiments/reproduce_table1.py --self-check --out /tmp/tc-pt   --aggregation per_trace_mean --quiet
```

The two skips are intentional: `tests/test_train_exactness.py` needs a CUDA GPU, two trainer worktrees
and CIFAR-100 under `/tmp`; `tests/test_train_resume.py` targets the superseded `7bf907d` trainer.

## 2. Final analysis from the published per-checkpoint metrics (~2 min)

```bash
REV=3f6d77e96ebb9e6ec06d9d1a1c5223af888ef79b
HF_TOKEN="$HF_TOKEN_JOMANA" hf download JomanaElsaghier/s7-cifar100-table1-checkpoints \
  results/table1/pooled_none/metrics.csv results/stage9/variants_per_checkpoint.csv logits_manifest_v3.json \
  --repo-type dataset --revision "$REV" --local-dir hfdata
python experiments/final_analysis.py --metrics hfdata/results/table1/pooled_none/metrics.csv \
  --stage9-variants hfdata/results/stage9/variants_per_checkpoint.csv --out results/final
python experiments/e14_e15_diagnostics.py --metrics hfdata/results/table1/pooled_none/metrics.csv \
  --out results/final
```

`final_analysis.py` refuses any input other than the published file (git blob
`153b053a5f0c40643978f5524c63f186f342b31a`, 1,365,123 bytes, sha256
`653e7f7634563a9b8c3ada5342441ad122fc077772c4b68fbe50fe3fae3f7099`). Outputs are deterministic (seeded bootstrap,
seed 20261212, B = 2000): a rerun is byte-identical to the committed `results/final/*.csv|json`
(check with `sha256sum` against `PROJECT_STATE.json` → `artifacts`). PNG figures are not
byte-stable across matplotlib versions.

## 3. End-to-end from the logits (run in Stage 10: identical correlations, see `e2e/e2e_from_logits.json`)

This recomputes every metric from the 4,000 NPZ files (16.32 GB) with the approved defaults.
Each checkpoint is streamed, so peak memory is one checkpoint.

**Less than ~17 GB free disk** (how Stage 10 ran it, 68 min on 2 vCPU): score the pool in batches,
then derive every arm from the merged per-checkpoint table:

```bash
HF_TOKEN="$HF_TOKEN_JOMANA" python experiments/run_streaming_in_batches.py \
  --work e2e --manifest hfdata/logits_manifest_v3.json --batch 5    # resumable; ~4 GB peak disk
python experiments/final_analysis.py --metrics e2e/metrics_merged.csv --out e2e/final \
  --allow-unpinned-input
# compare e2e/final/arms_correlations.csv with results/final/arms_correlations.csv
```

**Enough disk for the whole pool:** run the driver directly:

```bash
HF_TOKEN="$HF_TOKEN_JOMANA" hf download JomanaElsaghier/s7-cifar100-table1-checkpoints \
  --include "checkpoints/*.npz" --repo-type dataset --revision "$REV" --local-dir pool
python experiments/reproduce_table1_streaming.py --logits-dir pool/checkpoints \
  --out out/primary --aggregation pooled                      # default --warmup err_threshold:0.6
python experiments/reproduce_table1_streaming.py --logits-dir pool/checkpoints \
  --out out/pooled_none --aggregation pooled --warmup none    # sensitivity baseline
python experiments/reproduce_table1_streaming.py --logits-dir pool/checkpoints \
  --out out/per_trace_err060 --aggregation per_trace_mean     # E11 sensitivity
```

Expected: `out/primary/correlations.csv` ρ equal to `results/final/arms_correlations.csv` arm
`primary_pooled_err0.60` (3,210 kept), and `out/pooled_none` equal to the Stage 8 `pooled_none` arm.
`manifest.json` records every input's sha256, `kept` flags, every temperature fit, the protocol and
the decisions digest. Do not write into the dataset's `checkpoints/` or `logits_manifest*`.

## 4. What is pinned where

| item | location |
|---|---|
| approved decisions E1–E12 + digest | `src/protocol.py` (`DECISION_STATUS`, `DECISIONS_SHA256`), mirrored in `configs/protocol.yaml`, `docs/DECISIONS.md` |
| Table 1 reference values (24 rows) | `src/protocol.py::TABLE1_WITHIN`, `configs/table1.yaml` (checked against `appendix.tex` l.896–922) |
| open decisions E13–E16 | `results/final/methodology_decisions.md` |
| pool inventory | `logits_manifest_v3.json` on the dataset (4,000 records: path, bytes, sha256) |
