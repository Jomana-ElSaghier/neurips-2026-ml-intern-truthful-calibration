"""Stage 7: deterministic CIFAR-100 split + trace manifests.

Generates, without touching the dataset itself:
  * the seed-42 partition of the official 10k test split into 5,000 val +
    5,000 test (Appendix F, p.22; registered assumption A-SPLIT-RNG:
    numpy PCG64, a single permutation);
  * the 40 within-model traces: the full-data run plus 39 subset runs at
    data fractions 2.5%..97.5% in steps of 2.5% (Appendix F, p.21). The
    paper gives NO subset-draw procedure; per registered assumption
    A-SUBSET-RNG the draw is numpy PCG64 seeded per fraction, uniform
    without replacement. Training seeds per trace are ours (A-TRAIN-SEED).

Subset index arrays are NOT stored: they are regenerated deterministically
from the recorded seeds by train_pool.py via `subset_indices`, so the
manifest stays small and the seeds are the single source of truth.

Usage:
    python experiments/make_split.py --out data/split_manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np

PAPER = "arXiv:2510.06388v2, Appendix F pp.21-22"
SPLIT_SEED = 42          # [Paper]
N_TRAIN = 50_000         # [Paper] official train split, kept intact
N_TEST = 10_000          # [Paper] official test split
N_VAL = 5_000            # [Paper] partition of N_TEST
N_TEST_EVAL = 5_000      # [Paper]
EPOCHS = 100             # [Paper]
SUBSET_SEED_BASE = 1000  # [Assume A-SUBSET-RNG]
TRAIN_SEED_BASE = 2000   # [Assume A-TRAIN-SEED] full-data run = 2000

# [Paper] full-data run + subsets 2.5%..97.5% step 2.5% -> 40 traces.
FRACTIONS = [round(0.025 * j, 3) for j in range(1, 40)] + [1.0]


def split_eval_split(split_seed: int = SPLIT_SEED) -> tuple[list[int], list[int]]:
    """Seed-42 5k/5k partition of the official 10k test split (A-SPLIT-RNG).

    numpy PCG64 (`default_rng`), one permutation; first half -> validation,
    second half -> test. Validation is used only for temperature scaling.
    """
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(N_TEST)
    return perm[:N_VAL].tolist(), perm[N_VAL:].tolist()


def trace_id(frac: float) -> str:
    if frac == 1.0:
        return "full"
    return f"frac_{int(round(frac * 1000)):03d}"


def subset_indices(frac: float, seed: int) -> np.ndarray:
    """Deterministic subset draw for one trace (A-SUBSET-RNG).

    numpy PCG64 seeded per fraction, uniform without replacement. Must be
    the ONLY index-generation path: make_split.py and train_pool.py both
    call this, so the recorded seed fully determines the subset.
    """
    n = int(round(frac * N_TRAIN))
    rng = np.random.default_rng(seed)
    return rng.choice(N_TRAIN, size=n, replace=False)


def build_traces(
    subset_seed_base: int = SUBSET_SEED_BASE,
    train_seed_base: int = TRAIN_SEED_BASE,
) -> list[dict]:
    traces = []
    for j, frac in enumerate(FRACTIONS):
        if frac == 1.0:
            traces.append(
                {
                    "id": trace_id(frac),
                    "fraction": 1.0,
                    "n_train": N_TRAIN,
                    "subset_seed": None,
                    "train_seed": train_seed_base,
                }
            )
        else:
            traces.append(
                {
                    "id": trace_id(frac),
                    "fraction": frac,
                    "n_train": int(round(frac * N_TRAIN)),
                    "subset_seed": subset_seed_base + j,
                    "train_seed": train_seed_base + j,
                }
            )
    return traces


def build_manifest(
    split_seed: int = SPLIT_SEED,
    subset_seed_base: int = SUBSET_SEED_BASE,
    train_seed_base: int = TRAIN_SEED_BASE,
) -> dict:
    val_idx, test_idx = split_eval_split(split_seed)
    body = {
        "paper": PAPER,
        "purpose": "Stage 7 within-model pool: 1 full-data + 39 subset traces",
        "split_seed": split_seed,
        "n_train": N_TRAIN,
        "n_val": N_VAL,
        "n_test": N_TEST_EVAL,
        "n_classes": 100,
        "epochs": EPOCHS,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "traces": build_traces(subset_seed_base, train_seed_base),
        "assumptions": {
            "A-SPLIT-RNG": "seed 42 with numpy PCG64 and a single permutation; "
            "the paper names no RNG (registered in src/protocol.py)",
            "A-SUBSET-RNG": "subset draws use numpy PCG64 seeded per fraction "
            "(1000 + subset index); the paper names no procedure",
            "A-TRAIN-SEED": "one training seed per trace (2000 + fraction index; "
            "full-data = 2000); the paper names no seeds",
        },
    }
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    manifest = dict(body)
    manifest["manifest_sha256"] = hashlib.sha256(canonical).hexdigest()
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/split_manifest.json")
    ap.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    args = ap.parse_args()

    manifest = build_manifest(args.split_seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(manifest, f)
    n_traces = len(manifest["traces"])
    total_frac = sum(t["fraction"] for t in manifest["traces"])
    print(f"split manifest written: {args.out}")
    print(f"  sha256={manifest['manifest_sha256']}")
    print(f"  traces={n_traces} (expect 40), sum(fractions)={total_frac:.3f} (expect 20.5)")
    print(f"  val_idx[:5]={manifest['val_idx'][:5]} test_idx[:5]={manifest['test_idx'][:5]}")
    assert n_traces == 40, f"expected 40 traces, got {n_traces}"
    assert abs(total_frac - 20.5) < 1e-9, "fraction arithmetic drifted"


if __name__ == "__main__":
    main()
