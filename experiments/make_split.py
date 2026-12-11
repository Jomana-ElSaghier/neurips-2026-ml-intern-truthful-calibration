from __future__ import annotations
import hashlib, json
import numpy as np

PAPER = "arXiv:2510.06388v2, Appendix F pp.21-22"
SPLIT_SEED = 42
N_TRAIN = 50_000
N_TEST = 10_000
N_VAL = 5_000
N_TEST_EVAL = 5_000
EPOCHS = 100
SUBSET_SEED_BASE = 1000
TRAIN_SEED_BASE = 2000
FRACTIONS = [round(0.025 * j, 3) for j in range(1, 40)] + [1.0]


def split_eval_split(split_seed: int = SPLIT_SEED):
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(N_TEST)
    return perm[:N_VAL].tolist(), perm[N_VAL:].tolist()


def trace_id(frac: float) -> str:
    if frac == 1.0:
        return "full"
    return f"frac_{int(round(frac * 1000)):03d}"


def subset_indices(frac: float, seed: int) -> np.ndarray:
    n = int(round(frac * N_TRAIN))
    rng = np.random.default_rng(seed)
    return rng.choice(N_TRAIN, size=n, replace=False)


def build_traces(subset_seed_base: int = SUBSET_SEED_BASE, train_seed_base: int = TRAIN_SEED_BASE):
    traces = []
    for j, frac in enumerate(FRACTIONS):
        if frac == 1.0:
            traces.append({"id": trace_id(frac), "fraction": 1.0, "n_train": N_TRAIN,
                           "subset_seed": None, "train_seed": train_seed_base})
        else:
            traces.append({"id": trace_id(frac), "fraction": frac,
                           "n_train": int(round(frac * N_TRAIN)),
                           "subset_seed": subset_seed_base + j,
                           "train_seed": train_seed_base + j})
    return traces


def build_manifest(split_seed: int = SPLIT_SEED) -> dict:
    val_idx, test_idx = split_eval_split(split_seed)
    body = {"paper": PAPER, "purpose": "Stage 7 within-model pool",
            "split_seed": split_seed, "n_train": N_TRAIN, "n_val": N_VAL,
            "n_test": N_TEST_EVAL, "n_classes": 100, "epochs": EPOCHS,
            "val_idx": val_idx, "test_idx": test_idx, "traces": build_traces()}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    out = dict(body)
    out["manifest_sha256"] = hashlib.sha256(canonical).hexdigest()
    return out
