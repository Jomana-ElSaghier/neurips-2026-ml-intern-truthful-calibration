import hashlib, json, os, sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

# This CPU harness was written for the 7bf907d trainer (--no-pretrained flag,
# derived per-epoch seeds, legacy-checkpoint guard, configurable eval sizes).
# 96b3159 deliberately replaced that trainer with the dataset's original recipe
# plus crash-safe resume: ImageNet-pretrained weights only, hard 5,000/5,000
# eval split, no legacy guard. The harness therefore no longer matches the
# trainer that produced the published pool and is kept for history only. Resume
# exactness of the current trainer is covered by tests/test_train_exactness.py
# (Stage 7, A10G: weights, logits, logs and RNG streams bit-identical).
pytest.skip("superseded by 96b3159's trainer; see tests/test_train_exactness.py",
            allow_module_level=True)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments"))

import make_split
import train_pool as tp


def digest(path):
    h = hashlib.sha256()
    with np.load(path) as z:
        for k in sorted(z.files):
            a = z[k]
            h.update(k.encode())
            h.update(str(a.shape).encode())
            h.update(str(a.dtype).encode())
            h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def synthetic(n, seed):
    r = np.random.default_rng(seed)
    return (r.integers(0, 256, (n, 32, 32, 3), dtype=np.uint8),
            r.integers(0, 100, n).astype(np.int64))


MANIFEST = {"split_seed": 42, "n_train": 64, "n_val": 32, "n_test": 32, "epochs": 3,
            "val_idx": list(range(32)), "test_idx": list(range(32, 64)),
            "traces": [{"id": "frac_025", "fraction": 0.5, "n_train": 32,
                        "subset_seed": 1000, "train_seed": 2000}]}


def write_manifest(path):
    with open(path, "w") as f:
        json.dump(MANIFEST, f)
    return str(path)


def run(out, weights, override, manifest, data):
    (xtr, ytr), (xte, yte) = data
    tp._load_data = lambda *a, **k: (xtr, ytr, xte, yte)
    old = sys.argv
    sys.argv = ["train_pool.py", "--trace", "frac_025", "--split-manifest", manifest,
                "--out-dir", out, "--weights-dir", weights,
                "--epochs-override", str(override), "--schedule-epochs", "3",
                "--batch-size", "8", "--no-pretrained"]
    try:
        tp.main()
    finally:
        sys.argv = old


def test_crash_resume_is_bit_identical(tmp_path):
    torch.set_num_threads(1)
    tp.EVAL_SIZE = 64
    tp.PRE_CROP_RESIZE = 64
    make_split.N_TRAIN = 64

    data = (synthetic(64, 1), synthetic(64, 2))
    man = write_manifest(tmp_path / "manifest.json")

    ref = str(tmp_path / "ref")
    run(ref, str(tmp_path / "wref"), 3, man, data)
    ref_hashes = {e: digest(os.path.join(ref, f"frac_025__epoch{e:03d}.npz")) for e in (1, 2, 3)}
    assert os.path.isfile(os.path.join(ref, "frac_025__epoch003.npz"))

    crash = str(tmp_path / "crash")
    run(crash, str(tmp_path / "wcrash"), 1, man, data)
    state_path = os.path.join(crash, ".resume", "frac_025__resume.pt")
    assert os.path.isfile(state_path), "trainer did not persist resume state"
    assert int(torch.load(state_path, map_location="cpu", weights_only=False)["epoch"]) == 1
    assert not os.path.isfile(os.path.join(crash, "frac_025__epoch002.npz"))

    run(crash, str(tmp_path / "wcrash"), 3, man, data)
    for e in (1, 2, 3):
        got = digest(os.path.join(crash, f"frac_025__epoch{e:03d}.npz"))
        assert got == ref_hashes[e], f"epoch {e} diverged after resume: {got[:12]} != {ref_hashes[e][:12]}"
    assert int(torch.load(state_path, map_location="cpu", weights_only=False)["epoch"]) == 3


def test_legacy_checkpoints_without_state_are_refused(tmp_path):
    out = tmp_path / "legacy"
    out.mkdir()
    np.savez(out / "frac_025__epoch001.npz", val_logits=np.zeros((2, 2)),
             val_labels=np.zeros(2, dtype=np.int64), test_logits=np.zeros((2, 2)),
             test_labels=np.zeros(2, dtype=np.int64))
    man = write_manifest(tmp_path / "m.json")
    tp._load_data = lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("data must not be loaded when the legacy guard trips"))
    old = sys.argv
    sys.argv = ["train_pool.py", "--trace", "frac_025", "--split-manifest", man,
                "--out-dir", str(out), "--weights-dir", str(tmp_path / "w"),
                "--epochs-override", "1"]
    try:
        tp.main()
        raised = False
    except SystemExit as exc:
        raised = "no resume state" in str(exc)
    finally:
        sys.argv = old
    assert raised, "legacy checkpoints were resumed silently or guard tripped late"
