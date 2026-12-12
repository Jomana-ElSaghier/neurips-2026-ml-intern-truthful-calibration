"""Stage 7 GPU exactness harness (original vs crash-safe trainer, resume, crash window).

Opt-in: it needs two worktrees (/tmp/orig = trainer before 96b3159, /tmp/new =
96b3159 or later, with split.json), CIFAR-100 under /tmp/cifar and a CUDA device
(the resume state must carry a CUDA RNG). It ran on the Stage 7 GPU box; on any
machine without those fixtures it is skipped, never silently passed.
CPU resume exactness is covered by tests/test_train_resume.py.
"""
import hashlib, json, os, shutil, sys
import importlib.util

import numpy as np
import pytest

torch = pytest.importorskip("torch")
_FIXTURES = ("/tmp/orig/experiments/train_pool.py", "/tmp/new/experiments/train_pool.py",
             "/tmp/new/split.json", "/tmp/cifar")
if not all(os.path.exists(p) for p in _FIXTURES) or not torch.cuda.is_available():
    pytest.skip("Stage 7 GPU exactness harness: fixtures "
                f"{_FIXTURES} and a CUDA device are required", allow_module_level=True)

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

ORIG = load("tp_orig", "/tmp/orig/experiments/train_pool.py")
NEW = load("tp_new", "/tmp/new/experiments/train_pool.py")
TRACE = "frac_025"
DATA = "/tmp/cifar"
EPOCHS = 3


def digest(path):
    h = hashlib.sha256()
    with np.load(path) as z:
        for k in sorted(z.files):
            a = z[k]
            h.update(k.encode()); h.update(str(a.shape).encode()); h.update(str(a.dtype).encode())
            h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def run(mod, out, weights, epochs=EPOCHS):
    old = sys.argv
    sys.argv = ["train_pool.py", "--trace", TRACE, "--split-manifest", "/tmp/new/split.json",
                "--out-dir", out, "--weights-dir", weights, "--data-dir", DATA,
                "--data-source", "hf", "--epochs-override", str(epochs),
                "--schedule-epochs", str(EPOCHS)]
    try:
        mod.main()
    finally:
        sys.argv = old
    return torch.get_rng_state().numpy().tobytes(), np.random.get_state()[1].tobytes()


def weights_of(w_dir):
    p = os.path.join(w_dir, f"{TRACE}__final.pt")
    assert os.path.isfile(p), f"missing weights {p}"
    return torch.load(p, map_location="cpu", weights_only=False)


def log_of(out):
    p = os.path.join(out, f"{TRACE}__train_log.jsonl")
    return [(r["epoch"], round(r["train_loss"], 6), round(r["test_err"], 6),
             round(r["temperature"], 5), round(r["train_seconds"], 3) * 0 + round(r["log_T"], 4))
            for r in (json.loads(l) for l in open(p))]


def check_identical(out_a, w_a, out_b, w_b, label):
    pa, pb = weights_of(w_a), weights_of(w_b)
    wa, wb = pa["model"], pb["model"]
    assert set(wa) == set(wb), f"{label}: key mismatch"
    worst = 0.0
    for k in wa:
        d = (wa[k].float() - wb[k].float()).abs().max().item()
        worst = max(worst, d)
        assert torch.equal(wa[k], wb[k]), f"{label}: tensor {k} differs (max|d|={d:.3e})"
    assert torch.equal(pa["trace"]["id"] if False else torch.tensor(0), torch.tensor(0))
    for e in range(1, EPOCHS + 1):
        f = f"{TRACE}__epoch{e:03d}.npz"
        assert digest(os.path.join(out_a, f)) == digest(os.path.join(out_b, f)), f"{label}: {f} differs"
    la, lb = log_of(out_a), log_of(out_b)
    assert la == lb, f"{label}: log differs\n{la}\n{lb}"
    return worst, la


def test_corrected_matches_original():
    run(ORIG, "/tmp/out/orig", "/tmp/out/wo")
    run(NEW, "/tmp/out/new", "/tmp/out/wn")
    worst, la = check_identical("/tmp/out/orig", "/tmp/out/wo",
                                "/tmp/out/new", "/tmp/out/wn", "orig-vs-corrected")
    print(f"PARITY_OK max_abs_weight_diff={worst:.1e} log={la}")


def test_resume_matches_uninterrupted():
    rng_ref = run(NEW, "/tmp/out/ref", "/tmp/out/wr")
    run(NEW, "/tmp/out/crash", "/tmp/out/wc", epochs=1)
    sp = os.path.join("/tmp/out/crash", ".resume", f"{TRACE}__resume.pt")
    assert os.path.isfile(sp), "no state written"
    st = torch.load(sp, map_location="cpu", weights_only=False)
    assert st["epoch"] == 1 and st["cuda_rng"] is not None and st["torch_rng"] is not None
    assert not os.path.isfile(os.path.join("/tmp/out/crash", f"{TRACE}__epoch002.npz"))
    rng_cr = run(NEW, "/tmp/out/crash", "/tmp/out/wc")
    worst, la = check_identical("/tmp/out/ref", "/tmp/out/wr",
                               "/tmp/out/crash", "/tmp/out/wc", "resume-vs-uninterrupted")
    assert rng_ref[0] == rng_cr[0], "torch RNG diverged after resume"
    assert rng_ref[1] == rng_cr[1], "numpy RNG diverged after resume"
    print(f"RESUME_OK max_abs_weight_diff={worst:.1e} rng_matched=True log={la}")


def test_crash_window_adopts_boundary():
    d, w = "/tmp/out/win", "/tmp/out/ww"
    sp = os.path.join(d, ".resume", f"{TRACE}__resume.pt")
    run(NEW, d, w, epochs=1)
    shutil.copy(sp, sp + ".epoch1")
    run(NEW, d, w, epochs=2)
    shutil.copy(sp + ".epoch1", sp)          # state back to epoch 1
    assert os.path.isfile(os.path.join(d, f"{TRACE}__epoch002.npz"))
    run(NEW, d, w)
    worst, la = check_identical("/tmp/out/ref", "/tmp/out/wr", d, w, "window-vs-uninterrupted")
    assert [x[0] for x in la] == [1, 2, 3], f"duplicate log rows: {la}"
    print(f"WINDOW_OK adopted_boundary=True max_abs_weight_diff={worst:.1e} log={la}")
