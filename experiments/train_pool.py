"""Stage 7: per-trace trainer for the within-model pool (arXiv:2510.06388v2).

Trains ONE trace of timm `mobilenetv3_small_100` (ImageNet-pretrained) on
CIFAR-100 with the Appendix F hyperparameters and writes, after EVERY epoch,
the checkpoint file the existing Stage 1-6 evaluation pipeline already
consumes:

    <out-dir>/<trace>__epochNNN.npz   with exactly the keys
        val_logits   float32 (5000, 100)
        val_labels   int64   (5000,)
        test_logits  float32 (5000, 100)
        test_labels  int64   (5000,)

Paper-stated (Appendix F, pp.21-22, implemented verbatim): 224x224 inputs
with ImageNet normalization; augmentation = resize, random crop with
padding 4, random horizontal flip; deterministic resize at eval; SGD
momentum 0.9, lr 1e-3, weight decay 5e-4, cosine schedule, batch 256,
100 epochs, mixed precision; official 50k train split intact; official 10k
test split partitioned 5k/5k with seed 42.

Ours (assumptions, recorded in configs/training.yaml and the split
manifest): pre-crop resize 256, bilinear interpolation (A-CROP-SIZE);
bf16 autocast for training and an fp32 eval pass (A-AMP-DTYPE; E7 requires
AMP off at evaluation); subset/training seeds from the split manifest
(A-SUBSET-RNG, A-TRAIN-SEED); final-epoch weights only
(A-WEIGHTS-RETENTION). A scipy L-BFGS-B temperature fit on validation CE
is computed for monitoring only - the authoritative fit is the evaluation
pipeline's (E9).

Augmentation runs as batched GPU ops with the same math as the paper's PIL
pipeline (bilinear resize to 256, random 224 crop with padding 4, horizontal
flip, ImageNet normalization). CIFAR-100 loads from the Hub parquet mirror
uoft-cs/cifar100 (identical pixels; the toronto.edu origin is often
throttled) or torchvision.

Usage:
    python experiments/train_pool.py --trace full \
        --split-manifest data/split_manifest.json --out-dir data/checkpoints
    python experiments/train_pool.py --trace full --epochs-override 3  # smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)  # [Paper] ImageNet normalization
IMAGENET_STD = (0.229, 0.224, 0.225)
MODEL_NAME = "mobilenetv3_small_100"   # [Paper] timm, ImageNet-pretrained
NUM_CLASSES = 100
BATCH_SIZE = 256                       # [Paper]
LR = 1e-3                              # [Paper]
MOMENTUM = 0.9                         # [Paper]
WEIGHT_DECAY = 5e-4                    # [Paper]
PRE_CROP_RESIZE = 256                  # [Assume A-CROP-SIZE]
EVAL_SIZE = 224                        # [Paper]
CROP_PAD = 4                           # [Paper]


def _load_data(data_dir: str, source: str):
    """CIFAR-100 as uint8 NHWC arrays: train 50k intact, official test 10k."""
    import io

    os.makedirs(data_dir, exist_ok=True)  # cache target for the parquet/npz mirror
    from PIL import Image

    def _from_parquet(repo, split, cache):
        path = os.path.join(data_dir, cache)
        if os.path.exists(path):
            d = np.load(path)
            return d["x"], d["y"]
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        p = hf_hub_download(repo, f"cifar100/{split}-00000-of-00001.parquet",
                            repo_type="dataset")
        tab = pq.read_table(p, columns=["img", "fine_label"])
        x = np.stack([np.asarray(Image.open(io.BytesIO(r["bytes"])), dtype=np.uint8)
                      for r in tab.column("img").to_pylist()])
        y = np.asarray(tab.column("fine_label").to_pylist(), dtype=np.int64)
        np.savez(path, x=x, y=y)
        return x, y

    if source == "hf":
        x_train, y_train = _from_parquet("uoft-cs/cifar100", "train", "cifar100_train.npz")
        x_test, y_test = _from_parquet("uoft-cs/cifar100", "test", "cifar100_test.npz")
    elif source == "torchvision":
        from torchvision.datasets import CIFAR100

        tr = CIFAR100(data_dir, train=True, download=True)
        te = CIFAR100(data_dir, train=False, download=True)
        x_train, y_train = np.ascontiguousarray(tr.data), np.asarray(tr.targets, dtype=np.int64)
        x_test, y_test = np.ascontiguousarray(te.data), np.asarray(te.targets, dtype=np.int64)
    else:
        raise ValueError(f"unknown data source {source!r}")
    assert x_train.shape == (50_000, 32, 32, 3), x_train.shape
    assert x_test.shape == (10_000, 32, 32, 3), x_test.shape
    assert y_train.shape == (50_000,) and y_test.shape == (10_000,)
    assert int(y_train.min()) >= 0 and int(y_train.max()) < NUM_CLASSES
    return x_train, y_train, x_test, y_test


_MEAN = None
_STD = None


def _prep_batch(x_u8, size: int, train: bool, device):
    """Batched GPU augmentation; same math as the paper's PIL pipeline."""
    import torch
    import torch.nn.functional as F

    global _MEAN, _STD
    if _MEAN is None:
        _MEAN = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        _STD = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    if isinstance(x_u8, np.ndarray):
        x_u8 = torch.from_numpy(np.ascontiguousarray(x_u8))
    x = x_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    if train:
        x = F.pad(x, (CROP_PAD,) * 4)  # constant 0, as RandomCrop(padding=4)
        b = x.shape[0]
        off = torch.randint(0, 2 * CROP_PAD + 1, (2, b), device=device)
        ii = off[0].view(b, 1, 1, 1) + torch.arange(size, device=device).view(1, 1, size, 1)
        jj = off[1].view(b, 1, 1, 1) + torch.arange(size, device=device).view(1, 1, 1, size)
        x = x[torch.arange(b, device=device).view(b, 1, 1, 1),
              torch.arange(3, device=device).view(1, 3, 1, 1), ii, jj]
        flip = torch.rand(b, device=device) < 0.5
        x[flip] = x[flip].flip(-1)
    return (x - _MEAN) / _STD


def compute_logits(model, x_u8, y, device, batch_size: int = 1024):
    """Deterministic 224x224 eval, fp32 logits (E7: AMP off at evaluation)."""
    import torch

    model.eval()
    logits, labels = [], []
    with torch.no_grad():
        for i in range(0, x_u8.shape[0], batch_size):
            x = _prep_batch(x_u8[i : i + batch_size], EVAL_SIZE, train=False, device=device)
            logits.append(model(x).float().cpu())
            labels.append(y[i : i + batch_size])
    return torch.cat(logits).numpy().astype(np.float32), np.concatenate(labels).astype(np.int64)


def fit_temperature(val_logits, val_labels) -> tuple[float, float]:
    """Monitoring-only fit on validation CE (E9 settings; the evaluation
    pipeline's fit remains authoritative). Returns (T, log T)."""
    from scipy.optimize import minimize

    L = np.asarray(val_logits, dtype=np.float64)
    y = np.asarray(val_labels, dtype=np.int64)

    def nll(beta):
        z = L * beta[0]
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return -logp[np.arange(y.size), y].mean()

    res = minimize(nll, x0=np.array([1.0]), method="L-BFGS-B",
                   bounds=[(0.0, 1e4)],
                   options={"maxiter": 500, "gtol": 1e-8})
    beta = float(res.x[0])
    T = 1.0 / beta if beta > 1e-12 else float("inf")  # beta=0 -> uniform limit
    log_t = float(np.log(T)) if np.isfinite(T) else float("inf")
    return T, log_t


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from make_split import build_manifest, split_eval_split, subset_indices, trace_id

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace", required=True,
                    help="trace id from the split manifest, e.g. full or frac_025")
    ap.add_argument("--split-manifest", default="data/split_manifest.json")
    ap.add_argument("--out-dir", default="data/checkpoints")
    ap.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "data/cifar100"))
    ap.add_argument("--data-source", choices=["hf", "torchvision"],
                    default=os.environ.get("DATA_SOURCE", "hf"))
    ap.add_argument("--epochs-override", type=int, default=0,
                    help=">0 limits the epoch loop for a smoke run; the cosine "
                    "schedule still spans --schedule-epochs")
    ap.add_argument("--schedule-epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--weights-dir", default="data/weights")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    import timm

    assert MODEL_NAME in timm.list_models(MODEL_NAME), f"timm model {MODEL_NAME} not found"

    if os.path.exists(args.split_manifest):
        with open(args.split_manifest) as f:
            manifest = json.load(f)
    else:
        manifest = build_manifest()
    trace = next((t for t in manifest["traces"] if t["id"] == args.trace), None)
    if trace is None:
        raise SystemExit(f"trace {args.trace!r} not in split manifest; ids are "
                         f"{[t['id'] for t in manifest['traces']][:3]}..., see make_split.py")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} trace={trace['id']} fraction={trace['fraction']}", flush=True)

    logger = None
    space_id = os.environ.get("TRACKIO_SPACE_ID", "")
    if space_id:
        import trackio
        trackio.init(project=os.environ.get("TRACKIO_PROJECT", "s7-cifar100-table1-pool"),
                     space_id=space_id)
        logger = trackio.log

    x_train, y_train, x_test, y_test = _load_data(args.data_dir, args.data_source)
    val_idx, test_idx = split_eval_split(manifest["split_seed"])
    val_idx, test_idx = np.asarray(val_idx), np.asarray(test_idx)
    x_val, y_val = x_test[val_idx], y_test[val_idx]
    x_te, y_te = x_test[test_idx], y_test[test_idx]
    assert x_val.shape[0] == 5000 and x_te.shape[0] == 5000
    print("data ok: 50k train, 5k val, 5k test "
          f"(manifest sha256={manifest.get('manifest_sha256', 'n/a')[:12]}...)", flush=True)

    # Subset draw (A-SUBSET-RNG) and training seed (A-TRAIN-SEED), both recorded
    # in the split manifest; the full-data run skips the subset draw.
    if trace["fraction"] == 1.0:
        subset_idx = np.arange(50_000)
    else:
        subset_idx = subset_indices(trace["fraction"], trace["subset_seed"])
    assert len(subset_idx) == trace["n_train"]
    torch.manual_seed(trace["train_seed"])
    torch.cuda.manual_seed_all(trace["train_seed"])
    np.random.seed(trace["train_seed"])

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.weights_dir, exist_ok=True)
    trace_log = os.path.join(args.out_dir, f"{trace['id']}__train_log.jsonl")

    total_epochs = args.schedule_epochs  # cosine spans the paper's 100 epochs
    run_epochs = args.epochs_override or total_epochs

    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=NUM_CLASSES).to(device)
    model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM,
                          weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_epochs)

    # --- crash-safe resume: everything the original loop depends on ---
    state_path = os.path.join(args.out_dir, ".resume", f"{trace['id']}__resume.pt")
    start_epoch, resumed = 1, False
    if os.path.exists(state_path):
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        if st.get("trace") != trace["id"] or int(st.get("train_seed", -1)) != trace["train_seed"]:
            raise SystemExit("resume state belongs to another trace or seed")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        torch.set_rng_state(st["torch_rng"])
        if device.type == "cuda" and st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        np.random.set_state(st["numpy_rng"])
        start_epoch = int(st["epoch"]) + 1
        resumed = True
        print(f"resume: state at epoch {st['epoch']}, continuing at {start_epoch}", flush=True)

    xs = torch.from_numpy(np.ascontiguousarray(x_train[subset_idx]))
    ys = torch.from_numpy(np.ascontiguousarray(y_train[subset_idx]))
    loader = DataLoader(TensorDataset(xs, ys), batch_size=args.batch_size,
                        shuffle=True, num_workers=0, drop_last=False)

    # Warm-up compile before epoch 1 (not a paper warm-up phase; E12 stays
    # unresolved - no checkpoints are filtered here, all epochs are written).
    compute_logits(model, x_val, y_val, device)

    for epoch in range(start_epoch, run_epochs + 1):
        npz_path = os.path.join(args.out_dir, f"{trace['id']}__epoch{epoch:03d}.npz")
        skip_existing = os.path.exists(npz_path) and not (resumed and epoch == start_epoch)
        if skip_existing:
            with np.load(npz_path) as d:
                if d["val_logits"].shape == (5000, NUM_CLASSES):
                    print(f"epoch {epoch}: already present, skipping", flush=True)
                    continue
        t0 = time.time()
        model.train()
        loss_sum, n_seen = 0.0, 0
        for x_u8, y in loader:
            x = _prep_batch(x_u8, PRE_CROP_RESIZE, train=True, device=device)
            x = x.to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=(device.type == "cuda")):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
            loss_sum += float(loss) * y.shape[0]
            n_seen += y.shape[0]
        sched.step()
        train_time = time.time() - t0

        t1 = time.time()
        val_logits, val_labels = compute_logits(model, x_val, y_val, device)
        test_logits, test_labels = compute_logits(model, x_te, y_te, device)
        eval_time = time.time() - t1
        assert val_logits.shape == (5000, NUM_CLASSES)
        assert test_logits.shape == (5000, NUM_CLASSES)

        tmp_path = npz_path + ".partial"
        with open(tmp_path, "wb") as fh:
            np.savez(fh,
                     val_logits=val_logits, val_labels=val_labels,
                     test_logits=test_logits, test_labels=test_labels)
        new_sha = _sha256_file(tmp_path)
        adopted = False
        if os.path.exists(npz_path):
            old_sha = _sha256_file(npz_path)
            if old_sha != new_sha:
                os.remove(tmp_path)
                raise SystemExit(f"epoch {epoch}: boundary checkpoint not reproducible "
                                 f"({old_sha[:12]} != {new_sha[:12]})")
            os.remove(tmp_path)
            adopted = True
        else:
            os.replace(tmp_path, npz_path)
        test_err = float((test_logits.argmax(1) != y_te).mean())
        temp, log_t = fit_temperature(val_logits, y_val)
        rec = {
            "trace": trace["id"], "epoch": epoch, "train_seed": trace["train_seed"],
            "subset_seed": trace["subset_seed"], "fraction": trace["fraction"],
            "n_train": int(len(subset_idx)),
            "train_loss": loss_sum / max(n_seen, 1),
            "test_err": test_err, "temperature": temp, "log_T": log_t,
            "train_seconds": round(train_time, 3), "eval_seconds": round(eval_time, 3),
            "npz_sha256": _sha256_file(npz_path),
            "config": {"batch_size": args.batch_size, "lr": LR, "momentum": MOMENTUM,
                       "weight_decay": WEIGHT_DECAY, "schedule": "cosine",
                       "schedule_epochs": total_epochs, "amp": "bf16-train-fp32-eval",
                       "pre_crop_resize": PRE_CROP_RESIZE, "data_source": args.data_source},
        }
        if not adopted:
            with open(trace_log, "a") as f:
                f.write(json.dumps(rec) + "\n")
        if logger is not None:
            logger({"train_loss": rec["train_loss"], "test_err": test_err,
                    "temperature": temp, "lr": sched.get_last_lr()[0]},
                   step=epoch)
        os.makedirs(os.path.dirname(state_path), exist_ok=True)
        torch.save({"schema": 1, "trace": trace["id"], "train_seed": trace["train_seed"],
                    "epoch": epoch, "npz_sha256": _sha256_file(npz_path),
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                    "numpy_rng": np.random.get_state()}, state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)

        print(f"epoch {epoch}/{run_epochs}: loss={rec['train_loss']:.4f} "
              f"test_err={test_err:.4f} T={temp:.3f} "
              f"train={train_time:.1f}s eval={eval_time:.1f}s", flush=True)

    if run_epochs == total_epochs:  # A-WEIGHTS-RETENTION: final epoch only
        w_path = os.path.join(args.weights_dir, f"{trace['id']}__final.pt")
        torch.save({"model": model.state_dict(), "trace": trace}, w_path)
        print(f"final weights saved: {w_path}", flush=True)
    if logger is not None:
        import trackio
        trackio.finish()
    print(f"trace {trace['id']} done: {run_epochs} epoch(s) in {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
