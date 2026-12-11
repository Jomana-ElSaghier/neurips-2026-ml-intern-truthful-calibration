"""Stage 7 per-trace trainer, crash-safe and resumable.

Science unchanged: cosine T_max=100, SGD lr=1e-3 momentum=0.9 wd=5e-4, batch
256, native 32px -> resize 256 -> random 224 crop -> hflip, temperature fitted
on validation, logits written for validation and test.

Resume: after every epoch one state file is rewritten atomically (model,
optimizer, scheduler, RNG). Epoch randomness is derived, not carried: loader
seed = train_seed*1000+e, augmentation seed = that + 500000, so epoch e draws
the same stream in any process. The .npz is written before the state file; a
crash in that window is caught by recomputing the boundary epoch and comparing
its hash with the file on disk.
"""
from __future__ import annotations
import argparse, hashlib, json, os

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms.v2 import functional as TF

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MODEL_NAME = "mobilenetv3_small_100"
NUM_CLASSES = 100
BATCH_SIZE = 256
LR = 1e-3
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
PRE_CROP_RESIZE = 256
EVAL_SIZE = 224
CROP_PAD = 4
STATE_DIRNAME = ".resume"


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _resize_to(x, size):
    return TF.resize(x, [size, size], antialias=True)


def _load_data(data_dir, source):
    tr = os.path.join(data_dir, "cifar100_train.npz")
    te = os.path.join(data_dir, "cifar100_test.npz")
    if os.path.isfile(tr) and os.path.isfile(te):
        a, b = np.load(tr), np.load(te)
        out = (a["x"], a["y"], b["x"], b["y"])
    else:
        if source != "download":
            raise SystemExit(f"no cached arrays in {data_dir} and --data-source={source}")
        import torchvision
        os.makedirs(data_dir, exist_ok=True)
        dtr = torchvision.datasets.CIFAR100(root=data_dir, train=True, download=True)
        dte = torchvision.datasets.CIFAR100(root=data_dir, train=False, download=True)
        out = (dtr.data, np.array(dtr.targets), dte.data, np.array(dte.targets))
        np.savez(tr, x=out[0], y=out[1])
        np.savez(te, x=out[2], y=out[3])
    xtr, ytr, xte, yte = [np.asarray(v) for v in out]
    if xtr.shape != (50000, 32, 32, 3) or xte.shape != (10000, 32, 32, 3):
        raise SystemExit(f"unexpected CIFAR-100 shapes {xtr.shape} {xte.shape}")
    if ytr.shape != (50000,) or yte.shape != (10000,):
        raise SystemExit(f"unexpected label shapes {ytr.shape} {yte.shape}")
    return xtr, ytr, xte, yte


def _prep_batch(x, device, gen=None):
    """Resize, pad, one random EVAL_SIZE square window per sample, random flip.

    Windows are gathered with unfold so every sample gets a full crop.
    Selecting a single pixel per sample and reshaping it (an earlier version of
    this function) cannot produce a valid image tensor.
    """
    x = _resize_to(x.permute(0, 3, 1, 2).float(), PRE_CROP_RESIZE)
    pad = CROP_PAD
    x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    s = EVAL_SIZE
    wins = x.unfold(2, s, 1).unfold(3, s, 1)
    b, c = wins.size(0), wins.size(1)
    i = torch.randint(0, 2 * pad + 1, (2, b), device=device, generator=gen)
    x = wins[torch.arange(b, device=device), :, i[0], i[1]]
    if tuple(x.shape) != (b, c, s, s):
        raise RuntimeError(f"crop produced {tuple(x.shape)}, expected {(b, c, s, s)}")
    flip = torch.rand(b, device=device, generator=gen) < 0.5
    x[flip] = torch.flip(x[flip], dims=[3])
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, -1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, -1, 1, 1)
    return (x / 255.0 - mean) / std, 2.0


@torch.no_grad()
def compute_logits(model, x, device, batch_size=128):
    model.eval()
    x = torch.as_tensor(x)
    out = []
    for i in range(0, x.shape[0], batch_size):
        xb = x[i:i + batch_size].float().permute(0, 3, 1, 2)
        xb = _resize_to(xb, EVAL_SIZE).to(device)
        mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, -1, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=device).view(1, -1, 1, 1)
        out.append(model((xb / 255.0 - mean) / std).float().cpu())
    return torch.cat(out, 0)


def fit_temperature(logits, labels):
    criterion = torch.nn.CrossEntropyLoss()
    opt = torch.optim.LBFGS([torch.zeros(1, requires_grad=True)], lr=0.01, max_iter=50)

    def closure():
        opt.zero_grad()
        loss = criterion(logits * torch.exp(opt.param_groups[0]["params"][0]), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(opt.param_groups[0]["params"][0]).item())


def _atomic_savez(path, arrays):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    return tmp


def _state_path(out_dir, trace):
    return os.path.join(out_dir, STATE_DIRNAME, f"{trace}__resume.pt")


def _save_state(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--split-manifest", required=True)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="results/stage7")
    ap.add_argument("--weights-dir", default="weights")
    ap.add_argument("--data-source", default="download")
    ap.add_argument("--epochs-override", type=int, default=None)
    ap.add_argument("--schedule-epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--pretrained", dest="pretrained", action="store_true", default=True)
    ap.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    ap.add_argument("--allow-legacy-resume", action="store_true")
    args = ap.parse_args()

    import timm
    from torch.utils.data import DataLoader, TensorDataset
    from make_split import subset_indices

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(args.split_manifest) as fh:
        manifest = json.load(fh)
    traces = {t["id"]: t for t in manifest["traces"]}
    if args.trace not in traces:
        raise SystemExit(f"trace {args.trace} absent from manifest")
    tr = traces[args.trace]
    n_val, n_test = int(manifest["n_val"]), int(manifest["n_test"])
    train_seed = int(tr["train_seed"] + args.seed_offset)
    run_epochs = args.epochs_override if args.epochs_override is not None else args.schedule_epochs
    total_epochs = args.schedule_epochs

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.weights_dir, exist_ok=True)
    spath = _state_path(args.out_dir, args.trace)

    state = None
    start = 1
    if os.path.isfile(spath):
        state = torch.load(spath, map_location="cpu", weights_only=False)
        if state.get("trace") != args.trace or int(state.get("train_seed", -1)) != train_seed:
            raise SystemExit("resume state belongs to a different trace or seed")
        start = int(state["epoch"]) + 1
        print(f"RESUME trace={args.trace} last_epoch={state['epoch']} next={start}", flush=True)
    else:
        existing = [e for e in range(1, run_epochs + 1)
                    if os.path.isfile(os.path.join(args.out_dir, f"{args.trace}__epoch{e:03d}.npz"))]
        if existing and not args.allow_legacy_resume:
            raise SystemExit(
                f"epochs {existing} exist but no resume state; refusing because legacy "
                "checkpoints cannot be resumed bit-identically. Pass --allow-legacy-resume "
                "to skip them, or clear them.")
        if existing:
            start = max(existing) + 1
            print(f"LEGACY resume: skipping {existing}, starting at {start}", flush=True)

    torch.manual_seed(train_seed)
    np.random.seed(train_seed % (2 ** 32))

    xtr, ytr, xte, yte = _load_data(args.data_dir, args.data_source)
    val_idx = np.asarray(manifest["val_idx"], dtype=np.int64)
    test_idx = np.asarray(manifest["test_idx"], dtype=np.int64)
    x_val, y_val = xte[val_idx], yte[val_idx]
    x_te, y_te = xte[test_idx], yte[test_idx]
    if x_val.shape[0] != n_val or x_te.shape[0] != n_test:
        raise SystemExit(f"manifest/split size mismatch {x_val.shape[0]}/{x_te.shape[0]}")
    idx = np.arange(xtr.shape[0]) if tr["fraction"] == 1.0 else \
        subset_indices(float(tr["fraction"]), int(tr["subset_seed"]))
    if idx.size != int(tr["n_train"]):
        raise SystemExit(f"subset size {idx.size} != manifest n_train {tr['n_train']}")
    x_tr = torch.from_numpy(xtr[idx]).float()
    y_tr = torch.from_numpy(ytr[idx]).long()

    model = timm.create_model(MODEL_NAME, pretrained=args.pretrained, num_classes=NUM_CLASSES).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.schedule_epochs)
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["opt"])
        scheduler.load_state_dict(state["sched"])
        print("STATE_RESTORED model+opt+sched", flush=True)

    os.makedirs(os.path.join(args.out_dir, STATE_DIRNAME), exist_ok=True)
    log_path = os.path.join(args.out_dir, f"{args.trace}.jsonl")
    for epoch in range(start, run_epochs + 1):
        g_loader = torch.Generator()
        g_loader.manual_seed(train_seed * 1000 + epoch)
        g_aug = torch.Generator(device=device.type)
        g_aug.manual_seed(train_seed * 1000 + epoch + 500000)
        loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=args.batch_size,
                            shuffle=True, generator=g_loader, drop_last=False,
                            num_workers=args.num_workers)
        model.train()
        for xb, yb in loader:
            x, scale = _prep_batch(xb, device, gen=g_aug)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x) / scale, yb.to(device))
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_logits = compute_logits(model, x_val, device)
        temperature = fit_temperature(val_logits, torch.from_numpy(y_val).long())
        test_logits = compute_logits(model, x_te, device)
        npz_path = os.path.join(args.out_dir, f"{args.trace}__epoch{epoch:03d}.npz")
        tmp = _atomic_savez(npz_path, {
            "val_logits": val_logits.numpy().astype(np.float64),
            "val_labels": y_val.astype(np.int64),
            "test_logits": test_logits.numpy().astype(np.float64),
            "test_labels": y_te.astype(np.int64)})
        new_sha = _sha256_file(tmp)
        adopted = False
        if os.path.isfile(npz_path):
            old_sha = _sha256_file(npz_path)
            if old_sha != new_sha:
                os.remove(tmp)
                raise SystemExit(f"boundary epoch {epoch} not reproducible: {old_sha[:12]} != {new_sha[:12]}")
            os.remove(tmp)
            adopted = True
        else:
            os.replace(tmp, npz_path)
        if not adopted:
            with open(log_path, "a") as fh:
                fh.write(json.dumps({"trace": args.trace, "epoch": epoch,
                                     "temperature": temperature, "sha256": new_sha}) + "\n")
        _save_state(spath, {
            "schema": 1, "trace": args.trace, "train_seed": train_seed, "epoch": epoch,
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "opt": optimizer.state_dict(), "sched": scheduler.state_dict(),
            "npz_sha256": new_sha,
            "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                    "loader": g_loader.get_state(), "aug": g_aug.get_state()}})
        print(f"EPOCH {epoch} T={temperature:.4f} sha={new_sha[:12]} "
              f"{'boundary-adopted' if adopted else 'state-saved'}", flush=True)

    if run_epochs == total_epochs:
        wp = os.path.join(args.weights_dir, f"{args.trace}.pth")
        torch.save(model.state_dict(), wp + ".tmp")
        os.replace(wp + ".tmp", wp)
        print(f"WEIGHTS {wp}", flush=True)


if __name__ == "__main__":
    main()
