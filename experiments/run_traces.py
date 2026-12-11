"""Stage 7 orchestration: train several traces, then upload additively.

This file does not touch training mathematics. Each trace is a separate
subprocess run of the committed, GPU-tested experiments/train_pool.py, so every
trace starts from the same documented contract (same seeds, same split, same
schedule). Nothing here re-implements the recipe.

Uploads are strictly additive: a file is uploaded only if it is absent from the
remote checkpoints/ directory. If a remote file exists with a different hash the
run aborts instead of overwriting it.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def remote_index(api, repo, path="checkpoints"):
    idx = {}
    try:
        it = api.list_repo_tree(repo, path_in_repo=path, repo_type="dataset",
                                recursive=True, expand=True)
    except Exception:
        return idx
    for e in it:
        p = getattr(e, "path", None)
        if p and p.endswith(".npz"):
            lfs = getattr(e, "lfs", None)
            idx[os.path.basename(p)] = {
                "path": p,
                "bytes": getattr(e, "size", None),
                "sha256": getattr(lfs, "sha256", None) if lfs else None,
            }
    return idx


def train_one(args, trace):
    cmd = [sys.executable, os.path.join(args.repo_root, "experiments", "train_pool.py"),
           "--trace", trace,
           "--split-manifest", args.split_manifest,
           "--out-dir", args.out_dir,
           "--weights-dir", args.weights_dir,
           "--data-dir", args.data_dir,
           "--data-source", args.data_source,
           "--schedule-epochs", str(args.epochs)]
    print("TRAIN_START", trace, flush=True)
    t0 = time.time()
    rc = subprocess.run(cmd, cwd=args.repo_root).returncode
    print("TRAIN_END", trace, "rc", rc, "seconds", round(time.time() - t0, 1), flush=True)
    return rc


def local_files(args, trace):
    names = sorted(f for f in os.listdir(args.out_dir)
                   if f.startswith(trace + "__epoch") and f.endswith(".npz"))
    return names


def upload_trace(args, api, idx, trace):
    names = local_files(args, trace)
    conflicts, todo = [], []
    for n in names:
        local_sha = sha256_file(os.path.join(args.out_dir, n))
        if n in idx:
            if idx[n]["sha256"] and idx[n]["sha256"] != local_sha:
                conflicts.append((n, idx[n]["sha256"], local_sha))
            continue
        todo.append(n)
    if conflicts:
        for n, r, l in conflicts[:3]:
            print("CONFLICT", n, "remote", r[:12], "local", l[:12], flush=True)
        raise SystemExit(f"{len(conflicts)} remote files differ; refusing to overwrite")
    if todo:
        api.upload_folder(folder_path=args.out_dir, path_in_repo="checkpoints",
                          repo_id=args.repo, repo_type="dataset", allow_patterns=todo,
                          commit_message=f"Stage 7: add trace {trace} ({len(todo)} checkpoints)")
    weights = os.path.join(args.weights_dir, trace + "__final.pt")
    if os.path.isfile(weights):
        api.upload_file(path_or_fileobj=weights, path_in_repo=f"weights/{trace}__final.pt",
                        repo_id=args.repo, repo_type="dataset",
                        commit_message=f"Stage 7: add trace {trace} final weights")
    return names, todo


def verify_trace(args, api, trace, names):
    idx = remote_index(api, args.repo)
    missing = [n for n in names if n not in idx]
    bad = [n for n in names
           if n in idx and idx[n]["sha256"] and idx[n]["sha256"] != sha256_file(os.path.join(args.out_dir, n))]
    ok = len(names) - len(missing) - len(bad)
    print(f"VERIFY {trace}: local={len(names)} remote_ok={ok} missing={len(missing)} hash_mismatch={len(bad)}", flush=True)
    if missing or bad:
        raise SystemExit(f"{trace}: upload incomplete")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--repo-root", default=os.environ.get("S7_REPO_ROOT", "."))
    ap.add_argument("--split-manifest", default="./code/experiments/split_manifest.json")
    ap.add_argument("--out-dir", default="./checkpoints")
    ap.add_argument("--weights-dir", default="./weights")
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--data-source", default="hf", choices=["hf", "torchvision"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--upload-only", action="store_true")
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.weights_dir, exist_ok=True)

    traces = [t for t in args.traces.split(",") if t]
    seed_sha = None
    sm = os.path.join(args.repo_root, args.split_manifest)
    if os.path.isfile(sm):
        seed_sha = json.load(open(sm)).get("manifest_sha256")
    print("ORCH_START", json.dumps({"traces": traces, "repo": args.repo,
                                    "split_sha": seed_sha, "epochs": args.epochs,
                                    "upload_only": args.upload_only}), flush=True)

    idx = remote_index(api, args.repo)
    print("REMOTE_NPZ", len(idx), flush=True)

    for trace in traces:
        if any(n.startswith(trace + "__epoch") for n in idx):
            print("SKIP_ALREADY_PRESENT", trace, flush=True)
            continue
        if not args.upload_only:
            if train_one(args, trace) != 0:
                raise SystemExit(f"training failed for {trace}")
        names, todo = upload_trace(args, api, idx, trace)
        print(f"UPLOAD {trace}: {len(todo)} new of {len(names)}", flush=True)
        idx = remote_index(api, args.repo)
        if not args.skip_verify:
            verify_trace(args, api, trace, names)

    final = remote_index(api, args.repo)
    print("ORCH_DONE remote_npz=", len(final), flush=True)


if __name__ == "__main__":
    main()
