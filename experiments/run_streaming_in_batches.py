"""Run the streaming driver over the 4,000-checkpoint pool on a disk smaller than the pool.

The pool is 16.3 GB. This downloads a batch of traces, runs
`reproduce_table1_streaming.py` on that batch with `--warmup none` (every
checkpoint's metrics are kept), deletes the batch and moves on. A checkpoint's
metrics depend only on its own logits, so concatenating the per-batch
`metrics.csv` files gives exactly the per-checkpoint table a single run would
write. Arms (approved err <= 0.6, sensitivity) are then row filters of that
table, computed by `final_analysis.py` with the drivers' own `correlate`.

Resumable: a batch whose output already has a complete metrics.csv is skipped.
Needs HF_TOKEN in the environment (read access to the gated dataset).

Usage:
  HF_TOKEN=... python experiments/run_streaming_in_batches.py --work /path --batch 5
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "JomanaElsaghier/s7-cifar100-table1-checkpoints"
REV = "3f6d77e96ebb9e6ec06d9d1a1c5223af888ef79b"


def traces_from_manifest(path: Path) -> list[str]:
    man = json.loads(path.read_text())
    names = sorted({r["name"].split("__", 1)[0] for r in man["records"]})
    assert len(names) == 40, names
    return names


def download(traces, dest: Path):
    from huggingface_hub import snapshot_download

    snapshot_download(REPO, repo_type="dataset", revision=REV, local_dir=str(dest),
                      allow_patterns=[f"checkpoints/{t}__epoch*.npz" for t in traces],
                      max_workers=8)


def complete(out: Path, n_expected: int) -> bool:
    f = out / "metrics.csv"
    if not f.is_file():
        return False
    with open(f) as fh:
        return sum(1 for _ in fh) - 1 == n_expected


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True, help="logits_manifest_v3.json")
    ap.add_argument("--batch", type=int, default=5)
    a = ap.parse_args(argv)
    traces = traces_from_manifest(a.manifest)
    batches = [traces[i:i + a.batch] for i in range(0, len(traces), a.batch)]
    a.work.mkdir(parents=True, exist_ok=True)

    prefetch: dict[int, threading.Thread] = {}

    def start_download(i):
        dest = a.work / f"dl_{i:02d}"
        t = threading.Thread(target=download, args=(batches[i], dest), daemon=True)
        t.start()
        prefetch[i] = t

    todo = [i for i, b in enumerate(batches) if not complete(a.work / f"out_{i:02d}", 100 * len(b))]
    for k, i in enumerate(todo):
        if i not in prefetch:
            start_download(i)
        prefetch[i].join()
        if k + 1 < len(todo):
            start_download(todo[k + 1])  # overlap the next download with this compute
        dl = a.work / f"dl_{i:02d}" / "checkpoints"
        n = len(list(dl.glob("*.npz")))
        if n != 100 * len(batches[i]):
            print(f"batch {i}: expected {100 * len(batches[i])} files, got {n}", file=sys.stderr)
            return 3
        out = a.work / f"out_{i:02d}"
        rc = subprocess.call([sys.executable, str(ROOT / "experiments" / "reproduce_table1_streaming.py"),
                              "--logits-dir", str(dl), "--out", str(out), "--aggregation", "pooled",
                              "--warmup", "none", "--quiet",
                              "--driver-note", f"batch {i}: {','.join(batches[i])}"])
        if rc != 0 or not complete(out, n):
            print(f"batch {i}: driver rc={rc}", file=sys.stderr)
            return rc or 4
        shutil.rmtree(a.work / f"dl_{i:02d}")
        print(f"batch {i + 1}/{len(batches)} done: {','.join(batches[i])}", flush=True)

    # merge
    rows, header = [], None
    inputs = []
    for i in range(len(batches)):
        out = a.work / f"out_{i:02d}"
        with open(out / "metrics.csv", newline="") as fh:
            r = csv.reader(fh)
            h = next(r)
            header = header or h
            assert h == header
            rows.extend(r)
        inputs.extend(json.loads((out / "manifest.json").read_text())["inputs"])
    rows.sort(key=lambda r: (r[1], int(r[2])))
    with open(a.work / "metrics_merged.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    (a.work / "inputs_merged.json").write_text(json.dumps(inputs, indent=1) + "\n")
    print(f"merged {len(rows)} rows from {len(batches)} batches", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
