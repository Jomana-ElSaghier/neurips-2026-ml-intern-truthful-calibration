"""Validation-split classification error for every checkpoint (leakage audit).

The approved E12 filter reads each record's *test-split* error. To evaluate a
selection rule that never touches test labels, this computes the validation
error of every checkpoint from its validation logits and labels, with the same
argmax rule the pipeline uses (E6: lowest index on ties). Temperature scaling
with any finite T > 0 does not change the argmax, so the raw logits give the
same prediction as the scaled probabilities; for the degenerate fit (T -> inf)
the pipeline itself uses the logit argmax.

Batches of traces are downloaded, read and deleted (the pool is 16.3 GB).
Resumable. Needs HF_TOKEN with read access to the gated dataset.

Output CSV: name, trace, epoch, val_err, val_n, test_err_check, source_sha256
(test_err_check recomputes the test error the same way, as a cross-check
against the published metrics.csv).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_streaming_in_batches import download, traces_from_manifest  # noqa: E402
from src import data  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def err_of(logits, labels) -> float:
    r = np.argmax(np.asarray(logits, dtype=np.float64), axis=1)  # lowest index on ties
    return float(np.mean(r != np.asarray(labels).astype(np.int64)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=5)
    a = ap.parse_args(argv)
    traces = traces_from_manifest(a.manifest)
    batches = [traces[i:i + a.batch] for i in range(0, len(traces), a.batch)]
    a.work.mkdir(parents=True, exist_ok=True)
    for i, b in enumerate(batches):
        part = a.work / f"val_err_{i:02d}.csv"
        if part.is_file():
            continue
        dest = a.work / f"dl_{i:02d}"
        download(b, dest)
        files = sorted((dest / "checkpoints").glob("*.npz"))
        if len(files) != 100 * len(b):
            print(f"batch {i}: expected {100 * len(b)} files, got {len(files)}", file=sys.stderr)
            return 3
        rows = []
        for f in files:
            cp = data.load_checkpoint(f, name=f.stem)
            trace, epoch = data.parse_checkpoint_name(f.stem)
            rows.append({"name": f.stem, "trace": trace, "epoch": epoch,
                         "val_err": repr(err_of(cp.val_logits, cp.val_labels)),
                         "val_n": int(np.asarray(cp.val_labels).size),
                         "test_err_check": repr(err_of(cp.test_logits, cp.test_labels)),
                         "source_sha256": sha256_file(f)})
        tmp = part.with_suffix(".tmp")
        with open(tmp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        tmp.rename(part)
        shutil.rmtree(dest)
        print(f"batch {i + 1}/{len(batches)} done", flush=True)
    rows = []
    for i in range(len(batches)):
        with open(a.work / f"val_err_{i:02d}.csv", newline="") as fh:
            rows.extend(csv.DictReader(fh))
    rows.sort(key=lambda r: (r["trace"], int(r["epoch"])))
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps({"rows": len(rows), "out": str(a.out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
