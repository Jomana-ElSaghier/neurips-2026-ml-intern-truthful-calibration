"""Streaming driver for Table 1 (Stage 8).

Why this file exists
--------------------
`reproduce_table1.py` calls `data.discover_checkpoints`, which loads **every**
checkpoint and keeps it. Each checkpoint is two (5000, 100) float64 matrices
(~8 MB), so the Stage 7 pool of 4,000 files needs ~32 GB resident and the job
is OOM-killed (exit 137) on any CPU flavor.

This driver performs the *same* sequence in the *same* order with the *same*
functions from `src`:

    load_checkpoint -> fit_temperature -> apply_temperature ->
    evaluate_checkpoint -> (per-checkpoint record only)

and then the same `evaluation.correlate` and `reporting.write_run` calls that
`reproduce_table1.py` makes. The only difference is that the logit arrays are
released after each checkpoint, so peak memory is one checkpoint instead of
4,000. No metric, no fit setting, no binning rule and no aggregation rule is
re-implemented here.

Equivalence is not asserted by argument: `--only-traces` exists so the same
subset can be run through both drivers and the two outputs compared
(`results/table1/equivalence.json`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import calibration, data, evaluation, protocol, reporting  # noqa: E402

EXIT_OK = 0
EXIT_PROTOCOL = 2
EXIT_MISSING_ARTIFACTS = 3
EXIT_EVALUATION = 4


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate Table 1 (within-model) with bounded memory."
    )
    p.add_argument("--logits-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--aggregation", choices=("pooled", "per_trace_mean"), required=True)
    p.add_argument("--warmup", default=protocol.DEFAULT_WARMUP_SPEC,
                   help="E12 default 'err_threshold:0.6'; sensitivity arms 'none', "
                        "'drop_first:<n>', 'err_threshold:<x>'")
    p.add_argument("--tie-policy", default="seeded_uniform",
                   choices=("seeded_uniform", "stable_index"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--expect-classes", type=int, default=protocol.PAPER["n_classes"])
    p.add_argument("--expect-val", type=int, default=protocol.PAPER["n_val"])
    p.add_argument("--expect-test", type=int, default=protocol.PAPER["n_test"])
    p.add_argument("--only-traces", default="",
                   help="comma-separated trace names; used for equivalence tests")
    p.add_argument("--driver-note", default="",
                   help="free text recorded in the manifest")
    p.add_argument("--quiet", action="store_true")
    return p


def _warmup_from_spec(spec: str):
    return protocol.warmup_from_spec(spec)


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        warmup = _warmup_from_spec(a.warmup)
        protocol.validate_evaluation_config(
            n_test=a.expect_test, n_val=a.expect_val, n_classes=a.expect_classes,
            enforce_paper_contract=True,
        )
        digest = protocol.verify_decisions()
        protocol.verify_assumptions()

        logits_dir = Path(a.logits_dir)
        if not logits_dir.is_dir():
            print(f"error: checkpoint directory does not exist: {logits_dir}", file=sys.stderr)
            return EXIT_MISSING_ARTIFACTS

        only = {t for t in a.only_traces.split(",") if t}
        entries = []
        for path in sorted(logits_dir.glob("*.npz")):
            if not path.is_file():
                continue
            trace, epoch = data.parse_checkpoint_name(path.stem)
            if only and trace not in only:
                continue
            entries.append((trace, epoch, path))
        entries.sort(key=lambda t: (t[0], t[1]))
        if not entries:
            print("error: no checkpoints found", file=sys.stderr)
            return EXIT_MISSING_ARTIFACTS

        records, fits, inputs = [], [], []
        for trace, epoch, path in entries:
            cp = data.load_checkpoint(
                path, name=path.stem, trace=trace, epoch=epoch,
                expect_classes=a.expect_classes,
                expect_val=a.expect_val, expect_test=a.expect_test,
            )
            keep = warmup.keep(cp.epoch if cp.epoch is not None else 0, protocol.PAPER["epochs"])
            if keep:
                fit = calibration.fit_temperature(cp.val_logits, cp.val_labels)
                probs = calibration.apply_temperature(cp.test_logits, fit.temperature)
                rec = evaluation.evaluate_checkpoint(
                    probs, cp.test_labels, specs=protocol.METRIC_SPECS,
                    tie_policy=a.tie_policy, seed=a.seed, name=cp.name,
                    trace=cp.trace, epoch=cp.epoch, temperature=fit.temperature,
                    argmax_logits=cp.test_logits if fit.temperature is None else None,
                )
                # E12: filter on the record's own err, exactly as reproduce_table1.py.
                keep = warmup.keep_record(rec.err)
                if keep:
                    records.append(rec)
                    fits.append({"name": cp.name, **fit.describe()})
            inputs.append({**cp.describe(), "file": path.name, "kept": bool(keep)})
            del cp  # the whole point: one checkpoint resident, not 4,000

        if not records:
            raise protocol.UnresolvedDecision(
                "the warm-up policy removed every checkpoint; nothing to correlate"
            )

        protocol.validate_records(
            records, max_traces=protocol.PAPER["within_traces"],
            max_checkpoints=protocol.PAPER["within_traces"] * protocol.PAPER["epochs"],
            require_trace=a.aggregation == "per_trace_mean",
        )

        correlations = [
            evaluation.correlate(records, x, y, aggregation=a.aggregation)
            for (x, y) in protocol.TABLE1_PAIRS
        ]

        inputs_digest = hashlib.sha256(
            "\n".join(f"{i['file']} {i['source_sha256']}" for i in inputs).encode()
        ).hexdigest()

        cfg = protocol.ProtocolConfig(
            aggregation=a.aggregation, warmup=warmup,
            tie_policy=a.tie_policy, seed=a.seed,
            uncertainty=None,  # point estimates here; E13 intervals: experiments/final_analysis.py
        )
        cfg.validate_values()
        cfg.assert_uncertainty_disabled()

        manifest = {
            "mode": "evaluation of supplied checkpoints (streaming driver)",
            "synthetic": False,
            "driver": "experiments/reproduce_table1_streaming.py",
            "driver_note": a.driver_note,
            "paper": protocol.PAPER["arxiv"],
            "table": protocol.PAPER["table"],
            "logits_dir_name": logits_dir.resolve().name,
            "inputs": inputs,
            "inputs_sha256": inputs_digest,
            "n_checkpoints_found": len(entries),
            "n_checkpoints_kept": len(records),
            "fit_settings": {
                "fitted_on": "validation logits only",
                "method": "L-BFGS-B on beta = 1/T with analytic gradient (ftol disabled)",
                "cross_check": "Brent root of d(NLL)/d(beta) on the beta bounds",
                "convergence": "|d(NLL)/d(beta)| <= gtol at the returned beta",
                "gtol": calibration.DEFAULT_GTOL,
                "beta_bounds": list(calibration.DEFAULT_BETA_BOUNDS),
                "n_degenerate": sum(1 for f in fits if f["degenerate"]),
                "degenerate_checkpoints": [f["name"] for f in fits if f["degenerate"]],
                "degenerate_argmax": "logit argmax (T-invariant); probabilities are the uniform limit",
                "n_at_bound": sum(1 for f in fits if f["at_bound"]),
                "n_not_converged": sum(1 for f in fits if not f["converged"]),
                "n_cross_check_disagree": sum(1 for f in fits if f["cross_check_agrees"] is False),
            },
            "temperature_fits": fits,
            "decisions": {k: v[0] for k, v in protocol.DECISION_STATUS.items()},
            "decisions_sha256": digest,
            "unresolved_decisions": sorted(protocol.UNRESOLVED_DECISIONS),
            "uncertainty": None,
            "notes": [
                "point estimates only: E13 intervals (trace-cluster bootstrap) are computed from metrics.csv by experiments/final_analysis.py",
                "paper rho and reproduced rho are separate columns in correlations.csv",
                "streaming driver: identical evaluation code to reproduce_table1.py, one checkpoint resident",
            ],
        }

        reporting.write_run(
            a.out, records=records, correlations=correlations, manifest=manifest,
            reference=protocol.TABLE1_WITHIN, protocol=cfg.describe(),
            assumptions=protocol.assumption_records(),
        )

        if not a.quiet:
            print(f"checkpoints evaluated: {len(records)} (of {len(entries)} found)")
            print(f"aggregation: {a.aggregation}  warmup: {a.warmup}")
            print(f"written: {a.out}")
        return EXIT_OK

    except data.DataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_MISSING_ARTIFACTS
    except (protocol.UnresolvedDecision, protocol.ProtocolDrift) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_PROTOCOL
    except (evaluation.EvaluationError, calibration.CalibrationError,
            reporting.ReportingError) as exc:
        print(f"error: evaluation failed ({type(exc).__name__}): {exc}", file=sys.stderr)
        return EXIT_EVALUATION


if __name__ == "__main__":
    raise SystemExit(main())
