#!/usr/bin/env python3
"""Recompute the VeriTaS metrics report for finished run dirs, from results.jsonl.

    python scripts/report_metrics.py out/gt_evidence-2026_q1-evidence_only-gemini-3-flash
    python scripts/report_metrics.py out/veritas-* --write

Nothing is re-judged: the per-claim predictions are read back and re-scored, so a
run that predates a metric (the direction-flip decomposition, say) gets it without
paying for the run again. ``--write`` updates summary.json["metrics"] and
metrics_report.txt in place; without it the report only goes to stdout.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mafc.eval.veritas.labels import Veritas7Label
from mafc.eval.veritas.metrics import compute_veritas_metrics, format_veritas_metrics_report

_LABELS_7 = {label.value for label in Veritas7Label}


def load_results(run_dir: Path) -> list[dict]:
    path = run_dir / "results.jsonl"
    if not path.exists():
        return []
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def infer_label_scheme(run_dir: Path, results: list[dict]) -> int:
    """Read the scheme off the run's own metadata, falling back to the labels used."""
    for name in ("run_meta.json", "rejudge_config.json", "config.json"):
        path = run_dir / name
        if path.exists():
            try:
                meta = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            scheme = meta.get("label_scheme") or (meta.get("benchmark") or {}).get("label_scheme")
            if scheme in (3, 7):
                return int(scheme)
    labels = {r.get("ground_truth") for r in results} | {r.get("predicted") for r in results}
    return 7 if labels & _LABELS_7 else 3


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", type=Path, help="Run directories containing results.jsonl.")
    p.add_argument(
        "--label-scheme",
        type=int,
        default=None,
        choices=(3, 7),
        help="Override the scheme inferred from the run's metadata.",
    )
    p.add_argument(
        "--ids",
        type=Path,
        default=None,
        help="JSON array of claim ids; score only those. Never writes, since a subset "
        "report is not the run's headline (see select_clean_claims.py).",
    )
    p.add_argument(
        "--write",
        action="store_true",
        help="Rewrite summary.json['metrics'] and metrics_report.txt in each run dir.",
    )
    args = p.parse_args()
    if args.ids and args.write:
        p.error("--ids cannot be combined with --write: a subset must not overwrite the run's own metrics.")
    return args


def main() -> None:
    args = parse_args()
    ids = set(json.loads(args.ids.read_text(encoding="utf-8"))) if args.ids else None
    for run_dir in args.run_dirs:
        results = load_results(run_dir)
        if not results:
            print(f"{run_dir}: no results.jsonl, skipped\n")
            continue
        scheme = args.label_scheme or infer_label_scheme(run_dir, results)
        if ids is not None:
            # Scheme is inferred from the full run before filtering: a subset can
            # easily miss a label entirely, which would flip the inference.
            missing = ids - {r.get("claim_id") for r in results}
            results = [r for r in results if r.get("claim_id") in ids]
            if missing:
                print(f"{run_dir}: {len(missing)}/{len(ids)} subset ids absent from this run")
        metrics = compute_veritas_metrics(results, label_scheme=scheme)
        if not metrics:
            print(f"{run_dir}: no scored predictions, skipped\n")
            continue
        report = format_veritas_metrics_report(metrics, label_scheme=scheme)
        subset_note = f", subset {args.ids.name}" if ids is not None else ""
        header = f"{run_dir}  ({scheme}-class, {len(results)} rows{subset_note})\n" + "=" * 72 + "\n"
        print(header + report + "\n")

        if args.write:
            summary_path = run_dir / "summary.json"
            if summary_path.exists():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                summary["metrics"] = metrics
                summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            (run_dir / "metrics_report.txt").write_text(header + report, encoding="utf-8")


if __name__ == "__main__":
    main()
