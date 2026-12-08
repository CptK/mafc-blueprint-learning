#!/usr/bin/env python3
"""One table over every ground-truth-evidence arm, for one or more pipeline runs.

    python -m scripts.ablations.gt_evidence.summarize_arms \
        --run blueprint=out/gt_evidence-2026_q1 \
        --run strategy=out/gt_strat-2026_q1 \
        --gold out/gt_evidence-2026_q1-evidence_only-gemini-3-flash \
        --baseline blueprint=out/veritas-2026_q1-7class-20260806-eom_v4_hybrid-fixes \
        --baseline strategy=out/veritas-2026_q1-7class-20260810-single-strat

Each ``--run NAME=PREFIX`` contributes the arms found at ``PREFIX-<arm>/``.

Every number is computed on the SAME claims — the intersection across every arm
of every run, plus gold. Arms differ in how many claims they can score at all
(oracle-filtering empties low-recall claims, augmentation needs a comparison
entry), and comparing them on their own coverage would reward exactly the arms
that dropped the hardest claims. The intersection costs some n and buys the only
comparison that means anything.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from mafc.eval.metrics import direction_metrics
from mafc.eval.veritas.metrics import COARSEN_7_TO_3, DEADBAND_BY_SCHEME

ARMS: list[tuple[str, str]] = [
    ("pipeline_none", "pipeline evidence, unfiltered (baseline)"),
    ("pipeline_oracle", "filtered to items matching gold  [ORACLE]"),
    ("pipeline_relevance", "filtered: drop off-topic + retrieval stubs"),
    ("pipeline_random", "filtered at random, volume-matched to oracle"),
    ("augment_found", "+ gold findings it ALREADY had (volume control)"),
    ("augment_missing", "+ gold findings it MISSED  [repair, ORACLE]"),
    ("augment_all", "+ every gold finding"),
]


def load(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    r = json.loads(line)
                    out[str(r["claim_id"])] = r
                except (json.JSONDecodeError, KeyError):
                    pass
    return out


def scored(d: dict[str, dict]) -> set[str]:
    return {
        i
        for i, r in d.items()
        if r.get("predicted_score") is not None and r.get("gt_integrity_score") is not None
    }


def metrics_for(d: dict[str, dict], ids) -> dict[str, float]:
    """Return MSE, MAE, acc_7, acc_3 and the flip decomposition over ``ids``.

    acc_3 coarsens both sides with the benchmark's own 7->3 mapping rather than
    thresholding the continuous score, so it matches what compute_veritas_metrics
    reports; labels outside the mapping (a 3-class run) pass through unchanged.
    The flip fields come from the same helper the run reports use, so an arm's
    numbers here mean exactly what metrics_report.txt means by them.
    """
    n = len(ids)
    gt = [d[i]["gt_integrity_score"] for i in ids]
    pred = [d[i]["predicted_score"] for i in ids]
    out = {
        "mse": sum((g - p) ** 2 for g, p in zip(gt, pred)) / n,
        "mae": sum(abs(g - p) for g, p in zip(gt, pred)) / n,
        "acc7": sum(1 for i in ids if d[i].get("correct")) / n,
        "acc3": sum(
            1
            for i in ids
            if COARSEN_7_TO_3.get(d[i]["ground_truth"], d[i]["ground_truth"])
            == COARSEN_7_TO_3.get(d[i]["predicted"], d[i]["predicted"])
        )
        / n,
    }
    out.update(direction_metrics(gt, pred, DEADBAND_BY_SCHEME[7]))
    return out


def mse_acc(d: dict[str, dict], ids) -> tuple[float, float]:
    m = metrics_for(d, ids)
    return m["mse"], m["acc7"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, metavar="NAME=PREFIX")
    p.add_argument("--gold", required=True, help="Run dir for the gold evidence_only arm.")
    p.add_argument(
        "--baseline",
        action="append",
        default=[],
        metavar="NAME=RUNDIR",
        help="Original pipeline run dir, reported for reference but excluded from the "
        "paired intersection (it was judged in its own harness, not this one).",
    )
    p.add_argument(
        "--refine",
        action="append",
        default=[],
        metavar="NAME=REFINED_RUNDIR",
        help="A run resumed with the refine node, paired against the --baseline of the "
        "same NAME. Reported separately from the arms: it is a different pipeline run, "
        "not a re-judging of one run's evidence.",
    )
    p.add_argument("--out", default=None, help="Also write the table here.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    runs = dict(kv.split("=", 1) for kv in args.run)
    baselines = dict(kv.split("=", 1) for kv in args.baseline)

    gold = load(Path(args.gold) / "results.jsonl")
    data: dict[tuple[str, str], dict[str, dict]] = {}
    for name, prefix in runs.items():
        for arm, _ in ARMS:
            d = load(Path(f"{prefix}-{arm}") / "results.jsonl")
            if d:
                data[(name, arm)] = d

    missing = [f"{n}/{a}" for n in runs for a, _ in ARMS if (n, a) not in data]
    common = scored(gold)
    for d in data.values():
        common &= scored(d)

    lines = [
        "Ground-truth-evidence ablation — all arms, all runs",
        "=" * 108,
        f"paired on {len(common)} claims scored by every arm of every run",
    ]
    if missing:
        lines.append(f"MISSING ARMS (excluded): {', '.join(missing)}")
    lines.append("")

    names = list(runs)
    # MAE is omitted: it moves monotonically with MSE across every arm here, so it
    # costs a column and adds nothing the MSE column does not already show.
    # MSE-nf is MSE with direction flips removed, and flip% their share of claims:
    # together they say whether an arm's MSE moved because it reversed fewer
    # verdicts or because it hedged better on the ones it already had right.
    width = 41  # per run: MSE, MSE-nf, flip%, acc7, acc3
    head = f"{'arm':<48}" + "".join(f"{n:>{width}}" for n in names)
    sub = f"{'':<48}" + "".join(
        f"{'MSE':>9}{'MSE-nf':>9}{'flip%':>7}{'Acc 7':>8}{'Acc 3':>8}" for _ in names
    )
    lines += [head, sub, "-" * len(sub)]

    def _cells(d) -> str:
        m = metrics_for(d, common)
        mse_nf = m.get("mse_excl_flips")
        nf = f"{mse_nf:>9.4f}" if mse_nf is not None else f"{'—':>9}"
        return f"{m['mse']:>9.4f}{nf}{m['flip_rate']:>7.1%}{m['acc7']:>8.2%}{m['acc3']:>8.2%}"

    for arm, label in ARMS:
        cells = "".join(_cells(data[(n, arm)]) if (n, arm) in data else f"{'—':>{width}}" for n in names)
        lines.append(f"{label:<48}{cells}")

    lines += [
        "-" * len(sub),
        f"{'GOLD evidence only (ceiling, no retrieval)':<48}" + "".join(_cells(gold) for _ in names),
    ]

    if baselines:
        lines += ["", "For reference — the original runs, judged in their own harness:"]
        for name, run_dir in baselines.items():
            d = load(Path(run_dir) / "results.jsonl")
            ids = scored(d) & common
            if ids:
                m = metrics_for(d, ids)
                lines.append(
                    f"  {name:<20} MSE={m['mse']:.4f}  MSE-nf={m.get('mse_excl_flips', float('nan')):.4f}  "
                    f"flip%={m['flip_rate']:.1%}  acc7={m['acc7']:.1%}  (n={len(ids)})"
                )
        lines.append(
            "  Not directly comparable to the arms above: those replay evidence without the\n"
            "  referent block, so every arm shares that condition and this one does not."
        )

    refines = dict(kv.split("=", 1) for kv in args.refine)
    if refines:
        lines += ["", "REFINE-NODE ABLATION — spending the iteration budget the graph left unspent", "-" * 72]
        for name, refined_dir in refines.items():
            base_dir = baselines.get(name)
            if base_dir is None:
                lines.append(f"  {name}: no --baseline given; skipped")
                continue
            before, after = load(Path(base_dir) / "results.jsonl"), load(Path(refined_dir) / "results.jsonl")
            paired = sorted(scored(before) & scored(after))
            if not paired:
                continue
            # Claims refine declined to act on were re-judged on identical evidence,
            # which makes them a placebo: whatever they move is resampling, not refine.
            touched = [
                i
                for i in paired
                if after[i].get("resumed")
                and after[i].get("evidence_after", 0) > after[i].get("evidence_before", 0)
            ]
            placebo = [i for i in paired if after[i].get("resumed") and i not in touched]

            def _d(ids):
                return sum(
                    (after[i]["gt_integrity_score"] - after[i]["predicted_score"]) ** 2
                    - (before[i]["gt_integrity_score"] - before[i]["predicted_score"]) ** 2
                    for i in ids
                ) / len(ids)

            b_mse, b_acc = mse_acc(before, paired)
            a_mse, a_acc = mse_acc(after, paired)
            lines += [
                f"  {name}: {len(paired)} claims, {len(touched) + len(placebo)} resumed "
                f"({len(touched)} gathered evidence, {len(placebo)} declined)",
                f"    before refine   MSE={b_mse:.4f}  acc7={b_acc:.1%}",
                f"    after  refine   MSE={a_mse:.4f}  acc7={a_acc:.1%}",
            ]
            if touched and placebo:
                lines += [
                    f"    gathered evidence      ΔSE={_d(touched):+.4f}  (n={len(touched)})",
                    f"    declined [PLACEBO]     ΔSE={_d(placebo):+.4f}  (n={len(placebo)}) "
                    "— identical evidence, re-judged",
                    f"    difference-in-differences = {_d(touched) - _d(placebo):+.4f}",
                    "    The placebo column is what re-judging alone moves. Only the",
                    "    difference between the two is attributable to refine.",
                ]

    lines += [
        "",
        "MSE-nf = MSE over claims that are not direction flips; flip% = share of claims where",
        f"prediction and ground truth land on opposite sides of the ±{DEADBAND_BY_SCHEME[7]:.3f} neutral band.",
        "[ORACLE] arms consult the answer key and cannot run at inference time.",
        "'vs base' is relative to that run's own unfiltered pipeline evidence.",
    ]

    table = "\n".join(lines) + "\n"
    print(table)
    if args.out:
        Path(args.out).write_text(table, encoding="utf-8")


if __name__ == "__main__":
    main()
