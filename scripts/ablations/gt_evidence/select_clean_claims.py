#!/usr/bin/env python3
"""Test 3 of the evidence post-mortem: which claims did retrieval actually serve?

    python -m scripts.ablations.gt_evidence.select_clean_claims \
        --data-dir data/veritas_2026_q1_with_fact_checks \
        --run-dir out/veritas-2026_q1-7class-20260806-eom_v4_hybrid-fixes

Retrieval failure dominates pipeline error, so a comparison over the full split
mostly measures which arm fetched more pages. This selects the claims where the
retrieval channel was close to clean — few unfetchable pages, most of the reachable
gold evidence actually found, little gold that the cutoff put out of bounds — and
writes their ids for use as ``benchmark.sample_ids``.

Pass ``--run-dir`` once per arm of the comparison. With several, a claim is kept
only if retrieval was clean in *all* of them (``--require any`` to relax), which
keeps the subset symmetric between the arms being compared.

Nothing is computed from scratch here: it joins evidence_comparison.json (from
compare_evidence.py) to gt_evidence_accessibility.json (from
score_accessibility.py). Run both first. No model is called and nothing costs money.

Outputs, into the first run dir unless --out says otherwise:
    clean_retrieval_ids.json       the subset, a bare JSON array of claim ids
    clean_retrieval_health.json    per-claim numbers and the thresholds used
    clean_retrieval_report.txt     the report printed to stdout
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from mafc.common.logger import logger
from mafc.eval.veritas.gt_evidence.accessibility import load_accessibility
from mafc.eval.veritas.gt_evidence.clean_subset import (
    CRITERIA_ORDER,
    ClaimHealth,
    Criteria,
    Selection,
    claim_errors,
    health_for_run,
    paired_delta,
    save_selection,
    select_clean_claims,
    sensitivity_grid,
    summarize,
)
from mafc.eval.veritas.gt_evidence.comparison import load_comparisons
from mafc.eval.veritas.metrics import compute_veritas_metrics
from scripts.report_metrics import infer_label_scheme, load_results

_CRITERION_LABELS = {
    "labels_aligned": "no usable accessibility labels",
    "has_reachable_gold": "no reachable gold finding",
    "min_pipeline_items": "too little evidence to judge retrieval",
    "max_unreachable_share": "too much gold out of reach",
    "max_failed_items": "too many unfetchable pages (count)",
    "max_failed_share": "too many unfetchable pages (share)",
    "min_recall_reachable": "reachable recall too low",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="Dataset dir with gt_evidence_accessibility.json.")
    p.add_argument(
        "--run-dir",
        action="append",
        required=True,
        help="Run dir with evidence_comparison.json. Repeat once per arm of the comparison.",
    )
    p.add_argument(
        "--score-run",
        action="append",
        default=[],
        help="Run dir to score on the subset without selecting on it. This is how an arm "
        "with no evidence_comparison.json joins the comparison — and, since the subset "
        "was not chosen using its retrieval outcomes, the honest way to enter a new arm.",
    )
    p.add_argument(
        "--baseline",
        default=None,
        help="Run the paired ΔMSE block compares every other arm against. Name or path; "
        "default is the first --run-dir.",
    )
    p.add_argument(
        "--accessibility", default=None, help="Default: <data-dir>/gt_evidence_accessibility.json."
    )
    p.add_argument("--out-dir", default=None, help="Where to write the subset. Default: the first run dir.")
    p.add_argument(
        "--max-failed-share",
        type=float,
        default=Criteria.max_failed_share,
        help="Max share of the judge's evidence that may be unfetchable pages.",
    )
    p.add_argument(
        "--min-recall-reachable",
        type=float,
        default=Criteria.min_recall_reachable,
        help="Min share of reachable gold findings the pipeline had to find.",
    )
    p.add_argument(
        "--max-unreachable-share",
        type=float,
        default=Criteria.max_unreachable_share,
        help="Max share of gold findings the claim-date cutoff put out of reach.",
    )
    p.add_argument(
        "--max-failed-items",
        type=int,
        default=Criteria.max_failed_items,
        help="Max number of unfetchable pages, as a count rather than a share. Off by default.",
    )
    p.add_argument(
        "--min-pipeline-items",
        type=int,
        default=Criteria.min_pipeline_items,
        help="Min evidence items, so 'no failures' cannot mean 'no retrieval'.",
    )
    p.add_argument(
        "--require",
        choices=("all", "any"),
        default="all",
        help="Keep a claim if retrieval was clean in all runs (default) or in any.",
    )
    p.add_argument("--label-scheme", type=int, default=None, choices=(3, 7))
    p.add_argument("--no-write", action="store_true", help="Print the report without writing anything.")
    return p.parse_args()


def _pct(n: int, d: int) -> str:
    return f"{n / d:.1%}" if d else "n/a"


def _num(value: float | None, spec: str = ".3f") -> str:
    return format(value, spec) if value is not None else "n/a"


def _short(run: str, width: int = 30) -> str:
    """Run names share a long prefix, so keep the tail — that is where the arm is named."""
    return run if len(run) <= width else "…" + run[-(width - 1) :]


def _outcome_block(
    selection: Selection,
    scored: dict[str, tuple[Path, list[dict], int]],
) -> list[str]:
    """Score each run on the subset and on the claims it excludes.

    MSE leads, and the flip decomposition sits next to it, because the two answer
    different questions: MSE is mostly a count of direction flips, and
    ``MSE x-flips`` is how well calibrated the run is on the claims whose direction
    it already had. A subset that only moves the first has changed how often the
    system is pointed the wrong way, not how it reasons.

    Both halves are reported because the subset number alone says nothing: the
    interesting quantity is how far the arms' gap moves when the retrieval channel
    is held clean, and that needs the excluded half as its reference.
    """
    lines = [
        "",
        "OUTCOME — each run on the subset, against the claims it excludes",
        f"  {'run':<32}{'group':<10}{'n':>5}{'MSE':>9}{'x-flips':>9}{'flips':>8}{'acc':>8}",
    ]
    kept = set(selection.claim_ids)
    considered = set(selection.considered)
    for run, (_run_dir, results, scheme) in scored.items():
        groups = {
            "subset": [r for r in results if r.get("claim_id") in kept],
            "excluded": [r for r in results if r.get("claim_id") in considered - kept],
            "all": results,
        }
        for group, rows in groups.items():
            metrics = compute_veritas_metrics(rows, label_scheme=scheme) if rows else {}
            if not metrics:
                lines.append(f"  {_short(run):<32}{group:<10}{len(rows):>5}")
                continue
            lines.append(
                f"  {_short(run):<32}{group:<10}{metrics.get('n', len(rows)):>5}"
                f"{_num(metrics.get('mse'), '.4f'):>9}"
                f"{_num(metrics.get('mse_excl_flips'), '.4f'):>9}"
                f"{_num(metrics.get('flip_rate'), '.1%'):>8}"
                f"{_num(metrics.get('accuracy')):>8}"
            )
    lines += [
        "",
        "  Read the subset row as 'what this arm does once retrieval is not the",
        "  binding constraint', never as an improved headline. The subset was chosen",
        "  using these runs' own retrieval outcomes, so it is not a random sample of",
        "  the split and its absolute numbers are optimistic by construction. What it",
        "  supports is the comparison between arms scored on the same claim set.",
    ]
    return lines


def _paired_block(
    selection: Selection,
    scored: dict[str, tuple[Path, list[dict], int]],
    baseline: str,
) -> list[str]:
    """Paired ΔMSE against the baseline arm, on the subset and on what it excludes.

    This is the block the subset exists for. Three groups per arm, and the pair of
    them is the finding rather than either alone:

    ``subset``          — retrieval was clean, so a difference here is a difference
                          in what the arm did with evidence it actually had.
    ``subset x-flips``  — the same claims minus any either arm flipped, which is
                          the calibration-only view. MSE is flip-dominated, so an
                          effect that survives here is a different claim entirely
                          from one that does not.
    ``excluded``        — the dirty half. An arm that only wins here is winning at
                          coping with broken retrieval, which is a real result but
                          not the one a strategy ablation is usually claiming.
    """
    errors = {
        run: claim_errors(results, label_scheme=scheme) for run, (_d, results, scheme) in scored.items()
    }
    kept = set(selection.claim_ids)
    excluded = set(selection.considered) - kept
    lines = [
        "",
        f"PAIRED ΔMSE — each arm against {_short(baseline)}, same claims (negative favours the arm)",
        f"  {'arm':<26}{'group':<16}{'n':>5}{'MSE':>9}{'base':>9}{'Δ':>9}"
        f"{'CI95':>21}{'better/worse':>14}{'p':>8}",
    ]
    base_errors = errors[baseline]
    for run, run_errors in errors.items():
        if run == baseline:
            continue
        for group, ids in (("subset", kept), ("subset x-flips", kept), ("excluded", excluded)):
            claim_ids = sorted(cid for cid in ids if cid in run_errors and cid in base_errors)
            if group.endswith("x-flips"):
                claim_ids = [
                    cid for cid in claim_ids if not run_errors[cid].flipped and not base_errors[cid].flipped
                ]
            if not claim_ids:
                lines.append(f"  {_short(run, 24):<26}{group:<16}{0:>5}")
                continue
            delta = paired_delta(
                [run_errors[cid].squared_error for cid in claim_ids],
                [base_errors[cid].squared_error for cid in claim_ids],
            )
            lines.append(
                f"  {_short(run, 24):<26}{group:<16}{delta.n:>5}"
                f"{delta.mse_a:>9.4f}{delta.mse_b:>9.4f}{delta.delta:>+9.4f}"
                f"{f'[{delta.ci_low:+.4f},{delta.ci_high:+.4f}]':>21}"
                f"{f'{delta.better}/{delta.worse}':>14}{delta.p_value:>8.3f}"
            )
        subset_ids = sorted(cid for cid in kept if cid in run_errors and cid in base_errors)
        if subset_ids:
            resolvable = paired_delta(
                [run_errors[cid].squared_error for cid in subset_ids],
                [base_errors[cid].squared_error for cid in subset_ids],
            ).resolvable
            lines.append(f"  {'':<26}{'':<16}smallest ΔMSE this subset could resolve: ±{resolvable:.4f}")
    lines += [
        "",
        "  A null on the subset is only evidence of no effect if the subset could",
        "  have resolved one — compare the CI half-width against the effect size you",
        "  are looking for before concluding anything from a wide interval. Squared",
        "  error is heavily right-skewed, so the interval is a percentile bootstrap",
        "  and the test is an exact sign test over the claims whose error changed.",
        "  The two answer different questions and may disagree: an arm can be worse on",
        "  most claims (sign test) while the mean gap stays inside its CI, because a",
        "  few flips the other way carry more squared error than many small wins.",
    ]
    return lines


def _load_scored(
    run_dirs: dict[str, Path], label_scheme: int | None
) -> dict[str, tuple[Path, list[dict], int]]:
    """``{run: (dir, results, label_scheme)}`` for every run that has results."""
    scored: dict[str, tuple[Path, list[dict], int]] = {}
    for run, run_dir in run_dirs.items():
        results = load_results(run_dir)
        if not results:
            logger.warning(f"[clean] {run}: no results.jsonl, not scored")
            continue
        scored[run] = (run_dir, results, label_scheme or infer_label_scheme(run_dir, results))
    return scored


def build_report(
    selection: Selection,
    run_dirs: dict[str, Path],
    label_scheme: int | None = None,
    baseline: str | None = None,
) -> str:
    criteria = selection.criteria
    runs = sorted(selection.per_run)
    considered = selection.considered
    lines = [
        "Clean-retrieval claim subset",
        "=" * 72,
        f"  failed_share <= {criteria.max_failed_share:.2f}   "
        f"recall_reachable >= {criteria.min_recall_reachable:.2f}   "
        f"unreachable_share <= {criteria.max_unreachable_share:.2f}   "
        f"evidence items >= {criteria.min_pipeline_items}",
        f"  runs ({selection.require} must be clean): {', '.join(runs)}",
        f"  claims scored in every run: {len(considered)}",
        "",
        f"SUBSET: {len(selection.claim_ids)}/{len(considered)} = "
        f"{_pct(len(selection.claim_ids), len(considered))} of the paired pool",
    ]

    per_run_pass = {run: selection.passing(run) for run in runs}
    for run in runs:
        lines.append(f"  {'clean in ' + _short(run):<53}{len(per_run_pass[run]):>5}")
    if len(runs) > 1:
        union = set.union(*per_run_pass.values())
        inter = set.intersection(*per_run_pass.values())
        lines += [
            f"  {'clean in all runs':<53}{len(inter):>5}",
            f"  {'clean in any run':<53}{len(union):>5}",
            f"\n  Agreement between runs: Jaccard {len(inter) / len(union):.2f} over the clean sets."
            "\n  Retrieval health is partly a property of the claim and partly of the run;"
            "\n  the intersection is what keeps the subset from being chosen on one arm's luck.",
        ]

    lines += [
        "",
        "DROPPED BY CRITERION — claims failing each test (a claim can fail several)",
        f"  {'criterion':<38}" + "".join(f"{_short(run, 19):>20}" for run in runs),
    ]
    for name in CRITERIA_ORDER:
        cells = "".join(f"{selection.drops[run][name]:>20}" for run in runs)
        lines.append(f"  {_CRITERION_LABELS[name]:<38}{cells}")

    lines += [
        "",
        "RETRIEVAL HEALTH — subset vs the claims it excludes",
        f"  {'run':<32}{'group':<10}{'n':>5}{'failed':>9}{'recall_r':>10}{'unreach':>9}",
    ]
    kept = set(selection.claim_ids)
    for run in runs:
        health = selection.per_run[run]
        for group, ids in (("subset", kept), ("excluded", set(considered) - kept)):
            stats = summarize([health[cid] for cid in considered if cid in ids])
            lines.append(
                f"  {_short(run):<32}{group:<10}{int(stats['n'] or 0):>5}"
                f"{_num(stats['failed_share'], '.1%'):>9}"
                f"{_num(stats['recall_reachable'], '.1%'):>10}"
                f"{_num(stats['unreachable_share'], '.1%'):>9}"
            )

    scored = _load_scored(run_dirs, label_scheme)
    base = baseline if baseline in scored else (next(iter(scored)) if scored else None)
    if scored:
        lines += _outcome_block(selection, scored)
    if len(scored) > 1:
        lines += _paired_block(selection, scored, base)

    lines += _sensitivity_block(selection, scored, base if len(scored) > 1 else None)
    return "\n".join(lines) + "\n"


def _sensitivity_block(
    selection: Selection,
    scored: dict[str, tuple[Path, list[dict], int]],
    baseline: str | None,
) -> list[str]:
    """Subset size across the threshold grid, with the ΔMSE each size can resolve.

    Size alone is the wrong thing to optimize. Cleaning retrieval works by removing
    direction flips, and flips are where MSE's variance lives, so a cleaner subset
    buys a smaller error scale and pays for it in resolution. Both numbers therefore
    appear in the same cell: ``n`` and ``±`` the smallest ΔMSE that many claims could
    distinguish between the baseline and the first arm compared against it.
    """
    recalls = (0.0, 0.4, 0.6, 0.75)
    lines = [
        "",
        "SENSITIVITY — subset size, and the ΔMSE that size can resolve",
        f"  {'failed_share <=':<18}" + "".join(f"{f'recall >= {r:.2f}':>18}" for r in recalls),
    ]
    errors = {
        run: claim_errors(results, label_scheme=scheme) for run, (_d, results, scheme) in scored.items()
    }
    arm = next((run for run in errors if run != baseline), None) if baseline else None

    grid = sensitivity_grid(selection.per_run, selection.criteria, selection.require, recalls=recalls)
    sizes = {(failed, recall): n for failed, recall, n in grid}
    for failed in sorted({f for f, _, _ in grid}):
        label = "any" if failed >= 1.0 else f"{failed:.2f}"
        cells = []
        for recall in recalls:
            n = sizes[(failed, recall)]
            if arm is None:
                cells.append(f"{n:>18}")
                continue
            variant = Criteria(
                max_failed_share=failed,
                min_recall_reachable=recall,
                max_unreachable_share=selection.criteria.max_unreachable_share,
                min_pipeline_items=selection.criteria.min_pipeline_items,
            )
            ids = [
                cid
                for cid in select_clean_claims(selection.per_run, variant, selection.require).claim_ids
                if cid in errors[arm] and cid in errors[baseline]
            ]
            delta = paired_delta(
                [errors[arm][cid].squared_error for cid in ids],
                [errors[baseline][cid].squared_error for cid in ids],
                n_bootstrap=2000,
            )
            cells.append(f"{f'{n} ±{delta.resolvable:.3f}':>18}")
        lines.append(f"  {label:<18}" + "".join(cells))

    lines += [
        "",
        "  Cleanliness against power, with no principled place to put the line, and the",
        "  trade is sharper for MSE than for accuracy: the flips a clean subset removes",
        "  are most of MSE's variance, so a tighter subset can resolve *less* than the",
        "  full split. Loosen failed_share first — reachable recall is the signal that",
        "  tracks error, unfetchable pages much less so — and take the loosest",
        "  thresholds whose retrieval-health block still shows a clear separation.",
    ]
    if arm is not None:
        lines.append(f"  Resolution is quoted for {_short(arm)} vs {_short(baseline or '')}.")
    return lines


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    access_path = (
        Path(args.accessibility) if args.accessibility else data_dir / "gt_evidence_accessibility.json"
    )
    labels = load_accessibility(access_path)
    if not labels:
        raise SystemExit(f"No accessibility labels at {access_path}. Run score_accessibility.py first.")

    run_dirs = {Path(d).name: Path(d) for d in args.run_dir}
    per_run: dict[str, dict[str, ClaimHealth]] = {}
    for run, run_dir in run_dirs.items():
        comparisons = load_comparisons(run_dir / "evidence_comparison.json")
        if not comparisons:
            raise SystemExit(
                f"No usable comparison at {run_dir / 'evidence_comparison.json'}. "
                "Run compare_evidence.py on that run first."
            )
        per_run[run] = health_for_run(comparisons, labels)
        logger.info(f"[clean] {run}: {len(per_run[run])} claims scored")

    criteria = Criteria(
        max_failed_share=args.max_failed_share,
        min_recall_reachable=args.min_recall_reachable,
        max_unreachable_share=args.max_unreachable_share,
        min_pipeline_items=args.min_pipeline_items,
        max_failed_items=args.max_failed_items,
    )
    selection = select_clean_claims(per_run, criteria, require=args.require)
    all_dirs = {**run_dirs, **{Path(d).name: Path(d) for d in args.score_run}}
    report = build_report(
        selection,
        all_dirs,
        label_scheme=args.label_scheme,
        baseline=Path(args.baseline).name if args.baseline else None,
    )
    print("\n" + report)

    if args.no_write:
        return
    out_dir = Path(args.out_dir) if args.out_dir else next(iter(run_dirs.values()))
    ids_path = out_dir / "clean_retrieval_ids.json"
    save_selection(selection, ids_path, out_dir / "clean_retrieval_health.json")
    (out_dir / "clean_retrieval_report.txt").write_text(report, encoding="utf-8")
    logger.info(f"[clean] {len(selection.claim_ids)} claim ids -> {ids_path}")
    print(json.dumps({"n": len(selection.claim_ids), "ids_path": str(ids_path)}))


if __name__ == "__main__":
    main()
