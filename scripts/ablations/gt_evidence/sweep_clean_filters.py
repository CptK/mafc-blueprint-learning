#!/usr/bin/env python3
"""Sweep retrieval-health filters for an arm pair, and price the search that found them.

    python -m scripts.ablations.gt_evidence.sweep_clean_filters \
        --data-dir data/veritas_2026_q1_with_fact_checks \
        --run-dir out/<selection-run-a> --run-dir out/<selection-run-b> \
        --arm out/<arm> --baseline out/<baseline>

Searching a grid of filters for the subset where an arm wins is not a test of the
arm — with enough cells something always wins, and the winner's nominal p-value is
meaningless. This script does the search anyway, because *where* an arm wins is a
real question, and pairs it with the only thing that makes the answer readable: a
paired sign-flip permutation over the same grid, which asks how large the best cell
gets when the two arms are known to be equivalent.

Read the two numbers together:

    observed best      the most favourable ΔMSE in the grid, and where it sits
    p_selective        how often a null of the same shape produces a best cell at
                       least that favourable, over the identical grid

``p_selective`` is the honest p-value for "we searched and found this". A cell with
a nominal p of 0.01 and a p_selective of 0.40 is what a null looks like after 3000
attempts. Cells are deduplicated by the claim set they select, so the correction is
priced on the number of *distinct* subsets rather than the number of configs.

Nothing here is a substitute for the pre-registered comparison: use the sweep to
form a hypothesis about which claims an arm helps on, then state that filter in
advance and test it on data the sweep never saw.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

import numpy as np

from mafc.common.logger import logger
from mafc.eval.veritas.gt_evidence.accessibility import load_accessibility
from mafc.eval.veritas.gt_evidence.clean_subset import (
    ClaimHealth,
    Criteria,
    claim_errors,
    health_for_run,
    paired_delta,
    select_clean_claims,
)
from mafc.eval.veritas.gt_evidence.comparison import load_comparisons
from scripts.report_metrics import infer_label_scheme, load_results

FAILED_SHARES = (0.0, 0.1, 0.2, 0.35, 0.5, 1.0)
FAILED_ITEMS = (0, 1, 2, 3, 5, None)
RECALLS = (0.0, 0.2, 0.4, 0.5, 0.6, 0.75, 0.9)
UNREACHABLE = (0.0, 0.1, 0.25, 0.5, 1.0)
PIPELINE_ITEMS = (1, 3, 5)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--run-dir", action="append", required=True, help="Runs the filters are computed on.")
    p.add_argument("--arm", required=True, help="The run whose advantage is being looked for.")
    p.add_argument("--baseline", required=True, help="The run it is compared against.")
    p.add_argument("--accessibility", default=None)
    p.add_argument("--require", choices=("all", "any"), default="all")
    p.add_argument("--min-n", type=int, default=100, help="Ignore cells smaller than this (default 100).")
    p.add_argument("--permutations", type=int, default=2000)
    p.add_argument("--top", type=int, default=15, help="How many cells to print (default 15).")
    p.add_argument(
        "--holdout-repeats",
        type=int,
        default=200,
        help="Discovery/validation splits to run (default 200; 0 disables). Each picks the "
        "best filter on one random half and scores it on the other.",
    )
    p.add_argument("--label-scheme", type=int, default=None, choices=(3, 7))
    p.add_argument("--out", default=None, help="Write the full sweep as JSON here.")
    p.add_argument(
        "--write-best",
        default=None,
        help="Write the winning cell's claim ids to this path, as a bare JSON array ready "
        "for benchmark.sample_ids. The filter that produced it is logged beside it.",
    )
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


@dataclass(frozen=True)
class Cell:
    """One filter configuration and the claim set it selects."""

    criteria: Criteria
    ids: tuple[str, ...]

    def label(self) -> str:
        c = self.criteria
        items = "any" if c.max_failed_items is None else str(c.max_failed_items)
        return (
            f"fail<={c.max_failed_share:g}/{items:>3} recall>={c.min_recall_reachable:g} "
            f"unreach<={c.max_unreachable_share:g} items>={c.min_pipeline_items}"
        )


def build_cells(per_run: dict[str, dict[str, ClaimHealth]], require: str, min_n: int) -> list[Cell]:
    """Every grid configuration, deduplicated by the claim set it selects.

    Deduplication is what keeps the multiplicity correction honest: many configs
    differ only in a threshold that binds on nothing, and counting them separately
    would inflate the grid without adding a single new way to win.
    """
    seen: dict[tuple[str, ...], Cell] = {}
    for failed_share in FAILED_SHARES:
        for failed_items in FAILED_ITEMS:
            for recall in RECALLS:
                for unreachable in UNREACHABLE:
                    for min_items in PIPELINE_ITEMS:
                        criteria = Criteria(
                            max_failed_share=failed_share,
                            max_failed_items=failed_items,
                            min_recall_reachable=recall,
                            max_unreachable_share=unreachable,
                            min_pipeline_items=min_items,
                        )
                        ids = tuple(select_clean_claims(per_run, criteria, require).claim_ids)
                        if len(ids) < min_n or ids in seen:
                            continue
                        seen[ids] = Cell(criteria=criteria, ids=ids)
    return list(seen.values())


@dataclass
class SweepResult:
    """Per-cell effects, and the null distributions the search has to beat."""

    observed: np.ndarray
    sizes: np.ndarray
    null_best: np.ndarray
    """Per permutation, the most favourable cell in the whole grid."""

    null_share: np.ndarray
    """Per permutation, the share of cells favouring the arm.

    This is the companion the best-cell null cannot replace. A real effect spread
    across claims makes almost every filter favour the arm slightly; a lucky cell
    leaves the other cells scattered around zero. The two nulls therefore separate
    "this arm is better, and no filter is needed to see it" from "one subset out of
    a thousand looked good".
    """


def sweep(
    cells: list[Cell],
    diffs: dict[str, float],
    permutations: int,
    seed: int,
) -> SweepResult:
    """Score every cell, and build the null distributions by paired sign flip.

    The null is a paired sign flip: under "the two arms are equivalent", the sign of
    each claim's error difference is arbitrary, so flipping signs at random and
    re-running the *whole grid* reproduces exactly the search that produced the
    observed winner. Both the best cell and the share of favourable cells are
    recorded per permutation, which is what the observed values have to beat.
    """
    claim_ids = sorted(diffs)
    index = {cid: i for i, cid in enumerate(claim_ids)}
    d = np.array([diffs[cid] for cid in claim_ids])

    weights = np.zeros((len(cells), len(claim_ids)))
    for row, cell in enumerate(cells):
        idx = [index[cid] for cid in cell.ids if cid in index]
        if idx:
            weights[row, idx] = 1.0 / len(idx)
    sizes = np.array([sum(1 for cid in cell.ids if cid in index) for cell in cells])

    observed = weights @ d
    rng = np.random.default_rng(seed)
    null_best = np.empty(permutations)
    null_share = np.empty(permutations)
    for i in range(permutations):
        signs = rng.choice([-1.0, 1.0], size=len(d))
        permuted = weights @ (d * signs)
        null_best[i] = permuted.min()
        null_share[i] = float((permuted < 0).mean())
    return SweepResult(observed=observed, sizes=sizes, null_best=null_best, null_share=null_share)


def holdout(
    cells: list[Cell],
    diffs: dict[str, float],
    repeats: int,
    min_n: int,
    seed: int,
) -> list[tuple[float, float, int]]:
    """Pick the best filter on a random half, score it on the other. Repeatedly.

    This is the only reading of a swept filter that is not circular. The discovery
    half is where the winner is chosen and is therefore biased upward by exactly the
    amount the search adds; the validation half never took part in choosing it, so
    its ΔMSE is what the filter is actually worth. The gap between the two columns
    is the size of the selection effect, measured rather than argued about.

    Returns ``(discovery ΔMSE, validation ΔMSE, validation n)`` per split.
    """
    claim_ids = sorted(diffs)
    index = {cid: i for i, cid in enumerate(claim_ids)}
    d = np.array([diffs[cid] for cid in claim_ids])
    masks = np.zeros((len(cells), len(claim_ids)))
    for row, cell in enumerate(cells):
        idx = [index[cid] for cid in cell.ids if cid in index]
        masks[row, idx] = 1.0

    rng = np.random.default_rng(seed)
    out: list[tuple[float, float, int]] = []
    for _ in range(repeats):
        half = rng.random(len(d)) < 0.5
        counts = masks @ half.astype(float)
        other = masks @ (~half).astype(float)
        eligible = (counts >= min_n / 2) & (other > 0)
        if not eligible.any():
            continue
        discovery = np.where(eligible, (masks @ (d * half)) / np.maximum(counts, 1), np.inf)
        best = int(np.argmin(discovery))
        validation = (masks[best] @ (d * ~half)) / other[best]
        out.append((float(discovery[best]), float(validation), int(other[best])))
    return out


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    access = Path(args.accessibility) if args.accessibility else data_dir / "gt_evidence_accessibility.json"
    labels = load_accessibility(access)
    if not labels:
        raise SystemExit(f"No accessibility labels at {access}. Run score_accessibility.py first.")

    per_run: dict[str, dict[str, ClaimHealth]] = {}
    for run_dir in map(Path, args.run_dir):
        comparisons = load_comparisons(run_dir / "evidence_comparison.json")
        if not comparisons:
            raise SystemExit(f"No usable comparison at {run_dir}. Run compare_evidence.py first.")
        per_run[run_dir.name] = health_for_run(comparisons, labels)

    arm_dir, base_dir = Path(args.arm), Path(args.baseline)
    arm_rows, base_rows = load_results(arm_dir), load_results(base_dir)
    scheme = args.label_scheme or infer_label_scheme(arm_dir, arm_rows)
    arm_errors = claim_errors(arm_rows, label_scheme=scheme)
    base_errors = claim_errors(base_rows, label_scheme=scheme)
    diffs = {
        cid: arm_errors[cid].squared_error - base_errors[cid].squared_error
        for cid in set(arm_errors) & set(base_errors)
    }

    cells = build_cells(per_run, args.require, args.min_n)
    logger.info(f"[sweep] {len(cells)} distinct subsets with n >= {args.min_n}")
    if not cells:
        raise SystemExit(f"No filter cell keeps at least {args.min_n} claims.")
    result = sweep(cells, diffs, args.permutations, args.seed)
    observed, sizes, null_best, null_share = (
        result.observed,
        result.sizes,
        result.null_best,
        result.null_share,
    )

    order = np.argsort(observed)
    best = int(order[0])
    p_selective = float((null_best <= observed[best]).sum() + 1) / (args.permutations + 1)
    share = float((observed < 0).mean())
    p_consistency = float((null_share >= share).sum() + 1) / (args.permutations + 1)
    whole = paired_delta(
        [arm_errors[cid].squared_error for cid in sorted(diffs)],
        [base_errors[cid].squared_error for cid in sorted(diffs)],
    )

    print(f"\nFilter sweep: {arm_dir.name} vs {base_dir.name}")
    print("=" * 100)
    print(f"  distinct subsets searched: {len(cells)}   (n >= {args.min_n})   pool: {len(diffs)} claims")
    print(
        f"  whole pool: ΔMSE {whole.delta:+.4f}  CI[{whole.ci_low:+.4f},{whole.ci_high:+.4f}]  p={whole.p_value:.3f}"
    )
    print(f"\n  {'filter':<58}{'n':>5}{'ΔMSE':>10}{'CI95':>21}{'p':>8}")
    for row in order[: args.top]:
        ids = [cid for cid in cells[row].ids if cid in diffs]
        delta = paired_delta(
            [arm_errors[cid].squared_error for cid in ids],
            [base_errors[cid].squared_error for cid in ids],
        )
        print(
            f"  {cells[row].label():<58}{int(sizes[row]):>5}{observed[row]:>+10.4f}"
            f"{f'[{delta.ci_low:+.4f},{delta.ci_high:+.4f}]':>21}{delta.p_value:>8.3f}"
        )

    print("\n  SEARCH CORRECTION — sign-flip permutation over the same grid")
    print(f"    best observed ΔMSE           {observed[best]:+.4f}")
    print(f"    null best, median            {np.median(null_best):+.4f}")
    print(f"    null best, 5th percentile    {np.percentile(null_best, 5):+.4f}")
    print(f"    p_selective                  {p_selective:.3f}   ({args.permutations} permutations)")
    print(
        f"    {'winning subset a real find?':<29}"
        f"{'yes' if p_selective < 0.05 else 'no, search alone reaches it'}"
    )
    print(f"\n    cells favouring the arm      {share:.1%} of {len(cells)}")
    print(f"    null share, median           {np.median(null_share):.1%}")
    print(f"    p_consistency                {p_consistency:.3f}")
    print(
        f"    {'effect diffuse across filters?':<30}"
        f"{'yes, it shows up under almost any filter' if p_consistency < 0.05 else 'not detectably'}"
    )

    # The whole-pool comparison is the one nobody searched for, so it decides whether
    # there is an effect at all. The sweep only decides the narrower question of
    # whether some subset improves on it by more than the search itself would produce.
    verdict = {
        (True, True): (
            "Real on the whole pool, and the winning subset beats the search null.",
            "Lead with the whole-pool number; treat the subset as a hypothesis to confirm.",
        ),
        (True, False): (
            "Real on the whole pool, and no filter localizes it beyond search noise.",
            "Report the whole-pool number. Filtering adds nothing to the claim here.",
        ),
        (False, True): (
            "No whole-pool effect, but the best subset beats the search null.",
            "A hypothesis worth stating in advance and testing on held-out claims.",
        ),
        (False, False): (
            "No whole-pool effect, and the best subset is what search alone produces.",
            "No subset in this grid is evidence of an advantage.",
        ),
    }[(whole.p_value < 0.05 and whole.delta < 0, p_selective < 0.05)]
    print(f"\n    {verdict[0]}\n    {verdict[1]}")
    if args.holdout_repeats:
        splits = holdout(cells, diffs, args.holdout_repeats, args.min_n, args.seed)
        if splits:
            discovery = np.array([s for s, _, _ in splits])
            validation = np.array([v for _, v, _ in splits])
            print("\n  HONEST READING — best filter picked on half the claims, scored on the other")
            print(f"    splits                       {len(splits)}")
            print(f"    ΔMSE on discovery half       {np.median(discovery):+.4f}  (median)")
            print(f"    ΔMSE on validation half      {np.median(validation):+.4f}  (median)")
            print(f"    whole pool, no filter        {whole.delta:+.4f}")
            print(f"    validation splits favouring the arm  {(validation < 0).mean():.1%}")
            print(
                f"    selection effect             {np.median(discovery) - np.median(validation):+.4f}"
                "   (what the search added and the holdout removed)"
            )
            better = float((validation < whole.delta).mean())
            print(
                f"    validation beats no filter   {better:.1%} of splits"
                f"{'  — the filter earns its place' if better > 0.8 else '  — filtering does not help'}"
            )

    print(
        "\n  A cell found this way is a hypothesis, not a result. State its filter in\n"
        "  advance and test it on claims the sweep never saw before reporting it.\n"
    )

    if args.write_best:
        best_ids = [cid for cid in cells[best].ids if cid in diffs]
        best_path = Path(args.write_best)
        best_path.parent.mkdir(parents=True, exist_ok=True)
        best_path.write_text(json.dumps(best_ids, indent=1) + "\n", encoding="utf-8")
        meta = best_path.with_name(best_path.stem + "_filter.json")
        meta.write_text(
            json.dumps(
                {
                    "arm": arm_dir.name,
                    "baseline": base_dir.name,
                    "selected_by": "best ΔMSE over a swept filter grid",
                    "health_from": sorted(per_run),
                    "note": (
                        "Thresholds are evaluated on health_from, not on arm/baseline. The arm "
                        "only decided which cell won. One fixed id list, applied identically to "
                        "every run scored on it."
                    ),
                    "n_subsets_searched": len(cells),
                    "criteria": {
                        "max_failed_share": cells[best].criteria.max_failed_share,
                        "max_failed_items": cells[best].criteria.max_failed_items,
                        "min_recall_reachable": cells[best].criteria.min_recall_reachable,
                        "max_unreachable_share": cells[best].criteria.max_unreachable_share,
                        "min_pipeline_items": cells[best].criteria.min_pipeline_items,
                    },
                    "n": len(best_ids),
                    "delta_mse": float(observed[best]),
                    "p_selective": p_selective,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        logger.info(f"[sweep] best cell: {len(best_ids)} ids -> {best_path} (filter in {meta.name})")

    if args.out:
        payload = {
            "arm": arm_dir.name,
            "baseline": base_dir.name,
            "pool": len(diffs),
            "min_n": args.min_n,
            "permutations": args.permutations,
            "p_selective": p_selective,
            "whole_pool": {"delta": whole.delta, "ci": [whole.ci_low, whole.ci_high], "p": whole.p_value},
            "cells": [
                {
                    "criteria": {
                        "max_failed_share": cells[row].criteria.max_failed_share,
                        "max_failed_items": cells[row].criteria.max_failed_items,
                        "min_recall_reachable": cells[row].criteria.min_recall_reachable,
                        "max_unreachable_share": cells[row].criteria.max_unreachable_share,
                        "min_pipeline_items": cells[row].criteria.min_pipeline_items,
                    },
                    "n": int(sizes[row]),
                    "delta_mse": float(observed[row]),
                    "claim_ids": list(cells[row].ids),
                }
                for row in order
            ],
        }
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info(f"[sweep] full sweep -> {args.out}")


if __name__ == "__main__":
    main()
