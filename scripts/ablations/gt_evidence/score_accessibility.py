#!/usr/bin/env python3
"""Test 2 of the evidence post-mortem: was the pipeline *allowed* to find it?

    python -m scripts.ablations.gt_evidence.score_accessibility \
        --data-dir data/veritas_2026_q1_with_fact_checks \
        --run-dir out/veritas-2026_q1-7class-20260806-eom_v4_hybrid-fixes

Recall against the full gold set is biased low. Human fact-checkers may cite
anything, including a statement they solicited that morning; the pipeline may only
use sources provably published before the claim date. This labels every gold
finding for whether pre-cutoff public material could have carried it, then
recomputes recall over the subset that could.

Writes <data-dir>/gt_evidence_accessibility.json — a property of the dataset, not
of any run, so every run scored against that data reuses the same labels.
Resumable and cached per claim id; --force relabels everything.

With --run-dir, joins the labels onto that run's evidence_comparison.json (produced
by compare_evidence.py) and prints corrected recall alongside the raw figure.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from tqdm import tqdm

from mafc.common.logger import logger
from mafc.common.modeling import make_model
from mafc.eval.veritas.gt_evidence.accessibility import (
    ORIGINS,
    REACHABLE_VALUES,
    AccessibilityScorer,
    ClaimAccessibility,
    load_accessibility,
    save_accessibility,
)
from mafc.eval.veritas.gt_evidence.comparison import ClaimComparison, load_comparisons
from mafc.eval.veritas.gt_evidence.models import GroundTruthEvidence, load_gt_evidence

_SAVE_EVERY = 25


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="Dataset dir with claims.json and gt_evidence.json.")
    p.add_argument("--gt-evidence", default=None, help="Default: <data-dir>/gt_evidence.json.")
    p.add_argument("--out", default=None, help="Default: <data-dir>/gt_evidence_accessibility.json.")
    p.add_argument(
        "--run-dir",
        default=None,
        help="Pipeline run dir with evidence_comparison.json, for the corrected-recall block.",
    )
    p.add_argument("--model", default="gemini_3_flash", help="Labelling model (default: gemini_3_flash).")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-response-length", type=int, default=20000)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--first-n", type=int, default=None, help="Label at most N pending claims.")
    p.add_argument("--force", action="store_true", help="Relabel everything, ignoring the cache.")
    return p.parse_args()


def _claims(data_dir: Path) -> dict[str, dict]:
    with open(data_dir / "claims.json") as f:
        return {str(c["id"]): c for c in json.load(f)["claims"]}


def _claim_date(claim: dict) -> str:
    """The date part of the dataset's timestamp, which is what the cutoff uses."""
    return str(claim.get("date") or "").split("T")[0]


def _pct(n: int, d: int) -> str:
    return f"{n / d:.1%}" if d else "n/a"


def build_report(
    labels: dict[str, ClaimAccessibility],
    gold: dict[str, GroundTruthEvidence],
    comparisons: dict[str, ClaimComparison] | None,
) -> str:
    """Render the accessibility breakdown, plus corrected recall when available."""
    usable = {
        cid: a for cid, a in labels.items() if cid in gold and gold[cid].items and a.aligns_with(gold[cid])
    }
    stale = [cid for cid in labels if cid in gold and not labels[cid].aligns_with(gold[cid])]
    if not usable:
        return "No usable accessibility labels.\n"

    flat = [(cid, i, item) for cid, a in usable.items() for i, item in enumerate(a.items)]
    total = len(flat)
    reach_counts = {v: sum(1 for _, _, it in flat if it.reachable == v) for v in REACHABLE_VALUES}
    n_reach = reach_counts["reachable"]
    n_unreach = reach_counts["unreachable"]
    n_unclear = reach_counts["unclear"]

    lines = [
        "Gold evidence accessibility",
        "=" * 72,
        f"claims labeled: {len(usable)}   gold findings: {total}",
        "",
        "REACHABLE — establishable from public material pre-dating the claim",
    ]
    for value in REACHABLE_VALUES:
        lines.append(f"  {value:<14}{reach_counts[value]:>6}/{total} = {_pct(reach_counts[value], total)}")
    lines += [
        "",
        f"  Inaccessible by design: {_pct(n_unreach, total)} of gold findings, "
        f"{_pct(n_unreach + n_unclear, total)} if every unclear case is also out of reach.",
        f"  Recall can therefore not exceed {_pct(n_reach + n_unclear, total)}, "
        f"and a fair reading puts the ceiling at {_pct(n_reach, total)}.",
    ]

    lines += [
        "",
        "ORIGIN x REACHABLE — how the fact-checker got it, against whether it was reachable",
        f"  {'origin':<24}{'n':>7}{'reachable':>12}{'unreachable':>14}{'unclear':>10}",
    ]
    for origin in ORIGINS:
        subset = [it for _, _, it in flat if it.origin == origin]
        if not subset:
            continue
        cells = "".join(
            f"{sum(1 for it in subset if it.reachable == v) / len(subset):>{w}.1%}"
            for v, w in (("reachable", 12), ("unreachable", 14), ("unclear", 10))
        )
        lines.append(f"  {origin:<24}{len(subset):>7}{cells}")
    lines += [
        "",
        "  The off-diagonals are the point: reverse-image-search records are",
        "  fact-checker-generated but usually reachable, since the original media they",
        "  locate predates the claim. Post-claim articles restating long-settled facts",
        "  are reachable too. Counting either as blocked would overstate the correction.",
    ]

    by_aspect: dict[str, list[str]] = defaultdict(list)
    for cid, i, item in flat:
        by_aspect[gold[cid].items[i].aspect].append(item.reachable)
    lines += ["", "REACHABLE by aspect", f"  {'aspect':<22}{'n':>7}{'reachable':>12}{'unreachable':>14}"]
    for aspect, values in sorted(by_aspect.items(), key=lambda kv: -len(kv[1])):
        lines.append(
            f"  {aspect:<22}{len(values):>7}"
            f"{values.count('reachable') / len(values):>12.1%}"
            f"{values.count('unreachable') / len(values):>14.1%}"
        )

    fully_blocked = [
        cid for cid, a in usable.items() if a.items and all(i.reachable != "reachable" for i in a.items)
    ]
    if fully_blocked:
        lines.append(
            f"\n  {len(fully_blocked)} claim(s) have no reachable gold finding at all — nothing a "
            f"cutoff-respecting\n  run could have retrieved. Their recall is undefined rather than zero."
        )

    if comparisons:
        joined = [
            (item.reachable, found)
            for cid, a in usable.items()
            if cid in comparisons and len(comparisons[cid].gold_found) == len(a.items)
            for item, found in zip(a.items, comparisons[cid].gold_found)
        ]
        lines += ["", "CORRECTED RECALL", "-" * 72]
        if not joined:
            lines.append("  No claim's comparison lines up with its labels; nothing to correct.")
        else:
            n_all = len(joined)
            hit_all = sum(1 for _, f in joined if f)
            lines.append(f"  {'subset':<26}{'found':>8}{'of':>8}{'recall':>10}")
            lines.append(f"  {'all gold findings':<26}{hit_all:>8}{n_all:>8}{_pct(hit_all, n_all):>10}")
            for value, note in (
                ("reachable", "  <- the fair number"),
                ("unreachable", "  <- matcher control, see below"),
                ("unclear", ""),
            ):
                subset = [f for r, f in joined if r == value]
                if not subset:
                    continue
                lines.append(
                    f"  {value:<26}{sum(subset):>8}{len(subset):>8}{_pct(sum(subset), len(subset)):>10}{note}"
                )
            blocked = [f for r, f in joined if r == "unreachable"]
            if blocked:
                rate = sum(blocked) / len(blocked)
                lines += [
                    f"\n  MATCHER FALSE-POSITIVE FLOOR: {rate:.1%}",
                    "  The unreachable row is a control, not just a check on the labels. Those",
                    "  findings were not on the public web before the cutoff, so the pipeline",
                    "  almost never has them, and a 'found' verdict there is usually the matcher",
                    "  crediting a topically adjacent item. Read the rate as a lower bound on",
                    "  compare_evidence.py's false-positive rate, and subtract that optimism from",
                    "  every recall figure above.",
                    "",
                    "  It can also mean the labels are too strict. Hand-check a sample of the",
                    "  overlap before deciding which; the two look identical in aggregate.",
                ]
            lines.append(
                "\n  Report the reachable-only figure as retrieval recall, with the raw figure"
                "\n  alongside it. The gap is the share of the deficit that was never retrieval's"
                "\n  to close."
            )

    if stale:
        lines.append(
            f"\nnote: {len(stale)} claim(s) dropped — their label count no longer matches "
            f"gt_evidence.json.\n  Re-run with --force after re-extracting gold evidence."
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    out_path = Path(args.out) if args.out else data_dir / "gt_evidence_accessibility.json"

    gt_path = Path(args.gt_evidence) if args.gt_evidence else data_dir / "gt_evidence.json"
    gold = load_gt_evidence(gt_path)
    if not gold:
        raise SystemExit(f"No gold evidence at {gt_path}. Run extract_gt_evidence.py first.")

    claims = _claims(data_dir)
    labels = {} if args.force else load_accessibility(out_path)

    # Claims whose cached labels no longer line up with gold are relabeled rather than
    # dropped: a re-extraction changing the finding count invalidates the positional
    # join, and silently keeping the old list would mislabel every finding after the
    # first insertion.
    todo = [
        cid
        for cid in sorted(gold)
        if gold[cid].items
        and cid in claims
        and claims[cid].get("article_content")
        and not (cid in labels and labels[cid].aligns_with(gold[cid]))
    ]
    if args.first_n:
        todo = todo[: args.first_n]

    no_article = [cid for cid in gold if gold[cid].items and not claims.get(cid, {}).get("article_content")]
    if no_article:
        logger.warning(
            f"[access] {len(no_article)} claim(s) have gold findings but no article_content — "
            "skipped, since provenance is only recoverable from the article prose."
        )
    logger.info(f"[access] {len(todo)} claims to label ({len(labels)} cached)")

    if todo:
        model = make_model(
            args.model, temperature=args.temperature, max_response_length=args.max_response_length
        )
        scorer = AccessibilityScorer(model)
        lock = threading.Lock()
        done = 0

        def work(cid: str) -> tuple[str, ClaimAccessibility | None]:
            claim = claims[cid]
            return cid, scorer.score(
                claim_id=cid,
                claim_text=claim.get("text", ""),
                claim_date=_claim_date(claim),
                article_content=claim.get("article_content", ""),
                gt=gold[cid],
            )

        pbar = tqdm(total=len(todo), desc="accessibility", unit="claim", dynamic_ncols=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(work, cid) for cid in todo]
            for future in as_completed(futures):
                try:
                    cid, result = future.result()
                except Exception as e:
                    logger.warning(f"[access] {type(e).__name__}: {e}")
                    result = None
                with lock:
                    if result is not None:
                        labels[result.claim_id] = result
                    done += 1
                    snapshot = dict(labels) if done % _SAVE_EVERY == 0 else None
                if snapshot is not None:
                    save_accessibility(snapshot, out_path)
                pbar.update(1)
        pbar.close()
        save_accessibility(labels, out_path)

    comparisons: dict[str, ClaimComparison] | None = None
    report_path = data_dir / "gt_evidence_accessibility_report.txt"
    if args.run_dir:
        run_dir = Path(args.run_dir)
        comparison_path = run_dir / "evidence_comparison.json"
        comparisons = load_comparisons(comparison_path)
        if not comparisons:
            logger.warning(
                f"[access] no usable comparisons at {comparison_path} — run compare_evidence.py "
                "first for the corrected-recall block."
            )
        report_path = run_dir / "evidence_accessibility_report.txt"

    report = build_report(labels, gold, comparisons or None)
    report_path.write_text(report, encoding="utf-8")
    print("\n" + report)
    logger.info(f"[access] {len(labels)} claims labeled -> {out_path}")


if __name__ == "__main__":
    main()
