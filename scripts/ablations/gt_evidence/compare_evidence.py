#!/usr/bin/env python3
"""Test 1 of the evidence post-mortem: did the pipeline retrieve the right things?

    python -m scripts.ablations.gt_evidence.compare_evidence \
        --data-dir data/veritas_2026_q1_with_fact_checks \
        --run-dir out/veritas-2026_q1-7class-20260806-eom_v4_hybrid-fixes

Scores each claim's pipeline evidence (read back from the judge prompt recorded in
its trace) against the gold findings from `gt_evidence.json`, in both directions:

    recall        fraction of gold findings present in the pipeline's evidence
    noise         fraction of pipeline items matching no gold finding
    contradiction fraction of pipeline items asserting something gold refutes
    url overlap   gold-cited URLs the pipeline also retrieved (no model involved)

Recall is broken out by aspect (text / media_authenticity / media_context), since
an evidence set can look healthy overall while systematically missing one
component of VeriTaS integrity.

With --pipeline-results, the report also crosses recall against the pipeline's own
per-claim squared error — turning "recall is X%" into evidence about whether the
misses are what actually cost accuracy.

Writes evidence_comparison.json (resumable, cached per claim) and a report.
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
from mafc.eval.veritas.gt_evidence.comparison import (
    ClaimComparison,
    EvidenceComparator,
    load_comparisons,
    load_pipeline_evidence,
    save_comparisons,
)
from mafc.eval.veritas.gt_evidence.models import load_gt_evidence

_SAVE_EVERY = 25


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="Dataset dir with claims.json and gt_evidence.json.")
    p.add_argument("--run-dir", required=True, help="Pipeline run dir containing traces/.")
    p.add_argument("--gt-evidence", default=None, help="Default: <data-dir>/gt_evidence.json.")
    p.add_argument("--out", default=None, help="Default: <run-dir>/evidence_comparison.json.")
    p.add_argument(
        "--pipeline-results",
        default=None,
        help="results.jsonl for the recall-vs-error cross-tab. Default: <run-dir>/results.jsonl.",
    )
    p.add_argument("--model", default="gemini_3_flash", help="Matching model (default: gemini_3_flash).")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-response-length", type=int, default=20000)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--first-n", type=int, default=None)
    p.add_argument("--force", action="store_true", help="Re-compare everything, ignoring the cache.")
    return p.parse_args()


def _claim_texts(data_dir: Path) -> dict[str, str]:
    with open(data_dir / "claims.json") as f:
        return {str(c["id"]): c.get("text", "") for c in json.load(f)["claims"]}


def _trace_paths(run_dir: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for pattern in ("traces/benchmark_*.fact_check_trace.json", "traces/benchmark_*.strategy_trace.json"):
        for path in run_dir.glob(pattern):
            out[path.name.split("_", 1)[1].split(".")[0]] = path
    return out


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def build_report(
    comparisons: dict[str, ClaimComparison],
    pipeline_results: dict[str, dict] | None,
) -> str:
    if not comparisons:
        return "No comparisons.\n"

    # Micro-averaged over findings, not claims: claims carry very different numbers
    # of gold findings, and per-claim averaging would weight a 2-finding claim the
    # same as a 15-finding one.
    gold_total = sum(c.n_gold for c in comparisons.values())
    gold_found = sum(sum(c.gold_found) for c in comparisons.values())
    pipe_total = sum(c.n_pipeline for c in comparisons.values())
    by_aspect: dict[str, list[int]] = defaultdict(list)
    for c in comparisons.values():
        for found, aspect in zip(c.gold_found, c.gold_aspects):
            by_aspect[aspect].append(int(found))

    url_hit = sum(c.url_overlap for c in comparisons.values())
    url_tot = sum(c.n_gold_urls for c in comparisons.values())

    lines = [
        "Gold vs. pipeline evidence",
        "=" * 72,
        f"claims compared: {len(comparisons)}",
        f"gold findings:   {gold_total}   pipeline items: {pipe_total}",
        "",
        "RECALL — gold findings present in the pipeline's evidence",
        f"  overall: {gold_found}/{gold_total} = {gold_found / max(gold_total, 1):.1%}",
    ]
    for aspect, flags in sorted(by_aspect.items(), key=lambda kv: -len(kv[1])):
        lines.append(f"    {aspect:<20} {sum(flags)}/{len(flags)} = {sum(flags) / max(len(flags), 1):.1%}")
    # Two dimensions, because they answer different questions and the v1 taxonomy
    # conflated them: what an item *is* (retrieval stub / provenance record /
    # substantive) against how it relates to gold.
    cross: dict[tuple[str, str], int] = defaultdict(int)
    kind_totals: dict[str, int] = defaultdict(int)
    for c in comparisons.values():
        kinds = c.pipeline_kinds or ["substantive"] * len(c.pipeline_status)
        for status, kind in zip(c.pipeline_status, kinds):
            cross[(kind, status)] += 1
            kind_totals[kind] += 1

    lines += [
        "",
        "PIPELINE EVIDENCE — what it is (rows) x how it relates to gold (columns)",
        f"  {'kind':<18}{'n':>7}{'match':>9}{'contra':>9}{'on-topic':>11}{'off-topic':>11}",
    ]
    for kind in ("substantive", "retrieval_failed", "provenance"):
        n = kind_totals.get(kind, 0)
        if not n:
            continue
        cells = "".join(
            f"{cross[(kind, s)] / n:>{w}.1%}"
            for s, w in (
                ("matches_gold", 9),
                ("contradicts_gold", 9),
                ("on_topic_not_in_gold", 11),
                ("off_topic", 11),
            )
        )
        lines.append(f"  {kind:<18}{n:>7}{cells}")
    lines.append(f"  {'ALL':<18}{pipe_total:>7}")

    sub_n = kind_totals.get("substantive", 0)
    if sub_n:
        off = cross[("substantive", "off_topic")]
        lines += [
            "",
            f"  genuinely irrelevant: {off}/{sub_n} substantive items = {off / sub_n:.1%}"
            f"  ({off / max(pipe_total, 1):.1%} of all items)",
            "  Retrieval stubs and provenance records are excluded — neither is noise the",
            "  retriever chose to include, and gold is what the fact-checker published rather",
            "  than everything relevant, so on-topic-not-in-gold is expected, not a defect.",
        ]
    stub_n = kind_totals.get("retrieval_failed", 0)
    if stub_n:
        lines.append(
            f"\n  retrieval failures: {stub_n}/{pipe_total} = {stub_n / max(pipe_total, 1):.1%} "
            "of everything the judge saw was a page that could not be fetched."
        )
    lines += [
        "",
        "SOURCE OVERLAP — gold-cited URLs the pipeline also retrieved",
        f"    {url_hit}/{url_tot} = {url_hit / max(url_tot, 1):.1%}"
        "   (only gold findings carrying a URL count)",
    ]

    zero = [c for c in comparisons.values() if c.n_pipeline == 0]
    if zero:
        lines.append(f"\n  note: {len(zero)} claim(s) had NO pipeline evidence at all.")

    if pipeline_results:
        lines += ["", "RECALL vs. PIPELINE ERROR", "-" * 72]
        rows = []
        for cid, c in comparisons.items():
            r = pipeline_results.get(cid)
            if not r or c.recall is None:
                continue
            gt, pred = r.get("gt_integrity_score"), r.get("predicted_score")
            if gt is None or pred is None:
                continue
            rows.append((c.recall, (gt - pred) ** 2, bool(r.get("correct"))))
        if rows:
            rows.sort(key=lambda x: x[0])
            q = max(len(rows) // 4, 1)
            lines.append(
                f"  {'recall quartile':<22}{'n':>5}{'mean recall':>14}{'pipeline MSE':>15}{'acc':>8}"
            )
            for name, chunk in (
                ("Q1 (lowest recall)", rows[:q]),
                ("Q2", rows[q : 2 * q]),
                ("Q3", rows[2 * q : 3 * q]),
                ("Q4 (highest recall)", rows[3 * q :]),
            ):
                if not chunk:
                    continue
                lines.append(
                    f"  {name:<22}{len(chunk):>5}"
                    f"{_mean([x[0] for x in chunk]):>14.1%}"
                    f"{_mean([x[1] for x in chunk]):>15.4f}"
                    f"{_mean([float(x[2]) for x in chunk]):>8.1%}"
                )
            lines.append(
                "\n  A downward MSE trend from Q1 to Q4 means the misses are what cost accuracy;"
                "\n  a flat one means retrieval recall is not the binding constraint."
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    data_dir, run_dir = Path(args.data_dir), Path(args.run_dir)
    out_path = Path(args.out) if args.out else run_dir / "evidence_comparison.json"

    gt_path = Path(args.gt_evidence) if args.gt_evidence else data_dir / "gt_evidence.json"
    gold = load_gt_evidence(gt_path)
    if not gold:
        raise SystemExit(f"No gold evidence at {gt_path}. Run extract_gt_evidence.py first.")

    claims = _claim_texts(data_dir)
    traces = _trace_paths(run_dir)
    if not traces:
        raise SystemExit(f"No traces found under {run_dir}/traces.")
    logger.info(f"[compare] {len(gold)} gold extractions | {len(traces)} traces")

    comparisons = {} if args.force else load_comparisons(out_path)
    todo = [cid for cid in sorted(gold) if cid in traces and gold[cid].items and cid not in comparisons]
    if args.first_n:
        todo = todo[: args.first_n]

    missing_traces = [cid for cid in gold if cid not in traces]
    if missing_traces:
        logger.warning(f"[compare] {len(missing_traces)} gold claim(s) have no trace in {run_dir}")

    logger.info(f"[compare] {len(todo)} claims to compare ({len(comparisons)} cached)")

    if todo:
        model = make_model(
            args.model, temperature=args.temperature, max_response_length=args.max_response_length
        )
        comparator = EvidenceComparator(model)
        lock = threading.Lock()
        done = 0

        def work(cid: str) -> tuple[str, ClaimComparison | None]:
            return cid, comparator.compare(
                claim_id=cid,
                claim_text=claims.get(cid, ""),
                gt=gold[cid],
                pipeline=load_pipeline_evidence(traces[cid]),
            )

        pbar = tqdm(total=len(todo), desc="compare", unit="claim", dynamic_ncols=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(work, cid) for cid in todo]
            for future in as_completed(futures):
                try:
                    cid, result = future.result()
                except Exception as e:
                    logger.warning(f"[compare] {type(e).__name__}: {e}")
                    result = None
                with lock:
                    if result is not None:
                        comparisons[result.claim_id] = result
                    done += 1
                    snapshot = dict(comparisons) if done % _SAVE_EVERY == 0 else None
                if snapshot is not None:
                    save_comparisons(snapshot, out_path)
                pbar.update(1)
        pbar.close()
        save_comparisons(comparisons, out_path)

    results_path = Path(args.pipeline_results) if args.pipeline_results else run_dir / "results.jsonl"
    pipeline_results: dict[str, dict] = {}
    if results_path.exists():
        with open(results_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        r = json.loads(line)
                        pipeline_results[str(r["claim_id"])] = r
                    except (json.JSONDecodeError, KeyError):
                        pass

    report = build_report(comparisons, pipeline_results or None)
    (run_dir / "evidence_comparison_report.txt").write_text(report, encoding="utf-8")
    print("\n" + report)
    logger.info(f"[compare] {len(comparisons)} comparisons -> {out_path}")


if __name__ == "__main__":
    main()
