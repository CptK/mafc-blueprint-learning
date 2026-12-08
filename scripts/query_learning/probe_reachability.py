#!/usr/bin/env python3
"""Step 2: how much of the gold can Serper return at all?

    python scripts/query_learning/probe_reachability.py --claims 200
    python scripts/query_learning/probe_reachability.py --claims 200 --split test

Runs four oracle-to-realistic query arms per claim and reports what each one
surfaces. The number that decides whether a query constructor is worth training
is the gap between the `url` arm, which is index membership, and the `claim` arm,
which is what a naive policy already achieves.

Every query is cached on disk, so a rerun costs nothing and an interrupted run
resumes. Needs `serper_api_key` in `config/.env`.

Budget: with `--max-gold 3` a claim costs about ten queries, so 200 claims is
roughly 2,000 Serper calls.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics as st
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from dotenv import load_dotenv

from mafc.common.logger import logger
from mafc.query_learning.probe import ARMS, Arm, ArmOutcome, SerperProbe, plan_queries, score
from mafc.query_learning.models import ClaimTargets, load_targets

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SAVE_EVERY = 250


def format_report(outcomes: list[ArmOutcome], targets: dict[str, ClaimTargets]) -> str:
    by_arm: defaultdict[str, list[ArmOutcome]] = defaultdict(list)
    for outcome in outcomes:
        by_arm[outcome.arm].append(outcome)

    claims = {o.claim_id for o in outcomes}
    lines = [
        "Serper reachability probe",
        "=" * 62,
        f"claims probed : {len(claims)}",
        f"queries       : {len(outcomes)}",
        "",
        f"{'arm':<8} {'queries':>8} {'gold':>7} {'found':>7} {'recall':>8} {'claims hit':>11} {'med rank':>9}",
        "-" * 62,
    ]

    recalls: dict[str, float] = {}
    for arm in ARMS:
        rows = by_arm.get(arm)
        if not rows:
            continue
        gold = sum(len(r.probed) for r in rows)
        found = sum(len(r.found) for r in rows)
        hit_claims = len({r.claim_id for r in rows if r.hit})
        ranks = [rank for r in rows for rank in r.ranks.values()]
        recall = found / gold if gold else 0.0
        recalls[arm] = recall
        lines.append(
            f"{arm:<8} {len(rows):>8} {gold:>7} {found:>7} {100 * recall:>7.1f}% "
            f"{hit_claims:>10} {st.median(ranks) if ranks else 0:>9.0f}"
        )

    lines += ["", "Headroom", "-" * 62]
    if "url" in recalls:
        ceiling = recalls["url"]
        lines.append(f"  index membership (url arm)      {100 * ceiling:.1f}%")
        lines.append(f"  unreachable by any query        {100 * (1 - ceiling):.1f}%")
        if "claim" in recalls:
            floor = recalls["claim"]
            lines.append(f"  naive policy      (claim arm)   {100 * floor:.1f}%")
            lines.append(f"  convertible by better queries   {100 * (ceiling - floor):.1f}pp")
        else:
            lines.append("  claim arm not run, so no headroom figure")
    else:
        lines.append("  url arm not run, so no ceiling figure")

    claim_rows = by_arm.get("claim") or []
    if claim_rows:
        leaked = sum(1 for r in claim_rows if r.leaked_factcheck)
        lines += [
            "",
            "Leakage on the claim arm",
            "-" * 62,
            f"  searches returning a fact-check  {leaked}/{len(claim_rows)} ({100 * leaked / len(claim_rows):.1f}%)",
            "  (this is what the domain blocklist has to absorb at training time)",
        ]

    per_language: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for outcome in outcomes:
        language = targets[outcome.claim_id].language or "??"
        per_language[language][f"{outcome.arm}_gold"] += len(outcome.probed)
        per_language[language][f"{outcome.arm}_found"] += len(outcome.found)
    shown = [a for a in ARMS if a in recalls]
    lines += ["", "By language", "-" * 62]
    lines.append(f"  {'lang':<6} {'gold':>6}" + "".join(f"{a:>9}" for a in shown))
    for language, counts in sorted(per_language.items(), key=lambda kv: -kv[1][f"{shown[0]}_gold"]):
        row = f"  {language:<6} {counts[f'{shown[0]}_gold']:>6}"
        for arm in shown:
            gold = counts[f"{arm}_gold"] or 1
            row += f"{100 * counts[f'{arm}_found'] / gold:>8.1f}%"
        lines.append(row)

    media = [o for o in outcomes if o.arm == "claim" and targets[o.claim_id].has_media]
    text_only = [o for o in outcomes if o.arm == "claim" and not targets[o.claim_id].has_media]
    if media and text_only:

        def recall_of(rows: list[ArmOutcome]) -> float:
            gold = sum(len(r.probed) for r in rows) or 1
            return sum(len(r.found) for r in rows) / gold

        lines += [
            "",
            "Claim arm by modality",
            "-" * 62,
            f"  with media  {100 * recall_of(media):.1f}%  ({len(media)} claims)",
            f"  text only   {100 * recall_of(text_only):.1f}%  ({len(text_only)} claims)",
        ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--gold", type=Path, default=Path("data/query_learning/gold_urls.json"))
    parser.add_argument("--splits", type=Path, default=Path("data/query_learning/splits.json"))
    parser.add_argument("--blocklist", type=Path, default=Path("data/query_learning/factcheck_domains.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/query_learning"))
    parser.add_argument("--claims", type=int, default=200, help="how many claims to sample; 0 = all")
    parser.add_argument("--max-gold", type=int, default=3, help="gold URLs probed per claim")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--num", type=int, default=10, help="results per query")
    parser.add_argument("--split", default="all", choices=["all", "train", "test"])
    parser.add_argument("--language", default="", help="restrict to one language code")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rate", type=float, default=0.0, help="minimum seconds between calls")
    parser.add_argument("--workers", type=int, default=1, help="parallel Serper calls")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / "config" / ".env")
    key = os.getenv("serper_api_key") or os.getenv("SERPER_API_KEY")
    if not key:
        logger.error("no serper_api_key in config/.env")
        return 1

    targets = load_targets(args.gold)
    if args.split != "all" and args.splits.exists():
        allowed = set(json.loads(args.splits.read_text())[args.split])
        targets = {cid: t for cid, t in targets.items() if cid in allowed}
    pool = [t for t in targets.values() if t.gold and (not args.language or t.language == args.language)]
    random.Random(args.seed).shuffle(pool)
    sample = pool[: args.claims] if args.claims else pool
    logger.info(f"probing {len(sample)} claims of {len(pool)} eligible")

    blocklist = frozenset(json.loads(args.blocklist.read_text())) if args.blocklist.exists() else frozenset()
    arms: tuple[Arm, ...] = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    probe = SerperProbe(key, args.out_dir / "probe_cache.json", num=args.num, min_interval=args.rate)

    tasks = [task for target in sample for task in plan_queries(target, arms, args.max_gold)]
    pending = sum(1 for t in tasks if probe.search_is_cached(t.query, t.gl, t.hl) is False)
    logger.info(f"{len(tasks)} queries planned, {pending} not yet cached, {args.workers} workers")

    results: list[list[str]] = [[] for _ in tasks]
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool_exec:
        futures = {
            pool_exec.submit(probe.search, task.query, task.gl, task.hl): index
            for index, task in enumerate(tasks)
        }
        for future in as_completed(futures):
            index = futures[future]
            results[index] = future.result()
            done += 1
            if done % _SAVE_EVERY == 0:
                probe.save()
                logger.info(f"{done}/{len(tasks)} queries, {probe.calls} live calls")
    probe.save()

    outcomes: list[ArmOutcome] = [
        score(task.arm, targets[task.claim_id], result, task.query, task.probed, blocklist)
        for task, result in zip(tasks, results)
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "reachability.json").write_text(
        json.dumps([asdict(o) for o in outcomes], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if "url" in arms:
        found_by_claim: dict[str, set[str]] = {}
        for outcome in outcomes:
            if outcome.arm == "url":
                found_by_claim.setdefault(outcome.claim_id, set()).update(outcome.found)
        filter_payload = {
            cid: {
                "reachable": sorted(found_by_claim.get(cid, set())),
                "n_gold": target.n_gold,
                "achievable": round(len(found_by_claim.get(cid, set())) / target.n_gold, 3),
            }
            for cid, target in targets.items()
            if target.gold
        }
        (args.out_dir / "reachable.json").write_text(json.dumps(filter_payload, indent=2), encoding="utf-8")
        kept = sum(1 for v in filter_payload.values() if v["reachable"])
        logger.info(
            f"reachable.json: {kept}/{len(filter_payload)} claims keep at least one reachable gold URL"
        )

    report = format_report(outcomes, targets)
    (args.out_dir / "reachability_report.txt").write_text(report, encoding="utf-8")
    print(report)
    logger.info(f"{probe.calls} live Serper calls, {len(probe.cache)} cached queries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
