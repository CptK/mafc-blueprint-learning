#!/usr/bin/env python3
"""Build the retrieval-target corpus for query-construction training.

    python scripts/query_learning/build_gold_urls.py
    python scripts/query_learning/build_gold_urls.py --include social --out /tmp/wide.json

Parses `article_content` from every `data/veritas_*_with_fact_checks/claims.json`,
recovers the URLs the fact-checker cited, and writes four files to `--out-dir`:

    gold_urls.json         claim id -> ClaimTargets, the training corpus
    splits.json            temporal train/test split by claim id
    factcheck_domains.json the search-time blocklist, derived from review_url
    report.txt             coverage, exclusions and per-language breakdown

No model calls and no network: the fact-check markdown keeps its hyperlinks, so
this is a parse. Rerunning is cheap, which is the point when the bucket policy
is still being tuned.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from mafc.common.logger import logger
from mafc.query_learning.archives import load_cache, resolution_map
from mafc.query_learning.dataset import (
    DEFAULT_DATA_GLOB,
    build_targets,
    collect_claims,
    discover_data_dirs,
    factcheck_domains,
    split_by_year,
    summarize,
)
from mafc.query_learning.links import CITABLE
from mafc.query_learning.models import save_targets


def format_report(summary: dict, blocklist: frozenset[str], citable: frozenset[str]) -> str:
    lines = [
        "Retrieval targets from fact-check citations",
        "=" * 46,
        f"citable buckets   : {', '.join(sorted(citable))}",
        f"claims            : {summary['claims']}",
        f"gold URLs         : {summary['gold_urls']}",
        f"per claim         : mean {summary['mean_gold']}, median {summary['median_gold']}",
        f"with media        : {summary['with_media']}",
        f"boilerplate cut   : {summary['boilerplate_dropped']}",
        f"blocklist domains : {len(blocklist)}",
        "",
        "Coverage",
        "-" * 46,
    ]
    for k, n in summary["at_least"].items():
        pct = summary["at_least_pct"].get(k)
        suffix = f"  ({pct}%)" if pct is not None else ""
        lines.append(f"  >= {k:>2} gold URLs : {n}{suffix}")

    lines += ["", "Excluded links by bucket", "-" * 46]
    for bucket, n in summary["excluded_links"].items():
        lines.append(f"  {bucket:<12} {n}")

    lines += ["", "By year", "-" * 46]
    for year, stats in summary["by_year"].items():
        lines.append(
            f"  {year}  claims {stats['claims']:>5}  mean {stats['mean_gold']:>5}  "
            f"with gold {stats['with_gold_pct']}%"
        )

    lines += ["", "By language (top 15)", "-" * 46]
    for lang, stats in summary["by_language"].items():
        lines.append(
            f"  {lang:<4} claims {stats['claims']:>5}  mean {stats['mean_gold']:>5}  "
            f"with gold {stats['with_gold_pct']}%"
        )

    lines += ["", "Top gold domains", "-" * 46]
    for domain, n in summary["top_domains"].items():
        lines.append(f"  {domain:<38} {n}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data-dir", action="append", default=None, help="repeatable; default globs all dumps"
    )
    parser.add_argument("--glob", default=DEFAULT_DATA_GLOB)
    parser.add_argument("--out-dir", type=Path, default=Path("data/query_learning"))
    parser.add_argument(
        "--include",
        action="append",
        default=[],
        choices=["social", "archive", "shortener", "factcheck", "image", "util", "self"],
        help="count an extra bucket as gold (repeatable)",
    )
    parser.add_argument("--test-years", default="2026", help="comma separated; the rest is train")
    parser.add_argument(
        "--resolved",
        type=Path,
        default=None,
        help="archive_resolution.json from resolve_archives.py; folds archived originals back in",
    )
    args = parser.parse_args()

    data_dirs = [Path(d) for d in args.data_dir] if args.data_dir else discover_data_dirs(args.glob)
    if not data_dirs:
        logger.error(f"no data dirs matched {args.glob}")
        return 1
    logger.info(f"reading {len(data_dirs)} dumps")

    claims = collect_claims(data_dirs)
    logger.info(f"{len(claims)} unique claims")

    blocklist = factcheck_domains(claims)
    citable = CITABLE | frozenset(args.include)
    resolved: dict[str, str] = {}
    if args.resolved and args.resolved.exists():
        resolved = resolution_map(load_cache(args.resolved))
        logger.info(f"{len(resolved)} archive URLs resolved to originals")
    elif args.resolved:
        logger.warning(f"{args.resolved} does not exist, building without resolutions")

    targets = build_targets(claims, citable=citable, blocklist=blocklist, resolved=resolved)
    summary = summarize(targets)
    splits = split_by_year(targets, frozenset(args.test_years.split(",")))

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    save_targets(targets, out_dir / "gold_urls.json")
    (out_dir / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    (out_dir / "factcheck_domains.json").write_text(json.dumps(sorted(blocklist), indent=2), encoding="utf-8")
    report = format_report(summary, blocklist, citable)
    (out_dir / "report.txt").write_text(report, encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(report)
    logger.info(f"wrote {out_dir}/gold_urls.json and 4 companions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
