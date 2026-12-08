#!/usr/bin/env python3
"""Step 2: resolve archive permalinks to the URLs they captured.

    # measure the yield on a sample before committing to the full run
    python scripts/query_learning/resolve_archives.py --limit 200

    # then the rest, resuming from the cache
    python scripts/query_learning/resolve_archives.py

Collects every archive URL in the corpus, resolves the ones whose host offers a
way in, and writes `data/query_learning/archive_resolution.json`. The cache is
the deliverable: `build_gold_urls.py --resolved` reads it and stays offline.

Resumable by design. Terminal outcomes are never re-requested, so an interrupted
run costs nothing, and a sustained rate-limit block stops the run cleanly with
the partial cache already on disk.

Needs `perma_api_key` in `config/.env`. Without it perma.cc still answers, but
the unauthenticated rate limit makes 21,723 URLs impractical.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from dotenv import load_dotenv

from mafc.common.logger import logger
from mafc.query_learning.archives import (
    SUPPORTED_HOSTS,
    UNSUPPORTED_HOSTS,
    ArchiveResolver,
    Resolution,
    TERMINAL,
    load_cache,
    save_cache,
)
from mafc.query_learning.dataset import collect_claims, discover_data_dirs
from mafc.query_learning.links import classify, host_of, registrable

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_URL = re.compile(r"https?://[^)\s\"'<>]+")
_ARCHIVE_HOSTS = SUPPORTED_HOSTS | UNSUPPORTED_HOSTS
_SAVE_EVERY = 25


def collect_archive_urls(hosts: frozenset[str]) -> list[str]:
    """Unique archive URLs across the corpus, in a stable order."""
    claims = collect_claims(discover_data_dirs())
    found: set[str] = set()
    for claim in claims.values():
        for url in _URL.findall(claim.get("article_content") or ""):
            url = url.rstrip(".,);]")
            if registrable(host_of(url)) in hosts:
                found.add(url)
    return sorted(found)


def report_yield(cache: dict[str, Resolution]) -> str:
    """What the resolved originals turn out to be. The number that justifies the run."""
    statuses = Counter(res.status for res in cache.values())
    buckets = Counter(classify(res.url) for res in cache.values() if res.status == "ok" and res.url)
    resolved = sum(buckets.values()) or 1
    lines = ["", "Resolution outcomes", "-" * 40]
    lines += [f"  {status:<12} {n}" for status, n in statuses.most_common()]
    lines += ["", "What the originals are", "-" * 40]
    lines += [f"  {bucket:<12} {n:>6}  ({100 * n / resolved:.1f}%)" for bucket, n in buckets.most_common()]
    lines.append("")
    lines.append(f"  candidate yield: {100 * buckets['candidate'] / resolved:.1f}% of resolved")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=Path("data/query_learning/archive_resolution.json"))
    parser.add_argument("--limit", type=int, default=0, help="resolve at most N new URLs (0 = all)")
    parser.add_argument("--hosts", default=",".join(sorted(SUPPORTED_HOSTS)))
    parser.add_argument("--rate", type=float, default=2.0, help="minimum seconds between requests")
    parser.add_argument("--give-up-after", type=int, default=8, help="stop after N consecutive blocks")
    parser.add_argument("--report-only", action="store_true", help="summarize the cache, resolve nothing")
    parser.add_argument("--no-preflight", action="store_true", help="skip the pre-run rate-limit probe")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / "config" / ".env")
    cache = load_cache(args.out)

    if args.report_only:
        print(report_yield(cache))
        return 0

    hosts = frozenset(h.strip() for h in args.hosts.split(",") if h.strip())

    key = os.getenv("perma_api_key")
    if not key:
        logger.warning("no perma_api_key in config/.env, expect heavy rate limiting")
    resolver = ArchiveResolver(perma_api_key=key, min_interval=args.rate)

    if "perma.cc" in hosts and not args.no_preflight:
        healthy, detail = resolver.preflight()
        if not healthy:
            logger.error(f"perma.cc preflight failed: {detail}")
            logger.error("nothing resolved; rerun when the block clears, the cache is resumable")
            return 2
        logger.info(f"perma.cc preflight ok ({detail})")

    urls = collect_archive_urls(hosts)
    pending = [u for u in urls if cache.get(u) is None or cache[u].status not in TERMINAL]
    logger.info(f"{len(urls)} archive URLs on {len(hosts)} hosts, {len(pending)} still to resolve")
    if args.limit:
        pending = pending[: args.limit]

    done = 0
    for url in pending:
        cache[url] = resolver.resolve(url)
        done += 1
        if done % _SAVE_EVERY == 0:
            save_cache(cache, args.out)
            logger.info(f"{done}/{len(pending)} resolved")
        if resolver.blocked_streak >= args.give_up_after:
            logger.error(f"blocked {resolver.blocked_streak} times in a row, stopping with partial cache")
            break

    save_cache(cache, args.out)
    logger.info(f"wrote {args.out} ({len(cache)} entries)")
    print(report_yield(cache))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
