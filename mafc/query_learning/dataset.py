"""Assemble the retrieval-target corpus from the VeriTaS fact-check dumps.

Three things happen here that cannot be decided from a single article.

**The fact-check blocklist is derived, not written by hand.** Every claim names
its adjudicating article in `review_url`, so the set of registrable domains over
all `review_url` values is exactly the set of fact-checking outlets in the
corpus. That set does double duty: it demotes peer fact-checks out of the gold
set, and it is the domain blocklist the search tool needs at training time, when
the shortcut to reward is landing on somebody else's fact-check.

**Outlet furniture looks like a citation.** Subscribe buttons, IFCN badges and
Google News banners are ordinary markdown links. They are separated by counting
how many distinct claims cite each URL: real evidence is claim-specific, and
navigation is not. Over the 10,000-claim corpus, 105 URLs appear in 50 or more
claims and every one is furniture.

**Claims repeat across the dumps.** `veritas_2025_with_fact_checks` is the union
of that year's quarters, so collection deduplicates on claim id.
"""

from __future__ import annotations

import glob
import json
from collections import Counter, defaultdict
from pathlib import Path
from collections.abc import Iterable, Mapping

from mafc.common.logger import logger
from mafc.query_learning.links import CITABLE, Link, extract_links, host_of, registrable
from mafc.query_learning.models import ClaimTargets, GoldUrl

DEFAULT_DATA_GLOB = "data/veritas_*_with_fact_checks"

_BOILERPLATE_GLOBAL_MIN = 20
"""A URL cited by this many distinct claims is furniture, not evidence."""

_BOILERPLATE_OUTLET_SHARE = 0.5
_BOILERPLATE_OUTLET_MIN = 5
"""Catches furniture at outlets too small to trip the global threshold."""


def collect_claims(data_dirs: Iterable[Path | str]) -> dict[str, dict]:
    """Load and deduplicate claims across dumps. First dump wins on a repeated id."""
    claims: dict[str, dict] = {}
    for directory in data_dirs:
        path = Path(directory) / "claims.json"
        if not path.exists():
            logger.warning(f"no claims.json in {directory}, skipping")
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = payload["claims"] if isinstance(payload, dict) else payload
        for record in records:
            claims.setdefault(str(record["id"]), record)
    return claims


def discover_data_dirs(pattern: str = DEFAULT_DATA_GLOB) -> list[Path]:
    return [Path(p) for p in sorted(glob.glob(pattern))]


def factcheck_domains(claims: dict[str, dict]) -> frozenset[str]:
    """The corpus's own fact-checking outlets, from every claim's `review_url`.

    Also the search-time blocklist: a policy that finds the answer key has not
    learned to search.
    """
    domains = {registrable(host_of(c.get("review_url") or "")) for c in claims.values()}
    return frozenset(d for d in domains if d)


def _outlet(claim: dict) -> str:
    return registrable(host_of(claim.get("review_url") or "")) or "unknown"


def find_boilerplate(
    links_by_claim: dict[str, list[Link]],
    outlet_by_claim: dict[str, str],
    *,
    global_min: int = _BOILERPLATE_GLOBAL_MIN,
    outlet_share: float = _BOILERPLATE_OUTLET_SHARE,
    outlet_min: int = _BOILERPLATE_OUTLET_MIN,
) -> set[str]:
    """Normalized URLs that recur across claims rather than supporting any one of them."""
    global_count: Counter[str] = Counter()
    per_outlet: defaultdict[str, Counter[str]] = defaultdict(Counter)
    outlet_size: Counter[str] = Counter()

    for claim_id, links in links_by_claim.items():
        outlet = outlet_by_claim.get(claim_id, "unknown")
        outlet_size[outlet] += 1
        for link in links:
            global_count[link.normalized] += 1
            per_outlet[outlet][link.normalized] += 1

    boilerplate = {url for url, n in global_count.items() if n >= global_min}
    for outlet, counts in per_outlet.items():
        size = outlet_size[outlet]
        if size < outlet_min:
            continue
        for url, n in counts.items():
            if n >= outlet_min and n >= outlet_share * size:
                boilerplate.add(url)
    return boilerplate


def build_targets(
    claims: dict[str, dict],
    *,
    citable: frozenset[str] = CITABLE,
    blocklist: frozenset[str] | None = None,
    resolved: Mapping[str, str] | None = None,
) -> dict[str, ClaimTargets]:
    """Claims -> retrieval targets, in two passes so boilerplate can be measured."""
    blocklist = factcheck_domains(claims) if blocklist is None else blocklist

    links_by_claim: dict[str, list[Link]] = {}
    outlet_by_claim: dict[str, str] = {}
    for claim_id, claim in claims.items():
        article = claim.get("article_content") or ""
        if not article:
            continue
        links_by_claim[claim_id] = extract_links(
            article,
            review_url=claim.get("review_url") or "",
            factcheck_domains=blocklist,
            resolved=resolved,
        )
        outlet_by_claim[claim_id] = _outlet(claim)

    boilerplate = find_boilerplate(links_by_claim, outlet_by_claim)
    logger.info(f"{len(boilerplate)} boilerplate URLs suppressed")

    targets: dict[str, ClaimTargets] = {}
    for claim_id, links in links_by_claim.items():
        claim = claims[claim_id]
        gold: list[GoldUrl] = []
        excluded: Counter[str] = Counter()
        dropped = 0
        for link in links:
            if link.bucket not in citable:
                excluded[link.bucket] += 1
                continue
            if link.normalized in boilerplate:
                dropped += 1
                continue
            gold.append(GoldUrl.from_link(link))

        targets[claim_id] = ClaimTargets(
            claim_id=claim_id,
            text=claim.get("text") or "",
            language=claim.get("language") or "",
            date=str(claim.get("date") or ""),
            review_url=claim.get("review_url") or "",
            has_media=bool(claim.get("media")),
            gold=gold,
            excluded=dict(excluded),
            dropped_boilerplate=dropped,
        )
    return targets


def summarize(targets: dict[str, ClaimTargets]) -> dict:
    """Coverage numbers, the ones that decide whether the corpus is worth training on."""
    counts = [t.n_gold for t in targets.values()]
    total = len(counts) or 1
    excluded: Counter[str] = Counter()
    domains: Counter[str] = Counter()
    by_year: defaultdict[str, list[int]] = defaultdict(list)
    by_language: defaultdict[str, list[int]] = defaultdict(list)

    for target in targets.values():
        excluded.update(target.excluded)
        domains.update(g.domain for g in target.gold)
        by_year[target.year].append(target.n_gold)
        by_language[target.language].append(target.n_gold)

    def coverage(values: list[int]) -> dict:
        n = len(values) or 1
        return {
            "claims": len(values),
            "mean_gold": round(sum(values) / n, 2),
            "with_gold": sum(1 for v in values if v),
            "with_gold_pct": round(100 * sum(1 for v in values if v) / n, 1),
        }

    return {
        "claims": len(counts),
        "gold_urls": sum(counts),
        "mean_gold": round(sum(counts) / total, 2),
        "median_gold": sorted(counts)[len(counts) // 2] if counts else 0,
        "at_least": {k: sum(1 for c in counts if c >= k) for k in (1, 2, 3, 5, 10)},
        "at_least_pct": {k: round(100 * sum(1 for c in counts if c >= k) / total, 1) for k in (1, 2, 3, 5)},
        "boilerplate_dropped": sum(t.dropped_boilerplate for t in targets.values()),
        "excluded_links": dict(excluded.most_common()),
        "with_media": sum(1 for t in targets.values() if t.has_media),
        "by_year": {y: coverage(v) for y, v in sorted(by_year.items())},
        "by_language": {
            lang: coverage(v) for lang, v in sorted(by_language.items(), key=lambda kv: -len(kv[1]))[:15]
        },
        "top_domains": dict(domains.most_common(30)),
    }


def split_by_year(targets: dict[str, ClaimTargets], test_years: frozenset[str]) -> dict[str, list[str]]:
    """Temporal split. Claims recur across quarters, so a random split leaks."""
    splits: defaultdict[str, list[str]] = defaultdict(list)
    for claim_id, target in targets.items():
        splits["test" if target.year in test_years else "train"].append(claim_id)
    return {name: sorted(ids) for name, ids in splits.items()}
