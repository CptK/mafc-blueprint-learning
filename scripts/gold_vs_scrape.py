#!/usr/bin/env python3
"""Ask whether the sites we fail to scrape are the ones real fact-checkers use.

    python scripts/gold_vs_scrape.py out/example-run
    python scripts/gold_vs_scrape.py out/example-run --data data/veritas_2026_q1_with_fact_checks
    python scripts/gold_vs_scrape.py out/example-run --show-unresolved 40 --json out/gold_vs_scrape.json

Every gold-cited source is placed in one of four buckets per claim, following the
retrieval funnel: search never surfaced it, the source filter declined it, we scraped
it, or we tried and the scrape failed. Which bucket dominates says where evidence is
lost, and the three upstream ones are where a scrape-failure fix cannot help.

The pre-retrieval stages come from the worker agents' own traces, which ride along
inside the parent at ``iterations[].delegated_tasks[].child_trace``: ``search_results``
holds every candidate a query returned, ``selected_sources`` what the filter kept.
Those child traces are never written as separate files, so the parent is the only
place this funnel exists.

Resolving gold sources to sites
-------------------------------
``gt_evidence.json`` names its sources the way the article did, so only 28% carry a
URL and the rest are strings like "AFP México" or "U.S. House of Representatives'
official directory". Three passes turn those into sites, in order:

1. ``url``      a URL inside the source string, reduced to its site.
2. ``article``  matched against the links in *that claim's own* fact-check article.
                Gold URLs are lifted verbatim from these articles (1551 of 1573
                appear there), so a named source the article also linked is usually
                recoverable from the same text. Per-claim scope keeps the candidate
                set small, which is why this beats a global name-to-domain map and
                resolves descriptive references a map could never hold.
3. ``alias``    a hand-written map for the residual head, mostly outlets whose name
                shares no token with their domain.

Sources that are tools rather than pages (reverse image search, AI detectors) are
tagged ``tool`` and dropped from the denominators: no retrieval was ever supposed to
fetch them, so counting them as unreached would understate the pipeline.

One more category leaves the denominator by default. The extraction prompt says that
a finding the article credits to nobody gets attributed to the fact-checking outlet,
so a bare "AFP" on an AFP article usually means the checker's own analysis rather
than a page that exists somewhere. Those resolve to the claim's own publisher and are
tagged ``own_outlet``; nothing could have retrieved them. A source naming the outlet
*with* a URL is a real page and still counts. Pass ``--count-own-outlet`` to fold
them back in.

The claim's own fact-check article is excluded, matching the pipeline's leakage
guard exactly: ``mafc.common.media_referent.normalize_url`` on ``review_url``, the
same comparison ``source_guard.is_blocked`` makes. Only that one page is blocked, so
every other page on a fact-checker's domain counts as a fair target.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mafc.common.media_referent import normalize_url  # noqa: E402

from scrape_failures import delegation_results, iter_traces, site_of  # noqa: E402

URL_RE = re.compile(r'https?://[^\s\)\]\>"\'`]+')
FAILURE_RE = re.compile(r"Failed to retrieve content from (\S+)")
WAYBACK_RE = re.compile(r"https?://web\.archive\.org/web/[^/]+/(https?://.*)$")

# Letters that survive NFKD as themselves and would otherwise be dropped.
TRANSLITERATE = str.maketrans({"ı": "i", "ł": "l", "ø": "o", "đ": "d", "ħ": "h", "ß": "ss"})

# The extractor's literal fallback wording when an article credits nobody.
SELF_ATTRIBUTION = {"thefactcheckingoutlet", "factcheckingoutlet", "thefactchecker"}

# Generic labels that must never carry a name match on their own, or "The Guardian"
# would resolve against every .org in the article.
STOPWORD_LABELS = {
    "com", "org", "net", "www", "co", "uk", "de", "fr", "in", "es", "it", "ru",
    "br", "eu", "gov", "edu", "info", "news", "web", "the", "int", "tv", "me",
}

# Sources that are instruments, not pages. Retrieval was never meant to fetch these,
# so they leave the denominator instead of counting as evidence we failed to reach.
TOOL_PATTERNS = (
    "hive moderation", "invid", "weverify", "deepfake-o-meter", "truth scan",
    "truthscan", "hiya", "sightengine", "aiornot", "illuminarty", "forensically",
    "fotoforensics", "google lens", "google reverse", "reverse image", "yandex image",
    "tineye", "google street view", "google maps", "google earth", "exiftool",
    "synthid", "gemini", "chatgpt", "grok", "midjourney", "deepfake detect",
)


def slug(text: str) -> str:
    """Fold a name to bare lowercase alphanumerics for matching.

    NFKD strips the accents that decompose, but a few letters are their own
    codepoint and would silently vanish instead: Turkish dotless ı is why "Doğruluk
    Payı" missed dogrulukpayi.com.
    """
    text = text.lower().translate(TRANSLITERATE)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", text)


# Outlets whose name shares no usable token with their domain. Kept deliberately
# short: pass 2 handles the rest, and every entry here is a claim about the world
# that nothing in the data verifies.
ALIAS_MAP = {
    slug(name): site
    for name, site in {
        "Associated Press": "apnews.com",
        "AP": "apnews.com",
        "BOOM": "boomlive.in",
        "BOOM Live": "boomlive.in",
        "DW": "dw.com",
        "DW Fact check": "dw.com",
        "DW Faktencheck": "dw.com",
        "Deutsche Welle": "dw.com",
        "The New York Times": "nytimes.com",
        "New York Times": "nytimes.com",
        "The Washington Post": "washingtonpost.com",
        "U.S. Department of Justice": "justice.gov",
        "US Department of Justice": "justice.gov",
        "Department of Justice": "justice.gov",
        "The Telegraph": "telegraph.co.uk",
        "Agencia EFE": "efe.com",
        "EFE Verifica": "efe.com",
        "Anadolu Agency": "aa.com.tr",
        "ANI": "aninews.in",
        "Eurostat": "europa.eu",
        "VoxCheck": "voxukraine.org",
        "Cocuyo Chequea": "efectococuyo.com",
        "Doğruluk Payı": "dogrulukpayi.com",
        "Fact-Nameh": "factnameh.com",
        "Maldita.es": "maldita.es",
        "Deepfakes Analysis Unit (DAU)": "dau.misinfo.watch",
        "Abendzeitung München": "abendzeitung-muenchen.de",
        "X (formerly Twitter)": "x.com",
        "Twitter": "x.com",
        "Telegram": "t.me",
    }.items()
}


@dataclass
class GoldSite:
    """One gold-cited site for one claim, with how it was resolved."""

    site: str
    method: str
    raw: str


@dataclass
class Buckets:
    """Where each gold-cited site stopped on its way through retrieval."""

    scraped: int = 0
    failed: int = 0
    passed_over: int = 0
    never_surfaced: int = 0

    @property
    def total(self) -> int:
        return self.scraped + self.failed + self.passed_over + self.never_surfaced


@dataclass
class RunSites:
    """Per-claim retrieval outcome, as sites."""

    failed: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    scraped: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    candidates: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    """Everything search returned for the claim, before the source filter ran."""
    selected: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    """What the filter kept out of the candidates."""
    queries: int = 0
    empty_queries: int = 0
    claims: set[str] = field(default_factory=set)
    """Every claim the run has a trace for, including ones that retrieved nothing.

    Buckets are scoped to these. A run over 10 claims must not be charged with
    never reaching the gold sources of the other 990.
    """


def unwrap(url: str) -> str:
    """Recover the target of a Wayback capture; other archives stay opaque."""
    url = url.strip().rstrip(".,);")
    match = WAYBACK_RE.match(url)
    return unquote(match.group(1)) if match else url


def is_tool(source: str) -> bool:
    lowered = source.lower()
    return any(pattern in lowered for pattern in TOOL_PATTERNS)


def article_sites(article: str, *, keep_subdomains: bool) -> dict[str, str]:
    """Map every site linked in an article to the host it came from.

    When one site appears under several hosts, the shallowest wins, ties broken
    lexicographically. Taking whichever host came first instead would make the
    result depend on set iteration order, and matching is sensitive to the choice:
    reuters.com and graphics.reuters.com offer different labels to match against.
    """
    found: dict[str, str] = {}
    for raw in sorted(set(URL_RE.findall(article or ""))):
        url = unwrap(raw)
        site = site_of(url, keep_www=False, keep_subdomains=keep_subdomains)
        if not site:
            continue
        host = (urlsplit(url).hostname or "").lower().removeprefix("www.")
        current = found.get(site)
        if current is None or (host.count("."), host) < (current.count("."), current):
            found[site] = host
    return found


def name_keys(source: str, *, anchored: bool = False) -> set[str]:
    """Every word and run of consecutive words in a source name, slugged.

    Matching on these instead of raw substrings is what keeps "Ministry of Health,
    Labour and Welfare" away from rand.org ("labou-rand-welfare") and "Finnish
    Diabetes Association" away from cia.gov. Outlet names that lost their spaces in
    the domain still match, since france24.com meets "France 24" at the two-word run.

    ``anchored`` keeps only runs starting at the first word, which is what the
    corpus-wide pass needs: against every domain in the dataset, a generic word
    anywhere in the name will always find some owner, and "Anaheim Police
    Department" is not a source at police.uk.
    """
    words = [w for w in (slug(part) for part in re.split(r"[^0-9A-Za-z]+", source)) if w]
    keys = set()
    for start in range(1 if anchored else len(words)):
        for end in range(start + 1, min(start + 4, len(words)) + 1):
            keys.add("".join(words[start:end]))
    return keys


def match_by_name(source: str, candidates: dict[str, str], *, anchored: bool = False) -> str | None:
    """Find the candidate site one of whose host labels the source name states.

    A label matching the site's own leading label outranks one matching only a
    subdomain, so "Newschecker" lands on newschecker.in rather than on the CDN that
    serves newschecker.dietpixels.net. Longer labels win ties, which is why "France
    24" prefers france24.com over 24.com when an article links both.
    """
    keys = name_keys(source, anchored=anchored)
    if not keys:
        return None
    best: tuple[int, int, str] | None = None
    for site, host in candidates.items():
        head = site.split(".")[0]
        for label in host.split("."):
            if label in STOPWORD_LABELS or len(label) < 3:
                continue
            if slug(label) in keys:
                rank = (2 if label == head else 1, len(label), site)
                if best is None or rank[:2] > best[:2]:
                    best = rank
    return best[2] if best else None


def resolve_claim(
    items: list[dict[str, Any]],
    article: str,
    blocked: str,
    publisher: str,
    corpus: dict[str, str],
    *,
    keep_subdomains: bool,
    count_own_outlet: bool,
) -> tuple[list[GoldSite], Counter, list[str]]:
    """Resolve one claim's gold sources to sites, reporting how each was found."""
    candidates = article_sites(article, keep_subdomains=keep_subdomains)
    resolved: list[GoldSite] = []
    methods = Counter()
    unresolved: list[str] = []

    for item in items:
        source = str(item.get("source") or "").strip()
        if not source:
            continue
        if is_tool(source):
            methods["tool"] += 1
            continue
        if slug(source) in SELF_ATTRIBUTION:
            methods["own_outlet"] += 1
            continue

        urls = URL_RE.findall(source)
        if urls:
            for raw in urls:
                url = unwrap(raw)
                if blocked and normalize_url(url) == blocked:
                    methods["blocked_review_url"] += 1
                    continue
                site = site_of(url, keep_www=False, keep_subdomains=keep_subdomains)
                if site:
                    resolved.append(GoldSite(site, "url", source))
                    methods["url"] += 1
            continue

        site = match_by_name(source, candidates)
        method = "article"
        if site is None:
            alias = ALIAS_MAP.get(slug(source))
            site, method = (alias, "alias") if alias else (None, method)
        if site is None:
            # The article named a source without linking it. Every other article in
            # the corpus is still a domain directory, and outlet names are mostly
            # their own domains, so the same matcher run corpus-wide recovers them.
            site, method = match_by_name(source, corpus, anchored=True), "corpus"

        if site is None:
            methods["unresolved"] += 1
            unresolved.append(source)
            continue
        if site == publisher and not count_own_outlet:
            # Unlinked and naming the outlet itself: the checker's own reasoning.
            methods["own_outlet"] += 1
            continue
        resolved.append(GoldSite(site, method, source))
        methods[method] += 1

    return resolved, methods, unresolved


def load_gold(
    data_dir: Path, *, keep_subdomains: bool, count_own_outlet: bool
) -> tuple[dict[str, list[GoldSite]], Counter, Counter]:
    """Build per-claim gold site sets from gt_evidence.json plus the articles."""
    gt = json.loads((data_dir / "gt_evidence.json").read_text())
    raw_claims = json.loads((data_dir / "claims.json").read_text())
    records = next(iter(raw_claims.values())) if isinstance(raw_claims, dict) else raw_claims
    claims = {str(c["id"]): c for c in records}

    articles = {
        cid: article_sites(claim.get("article_content") or "", keep_subdomains=keep_subdomains)
        for cid, claim in claims.items()
    }
    corpus: dict[str, str] = {}
    for per_claim in articles.values():
        corpus.update(per_claim)

    gold: dict[str, list[GoldSite]] = {}
    methods: Counter = Counter()
    unresolved: Counter = Counter()

    for claim_id, entry in gt.items():
        claim = claims.get(str(claim_id)) or {}
        review_url = claim.get("review_url") or ""
        blocked = normalize_url(review_url) if review_url else ""
        publisher = site_of(review_url, keep_www=False, keep_subdomains=keep_subdomains) or ""
        sites, claim_methods, misses = resolve_claim(
            entry.get("items") or [],
            claim.get("article_content") or "",
            blocked,
            publisher,
            corpus,
            keep_subdomains=keep_subdomains,
            count_own_outlet=count_own_outlet,
        )
        gold[str(claim_id)] = sites
        methods.update(claim_methods)
        unresolved.update(misses)

    return gold, methods, unresolved


def load_run(run_dir: Path, *, keep_subdomains: bool) -> tuple[RunSites, int]:
    """Read a run's traces into per-claim failed and scraped site sets."""
    run = RunSites()
    traces = 0
    for path in iter_traces(run_dir):
        try:
            trace = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        traces += 1
        claim_id = str((trace.get("claim") or {}).get("id") or "")
        if not claim_id:
            continue
        run.claims.add(claim_id)
        for _task_id, result in delegation_results(trace):
            errors = [e for e in (result.get("errors") or []) if isinstance(e, str)]
            failed = {
                match.group(1)
                for error in errors
                if (match := FAILURE_RE.search(error))
            }
            attempted = set(failed)
            for evidence in result.get("evidences") or []:
                source = evidence.get("source") if isinstance(evidence, dict) else None
                if isinstance(source, str) and source.startswith("http"):
                    attempted.add(source)
            for url in attempted:
                site = site_of(url, keep_www=False, keep_subdomains=keep_subdomains)
                if not site:
                    continue
                target = run.failed if url in failed else run.scraped
                target[claim_id].add(site)

        # Each worker agent's own trace rides along inside the parent, which is
        # where the pre-retrieval funnel lives: what search returned, and what the
        # source filter kept. Without it a gold site the pipeline never reached is
        # indistinguishable from one it saw and declined.
        for iteration in trace.get("iterations") or []:
            for task in iteration.get("delegated_tasks") or []:
                child = task.get("child_trace")
                if not isinstance(child, dict):
                    continue
                for step in child.get("iterations") or []:
                    for search in step.get("search_results") or []:
                        run.queries += 1
                        sources = search.get("sources") or []
                        if not sources:
                            run.empty_queries += 1
                        _collect(sources, run.candidates[claim_id], keep_subdomains)
                    for chosen in step.get("selected_sources") or []:
                        _collect(chosen.get("sources") or [], run.selected[claim_id], keep_subdomains)
    return run, traces


def _collect(sources: list[Any], into: set[str], keep_subdomains: bool) -> None:
    """Add every source's site to ``into``."""
    for source in sources:
        if not isinstance(source, dict):
            continue
        url = source.get("url") or source.get("reference")
        site = site_of(url, keep_www=False, keep_subdomains=keep_subdomains) if url else None
        if site:
            into.add(site)


def compare(gold: dict[str, list[GoldSite]], run: RunSites) -> tuple[Buckets, Counter, Counter]:
    """Bucket every (claim, gold site) pair by what retrieval did with it."""
    buckets = Buckets()
    harmed: Counter = Counter()
    reached: Counter = Counter()
    for claim_id, sites in gold.items():
        if claim_id not in run.claims:
            continue
        for site in {g.site for g in sites}:
            if site in run.failed.get(claim_id, set()):
                buckets.failed += 1
                harmed[site] += 1
            elif site in run.scraped.get(claim_id, set()):
                buckets.scraped += 1
                reached[site] += 1
            elif site in run.candidates.get(claim_id, set()) or site in run.selected.get(claim_id, set()):
                buckets.passed_over += 1
            else:
                buckets.never_surfaced += 1
    return buckets, harmed, reached


def enrichment(gold: dict[str, list[GoldSite]], run: RunSites) -> tuple[float, float, int, int]:
    """Failure rate on gold-cited sites against every other site in the run."""
    gold_sites = {g.site for sites in gold.values() for g in sites}
    gold_fail = gold_att = other_fail = other_att = 0
    for claim_id in set(run.failed) | set(run.scraped):
        for site in run.failed.get(claim_id, set()) | run.scraped.get(claim_id, set()):
            failed = site in run.failed.get(claim_id, set())
            if site in gold_sites:
                gold_att += 1
                gold_fail += failed
            else:
                other_att += 1
                other_fail += failed
    return (
        gold_fail / gold_att if gold_att else 0.0,
        other_fail / other_att if other_att else 0.0,
        gold_att,
        other_att,
    )


def report(
    buckets: Buckets,
    harmed: Counter,
    methods: Counter,
    unresolved: Counter,
    rates: tuple[float, float, int, int],
    *,
    traces: int,
    claims: int,
    covered: int,
    queries: int,
    empty_queries: int,
    top: int,
    show_unresolved: int,
) -> None:
    total_items = sum(methods.values())
    resolved = methods["url"] + methods["article"] + methods["alias"] + methods["corpus"]
    print(f"Gold sources over {claims} claims: {total_items} items")
    for method in ("url", "article", "alias", "corpus"):
        print(f"  resolved via {method:<8} {methods[method]:>5}  ({methods[method]/total_items:.1%})")
    print(f"  tool, not a page     {methods['tool']:>5}  ({methods['tool']/total_items:.1%})")
    print(f"  own outlet, unlinked {methods['own_outlet']:>5}  ({methods['own_outlet']/total_items:.1%})")
    print(f"  own fact-check page  {methods['blocked_review_url']:>5}")
    print(f"  unresolved           {methods['unresolved']:>5}  ({methods['unresolved']/total_items:.1%})")
    print(f"  → {resolved} of {total_items} resolved ({resolved/total_items:.1%})\n")

    total = buckets.total
    if not total:
        print("No gold-cited sites matched any claim in this run.")
        return
    print(f"(claim, gold site) pairs: {total}   run traces: {traces}   claims compared: {covered}")
    print(f"  never surfaced by search   {buckets.never_surfaced:>5}  {buckets.never_surfaced/total:>6.1%}")
    print(f"  surfaced, filter declined  {buckets.passed_over:>5}  {buckets.passed_over/total:>6.1%}")
    print(f"  attempted, scraped fine    {buckets.scraped:>5}  {buckets.scraped/total:>6.1%}")
    print(f"  attempted, scrape FAILED   {buckets.failed:>5}  {buckets.failed/total:>6.1%}")
    if queries:
        print(
            f"\n{queries} search queries issued, {empty_queries} returned nothing "
            f"({empty_queries/queries:.1%})"
        )
    print()

    gold_rate, other_rate, gold_att, other_att = rates
    print("Marginal view, over sites cited by gold anywhere in the dataset:")
    print(f"  failure rate, sites gold ever cites  {gold_rate:.1%}  (n={gold_att})")
    print(f"  failure rate, all other sites        {other_rate:.1%}  (n={other_att})")
    lift = gold_rate / other_rate if other_rate else float("nan")
    print(f"  enrichment: gold-cited sites fail {lift:.2f}x as often\n")

    if harmed and top:
        print(f"Gold-cited sites we failed on (top {top}):")
        width = max(len(s) for s, _ in harmed.most_common(top))
        for site, count in harmed.most_common(top):
            print(f"  {site.ljust(width)}  {count}")

    if show_unresolved and unresolved:
        print(f"\nMost common unresolved gold sources (top {show_unresolved}):")
        for source, count in unresolved.most_common(show_unresolved):
            print(f"  {count:>3}  {source[:90]}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare a run's scrape failures against the sources fact-checkers used.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("run_dir", type=Path, help="run output directory")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/veritas_2026_q1_with_fact_checks"),
        help="dataset directory holding gt_evidence.json and claims.json",
    )
    parser.add_argument("--top", type=int, default=20, help="how many harmed sites to list")
    parser.add_argument(
        "--show-unresolved", type=int, default=0, metavar="N", help="list the N most common misses"
    )
    parser.add_argument(
        "--keep-subdomains", action="store_true", help="group by full host instead of registered domain"
    )
    parser.add_argument(
        "--count-own-outlet",
        action="store_true",
        help="count unlinked sources naming the claim's own fact-checker as retrievable",
    )
    parser.add_argument("--csv", type=Path, default=None, help="write per-site rows here")
    parser.add_argument("--json", type=Path, default=None, help="write the full result here")
    args = parser.parse_args()

    if not args.run_dir.is_dir():
        parser.error(f"not a directory: {args.run_dir}")
    if not (args.data / "gt_evidence.json").is_file():
        parser.error(f"no gt_evidence.json under {args.data}")

    gold, methods, unresolved = load_gold(
        args.data,
        keep_subdomains=args.keep_subdomains,
        count_own_outlet=args.count_own_outlet,
    )
    run, traces = load_run(args.run_dir, keep_subdomains=args.keep_subdomains)
    if not traces:
        print(f"No traces found under {args.run_dir}", file=sys.stderr)
        return 1

    buckets, harmed, reached = compare(gold, run)
    rates = enrichment(gold, run)
    report(
        buckets,
        harmed,
        methods,
        unresolved,
        rates,
        traces=traces,
        claims=len(gold),
        covered=len(run.claims & set(gold)),
        queries=run.queries,
        empty_queries=run.empty_queries,
        top=args.top,
        show_unresolved=args.show_unresolved,
    )

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["site", "gold_claims_failed", "gold_claims_scraped"])
            for site in sorted(set(harmed) | set(reached), key=lambda s: -harmed[s]):
                writer.writerow([site, harmed[site], reached[site]])
        print(f"\nWrote {args.csv}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        gold_rate, other_rate, gold_att, other_att = rates
        args.json.write_text(
            json.dumps(
                {
                    "run_dir": str(args.run_dir),
                    "traces": traces,
                    "resolution": dict(methods),
                    "buckets": {
                        "never_surfaced": buckets.never_surfaced,
                        "surfaced_filter_declined": buckets.passed_over,
                        "scraped": buckets.scraped,
                        "failed": buckets.failed,
                    },
                    "queries": run.queries,
                    "empty_queries": run.empty_queries,
                    "failure_rate_gold_sites": round(gold_rate, 4),
                    "failure_rate_other_sites": round(other_rate, 4),
                    "gold_attempts": gold_att,
                    "other_attempts": other_att,
                    "harmed_sites": harmed.most_common(),
                    "unresolved_sources": unresolved.most_common(100),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        print(f"Wrote {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
