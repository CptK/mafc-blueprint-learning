# Learning to search

Train a query constructor whose reward is whether the search engine returns the
URLs a professional fact-checker actually cited.

Reward is exact URL match, deliberately. It needs no judge model, so it cannot
be gamed the way a semantic equivalence check can, and the gold set carries a
second signal for free: fact-checkers cite courts, journals, agencies and wire
services, so a policy fit to those URLs inherits their source selection.

## Stage 1, the corpus (this module)

`article_content` in the VeriTaS dumps is markdown with hyperlinks intact, so
the citation set is recoverable by parsing. No model calls, no network.

```
python scripts/query_learning/build_gold_urls.py
```

Writes to `data/query_learning/`:

| file | contents |
|---|---|
| `gold_urls.json` | claim id to `ClaimTargets`, the training corpus |
| `splits.json` | temporal split, 2024 and 2025 train against 2026 test |
| `factcheck_domains.json` | search-time blocklist derived from every `review_url` |
| `report.txt`, `summary.json` | coverage, exclusions, per-language breakdown |

Measured over 10,000 unique claims: 53,881 gold URLs, median 3 per claim, 86.3%
of claims with at least one and 60.2% with three or more.

Most links in an article are not retrieval targets, and `links.py` records why
each was dropped rather than dropping it quietly. Three exclusions matter.

* **Answer key.** The adjudicating outlet (`self`) and its peers (`factcheck`).
  Both have to be blocked at search time as well, since landing on somebody
  else's fact-check is the shortest path to reward and teaches nothing.
* **Archives.** 38,295 links, the largest recoverable pool. Wayback and the
  archive.today links that embed their original get unwrapped offline here, and
  56.4% of those turn out to be citable sources against 32.6% social. Applying
  that rate to the 36,181 unique archive URLs that stay opaque implies roughly
  20,000 further gold URLs, so resolving them is the single biggest available
  increase in corpus size. perma.cc alone holds 21,723 of them and needs an API
  key, since unauthenticated requests are rate limited by Cloudflare.
* **Social.** 31,711 links to the viral post itself. Real evidence for a human,
  and unreachable for a keyword engine that will never return one permalink.

Widen the target set with `--include social` rather than by editing the buckets.

## Stage 1b, archive resolution

```
python scripts/query_learning/resolve_archives.py --limit 200   # measure the yield
python scripts/query_learning/resolve_archives.py               # then the rest
python scripts/query_learning/build_gold_urls.py --resolved data/query_learning/archive_resolution.json
```

Resolves archive permalinks to the pages they captured and caches the result, so
the parser stays offline and a rebuild stays instant. ghostarchive.org and
mvau.lt expose the original in their HTML. The archive.today mirrors are declared
unsupported rather than half-attempted, which costs 11,511 URLs.

**perma.cc is currently blocked, and it is not a code problem.** The key in
`config/.env` is accepted, since `/v1/user/` returns 200. Cloudflare applies a
separate rule to `/v1/public/*` that ignores the key and answers 429 with
`Retry-After: 300`, and the plain `perma.cc/<guid>` page returns 403 to a full
browser header set. Both paths in, blocked. A preflight probe runs before the
corpus is loaded so a blocked attempt costs one second, and every sleep is capped
at 60s so a server asking for five minutes ends the run instead of holding the
process open. Retry later, ask perma.cc for a research allowance, or run it from
a different network. The cache makes every attempt resumable.

A resolved archive is classified on its target, so an archived Facebook post
stays `social` and never becomes a target no search engine can return.

## Stage 2, the ceiling

```
python scripts/query_learning/probe_reachability.py --claims 200 --max-gold 3
```

Four query arms per claim, ordered from oracle to realistic, each stripping away
information the policy would not have.

| arm | query | a hit means |
|---|---|---|
| `url` | the gold URL itself | the page is in the index at all |
| `slug` | words from the URL path | its own title finds it |
| `anchor` | the article's link text | the fact-checker's description finds it |
| `claim` | the claim, one query | today's naive policy finds it |

`url` minus `claim` is the headroom a query constructor could convert. Everything
below `url` is unreachable by any query and belongs out of the training set.

The `claim` arm also records whether the claim's own fact-check came back, which
measures how much work the domain blocklist has to do at training time.

Every query is cached on disk, so a rerun is free and an interrupted run resumes.
Budget roughly ten Serper calls per claim at `--max-gold 3`.

Two deliberate choices. The probe does not use `mafc.tools.web_search.SerperAPI`,
whose client keeps only the first result per domain and would discard the signal
being measured. And `gl`/`hl` follow the claim's language, since defaulting to
`us` suppresses exactly the local outlets a Hindi or Ukrainian claim cites.

## Stage 3, the policy (not built)

One shot, meaning the constructor sees the claim and emits `k` queries with no
chance to react to results. That removes the two-step shortcut of opening a
fact-check and copying its citation list. Score union recall over the `k` result
sets, which makes a duplicate query self-penalizing.

Single action plus immediate reward is a contextual bandit, so try prompt
optimization first, then rejection-sampling SFT on the queries that hit, and
reach for GRPO only if the gap justifies it.
