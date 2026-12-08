#!/usr/bin/env python3
"""Rank the websites that failed to scrape in a finished run.

    python scripts/scrape_failures.py out/example-run
    python scripts/scrape_failures.py out/example-run --min-attempts 5 --sort rate
    python scripts/scrape_failures.py out/example-run --csv out/scrape_failures.csv

Walks every ``*.fact_check_trace.json`` under the given directory and counts, per
site, how many retrieval attempts were made and how many of them failed. Sites are
reduced to their host, so ``abc.com/x/y`` and ``abc.com/z`` both count as ``abc.com``
(``www.`` is dropped; use ``--keep-www`` and ``--keep-subdomains`` to change that).

Where the numbers come from: each ``delegation_completed`` event carries the worker
agent's ``evidences`` (one per source the agent actually tried to read) and its
``errors``. A scrape failure is an error of the form "Failed to retrieve content
from <url>", emitted when the retriever handed back no content and only the
search-engine snippet was left. One attempt is one (trace, task, url) triple, so the
same URL retried under two different tasks counts twice, and the duplicate copies of
each error that also live in ``iterations[].new_errors`` and ``summary.errors`` are
ignored.

The footer also reports how many search queries came back with nothing, split by
whether the query used an exact phrase. That bounds the scraping story: a page search
never returned cannot be scraped at all, however good the retriever gets.

Caveat on the denominator: a source that scraped fine but yielded nothing relevant
produces no evidence entry, so it is invisible here. Attempt counts are therefore a
slight undercount and failure rates a slight overcount; the failure counts themselves
are exact.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlsplit

FAILURE_RE = re.compile(r"Failed to retrieve content from (\S+)")

# Multi-label public suffixes common enough in this corpus to matter when
# --keep-subdomains is off; anything else falls back to the last two labels.
_TWO_LABEL_SUFFIXES = {
    "co.uk", "org.uk", "gov.uk", "ac.uk", "co.jp", "or.jp", "ne.jp", "co.in",
    "co.za", "com.au", "net.au", "org.au", "com.br", "com.mx", "com.ar",
    "com.tr", "com.pk", "com.ng", "com.sg", "com.hk", "com.tw", "com.ua",
    "co.kr", "co.nz", "co.il", "co.id", "com.cn", "org.cn", "gov.in", "nic.in",
}


@dataclass
class SiteStats:
    attempts: int = 0
    failures: int = 0
    failed_urls: Counter = field(default_factory=Counter)

    @property
    def rate(self) -> float:
        return self.failures / self.attempts if self.attempts else 0.0


def iter_traces(run_dir: Path) -> Iterator[Path]:
    """Yield every fact-check trace under ``run_dir``, in stable order."""
    yield from sorted(run_dir.rglob("*.fact_check_trace.json"))


def site_of(url: str, *, keep_www: bool, keep_subdomains: bool) -> str | None:
    """Reduce a URL to the site name used for grouping, or None if unusable."""
    url = url.strip().strip(".,;:'\"()[]<>")
    if not url:
        return None
    split = urlsplit(url if "//" in url else f"//{url}")
    host = (split.hostname or "").lower()
    if not host:
        return None
    if not keep_www and host.startswith("www."):
        host = host[4:]
    if not keep_subdomains:
        labels = host.split(".")
        if len(labels) > 2:
            tail = ".".join(labels[-2:])
            host = ".".join(labels[-3:]) if tail in _TWO_LABEL_SUFFIXES else tail
    return host or None


def delegation_results(trace: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield (task_id, agent result) for every completed delegation in a trace.

    Only ``delegation_completed`` events are read: the same errors are restated in
    ``iterations[].new_errors``, ``summary.errors`` and standalone ``error`` events,
    and counting those too would multiply every failure by three or four.
    """
    for event in trace.get("events") or []:
        if event.get("event_type") != "delegation_completed":
            continue
        payload = event.get("payload") or {}
        result = payload.get("result")
        if isinstance(result, dict):
            yield str(payload.get("task_id") or ""), result


def collect(
    run_dir: Path, *, keep_www: bool, keep_subdomains: bool
) -> tuple[dict[str, SiteStats], dict[str, int]]:
    """Tally attempts and failures per site across every trace in the run."""
    stats: dict[str, SiteStats] = {}
    totals = Counter()

    for trace_path in iter_traces(run_dir):
        try:
            trace = json.loads(trace_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            print(f"warning: skipping unreadable trace {trace_path}: {exc}", file=sys.stderr)
            totals["unreadable_traces"] += 1
            continue
        totals["traces"] += 1

        for _task_id, result in delegation_results(trace):
            errors = [e for e in (result.get("errors") or []) if isinstance(e, str)]
            failed: set[str] = set()
            for error in errors:
                match = FAILURE_RE.search(error)
                if match:
                    failed.add(match.group(1))
                elif error.startswith("Batch retrieval failed"):
                    # The whole batch died before per-URL attribution existed.
                    totals["batch_failures"] += 1

            attempted = set(failed)
            for evidence in result.get("evidences") or []:
                source = evidence.get("source") if isinstance(evidence, dict) else None
                if isinstance(source, str) and source.startswith("http"):
                    attempted.add(source)

            for url in attempted:
                site = site_of(url, keep_www=keep_www, keep_subdomains=keep_subdomains)
                if site is None:
                    totals["unparsable_urls"] += 1
                    continue
                entry = stats.setdefault(site, SiteStats())
                entry.attempts += 1
                totals["attempts"] += 1

                if url in failed:
                    entry.failures += 1
                    entry.failed_urls[url] += 1
                    totals["failures"] += 1
            totals["tasks"] += 1

        count_queries(trace, totals)

    return stats, dict(totals)


def count_queries(trace: dict[str, Any], totals: Counter) -> None:
    """Tally search queries and how many came back with nothing.

    A scrape can only fail on a page search actually returned, so the share of
    queries yielding zero sources bounds what any scraping fix can reach. The
    numbers come from the worker agents' own traces, which are stored inside the
    parent at ``iterations[].delegated_tasks[].child_trace`` rather than written as
    separate files.
    """
    for iteration in trace.get("iterations") or []:
        for task in iteration.get("delegated_tasks") or []:
            child = task.get("child_trace")
            if not isinstance(child, dict):
                continue
            for step in child.get("iterations") or []:
                for search in step.get("search_results") or []:
                    totals["queries"] += 1
                    if not (search.get("sources") or []):
                        totals["empty_queries"] += 1
                    if '"' in (search.get("query_text") or ""):
                        totals["quoted_queries"] += 1
                        if not (search.get("sources") or []):
                            totals["quoted_empty"] += 1


def ranked(
    stats: dict[str, SiteStats], *, sort: str, min_attempts: int, top: int | None
) -> list[tuple[str, SiteStats]]:
    rows = [(site, s) for site, s in stats.items() if s.failures and s.attempts >= min_attempts]
    if sort == "rate":
        rows.sort(key=lambda kv: (-kv[1].rate, -kv[1].failures, kv[0]))
    else:
        rows.sort(key=lambda kv: (-kv[1].failures, -kv[1].rate, kv[0]))
    return rows[:top] if top else rows


def print_table(rows: list[tuple[str, SiteStats]], totals: dict[str, int], show_urls: int) -> None:
    if not rows:
        print("No scrape failures found.")
        return

    width = max(len(site) for site, _ in rows)
    header = f"{'site'.ljust(width)}  {'failed':>6}  {'attempts':>8}  {'rate':>6}"
    print(header)
    print("-" * len(header))
    for site, s in rows:
        print(f"{site.ljust(width)}  {s.failures:>6}  {s.attempts:>8}  {s.rate:>5.0%}")
        for url, count in s.failed_urls.most_common(show_urls):
            print(f"{' ' * width}    {count}x {url}")

    print()
    attempts, failures = totals.get("attempts", 0), totals.get("failures", 0)
    overall = failures / attempts if attempts else 0.0
    print(
        f"{failures} failed of {attempts} attempts ({overall:.1%}) "
        f"across {totals.get('traces', 0)} traces, {len(rows)} failing sites shown."
    )

    queries = totals.get("queries", 0)
    if queries:
        empty, quoted, quoted_empty = (
            totals.get("empty_queries", 0),
            totals.get("quoted_queries", 0),
            totals.get("quoted_empty", 0),
        )
        print(f"{empty} of {queries} search queries returned nothing ({empty/queries:.1%}).")
        if quoted:
            rest = queries - quoted
            rest_empty = empty - quoted_empty
            print(
                f"  exact-phrase queries {quoted_empty}/{quoted} empty ({quoted_empty/quoted:.1%}) "
                f"against {rest_empty}/{rest} ({rest_empty/rest:.1%}) for the rest"
                if rest
                else f"  exact-phrase queries {quoted_empty}/{quoted} empty"
            )
    if totals.get("batch_failures"):
        print(
            f"{totals['batch_failures']} batch retrieval failure(s) had no URL attached "
            "and are not counted per site."
        )
    if totals.get("unparsable_urls"):
        print(f"{totals['unparsable_urls']} source(s) had no parsable host.")
    if totals.get("unreadable_traces"):
        print(f"{totals['unreadable_traces']} trace file(s) could not be read.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rank websites by how often they failed to scrape in a run.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("run_dir", type=Path, help="run output directory (searched recursively)")
    parser.add_argument(
        "--sort", choices=("failures", "rate"), default="failures", help="ordering (default: failures)"
    )
    parser.add_argument(
        "--min-attempts", type=int, default=1, help="hide sites with fewer attempts (default: 1)"
    )
    parser.add_argument("--top", type=int, default=None, help="show only the first N sites")
    parser.add_argument(
        "--show-urls", type=int, default=0, metavar="N", help="list the N most-failed URLs per site"
    )
    parser.add_argument("--keep-www", action="store_true", help="do not strip a leading www.")
    parser.add_argument(
        "--keep-subdomains", action="store_true", help="group by full host instead of registered domain"
    )
    parser.add_argument("--csv", type=Path, default=None, help="also write the table to this CSV file")
    parser.add_argument("--json", type=Path, default=None, help="also write the table to this JSON file")
    args = parser.parse_args()

    if not args.run_dir.is_dir():
        parser.error(f"not a directory: {args.run_dir}")

    stats, totals = collect(
        args.run_dir, keep_www=args.keep_www, keep_subdomains=args.keep_subdomains
    )
    if not totals.get("traces"):
        print(f"No *.fact_check_trace.json files found under {args.run_dir}", file=sys.stderr)
        return 1

    rows = ranked(stats, sort=args.sort, min_attempts=args.min_attempts, top=args.top)
    print_table(rows, totals, args.show_urls)

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["site", "failures", "attempts", "failure_rate"])
            for site, s in rows:
                writer.writerow([site, s.failures, s.attempts, f"{s.rate:.4f}"])
        print(f"Wrote {args.csv}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "run_dir": str(args.run_dir),
            "totals": totals,
            "sites": [
                {
                    "site": site,
                    "failures": s.failures,
                    "attempts": s.attempts,
                    "failure_rate": round(s.rate, 4),
                    "failed_urls": s.failed_urls.most_common(),
                }
                for site, s in rows
            ],
        }
        args.json.write_text(json.dumps(payload, indent=2))
        print(f"Wrote {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
