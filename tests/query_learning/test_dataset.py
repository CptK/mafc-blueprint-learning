"""Tests for corpus assembly: derived blocklist, boilerplate, deduplication.

These are the corpus-level decisions no single article can make, and each one
moves gold recall by percentage points if it goes wrong.
"""

from __future__ import annotations

from mafc.query_learning.dataset import (
    build_targets,
    collect_claims,
    factcheck_domains,
    split_by_year,
    summarize,
)
from mafc.query_learning.models import load_targets, save_targets


def _claim(cid, outlet, links, date="2025-03-01", lang="en"):
    body = " ".join(f"[src{i}]({url})" for i, url in enumerate(links))
    return {
        "id": cid,
        "text": f"claim {cid}",
        "language": lang,
        "date": date,
        "review_url": f"https://{outlet}/article/{cid}",
        "article_content": f"# title\n\n{body}\n",
        "media": [],
    }


def test_blocklist_is_derived_from_review_urls():
    claims = {"1": _claim(1, "factcheck.afp.com", []), "2": _claim(2, "snopes.com", [])}
    assert factcheck_domains(claims) == frozenset({"afp.com", "snopes.com"})


def test_peer_factcheck_is_excluded_not_counted():
    claims = {
        "1": _claim(1, "afp.com", ["https://who.int/a", "https://snopes.com/b"]),
        "2": _claim(2, "snopes.com", ["https://cdc.gov/c"]),
    }
    targets = build_targets(claims)
    assert [g.url for g in targets["1"].gold] == ["https://who.int/a"]
    assert targets["1"].excluded["factcheck"] == 1


def test_boilerplate_is_dropped_at_outlet_level():
    # A subscribe link on every article of a small outlet: under the global
    # threshold, over the outlet share.
    nav = "https://store.example.com/subscribe"
    claims = {str(i): _claim(i, "smallcheck.org", [nav, f"https://who.int/story{i}"]) for i in range(1, 9)}
    targets = build_targets(claims)
    assert all(t.dropped_boilerplate == 1 for t in targets.values())
    assert all(
        [g.url for g in t.gold] == [f"https://who.int/story{i}"] for i, t in enumerate(targets.values(), 1)
    )


def test_a_shared_real_source_survives_below_threshold():
    claims = {str(i): _claim(i, f"outlet{i}.org", ["https://who.int/shared"]) for i in range(1, 5)}
    targets = build_targets(claims)
    assert all(t.n_gold == 1 for t in targets.values())


def test_claims_deduplicate_across_dumps(tmp_path):
    import json

    for name in ("veritas_2025_q1_with_fact_checks", "veritas_2025_with_fact_checks"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "claims.json").write_text(
            json.dumps({"claims": [_claim(7, "afp.com", ["https://who.int/a"])]}), encoding="utf-8"
        )
    claims = collect_claims(sorted(tmp_path.iterdir()))
    assert list(claims) == ["7"]


def test_split_is_temporal():
    claims = {
        "1": _claim(1, "afp.com", ["https://who.int/a"], date="2024-05-01"),
        "2": _claim(2, "afp.com", ["https://who.int/b"], date="2026-02-01"),
    }
    splits = split_by_year(build_targets(claims), frozenset({"2026"}))
    assert splits == {"train": ["1"], "test": ["2"]}


def test_roundtrip_and_summary(tmp_path):
    claims = {"1": _claim(1, "afp.com", ["https://who.int/a", "https://cdc.gov/b"])}
    targets = build_targets(claims)
    path = tmp_path / "gold.json"
    save_targets(targets, path)
    reloaded = load_targets(path)
    assert reloaded["1"].gold_normalized() == {"who.int/a", "cdc.gov/b"}

    summary = summarize(targets)
    assert summary["claims"] == 1
    assert summary["gold_urls"] == 2
    assert summary["at_least"][2] == 1
