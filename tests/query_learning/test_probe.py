"""Tests for the reachability probe's query construction and scoring.

The probe's whole output is two recall numbers and the gap between them, so the
failures that matter are the silent ones: a query that quietly degenerates, or a
match that is credited on the wrong comparison.
"""

from __future__ import annotations

from mafc.query_learning.models import ClaimTargets, GoldUrl
from mafc.query_learning.probe import anchor_query, build_query, gl_for, score, slug_query


def _target(**kwargs) -> ClaimTargets:
    base = dict(
        claim_id="1",
        text="A video shows the president being arrested in Caracas",
        language="en",
        date="2026-01-08",
        review_url="https://factcheck.afp.com/doc.afp.com.922C363",
        has_media=True,
    )
    base.update(kwargs)
    return ClaimTargets(**base)  # type: ignore[arg-type]


def test_slug_drops_the_host_and_the_noise():
    slug = slug_query("https://www.reuters.com/world/europe/russia-struck-port-2024-01-05/")
    assert slug == "world europe russia struck port", "host, dates and separators are not title words"
    assert slug_query("https://example.com/") == "", "no path means no slug"


def test_generic_anchors_fall_back_to_the_claim():
    target = _target()
    # 22.9% of perma.cc anchors in the corpus are bare pointers like these.
    for anchor in ("here", "archived link", "ici", "2"):
        assert anchor_query(anchor, target).startswith("A video shows"), anchor
    assert anchor_query("Cambridge study on mRNA vaccines", target) == "Cambridge study on mRNA vaccines"


def test_empty_slug_falls_back_rather_than_searching_nothing():
    target = _target()
    query = build_query("slug", target, gold_url="https://example.com/")
    assert query.startswith("A video shows"), "an empty query would score a false miss"


def test_gl_follows_the_claim_language():
    assert gl_for("hi") == "in"
    assert gl_for("pt") == "br"
    assert gl_for("") == "us", "unknown languages fall back rather than fail"


def test_score_credits_the_right_url_and_records_rank():
    target = _target(gold=[GoldUrl("https://who.int/news/x", "who.int/news/x", "WHO", "who.int")])
    results = ["https://example.com/a", "https://www.who.int/news/x/?utm_source=t", "https://other.com/b"]
    outcome = score("url", target, results, "q", ["who.int/news/x"])
    assert outcome.hit
    assert outcome.ranks == {"who.int/news/x": 2}, "normalization must survive www and query strings"
    assert outcome.n_results == 3


def test_score_does_not_credit_an_unprobed_url():
    target = _target()
    outcome = score("url", target, ["https://who.int/news/x"], "q", ["cdc.gov/other"])
    assert not outcome.hit


def test_claim_arm_flags_the_fact_check_shortcut():
    target = _target()
    results = ["https://factcheck.afp.com/doc.afp.com.922C363", "https://who.int/news/x"]
    outcome = score("claim", target, results, "q", ["who.int/news/x"], frozenset({"snopes.com"}))
    assert outcome.leaked_factcheck, "the claim's own review URL came back first"
    assert outcome.hit, "leakage and a genuine hit are independent"

    peer = score("claim", target, ["https://www.snopes.com/x"], "q", [], frozenset({"snopes.com"}))
    assert peer.leaked_factcheck, "a peer fact-check is the same shortcut"


def test_url_arm_leakage_is_not_measured():
    # Only the claim arm mimics what a policy would issue, so only it can leak.
    target = _target()
    outcome = score("url", target, ["https://factcheck.afp.com/doc.afp.com.922C363"], "q", [])
    assert not outcome.leaked_factcheck
