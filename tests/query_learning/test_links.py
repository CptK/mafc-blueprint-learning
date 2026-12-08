"""Tests for recovering fact-checker citations from article markdown.

The invariants worth protecting are the ones that silently corrupt a reward
signal rather than crash: a truncated Wikipedia URL still looks like a URL, an
unrecognized peer fact-check still looks like a source, and an image embed still
looks like a citation. Each of those inflates or deflates gold recall without
raising anything.
"""

from __future__ import annotations

from mafc.query_learning.links import (
    classify,
    extract_links,
    host_of,
    registrable,
    unwrap_url,
)


def test_registrable_collapses_outlet_subdomains():
    # The self-exclusion depends on this: an outlet cites its own siblings often.
    assert registrable("factcheck.afp.com") == registrable("factcheckbangla.afp.com") == "afp.com"
    assert registrable("pmc.ncbi.nlm.nih.gov") == "nih.gov"
    assert registrable("www.bbc.co.uk") == "bbc.co.uk"
    assert registrable("g1.globo.com") == "globo.com"


def test_balanced_parentheses_survive():
    # A greedy `[^)]+` truncates this to `..._(disambiguation`, which then never
    # matches a search result.
    article = "see [the page](https://en.wikipedia.org/wiki/Mercury_(planet)) for detail"
    links = extract_links(article)
    assert [link.url for link in links] == ["https://en.wikipedia.org/wiki/Mercury_(planet)"]


def test_image_embeds_are_not_citations():
    article = "![banner](https://cdn.example.com/logo.png) and [a source](https://who.int/news/x)"
    urls = [link.url for link in extract_links(article)]
    assert urls == ["https://who.int/news/x"]


def test_wayback_unwraps_to_the_original():
    assert unwrap_url("https://web.archive.org/web/20240101120000/https://who.int/news/x") == (
        "https://who.int/news/x"
    )
    # Wayback also stores scheme-less originals.
    assert unwrap_url("https://web.archive.org/web/20240101id_/who.int/news/x") == "https://who.int/news/x"
    assert unwrap_url("https://archive.ph/newest/https://reuters.com/a") == "https://reuters.com/a"


def test_perma_cc_stays_opaque():
    # No offline unwrap exists, so it must stay in `archive` rather than become a
    # target no search engine can return.
    url = "https://perma.cc/AB12-CD34"
    assert unwrap_url(url) == url
    assert classify(url) == "archive"


def test_facebook_redirect_unwraps():
    wrapped = "https://l.facebook.com/l.php?u=https%3A%2F%2Fwho.int%2Fnews%2Fx&h=AT1"
    assert unwrap_url(wrapped) == "https://who.int/news/x"


def test_buckets():
    assert classify("https://who.int/news/x") == "candidate"
    assert classify("https://www.facebook.com/permalink/123") == "social"
    assert classify("https://bit.ly/3abc") == "shortener"
    assert classify("https://www.awesomescreenshot.com/image/1") == "util"
    assert classify("https://agencialupa.org/artigo") == "factcheck"
    assert classify("https://example.com/photo.jpg") == "image"
    assert classify("https://arxiv.org/abs/2401.00001.pdf") == "candidate", "a linked PDF is a source"


def test_self_and_peer_factchecks_are_separated():
    review = "https://factcheckbangla.afp.com/doc.afp.com.922C363"
    peers = frozenset({"snopes.com"})
    assert classify("https://factcheck.afp.com/other", review_host=host_of(review)) == "self"
    assert classify("https://www.snopes.com/x", factcheck_domains=peers) == "factcheck"


def test_malformed_host_is_rejected():
    # Seen in the corpus: anchor text leaks into the URL slot.
    assert classify("http://facebook%20post%20by%20the%20press%20wing/x") == "invalid"


def test_duplicates_collapse_on_normalized_form():
    article = "[a](https://www.who.int/news/x/) [b](http://who.int/news/x) [c](https://who.int/news/x?utm=1)"
    links = extract_links(article)
    assert len(links) == 1
    assert links[0].anchor == "a", "the first anchor is kept as the oracle query"


def test_malformed_authority_does_not_raise():
    # `urlsplit` raises "Invalid IPv6 URL" on these, and the corpus contains them.
    assert host_of("https://example.com:[80/a") == ""
    assert classify("https://example.com:[80/a") == "invalid"


def test_resolution_map_folds_archives_back_in():
    article = "[the study](https://perma.cc/AB12-CD34) and [a post](https://perma.cc/ZZ99-YY88)"
    resolved = {
        "https://perma.cc/AB12-CD34": "https://www.nature.com/articles/x",
        "https://perma.cc/ZZ99-YY88": "https://www.facebook.com/permalink/9",
    }
    links = {link.anchor: link for link in extract_links(article, resolved=resolved)}
    # A resolved archive is classified on its target, never on the archive host.
    assert links["the study"].url == "https://www.nature.com/articles/x"
    assert links["the study"].bucket == "candidate"
    assert links["a post"].bucket == "social", "an archived Facebook post is still a Facebook post"
    assert links["a post"].raw == "https://perma.cc/ZZ99-YY88", "the raw form stays auditable"


def test_unresolved_archives_are_unchanged():
    article = "[x](https://perma.cc/AB12-CD34)"
    links = extract_links(article, resolved={"https://perma.cc/OTHER": "https://who.int/a"})
    assert links[0].bucket == "archive"
