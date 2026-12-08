"""Article markdown -> classified outbound links.

`article_content` in the VeriTaS fact-check dumps is markdown with hyperlinks
intact, so the sources a fact-checker consulted can be recovered by parsing
rather than by asking a model. Measured over the 10,000 claims in
`data/veritas_*_with_fact_checks`: 18.9 markdown links per article, of which
roughly 6.4 per claim survive classification as citable sources.

Most links are not retrieval targets, and the buckets say why:

* `self` / `factcheck`  the adjudicating outlet and its peers. Both are answer
  key, and both have to be blocked at search time, not merely dropped here.
* `archive`  perma.cc and friends. 40,788 links, and the largest recoverable
  pool: wayback and archive.today embed the original URL, perma.cc does not.
* `social`  the viral post itself. Real evidence for a human, unreachable for a
  keyword search engine that will never return one specific permalink.
* `shortener`  resolvable to a real source by a later HTTP pass, unusable now.
* `image`  inline assets, mostly outlet furniture.

Nothing is discarded silently. Every link keeps its bucket so the accounting
survives into the dataset, and so a caller can widen the target set (counting
`social`, say) by changing one argument instead of this module.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from collections.abc import Mapping
from typing import Literal
from urllib.parse import parse_qs, unquote, urlsplit

from mafc.common.media_referent import normalize_url

Bucket = Literal[
    "candidate", "self", "factcheck", "archive", "social", "shortener", "image", "util", "invalid"
]
"""Why a link is or is not a retrieval target."""

CITABLE: frozenset[str] = frozenset(("candidate",))
"""Buckets counted as gold by default."""

# Second-level suffixes that are not registrable on their own, so `registrable`
# keeps three labels for them. Not the full public suffix list: this only has to
# separate outlets in the VeriTaS source mix.
_MULTI_SUFFIX: frozenset[str] = frozenset(
    (
        "co.uk",
        "org.uk",
        "gov.uk",
        "ac.uk",
        "me.uk",
        "co.jp",
        "ne.jp",
        "or.jp",
        "go.jp",
        "co.kr",
        "co.in",
        "net.in",
        "org.in",
        "gov.in",
        "ac.in",
        "co.za",
        "org.za",
        "gov.za",
        "com.au",
        "net.au",
        "org.au",
        "edu.au",
        "gov.au",
        "com.br",
        "org.br",
        "gov.br",
        "com.ar",
        "com.mx",
        "com.co",
        "com.pe",
        "com.ve",
        "com.uy",
        "com.ec",
        "com.bo",
        "com.tr",
        "com.pl",
        "com.ua",
        "com.ru",
        "com.cn",
        "com.tw",
        "com.hk",
        "com.sg",
        "com.my",
        "com.ph",
        "com.vn",
        "com.pk",
        "com.bd",
        "com.np",
        "com.ng",
        "com.gh",
        "com.eg",
        "com.sa",
        "com.lb",
        "com.es",
        "com.pt",
        "com.gr",
        "com.cy",
        "com.mt",
        "org.il",
        "co.il",
        "gov.il",
        "co.ke",
        "co.tz",
        "co.ug",
        "com.ni",
        "com.do",
    )
)

_EMBEDDING_ARCHIVES: frozenset[str] = frozenset(
    (
        "archive.org",
        "archive.ph",
        "archive.is",
        "archive.today",
        "archive.md",
        "archive.li",
        "archive.vn",
        "archive.fo",
        "mementoweb.org",
        "googleusercontent.com",
        "webpkgcache.com",
        "cachedview.nl",
        "megalodon.jp",
    )
)
"""Archive hosts whose URL contains the original URL, so it can be unwrapped offline."""

_OPAQUE_ARCHIVES: frozenset[str] = frozenset(("perma.cc", "ghostarchive.org", "mvau.lt"))
"""Archive hosts that need a network round trip to reveal the original."""

_SOCIAL: frozenset[str] = frozenset(
    (
        "facebook.com",
        "fb.com",
        "fb.watch",
        "fb.me",
        "instagram.com",
        "threads.net",
        "twitter.com",
        "x.com",
        "t.co",
        "tiktok.com",
        "telegram.me",
        "t.me",
        "tgstat.ru",
        "tgstat.com",
        "threads.com",
        "whatsapp.com",
        "youtube.com",
        "youtu.be",
        "vk.com",
        "ok.ru",
        "weibo.com",
        "linkedin.com",
        "lnkd.in",
        "reddit.com",
        "redd.it",
        "snapchat.com",
        "pinterest.com",
        "rumble.com",
        "bitchute.com",
        "odysee.com",
        "gab.com",
        "truthsocial.com",
        "bsky.app",
        "mastodon.social",
        "dailymotion.com",
        "twitch.tv",
        "kwai.com",
        "likee.video",
        "imgur.com",
        "9gag.com",
        "quora.com",
        "tumblr.com",
    )
)

_SHORTENER: frozenset[str] = frozenset(
    (
        "bit.ly",
        "bitly.com",
        "tinyurl.com",
        "goo.gl",
        "ow.ly",
        "buff.ly",
        "cutt.ly",
        "is.gd",
        "rb.gy",
        "shorturl.at",
        "dlvr.it",
        "trib.al",
        "wp.me",
        "s.id",
        "rebrand.ly",
        "shrtco.de",
        "tiny.cc",
        "doi.org",
        "flip.it",
        "apple.co",
        "amzn.to",
    )
)
"""Redirect hosts. Not gold yet, worth a resolution pass before training."""

_UTIL: frozenset[str] = frozenset(
    (
        "bing.com",
        "yandex.com",
        "yandex.ru",
        "duckduckgo.com",
        "baidu.com",
        "apps.apple.com",
        "itunes.apple.com",
        "play.google.com",
        "chrome.google.com",
        "addons.mozilla.org",
        "paypal.com",
        "patreon.com",
        "ifcncodeofprinciples.poynter.org",
    )
)

_TOOL: frozenset[str] = frozenset(
    (
        "awesomescreenshot.com",
        "prnt.sc",
        "gyazo.com",
        "snipboard.io",
        "imgbb.com",
        "ibb.co",
        "postimg.cc",
        "lightshot.cc",
        "hivemoderation.com",
        "thehive.ai",
        "hive.ai",
        "aiornot.com",
        "sightengine.com",
        "undetectable.ai",
        "gptzero.me",
        "illuminarty.ai",
        "aiimagedetector.org",
        "fakeimagedetector.com",
        "aiimagedetectors.net",
        "aidetectcontent.com",
        "aivideodetector.org",
        "detectvideo.ai",
        "hivedetect.ai",
        "photoshopdetector.com",
        "contentatscale.ai",
        "isitai.com",
        "wasitai.com",
        "deepware.ai",
        "invid-project.eu",
    )
)
"""Services the fact-checker ran, screenshots they took. Traces of the investigation
rather than sources, and no search query should be rewarded for finding them."""

_EXTRA_FACTCHECK: frozenset[str] = frozenset(
    (
        "agencialupa.org",
        "lupa.news",
        "lupa.com.ec",
        "lupa.bg",
        "mediabiasfactcheck.com",
        "logicallyfacts.com",
        "logically.ai",
        "misbar.com",
        "chequeado.com",
        "euvsdisinfo.eu",
        "disinfo.eu",
        "mythdetector.ge",
        "mythdetector.com",
        "factcheckinsights.org",
        "facta.news",
        "factcheck.kz",
        "stopfake.kz",
        "factcheck.kg",
        "factcheck.ge",
        "factcheck.ph",
        "newsguardrealitycheck.com",
        "weverify.eu",
        "defacto-observatoire.fr",
        "malaespinacheck.cl",
        "mimikama.org",
        "mimikama.at",
        "factcheckcyprus.org",
        "fatabyyano.net",
        "altnews.in",
        "boliviaverifica.bo",
        "dubawa.org",
        "checknews.fr",
        "leverificateur.net",
        "congocheck.net",
        "verificado.com.mx",
        "factchecklab.org",
        "factcheckhub.com",
        "litmus-factcheck.jp",
        "boombd.com",
        "factum.uy",
        "teyit.link",
        "elezafact.cd",
        "antidisinfo.net",
        "detector.media",
        "climatefactchecks.org",
        "verificaudio.ai",
        "factcheck.vlaanderen",
        "disinfodigest.pl",
        "veritecachee.fr",
        "snopes.com",
        "politifact.com",
        "fullfact.org",
        "factcheck.org",
        "leadstories.com",
        "checkyourfact.com",
        "truthorfiction.com",
        "africacheck.org",
    )
)
"""Fact-checking outlets that never appear in a `review_url`, so the derived
blocklist misses them. Peer fact-checks are answer key wherever they come from."""

_ASSET_HOSTS: frozenset[str] = frozenset(("dietpixels.net", "cloudinary.com", "imgix.net", "gravatar.com"))

# Deliberately excludes .pdf: a linked PDF is usually the primary document.
_ASSET_EXT = re.compile(
    r"\.(?:jpe?g|png|gif|webp|svg|bmp|ico|avif|mp4|m4v|mov|webm|avi|mp3|wav|css|js)$", re.I
)

# `(?<!!)` keeps image embeds out. The URL body allows one level of balanced
# parentheses so Wikipedia titles such as `/wiki/Foo_(bar)` survive intact.
_MD_LINK = re.compile(r"(?<!!)\[([^\]]*)\]\((\s*(?:[^()\s]|\([^()\s]*\))+\s*)\)")
_AUTOLINK = re.compile(r"<(https?://[^>\s]+)>")

_WAYBACK_PATH = re.compile(r"^/web/[^/]+/(.+)$", re.I)
_REDIRECT_PARAMS = ("u", "url", "q", "target")
_PARAM_REDIRECTORS: frozenset[str] = frozenset(
    ("l.facebook.com", "lm.facebook.com", "href.li", "out.reddit.com", "google.com", "news.url.google.com")
)


@dataclass(frozen=True)
class Link:
    """One outbound link, after unwrapping and classification."""

    url: str
    """The unwrapped target, ready to compare against a search result."""

    normalized: str
    """`host/path`, per `mafc.common.media_referent.normalize_url`."""

    anchor: str
    """Link text. Often the source's headline, which makes it the natural oracle query."""

    bucket: Bucket

    raw: str
    """As written in the article, kept so an unwrap can be audited."""


def _valid_host(host: str) -> bool:
    """Guard against malformed markdown where the anchor text lands in the host."""
    if not host or "%" in host or " " in host or "." not in host:
        return False
    tld = host.rsplit(".", 1)[-1]
    return len(tld) >= 2 and tld.isalpha()


def registrable(host: str) -> str:
    """Registrable domain, so `factcheck.afp.com` and `factcheckbangla.afp.com` match."""
    host = host.lower().strip(".")
    host = host.removeprefix("www.")
    labels = host.split(".")
    if len(labels) <= 2:
        return host
    if ".".join(labels[-2:]) in _MULTI_SUFFIX:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


def host_of(url: str) -> str:
    # urlsplit raises on malformed authorities ("Invalid IPv6 URL"), and the corpus
    # has them. A hostless string is classified `invalid` rather than crashing a run.
    try:
        host = urlsplit(url).netloc.lower()
    except ValueError:
        return ""
    host = host.split("@")[-1].split(":")[0]
    return host.removeprefix("www.")


def _unwrap_once(url: str) -> str:
    parts = urlsplit(url)
    host = host_of(url)
    domain = registrable(host)

    if domain in _EMBEDDING_ARCHIVES or host == "web.archive.org":
        inner = url.find("http", len(parts.scheme) + 3)
        if inner > 0:
            return unquote(url[inner:])
        # Wayback also stores scheme-less originals: /web/<ts>/example.com/path
        match = _WAYBACK_PATH.match(parts.path)
        if match and "." in match.group(1).split("/")[0]:
            return "https://" + unquote(match.group(1))

    if host in _PARAM_REDIRECTORS or domain == "googleusercontent.com":
        query = parse_qs(parts.query)
        for key in _REDIRECT_PARAMS:
            value = (query.get(key) or [""])[0]
            if value.startswith("http"):
                return unquote(value)

    return url


def unwrap_url(url: str, max_depth: int = 3) -> str:
    """Peel archive and redirect wrappers until the real target shows through.

    Offline only. perma.cc and the other opaque archives come back unchanged and
    stay in the `archive` bucket.
    """
    seen: set[str] = set()
    for _ in range(max_depth):
        if url in seen:
            break
        seen.add(url)
        nxt = _unwrap_once(url)
        if nxt == url:
            break
        url = nxt
    return url


def classify(url: str, *, review_host: str = "", factcheck_domains: frozenset[str] = frozenset()) -> Bucket:
    """Bucket a link. `url` is expected to be unwrapped already."""
    host = host_of(url)
    if not _valid_host(host):
        return "invalid"
    domain = registrable(host)

    if review_host and domain == registrable(review_host):
        return "self"
    if domain in factcheck_domains or domain in _EXTRA_FACTCHECK:
        return "factcheck"
    if domain in _OPAQUE_ARCHIVES or domain in _EMBEDDING_ARCHIVES or host == "web.archive.org":
        return "archive"
    if domain in _SOCIAL:
        return "social"
    if domain in _SHORTENER or host == "news.google.com":
        return "shortener"
    if domain in _TOOL:
        return "util"
    if domain in _UTIL or host in _UTIL or (domain == "google.com" and host != "news.google.com"):
        return "util"
    if domain in _ASSET_HOSTS or host.startswith("cdn") or _ASSET_EXT.search(urlsplit(url).path):
        return "image"
    return "candidate"


def extract_links(
    article: str,
    *,
    review_url: str = "",
    factcheck_domains: frozenset[str] = frozenset(),
    resolved: Mapping[str, str] | None = None,
) -> list[Link]:
    """Parse one article's markdown into unwrapped, classified, deduplicated links.

    Deduplication is on the normalized form, keeping the first anchor seen, so a
    source cited twice counts once.

    `resolved` maps an opaque archive URL to the original it captured, as produced
    by `mafc.query_learning.archives`. It is applied after the offline unwrap, so
    a perma.cc link becomes its target and is then classified on the target's own
    merits: an archived Facebook post is still `social`.
    """
    review_host = host_of(review_url) if review_url else ""
    found: dict[str, Link] = {}

    raw_links: list[tuple[str, str]] = [(a, u.strip()) for a, u in _MD_LINK.findall(article)]
    raw_links += [("", u) for u in _AUTOLINK.findall(article)]

    for anchor, raw in raw_links:
        if not raw.lower().startswith(("http://", "https://")):
            continue
        url = unwrap_url(raw)
        if resolved:
            original = resolved.get(raw) or resolved.get(url)
            if original:
                url = unwrap_url(original)
        normalized = normalize_url(url)
        if not normalized or normalized in found:
            continue
        found[normalized] = Link(
            url=url,
            normalized=normalized,
            anchor=" ".join(anchor.split()),
            bucket=classify(url, review_host=review_host, factcheck_domains=factcheck_domains),
            raw=raw,
        )
    return list(found.values())
