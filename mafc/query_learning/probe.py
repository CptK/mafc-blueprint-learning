"""Measure what the search engine can return at all, before training anything.

A query-construction policy can only be rewarded for URLs the engine is willing
to surface. Gold that no query reaches is not a training signal, it is noise with
a gradient, so the ceiling has to be measured first.

Four arms, ordered from oracle to realistic. Each one strips away information the
policy would not have:

| arm      | query                       | what a hit means |
|----------|-----------------------------|------------------|
| `url`    | the gold URL itself         | the page is in the index at all |
| `slug`   | words from the URL path     | its own title finds it |
| `anchor` | the article's link text     | the fact-checker's description finds it |
| `claim`  | the claim, one query        | today's naive policy finds it |

The two gaps are the whole result. `url` minus `claim` is the headroom a query
constructor could convert. Everything below `url` is unreachable by any query and
belongs out of the training set.

The `claim` arm doubles as a leak measurement. It records whether the claim's own
fact-check came back, which is the shortcut a reward on URL matching would teach
a policy to take, and therefore how much the domain blocklist has to carry.

Deliberately not built on `mafc.tools.web_search.SerperAPI`: that client keeps
only the first result per domain, which is exactly the signal being measured here.
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import requests

from mafc.common.logger import logger
from mafc.common.media_referent import normalize_url
from mafc.query_learning.links import host_of, registrable
from mafc.query_learning.models import ClaimTargets

Arm = Literal["url", "slug", "anchor", "claim"]
ARMS: tuple[Arm, ...] = ("url", "slug", "anchor", "claim")
CLAIM_LEVEL: frozenset[str] = frozenset(("claim",))
"""Arms that issue one query per claim rather than one per gold URL."""

_SERPER_SEARCH = "https://google.serper.dev/search"
_SERPER_TIMEOUT = (3, 30)

# Country code per language, so a Hindi claim is searched the way its reader would
# search it. Serper defaults to `us`, which suppresses local outlets.
_GL_BY_LANGUAGE: dict[str, str] = {
    "en": "us",
    "es": "es",
    "hi": "in",
    "uk": "ua",
    "pt": "br",
    "de": "de",
    "fr": "fr",
    "ar": "eg",
    "ru": "ru",
    "el": "gr",
    "tr": "tr",
    "ta": "in",
    "pl": "pl",
    "hr": "hr",
    "nl": "nl",
    "it": "it",
    "id": "id",
    "th": "th",
    "ko": "kr",
    "ja": "jp",
    "bn": "bd",
    "sr": "rs",
    "bg": "bg",
    "ro": "ro",
    "cs": "cz",
    "sk": "sk",
    "fi": "fi",
    "sv": "se",
    "ms": "my",
    "my": "mm",
    "ka": "ge",
    "fa": "ir",
    "he": "il",
    "sq": "al",
    "mk": "mk",
}

_SLUG_SPLIT = re.compile(r"[-_/+.]+")
_SLUG_NOISE = re.compile(r"^(?:\d+|index|html?|php|amp|story|article|news|p|a|en|de|es|fr)$", re.I)
_GENERIC_ANCHOR = re.compile(
    r"^(?:here|archived?(?:\s+link)?|link|url|this|read more|ici|aqui|aquí|hier|\d+|[a-z])$", re.I
)


@dataclass
class QueryTask:
    """One query to issue, and what it will be scored against."""

    arm: Arm
    claim_id: str
    query: str
    probed: list[str]
    gl: str
    hl: str


@dataclass
class ArmOutcome:
    """One query and what it did or did not surface."""

    arm: Arm
    claim_id: str
    query: str
    n_results: int
    found: list[str] = field(default_factory=list)
    """Normalized gold URLs that appeared, in result order."""

    ranks: dict[str, int] = field(default_factory=dict)
    """Normalized gold URL -> 1-based position, for the ones found."""

    probed: list[str] = field(default_factory=list)
    """Normalized gold URLs this query was scored against."""

    leaked_factcheck: bool = False
    """A result was the claim's own review URL or another fact-checking outlet."""

    @property
    def hit(self) -> bool:
        return bool(self.found)


def gl_for(language: str) -> str:
    return _GL_BY_LANGUAGE.get((language or "").lower()[:2], "us")


def slug_query(url: str) -> str:
    """Words from the URL path, as a stand-in for the page title.

    The anchor text is an unreliable oracle: the corpus is full of `here` and
    `archived link`. A slug is free and usually headline-derived.
    """
    from urllib.parse import urlsplit

    try:
        path = urlsplit(url).path
    except ValueError:
        return ""
    parts = [p for p in _SLUG_SPLIT.split(path) if p and not _SLUG_NOISE.match(p)]
    words = [p for p in parts if len(p) > 2][:12]
    return " ".join(words)


def anchor_query(anchor: str, target: ClaimTargets) -> str:
    """The article's link text, backed by claim words when the anchor says nothing."""
    anchor = anchor.strip()
    if not anchor or _GENERIC_ANCHOR.match(anchor):
        return " ".join(target.text.split()[:24])
    return anchor


def claim_query(target: ClaimTargets, max_words: int = 32) -> str:
    return " ".join(target.text.split()[:max_words])


def build_query(arm: Arm, target: ClaimTargets, gold_url: str = "", anchor: str = "") -> str:
    if arm == "url":
        return gold_url
    if arm == "slug":
        return slug_query(gold_url) or " ".join(target.text.split()[:24])
    if arm == "anchor":
        return anchor_query(anchor, target)
    return claim_query(target)


class SerperProbe:
    """Thin Serper client with an on-disk cache, so a rerun costs nothing."""

    def __init__(
        self,
        api_key: str,
        cache_path: Path,
        *,
        num: int = 10,
        min_interval: float = 0.0,
        timeout: tuple[float, float] = _SERPER_TIMEOUT,
    ) -> None:
        self.api_key = api_key
        self.cache_path = Path(cache_path)
        self.num = num
        self.min_interval = min_interval
        self.timeout = timeout
        self._local = threading.local()
        self._lock = threading.Lock()
        self.cache: dict[str, list[str]] = self._load_cache()
        self.calls = 0
        self._last_call = 0.0

    @property
    def session(self) -> requests.Session:
        """One session per thread. Sharing a single one across a pool is not safe."""
        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            self._local.session = session
        return session

    def _load_cache(self) -> dict[str, list[str]]:
        if not self.cache_path.exists():
            return {}
        cached: dict[str, list[str]] = json.loads(self.cache_path.read_text(encoding="utf-8"))
        return cached

    def save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            snapshot = dict(self.cache)
        self.cache_path.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")

    def search_is_cached(self, query: str, gl: str, hl: str) -> bool:
        with self._lock:
            return f"{gl}|{hl}|{self.num}|{query}" in self.cache

    def search(self, query: str, gl: str, hl: str) -> list[str]:
        """Result URLs in rank order. Cached on the full request shape."""
        key = f"{gl}|{hl}|{self.num}|{query}"
        with self._lock:
            cached = self.cache.get(key)
        if cached is not None:
            return cached

        if self.min_interval:
            with self._lock:
                gap = time.monotonic() - self._last_call
                self._last_call = time.monotonic() + max(0.0, self.min_interval - gap)
            if gap < self.min_interval:
                time.sleep(self.min_interval - gap)
        payload: dict[str, str | int] = {"q": query, "num": self.num, "gl": gl, "hl": hl}
        try:
            response = self.session.post(
                _SERPER_SEARCH,
                headers={"X-API-KEY": self.api_key, "Content-Type": "application/json"},
                json=payload,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            logger.warning(f"serper failed for {query[:60]!r}: {exc}")
            return []
        with self._lock:
            self.calls += 1
        if response.status_code != 200:
            logger.warning(f"serper HTTP {response.status_code} for {query[:60]!r}")
            return []
        organic = response.json().get("organic") or []
        urls = [item["link"] for item in organic if item.get("link")]
        with self._lock:
            self.cache[key] = urls
        return urls


def score(
    arm: Arm,
    target: ClaimTargets,
    results: list[str],
    query: str,
    probed: list[str],
    factcheck_domains: frozenset[str] = frozenset(),
) -> ArmOutcome:
    """Match results against the gold URLs this query was meant to surface."""
    wanted = set(probed)
    outcome = ArmOutcome(
        arm=arm, claim_id=target.claim_id, query=query, n_results=len(results), probed=probed
    )
    review = normalize_url(target.review_url) if target.review_url else ""
    for rank, url in enumerate(results, start=1):
        normalized = normalize_url(url)
        if normalized in wanted and normalized not in outcome.ranks:
            outcome.found.append(normalized)
            outcome.ranks[normalized] = rank
        if arm == "claim" and not outcome.leaked_factcheck:
            domain = registrable(host_of(url))
            if (review and normalized == review) or domain in factcheck_domains:
                outcome.leaked_factcheck = True
    return outcome


def plan_queries(target: ClaimTargets, arms: tuple[Arm, ...], max_gold: int) -> list[QueryTask]:
    """Every query one claim needs, issued by nobody yet.

    Planning ahead of execution is what lets the whole corpus run through a thread
    pool: the url arm is 53,881 independent lookups, and serially that is 19.5 hours.
    """
    gold = target.gold[:max_gold]
    if not gold:
        return []
    probed = [g.normalized for g in gold]
    gl, hl = gl_for(target.language), (target.language or "en")[:2]

    tasks: list[QueryTask] = []
    for arm in arms:
        if arm in CLAIM_LEVEL:
            tasks.append(QueryTask(arm, target.claim_id, build_query(arm, target), probed, gl, hl))
            continue
        for item in gold:
            query = build_query(arm, target, gold_url=item.url, anchor=item.anchor)
            if query.strip():
                tasks.append(QueryTask(arm, target.claim_id, query, [item.normalized], gl, hl))
    return tasks
