"""Resolve archive permalinks back to the URL they captured.

Archive links are the largest recoverable pool in the corpus: 36,181 unique URLs
that no offline unwrap can open, against 53,881 gold URLs already extracted. Of
the archive links that *do* unwrap offline, 56.4% turn out to be citable sources,
so resolving the rest is worth a network pass.

Each host needs its own resolver and they are not equally cooperative.

* **perma.cc** publishes a read API. It holds 21,723 of the unique URLs and is
  the reason this module exists. The endpoint sits behind a Cloudflare rate limit
  that is stricter than the API's own, so the client backs off on 429 and treats
  a sustained block as a reason to pause rather than to fail.
* **ghostarchive.org, mvau.lt** expose the original in the page HTML.
* **archive.today** and its mirrors have neither an API nor tolerance for
  automation. They are declared unsupported here rather than half-attempted, so
  the cache records why instead of accumulating failures.

Results are cached per URL, terminal outcomes are never retried, and the cache is
the artifact: `build_gold_urls.py --resolved` consumes it and stays offline.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import requests

from mafc.common.logger import logger
from mafc.query_learning.links import host_of, registrable

Status = Literal["ok", "notfound", "unsupported", "error"]
TERMINAL: frozenset[str] = frozenset(("ok", "notfound", "unsupported"))
"""Outcomes worth caching. `error` is transient and gets retried on the next run."""

PERMA_API = "https://api.perma.cc/v1/public/archives/{guid}/"
_PERMA_GUID = re.compile(r"^/([A-Za-z0-9-]{4,})/?$")

HTML_HOSTS: frozenset[str] = frozenset(("ghostarchive.org", "mvau.lt"))
UNSUPPORTED_HOSTS: frozenset[str] = frozenset(
    ("archive.ph", "archive.is", "archive.today", "archive.md", "archive.li", "archive.vn")
)
SUPPORTED_HOSTS: frozenset[str] = frozenset(("perma.cc",)) | HTML_HOSTS

# ghostarchive and mvau.lt both render the original as a plain anchor in the header.
_HTML_ORIGINAL = re.compile(
    r'(?:id=["\']?(?:originalurl|url)["\']?[^>]*href|rel=["\']original["\'][^>]*href)=["\']([^"\']+)["\']',
    re.I,
)
_OG_URL = re.compile(r'<meta[^>]+property=["\']og:url["\'][^>]+content=["\'](https?://[^"\']+)["\']', re.I)


@dataclass
class Resolution:
    """One archive URL's outcome. `url` is the original when `status` is ok."""

    status: Status
    url: str | None = None
    title: str | None = None
    note: str | None = None


def perma_guid(url: str) -> str | None:
    from urllib.parse import urlsplit

    try:
        match = _PERMA_GUID.match(urlsplit(url).path)
    except ValueError:
        return None
    return match.group(1) if match else None


class ArchiveResolver:
    """Rate-limited, backing-off resolver. One instance per run, holds the session."""

    def __init__(
        self,
        perma_api_key: str | None = None,
        *,
        min_interval: float = 2.0,
        max_retries: int = 5,
        timeout: float = 30.0,
        max_backoff: float = 60.0,
    ) -> None:
        self.perma_api_key = perma_api_key
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.timeout = timeout
        self.max_backoff = max_backoff
        """Ceiling on any single sleep. A server asking for an hour is telling you to
        stop and come back, not to hold the process open for an hour."""
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "mafc-query-learning/0.1 (research; contact via repo)"
        self._last_call = 0.0
        self.blocked_streak = 0
        """Consecutive rate-limit responses. The caller can stop on a sustained block."""

    def _wait(self) -> None:
        gap = time.monotonic() - self._last_call
        if gap < self.min_interval:
            time.sleep(self.min_interval - gap)
        self._last_call = time.monotonic()

    def _get(self, url: str, headers: dict[str, str] | None = None) -> requests.Response | None:
        """GET with exponential backoff on 429. None means the retries ran out."""
        delay = self.min_interval
        for attempt in range(self.max_retries):
            self._wait()
            try:
                response = self.session.get(url, headers=headers or {}, timeout=self.timeout)
            except requests.RequestException as exc:
                logger.warning(f"{url}: {exc}")
                delay *= 2
                time.sleep(delay)
                continue
            if response.status_code == 429:
                self.blocked_streak += 1
                retry_after = response.headers.get("Retry-After") or ""
                asked = float(retry_after) if retry_after.isdigit() else delay * 2
                if asked > self.max_backoff:
                    logger.warning(f"server asked for {asked:.0f}s, past the {self.max_backoff:.0f}s ceiling")
                    self.blocked_streak = max(self.blocked_streak, self.max_retries)
                    return None
                delay = asked
                logger.info(f"rate limited, sleeping {delay:.0f}s (attempt {attempt + 1})")
                time.sleep(delay)
                continue
            self.blocked_streak = 0
            return response
        return None

    def preflight(self) -> tuple[bool, str]:
        """One cheap probe before a long run.

        Cloudflare rate limits `/v1/public/*` independently of the API key, and a
        block persists for far longer than any backoff schedule is worth waiting
        out. Learning that in one request beats learning it 155 seconds per URL
        into a 21,723-URL job.
        """
        headers = {"Accept": "application/json"}
        if self.perma_api_key:
            headers["Authorization"] = f"ApiKey {self.perma_api_key}"
        try:
            self._wait()
            response = self.session.get(
                PERMA_API.format(guid="PROBE-0000"), headers=headers, timeout=self.timeout
            )
        except requests.RequestException as exc:
            return False, f"{type(exc).__name__}: {exc}"
        if response.status_code == 429:
            return False, "Cloudflare is rate limiting /v1/public (error 1015); try again later"
        # 404 is the healthy answer for a GUID that does not exist.
        if response.status_code in (200, 404):
            return True, f"HTTP {response.status_code}"
        return False, f"HTTP {response.status_code}"

    def resolve(self, url: str) -> Resolution:
        domain = registrable(host_of(url))
        if domain in UNSUPPORTED_HOSTS:
            return Resolution("unsupported", note="no API and hostile to automation")
        if domain == "perma.cc":
            return self._resolve_perma(url)
        if domain in HTML_HOSTS:
            return self._resolve_html(url)
        return Resolution("unsupported", note=f"no resolver for {domain}")

    def _resolve_perma(self, url: str) -> Resolution:
        guid = perma_guid(url)
        if not guid:
            return Resolution("notfound", note="no GUID in path")
        headers = {"Accept": "application/json"}
        if self.perma_api_key:
            headers["Authorization"] = f"ApiKey {self.perma_api_key}"
        response = self._get(PERMA_API.format(guid=guid), headers)
        if response is None:
            return Resolution("error", note="rate limited past max retries")
        if response.status_code == 404:
            return Resolution("notfound", note="archive is private or deleted")
        if response.status_code != 200:
            return Resolution("error", note=f"HTTP {response.status_code}")
        try:
            payload = response.json()
        except ValueError:
            return Resolution("error", note="non-JSON response")
        original = payload.get("url")
        if not original:
            return Resolution("notfound", note="no url field")
        return Resolution("ok", url=original, title=payload.get("title"))

    def _resolve_html(self, url: str) -> Resolution:
        response = self._get(url)
        if response is None:
            return Resolution("error", note="rate limited past max retries")
        if response.status_code == 404:
            return Resolution("notfound")
        if response.status_code != 200:
            return Resolution("error", note=f"HTTP {response.status_code}")
        body = response.text[:200_000]
        for pattern in (_HTML_ORIGINAL, _OG_URL):
            match = pattern.search(body)
            if match and match.group(1).startswith("http"):
                candidate = match.group(1)
                if registrable(host_of(candidate)) != registrable(host_of(url)):
                    return Resolution("ok", url=candidate)
        return Resolution("notfound", note="original not found in HTML")


def load_cache(path: Path) -> dict[str, Resolution]:
    if not Path(path).exists():
        return {}
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {url: Resolution(**item) for url, item in raw.items()}


def save_cache(cache: dict[str, Resolution], path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {url: asdict(res) for url, res in sorted(cache.items())}
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def resolution_map(cache: dict[str, Resolution]) -> dict[str, str]:
    """Archive URL -> original URL, for the successful entries only."""
    return {url: res.url for url, res in cache.items() if res.status == "ok" and res.url}
