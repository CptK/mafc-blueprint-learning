"""Per-claim retrieval targets, and their on-disk form.

One record per claim: what the agent is given (claim text, language, date,
whether media is attached) and what it has to surface (the fact-checker's cited
URLs). The excluded-link tally rides along because a claim with five gold URLs
and a claim with five gold URLs plus thirty archive links are different training
items, and only the tally shows it.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

from mafc.query_learning.links import Bucket, Link


@dataclass
class GoldUrl:
    """One URL the fact-checker cited, as a retrieval target."""

    url: str
    normalized: str
    """Match key: `host/path`. Compare search results on this, never on the raw string."""

    anchor: str
    """Link text from the article, usually the source headline. The oracle query."""

    domain: str

    @classmethod
    def from_link(cls, link: Link) -> GoldUrl:
        from mafc.query_learning.links import registrable, host_of

        return cls(
            url=link.url,
            normalized=link.normalized,
            anchor=link.anchor,
            domain=registrable(host_of(link.url)),
        )


@dataclass
class ClaimTargets:
    """Everything one training item needs."""

    claim_id: str
    text: str
    language: str
    date: str
    review_url: str
    """The adjudicating article. Blocked from search at train time, never a target."""

    has_media: bool
    """Text alone is a weak query seed for these, worth reporting separately."""

    gold: list[GoldUrl] = field(default_factory=list)
    excluded: dict[str, int] = field(default_factory=dict)
    """Bucket -> count of links dropped, so coverage loss stays inspectable."""

    dropped_boilerplate: int = 0
    """Candidate links removed as outlet furniture rather than evidence."""

    @property
    def n_gold(self) -> int:
        return len(self.gold)

    @property
    def year(self) -> str:
        return self.date[:4]

    def gold_normalized(self) -> set[str]:
        return {g.normalized for g in self.gold}


def targets_to_dict(target: ClaimTargets) -> dict:
    return dataclasses.asdict(target)


def targets_from_dict(raw: dict) -> ClaimTargets:
    gold = [GoldUrl(**g) for g in raw.get("gold", [])]
    return ClaimTargets(
        claim_id=str(raw["claim_id"]),
        text=raw.get("text", ""),
        language=raw.get("language", ""),
        date=raw.get("date", ""),
        review_url=raw.get("review_url", ""),
        has_media=bool(raw.get("has_media", False)),
        gold=gold,
        excluded=dict(raw.get("excluded", {})),
        dropped_boilerplate=int(raw.get("dropped_boilerplate", 0)),
    )


def save_targets(targets: dict[str, ClaimTargets], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {cid: targets_to_dict(t) for cid, t in sorted(targets.items())}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_targets(path: Path) -> dict[str, ClaimTargets]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {cid: targets_from_dict(item) for cid, item in raw.items()}


__all__ = [
    "Bucket",
    "ClaimTargets",
    "GoldUrl",
    "load_targets",
    "save_targets",
    "targets_from_dict",
    "targets_to_dict",
]
