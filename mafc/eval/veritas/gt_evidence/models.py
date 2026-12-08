"""Data model for evidence extracted from a fact-check article.

The ground-truth-evidence ablation replaces the retrieval pipeline with the
evidence a human fact-checker actually found, so the extracted representation
mirrors what retrieval would have produced: a set of source-attributed findings.

The fact-checker's own rating of the claim is kept in a separate field rather
than mixed into the findings, so it can be withheld from the judge. That split
is what makes the ablation measure evidence rather than verdict transcription.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Relevance = Literal["supports_claim", "refutes_claim", "context"]
"""Direction of a finding with respect to the claim as stated."""

Aspect = Literal["text", "media_authenticity", "media_context"]
"""Which VeriTaS integrity component a finding bears on.

VeriTaS integrity combines textual veracity, media authenticity, and media
contextualization, so findings are tagged to make coverage of the three
inspectable — a run can be right overall while systematically missing one.
"""

VALID_RELEVANCE: frozenset[str] = frozenset(("supports_claim", "refutes_claim", "context"))
VALID_ASPECT: frozenset[str] = frozenset(("text", "media_authenticity", "media_context"))


@dataclass
class GroundTruthItem:
    """One source-attributed finding lifted from a fact-check article."""

    source: str
    """Where the finding came from, as named in the article.

    A URL when the article gives one, otherwise the outlet, institution, or
    person credited (e.g. 'Getty Images', 'Nigerian Police spokesperson').
    Falls back to the fact-check outlet itself for unattributed findings.
    """

    finding: str
    """The concrete factual finding, stated without the article's overall rating."""

    relevance: Relevance = "context"
    aspect: Aspect = "text"


@dataclass
class GroundTruthEvidence:
    """Everything extracted from one article, for one claim."""

    claim_id: str
    items: list[GroundTruthItem] = field(default_factory=list)

    verdict_summary: str = ""
    """The fact-checker's own conclusion, 1-2 sentences.

    Stored separately from ``items`` and withheld from the judge in the
    ``evidence_only`` mode; see ``mafc.eval.veritas.gt_evidence.assembly``.
    """

    rectified: bool = False
    """The dataset claim is a corrected restatement; the article debunks the original."""

    notes: str | None = None

    def items_for_aspect(self, aspect: str) -> list[GroundTruthItem]:
        return [item for item in self.items if item.aspect == aspect]


def evidence_to_dict(evidence: GroundTruthEvidence) -> dict:
    return dataclasses.asdict(evidence)


def evidence_from_dict(claim_id: str, raw: dict) -> GroundTruthEvidence:
    items = []
    for item in raw.get("items") or []:
        try:
            # Normalized on load as well as at extraction: an out-of-vocabulary
            # aspect would silently skew the coverage histogram that tells you
            # whether the evidence set covers all three integrity components.
            relevance = item.get("relevance", "context")
            aspect = item.get("aspect", "text")
            items.append(
                GroundTruthItem(
                    source=str(item["source"]),
                    finding=str(item["finding"]),
                    relevance=relevance if relevance in VALID_RELEVANCE else "context",
                    aspect=aspect if aspect in VALID_ASPECT else "text",
                )
            )
        except (KeyError, TypeError):
            continue
    return GroundTruthEvidence(
        claim_id=claim_id,
        items=items,
        verdict_summary=raw.get("verdict_summary") or "",
        rectified=bool(raw.get("rectified")),
        notes=raw.get("notes"),
    )


def load_gt_evidence(path: Path) -> dict[str, GroundTruthEvidence]:
    """Load ``{claim_id: GroundTruthEvidence}``. Returns {} when the file is absent."""
    if not path.exists():
        return {}
    with open(path) as f:
        raw: dict[str, dict] = json.load(f)
    return {claim_id: evidence_from_dict(claim_id, d) for claim_id, d in raw.items()}


def save_gt_evidence(evidence: dict[str, GroundTruthEvidence], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {claim_id: evidence_to_dict(e) for claim_id, e in sorted(evidence.items())}
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    tmp.replace(path)  # atomic: a crash mid-write must not truncate a long extraction run
