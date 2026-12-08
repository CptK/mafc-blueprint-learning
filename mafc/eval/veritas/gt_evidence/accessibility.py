"""Which gold findings the pipeline was allowed to find at all.

The gold-evidence recall number has a bias baked into it. A human fact-checker
works after the claim spread and may cite anything, including their own phone
call to a spokesperson made that morning. The pipeline is held to a strict
cutoff (``mafc/tools/web_search/serper.py``): only results provably published
*before* the claim date survive. Recall measured against the full gold set
therefore charges retrieval for findings no cutoff-respecting run could reach.

This module labels each gold finding so recall can be recomputed over the
reachable subset. Two independent fields, because they answer different
questions and conflating them was the temptation worth resisting:

``origin``    — how the fact-checker came by the finding. Descriptive.
``reachable`` — could an equivalent finding have been established from material
                publicly available on the web *before* the claim date?

``reachable`` deliberately models the temporal constraint and nothing else. It
does not ask whether search would have surfaced the page, whether the domain is
crawlable, or whether the pipeline owns the right tool. Those are retrieval
quality questions, already measured by the recall figure this correction feeds
into; folding them in here would make the corrected number unfalsifiable.

The two fields cross in both off-diagonal directions, which is why neither alone
would do:

* A reverse-image-search record is ``factchecker_generated`` yet usually
  ``reachable`` — the original photo page it points at has been public for years.
* A news article published the day after the claim is ``post_claim_publication``
  yet usually ``reachable`` — it restates a fact that was already on the record,
  and the fact-checker merely cited the most convenient write-up of it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from mafc.common.logger import logger
from mafc.common.modeling.message import Message, MessageRole
from mafc.common.modeling.model import Model
from mafc.common.modeling.prompt import Prompt
from mafc.eval.veritas.gt_evidence.extractor import strip_media_tokens
from mafc.eval.veritas.gt_evidence.models import GroundTruthEvidence
from mafc.utils.parsing import extract_json_object, strip_json_fences, try_parse_with_repair

SCHEMA_VERSION = 2
"""Bumped when the labelling criteria change.

v1 described the cutoff to the model as "the claim date". The model read that as
the date the claim first circulated and labelled anything touching the claim, its
event, or its spread as ``unreachable``. The cutoff is in fact the fact-check's
own publication date, a median of three days later in 2026 Q1, so most of that
material was on the public web well before it. The audit's own sanity check
caught this: recall on supposedly unreachable findings came back at 36.9%, against
49.5% on reachable ones, and a hand review of the overlap found five labelling
errors of exactly this shape in six cases. Cached v1 labels are dropped rather
than mixed with v2.
"""

Origin = Literal[
    "pre_existing_public",
    "post_claim_publication",
    "factchecker_generated",
    "unknown",
]
"""How the fact-checker obtained the finding.

``pre_existing_public``    — an already-published page, document, post, or record
                             that existed before the claim date.
``post_claim_publication`` — a published source that appeared on or after the
                             claim date, the fact-check article itself included.
``factchecker_generated``  — the fact-checker made it: outreach to a person or
                             institution, an in-house forensic tool run, their own
                             reverse image search, their own geolocation work.
``unknown``                — the article does not say enough to tell.
"""

Reachable = Literal["reachable", "unreachable", "unclear"]
"""Whether the finding was establishable from pre-cutoff public material.

``unclear`` is a real answer, not a parse failure. Reports carry it as its own
bucket rather than folding it into either side, so the corrected recall can be
bracketed instead of point-estimated on a guess.
"""

ORIGINS: tuple[str, ...] = (
    "pre_existing_public",
    "post_claim_publication",
    "factchecker_generated",
    "unknown",
)
REACHABLE_VALUES: tuple[str, ...] = ("reachable", "unreachable", "unclear")


@dataclass
class ItemAccessibility:
    """Accessibility labels for one gold finding."""

    origin: Origin = "unknown"
    reachable: Reachable = "unclear"
    rationale: str = ""
    """One clause on why, for spot-checking. Not used in any aggregate."""


@dataclass
class ClaimAccessibility:
    """Labels for one claim's gold findings, index-aligned with its ``items``."""

    claim_id: str
    items: list[ItemAccessibility] = field(default_factory=list)

    def aligns_with(self, gt: GroundTruthEvidence) -> bool:
        """Whether these labels still describe ``gt``'s findings.

        Labels are joined to gold findings by position, so a re-extraction that
        changes the finding count silently re-points every label at the wrong
        finding. Callers check this and drop the claim rather than aggregate
        over a scrambled join.
        """
        return len(self.items) == len(gt.items)


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You audit fact-checking evidence for an automated-fact-checking research project.

An automated pipeline is being scored on how much of a human fact-checker's evidence it \
managed to find. The pipeline runs under a hard rule: it may only use web sources provably \
published STRICTLY BEFORE a CUTOFF DATE. The human fact-checker had no such restriction. \
Some of their evidence was therefore never available to the pipeline, and scoring the \
pipeline for missing it would be unfair.

READ THIS FIRST — WHAT THE CUTOFF DATE IS. It is the date the FACT-CHECK WAS PUBLISHED, \
not the date the claim first appeared. Those are different, usually by several days. A \
claim goes viral, journalists cover the event, and only then does the fact-checker publish. \
Everything published in that window is BEFORE the cutoff and fully available to the \
pipeline.

This is the single most common mistake in this task. A finding about the event the claim \
concerns, about the claim's own viral spread, or even a rival outlet's earlier debunk of \
the same claim is very often REACHABLE, because all of it was published in the days between \
the claim appearing and the fact-check going out. Do not reason "this is about the claim, \
therefore it postdates the claim, therefore it is unreachable." Ask only one question: was \
this on the public web before the CUTOFF DATE?

Your job is to label each of the fact-checker's findings on two independent axes.

AXIS 1 — ORIGIN. Where the finding came from.

  "pre_existing_public"    An already-published page, document, post, database record, \
photo, or video that existed on the open web before the cutoff date.

  "post_claim_publication" A published source that first appeared ON or AFTER the cutoff \
date. The fact-check article itself is always this.

  "factchecker_generated"  The fact-checker produced it themselves: contacting a person \
or institution for a statement, running a forensic or AI-detection tool, running their own \
reverse image search, doing their own geolocation, comparing frames by eye.

  "unknown"                The article does not say enough to tell.

AXIS 2 — REACHABLE. Could an equivalent finding have been established from material that \
was publicly available on the web BEFORE THE CUTOFF DATE?

  "reachable"   Yes. The underlying fact was on the public record before the cutoff, \
whoever the fact-checker happened to cite for it.

  "unreachable" No. The information did not exist in public form before the cutoff date, so \
no amount of searching pre-cutoff sources could have produced it.

  "unclear"     Genuinely cannot be determined from the article.

THE TWO AXES ARE INDEPENDENT, and the off-diagonal cases are the ones that matter most:

* A reverse image search is "factchecker_generated", but the original photograph it \
locates has usually been online for years. Origin "factchecker_generated", reachable \
"reachable". The tool run is not the evidence; the pre-existing photo is.

* News coverage of the underlying event, published after the claim went viral but before \
the fact-check: "pre_existing_public" and "reachable". This is the normal case, not the \
exception.

* Another fact-checking outlet's debunk of the same claim, published before this \
fact-check: "pre_existing_public" and "reachable". Rival outlets are often days faster.

* A description of the claim's own circulation ("a video shared by X on 28 March claims \
Y") is "reachable" whenever the posts and the coverage of them predate the cutoff, which \
is usually the case. Only the spread that happened after the fact-check went out is \
unreachable.

* A spokesperson's statement given to the fact-checker, a fresh denial obtained by email, \
an expert opinion written for this article: "factchecker_generated" and "unreachable". \
These did not exist in public before the fact-checker created them.

  BUT judge the FACT here too, exactly as for a late citation. When the article shows the \
same fact was already public before the cutoff — another outlet reported it, the register \
already said it, a rival fact-check had established it — the finding is "reachable" even \
though this particular statement was solicited. The solicitation was a confirmation of \
something already findable, not the only route to it.

* A forensic tool run (AI-detection score, error level analysis, metadata read) on the \
claim's OWN media is "factchecker_generated" and "reachable" — the media is the claim's \
own attachment and predates the cutoff, so the analysis was available to anyone.

The only findings that are genuinely unreachable are those whose information did not exist \
publicly anywhere before the cutoff: private correspondence, statements solicited by this \
fact-checker, the fact-checker's own unpublished analysis of non-public material, and \
events that had not yet happened.

Judge conservatively in one specific direction: when a fact was on the public record before \
the cutoff, say "reachable" even if the cited source is later. Over-labelling findings \
"unreachable" inflates the pipeline's corrected score, which is the exact error this audit \
exists to prevent.\
"""

_USER_TEMPLATE = """\
---CLAIM UNDER INVESTIGATION---
{claim_text}
---END CLAIM---

CUTOFF DATE: {claim_date}
This is the date the fact-check was published. The pipeline may use any source published
strictly before it, including coverage of the event and earlier debunks by other outlets.
The claim itself, and the event it concerns, generally predate this date by several days.

---FACT-CHECK ARTICLE---
{article_content}
---END ARTICLE---

---FINDINGS TO LABEL---
{findings_block}
---END FINDINGS---

Return a JSON object:

{{
  "items": [
    {{
      "index": int,          // index of the finding, from the list above
      "origin": "pre_existing_public" | "post_claim_publication" | "factchecker_generated" | "unknown",
      "reachable": "reachable" | "unreachable" | "unclear",
      "rationale": string    // one short clause, max 15 words
    }}
  ]
  // Exactly one entry per finding, in order.
}}

Return only the JSON object, no additional text.\
"""

_REPAIR_PROMPT = """\
The previous response was not valid JSON. Return only a valid JSON object matching the \
required schema, with no additional text.\
"""


def format_findings(gt: GroundTruthEvidence) -> str:
    return "\n".join(
        f"[{i}] ({strip_media_tokens(item.source)}) {strip_media_tokens(item.finding)}"
        for i, item in enumerate(gt.items)
    )


def _parse(claim_id: str, n_items: int):
    def parse(text: str) -> ClaimAccessibility | None:
        try:
            raw = json.loads(extract_json_object(strip_json_fences(text)))
        except (json.JSONDecodeError, ValueError):
            return None
        if not isinstance(raw, dict):
            return None

        items = [ItemAccessibility() for _ in range(n_items)]
        seen = False
        for entry in raw.get("items") or []:
            if not isinstance(entry, dict):
                continue
            idx = entry.get("index")
            if not isinstance(idx, int) or not 0 <= idx < n_items:
                continue
            origin = entry.get("origin")
            reachable = entry.get("reachable")
            items[idx] = ItemAccessibility(
                # Out-of-vocabulary values fall back to the abstention buckets rather
                # than to a substantive label: a hallucinated category must not land
                # in "reachable" and quietly enlarge the denominator recall is
                # corrected against.
                origin=origin if origin in ORIGINS else "unknown",
                reachable=reachable if reachable in REACHABLE_VALUES else "unclear",
                rationale=str(entry.get("rationale") or "")[:200],
            )
            seen = True

        if not seen and n_items:
            return None  # nothing usable came back — worth retrying
        return ClaimAccessibility(claim_id=claim_id, items=items)

    return parse


class AccessibilityScorer:
    """Labels one claim's gold findings for pre-cutoff accessibility."""

    def __init__(self, model: Model):
        self.model = model

    def score(
        self,
        claim_id: str,
        claim_text: str,
        claim_date: str,
        article_content: str,
        gt: GroundTruthEvidence,
    ) -> ClaimAccessibility | None:
        """Return labels for every finding, or None if unparseable after repair.

        The article is passed in full: provenance lives in its prose ("AFP contacted
        the ministry, which said…"), not in the extracted findings, so labelling from
        the findings alone would push most of the set into ``unknown``.
        """
        if not gt.items:
            return ClaimAccessibility(claim_id=claim_id, items=[])

        prompt = _USER_TEMPLATE.format(
            claim_text=claim_text,
            claim_date=claim_date or "unknown",
            article_content=strip_media_tokens(article_content),
            findings_block=format_findings(gt),
        )
        messages = [
            Message(role=MessageRole.SYSTEM, content=Prompt(text=_SYSTEM_PROMPT)),
            Message(role=MessageRole.USER, content=Prompt(text=prompt)),
        ]
        raw_text = self.model.generate(messages).text.strip()
        result, _ = try_parse_with_repair(
            response_text=raw_text,
            parse_fn=_parse(claim_id, len(gt.items)),
            model=self.model,
            repair_prompt_prefix=_REPAIR_PROMPT,
        )
        if result is None:
            logger.warning(f"[access claim={claim_id}] unparseable after repair: {raw_text[-200:]!r}")
        return result


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def accessibility_to_dict(a: ClaimAccessibility) -> dict:
    return {
        "claim_id": a.claim_id,
        "items": [{"origin": i.origin, "reachable": i.reachable, "rationale": i.rationale} for i in a.items],
    }


def accessibility_from_dict(claim_id: str, raw: dict) -> ClaimAccessibility:
    items = []
    for entry in raw.get("items") or []:
        if not isinstance(entry, dict):
            continue
        origin = entry.get("origin")
        reachable = entry.get("reachable")
        items.append(
            ItemAccessibility(
                origin=origin if origin in ORIGINS else "unknown",
                reachable=reachable if reachable in REACHABLE_VALUES else "unclear",
                rationale=str(entry.get("rationale") or ""),
            )
        )
    return ClaimAccessibility(claim_id=claim_id, items=items)


def load_accessibility(path: Path) -> dict[str, ClaimAccessibility]:
    """Load cached labels, discarding any written under an older schema."""
    if not path.exists():
        return {}
    with open(path) as f:
        raw = json.load(f)
    if not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA_VERSION:
        logger.warning(
            f"[access] {path} was written under schema "
            f"v{raw.get('schema_version', '?') if isinstance(raw, dict) else '?'} "
            f"!= v{SCHEMA_VERSION}; recomputing from scratch."
        )
        return {}
    return {cid: accessibility_from_dict(cid, d) for cid, d in (raw.get("claims") or {}).items()}


def save_accessibility(labels: dict[str, ClaimAccessibility], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "claims": {cid: accessibility_to_dict(a) for cid, a in sorted(labels.items())},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    tmp.replace(path)
