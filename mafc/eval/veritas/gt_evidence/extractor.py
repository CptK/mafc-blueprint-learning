"""LLM extraction of source-attributed findings from a fact-check article.

Distinct from ``mafc.learning.article_analyzer``, which reads articles to learn
*investigative process* for blueprint synthesis. This module reads them for
*evidence content*, in the shape the judge normally receives from retrieval, and
deliberately isolates the fact-checker's own rating so it can be withheld.
"""

from __future__ import annotations

import json
import re

from mafc.common.logger import logger
from mafc.common.modeling.message import Message, MessageRole
from mafc.common.modeling.model import Model
from mafc.common.modeling.prompt import Prompt
from mafc.eval.veritas.gt_evidence.models import (
    VALID_ASPECT,
    VALID_RELEVANCE,
    GroundTruthEvidence,
    GroundTruthItem,
)
from mafc.utils.parsing import extract_json_object, strip_json_fences, try_parse_with_repair

_MEDIA_TOKEN_RE = re.compile(r"<(?:image|video):[^>]+>")

_SYSTEM_PROMPT = """\
You are an evidence extraction system supporting misinformation research.

You are given a fact-check article and the specific claim it investigates. Your job is to \
recover the EVIDENCE the fact-checker gathered, as a set of source-attributed findings — \
the same shape a retrieval pipeline would produce if it had searched perfectly.

Two rules govern everything you write:

1. FINDINGS ARE FACTS, NOT RATINGS. Each finding states something concrete that was \
observed, located, measured, or confirmed. Never write the fact-checker's overall rating \
of the claim into a finding ("this is false", "the claim is misleading", "our verdict is \
partly true"). The rating goes in `verdict_summary`, and nowhere else.

   Concrete observations about media ARE findings and must be kept, even when they are \
decisive: "the original photograph shows no handcuffs; the circulating version adds them", \
"error-level analysis shows inconsistent compression around the face", "the video was \
uploaded to YouTube in 2019, four years before the event". Report what was found; let \
someone else decide what it means.

2. ONLY WHAT THE ARTICLE SUPPORTS. Do not invent sources, dates, or findings. If the \
article credits a finding to no one in particular, attribute it to the fact-checking outlet.\
"""

_RECTIFICATION_NOTE = """\

IMPORTANT — this claim was rectified. The claim above is a CORRECTED restatement, and the \
article debunks the ORIGINAL false version, which was:

    "{original_claim}"

The article's evidence still applies, but its direction is inverted relative to the claim \
above: evidence the article uses to refute the original claim generally SUPPORTS the \
corrected claim. Set each finding's `relevance` with respect to the corrected claim as \
stated at the top, not the original. Write `verdict_summary` about the corrected claim too.\
"""

_USER_PROMPT_TEMPLATE = """\
---CLAIM UNDER INVESTIGATION---
{claim_text}
---END CLAIM---

---FACT-CHECK ARTICLE---
{article_content}
---END ARTICLE---

The article may cover several claims or a broader topic. Extract only evidence bearing on \
the specific claim above; ignore passages about other claims.

The article may be in any language. Write all output in English.
{rectification_note}
Return a JSON object with these fields:

{{
  "items": [
    {{
      "source": string,
      // Where this finding came from, as named in the article. Prefer a URL when the
      // article gives one. Otherwise name the outlet, institution, database, or role
      // credited — "Getty Images", "AFP photographer Sammy Heu", "Nigerian Police
      // spokesperson", "YouTube channel 'Ghana News'". If the article credits no one,
      // use the fact-checking outlet's own name.

      "finding": string,
      // One concrete factual finding, in one or two sentences. Self-contained: a reader
      // who has not seen the article must be able to understand it. No overall rating.

      "relevance": "supports_claim" | "refutes_claim" | "context",
      // Direction with respect to the claim AS STATED above. Use "context" for findings
      // that inform without pointing either way (background, provenance, chronology).

      "aspect": "text" | "media_authenticity" | "media_context"
      // What the finding bears on:
      //   "text"               — the factual assertion the claim makes
      //   "media_authenticity" — whether the image/video is manipulated, synthetic, or genuine
      //   "media_context"      — whether genuine media is presented in its true context
      //                          (right footage, wrong event / place / date)
    }},
    ...
  ],
  // Every distinct finding, ordered as the article presents them. Split compound
  // findings into separate items. Aim for completeness over brevity — this is the
  // evidence set a perfect investigation would have retrieved.

  "verdict_summary": string,
  // The fact-checker's own conclusion about the claim, in 1-2 sentences, INCLUDING their
  // rating. This is the one place a rating belongs. Written about the claim as stated above.

  "notes": null | string
  // Anything ambiguous: article covers the claim only partially, evidence is inconclusive,
  // the article contradicts itself, the claim is not actually addressed. Otherwise null.
}}

Return only the JSON object, no additional text.\
"""

_REPAIR_PROMPT = """\
The previous response was not valid JSON. Return only a valid JSON object matching the \
required schema, with no additional text.\
"""


def strip_media_tokens(text: str) -> str:
    """Remove ``<image:...>`` / ``<video:...>`` scraping artifacts from article text.

    Fact-check sites are scraped with these tokens embedded, but they reference no
    registered media item, so ``Prompt`` (a MultimodalSequence) raises on construction.
    """
    return _MEDIA_TOKEN_RE.sub("", text)


def _parse(claim_id: str, rectified: bool):
    """Build a parser bound to the claim being extracted."""

    def parse(text: str) -> GroundTruthEvidence | None:
        try:
            raw = json.loads(extract_json_object(strip_json_fences(text)))
        except (json.JSONDecodeError, ValueError):
            return None
        if not isinstance(raw, dict):
            return None

        items: list[GroundTruthItem] = []
        for entry in raw.get("items") or []:
            if not isinstance(entry, dict):
                continue
            source = str(entry.get("source") or "").strip()
            finding = str(entry.get("finding") or "").strip()
            if not finding:
                continue  # a finding-less item carries nothing the judge can use
            relevance = entry.get("relevance", "context")
            aspect = entry.get("aspect", "text")
            items.append(
                GroundTruthItem(
                    source=source or "fact-check article",
                    finding=finding,
                    relevance=relevance if relevance in VALID_RELEVANCE else "context",
                    aspect=aspect if aspect in VALID_ASPECT else "text",
                )
            )

        # Zero findings is a legitimate outcome, not a parse failure. Some scraped
        # "articles" are navigation templates or paywall stubs carrying no fact-check
        # content, and the model correctly reports an empty list with a note saying so.
        # Retrying those just spends three calls reaching the same answer. Callers tell
        # the two apart by None (unparseable, worth retrying) vs. empty items, and step 2
        # skips empty extractions rather than judging on nothing.
        return GroundTruthEvidence(
            claim_id=claim_id,
            items=items,
            verdict_summary=str(raw.get("verdict_summary") or "").strip(),
            rectified=rectified,
            notes=raw.get("notes"),
        )

    return parse


class GroundTruthEvidenceExtractor:
    """Extracts a claim's ground-truth evidence set from its fact-check article."""

    def __init__(self, model: Model):
        self.model = model

    def extract(
        self,
        article_content: str,
        claim_text: str,
        claim_id: str,
        original_claim: str | None = None,
    ) -> GroundTruthEvidence | None:
        """Extract the evidence set for one claim.

        Args:
            article_content: Full text of the fact-check article.
            claim_text: The claim as the dataset states it. For rectified claims this
                is the corrected version — pass ``original_claim`` as well so the
                extractor can orient each finding's direction correctly.
            claim_id: Dataset claim id, recorded on the result and used in logs.
            original_claim: The original (pre-rectification) claim, when rectified.

        Returns None if the response cannot be parsed even after a repair call — which
        is worth retrying. A result whose ``items`` are empty is NOT a failure: the
        article carried no usable evidence, and retrying reaches the same answer.
        """
        label = f"[GTEvidence claim={claim_id}]"
        rectification_note = (
            _RECTIFICATION_NOTE.format(original_claim=original_claim) if original_claim else ""
        )
        prompt = _USER_PROMPT_TEMPLATE.format(
            claim_text=claim_text,
            article_content=strip_media_tokens(article_content),
            rectification_note=rectification_note,
        )
        messages = [
            Message(role=MessageRole.SYSTEM, content=Prompt(text=_SYSTEM_PROMPT)),
            Message(role=MessageRole.USER, content=Prompt(text=prompt)),
        ]

        raw_text = self.model.generate(messages).text.strip()
        result, repair_text = try_parse_with_repair(
            response_text=raw_text,
            parse_fn=_parse(claim_id, rectified=bool(original_claim)),
            model=self.model,
            repair_prompt_prefix=_REPAIR_PROMPT,
        )

        if result is None:
            logger.warning(
                f"{label} Failed to parse extraction after repair.\n"
                f"  Initial response ({len(raw_text)} chars) tail: {raw_text[-200:]!r}\n"
                f"  Repair response ({len(repair_text or '')} chars) tail: {(repair_text or '')[-200:]!r}"
            )
            return None

        if not result.items:
            logger.warning(
                f"{label} article yielded no findings — likely a scrape artifact "
                f"(nav template, stub, or wrong page). Note: {result.notes!r}"
            )
        else:
            logger.debug(f"{label} extracted {len(result.items)} findings")
        return result
