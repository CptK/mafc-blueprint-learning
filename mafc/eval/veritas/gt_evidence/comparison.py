"""Compare what the pipeline retrieved against what the fact-checker actually found.

Answers the diagnostic half of the ground-truth-evidence result: given that the
judge does far better on gold evidence, *what* did retrieval miss?

Two levels, deliberately kept separate because they cost very different amounts
and can disagree:

**Source overlap** — did the pipeline retrieve the URLs the article cites? Free,
objective, no model involved. Bounded by the fact that only ~30% of gold findings
carry a URL rather than an outlet name, so a low number is damning but a high one
proves less than it looks.

**Finding-level entailment** — is each gold finding *present* in the pipeline's
evidence, however it got there? This is the real recall measure, and it needs a
model. The same pass scores the reverse direction: pipeline evidence matching no
gold finding is the noise rate, and evidence that contradicts a gold finding is
the actively-misleading subset that matters most.

Pipeline evidence is read back from the judge prompt recorded in each trace
rather than from any structured field: that text is by definition what the judge
actually saw, so nothing that was filtered upstream can sneak into the comparison.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from mafc.common.logger import logger
from mafc.common.media_referent import normalize_url
from mafc.common.modeling.message import Message, MessageRole
from mafc.common.modeling.model import Model
from mafc.common.modeling.prompt import Prompt
from mafc.eval.veritas.gt_evidence.extractor import strip_media_tokens
from mafc.eval.veritas.gt_evidence.models import GroundTruthEvidence
from mafc.utils.parsing import extract_json_object, strip_json_fences, try_parse_with_repair

_SOURCE_LINE = re.compile(r"^- Source:\s*(.*)$")
_SUMMARY_LINE = re.compile(r"^\s{2}Summary:\s*(.*)$")
_REFERENT_LINE = re.compile(r"^\s{2}\[(?:media referent|referent)[^\]]*\]\s*$", re.I)
_URL_RE = re.compile(r"https?://[^\s<>\"')]+")

SCHEMA_VERSION = 2
"""Bumped when the scoring taxonomy changes.

v1 scored pipeline items as matches/contradicts/unrelated, where "unrelated" was
the residual — everything that did not match gold, regardless of whether it was
relevant. That silently merged three different things: genuinely irrelevant items,
substantive evidence the fact-checker simply did not cite, and items the taxonomy
could not represent at all (retrieval stubs, reverse-image-search provenance
records). Cached v1 results are dropped on load rather than mixed with v2.
"""

MATCH_STATUSES = ("matches_gold", "contradicts_gold", "on_topic_not_in_gold", "off_topic")
"""How a pipeline item relates to the gold findings.

``on_topic_not_in_gold`` is deliberately separate from ``off_topic``: the article
records what the fact-checker chose to publish, not every relevant thing they saw,
so gold is a lower bound on valid evidence. Collapsing the two overstates noise.
"""

ITEM_KINDS = ("substantive", "retrieval_failed", "provenance")
"""What a pipeline item *is*, independent of how it relates to gold.

Derived by inspection, not by the model, because both non-substantive kinds are
mechanically identifiable and neither is a content judgement:

``retrieval_failed`` — the page could not be fetched and only a search snippet
survives. Whatever it does or does not match is a statement about retrieval, not
about relevance.

``provenance`` — a reverse-image-search record ("an exact copy appears at this
URL"). Gold findings are prose facts and never take that form, so these cannot
match by construction; scoring them as noise would be an artifact of the
comparison rather than a property of the evidence.
"""

_STUB_MARKER = "INCOMPLETE EVIDENCE"
_PROVENANCE_MARKERS = ("Match type:", "Matched image file")


def item_kind(summary: str) -> str:
    """Classify one pipeline item by inspection. See ``ITEM_KINDS``."""
    if _STUB_MARKER in summary:
        return "retrieval_failed"
    if any(marker in summary for marker in _PROVENANCE_MARKERS):
        return "provenance"
    return "substantive"


# ---------------------------------------------------------------------------
# Evidence filters (for the filtered-pipeline judge arms)
# ---------------------------------------------------------------------------

PIPELINE_FILTERS = ("none", "oracle", "relevance", "random")
"""Which pipeline evidence a judge arm is given.

``none``      — everything, as the pipeline actually ran it (harness baseline).
``oracle``    — only items matching a gold finding. NOT achievable at inference
                time: the filter consults the answer key, so this bounds what a
                perfect relevance filter could be worth, nothing more.
``relevance`` — drops off-topic items and unretrievable stubs, both of which a
                classifier could plausibly learn to spot without gold. This is the
                only arm whose filter could actually ship.
``random``    — a volume-matched control for ``oracle``; see ``select_indices``.
"""


def select_indices(
    filter_name: str,
    statuses: list[str],
    kinds: list[str],
    rng=None,
) -> list[int]:
    """Return the indices of the pipeline items a given arm keeps.

    ``random`` is matched to ``oracle`` *per claim* rather than on average: it
    keeps as many items as ``oracle`` would have kept for this same claim, drawn
    without regard to content. That makes the two arms paired on both claim set
    and item count, so any difference between them is attributable to which items
    were kept rather than to how many — or to which claims survived at all, since
    a claim ``oracle`` empties is emptied by ``random`` too.
    """
    n = len(statuses)
    if filter_name == "none":
        return list(range(n))
    if filter_name == "oracle":
        return [i for i, s in enumerate(statuses) if s == "matches_gold"]
    if filter_name == "relevance":
        return [
            i for i, (s, k) in enumerate(zip(statuses, kinds)) if s != "off_topic" and k != "retrieval_failed"
        ]
    if filter_name == "random":
        k = sum(1 for s in statuses if s == "matches_gold")
        if k == 0:
            return []
        if rng is None:
            raise ValueError("the 'random' filter needs an rng for reproducibility")
        return sorted(rng.sample(range(n), min(k, n)))
    raise ValueError(f"unknown filter {filter_name!r}; expected one of {', '.join(PIPELINE_FILTERS)}")


GOLD_INJECTIONS = ("missing", "found", "all")
"""Which gold findings an augmentation arm adds on top of the pipeline's own evidence.

``missing`` — only the findings the pipeline failed to retrieve. This is the
              counterfactual repair: what closing the recall gap would be worth.
``found``   — findings the pipeline *already* had, count-matched per claim to
              ``missing``. Adds the same volume and no new information, so it
              separates repair from the judge simply reacting to a longer prompt.
              Arm D showed volume effects here are large, so this control is not
              optional.
``all``     — every gold finding. Compared against gold alone, it measures whether
              pipeline evidence drags a good evidence set down.
"""


def select_gold_indices(which: str, gold_found: list[bool], rng=None) -> list[int]:
    """Return the indices of the gold findings a given augmentation arm injects.

    ``found`` is count-matched to ``missing`` per claim, but cannot always reach it:
    a claim with 10% recall has far fewer found findings than missing ones. Those
    claims are matched as closely as possible and the shortfall is reported, so the
    volume control is read only where it actually holds.
    """
    if which == "all":
        return list(range(len(gold_found)))
    if which == "missing":
        return [i for i, found in enumerate(gold_found) if not found]
    if which == "found":
        n_missing = sum(1 for f in gold_found if not f)
        pool = [i for i, found in enumerate(gold_found) if found]
        if not pool or n_missing == 0:
            return []
        if rng is None:
            raise ValueError("the 'found' injection needs an rng for reproducibility")
        return sorted(rng.sample(pool, min(n_missing, len(pool))))
    raise ValueError(f"unknown injection {which!r}; expected one of {', '.join(GOLD_INJECTIONS)}")


@dataclass
class PipelineItem:
    """One evidence item as the judge saw it, recovered from a recorded prompt."""

    source: str
    summary: str


@dataclass
class ClaimComparison:
    """Gold-vs-pipeline comparison for a single claim."""

    claim_id: str
    n_gold: int = 0
    n_pipeline: int = 0

    gold_found: list[bool] = field(default_factory=list)
    """Per gold finding, whether the pipeline's evidence contains it."""

    gold_aspects: list[str] = field(default_factory=list)
    """Aspect of each gold finding, index-aligned with ``gold_found``."""

    pipeline_status: list[str] = field(default_factory=list)
    """Per pipeline item, one of ``MATCH_STATUSES``."""

    pipeline_kinds: list[str] = field(default_factory=list)
    """Per pipeline item, one of ``ITEM_KINDS``; index-aligned with ``pipeline_status``."""

    url_overlap: int = 0
    n_gold_urls: int = 0

    @property
    def recall(self) -> float | None:
        return (sum(self.gold_found) / len(self.gold_found)) if self.gold_found else None

    @property
    def noise_rate(self) -> float | None:
        """Genuinely irrelevant share — substantive items that are off-topic.

        Retrieval stubs and provenance records are excluded from both numerator and
        denominator: neither is noise the retriever chose to include, and counting
        them was what inflated this figure under the v1 taxonomy.
        """
        idx = [i for i, k in enumerate(self.pipeline_kinds) if k == "substantive"]
        if not idx:
            return None
        return sum(self.pipeline_status[i] == "off_topic" for i in idx) / len(idx)

    @property
    def contradiction_rate(self) -> float | None:
        if not self.pipeline_status:
            return None
        return sum(s == "contradicts_gold" for s in self.pipeline_status) / len(self.pipeline_status)


# ---------------------------------------------------------------------------
# Recovering pipeline evidence from a trace
# ---------------------------------------------------------------------------


def parse_evidence_block(user_text: str) -> list[PipelineItem]:
    """Parse the ``Accepted evidence:`` section of a recorded judge prompt.

    Summaries run to several lines (they are bullet lists), so an item ends only
    where the next ``- Source:`` begins. Referent tags appended by the judge are
    dropped: they describe provenance, not content, and have no gold counterpart.
    """
    if "Accepted evidence:" not in user_text:
        return []
    block = user_text.split("Accepted evidence:", 1)[1]
    block = block.split("Return strict JSON only", 1)[0]

    items: list[PipelineItem] = []
    source: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        if source is not None:
            items.append(PipelineItem(source=source, summary="\n".join(buffer).strip()))

    for line in block.splitlines():
        m = _SOURCE_LINE.match(line)
        if m:
            flush()
            source, buffer = m.group(1).strip(), []
            continue
        if source is None:
            continue
        if _REFERENT_LINE.match(line):
            continue
        s = _SUMMARY_LINE.match(line)
        buffer.append(s.group(1) if s else line.strip())
    flush()
    return [i for i in items if i.summary]


def load_pipeline_evidence(trace_path: Path) -> list[PipelineItem]:
    """Recover the evidence a pipeline run's judge actually saw, or [] if absent."""
    try:
        with open(trace_path) as f:
            trace = json.load(f)
    except (OSError, json.JSONDecodeError):
        return []
    judge = trace.get("judge_run") or {}
    for message in judge.get("prompt_messages") or []:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        text = content.get("text") if isinstance(content, dict) else str(content)
        if text:
            return parse_evidence_block(text)
    return []


# ---------------------------------------------------------------------------
# Source overlap (no model)
# ---------------------------------------------------------------------------


def _urls(text: str) -> set[str]:
    return {normalize_url(u) for u in _URL_RE.findall(text or "") if normalize_url(u)}


def source_overlap(gt: GroundTruthEvidence, pipeline: list[PipelineItem]) -> tuple[int, int]:
    """Return (matched, total) gold-cited URLs that the pipeline also retrieved.

    Gold findings attributed to a bare outlet name contribute nothing here, which
    is why this is reported alongside entailment rather than instead of it.
    """
    gold_urls: set[str] = set()
    for item in gt.items:
        gold_urls |= _urls(item.source)
    if not gold_urls:
        return 0, 0
    pipeline_urls: set[str] = set()
    for item in pipeline:
        pipeline_urls |= _urls(item.source)
    return len(gold_urls & pipeline_urls), len(gold_urls)


# ---------------------------------------------------------------------------
# Entailment matching (model)
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You audit the evidence gathered by an automated fact-checking pipeline against the \
evidence a human fact-checker found for the same claim.

You are scoring COVERAGE OF INFORMATION, not wording. A gold finding counts as found \
when the pipeline evidence states the same substantive fact, even in different words, \
at different length, or spread across several items. It does NOT count as found when the \
pipeline evidence is merely about the same topic, names the same entity, or would let a \
careful reader guess the fact — the fact itself must be present.

Be strict and literal. Over-crediting coverage here silently understates what retrieval \
missed, which is the entire quantity being measured.

When scoring the pipeline's own items, keep two things in mind:

- The gold findings are what the fact-checker chose to PUBLISH, not an exhaustive list of \
everything relevant. Pipeline evidence that is substantive and genuinely about the claim, \
but absent from the gold findings, is a normal and expected outcome — not a defect.

- Some pipeline items are reverse-image-search records ("an exact copy of the media appears \
on this page", "partial match", lists of matched image files). These concern the claim's own \
media and are therefore on-topic, whatever they do or do not match. Judge them on that basis \
rather than treating them as unrelated because no gold finding is phrased that way.

- Some items note that a page could not be retrieved and show only a search snippet. Judge \
the content that IS present; the retrieval failure itself is recorded separately.\
"""

_USER_TEMPLATE = """\
---CLAIM---
{claim_text}
---END CLAIM---

---GOLD FINDINGS (what the human fact-checker established)---
{gold_block}
---END GOLD FINDINGS---

---PIPELINE EVIDENCE (what the automated retrieval produced)---
{pipeline_block}
---END PIPELINE EVIDENCE---

Return a JSON object:

{{
  "gold": [
    {{
      "index": int,              // index of the gold finding, from the list above
      "found": true | false,     // is this fact present in the pipeline evidence?
      "pipeline_indices": [int]  // which pipeline items carry it; [] when found is false
    }}
  ],
  // Exactly one entry per gold finding, in order.

  "pipeline": [
    {{
      "index": int,
      "status": "matches_gold" | "contradicts_gold" | "on_topic_not_in_gold" | "off_topic"
      // "matches_gold"         — states a fact that appears in the gold findings
      // "contradicts_gold"     — asserts something the gold findings show to be wrong
      // "on_topic_not_in_gold" — substantive and genuinely about this claim, its media, or
      //                          the event, people, place or period it concerns, but
      //                          corresponding to no gold finding
      // "off_topic"            — not about this claim at all: a different event or person,
      //                          boilerplate, navigation text, or site furniture
    }}
  ]
  // Exactly one entry per pipeline item, in order.
}}

Return only the JSON object, no additional text.\
"""

_REPAIR_PROMPT = """\
The previous response was not valid JSON. Return only a valid JSON object matching the \
required schema, with no additional text.\
"""


def _format_gold(gt: GroundTruthEvidence) -> str:
    return "\n".join(
        f"[{i}] ({item.source}) {strip_media_tokens(item.finding)}" for i, item in enumerate(gt.items)
    )


def _format_pipeline(items: list[PipelineItem], max_chars: int = 1500) -> str:
    """Render pipeline items for the matcher.

    Media tokens must go: reverse-image-search summaries embed ``<image:N>`` refs
    pointing into the *originating run's* ezmm registry, which this process never
    loads, so Prompt would raise on construction and silently drop the claim.
    """
    lines = []
    for i, item in enumerate(items):
        summary = strip_media_tokens(item.summary)
        if len(summary) > max_chars:
            summary = summary[:max_chars] + " […]"
        lines.append(f"[{i}] ({strip_media_tokens(item.source)}) {summary}")
    return "\n".join(lines)


def _parse(claim_id: str, gt: GroundTruthEvidence, pipeline: list[PipelineItem]):
    def parse(text: str) -> ClaimComparison | None:
        try:
            raw = json.loads(extract_json_object(strip_json_fences(text)))
        except (json.JSONDecodeError, ValueError):
            return None
        if not isinstance(raw, dict):
            return None

        found = [False] * len(gt.items)
        seen = False
        for entry in raw.get("gold") or []:
            if not isinstance(entry, dict):
                continue
            idx = entry.get("index")
            if isinstance(idx, int) and 0 <= idx < len(found):
                found[idx] = bool(entry.get("found"))
                seen = True
        if not seen and gt.items:
            return None  # no usable verdict on any gold finding — retry

        # Default to on_topic_not_in_gold rather than off_topic: an item the model
        # said nothing about is unscored, and the conservative reading of unscored
        # is "relevant but uncited", not "junk". Defaulting the other way would
        # rebuild the very overstatement this taxonomy exists to remove.
        status = ["on_topic_not_in_gold"] * len(pipeline)
        for entry in raw.get("pipeline") or []:
            if not isinstance(entry, dict):
                continue
            idx = entry.get("index")
            value = entry.get("status")
            if isinstance(idx, int) and 0 <= idx < len(status) and value in MATCH_STATUSES:
                status[idx] = value

        matched, total = source_overlap(gt, pipeline)
        return ClaimComparison(
            claim_id=claim_id,
            n_gold=len(gt.items),
            n_pipeline=len(pipeline),
            gold_found=found,
            gold_aspects=[item.aspect for item in gt.items],
            pipeline_status=status,
            pipeline_kinds=[item_kind(item.summary) for item in pipeline],
            url_overlap=matched,
            n_gold_urls=total,
        )

    return parse


class EvidenceComparator:
    """Scores pipeline evidence against gold findings for one claim."""

    def __init__(self, model: Model):
        self.model = model

    def compare(
        self,
        claim_id: str,
        claim_text: str,
        gt: GroundTruthEvidence,
        pipeline: list[PipelineItem],
    ) -> ClaimComparison | None:
        """Return the comparison, or None if the response cannot be parsed.

        Claims with no gold findings, or no pipeline evidence, are resolved without
        a model call: recall against nothing is undefined, and every gold finding is
        trivially missing when retrieval produced nothing at all.
        """
        if not gt.items:
            return None
        if not pipeline:
            matched, total = source_overlap(gt, pipeline)
            return ClaimComparison(
                claim_id=claim_id,
                n_gold=len(gt.items),
                n_pipeline=0,
                gold_found=[False] * len(gt.items),
                gold_aspects=[item.aspect for item in gt.items],
                pipeline_status=[],
                url_overlap=matched,
                n_gold_urls=total,
            )

        prompt = _USER_TEMPLATE.format(
            claim_text=claim_text,
            gold_block=_format_gold(gt),
            pipeline_block=_format_pipeline(pipeline),
        )
        messages = [
            Message(role=MessageRole.SYSTEM, content=Prompt(text=_SYSTEM_PROMPT)),
            Message(role=MessageRole.USER, content=Prompt(text=prompt)),
        ]
        raw_text = self.model.generate(messages).text.strip()
        result, _ = try_parse_with_repair(
            response_text=raw_text,
            parse_fn=_parse(claim_id, gt, pipeline),
            model=self.model,
            repair_prompt_prefix=_REPAIR_PROMPT,
        )
        if result is None:
            logger.warning(f"[compare claim={claim_id}] unparseable after repair: {raw_text[-200:]!r}")
        return result


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def comparison_to_dict(c: ClaimComparison) -> dict:
    return {
        "claim_id": c.claim_id,
        "n_gold": c.n_gold,
        "n_pipeline": c.n_pipeline,
        "gold_found": c.gold_found,
        "gold_aspects": c.gold_aspects,
        "pipeline_status": c.pipeline_status,
        "pipeline_kinds": c.pipeline_kinds,
        "url_overlap": c.url_overlap,
        "n_gold_urls": c.n_gold_urls,
    }


def comparison_from_dict(d: dict) -> ClaimComparison:
    return ClaimComparison(
        claim_id=str(d["claim_id"]),
        n_gold=int(d.get("n_gold", 0)),
        n_pipeline=int(d.get("n_pipeline", 0)),
        gold_found=[bool(x) for x in d.get("gold_found") or []],
        gold_aspects=[str(x) for x in d.get("gold_aspects") or []],
        pipeline_status=[str(x) for x in d.get("pipeline_status") or []],
        pipeline_kinds=[str(x) for x in d.get("pipeline_kinds") or []],
        url_overlap=int(d.get("url_overlap", 0)),
        n_gold_urls=int(d.get("n_gold_urls", 0)),
    )


def load_comparisons(path: Path) -> dict[str, ClaimComparison]:
    """Load cached comparisons, discarding any written under an older taxonomy.

    Returning {} for a stale file makes the next run recompute rather than blend
    two incompatible sets of status labels into one report — a silent mix would be
    far harder to notice than a re-run.
    """
    if not path.exists():
        return {}
    with open(path) as f:
        raw = json.load(f)
    if not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA_VERSION:
        logger.warning(
            f"[compare] {path} was written under an older scoring taxonomy "
            f"(v{raw.get('schema_version', 1) if isinstance(raw, dict) else '?'} "
            f"!= v{SCHEMA_VERSION}); recomputing from scratch."
        )
        return {}
    return {cid: comparison_from_dict(d) for cid, d in (raw.get("claims") or {}).items()}


def save_comparisons(comparisons: dict[str, ClaimComparison], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "claims": {cid: comparison_to_dict(c) for cid, c in sorted(comparisons.items())},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    tmp.replace(path)
