"""Turn extracted article findings into the ``Evidence`` list the judge consumes.

Three modes form a ladder, from the honest ceiling to the trivial one:

``evidence_only``
    Source-attributed findings, the fact-checker's rating withheld. The judge must
    still map evidence onto the 7-point integrity scale, which is the thing the
    ablation is meant to measure.

``with_verdict``
    The same findings plus the fact-checker's stated conclusion. Upper bound on a
    judge that is handed the answer and only has to transcribe it onto the scale.

``raw_article``
    The whole article as one source. No extraction step, so it also measures
    whether extraction loses anything relative to the raw text.

Only ``source`` and the finding text reach the judge. ``relevance`` is deliberately
withheld: "refutes_claim" on a decisive finding is a verdict in disguise, and
retrieval would never hand the judge such a label. ``aspect`` is withheld for the
same fidelity reason — both stay in the stored JSON for analysis.
"""

from __future__ import annotations

from ezmm import MultimodalSequence

from mafc.common.action import Action
from mafc.common.evidence import Evidence
from mafc.eval.veritas.gt_evidence.extractor import strip_media_tokens
from mafc.eval.veritas.gt_evidence.models import GroundTruthEvidence

MODES = ("evidence_only", "with_verdict", "raw_article")

DEFAULT_MAX_ARTICLE_CHARS = 60_000
"""Guard for ``raw_article``. The longest 2026 Q1 article is ~54k chars, so this
truncates nothing in practice; it exists so a pathological scrape cannot blow the
judge's context window."""


class ReplayedPipelineEvidence(Action):
    """Evidence a pipeline run retrieved, replayed from its recorded judge prompt.

    Distinct from ``ConsultFactCheckArticle``: this evidence *was* obtained by real
    retrieval at inference time. Only the choice of which items to keep may have
    consulted the answer key, and that belongs to the arm, not the item.
    """

    name = "replayed_pipeline_evidence"

    def __init__(self, source: str):
        """Record the source the original retrieval attributed this item to."""
        self._save_parameters(locals())
        self.source = source


class ConsultFactCheckArticle(Action):
    """Read the fact-check article that adjudicated this claim.

    ABLATION ONLY. This is not a real investigative action — no pipeline can
    perform it at inference time, since it consults the answer key. It exists so
    ground-truth evidence carries honest provenance in traces and can never be
    mistaken for retrieved evidence.
    """

    name = "consult_fact_check_article"

    def __init__(self, source: str, aspect: str | None = None):
        """Record where in the article a finding came from.

        Args:
            source: The source credited for the finding, as named in the article.
            aspect: Which integrity component the finding bears on, if known.
        """
        self._save_parameters(locals())
        self.source = source
        self.aspect = aspect


def _evidence(source: str, text: str, aspect: str | None = None) -> Evidence | None:
    """Build one Evidence item, or None when the text is empty.

    Media tokens are stripped defensively: a finding echoing a scraped
    ``<image:...>`` artifact would reference no registered item and make
    MultimodalSequence raise.
    """
    clean = strip_media_tokens(text).strip()
    if not clean:
        return None
    return Evidence(
        raw=MultimodalSequence(clean),
        action=ConsultFactCheckArticle(source=source, aspect=aspect),
        source=source,
        # referent stays None: ground-truth evidence has no reverse-image-search
        # provenance, so the judge's referent block correctly stays absent rather
        # than claiming an unverified match.
    )


def build_pipeline_evidences(items) -> list[Evidence]:
    """Wrap already-filtered pipeline items as judge-facing evidence.

    Referent status is deliberately not reconstructed. The original run resolved it
    at evidence assembly and rendered it into a block these items no longer carry,
    so re-deriving it here would compare arms against a referent section that
    differs from the one the pipeline actually used. Every arm therefore runs
    without it, including the unfiltered baseline — which is why that baseline is
    re-judged here rather than read off the original run.
    """
    evidences: list[Evidence] = []
    for item in items:
        text = strip_media_tokens(item.summary).strip()
        if not text:
            continue
        evidences.append(
            Evidence(
                raw=MultimodalSequence(text),
                action=ReplayedPipelineEvidence(source=item.source),
                source=item.source,
            )
        )
    return evidences


def build_evidences(
    mode: str,
    *,
    gt: GroundTruthEvidence | None = None,
    article_content: str | None = None,
    review_url: str | None = None,
    max_article_chars: int = DEFAULT_MAX_ARTICLE_CHARS,
) -> list[Evidence]:
    """Assemble the judge-facing evidence set for one claim.

    Args:
        mode: One of ``MODES``.
        gt: Extracted findings. Required for ``evidence_only`` and ``with_verdict``.
        article_content: Raw article text. Required for ``raw_article``.
        review_url: The fact-check URL, used as the source label when available.
        max_article_chars: Truncation guard for ``raw_article``.

    Returns an empty list when the inputs carry nothing usable; callers should
    treat that as a skip rather than judging on no evidence.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {', '.join(MODES)}")

    fallback_source = review_url or "fact-check article"

    if mode == "raw_article":
        if not article_content:
            return []
        text = strip_media_tokens(article_content).strip()
        if len(text) > max_article_chars:
            text = text[:max_article_chars] + "\n\n[… article truncated …]"
        item = _evidence(fallback_source, text)
        return [item] if item else []

    if gt is None:
        return []

    evidences: list[Evidence] = []
    for finding in gt.items:
        item = _evidence(finding.source or fallback_source, finding.finding, finding.aspect)
        if item is not None:
            evidences.append(item)

    if mode == "with_verdict" and gt.verdict_summary:
        item = _evidence(fallback_source, gt.verdict_summary)
        if item is not None:
            evidences.append(item)

    return evidences
