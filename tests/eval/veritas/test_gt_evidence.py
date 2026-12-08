"""Tests for the ground-truth-evidence ablation's assembly and serialization.

The invariant worth protecting here is the verdict split: `evidence_only` must
never carry the fact-checker's rating, and `relevance` must never reach the
judge, since "refutes_claim" on a decisive finding is a verdict in disguise.
"""

from __future__ import annotations

import json

import pytest

from mafc.agents.agent import format_evidence_block
from mafc.eval.veritas.gt_evidence.assembly import MODES, build_evidences
from mafc.eval.veritas.gt_evidence.extractor import _parse, strip_media_tokens
from mafc.eval.veritas.gt_evidence.models import (
    GroundTruthEvidence,
    GroundTruthItem,
    load_gt_evidence,
    save_gt_evidence,
)


@pytest.fixture
def gt() -> GroundTruthEvidence:
    return GroundTruthEvidence(
        claim_id="42",
        items=[
            GroundTruthItem(
                source="https://getty.example/photo",
                finding="The original photograph, published in 2019, shows no handcuffs.",
                relevance="refutes_claim",
                aspect="media_authenticity",
            ),
            GroundTruthItem(
                source="AFP",
                finding="The rally took place in Caracas on 8 January 2026.",
                relevance="context",
                aspect="text",
            ),
        ],
        verdict_summary="The image was digitally altered; the claim is false.",
    )


def _rendered(evidences) -> str:
    return "\n".join(filter(None, (format_evidence_block(e) for e in evidences)))


def test_evidence_only_withholds_verdict(gt):
    rendered = _rendered(build_evidences("evidence_only", gt=gt, review_url="https://afp.example/doc"))
    assert "shows no handcuffs" in rendered
    assert "claim is false" not in rendered
    assert gt.verdict_summary not in rendered


def test_relevance_and_aspect_never_reach_the_judge(gt):
    """Direction labels would hand the judge the answer; they stay in the stored JSON."""
    for mode in ("evidence_only", "with_verdict"):
        rendered = _rendered(build_evidences(mode, gt=gt, review_url="https://afp.example/doc"))
        assert "refutes_claim" not in rendered
        assert "media_authenticity" not in rendered


def test_with_verdict_appends_the_rating(gt):
    evidences = build_evidences("with_verdict", gt=gt, review_url="https://afp.example/doc")
    assert len(evidences) == len(gt.items) + 1
    rendered = _rendered(evidences)
    assert "claim is false" in rendered
    assert evidences[-1].source == "https://afp.example/doc"


def test_with_verdict_omits_the_block_when_summary_is_empty(gt):
    gt.verdict_summary = ""
    assert len(build_evidences("with_verdict", gt=gt)) == len(gt.items)


def test_raw_article_is_one_source_and_needs_no_extraction():
    evidences = build_evidences(
        "raw_article", article_content="Full article body.", review_url="https://afp.example/doc"
    )
    assert len(evidences) == 1
    assert evidences[0].source == "https://afp.example/doc"


def test_raw_article_truncates_beyond_the_guard():
    evidences = build_evidences(
        "raw_article", article_content="x" * 5_000, review_url="u", max_article_chars=100
    )
    assert "article truncated" in str(evidences[0].raw)


def test_media_tokens_are_stripped_everywhere():
    """Scraped <image:N> artifacts reference no registered item and would raise."""
    assert strip_media_tokens("a <image:9> b <video:3> c") == "a  b  c"
    evidences = build_evidences("raw_article", article_content="body <image:9> end", review_url="u")
    assert "<image:9>" not in str(evidences[0].raw)


def test_findings_without_text_are_dropped(gt):
    gt.items.append(GroundTruthItem(source="AFP", finding="   "))
    assert len(build_evidences("evidence_only", gt=gt)) == 2


def test_missing_inputs_yield_no_evidence():
    """Callers must be able to skip these claims instead of judging on nothing."""
    assert build_evidences("evidence_only", gt=None) == []
    assert build_evidences("raw_article", article_content=None) == []
    assert build_evidences("raw_article", article_content="  ") == []


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="unknown mode"):
        build_evidences("cheat", gt=None)


def test_evidence_carries_no_referent(gt):
    """Ground-truth evidence has no reverse-image-search provenance to claim."""
    assert all(e.referent is None for e in build_evidences("evidence_only", gt=gt))


def test_round_trip_serialization(tmp_path, gt):
    path = tmp_path / "gt_evidence.json"
    save_gt_evidence({"42": gt}, path)
    loaded = load_gt_evidence(path)["42"]
    assert loaded.verdict_summary == gt.verdict_summary
    assert [(i.source, i.finding, i.relevance, i.aspect) for i in loaded.items] == [
        (i.source, i.finding, i.relevance, i.aspect) for i in gt.items
    ]


def test_load_is_empty_when_absent(tmp_path):
    assert load_gt_evidence(tmp_path / "nope.json") == {}


def test_malformed_items_are_skipped(tmp_path):
    path = tmp_path / "gt.json"
    path.write_text(
        json.dumps(
            {"7": {"items": [{"source": "a"}, {"source": "b", "finding": "f"}], "verdict_summary": "v"}}
        )
    )
    assert [i.finding for i in load_gt_evidence(path)["7"].items] == ["f"]


def test_unknown_enum_values_fall_back(tmp_path):
    """Out-of-vocabulary aspects would otherwise skew the coverage histogram."""
    path = tmp_path / "gt.json"
    path.write_text(
        json.dumps({"7": {"items": [{"source": "a", "finding": "f", "relevance": "??", "aspect": "??"}]}})
    )
    item = load_gt_evidence(path)["7"].items[0]
    assert (item.relevance, item.aspect) == ("context", "text")


def test_all_modes_are_reachable(gt):
    for mode in MODES:
        build_evidences(mode, gt=gt, article_content="body", review_url="u")


def test_empty_extraction_parses_rather_than_failing():
    """A scraped nav template yields items: [] — settled, not a failure worth retrying."""
    parsed = _parse("9", rectified=False)(
        json.dumps({"items": [], "verdict_summary": "", "notes": "page is a site template"})
    )
    assert parsed is not None
    assert parsed.items == []
    assert parsed.notes == "page is a site template"
    assert build_evidences("evidence_only", gt=parsed) == []


def test_unparseable_output_still_fails():
    assert _parse("9", rectified=False)("not json at all") is None
