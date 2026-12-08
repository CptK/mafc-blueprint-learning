"""Tests for the gold-evidence accessibility audit.

Two invariants carry the whole measurement. Labels join to gold findings by
position, so a length mismatch must drop the claim rather than silently shift
every label onto the wrong finding. And an unrecognized label must land in an
abstention bucket, never in ``reachable``, since ``reachable`` is the denominator
corrected recall is divided by.
"""

from __future__ import annotations

import json

from mafc.eval.veritas.gt_evidence.accessibility import (
    SCHEMA_VERSION,
    AccessibilityScorer,
    ClaimAccessibility,
    ItemAccessibility,
    _parse,
    accessibility_from_dict,
    accessibility_to_dict,
    format_findings,
    load_accessibility,
    save_accessibility,
)
from mafc.eval.veritas.gt_evidence.comparison import ClaimComparison
from mafc.eval.veritas.gt_evidence.models import GroundTruthEvidence, GroundTruthItem
from scripts.ablations.gt_evidence.score_accessibility import build_report


def _gold(n: int = 3) -> GroundTruthEvidence:
    return GroundTruthEvidence(
        claim_id="42",
        items=[
            GroundTruthItem(
                source="https://getty.example/photo",
                finding="The original photograph, published in 2019, shows no handcuffs.",
                aspect="media_authenticity",
            ),
            GroundTruthItem(
                source="Nigerian Police spokesperson",
                finding="The police told AFP no such arrest took place.",
                aspect="text",
            ),
            GroundTruthItem(
                source="AFP",
                finding="A reverse image search located the original on a 2019 news page.",
                aspect="media_context",
            ),
        ][:n],
    )


def _labels() -> ClaimAccessibility:
    return ClaimAccessibility(
        claim_id="42",
        items=[
            ItemAccessibility(origin="pre_existing_public", reachable="reachable"),
            ItemAccessibility(origin="factchecker_generated", reachable="unreachable"),
            ItemAccessibility(origin="factchecker_generated", reachable="reachable"),
        ],
    )


def test_parse_fills_every_index_and_preserves_order():
    parsed = _parse("42", 3)(
        json.dumps(
            {
                "items": [
                    {
                        "index": 2,
                        "origin": "factchecker_generated",
                        "reachable": "reachable",
                        "rationale": "RIS",
                    },
                    {
                        "index": 0,
                        "origin": "pre_existing_public",
                        "reachable": "reachable",
                        "rationale": "old",
                    },
                ]
            }
        )
    )
    assert parsed is not None
    assert [i.origin for i in parsed.items] == [
        "pre_existing_public",
        "unknown",  # index 1 was never scored
        "factchecker_generated",
    ]
    # An unscored finding abstains rather than counting toward the reachable subset.
    assert parsed.items[1].reachable == "unclear"


def test_unknown_label_values_fall_back_to_abstention():
    """A hallucinated category must not enlarge the reachable denominator."""
    parsed = _parse("42", 1)(
        json.dumps({"items": [{"index": 0, "origin": "made_up", "reachable": "probably_yes"}]})
    )
    assert parsed is not None
    assert parsed.items[0].origin == "unknown"
    assert parsed.items[0].reachable == "unclear"


def test_parse_rejects_response_with_no_usable_entry():
    """None signals "retry", which an all-abstention result would not deserve."""
    assert _parse("42", 2)(json.dumps({"items": [{"index": 9, "origin": "unknown"}]})) is None
    assert _parse("42", 2)("not json at all") is None


def test_out_of_range_index_is_ignored_not_clamped():
    parsed = _parse("42", 2)(
        json.dumps(
            {
                "items": [
                    {"index": 0, "origin": "pre_existing_public", "reachable": "reachable"},
                    {"index": 7, "origin": "pre_existing_public", "reachable": "reachable"},
                ]
            }
        )
    )
    assert parsed is not None
    assert len(parsed.items) == 2
    assert parsed.items[1].reachable == "unclear"


def test_empty_gold_needs_no_model_call():
    class Boom:
        def generate(self, messages):
            raise AssertionError("should not call the model for a claim with no findings")

    result = AccessibilityScorer(Boom()).score(
        claim_id="42", claim_text="c", claim_date="2026-01-08", article_content="a", gt=_gold(0)
    )
    assert result is not None
    assert result.items == []


def test_aligns_with_detects_reextracted_gold():
    assert _labels().aligns_with(_gold(3))
    assert not _labels().aligns_with(_gold(2))


def test_findings_block_is_indexed_for_the_model():
    block = format_findings(_gold())
    assert block.startswith("[0] (https://getty.example/photo)")
    assert "[2] (AFP)" in block


def test_roundtrip(tmp_path):
    path = tmp_path / "access.json"
    save_accessibility({"42": _labels()}, path)
    loaded = load_accessibility(path)
    assert accessibility_to_dict(loaded["42"]) == accessibility_to_dict(_labels())


def test_stale_schema_is_discarded(tmp_path):
    path = tmp_path / "access.json"
    path.write_text(json.dumps({"schema_version": SCHEMA_VERSION - 1, "claims": {"42": {"items": []}}}))
    assert load_accessibility(path) == {}


def test_from_dict_sanitizes_persisted_garbage():
    a = accessibility_from_dict("42", {"items": [{"origin": "nope", "reachable": "nope"}, "junk"]})
    assert len(a.items) == 1
    assert (a.items[0].origin, a.items[0].reachable) == ("unknown", "unclear")


def test_report_corrects_recall_over_the_reachable_subset():
    """The pipeline found 1 of 2 reachable findings and none of the blocked one."""
    comparison = ClaimComparison(
        claim_id="42",
        n_gold=3,
        gold_found=[True, False, False],
        gold_aspects=["media_authenticity", "text", "media_context"],
    )
    report = build_report({"42": _labels()}, {"42": _gold()}, {"42": comparison})
    assert "all gold findings" in report
    # The unreachable row doubles as a matcher control; the report must say so.
    assert "MATCHER FALSE-POSITIVE FLOOR" in report
    assert "33.3%" in report  # raw recall, 1 of 3
    assert "50.0%" in report  # reachable only, 1 of 2
    assert "0.0%" in report  # unreachable, 0 of 1


def test_report_drops_claims_whose_labels_no_longer_align():
    report = build_report({"42": _labels()}, {"42": _gold(2)}, None)
    assert "No usable accessibility labels" in report


def test_report_without_comparisons_omits_the_recall_block():
    report = build_report({"42": _labels()}, {"42": _gold()}, None)
    assert "CORRECTED RECALL" not in report
    assert "REACHABLE by aspect" in report


def test_prompt_defines_the_cutoff_as_the_factcheck_publication_date():
    """v1 called it "the claim date" and the model read that as when the claim appeared.

    It then labelled the event, the claim's spread, and rival debunks as unreachable,
    though all three usually predate the fact-check by days. The audit's sanity row
    caught it. These assertions pin the corrected framing so it cannot regress.
    """
    from mafc.eval.veritas.gt_evidence.accessibility import _SYSTEM_PROMPT, _USER_TEMPLATE

    assert "CUTOFF DATE" in _SYSTEM_PROMPT
    assert "not the date the claim first appeared" in _SYSTEM_PROMPT
    # The three cases v1 got wrong must each be named as normally reachable.
    assert "This is the normal case, not the exception." in _SYSTEM_PROMPT
    assert "Rival outlets are often days faster." in _SYSTEM_PROMPT
    assert "claim's own circulation" in _SYSTEM_PROMPT
    assert "CUTOFF DATE: {claim_date}" in _USER_TEMPLATE
    assert "date the fact-check was published" in _USER_TEMPLATE
