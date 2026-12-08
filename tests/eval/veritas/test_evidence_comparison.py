"""Tests for recovering pipeline evidence out of a recorded judge prompt.

The parser is the load-bearing piece of the gold-vs-pipeline comparison: it runs
over archived traces with no schema to validate against, so a silent
mis-parse would quietly corrupt every recall and precision number downstream.
"""

from __future__ import annotations

import json

from mafc.eval.veritas.gt_evidence.comparison import (
    SCHEMA_VERSION,
    ClaimComparison,
    PipelineItem,
    comparison_from_dict,
    comparison_to_dict,
    item_kind,
    load_comparisons,
    load_pipeline_evidence,
    parse_evidence_block,
    save_comparisons,
    select_gold_indices,
    select_indices,
    source_overlap,
)
from mafc.eval.veritas.gt_evidence.models import GroundTruthEvidence, GroundTruthItem

PROMPT = """\
Claim:
Some claim text

Allowed labels:
- intact: ...

Accepted evidence:
- Source: https://a.example/one
  Summary: - first bullet
- second bullet
- Source: https://b.example/two
  Summary: single line summary
  [media referent: exact copy confirmed]
- Source: https://c.example/three
  Summary: another one

Return strict JSON only with schema:
{"label":"...","justification":"..."}
"""


def test_parses_sources_and_multiline_summaries():
    items = parse_evidence_block(PROMPT)
    assert [i.source for i in items] == [
        "https://a.example/one",
        "https://b.example/two",
        "https://c.example/three",
    ]
    # a summary ends only where the next "- Source:" begins, so bullets survive
    assert items[0].summary == "- first bullet\n- second bullet"
    assert items[1].summary == "single line summary"


def test_referent_tags_are_dropped():
    """Referent tags describe provenance, not content, and have no gold counterpart."""
    assert "referent" not in parse_evidence_block(PROMPT)[1].summary.lower()


def test_trailing_schema_is_not_swallowed():
    assert "strict JSON" not in parse_evidence_block(PROMPT)[-1].summary


def test_block_absent_yields_nothing():
    assert parse_evidence_block("Claim: x\n\nNo evidence section here.") == []


def test_items_without_summaries_are_dropped():
    assert parse_evidence_block("Accepted evidence:\n- Source: https://x.example\n") == []


def test_load_from_trace(tmp_path):
    path = tmp_path / "t.fact_check_trace.json"
    path.write_text(
        json.dumps(
            {
                "judge_run": {
                    "prompt_messages": [
                        {"role": "system", "content": {"text": "sys"}},
                        {"role": "user", "content": {"text": PROMPT}},
                    ]
                }
            }
        )
    )
    assert len(load_pipeline_evidence(path)) == 3


def test_load_tolerates_missing_or_broken_traces(tmp_path):
    assert load_pipeline_evidence(tmp_path / "nope.json") == []
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert load_pipeline_evidence(bad) == []
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"judge_run": {}}))
    assert load_pipeline_evidence(empty) == []


def test_source_overlap_ignores_scheme_www_and_trailing_slash():
    gt = GroundTruthEvidence(
        claim_id="1",
        items=[
            GroundTruthItem(source="http://www.a.example/one/", finding="f1"),
            GroundTruthItem(source="AFP", finding="f2"),  # no URL — cannot count
        ],
    )
    pipeline = [PipelineItem(source="https://a.example/one", summary="s")]
    assert source_overlap(gt, pipeline) == (1, 1)


def test_source_overlap_without_gold_urls_is_zero_of_zero():
    gt = GroundTruthEvidence(claim_id="1", items=[GroundTruthItem(source="AFP", finding="f")])
    assert source_overlap(gt, [PipelineItem(source="https://x.example", summary="s")]) == (0, 0)


def test_rates_and_round_trip():
    c = ClaimComparison(
        claim_id="7",
        n_gold=4,
        n_pipeline=4,
        gold_found=[True, False, True, False],
        gold_aspects=["text", "text", "media_context", "media_authenticity"],
        pipeline_status=["matches_gold", "off_topic", "on_topic_not_in_gold", "contradicts_gold"],
        pipeline_kinds=["substantive", "substantive", "substantive", "substantive"],
        url_overlap=1,
        n_gold_urls=2,
    )
    assert c.recall == 0.5
    assert c.noise_rate == 0.25
    assert c.contradiction_rate == 0.25
    back = comparison_from_dict(comparison_to_dict(c))
    assert (back.gold_found, back.pipeline_status, back.pipeline_kinds, back.url_overlap) == (
        c.gold_found,
        c.pipeline_status,
        c.pipeline_kinds,
        c.url_overlap,
    )


def test_rates_are_none_without_data():
    c = ClaimComparison(claim_id="8")
    assert c.recall is None and c.noise_rate is None and c.contradiction_rate is None


def test_item_kind_separates_stubs_and_provenance():
    """Both are mechanically identifiable and neither is a content judgement."""
    assert item_kind("[INCOMPLETE EVIDENCE — the full page could not be retrieved] snippet") == (
        "retrieval_failed"
    )
    assert item_kind("Web Source https://x.example Match type: EXACT copy of the media") == "provenance"
    assert item_kind("Matched image file(s): https://x.example/a.jpg") == "provenance"
    assert item_kind("- The mayor confirmed the bridge reopened in March.") == "substantive"


def test_noise_rate_ignores_stubs_and_provenance():
    """Counting these as noise is what inflated the figure under the v1 taxonomy."""
    c = ClaimComparison(
        claim_id="1",
        pipeline_status=["off_topic", "off_topic", "off_topic", "matches_gold"],
        pipeline_kinds=["retrieval_failed", "provenance", "substantive", "substantive"],
    )
    assert c.noise_rate == 0.5  # 1 of 2 substantive items, not 3 of 4


def test_stale_cache_is_discarded_not_blended(tmp_path):
    """A v1 file must force recompute rather than mix taxonomies into one report."""
    path = tmp_path / "evidence_comparison.json"
    path.write_text(json.dumps({"7": {"claim_id": "7", "pipeline_status": ["unrelated"]}}))
    assert load_comparisons(path) == {}


def test_current_cache_round_trips(tmp_path):
    path = tmp_path / "evidence_comparison.json"
    save_comparisons({"7": ClaimComparison(claim_id="7", n_gold=1, gold_found=[True])}, path)
    assert json.loads(path.read_text())["schema_version"] == SCHEMA_VERSION
    assert load_comparisons(path)["7"].gold_found == [True]


def test_oracle_filter_keeps_only_gold_matches():
    st = ["matches_gold", "off_topic", "on_topic_not_in_gold", "matches_gold"]
    kd = ["substantive"] * 4
    assert select_indices("oracle", st, kd) == [0, 3]


def test_relevance_filter_drops_off_topic_and_stubs_only():
    """The one filter that could ship: no gold consulted, so a classifier could learn it."""
    st = ["matches_gold", "off_topic", "on_topic_not_in_gold", "on_topic_not_in_gold"]
    kd = ["substantive", "substantive", "retrieval_failed", "provenance"]
    assert select_indices("relevance", st, kd) == [0, 3]


def test_none_filter_keeps_everything():
    st = ["off_topic"] * 3
    assert select_indices("none", st, ["substantive"] * 3) == [0, 1, 2]


def test_random_is_volume_matched_to_oracle_per_claim():
    import random as _r

    st = ["matches_gold", "off_topic", "on_topic_not_in_gold", "matches_gold", "off_topic"]
    kd = ["substantive"] * 5
    n_oracle = len(select_indices("oracle", st, kd))
    for seed in range(20):
        idx = select_indices("random", st, kd, rng=_r.Random(seed))
        assert len(idx) == n_oracle
        assert idx == sorted(set(idx))


def test_random_empties_exactly_when_oracle_does():
    """Keeps the two arms paired on claim coverage, not just on item count."""
    import random as _r

    st = ["off_topic", "on_topic_not_in_gold"]
    kd = ["substantive"] * 2
    assert select_indices("oracle", st, kd) == []
    assert select_indices("random", st, kd, rng=_r.Random(0)) == []


def test_random_without_rng_is_refused():
    import pytest

    with pytest.raises(ValueError, match="rng"):
        select_indices("random", ["matches_gold"], ["substantive"])


def test_unknown_filter_is_rejected():
    import pytest

    with pytest.raises(ValueError, match="unknown filter"):
        select_indices("cheat", [], [])


def test_missing_injection_selects_exactly_the_gaps():
    assert select_gold_indices("missing", [True, False, True, False, False]) == [1, 3, 4]


def test_all_injection_selects_everything():
    assert select_gold_indices("all", [True, False, True]) == [0, 1, 2]


def test_found_injection_is_count_matched_to_missing():
    """Same added volume, no new information — the control for augment_missing."""
    import random as _r

    found = [True, True, True, False, False]  # 2 missing, 3 available to draw from
    for seed in range(20):
        idx = select_gold_indices("found", found, rng=_r.Random(seed))
        assert len(idx) == 2
        assert all(found[i] for i in idx)


def test_found_injection_degrades_when_pool_is_too_small():
    """A low-recall claim has too few found findings to match; take what exists."""
    import random as _r

    found = [True, False, False, False]  # 3 missing, only 1 found
    assert select_gold_indices("found", found, rng=_r.Random(0)) == [0]


def test_found_injection_is_empty_when_nothing_is_missing():
    import random as _r

    assert select_gold_indices("found", [True, True], rng=_r.Random(0)) == []


def test_unknown_injection_is_rejected():
    import pytest

    with pytest.raises(ValueError, match="unknown injection"):
        select_gold_indices("cheat", [True])
