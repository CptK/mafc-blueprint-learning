"""Tests for recovering a pipeline run's evidence from its recorded judge prompt.

The parsing is fiddly in one specific way that a naive split gets wrong: evidence
summaries are themselves bullet lists, so only a line starting exactly
``- Source:`` begins a new item.
"""

from __future__ import annotations

import json

import pytest

from mafc.eval.veritas.gt_evidence.pipeline_evidence import (
    claim_id_from_trace_path,
    load_pipeline_evidence,
    parse_evidence_block,
)

from pathlib import Path

PROMPT = """Claim:
"Some claim"

Allowed labels:
- intact: ...

Accepted evidence:
- Source: https://snopes.example/a
  Summary: - Kimble is a fictional character.
- The account is satire.
- Source: https://reuters.example/b
  Summary: The photo dates from 2019.
  Referent status: SAME MEDIA CONFIRMED — an exact visual copy of the claim's media appears on this page.
- Source:
  Summary: No provenance could be established for this media.

Return strict JSON only with schema:
{"label":"..."}"""


def test_bulleted_summaries_do_not_split_items():
    """A summary's own '- ' bullets must not be mistaken for new evidence items."""
    evidences = parse_evidence_block(PROMPT)
    assert len(evidences) == 3
    assert evidences[0].source == "https://snopes.example/a"
    assert "The account is satire." in str(evidences[0].raw)


def test_referent_annotation_is_dropped_by_default():
    """Gold evidence has no referent counterpart, so keeping it would confound comparisons."""
    evidences = parse_evidence_block(PROMPT)
    assert all("Referent status" not in str(e.raw) for e in evidences)
    assert "2019" in str(evidences[1].raw)


def test_referent_annotation_can_be_kept():
    evidences = parse_evidence_block(PROMPT, keep_referent=True)
    assert "SAME MEDIA CONFIRMED" in str(evidences[1].raw)


def test_unattributed_source_is_labelled():
    assert parse_evidence_block(PROMPT)[2].source == "unattributed"


def test_sourceless_item_survives_line_collapse():
    """The recorded prompt is a serialized MultimodalSequence, and serialization
    joins "- Source: " with the summary line that follows it when the source is
    empty. Dropping those items would lose the media agent's own provenance and
    geolocation findings on roughly half the claims."""
    prompt = (
        "Accepted evidence:\n"
        "- Source: https://a.example\n"
        "  Summary: First item.\n"
        "- Source:   Summary: No provenance could be established for this media.\n\n"
        "Return strict JSON only"
    )
    evidences = parse_evidence_block(prompt)
    assert len(evidences) == 2
    assert evidences[1].source == "unattributed"
    assert "No provenance" in str(evidences[1].raw)


def test_media_tokens_stripped_so_no_registry_is_needed():
    prompt = "Accepted evidence:\n- Source: u\n  Summary: see <image:99999> here\n\nReturn strict JSON only"
    evidences = parse_evidence_block(prompt)
    assert "<image:99999>" not in str(evidences[0].raw)


def test_unresolvable_media_raises_actionable_error_when_kept():
    prompt = "Accepted evidence:\n- Source: u\n  Summary: see <image:99999>\n\nReturn strict JSON only"
    with pytest.raises(ValueError, match="set_ezmm_path"):
        parse_evidence_block(prompt, run="somerun", strip_media=False)


def test_prompt_without_evidence_section():
    assert parse_evidence_block("Claim:\nx\n\nReturn strict JSON only") == []


def test_run_is_recorded_on_the_action():
    evidences = parse_evidence_block(PROMPT, run="run-a")
    assert evidences[0].action.run == "run-a"
    assert evidences[0].action.name == "retrieved_by_pipeline"


def test_claim_id_parsing():
    assert claim_id_from_trace_path(Path("benchmark_101837.fact_check_trace.json")) == "101837"
    assert claim_id_from_trace_path(Path("benchmark_55.strategy_trace.json")) == "55"


def test_load_skips_traces_without_a_judge_prompt(tmp_path):
    """A claim that never reached the judge differs from one the judge saw nothing for."""
    traces = tmp_path / "traces"
    traces.mkdir()
    (traces / "benchmark_1.fact_check_trace.json").write_text(
        json.dumps({"judge_run": {"prompt_messages": [{"role": "user", "content": {"text": PROMPT}}]}})
    )
    (traces / "benchmark_2.fact_check_trace.json").write_text(json.dumps({"judge_run": {}}))
    loaded = load_pipeline_evidence(tmp_path)
    assert set(loaded) == {"1"}
    assert len(loaded["1"]) == 3
