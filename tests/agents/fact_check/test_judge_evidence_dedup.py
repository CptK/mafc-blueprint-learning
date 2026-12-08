"""Judge-input assembly: what survives dedup before the judge sees it.

The judge is handed Evidence objects only, so anything dropped here never reaches
the verdict.
"""

from __future__ import annotations

from ezmm import MultimodalSequence

from mafc.agents.fact_check.agent import dedupe_evidences_for_judge
from mafc.common.action import Action
from mafc.common.evidence import Evidence


class _Action(Action):
    def __init__(self, name: str):
        self.name = name
        self._save_parameters({"name": name})


def _evidence(source: str, action_name: str, text: str) -> Evidence:
    return Evidence(
        raw=MultimodalSequence(text),
        action=_Action(action_name),
        source=source,
        takeaways=MultimodalSequence(text),
    )


def test_distinct_media_findings_all_survive() -> None:
    """Every media finding shares <image:N> as its source but answers a different question."""
    evidences = [
        _evidence("<image:1>", "reverse_image_search", "No provenance could be established."),
        _evidence("<image:1>", "geolocate", "Most likely location: Greece"),
        _evidence("<image:1>", "detect_trufor_manipulation", "TruFor score: 0.81"),
        _evidence("<image:1>", "sightengine_detection", "ai_generated_score: 0.93"),
    ]

    kept = dedupe_evidences_for_judge(evidences)

    assert [e.action.name for e in kept] == [
        "reverse_image_search",
        "geolocate",
        "detect_trufor_manipulation",
        "sightengine_detection",
    ]


def test_repeated_hits_on_one_url_still_collapse() -> None:
    """Two queries surfacing the same page is the duplication this dedup exists for."""
    evidences = [
        _evidence("https://example.com/a", "inspect_web_source", "First summary."),
        _evidence("https://example.com/a", "inspect_web_source", "Same page, other query."),
        _evidence("https://example.com/b", "inspect_web_source", "Another page."),
    ]

    kept = dedupe_evidences_for_judge(evidences)

    assert [e.source for e in kept] == ["https://example.com/a", "https://example.com/b"]
    assert str(kept[0].takeaways) == "First summary."


def test_same_url_from_different_actions_is_kept() -> None:
    """RIS confirming the media is on a page is a different finding from the page's text."""
    evidences = [
        _evidence("https://example.com/a", "reverse_image_search", "EXACT copy of the media."),
        _evidence("https://example.com/a", "inspect_web_source", "The page reports on a 2019 flood."),
    ]

    kept = dedupe_evidences_for_judge(evidences)

    assert len(kept) == 2


def test_order_is_preserved_and_first_wins() -> None:
    evidences = [
        _evidence("<image:1>", "geolocate", "Greece"),
        _evidence("<image:1>", "geolocate", "Italy"),
    ]

    kept = dedupe_evidences_for_judge(evidences)

    assert len(kept) == 1
    assert str(kept[0].takeaways) == "Greece"
