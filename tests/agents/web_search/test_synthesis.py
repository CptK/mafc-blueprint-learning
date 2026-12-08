from __future__ import annotations

import shutil
from pathlib import Path
from typing import cast

from ezmm import MultimodalSequence
from ezmm.common.items import Image

from mafc.agents.web_search.agent import WebSearchAgent
from mafc.agents.web_search.synthesis import summarize_observation
from mafc.common.evidence import Evidence
from mafc.common.modeling.prompt import Prompt

from tests.agents.web_search.helpers import (
    DummyAction,
    FakeRetriever,
    FakeSearchTool,
    SequencedModel,
    make_search_result,
    make_session,
)

ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"


def test_falls_back_when_summary_is_failure_text() -> None:
    planner = SequencedModel(outputs=['{"queries":["q1"],"done":true}'])
    summarizer = SequencedModel(outputs=["Failed to generate a response.", "Failed to generate a response."])
    search_tool = FakeSearchTool({"q1": make_search_result("q1", ["https://a.example.com"])})
    retriever = FakeRetriever({"https://a.example.com": "retrieved content"})
    agent = WebSearchAgent(
        main_model=planner,
        summarization_model=summarizer,
        search_tool=search_tool,
        retriever=retriever,
    )

    out = agent.run(make_session("Any task"))

    assert out.result is None
    assert len(out.evidences) == 0


def test_synthesize_from_evidences_returns_string() -> None:
    summarizer = SequencedModel(outputs=['{"synthesis":"The event happened in Greece."}'])
    agent = WebSearchAgent(
        main_model=SequencedModel(outputs=[]),
        summarization_model=summarizer,
        search_tool=FakeSearchTool({}),
        retriever=FakeRetriever({}),
    )
    evidences = [
        Evidence(
            raw=Prompt(text="Greece article text"),
            action=DummyAction(),
            source="https://example.com",
            takeaways=Prompt(text="The event happened in Greece."),
        )
    ]

    result = agent.synthesize_from_evidences("Where did it happen?", evidences)

    assert isinstance(result, str)
    assert "Greece" in result


class _CapturingModel(SequencedModel):
    """Records the assembled message content, which SequencedModel.calls stringifies away."""

    def __init__(self, outputs: list[str]):
        super().__init__(outputs=outputs)
        self.contents: list[MultimodalSequence] = []

    def _do_generate(self, messages):
        self.contents.append(messages[0].content)
        return super()._do_generate(messages)


def _page_with_images(tmp_path: Path) -> tuple[MultimodalSequence, list]:
    """Build a scraped page the way the retriever does: media inline in the text."""
    paths = []
    for name, asset in (("a.jpg", "Greece.jpeg"), ("b.jpg", "Paris.avif")):
        path = tmp_path / name
        shutil.copy(ASSETS_DIR / asset, path)
        paths.append(path)
    img_a, img_b = (cast(Image, Image(file_path=p)) for p in paths)
    page = MultimodalSequence(
        f"Intro paragraph. {img_a.reference} Body paragraph. {img_b.reference} Closing."
    )
    return page, list(page.images) + list(page.videos)


def test_summarize_observation_attaches_each_image_once(tmp_path: Path) -> None:
    # Regression: the page text names every item, and MultimodalSequence resolves those
    # names back into attachments. Appending media_items on top used to upload each
    # picture a second time, blowing past the provider's 100-image limit.
    page, media_items = _page_with_images(tmp_path)
    model = _CapturingModel(outputs=['{"facts":["f"],"no_relevant_content":false}'])

    summarize_observation(
        model=model,
        instruction="q",
        observation=str(page).strip(),
        media_items=media_items,
    )

    attached = model.contents[0].images
    assert len(attached) == len(media_items) == 2
    assert len(set(attached)) == 2


def test_summarize_observation_keeps_roster_tags_as_text(tmp_path: Path) -> None:
    # The roster must stay legible so the model can answer with reference tags.
    page, media_items = _page_with_images(tmp_path)
    model = _CapturingModel(outputs=['{"facts":["f"],"no_relevant_content":false}'])

    summarize_observation(
        model=model,
        instruction="q",
        observation=str(page).strip(),
        media_items=media_items,
    )

    tail = "".join(block for block in model.contents[0].data if isinstance(block, str))
    for item in media_items:
        assert item.reference in tail


def test_summarize_observation_maps_relevance_by_ref(tmp_path: Path) -> None:
    page, media_items = _page_with_images(tmp_path)
    target = media_items[1]
    model = _CapturingModel(
        outputs=[
            '{"facts":["f"],"no_relevant_content":false,'
            f'"media":[{{"ref":"{target.reference}","relevant":true}}]}}'
        ]
    )

    _summary, relevant, _resp = summarize_observation(
        model=model,
        instruction="q",
        observation=str(page).strip(),
        media_items=media_items,
    )

    assert relevant == [target]
