import shutil
from pathlib import Path
from typing import cast

import pytest
from ezmm import MultimodalSequence
from ezmm.common.items import Image, Video

from mafc.common.modeling.message import Message, MessageRole
from mafc.common.modeling.model import Model
from mafc.utils.media import deduplicate_media
from mafc.common.modeling.utils import (
    abbreviate,
    cap_attached_images,
    count_attached_images,
    with_videos_as_frames,
    get_model_api_pricing,
    get_model_context_window,
    model_shorthand_to_full_specifier,
    model_specifier_to_shorthand,
)

ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"


def test_model_specifier_and_shorthand_mapping() -> None:
    shorthand, model_name = model_specifier_to_shorthand("OPENAI:gpt-5-mini-2025-08-07")
    assert shorthand == "gpt_5_mini"
    assert model_name == "gpt-5-mini-2025-08-07"
    assert model_shorthand_to_full_specifier("gpt_5_mini") == "OPENAI:gpt-5-mini-2025-08-07"


def test_model_specifier_invalid_raises() -> None:
    with pytest.raises(ValueError):
        model_specifier_to_shorthand("invalid")

    with pytest.raises(ValueError):
        model_specifier_to_shorthand("OPENAI:does-not-exist")


def test_context_window_and_pricing_lookup() -> None:
    assert get_model_context_window("gpt_5_mini") == 272000
    assert get_model_context_window("OPENAI:gpt-5-mini-2025-08-07") == 272000
    assert get_model_api_pricing("gpt_5_mini") == (0.25, 2.0)


def test_abbreviate_keeps_short_text_verbatim() -> None:
    assert abbreviate("") == ""
    assert abbreviate("short") == "short"
    # The threshold is inclusive: exactly 2*edge_chars still fits without eliding.
    assert abbreviate("x" * 500) == "x" * 500


def test_abbreviate_elides_middle_and_keeps_both_edges() -> None:
    text = "HEAD" + "x" * 5000 + "TAIL"
    out = abbreviate(text)

    assert out.startswith("HEAD")
    assert out.endswith("TAIL")
    assert "..." in out
    assert f"[{len(text) - 500} chars omitted]" in out
    # Both edges survive at full width; only the middle is dropped.
    assert out[:250] == text[:250]
    assert out[-250:] == text[-250:]


def test_abbreviate_edge_chars_is_configurable() -> None:
    text = "y" * 10_000
    assert len(abbreviate(text, edge_chars=10)) < len(abbreviate(text, edge_chars=1000))
    assert abbreviate(text, edge_chars=10).startswith("y" * 10)


# --- media normalization before a request goes out ---


def _img(tmp_path: Path, name: str, asset: str = "Greece.jpeg") -> Image:
    path = tmp_path / name
    shutil.copy(ASSETS_DIR / asset, path)
    return cast(Image, Image(file_path=path))


def _user(content: MultimodalSequence) -> Message:
    return Message(role=MessageRole.USER, content=content)


def test_with_videos_as_frames_keeps_demoted_tags_as_text(tmp_path: Path) -> None:
    # Regression: the fallback branch used to rebuild through MultimodalSequence(*data),
    # which re-parsed every reference tag back into an attachment and undid the
    # deduplication done by the agents upstream.
    img = _img(tmp_path, "a.jpg")
    seq = MultimodalSequence(f"Intro {img.reference} and again {img.reference} end.")
    assert len(seq.images) == 2

    deduped = deduplicate_media(seq, keep_reference_text=True)
    assert len(deduped.images) == 1

    assert len(with_videos_as_frames(deduped, 5).images) == 1


def test_count_attached_images_spans_messages(tmp_path: Path) -> None:
    a, b = _img(tmp_path, "a.jpg"), _img(tmp_path, "b.jpg", "Paris.avif")
    messages = [_user(MultimodalSequence("x", a)), _user(MultimodalSequence("y", b))]
    assert count_attached_images(messages) == 2


def test_cap_attached_images_passes_through_under_ceiling(tmp_path: Path) -> None:
    img = _img(tmp_path, "a.jpg")
    messages = [_user(MultimodalSequence("x", img))]
    assert cap_attached_images(messages, 100) is messages
    assert cap_attached_images(messages, None) is messages


def test_cap_attached_images_demotes_overflow_to_tags(tmp_path: Path) -> None:
    images = [_img(tmp_path, f"{i}.jpg") for i in range(4)]
    # Distinct files, so nothing is deduplicated away before the cap.
    seq = MultimodalSequence("start", *images)
    capped = cap_attached_images([_user(seq)], 2)

    assert count_attached_images(capped) == 2
    assert capped[0].content.images == images[:2]
    # The dropped items stay named in the text rather than vanishing.
    tail = "".join(b for b in capped[0].content.data if isinstance(b, str))
    assert images[2].reference in tail
    assert images[3].reference in tail


def test_cap_attached_images_counts_across_the_whole_request(tmp_path: Path) -> None:
    a, b, c = (_img(tmp_path, f"{n}.jpg") for n in ("a", "b", "c"))
    messages = [
        Message(role=MessageRole.SYSTEM, content=MultimodalSequence("sys", a)),
        _user(MultimodalSequence("usr", b, c)),
    ]
    capped = cap_attached_images(messages, 2)

    assert count_attached_images(capped) == 2
    assert capped[0].content.images == [a]
    assert capped[1].content.images == [b]


def test_prepare_messages_counts_video_frames_against_the_ceiling(tmp_path: Path) -> None:
    # A video costs one image per sampled frame, so the cap has to run after expansion.
    class _Recorder(Model):
        max_images_per_request = 3

        def _do_generate(self, messages):  # pragma: no cover - never called
            raise AssertionError

    model = _Recorder(specifier="OPENAI:gpt-5-mini-2025-08-07", video_frames_to_sample=5)
    video = Video(file_path=ASSETS_DIR / "veritas_q1-2026_20120_real.mp4")

    prepared = model._prepare_messages([_user(MultimodalSequence("clip", video))])

    assert count_attached_images(prepared) == 3
