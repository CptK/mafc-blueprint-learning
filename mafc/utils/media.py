from __future__ import annotations

from ezmm import MultimodalSequence
from ezmm.common.items import Image, Item, Video


def extract_media_items(goal: MultimodalSequence) -> list[Image | Video]:
    items: list[Image | Video] = []
    items.extend(goal.images)
    items.extend(goal.videos)
    return items


def deduplicate_media(
    seq: MultimodalSequence, keep_reference_text: bool = False
) -> MultimodalSequence:
    """Return a new MultimodalSequence with duplicate media items removed.

    Two items are considered duplicates if they share the same ezmm item id
    (same kind + registry id) or the same SHA-256 file hash. The first
    occurrence of each item is kept; subsequent duplicates are dropped.
    Non-media elements (strings) are always kept as-is.

    ``keep_reference_text`` replaces each dropped duplicate with its plain
    reference tag (``<image:3>``) rather than deleting it. The payload is still
    uploaded once, but the later mentions stay legible. Use it where the tag
    carries meaning beyond the pixels — the fact-check planner names the media a
    task targeted in its delegated-task history, and silently dropping those tags
    would leave the planner unable to tell which item it had already investigated.
    """
    seen_item_ids: set[tuple[str, int]] = set()
    seen_hashes: set[str] = set()
    new_data: list[str | Item] = []

    def _drop(element: Item) -> None:
        if keep_reference_text:
            new_data.append(element.reference)

    for element in seq.data:
        if not isinstance(element, Item):
            new_data.append(element)
            continue

        item_key = (element.kind, element.id)
        if item_key in seen_item_ids:
            _drop(element)
            continue

        item_hash = element.sha256
        if item_hash in seen_hashes:
            _drop(element)
            continue

        seen_item_ids.add(item_key)
        seen_hashes.add(item_hash)
        new_data.append(element)

    result = MultimodalSequence.__new__(MultimodalSequence)
    result.data = new_data
    return result


def label_media_references(seq: MultimodalSequence) -> MultimodalSequence:
    """Insert each media item's reference tag as text immediately before it.

    Attached media otherwise arrives at the model unlabeled: the payload carries a
    bare image block, and the only place a name appears is the prompt's separate
    modality line, which lists claim media in attachment order. The binding between
    a name and its pixels is therefore positional, and evidence media never appears
    on that line at all, so it has no name anywhere in the prompt.

    Labeling makes the binding explicit and matches the guidance to caption each
    image when several are present. The tag survives as plain text rather than being
    re-parsed, so it costs a handful of tokens and attaches nothing extra.
    """
    new_data: list[str | Item] = []
    for element in seq.data:
        if isinstance(element, Item):
            new_data.append(element.reference)
        new_data.append(element)

    result = MultimodalSequence.__new__(MultimodalSequence)
    result.data = new_data
    return result


def parse_media_relevance(
    entries: list[dict],
    media_items: list[Image | Video],
) -> list[Image | Video]:
    """Filter media_items to those a model marked as relevant.

    Expects entries of the form [{"ref": "<image:3>", "relevant": true}, ...],
    where ref is the item's reference tag as listed in the prompt's media roster.

    A 1-based "index" into media_items is accepted as a fallback, for models that
    answer positionally anyway and for responses recorded before the ref-keyed
    protocol. Ordinals are unreliable once media is attached inline at its position
    in the source text, since images and videos interleave there in an order that
    differs from media_items, so prefer the ref.
    """
    by_ref = {item.reference: item for item in media_items}
    relevant: list[Image | Video] = []
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("relevant"):
            continue
        item = by_ref.get(str(entry.get("ref", "")).strip())
        if item is None:
            try:
                idx = int(entry["index"]) - 1
            except (KeyError, ValueError, TypeError):
                continue
            if not 0 <= idx < len(media_items):
                continue
            item = media_items[idx]
        if item.reference not in seen:
            seen.add(item.reference)
            relevant.append(item)
    return relevant


def build_media_json_instruction(
    media_items: list[Image | Video],
    context: str = "The content",
) -> str:
    """Build the prompt fragment that instructs a model to assess media relevance.

    The fragment names every item by its reference tag and asks the model to answer
    with those tags. Media reaches the model inline, at its position in the source
    text, so there is no numbered block to count against: an ordinal would require
    counting occurrences across the whole document, and would then have to survive
    videos being expanded into sampled frames downstream. The tag is stable through
    both.

    Returns an empty string when media_items is empty so callers can
    unconditionally concatenate it into a prompt.
    """
    if not media_items:
        return ""
    parts = []
    n_images = sum(1 for m in media_items if isinstance(m, Image))
    n_videos = sum(1 for m in media_items if isinstance(m, Video))
    if n_images:
        parts.append(f"{n_images} image(s)")
    if n_videos:
        parts.append(f"{n_videos} video(s)")
    roster = " ".join(item.reference for item in media_items)
    return (
        f"\n{context} also contains {' and '.join(parts)}, shown inline above and "
        f"listed here:\n{roster}\n"
        'Include a "media" key in the JSON: a list of objects with "ref" (one tag from '
        'the list above, copied exactly) and "relevant" (true/false) for each media item.\n'
    )
