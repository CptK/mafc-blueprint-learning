import numpy as np
import pandas as pd
from ezmm import MultimodalSequence
from ezmm.common.items import Image, Video

from mafc.common.logger import logger
from mafc.common.modeling.message import Message

AVAILABLE_MODELS = pd.read_csv("config/available_models.csv", skipinitialspace=True)


def model_specifier_to_shorthand(specifier: str) -> tuple[str, str]:
    """Returns model shorthand and name for the given specifier."""
    try:
        platform, model_name = specifier.split(":")
    except Exception as e:
        print(e)
        raise ValueError(
            f'Invalid model specification "{specifier}". Check "config/available_models.csv" for available\
                          models. Standard format "<PLATFORM>:<Specifier>".'
        )

    match = (AVAILABLE_MODELS["Platform"] == platform) & (AVAILABLE_MODELS["Name"] == model_name)
    if not np.any(match):
        raise ValueError(f"Specified model '{specifier}' not available.")
    shorthand = AVAILABLE_MODELS[match]["Shorthand"].iloc[0]
    return shorthand, model_name


def model_shorthand_to_full_specifier(shorthand: str) -> str:
    match = AVAILABLE_MODELS["Shorthand"] == shorthand
    platform = AVAILABLE_MODELS["Platform"][match].iloc[0]
    model_name = AVAILABLE_MODELS["Name"][match].iloc[0]
    return f"{platform}:{model_name}"


def get_model_context_window(name: str) -> int:
    """Returns the number of tokens that fit into the context of the model at most."""
    if name not in AVAILABLE_MODELS["Shorthand"].to_list():
        name, _ = model_specifier_to_shorthand(name)
    return int(AVAILABLE_MODELS["Context window"][AVAILABLE_MODELS["Shorthand"] == name].iloc[0])


def get_model_api_pricing(name: str) -> tuple[float, float]:
    """Returns the cost per 1M input tokens and the cost per 1M output tokens for the
    specified model."""
    if name not in AVAILABLE_MODELS["Shorthand"].to_list():
        name, _ = model_specifier_to_shorthand(name)
    input_cost = float(
        AVAILABLE_MODELS["Cost per 1M input tokens"][AVAILABLE_MODELS["Shorthand"] == name].iloc[0]
    )
    output_cost = float(
        AVAILABLE_MODELS["Cost per 1M output tokens"][AVAILABLE_MODELS["Shorthand"] == name].iloc[0]
    )
    return input_cost, output_cost


def abbreviate(text: str, edge_chars: int = 250) -> str:
    """Return `text` with its middle elided if it is longer than twice `edge_chars`.

    Failed API calls log their input so the request can be reconstructed, but a full
    prompt runs to tens of thousands of characters and buries the error that prompted
    the log line. The head and tail are the identifying parts -- task framing at the
    front, the claim and the trailing instruction at the back -- so keep those.
    """
    if len(text) <= 2 * edge_chars:
        return text
    return f"{text[:edge_chars]} ... [{len(text) - 2 * edge_chars} chars omitted] ... {text[-edge_chars:]}"


def _rebuilt(data: list) -> MultimodalSequence:
    """Wrap an already-resolved element list without sending it back through parsing.

    `MultimodalSequence(*data)` re-runs reference resolution over every string, so any
    `<image:N>` left as plain text is turned back into an attachment. Callers upstream
    deliberately demote media to its bare tag (`deduplicate_media(keep_reference_text=True)`,
    `label_media_references`), and rebuilding through the constructor would undo all of
    it on the way to the provider. Mirrors what `Prompt.with_videos_as_frames` does.
    """
    result = MultimodalSequence.__new__(MultimodalSequence)
    result.data = data
    return result


def with_videos_as_frames(content: MultimodalSequence, n_frames: int = 5) -> MultimodalSequence:
    """Return content with videos replaced by sampled image frames."""
    from mafc.common.modeling.prompt import Prompt

    if isinstance(content, Prompt):
        return content.with_videos_as_frames(n_frames)
    new_data = []
    for item in content.data:
        if isinstance(item, Video):
            frames = item.sample_frames(n_frames, format="jpeg")
            for frame_bytes in frames:
                new_data.append(Image(binary_data=frame_bytes))
        else:
            new_data.append(item)
    return _rebuilt(new_data)


def messages_with_videos_as_frames(messages: list[Message], n_frames: int = 5) -> list[Message]:
    """Return messages with all video content normalized into sampled frames."""
    return [
        Message(role=message.role, content=with_videos_as_frames(message.content, n_frames))
        for message in messages
    ]


def count_attached_images(messages: list[Message]) -> int:
    """Count the images a message list would upload, across all roles."""
    return sum(len(message.content.images) for message in messages)


def cap_attached_images(messages: list[Message], max_images: int | None) -> list[Message]:
    """Bound the number of attached images over a whole request.

    Providers reject the request outright once it carries more images than they accept,
    so the ceiling has to hold across the message list rather than within any single
    prompt. Enforcing it here, at the last step before a request is formatted, makes
    this the only place that decides how many images go out: it runs after videos have
    become frames, where a sampled video costs one image per frame, and it covers every
    agent rather than the one that happened to overflow.

    Images past the ceiling are replaced by their reference tag, the same substitution
    `deduplicate_media` makes, so surrounding prose keeps naming the media it discusses
    and a model asked to report media by tag can still answer about it. The earliest
    images survive, matching how the per-provider token budget already truncates.
    """
    if max_images is None:
        return messages

    total = count_attached_images(messages)
    if total <= max_images:
        return messages

    logger.warning(
        f"Request carries {total} images, above the {max_images} ceiling. "
        f"Demoting the last {total - max_images} to reference tags."
    )
    remaining = max_images
    capped: list[Message] = []
    for message in messages:
        new_data: list = []
        for element in message.content.data:
            if isinstance(element, Image):
                if remaining > 0:
                    remaining -= 1
                    new_data.append(element)
                else:
                    new_data.append(element.reference)
            else:
                new_data.append(element)
        capped.append(Message(role=message.role, content=_rebuilt(new_data)))
    return capped
