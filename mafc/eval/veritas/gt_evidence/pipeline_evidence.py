"""Recover the evidence a pipeline run actually gave its judge, from the run's traces.

The evidence set is read back out of the recorded judge prompt rather than from
the fact-check trace's own evidence list, for the same reason
``scripts/rejudge_traces.py`` does it: the prompt is what the verdict was
conditioned on. Anything dropped, deduplicated, or truncated between assembly and
the prompt would otherwise be counted as evidence the judge never saw.

Returns ``Evidence`` objects so callers can compare them against ground-truth
findings (test 1) or concatenate the two sets and re-judge (test 2).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from ezmm import MultimodalSequence

from mafc.common.action import Action
from mafc.common.evidence import Evidence
from mafc.eval.veritas.gt_evidence.extractor import strip_media_tokens

_EVIDENCE_HEADER = "Accepted evidence:"
_TRAILER = "Return strict JSON only"

# Evidence blocks render as "- Source: <src>\n  Summary: <text>". Summaries are
# themselves bullet lists, so splitting on a bare "- " would shred them; only a
# line beginning exactly "- Source:" starts a new item.
_ITEM_SPLIT = re.compile(r"(?m)^- Source:")

_REFERENT_LINE = re.compile(r"(?m)^\s*Referent status: .*$")

TRACE_GLOBS = ("traces/*.fact_check_trace.json", "traces/*.strategy_trace.json")
"""Both agents record a judge_run with the same prompt shape, so either kind replays."""


class RetrievedByPipeline(Action):
    """Provenance marker for evidence recovered from a pipeline run's judge prompt."""

    name = "retrieved_by_pipeline"

    def __init__(self, source: str, run: str | None = None):
        """Record which run produced this evidence.

        Args:
            source: The evidence source as rendered in the judge prompt.
            run: Name of the originating run directory, for auditability.
        """
        self._save_parameters(locals())
        self.source = source
        self.run = run


def claim_id_from_trace_path(path: Path) -> str:
    """``benchmark_101837.fact_check_trace.json`` -> ``101837``."""
    return path.name.split("_", 1)[1].split(".", 1)[0]


def _judge_user_text(trace: dict) -> str | None:
    judge_run = trace.get("judge_run") or {}
    for message in judge_run.get("prompt_messages") or []:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        return content.get("text") if isinstance(content, dict) else str(content)
    return None


def parse_evidence_block(
    user_text: str,
    *,
    run: str | None = None,
    keep_referent: bool = False,
    strip_media: bool = True,
):
    """Parse rendered evidence items out of a judge prompt's user message.

    Args:
        user_text: The full user message recorded in the trace.
        run: Run name recorded on each item's action.
        keep_referent: Keep the ``Referent status:`` annotation in the evidence
            text. Off by default — the annotation is a judge-facing hint derived
            from reverse image search, and ground-truth evidence has no
            counterpart, so leaving it in makes any combined-arm comparison a
            test of the referent machinery rather than of the evidence.
        strip_media: Drop ``<image:N>`` / ``<video:N>`` references. On by default
            so text comparison works without a registry: those ids were assigned
            in the originating run's ``temp/`` and do not resolve elsewhere.
            Pass False to keep the media — the caller must then have pointed ezmm
            at that run's ``temp/`` (see ``load_pipeline_evidence``), which is
            what re-judging on this evidence needs.

    Returns a list of ``Evidence``; empty when the prompt has no evidence section.
    """
    if _EVIDENCE_HEADER not in user_text:
        return []
    block = user_text.split(_EVIDENCE_HEADER, 1)[1].split(_TRAILER)[0]

    evidences: list[Evidence] = []
    for chunk in _ITEM_SPLIT.split(block)[1:]:
        source, _, body = chunk.partition("\n")
        if "Summary:" not in body and "Summary:" in source:
            # An item with no source renders as "- Source: \n  Summary: …", and the
            # blank remainder of that first line does not survive MultimodalSequence
            # normalization — the two lines arrive joined. Recovering the summary
            # instead of dropping the item matters: the sourceless items are the
            # media agent's own provenance and geolocation findings.
            source, body = "", source
        source = source.strip()
        summary = body.split("Summary:", 1)[1] if "Summary:" in body else body
        if not keep_referent:
            summary = _REFERENT_LINE.sub("", summary)
        if strip_media:
            summary = strip_media_tokens(summary)
        summary = summary.strip()
        if not summary:
            continue
        try:
            raw = MultimodalSequence(summary)
        except ValueError as e:  # unresolvable <image:N> from another run's registry
            raise ValueError(
                f"{e} — evidence media belongs to run {run!r}. Either call "
                f"ezmm.set_ezmm_path(<run_dir>/'temp') first, or pass strip_media=True."
            ) from e
        evidences.append(
            Evidence(
                raw=raw,
                action=RetrievedByPipeline(source=source or "unattributed", run=run),
                source=source or "unattributed",
            )
        )
    return evidences


def load_pipeline_evidence(
    run_dir: str | Path, *, keep_referent: bool = False, strip_media: bool = True
) -> dict[str, list[Evidence]]:
    """Load ``{claim_id: [Evidence, ...]}`` for every trace in ``run_dir``.

    Claims whose trace records no judge prompt (the run errored before judging)
    are omitted rather than mapped to an empty list, so callers can tell "the
    judge saw nothing" apart from "this claim never reached the judge".

    With ``strip_media=False`` the caller must first point ezmm at this run's
    media registry::

        ezmm.set_ezmm_path(Path(run_dir) / "temp")
    """
    run_dir = Path(run_dir)
    out: dict[str, list[Evidence]] = {}
    for pattern in TRACE_GLOBS:
        for path in sorted(run_dir.glob(pattern)):
            with open(path) as f:
                trace = json.load(f)
            user_text = _judge_user_text(trace)
            if user_text is None:
                continue
            out[claim_id_from_trace_path(path)] = parse_evidence_block(
                user_text, run=run_dir.name, keep_referent=keep_referent, strip_media=strip_media
            )
    return out
