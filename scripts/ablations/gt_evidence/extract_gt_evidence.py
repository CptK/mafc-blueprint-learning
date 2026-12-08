#!/usr/bin/env python3
"""Step 1 of the ground-truth-evidence ablation: article -> source-attributed findings.

    python scripts/ablations/gt_evidence/extract_gt_evidence.py \
        --data-dir data/veritas_2026_q1_with_fact_checks

Reads `article_content` from claims.json, extracts the evidence the fact-checker
actually gathered, and writes `gt_evidence.json` next to claims.json. The
fact-checker's own rating is stored in a separate `verdict_summary` field so
step 2 can withhold it.

Cached per claim id: re-running costs nothing for claims already extracted, and
an interrupted run resumes where it stopped. `--force` re-extracts everything.

Claims flagged `rectified` are handled specially — the dataset claim is a
corrected restatement while the article debunks the original, so `original_claim`
is passed through and the extractor orients each finding against the corrected
version.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from mafc.common.logger import logger
from mafc.common.modeling import make_model
from mafc.eval.veritas.gt_evidence.extractor import GroundTruthEvidenceExtractor
from mafc.eval.veritas.gt_evidence.models import GroundTruthEvidence, load_gt_evidence, save_gt_evidence

_SAVE_EVERY = 20  # persist after every N completions
_MAX_RETRIES = 3
_RETRY_BACKOFF = 5  # seconds; doubles on each retry


def _load_claims(data_dir: Path) -> list[dict]:
    claims_path = data_dir / "claims.json"
    if not claims_path.exists():
        raise FileNotFoundError(f"claims.json not found in {data_dir}")
    with open(claims_path) as f:
        return json.load(f)["claims"]


def _report_coverage(claims: list[dict], evidence: dict[str, GroundTruthEvidence], label: str) -> None:
    """Print what the extraction actually covers.

    Coverage is reported explicitly because the failure mode that matters here is
    silent shrinkage: claims that drop out leave a smaller, easier eval set and a
    ceiling that looks better than it is.
    """
    total = len(claims)
    extracted = [e for e in evidence.values() if e.items]
    # Two very different reasons a claim can be missing, and they call for different
    # actions: an empty extraction is settled (the article carried nothing, retrying
    # changes nothing), while an absent one never produced a parseable response and
    # is worth re-running. Collapsing them hides which one you have.
    empty = [cid for cid, e in evidence.items() if not e.items]
    unattempted = total - len(extracted) - len(empty)

    n_items = sum(len(e.items) for e in extracted)
    aspects: dict[str, int] = {}
    for e in extracted:
        for item in e.items:
            aspects[item.aspect] = aspects.get(item.aspect, 0) + 1
    with_verdict = sum(1 for e in extracted if e.verdict_summary)
    rectified = sum(1 for e in extracted if e.rectified)

    logger.info(
        f"[{label}] Coverage: {len(extracted)}/{total} claims "
        f"({len(extracted) / total:.1%}) | {n_items} findings "
        f"({n_items / max(len(extracted), 1):.1f} per claim) | "
        f"verdict_summary on {with_verdict} | rectified {rectified}"
    )
    if aspects:
        logger.info(
            f"[{label}] Findings by aspect: " + ", ".join(f"{k}={v}" for k, v in sorted(aspects.items()))
        )
    if empty:
        logger.warning(
            f"[{label}] {len(empty)} claim(s) yielded no findings — the article carried no "
            f"usable evidence (scrape artifact or wrong page). Re-running will not change "
            f"this; step 2 skips them. Ids: {', '.join(sorted(empty)[:10])}"
            + (f" … +{len(empty) - 10} more" if len(empty) > 10 else "")
        )
    if unattempted:
        logger.warning(
            f"[{label}] {unattempted} claim(s) produced no parseable response — re-run to retry them."
        )


def _process_dir(
    data_dir: Path,
    extractor: GroundTruthEvidenceExtractor,
    workers: int,
    force: bool,
    limit: int | None,
    out: Path | None = None,
) -> None:
    out_path = out or data_dir / "gt_evidence.json"
    claims = _load_claims(data_dir)
    evidence: dict[str, GroundTruthEvidence] = {} if force else load_gt_evidence(out_path)

    no_article = [c for c in claims if not c.get("article_content")]
    if no_article:
        logger.warning(f"[{data_dir.name}] {len(no_article)} claim(s) have no article_content — skipped.")

    pending = [c for c in claims if c.get("article_content") and str(c["id"]) not in evidence]
    if limit is not None:
        pending = pending[:limit]

    if not pending:
        logger.info(f"[{data_dir.name}] All {len(evidence)} extractions already present.")
        _report_coverage(claims, evidence, data_dir.name)
        return

    logger.info(
        f"[{data_dir.name}] Extracting {len(pending)} claims "
        f"({len(evidence)} already cached) with {workers} workers…"
    )

    lock = threading.Lock()
    completed = 0
    failures = 0

    def _extract(claim: dict) -> tuple[str, GroundTruthEvidence | None]:
        claim_id = str(claim["id"])
        delay = _RETRY_BACKOFF
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                result = extractor.extract(
                    article_content=claim["article_content"],
                    claim_text=claim["text"],
                    claim_id=claim_id,
                    original_claim=claim.get("original_claim") if claim.get("rectified") else None,
                )
            except Exception as exc:  # transient API errors
                logger.warning(f"[{data_dir.name}] claim={claim_id} {type(exc).__name__}: {exc}")
                result = None
            if result is not None:
                return claim_id, result
            if attempt < _MAX_RETRIES:
                time.sleep(delay)
                delay *= 2
        return claim_id, None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_extract, c): c for c in pending}
        for future in as_completed(futures):
            claim = futures[future]
            try:
                claim_id, result = future.result()
            except Exception as exc:
                logger.warning(
                    f"[{data_dir.name}] Extraction failed for claim {claim['id']}: "
                    f"{type(exc).__name__}: {exc}"
                )
                result = None
                claim_id = str(claim["id"])

            with lock:
                if result is not None:
                    evidence[claim_id] = result
                else:
                    failures += 1
                completed += 1
                should_save = completed % _SAVE_EVERY == 0 or completed == len(pending)
                snapshot = dict(evidence) if should_save else None
                done_now = completed

            if snapshot is not None:
                save_gt_evidence(snapshot, out_path)
                logger.info(
                    f"[{data_dir.name}] {done_now}/{len(pending)}"
                    + (f" ({failures} failed)" if failures else "")
                    + "."
                )

    save_gt_evidence(evidence, out_path)
    logger.info(f"[{data_dir.name}] Saved {len(evidence)} extractions to {out_path}")
    _report_coverage(claims, evidence, data_dir.name)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data-dir",
        nargs="+",
        required=True,
        metavar="PATH",
        help="One or more dataset directories containing claims.json with article_content.",
    )
    parser.add_argument(
        "--model", default="gemini_3_flash", help="Extraction model (default: gemini_3_flash)."
    )
    parser.add_argument(
        "--max-response-length",
        type=int,
        default=20000,
        help="Max output tokens (default: 20000). The findings list can be long; the "
        "model default is too low and truncates mid-JSON.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Extraction temperature (default: 0.0 — this step should be reproducible).",
    )
    parser.add_argument("--workers", type=int, default=10, help="Parallel workers (default: 10).")
    parser.add_argument(
        "--limit", type=int, default=None, help="Extract at most N pending claims (for smoke tests)."
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-extract everything, ignoring gt_evidence.json."
    )
    parser.add_argument(
        "--out",
        default=None,
        metavar="PATH",
        help="Output file (default: <data-dir>/gt_evidence.json). Use a distinct path per "
        "extraction model to keep competing extractions side by side; step 2 reads any of "
        "them via --gt-evidence. Only valid with a single --data-dir.",
    )
    args = parser.parse_args()

    out = Path(args.out) if args.out else None
    if out is not None and len(args.data_dir) > 1:
        raise SystemExit("--out takes a single file path, so it cannot be combined with several --data-dir")

    model = make_model(args.model, temperature=args.temperature, max_response_length=args.max_response_length)
    extractor = GroundTruthEvidenceExtractor(model)

    for raw_path in args.data_dir:
        data_dir = Path(raw_path)
        if not data_dir.is_dir():
            logger.error(f"Not a directory: {data_dir}")
            continue
        _process_dir(data_dir, extractor, args.workers, args.force, args.limit, out=out)


if __name__ == "__main__":
    main()
