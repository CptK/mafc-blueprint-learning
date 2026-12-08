"""Carve out the claims where retrieval did its job, so a strategy A/B is not a retrieval A/B.

Retrieval failure dominates the pipeline's error: the recall-quartile block in
``evidence_comparison_report.txt`` shows MSE falling from 0.50 in the lowest-recall
quartile to 0.15 in the highest. Any comparison run over the full split therefore
measures mostly which arm happened to fetch more pages, and a real difference in
how evidence is *used* is buried under that variance.

This module scores every claim's retrieval health from artifacts that already
exist, then selects the subset where the retrieval channel was close to clean.
Three independent signals, each answering a different failure mode:

``failed_share``       — the share of the judge's evidence that was an unfetchable
                         page. This is retrieval failing loudly: the item is in the
                         prompt as a stub, so the judge sees a gap where a source
                         should be.
``recall_reachable``   — the share of *reachable* gold findings the pipeline
                         actually got. This is retrieval failing quietly, and it is
                         the signal that tracks error. Restricting to reachable
                         findings keeps the cutoff rule from being charged to
                         retrieval (see ``accessibility.py``).
``unreachable_share``  — the share of gold findings no cutoff-respecting run could
                         ever reach. Not a retrieval failure at all, but a claim
                         whose evidence is mostly out of bounds is unwinnable for
                         reasons that have nothing to do with the arm under test,
                         so it is excluded on the same grounds.

``min_pipeline_items`` guards the degenerate case the first signal invites: a claim
where nothing was fetched has a failed_share of zero and no failures to speak of,
because there was no retrieval to fail.

**The selection bias, stated up front.** ``recall_reachable`` and ``failed_share``
are properties of a *run*, not of a claim, so a subset chosen on one arm's numbers
is chosen on that arm's good luck and will flatter it. Measured across the two runs
in this repo that carry a comparison, per-claim reachable recall correlates 0.64
and the clean sets overlap at Jaccard 0.36: substantially a claim property, and
substantially not. Hence ``require="all"`` over every arm in the comparison is the
default — a claim is kept only if retrieval was clean in all of them, which is
symmetric between arms even though it is not neutral with respect to the split.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from math import comb
from pathlib import Path

import numpy as np

from mafc.eval.metrics import direction
from mafc.eval.veritas.gt_evidence.accessibility import ClaimAccessibility
from mafc.eval.veritas.gt_evidence.comparison import ClaimComparison
from mafc.eval.veritas.metrics import (
    DEADBAND_BY_SCHEME,
    VERDICT_TO_NUMERIC_3,
    VERDICT_TO_NUMERIC_7,
)

SCHEMA_VERSION = 1

CRITERIA_ORDER = (
    "labels_aligned",
    "has_reachable_gold",
    "min_pipeline_items",
    "max_unreachable_share",
    "max_failed_items",
    "max_failed_share",
    "min_recall_reachable",
)
"""Criterion names in the order the drop waterfall reports them.

Ordered cheapest-and-most-structural first, so the waterfall reads as a funnel:
claims that cannot be scored at all, then claims the benchmark itself put out of
reach, then the two retrieval-quality thresholds.
"""


@dataclass(frozen=True)
class ClaimHealth:
    """One claim's retrieval health in one run, all counts, no thresholds applied."""

    claim_id: str
    n_pipeline: int = 0
    n_retrieval_failed: int = 0
    n_gold: int = 0
    n_gold_found: int = 0
    n_reachable: int = 0
    n_reachable_found: int = 0
    labels_aligned: bool = False
    """Whether accessibility labels were present and positionally joinable.

    False means the reachability-derived fields are placeholders and the claim
    cannot be judged clean; it is dropped rather than given the benefit of the
    doubt, since an unlabeled claim is indistinguishable from a fully blocked one.
    """

    @property
    def failed_share(self) -> float:
        """Share of the judge's evidence that was an unfetchable page.

        A claim with no evidence at all scores 1.0: the judge saw nothing, which is
        a total retrieval failure however it is spelled in the trace.
        """
        return (self.n_retrieval_failed / self.n_pipeline) if self.n_pipeline else 1.0

    @property
    def recall(self) -> float | None:
        return (self.n_gold_found / self.n_gold) if self.n_gold else None

    @property
    def recall_reachable(self) -> float | None:
        """Recall over gold findings the cutoff actually permitted; None when there are none."""
        return (self.n_reachable_found / self.n_reachable) if self.n_reachable else None

    @property
    def unreachable_share(self) -> float | None:
        return (1.0 - self.n_reachable / self.n_gold) if self.n_gold else None


@dataclass(frozen=True)
class Criteria:
    """Thresholds defining "retrieval was clean enough on this claim".

    Defaults are the knee of the sensitivity grid on 2026 Q1: tight enough that
    reachable recall averages well above the split's 49%, loose enough to leave a
    few hundred claims per arm. They are a starting point, not a standard — read
    the grid in the report and set them for the comparison at hand.
    """

    max_failed_share: float = 0.15
    min_recall_reachable: float = 0.6
    max_unreachable_share: float = 0.25
    min_pipeline_items: int = 3
    max_failed_items: int | None = None
    """Absolute cap on unfetchable pages, applied alongside the share.

    The share alone treats one dead link out of four as worse than four out of
    twenty, which is backwards when the question is how many holes the judge had
    to reason around. None disables the cap, which is the default so existing
    subsets keep their meaning.
    """

    def failures(self, health: ClaimHealth) -> list[str]:
        """Names of the criteria this claim fails, in ``CRITERIA_ORDER``.

        Returns every failure rather than the first, so the report can attribute
        drops to each criterion independently instead of to whichever happened to
        be checked first.
        """
        failed: list[str] = []
        if not health.labels_aligned:
            failed.append("labels_aligned")
        if not health.n_reachable:
            failed.append("has_reachable_gold")
        if health.n_pipeline < self.min_pipeline_items:
            failed.append("min_pipeline_items")
        if (health.unreachable_share or 0.0) > self.max_unreachable_share:
            failed.append("max_unreachable_share")
        if self.max_failed_items is not None and health.n_retrieval_failed > self.max_failed_items:
            failed.append("max_failed_items")
        if health.failed_share > self.max_failed_share:
            failed.append("max_failed_share")
        recall = health.recall_reachable
        if recall is None or recall < self.min_recall_reachable:
            failed.append("min_recall_reachable")
        return [name for name in CRITERIA_ORDER if name in failed]

    def accepts(self, health: ClaimHealth) -> bool:
        return not self.failures(health)


def health_for_run(
    comparisons: dict[str, ClaimComparison],
    labels: dict[str, ClaimAccessibility],
) -> dict[str, ClaimHealth]:
    """Score every compared claim, joining accessibility labels on by position.

    The join is positional because that is how the labels are stored (one entry per
    gold finding, in extraction order). A claim whose finding count no longer
    matches its labels is kept with ``labels_aligned=False`` rather than dropped
    here, so the caller's waterfall can show how many claims were lost to a stale
    label file instead of silently reporting a smaller denominator.
    """
    out: dict[str, ClaimHealth] = {}
    for claim_id, comparison in comparisons.items():
        label = labels.get(claim_id)
        aligned = label is not None and len(label.items) == len(comparison.gold_found)
        reachable = [item.reachable == "reachable" for item in label.items] if aligned else []
        out[claim_id] = ClaimHealth(
            claim_id=claim_id,
            n_pipeline=comparison.n_pipeline or len(comparison.pipeline_kinds),
            n_retrieval_failed=sum(1 for kind in comparison.pipeline_kinds if kind == "retrieval_failed"),
            n_gold=len(comparison.gold_found),
            n_gold_found=sum(1 for found in comparison.gold_found if found),
            n_reachable=sum(reachable),
            n_reachable_found=sum(
                1 for found, is_reachable in zip(comparison.gold_found, reachable) if found and is_reachable
            ),
            labels_aligned=aligned,
        )
    return out


@dataclass
class Selection:
    """The chosen subset, plus everything needed to defend the choice."""

    claim_ids: list[str]
    criteria: Criteria
    require: str
    per_run: dict[str, dict[str, ClaimHealth]]
    """``{run_name: {claim_id: ClaimHealth}}`` for every run that was scored."""

    considered: list[str]
    """Claim ids scored in every run, i.e. the pool the subset was drawn from."""

    drops: dict[str, dict[str, int]]
    """``{run_name: {criterion: n_claims_failing_it}}`` over ``considered``."""

    def passing(self, run: str) -> set[str]:
        health = self.per_run[run]
        return {cid for cid in self.considered if self.criteria.accepts(health[cid])}


def select_clean_claims(
    per_run: dict[str, dict[str, ClaimHealth]],
    criteria: Criteria | None = None,
    require: str = "all",
) -> Selection:
    """Select the claims where retrieval was clean, across one or more runs.

    Args:
        per_run: One health map per run, keyed by run name.
        criteria: Thresholds; defaults to ``Criteria()``.
        require: ``"all"`` keeps a claim only if it passes in every run — the right
            default for an A/B, since a subset clean in one arm only is a subset
            selected on that arm's luck. ``"any"`` keeps it if any run passes,
            which is appropriate only when the runs are replicates of one arm and
            the union is what you mean by "retrievable in principle".

    Only claims scored in *every* run are considered, so the subset is paired: an
    arm that crashed on a claim cannot quietly shrink the comparison set for the
    other arm.
    """
    if require not in ("all", "any"):
        raise ValueError(f"unknown require {require!r}; expected 'all' or 'any'")
    if not per_run:
        raise ValueError("no runs to select from")
    criteria = criteria or Criteria()

    considered = sorted(set.intersection(*(set(health) for health in per_run.values())))
    drops = {
        run: {
            name: sum(1 for cid in considered if name in criteria.failures(health[cid]))
            for name in CRITERIA_ORDER
        }
        for run, health in per_run.items()
    }
    passes = [{cid for cid in considered if criteria.accepts(health[cid])} for health in per_run.values()]
    keep = set.intersection(*passes) if require == "all" else set.union(*passes)
    return Selection(
        claim_ids=[cid for cid in considered if cid in keep],
        criteria=criteria,
        require=require,
        per_run=per_run,
        considered=considered,
        drops=drops,
    )


def save_selection(selection: Selection, ids_path: Path, health_path: Path | None = None) -> None:
    """Write the id list, and optionally the per-claim health behind it.

    The id list is a bare JSON array so it can be pasted straight into a config's
    ``benchmark.sample_ids`` or loaded with ``json.load``; the health file carries
    the numbers and thresholds that produced it, which is what makes a subset
    reproducible rather than a magic list of ids.
    """
    ids_path.parent.mkdir(parents=True, exist_ok=True)
    ids_path.write_text(json.dumps(selection.claim_ids, indent=1) + "\n", encoding="utf-8")
    if health_path is None:
        return
    payload = {
        "schema_version": SCHEMA_VERSION,
        "criteria": asdict(selection.criteria),
        "require": selection.require,
        "runs": sorted(selection.per_run),
        "n_considered": len(selection.considered),
        "claim_ids": selection.claim_ids,
        "claims": {
            cid: {
                run: {
                    **asdict(health[cid]),
                    "failed_share": round(health[cid].failed_share, 4),
                    "recall_reachable": (
                        round(health[cid].recall_reachable, 4)
                        if health[cid].recall_reachable is not None
                        else None
                    ),
                }
                for run, health in selection.per_run.items()
            }
            for cid in selection.considered
        },
    }
    health_path.parent.mkdir(parents=True, exist_ok=True)
    health_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


@dataclass(frozen=True)
class ClaimError:
    """One claim's contribution to a run's MSE, and whether it was a direction flip."""

    squared_error: float
    flipped: bool


def claim_errors(results: list[dict], label_scheme: int = 7) -> dict[str, ClaimError]:
    """Per-claim squared error and flip flag, scored exactly as the run report does.

    The un-snapped sample aggregate is used where present, for the reason
    ``metrics._paired_scores`` gives: charging the prediction with the nearest
    label's value would add discretization error the judge did not commit.

    Flips are carried alongside because MSE is mostly made of them — a flip costs a
    squared error near 4, a well-directed claim rarely more than 0.2 — so a
    difference in MSE between two arms is a difference in flip count until proven
    otherwise, and the caller needs both to tell those apart.
    """
    verdict_to_numeric = VERDICT_TO_NUMERIC_7 if label_scheme == 7 else VERDICT_TO_NUMERIC_3
    deadband = DEADBAND_BY_SCHEME[7 if label_scheme == 7 else 3]
    out: dict[str, ClaimError] = {}
    for row in results:
        claim_id, label = row.get("claim_id"), row.get("predicted")
        if claim_id is None or label is None:
            continue
        predicted = verdict_to_numeric.get(label)
        raw = row.get("predicted_score")
        if isinstance(raw, (int, float)):
            predicted = float(raw)
        truth = row.get("gt_integrity_score")
        if predicted is None or not isinstance(truth, (int, float)):
            continue
        truth = float(truth)
        out[str(claim_id)] = ClaimError(
            squared_error=(truth - predicted) ** 2,
            flipped=direction(truth, deadband) != direction(predicted, deadband),
        )
    return out


@dataclass(frozen=True)
class PairedDelta:
    """A paired MSE comparison between two runs over one claim set."""

    n: int
    mse_a: float
    mse_b: float
    delta: float
    """``mse_a - mse_b``. Negative favours run A."""

    ci_low: float
    ci_high: float
    better: int
    worse: int
    p_value: float

    @property
    def resolvable(self) -> float:
        """Half-width of the CI: the smallest ΔMSE this claim set could distinguish.

        Quoting it stops a null result from being read as evidence of no effect
        when the set was simply too small to see one.
        """
        return (self.ci_high - self.ci_low) / 2


def paired_delta(
    errors_a: list[float],
    errors_b: list[float],
    *,
    seed: int = 0,
    n_bootstrap: int = 10000,
    tie_tolerance: float = 1e-9,
) -> PairedDelta:
    """Paired difference in squared error, with a bootstrap CI and an exact sign test.

    Squared error is heavily right-skewed — a handful of flips carry most of the
    mass — so the mean difference is reported with a percentile bootstrap CI rather
    than a t-interval, and the significance test is a sign test over the claims
    whose error actually changed. That pair mirrors
    ``scripts/ablations/manipulation_detection/score_ablation.py``, so numbers from
    the two ablations are read the same way.
    """
    if len(errors_a) != len(errors_b):
        raise ValueError("paired_delta needs one error per claim in both runs")
    n = len(errors_a)
    if not n:
        return PairedDelta(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 1.0)

    diffs = np.asarray(errors_a, dtype=float) - np.asarray(errors_b, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(diffs, size=(n_bootstrap, n), replace=True).mean(axis=1)
    better = int((diffs < -tie_tolerance).sum())
    worse = int((diffs > tie_tolerance).sum())
    changed = better + worse
    k = min(better, worse)
    p = min(1.0, 2 * sum(comb(changed, i) for i in range(k + 1)) / (2**changed)) if changed else 1.0
    return PairedDelta(
        n=n,
        mse_a=float(np.mean(errors_a)),
        mse_b=float(np.mean(errors_b)),
        delta=float(diffs.mean()),
        ci_low=float(np.percentile(means, 2.5)),
        ci_high=float(np.percentile(means, 97.5)),
        better=better,
        worse=worse,
        p_value=p,
    )


def summarize(healths: list[ClaimHealth]) -> dict[str, float | None]:
    """Mean retrieval-health figures over a group of claims, for the before/after block."""
    return {
        "n": float(len(healths)),
        "failed_share": _mean([h.failed_share for h in healths]),
        "recall_reachable": _mean([h.recall_reachable for h in healths if h.recall_reachable is not None]),
        "recall": _mean([h.recall for h in healths if h.recall is not None]),
        "unreachable_share": _mean([h.unreachable_share for h in healths if h.unreachable_share is not None]),
    }


def sensitivity_grid(
    per_run: dict[str, dict[str, ClaimHealth]],
    criteria: Criteria,
    require: str,
    failed_shares: tuple[float, ...] = (0.0, 0.1, 0.15, 0.25, 1.0),
    recalls: tuple[float, ...] = (0.0, 0.4, 0.6, 0.75),
) -> list[tuple[float, float, int]]:
    """Subset size across a grid of the two retrieval thresholds.

    The thresholds trade statistical power against how clean "clean" is, and there
    is no principled place to put them, so the report prints the trade rather than
    asserting a default is correct.
    """
    grid = []
    for failed in failed_shares:
        for recall in recalls:
            variant = Criteria(
                max_failed_share=failed,
                min_recall_reachable=recall,
                max_unreachable_share=criteria.max_unreachable_share,
                min_pipeline_items=criteria.min_pipeline_items,
            )
            grid.append((failed, recall, len(select_clean_claims(per_run, variant, require).claim_ids)))
    return grid


# ---------------------------------------------------------------------------
# Tool health, straight from the traces
# ---------------------------------------------------------------------------

TRACE_GLOBS = ("traces/*.fact_check_trace.json", "traces/*.strategy_trace.json")
"""Both agents record a judge_run carrying the same evidence block, so either replays."""


@dataclass(frozen=True)
class ToolHealth:
    """What the tools delivered for one claim, counted from the judge's own prompt.

    Deliberately gold-free. ``ClaimHealth`` needs ``gt_evidence.json``, an LLM
    comparison pass, and accessibility labels, none of which exist for most runs;
    this needs only the run's traces, which every run has. That makes it the filter
    to reach for when the question is "was the strategy handicapped by a tool
    failure here", since it can be computed for both arms of any comparison.

    It measures *loud* failure only: a page the fetcher could not retrieve, which
    reaches the judge as a stub. A search that quietly returned nothing useful
    leaves no stub and is invisible here — that one needs the recall signal in
    ``ClaimHealth``.
    """

    claim_id: str
    n_evidence: int = 0
    n_retrieval_failed: int = 0
    n_substantive: int = 0
    n_provenance: int = 0

    @property
    def failed_share(self) -> float:
        """Share of the judge's evidence that was an unfetchable page; 1.0 if it saw nothing."""
        return (self.n_retrieval_failed / self.n_evidence) if self.n_evidence else 1.0


def tool_health_for_run(run_dir: str | Path) -> dict[str, ToolHealth]:
    """Count evidence kinds per claim from ``run_dir``'s traces. No model, no gold.

    Claims whose trace records no judge prompt are omitted rather than reported as
    empty, so "the judge saw nothing" stays distinguishable from "this claim never
    reached the judge".
    """
    from mafc.eval.veritas.gt_evidence.comparison import item_kind, load_pipeline_evidence

    run_dir = Path(run_dir)
    out: dict[str, ToolHealth] = {}
    for pattern in TRACE_GLOBS:
        for path in sorted(run_dir.glob(pattern)):
            items = load_pipeline_evidence(path)
            if not items:
                continue
            kinds = [item_kind(item.summary) for item in items]
            out[path.name.split("_", 1)[1].split(".", 1)[0]] = ToolHealth(
                claim_id=path.name.split("_", 1)[1].split(".", 1)[0],
                n_evidence=len(items),
                n_retrieval_failed=kinds.count("retrieval_failed"),
                n_substantive=kinds.count("substantive"),
                n_provenance=kinds.count("provenance"),
            )
    return out


@dataclass(frozen=True)
class ToolCriteria:
    """Thresholds for "the tools did not fail this claim".

    ``min_substantive`` is the guard that makes the other two mean anything: a claim
    with no usable evidence has no failed fetches either, and would otherwise pass
    the cleanest filter available.
    """

    max_failed_items: int = 0
    max_failed_share: float = 1.0
    min_substantive: int = 3

    def accepts(self, health: ToolHealth) -> bool:
        return (
            health.n_retrieval_failed <= self.max_failed_items
            and health.failed_share <= self.max_failed_share
            and health.n_substantive >= self.min_substantive
        )


def select_tool_clean_claims(
    per_run: dict[str, dict[str, ToolHealth]],
    criteria: ToolCriteria | None = None,
    require: str = "all",
) -> list[str]:
    """Claims the tools served in every arm (``require="all"``) or in any.

    Only claims present in every run are considered, so the result is paired: an arm
    that never reached a claim cannot shrink the set for the other arm alone.
    """
    if require not in ("all", "any"):
        raise ValueError(f"unknown require {require!r}; expected 'all' or 'any'")
    if not per_run:
        raise ValueError("no runs to select from")
    criteria = criteria or ToolCriteria()
    considered = sorted(set.intersection(*(set(h) for h in per_run.values())))
    passes = [{cid for cid in considered if criteria.accepts(h[cid])} for h in per_run.values()]
    keep = set.intersection(*passes) if require == "all" else set.union(*passes)
    return [cid for cid in considered if cid in keep]
