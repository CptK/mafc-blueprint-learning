"""Tests for the clean-retrieval claim subset.

Three invariants carry it. Accessibility labels join to gold findings by position,
so a claim whose label count no longer matches must be dropped rather than scored
against a scrambled join. A claim the pipeline retrieved nothing for must never
count as clean, since an empty evidence set has no retrieval failures only because
it had no retrieval. And with several runs, ``require="all"`` must intersect both
the pass sets and the scored claims, so the subset stays paired between arms.
"""

from __future__ import annotations

import json

import pytest

from mafc.eval.veritas.gt_evidence.accessibility import ClaimAccessibility, ItemAccessibility
from mafc.eval.veritas.gt_evidence.clean_subset import (
    ClaimHealth,
    Criteria,
    claim_errors,
    health_for_run,
    paired_delta,
    ToolCriteria,
    save_selection,
    select_clean_claims,
    select_tool_clean_claims,
    sensitivity_grid,
    summarize,
    tool_health_for_run,
)
from mafc.eval.veritas.gt_evidence.comparison import ClaimComparison


def _comparison(
    claim_id: str = "1",
    gold_found: list[bool] | None = None,
    kinds: list[str] | None = None,
) -> ClaimComparison:
    gold_found = [True, True, False, False] if gold_found is None else gold_found
    kinds = ["substantive"] * 6 if kinds is None else kinds
    return ClaimComparison(
        claim_id=claim_id,
        n_gold=len(gold_found),
        n_pipeline=len(kinds),
        gold_found=gold_found,
        gold_aspects=["text"] * len(gold_found),
        pipeline_status=["matches_gold"] * len(kinds),
        pipeline_kinds=kinds,
    )


def _labels(claim_id: str = "1", reachable: list[str] | None = None) -> ClaimAccessibility:
    reachable = ["reachable"] * 4 if reachable is None else reachable
    return ClaimAccessibility(
        claim_id=claim_id,
        items=[ItemAccessibility(origin="pre_existing_public", reachable=r) for r in reachable],
    )


def test_health_counts_failures_and_reachable_recall():
    health = health_for_run(
        {
            "1": _comparison(
                gold_found=[True, True, False, False], kinds=["substantive"] * 3 + ["retrieval_failed"]
            )
        },
        {"1": _labels(reachable=["reachable", "reachable", "reachable", "unreachable"])},
    )["1"]

    assert health.n_retrieval_failed == 1
    assert health.failed_share == 0.25
    assert health.recall == 0.5
    # Only the third reachable finding was missed, so reachable recall beats raw recall.
    assert health.n_reachable == 3
    assert health.recall_reachable == 2 / 3
    assert health.unreachable_share == 0.25


def test_misaligned_labels_are_flagged_not_joined():
    """A label count that no longer matches gold must not be zipped onto it."""
    health = health_for_run(
        {"1": _comparison(gold_found=[True] * 4)}, {"1": _labels(reachable=["reachable"] * 3)}
    )["1"]

    assert not health.labels_aligned
    assert health.n_reachable == 0
    assert "labels_aligned" in Criteria().failures(health)


def test_missing_labels_do_not_pass():
    health = health_for_run({"1": _comparison()}, {})["1"]
    assert not Criteria().accepts(health)


def test_empty_evidence_is_a_total_failure_not_a_clean_claim():
    """No evidence means no unfetchable pages, which must not read as clean retrieval."""
    health = health_for_run({"1": _comparison(gold_found=[True] * 4, kinds=[])}, {"1": _labels()})["1"]

    assert health.failed_share == 1.0
    failures = Criteria().failures(health)
    assert "min_pipeline_items" in failures
    assert "max_failed_share" in failures


def test_failures_are_reported_in_criteria_order_and_are_exhaustive():
    health = health_for_run(
        {"1": _comparison(gold_found=[False] * 4, kinds=["retrieval_failed"] * 2)},
        {"1": _labels(reachable=["reachable", "unreachable", "unreachable", "unreachable"])},
    )["1"]

    assert Criteria().failures(health) == [
        "min_pipeline_items",
        "max_unreachable_share",
        "max_failed_share",
        "min_recall_reachable",
    ]


def test_thresholds_are_inclusive_at_the_boundary():
    health = ClaimHealth(
        claim_id="1",
        n_pipeline=4,
        n_retrieval_failed=1,
        n_gold=4,
        n_gold_found=3,
        n_reachable=4,
        n_reachable_found=3,
        labels_aligned=True,
    )
    assert Criteria(max_failed_share=0.25, min_recall_reachable=0.75).accepts(health)
    assert not Criteria(max_failed_share=0.24, min_recall_reachable=0.75).accepts(health)
    assert not Criteria(max_failed_share=0.25, min_recall_reachable=0.76).accepts(health)


def _two_runs():
    clean = _comparison(gold_found=[True] * 4, kinds=["substantive"] * 6)
    dirty = _comparison(gold_found=[False] * 4, kinds=["retrieval_failed"] * 6)
    labels = {cid: _labels(cid) for cid in ("a", "b", "c")}
    run_a = health_for_run({"a": clean, "b": clean, "c": dirty}, labels)
    run_b = health_for_run({"a": clean, "b": dirty, "c": dirty}, labels)
    return {"run_a": run_a, "run_b": run_b}


def test_require_all_keeps_only_claims_clean_in_every_run():
    selection = select_clean_claims(_two_runs(), Criteria(), require="all")
    assert selection.claim_ids == ["a"]
    assert selection.passing("run_a") == {"a", "b"}


def test_require_any_unions_the_pass_sets():
    selection = select_clean_claims(_two_runs(), Criteria(), require="any")
    assert selection.claim_ids == ["a", "b"]


def test_only_claims_scored_in_every_run_are_considered():
    """An arm that never reached a claim must not shrink the other arm's set silently."""
    per_run = _two_runs()
    per_run["run_b"].pop("b")
    selection = select_clean_claims(per_run, Criteria(), require="any")

    assert "b" not in selection.considered
    assert selection.claim_ids == ["a"]
    assert all(name in selection.drops["run_a"] for name in ("max_failed_share", "min_recall_reachable"))


def test_drops_count_every_criterion_a_claim_fails():
    selection = select_clean_claims(_two_runs(), Criteria(), require="all")
    # Claim c fails in both runs, claim b only in run_b.
    assert selection.drops["run_a"]["min_recall_reachable"] == 1
    assert selection.drops["run_b"]["min_recall_reachable"] == 2


def test_summarize_ignores_claims_with_no_reachable_gold():
    healths = [
        ClaimHealth(
            "a",
            n_pipeline=4,
            n_gold=2,
            n_gold_found=2,
            n_reachable=2,
            n_reachable_found=2,
            labels_aligned=True,
        ),
        ClaimHealth("b", n_pipeline=4, n_gold=2, n_gold_found=0, n_reachable=0, labels_aligned=True),
    ]
    stats = summarize(healths)

    assert stats["n"] == 2
    assert stats["recall_reachable"] == 1.0  # only claim a has a defined value
    assert stats["failed_share"] == 0.0


def test_sensitivity_grid_is_monotone_in_both_thresholds():
    grid = sensitivity_grid(
        _two_runs(), Criteria(), "all", failed_shares=(0.0, 0.5, 1.0), recalls=(0.0, 0.5, 1.0)
    )
    sizes = {(f, r): n for f, r, n in grid}

    assert sizes[(1.0, 0.0)] >= sizes[(0.5, 0.0)] >= sizes[(0.0, 0.0)]
    assert sizes[(1.0, 0.0)] >= sizes[(1.0, 0.5)] >= sizes[(1.0, 1.0)]


def test_save_selection_writes_a_bare_id_array_and_reproducible_health(tmp_path):
    selection = select_clean_claims(_two_runs(), Criteria(), require="all")
    ids_path = tmp_path / "ids.json"
    health_path = tmp_path / "health.json"
    save_selection(selection, ids_path, health_path)

    assert json.loads(ids_path.read_text()) == ["a"]
    payload = json.loads(health_path.read_text())
    assert payload["criteria"]["min_recall_reachable"] == Criteria().min_recall_reachable
    assert payload["require"] == "all"
    assert sorted(payload["claims"]) == selection.considered
    assert payload["claims"]["a"]["run_a"]["recall_reachable"] == 1.0


def _result(claim_id: str, gt: float, predicted_score: float | None, label: str = "unknown") -> dict:
    return {
        "claim_id": claim_id,
        "ground_truth": "unknown",
        "predicted": label,
        "predicted_score": predicted_score,
        "gt_integrity_score": gt,
    }


def test_claim_errors_prefer_the_unsnapped_aggregate_over_the_label():
    """Scoring the label instead would charge the judge with discretization error."""
    errors = claim_errors([_result("a", 1.0, 0.5, label="intact (certain)")], label_scheme=7)

    assert errors["a"].squared_error == 0.25
    assert not errors["a"].flipped


def test_claim_errors_fall_back_to_the_label_when_no_score_is_recorded():
    errors = claim_errors([_result("a", 1.0, None, label="intact (rather certain)")], label_scheme=7)
    assert errors["a"].squared_error == (1.0 - 2 / 3) ** 2


def test_claim_errors_flag_hedges_into_the_neutral_band_as_flips():
    """An abstention misses the direction as surely as a reversal does."""
    errors = claim_errors(
        [_result("hedge", 1.0, 0.05), _result("reversal", 1.0, -0.9), _result("ok", 1.0, 0.4)],
        label_scheme=7,
    )

    assert errors["hedge"].flipped
    assert errors["reversal"].flipped
    assert not errors["ok"].flipped


def test_claim_errors_skip_rows_with_no_prediction_or_no_truth():
    rows = [
        {"claim_id": "a", "predicted": None, "predicted_score": 0.5, "gt_integrity_score": 1.0},
        {"claim_id": "b", "predicted": "unknown", "predicted_score": 0.5, "gt_integrity_score": None},
        _result("c", 1.0, 0.5),
    ]
    assert set(claim_errors(rows, label_scheme=7)) == {"c"}


def test_paired_delta_reports_the_gap_and_which_arm_won_each_claim():
    delta = paired_delta([0.0, 4.0, 0.1], [1.0, 1.0, 0.1])

    assert delta.n == 3
    assert delta.mse_a == pytest.approx((0.0 + 4.0 + 0.1) / 3)
    assert delta.delta == pytest.approx(delta.mse_a - delta.mse_b)
    assert (delta.better, delta.worse) == (1, 1)  # the tied claim counts as neither
    assert delta.ci_low <= delta.delta <= delta.ci_high


def test_paired_delta_is_neutral_on_identical_runs():
    errors = [0.1, 2.5, 0.0, 4.0]
    delta = paired_delta(errors, list(errors))

    assert delta.delta == 0.0
    assert delta.p_value == 1.0
    assert (delta.better, delta.worse) == (0, 0)
    assert delta.resolvable == 0.0


def test_paired_delta_sign_test_reaches_significance_on_a_consistent_win():
    delta = paired_delta([0.1] * 12, [0.2] * 12)

    assert delta.better == 12
    assert delta.p_value < 0.01


def test_paired_delta_requires_aligned_error_lists():
    with pytest.raises(ValueError):
        paired_delta([0.1, 0.2], [0.1])


def test_failed_item_cap_is_independent_of_the_share():
    """Four dead links out of twenty pass the share test and must still be catchable."""
    health = health_for_run(
        {"1": _comparison(gold_found=[True] * 4, kinds=["retrieval_failed"] * 4 + ["substantive"] * 16)},
        {"1": _labels()},
    )["1"]

    assert health.failed_share == 0.2
    assert Criteria(max_failed_share=0.25, min_recall_reachable=0.6).accepts(health)
    assert not Criteria(max_failed_share=0.25, min_recall_reachable=0.6, max_failed_items=3).accepts(health)
    assert Criteria(max_failed_share=0.25, min_recall_reachable=0.6, max_failed_items=4).accepts(health)


def test_failed_item_cap_is_off_by_default():
    """Existing subsets keep their meaning: the cap only binds when asked for."""
    health = health_for_run(
        {"1": _comparison(gold_found=[True] * 4, kinds=["retrieval_failed"] * 2 + ["substantive"] * 18)},
        {"1": _labels()},
    )["1"]

    assert Criteria().max_failed_items is None
    assert "max_failed_items" not in Criteria().failures(health)


def _trace(tmp_path, claim_id: str, summaries: list[str], kind: str = "strategy_trace"):
    """Write a trace whose judge prompt carries the given evidence summaries."""
    items = "\n".join(f"- Source: https://example.test/{i}\n  Summary: {s}" for i, s in enumerate(summaries))
    traces = tmp_path / "traces"
    traces.mkdir(exist_ok=True)
    path = traces / f"benchmark_{claim_id}.{kind}.json"
    path.write_text(
        json.dumps(
            {
                "judge_run": {
                    "prompt_messages": [
                        {"role": "system", "content": "..."},
                        {
                            "role": "user",
                            "content": {
                                "text": f"Claim.\n\nAccepted evidence:\n{items}\n\nReturn strict JSON only"
                            },
                        },
                    ]
                }
            }
        )
    )
    return path


def test_tool_health_counts_evidence_kinds_from_the_judge_prompt(tmp_path):
    _trace(
        tmp_path,
        "42",
        [
            "INCOMPLETE EVIDENCE: the page could not be fetched.",
            "The police said no such arrest took place.",
            "Match type: exact. Matched image file from 2019.",
            "A second substantive finding.",
        ],
    )
    health = tool_health_for_run(tmp_path)["42"]

    assert (health.n_evidence, health.n_retrieval_failed) == (4, 1)
    assert (health.n_substantive, health.n_provenance) == (2, 1)
    assert health.failed_share == 0.25


def test_tool_health_skips_claims_that_never_reached_the_judge(tmp_path):
    (tmp_path / "traces").mkdir()
    (tmp_path / "traces" / "benchmark_7.strategy_trace.json").write_text(json.dumps({"status": "error"}))
    assert tool_health_for_run(tmp_path) == {}


def test_tool_criteria_reject_a_claim_with_nothing_to_reason_from(tmp_path):
    """No fetched pages means no failed fetches, which must not read as clean."""
    _trace(tmp_path, "1", ["The only finding."])
    health = tool_health_for_run(tmp_path)["1"]

    assert health.n_retrieval_failed == 0
    assert not ToolCriteria().accepts(health)
    assert ToolCriteria(min_substantive=1).accepts(health)


def test_select_tool_clean_claims_requires_every_arm_to_be_clean(tmp_path):
    clean = ["a finding", "another finding", "a third finding"]
    dirty = ["INCOMPLETE EVIDENCE: unfetchable", "a finding", "another finding", "a third finding"]
    arm, base = tmp_path / "arm", tmp_path / "base"
    for run, evidence in ((arm, clean), (base, clean)):
        run.mkdir()
        _trace(run, "both_clean", evidence)
    for run, evidence in ((arm, clean), (base, dirty)):
        _trace(run, "base_dirty", evidence)
    per_run = {"arm": tool_health_for_run(arm), "base": tool_health_for_run(base)}

    assert select_tool_clean_claims(per_run, ToolCriteria(), "all") == ["both_clean"]
    assert select_tool_clean_claims(per_run, ToolCriteria(), "any") == ["base_dirty", "both_clean"]
