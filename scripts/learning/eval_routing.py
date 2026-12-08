#!/usr/bin/env python3
"""Measure whether the blueprint selector routes a claim back to its own cluster's blueprint.

Each blueprint is synthesized from one cluster of claims, so a claim's cluster gives a
ground-truth routing target. This script replays the selector over a sample of those
claims and reports how often it lands on the blueprint built from that claim's cluster.

It also reports how much work the deterministic rule stage is doing: when every claim
leaves two or more survivors, entry conditions are not discriminating and the LLM
tie-break is effectively the whole router.

Held-out claims have no cluster of their own. Pass --targets with the assignment file
from assign_test_clusters.py to score the router on a test split instead.

Usage
-----
    python scripts/learning/eval_routing.py \\
        --data-dir data/veritas_2025_with_fact_checks \\
        --blueprint-dir out/learned_blueprints/2025/eom_v4 \\
        --sample 300 --workers 8

    python scripts/learning/eval_routing.py \\
        --data-dir data/veritas_2026_q1_with_fact_checks \\
        --blueprint-dir out/learned_blueprints/2025/eom_v4 \\
        --targets data/veritas_2026_q1_with_fact_checks/cluster_assignments.json \\
        --selection-method hybrid --sample 0
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from mafc.blueprints.probe import BlueprintProbe
from mafc.blueprints.registry import BlueprintRegistry
from mafc.blueprints.selector import BlueprintSelectionMethod, BlueprintSelector
from mafc.blueprints.semantic_features import SemanticFeatureExtractor
from mafc.common.modeling import make_model


def build_target_map(data_dir: Path, blueprint_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Map each clustered claim id to the blueprint synthesized from its cluster.

    Returns (claim_id -> blueprint_name, cluster_label -> blueprint_name). Clusters whose
    blueprint was merged away are remapped onto the surviving blueprint.
    """
    clusters = json.loads((data_dir / "clusters.json").read_text())["clusters"]
    log = json.loads((blueprint_dir / "synthesis_log.json").read_text())

    cluster_to_blueprint = {
        entry["cluster_label"]: entry["blueprint_name"]
        for entry in log["clusters"]
        if entry.get("blueprint_name")
    }

    # Consolidation renames/removes blueprints after synthesis; follow those edges so a
    # claim whose blueprint was merged away is scored against the blueprint that kept it.
    surviving = {entry["name"] for entry in log["final_blueprints"]}
    for merge in log.get("consolidation_merges", []):
        kept = merge["kept"]
        for name in (merge.get("base"), merge.get("removed")):
            if name and name not in surviving:
                cluster_to_blueprint = {
                    label: (kept if blueprint == name else blueprint)
                    for label, blueprint in cluster_to_blueprint.items()
                }

    claim_to_blueprint: dict[str, str] = {}
    for cluster in clusters:
        target = cluster_to_blueprint.get(cluster["label"])
        if target is None:
            continue
        for claim_id in cluster.get("claim_ids", []):
            claim_to_blueprint[str(claim_id)] = target

    unresolved = {label: name for label, name in cluster_to_blueprint.items() if name not in surviving}
    if unresolved:
        print(f"WARNING: clusters whose blueprint no longer exists: {unresolved}", file=sys.stderr)

    return claim_to_blueprint, cluster_to_blueprint


def load_claim_texts(data_dir: Path) -> dict[str, str]:
    """Load claim id -> claim text for the dataset."""
    payload = json.loads((data_dir / "claims.json").read_text())
    claims = payload["claims"] if isinstance(payload, dict) else payload
    return {str(claim["id"]): (claim.get("text") or "") for claim in claims}


def main() -> None:
    """Run the routing evaluation and print a report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--blueprint-dir", type=Path, required=True)
    parser.add_argument(
        "--targets",
        type=Path,
        default=None,
        help="cluster_assignments.json from assign_test_clusters.py. Use it to score a held-out "
        "split, whose claims have no clusters.json entry of their own.",
    )
    parser.add_argument(
        "--min-target-confidence",
        type=float,
        default=0.0,
        help="With --targets: drop claims whose assignment vote share is below this.",
    )
    parser.add_argument(
        "--selection-method",
        default="llm_tiebreak",
        choices=[method.value for method in BlueprintSelectionMethod],
        help="How survivors are resolved. The probe and hybrid methods need selector_probe.json.",
    )
    parser.add_argument("--sample", type=int, default=300, help="0 = all clustered claims")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--model", default="gemini_3_flash")
    parser.add_argument("--default-blueprint", default="generic")
    parser.add_argument(
        "--no-semantic",
        action="store_true",
        help="Skip semantic feature extraction (ablation: structural features only).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None, help="Write per-claim results as JSONL.")
    args = parser.parse_args()

    if args.targets:
        payload = json.loads(args.targets.read_text())
        claim_to_blueprint = {
            cid: row["blueprint"]
            for cid, row in payload["assignments"].items()
            if row.get("confidence", 1.0) >= args.min_target_confidence
        }
        print(
            f"Targets from {args.targets} ({len(claim_to_blueprint)} claims, "
            f"assignment rule recovers {payload.get('rule_cv_blueprint_accuracy', float('nan')):.1%} "
            "of held-out training blueprints)."
        )
    else:
        claim_to_blueprint, _ = build_target_map(args.data_dir, args.blueprint_dir)
    claim_texts = load_claim_texts(args.data_dir)

    ids = [cid for cid in claim_to_blueprint if claim_texts.get(cid)]
    ids.sort()
    if args.sample and args.sample < len(ids):
        # Stratify by target blueprint so small clusters are not sampled away.
        by_target: dict[str, list[str]] = defaultdict(list)
        for cid in ids:
            by_target[claim_to_blueprint[cid]].append(cid)
        rng = random.Random(args.seed)
        quota = max(1, args.sample // max(len(by_target), 1))
        sampled: list[str] = []
        for target, bucket in sorted(by_target.items()):
            rng.shuffle(bucket)
            sampled.extend(bucket[:quota])
        remaining = [cid for cid in ids if cid not in set(sampled)]
        rng.shuffle(remaining)
        sampled.extend(remaining[: max(0, args.sample - len(sampled))])
        ids = sampled

    registry = BlueprintRegistry.from_path(str(args.blueprint_dir))
    model = make_model(args.model, temperature=0.0, max_response_length=8192)
    extractor = (
        None
        if args.no_semantic
        else SemanticFeatureExtractor(make_model(args.model, temperature=0.0, max_response_length=2048))
    )
    method = BlueprintSelectionMethod(args.selection_method)
    probe = (
        None
        if method is BlueprintSelectionMethod.LLM_TIEBREAK
        else BlueprintProbe.load_from_blueprint_dir(args.blueprint_dir)
    )
    if method is not BlueprintSelectionMethod.LLM_TIEBREAK and probe is None:
        raise SystemExit(f"--selection-method {method.value} needs selector_probe.json in {args.blueprint_dir}.")
    selector = BlueprintSelector(
        model=model,
        registry=registry,
        default_blueprint_name=args.default_blueprint,
        semantic_extractor=extractor,
        selection_method=method,
        probe=probe,
    )

    print(
        f"Routing eval: {len(ids)} claims | blueprints={args.blueprint_dir.name} | "
        f"method={method.value} | semantic={not args.no_semantic}"
    )

    def run_one(claim_id: str) -> dict:
        # One transient API failure must not throw away a whole evaluation run, so a
        # failed claim is recorded as a miss and counted separately in the report.
        try:
            result = selector.select(claim_texts[claim_id])
        except Exception as exc:
            print(f"claim {claim_id} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return {
                "claim_id": claim_id,
                "expected": claim_to_blueprint[claim_id],
                "selected": "<error>",
                "mode": "error",
                "n_survivors": 0,
                "discriminator": None,
                "semantic": {},
            }
        return {
            "claim_id": claim_id,
            "expected": claim_to_blueprint[claim_id],
            "selected": result.selected_blueprint.name,
            "mode": result.selection_mode.value,
            "n_survivors": len(result.surviving_blueprints),
            "discriminator": result.discriminator,
            "semantic": {
                key: value
                for key, value in result.claim_features.model_dump().items()
                if isinstance(value, bool) or value is None
            },
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run_one, ids))

    n = len(rows)
    errors = sum(row["mode"] == "error" for row in rows)
    if errors:
        print(f"\nWARNING: {errors}/{n} claims failed with an API error and count as misses.")
    hits = sum(row["expected"] == row["selected"] for row in rows)
    modes = Counter(row["mode"] for row in rows)
    survivors = Counter(row["n_survivors"] for row in rows)

    print(f"\n=== Routing accuracy ===\n  {hits}/{n} = {hits / n:.1%}")
    print(f"  majority-class baseline: {max(Counter(r['expected'] for r in rows).values()) / n:.1%}")

    print("\n=== Rule stage: survivors after entry conditions ===")
    for count, freq in sorted(survivors.items()):
        print(f"  {count} survivor(s): {freq:4d}  ({freq / n:5.1%})")
    print(f"  mean survivors: {sum(k * v for k, v in survivors.items()) / n:.2f}")

    print("\n=== Selection mode ===")
    for mode, freq in modes.most_common():
        print(f"  {mode:20s} {freq:4d}  ({freq / n:5.1%})")

    print("\n=== Per-target recall (did claims from this cluster reach their blueprint?) ===")
    by_expected: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_expected[row["expected"]].append(row)
    for target, group in sorted(by_expected.items(), key=lambda kv: -len(kv[1])):
        correct = sum(row["selected"] == target for row in group)
        drift = Counter(row["selected"] for row in group if row["selected"] != target)
        top = ", ".join(f"{name}:{count}" for name, count in drift.most_common(2))
        print(f"  {target:50s} n={len(group):4d} recall={correct / len(group):5.1%}  drift-> {top or '-'}")

    print("\n=== Absorption (which blueprints attract traffic they were not built for?) ===")
    selected_counts = Counter(row["selected"] for row in rows)
    expected_counts = Counter(row["expected"] for row in rows)
    for name, count in selected_counts.most_common():
        expected = expected_counts.get(name, 0)
        precision = sum(1 for row in rows if row["selected"] == name and row["expected"] == name) / max(
            count, 1
        )
        print(
            f"  {name:50s} selected={count:4d} ({count / n:5.1%})  "
            f"built-for={expected:4d} ({expected / n:5.1%})  precision={precision:5.1%}"
        )

    if args.out:
        args.out.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
        print(f"\nWrote per-claim results to {args.out}")


if __name__ == "__main__":
    main()
