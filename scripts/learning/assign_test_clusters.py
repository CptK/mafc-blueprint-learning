#!/usr/bin/env python3
"""Assign held-out articles to the training clusters, giving test claims a routing target.

Blueprints are synthesized from clusters of training fact-check articles, so on the
training split every claim has a ground-truth blueprint. Held-out claims have none:
HDBSCAN labelled only the points it saw.

This script rebuilds that target for a test split. It refits the UMAP reduction that
build_clusters.py used (its parameters are recorded in clusters.json, and random_state
makes it reproducible), projects the test articles into that same space, and assigns
each one to the training cluster its nearest training articles belong to. That cluster
is then mapped onto the blueprint it was synthesized into, following consolidation
merges. The result is a claim id -> blueprint file that eval_routing.py can score a
claim-only router against.

Working in the UMAP space rather than the raw embedding space matters because the
clusters are defined by density there — sklearn's HDBSCAN cannot label new points, so
a nearest-neighbor vote inside its input space is the closest faithful stand-in.

The assignment rule is still an approximation, so the script cross-validates it on the
training split first: refit UMAP on four folds, project the fifth, and check how often
the vote recovers the label HDBSCAN gave. That number is the noise floor of the test
targets, and any routing accuracy has to be read against it.

Usage
-----
    python scripts/learning/assign_test_clusters.py \\
        --train-dir data/veritas_2025_with_fact_checks \\
        --test-dir data/veritas_2026_q1_with_fact_checks \\
        --blueprint-dir out/learned_blueprints/2025/eom_v4
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from mafc.learning.embedding_utils import DEFAULT_EMBEDDING_MODEL
from scripts.learning.eval_routing import build_target_map


def load_fingerprint_embeddings(data_dir: Path, model: str) -> tuple[list[str], np.ndarray]:
    """Load article strategy-fingerprint embeddings written by build_embeddings.py."""
    path = data_dir / "embeddings.json"
    if not path.exists():
        raise SystemExit(f"{path} not found — run build_embeddings.py on {data_dir} first.")
    payload = json.loads(path.read_text())
    ids = sorted(cid for cid, vecs in payload.items() if model in vecs)
    if not ids:
        raise SystemExit(f"No embeddings for model '{model}' in {path}.")
    matrix = np.array([payload[cid][model] for cid in ids], dtype=np.float32)
    return ids, normalize(matrix)


def fit_umap(train_x: np.ndarray, params: dict):
    """Refit the reduction build_clusters.py ran, using the parameters it recorded."""
    logging.getLogger("numba").setLevel(logging.WARNING)
    logging.getLogger("umap").setLevel(logging.WARNING)
    import umap as umap_lib

    reducer = umap_lib.UMAP(**params)
    reducer.fit(train_x)
    return reducer


def knn_vote(
    train_x: np.ndarray,
    train_y: np.ndarray,
    query_x: np.ndarray,
    k: int,
    exclude_self: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distance-weighted kNN vote under Euclidean distance (the metric UMAP was run with).

    Returns (labels, vote_share, mean_neighbor_distance). Vote share is the winner's
    fraction of the total weight; the distance is a novelty signal for the caller.
    ``exclude_self`` drops each query's nearest neighbor, for scoring training points
    against the very set they belong to.
    """
    labels = sorted(set(train_y.tolist()))
    index = {label: i for i, label in enumerate(labels)}
    take = k + 1 if exclude_self else k
    predictions: list[str] = []
    shares: list[float] = []
    distances: list[float] = []

    # Chunked so a large query set never materializes one giant distance matrix.
    for start in range(0, len(query_x), 1024):
        distance = cdist(query_x[start : start + 1024], train_x)
        top = np.argpartition(distance, kth=take - 1, axis=1)[:, :take]
        for row, neighbors in enumerate(top):
            neighbor_distance = distance[row, neighbors]
            if exclude_self:
                order = np.argsort(neighbor_distance)[1:]
                neighbors, neighbor_distance = neighbors[order], neighbor_distance[order]
            weights = 1.0 / (neighbor_distance + 1e-6)
            votes = np.zeros(len(labels), dtype=np.float64)
            for neighbor, weight in zip(neighbors, weights):
                votes[index[train_y[neighbor]]] += weight
            best = int(np.argmax(votes))
            predictions.append(labels[best])
            shares.append(float(votes[best] / votes.sum()))
            distances.append(float(neighbor_distance.mean()))

    return np.array(predictions), np.array(shares), np.array(distances)


def main() -> None:
    """Validate the assignment rule on train, then apply it to the test split."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--blueprint-dir", type=Path, required=True)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--k", type=int, default=15, help="Neighbors for the kNN vote.")
    parser.add_argument(
        "--space",
        default="umap",
        choices=["umap", "raw"],
        help="Assign in the UMAP space the clusters were found in (default), or in the raw "
        "embedding space (faster, but not the geometry HDBSCAN saw).",
    )
    parser.add_argument("--folds", type=int, default=5, help="0 skips the validation pass.")
    parser.add_argument("--out", type=Path, default=None, help="Default: <test-dir>/cluster_assignments.json")
    args = parser.parse_args()

    _, cluster_to_blueprint = build_target_map(args.train_dir, args.blueprint_dir)

    clusters_payload = json.loads((args.train_dir / "clusters.json").read_text())
    label_by_id = {
        str(cid): cluster["label"]
        for cluster in clusters_payload["clusters"]
        for cid in cluster.get("claim_ids", [])
    }
    umap_params = clusters_payload.get("umap_params")
    if args.space == "umap" and not umap_params:
        raise SystemExit("clusters.json has no umap_params — the pool was clustered in the raw space.")

    train_ids, train_raw = load_fingerprint_embeddings(args.train_dir, args.embedding_model)
    test_ids, test_raw = load_fingerprint_embeddings(args.test_dir, args.embedding_model)
    clustered = np.array([cid in label_by_id for cid in train_ids])
    train_y = np.array([label_by_id[cid] for cid in train_ids if cid in label_by_id])

    print(
        f"Train: {len(train_ids)} embedded articles, {clustered.sum()} clustered "
        f"across {len(set(train_y))} clusters. Test: {len(test_ids)} embedded articles."
    )

    # The reduction is fit on every embedded training article, noise points included,
    # exactly as build_clusters.py did — the space must be the one HDBSCAN saw.
    if args.space == "umap":
        print(f"\nRefitting UMAP on {len(train_ids)} training articles: {umap_params}")
        reducer = fit_umap(train_raw, umap_params)
        train_x = np.asarray(reducer.embedding_, dtype=np.float32)[clustered]
        test_x = np.asarray(reducer.transform(test_raw), dtype=np.float32)
    else:
        train_x, test_x = train_raw[clustered], test_raw

    # --- Is the assignment rule a faithful stand-in for HDBSCAN? -------------
    rule_cluster_accuracy = rule_blueprint_accuracy = float("nan")
    if args.folds:
        print(f"\n=== Assignment rule vs HDBSCAN labels ({args.folds}-fold CV on train) ===")
        # Each fold refits the reduction on its own training portion, so the held-out
        # articles are projected in exactly as the test split will be.
        cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=0)
        clustered_raw = train_raw[clustered]
        predicted = np.empty(len(train_y), dtype=object)
        for fold, (fit_idx, held_idx) in enumerate(cv.split(clustered_raw, train_y), start=1):
            if args.space == "umap":
                fold_reducer = fit_umap(clustered_raw[fit_idx], umap_params)
                fit_x = np.asarray(fold_reducer.embedding_, dtype=np.float32)
                held_x = np.asarray(fold_reducer.transform(clustered_raw[held_idx]), dtype=np.float32)
            else:
                fit_x, held_x = clustered_raw[fit_idx], clustered_raw[held_idx]
            predicted[held_idx], _, _ = knn_vote(fit_x, train_y[fit_idx], held_x, args.k)
            print(f"  fold {fold}/{args.folds} done")

        predicted = predicted.astype(str)
        rule_cluster_accuracy = float((predicted == train_y).mean())
        # The target that matters is the blueprint, not the cluster: clusters merged into
        # the same blueprint may be confused for free.
        to_blueprint = np.vectorize(lambda label: cluster_to_blueprint.get(label, "<unmapped>"))
        rule_blueprint_accuracy = float((to_blueprint(train_y) == to_blueprint(predicted)).mean())
        majority = max(Counter(train_y.tolist()).values()) / len(train_y)
        print(f"  cluster-level recovery   = {rule_cluster_accuracy:.1%}  (majority {majority:.1%})")
        print(f"  blueprint-level recovery = {rule_blueprint_accuracy:.1%}")

    # --- Assign the test split ----------------------------------------------
    test_cluster, test_share, test_distance = knn_vote(train_x, train_y, test_x, args.k)

    # A test article can also land nowhere near the training manifold. Flag those against
    # how far training articles sit from their own neighbors.
    _, _, train_distance = knn_vote(train_x, train_y, train_x, args.k, exclude_self=True)
    novelty_cutoff = float(np.quantile(train_distance, 0.95))

    rows = {}
    for cid, cluster, share, distance in zip(test_ids, test_cluster, test_share, test_distance):
        blueprint = cluster_to_blueprint.get(cluster)
        if blueprint is None:
            continue
        rows[cid] = {
            "cluster": cluster,
            "blueprint": blueprint,
            "confidence": round(float(share), 4),
            "neighbor_distance": round(float(distance), 4),
            "outlier": bool(distance > novelty_cutoff),
        }

    print("\n=== Test target distribution (cluster) ===")
    for label, count in Counter(r["cluster"] for r in rows.values()).most_common():
        print(f"  {label[:46]:48s} {count:5d}  ({count / len(rows):5.1%})")

    print("\n=== Test target distribution (blueprint) ===")
    for label, count in Counter(r["blueprint"] for r in rows.values()).most_common():
        print(f"  {label[:66]:68s} {count:5d}  ({count / len(rows):5.1%})")

    confidences = np.array([r["confidence"] for r in rows.values()])
    outliers = sum(r["outlier"] for r in rows.values())
    print(
        f"\nkNN vote share: median={np.median(confidences):.2f}  "
        f"share>=0.5: {(confidences >= 0.5).mean():.1%}  share>=0.7: {(confidences >= 0.7).mean():.1%}"
    )
    print(
        f"Off-manifold (mean neighbor distance above the training 95th percentile "
        f"{novelty_cutoff:.2f}): {outliers}/{len(rows)} = {outliers / max(len(rows), 1):.1%}"
    )

    out_path = args.out or args.test_dir / "cluster_assignments.json"
    out_path.write_text(
        json.dumps(
            {
                "train_dir": str(args.train_dir),
                "blueprint_dir": str(args.blueprint_dir),
                "embedding_model": args.embedding_model,
                "space": args.space,
                "umap_params": umap_params if args.space == "umap" else None,
                "k": args.k,
                "rule_cv_cluster_accuracy": rule_cluster_accuracy,
                "rule_cv_blueprint_accuracy": rule_blueprint_accuracy,
                "assignments": rows,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {len(rows)} assignments to {out_path}")


if __name__ == "__main__":
    main()
