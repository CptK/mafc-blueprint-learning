#!/usr/bin/env python3
"""Measure how separable the article-derived clusters are in CLAIM embedding space.

Clusters are built from ground-truth fact-check articles, but routing happens on claims
alone. This script embeds the claims, then cross-validates a classifier predicting a
claim's cluster from its claim embedding. That accuracy is the ceiling for ANY
claim-only router — kNN, linear probe, or LLM tie-break alike.

Crucially it never compares a claim vector to an article vector: cluster membership
comes from clusters.json, and every comparison is claim-to-claim.

It then agglomerates clusters that the probe confuses, producing a data-driven merge
plan: merge any two clusters a claim-space classifier cannot tell apart.

Usage
-----
    python scripts/learning/cluster_separability.py \\
        --data-dir data/veritas_2025_with_fact_checks --sample 1500
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from openai import OpenAI
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import normalize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from mafc.learning.embedding_utils import DEFAULT_EMBEDDING_MODEL, embed_all

CACHE_FILENAME = "claim_embeddings.json"


def load_claim_embeddings(
    data_dir: Path, claim_ids: list[str], texts: list[str], model: str, refresh: bool
) -> np.ndarray:
    """Embed claim texts, caching to disk so reruns cost nothing."""
    cache_path = data_dir / CACHE_FILENAME
    cache: dict[str, list[float]] = {}
    if cache_path.exists() and not refresh:
        cache = json.loads(cache_path.read_text())

    missing = [(cid, text) for cid, text in zip(claim_ids, texts) if cid not in cache]
    if missing:
        api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("openai_api_key")
        if not api_key:
            raise SystemExit("Missing OPENAI_API_KEY. Set it in the environment or config/.env.")
        print(f"Embedding {len(missing)} claims ({len(cache)} cached)...")
        vectors, _ = embed_all(
            [text for _, text in missing],
            OpenAI(api_key=api_key, timeout=120),
            model=model,
            label="claims",
        )
        for (cid, _), vector in zip(missing, vectors):
            cache[cid] = [float(x) for x in vector]
        cache_path.write_text(json.dumps(cache))
        print(f"Cached {len(cache)} claim embeddings to {cache_path}")

    return np.array([cache[cid] for cid in claim_ids], dtype=np.float32)


def main() -> None:
    """Run the separability analysis and print a report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--sample", type=int, default=1500, help="0 = all clustered claims")
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--refresh", action="store_true", help="Ignore the embedding cache.")
    args = parser.parse_args()

    clusters = json.loads((args.data_dir / "clusters.json").read_text())["clusters"]
    payload = json.loads((args.data_dir / "claims.json").read_text())
    raw_claims = payload["claims"] if isinstance(payload, dict) else payload
    texts_by_id = {str(c["id"]): (c.get("text") or "").strip() for c in raw_claims}

    label_by_id: dict[str, str] = {}
    for cluster in clusters:
        for cid in cluster.get("claim_ids", []):
            if texts_by_id.get(str(cid)):
                label_by_id[str(cid)] = cluster["label"]

    rng = np.random.default_rng(args.seed)
    ids = sorted(label_by_id)
    if args.sample and args.sample < len(ids):
        # Sample proportionally, but keep every cluster represented well enough to CV.
        by_label: dict[str, list[str]] = defaultdict(list)
        for cid in ids:
            by_label[label_by_id[cid]].append(cid)
        picked: list[str] = []
        for label, bucket in sorted(by_label.items()):
            take = max(args.folds * 2, round(len(bucket) * args.sample / len(ids)))
            idx = rng.permutation(len(bucket))[:take]
            picked.extend(bucket[i] for i in idx)
        ids = sorted(picked)

    y = np.array([label_by_id[cid] for cid in ids])
    X = load_claim_embeddings(args.data_dir, ids, [texts_by_id[cid] for cid in ids], args.model, args.refresh)
    X = normalize(X)

    labels = sorted(set(y))
    counts = Counter(y)
    majority = max(counts.values()) / len(y)
    print(f"\nn={len(y)} claims | {len(labels)} clusters | dim={X.shape[1]}")
    print(f"majority-class baseline: {majority:.1%} | uniform-random: {1 / len(labels):.1%}")

    cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    results: dict[str, np.ndarray] = {}

    probe = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    results["linear probe"] = cross_val_predict(probe, X, y, cv=cv, n_jobs=-1)
    for k in (5, 15):
        knn = KNeighborsClassifier(n_neighbors=k, metric="cosine", weights="distance")
        results[f"kNN (k={k})"] = cross_val_predict(knn, X, y, cv=cv, n_jobs=-1)

    print("\n=== Cross-validated cluster recovery from CLAIM embeddings ===")
    for name, pred in results.items():
        print(f"  {name:16s} accuracy = {(pred == y).mean():.1%}")

    best_name = max(results, key=lambda n: (results[n] == y).mean())
    pred = results[best_name]
    print(f"\n(using {best_name} for the breakdown below)")

    print("\n=== Per-cluster recall ===")
    for label in sorted(labels, key=lambda label: -counts[label]):
        mask = y == label
        recall = (pred[mask] == label).mean()
        drift = Counter(pred[mask][pred[mask] != label])
        top = ", ".join(f"{n}:{c}" for n, c in drift.most_common(2))
        print(f"  {label[:46]:48s} n={mask.sum():4d} recall={recall:5.1%}  ->  {top or '-'}")

    # Agglomerate: repeatedly merge the pair the probe confuses most, and watch accuracy.
    print("\n=== Data-driven merge plan (merge what the probe cannot separate) ===")
    groups: dict[str, set[str]] = {label: {label} for label in labels}

    def grouped_accuracy(gmap: dict[str, set[str]]) -> float:
        owner = {member: gid for gid, members in gmap.items() for member in members}
        return float(np.mean([owner[a] == owner[b] for a, b in zip(y, pred)]))

    print(f"  {len(groups):2d} clusters -> {grouped_accuracy(groups):.1%}")
    while len(groups) > 2:
        best: tuple[float, str, str] | None = None
        keys = list(groups)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                trial = dict(groups)
                trial[keys[i]] = groups[keys[i]] | groups[keys[j]]
                del trial[keys[j]]
                score = grouped_accuracy(trial)
                if best is None or score > best[0]:
                    best = (score, keys[i], keys[j])
        assert best is not None
        score, keep, drop = best
        merged = sorted(groups[keep] | groups[drop])
        groups[keep] = groups[keep] | groups[drop]
        del groups[drop]
        print(f"  {len(groups):2d} clusters -> {score:.1%}   merged: {' + '.join(m[:30] for m in merged)}")


if __name__ == "__main__":
    main()
