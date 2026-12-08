#!/usr/bin/env python3
"""Visualize which blueprint each claim ended up under, after synthesis merged clusters.

The counterpart to analyze_clusters.py: same points, same 2D layout, but colored
by final blueprint instead of by cluster. Blueprint synthesis splits some clusters
and consolidates others, so this shows what the claim space looks like once those
moves have been applied.

Assignments are reconstructed from synthesis_log.json — per-cluster blueprint names,
the deterministic bisection behind each split, and the consolidation merge chain —
so no LLM calls are needed.

Usage
-----
    python scripts/learning/plot_blueprint_map.py \\
        --data-dir data/veritas_2025_with_fact_checks \\
        --blueprint-dir out/learned_blueprints/2025/eom_v4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_clusters import load_or_project_2d, plot_groups  # noqa: E402

from mafc.common.logger import logger  # noqa: E402
from mafc.learning.embedding_utils import DEFAULT_EMBEDDING_MODEL  # noqa: E402

_LOG_FILENAME = "synthesis_log.json"
_FIG_FILENAME = "blueprint_visualization.pdf"
_FALLBACK_LABEL = "generic (fallback)"


def _load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Replaying build_blueprints.py's cluster -> blueprint assignment
# ---------------------------------------------------------------------------


def _unique_name(name: str, taken: set[str]) -> str:
    """Mirror of build_blueprints._unique_name — reproduces the `_2` suffixes."""
    if name not in taken:
        return name
    i = 2
    while f"{name}_{i}" in taken:
        i += 1
    return f"{name}_{i}"


def _bisect_cluster(
    claim_ids: list[str], all_embeddings: dict, embedding_model: str
) -> list[list[str]] | None:
    """Mirror of build_blueprints._bisect_cluster — deterministic, so splits replay exactly."""
    ids = [cid for cid in claim_ids if embedding_model in all_embeddings.get(cid, {})]
    if len(ids) < 4:
        return None
    X = normalize(np.array([all_embeddings[cid][embedding_model] for cid in ids], dtype=np.float32))
    labels = KMeans(n_clusters=2, n_init=10, random_state=42).fit_predict(X)
    halves = [[ids[i] for i in range(len(ids)) if labels[i] == k] for k in (0, 1)]
    if min(len(h) for h in halves) < 2:
        return None
    missing = [cid for cid in claim_ids if cid not in set(ids)]
    if missing:
        halves[0 if len(halves[0]) >= len(halves[1]) else 1].extend(missing)
    return halves


def _assign_pool_names(
    clusters: list[dict],
    log_entries: list[dict],
    all_embeddings: dict,
    embedding_model: str,
) -> dict[str, str]:
    """Return {claim_id: pool blueprint name}, before consolidation merges."""
    entries_by_label = {e["cluster_label"]: e for e in log_entries}
    taken: set[str] = set()
    assignment: dict[str, str] = {}

    def resolve(label: str, claim_ids: list[str]) -> None:
        entry = entries_by_label.get(label)
        if entry is None:
            logger.warning(f"No log entry for cluster '{label}' — leaving its claims unassigned.")
            return
        if entry["status"] == "split":
            halves = _bisect_cluster(claim_ids, all_embeddings, embedding_model)
            if halves is None:
                logger.warning(f"Could not replay the split of '{label}' — claims left unassigned.")
                return
            for k, half in enumerate(halves):
                prefix = f"{label}/split{k + 1}_"
                children = [lbl for lbl in entries_by_label if lbl.startswith(prefix)]
                if len(children) != 1:
                    logger.warning(f"Expected one child log entry for '{prefix}*', found {len(children)}.")
                    continue
                resolve(children[0], half)
            return
        if entry["status"] != "ok":
            logger.warning(f"Cluster '{label}' has status '{entry['status']}' — claims fall back to generic.")
            for cid in claim_ids:
                assignment[cid] = _FALLBACK_LABEL
            return
        name = _unique_name(entry["blueprint_name"], taken)
        taken.add(name)
        for cid in claim_ids:
            assignment[cid] = name

    for cluster in clusters:
        resolve(cluster["label"], cluster["claim_ids"])
    return assignment


def _apply_merges(assignment: dict[str, str], merges: list[dict]) -> dict[str, str]:
    """Fold the consolidation chain: each merge rewrites `base` and `removed` to `kept`."""
    alias = {name: name for name in set(assignment.values())}
    for merge in merges:
        for key, current in alias.items():
            if current in (merge["base"], merge["removed"]):
                alias[key] = merge["kept"]
    return {cid: alias[name] for cid, name in assignment.items()}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _process(data_dir: Path, blueprint_dir: Path, embedding_model: str, refresh: bool) -> None:
    for path in (data_dir / "clusters.json", data_dir / "embeddings.json", blueprint_dir / _LOG_FILENAME):
        if not path.exists():
            logger.error(f"{path} not found.")
            return

    cluster_data = _load_json(data_dir / "clusters.json")
    synthesis_log = _load_json(blueprint_dir / _LOG_FILENAME)
    all_embeddings: dict[str, dict[str, list[float]]] = _load_json(data_dir / "embeddings.json")

    used_model = cluster_data.get("embedding_model", embedding_model)
    clusters: list[dict] = cluster_data["clusters"]

    logged_labels = {e["cluster_label"] for e in synthesis_log["clusters"]}
    unlogged = [c["label"] for c in clusters if c["label"] not in logged_labels]
    if unlogged:
        logger.warning(
            f"{len(unlogged)} cluster(s) in clusters.json have no entry in {_LOG_FILENAME} "
            f"({', '.join(unlogged[:3])}…) — clusters.json may have been rebuilt since the "
            "blueprints were synthesized."
        )

    assignment = _assign_pool_names(clusters, synthesis_log["clusters"], all_embeddings, used_model)
    assignment = _apply_merges(assignment, synthesis_log.get("consolidation_merges") or [])

    # Same point set and layout as the cluster plot, so the two are directly comparable.
    eligible_ids = [cid for cid, vecs in all_embeddings.items() if used_model in vecs]
    X = normalize(np.array([all_embeddings[cid][used_model] for cid in eligible_ids], dtype=np.float32))
    n_neighbors = (cluster_data.get("umap_params") or {}).get("n_neighbors", 15)
    coords_2d = load_or_project_2d(data_dir, eligible_ids, X, n_neighbors, refresh=refresh)

    point_labels = [assignment.get(cid, "noise") for cid in eligible_ids]
    counts: dict[str, int] = {}
    for label in point_labels:
        if label != "noise":
            counts[label] = counts.get(label, 0) + 1
    names = sorted(counts, key=lambda n: -counts[n])

    sources: dict[str, set[str]] = {name: set() for name in names}
    for cluster in clusters:
        for cid in cluster["claim_ids"]:
            if assignment.get(cid) in sources:
                sources[assignment[cid]].add(cluster["label"])
    for name in names:
        origins = sorted(sources[name])
        logger.info(f"{name}: {counts[name]} claims from {len(origins)} cluster(s) — {', '.join(origins)}")

    blueprint_dir.mkdir(parents=True, exist_ok=True)
    plot_groups(coords_2d, point_labels, names, blueprint_dir / _FIG_FILENAME)
    logger.info(f"{len(clusters)} clusters collapsed into {len(names)} blueprint(s).")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data-dir", required=True, metavar="PATH", help="Dataset directory containing clusters.json."
    )
    parser.add_argument(
        "--blueprint-dir",
        required=True,
        metavar="PATH",
        help=f"Directory of synthesized blueprints containing {_LOG_FILENAME}. The plot is written here.",
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help=f"Fallback embedding key (default: {DEFAULT_EMBEDDING_MODEL}); "
        "the model stored in clusters.json wins.",
    )
    parser.add_argument(
        "--refresh-projection", action="store_true", help="Refit the 2D UMAP instead of reusing the cache."
    )
    args = parser.parse_args()

    _process(
        Path(args.data_dir),
        Path(args.blueprint_dir),
        embedding_model=args.embedding_model,
        refresh=args.refresh_projection,
    )


if __name__ == "__main__":
    main()
