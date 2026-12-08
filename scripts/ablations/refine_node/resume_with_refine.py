#!/usr/bin/env python3
"""Continue a finished blueprint run with the refine node enabled.

    python -m scripts.ablations.refine_node.resume_with_refine \
        --run-dir out/veritas-2026_q1-7class-20260806-eom_v4_hybrid-fixes \
        --data-dir data/veritas_2026_q1_with_fact_checks

Rebuilds each claim's state as it stood when the blueprint graph finalized —
evidence, check ledger, node and task history — then diverts into the refine node
and lets the existing agent loop spend whatever iteration budget was left.

Only claims that would actually divert are re-run; the rest are copied from the
original results untouched, since the refine flag is a no-op for them. That makes
this a paired A/B on the same claims with the whole pre-finalize trajectory held
fixed, so nothing of the effect is buried in temperature-1.0 resampling.

Results go to a new directory; the original run's results, summary and traces are
never touched.

Its ``temp/`` media registry IS written to, however. Recovered evidence carries
``<image:N>`` ids that only resolve there, so ezmm is pointed at it, and media
that refine retrieves is registered into it as a side effect. The writes are
additive — existing ids keep their meaning and the original traces still
resolve — but the registry grows, and nothing else should be using that run
concurrently while this is in flight.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

import ezmm
from ezmm.common.registry import ItemRegistry
from tqdm import tqdm

from mafc.agents.common import AgentSession
from mafc.agents.fact_check.agent import REFINE_NODE_ID
from mafc.agents.fact_check.resume import load_trace, state_from_trace
from mafc.agents.fact_check.tracing import FactCheckTraceRecorder
from mafc.blueprints import BlueprintRegistry
from mafc.common.logger import logger
from mafc.common.modeling.prompt import Prompt
from mafc.eval.run_config import BenchmarkRunConfig
from mafc.eval.single import build_fact_check_agent, extract_predicted_label, extract_predicted_score
from mafc.eval.veritas.benchmark import VeriTaS

# ezmm's ItemRegistry shares one SQLite cursor across threads; without a lock
# concurrent media resolution segfaults (same patch as scripts/run_benchmark.py).
_registry_lock = threading.RLock()
for _name in ("get", "get_by_path", "add_item", "get_cached", "update_file_path", "contains"):
    _orig = getattr(ItemRegistry, _name)

    def _make_locked(m):
        def _locked(self, *args, **kwargs):
            with _registry_lock:
                return m(self, *args, **kwargs)

        return _locked

    setattr(ItemRegistry, _name, _make_locked(_orig))


# Bound ezmm's item cache with an LRU policy (same patch as run_benchmark.py).
# Every loaded Image/Video keeps its decoded bitmap in a process-wide dict that is
# never evicted; over a full split that grows until the OS kills the process,
# which surfaces as a bare "killed" with no traceback.
_ITEM_CACHE_MAX = int(os.environ.get("MAFC_ITEM_CACHE_MAX", "512"))


def _lru_get_cached(self, kind, identifier):
    with _registry_lock:
        key = (kind, identifier)
        item = self.cache.get(key)
        if item is not None:
            self.cache.pop(key, None)
            self.cache[key] = item
        return item


def _lru_add_to_cache(self, item, identifier):
    with _registry_lock:
        key = (item.kind, identifier)
        self.cache.pop(key, None)
        self.cache[key] = item
        while len(self.cache) > _ITEM_CACHE_MAX:
            self.cache.pop(next(iter(self.cache)), None)


ItemRegistry._get_cached = _lru_get_cached
ItemRegistry._add_to_cache = _lru_add_to_cache

_ZERO_COST = {"cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, help="Finished blueprint run to continue.")
    p.add_argument("--data-dir", required=True, help="Dataset dir (claims.json + media).")
    p.add_argument("--out", default=None, help="Default: <run-dir>-refined.")
    p.add_argument("--split", default="2026_q1")
    p.add_argument("--label-scheme", type=int, default=7, choices=(3, 7))
    p.add_argument("--workers", type=int, default=4, help="Claims resumed in parallel (default: 4).")
    p.add_argument("--first-n", type=int, default=None)
    p.add_argument("--sample-ids", default=None, help="Comma-separated ids, or a JSON file with a list.")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Report how many claims would divert into refine, then stop. Costs nothing.",
    )
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def _resolve_ids(raw: str | None) -> set[str] | None:
    if not raw:
        return None
    if Path(raw).exists():
        with open(raw) as f:
            return {str(x) for x in json.load(f)}
    return {x.strip() for x in raw.split(",") if x.strip()}


def _resume_one(sample, agent, trace_dir: Path | None, blueprint_by_name) -> dict[str, Any] | None:
    """Resume one claim into refine. Returns None when it would not divert."""
    trace_path = Path(agent._resume_run_dir) / "traces" / f"benchmark_{sample.id}.fact_check_trace.json"
    raw = load_trace(trace_path)
    if raw is None:
        return None
    blueprint = blueprint_by_name.get((raw.get("blueprint") or {}).get("name"))
    if blueprint is None:
        logger.warning(f"[resume] claim {sample.id}: blueprint not found; skipping")
        return None

    state = state_from_trace(raw, blueprint)
    if not agent._should_refine(state):
        return None

    start = time.monotonic()
    errors: list[str] = []
    session = AgentSession(
        id=f"refine:{sample.id}",
        goal=Prompt(text="Continue this fact-check with the remaining iteration budget."),
        claim=sample.input,
        cutoff_date=sample.input.date.date() if sample.input.date is not None else None,
    )
    trace = FactCheckTraceRecorder(str(trace_dir) if trace_dir else None, session, agent.name)

    n_before = len(state.evidences)
    # Captured before refine runs: the loop resolves checks as it goes, so reading
    # this afterwards would report an empty set for every claim that succeeded.
    open_at_entry = list(state.open_check_ids())
    # State-only move: the divert already happened in the original run's terms,
    # and the trace recorder has no active iteration to record it against yet.
    agent.position_at_refine(state)
    max_iterations = blueprint.policy_constraints.max_iterations
    result = None
    try:
        for iteration in range(state.iteration + 1, max_iterations + 1):
            if agent._execute_iteration(
                session=session,
                claim=sample.input,
                state=state,
                iteration=iteration,
                errors=errors,
                trace=trace,
            ):
                break
        result = agent._finalize_run(session=session, state=state, errors=errors, trace=trace)
    except Exception as exc:
        logger.error(f"[resume] claim {sample.id}: {type(exc).__name__}: {exc}")
        return {
            "claim_id": sample.id,
            "ground_truth": sample.label.value,
            "predicted": None,
            "predicted_score": None,
            "correct": False,
            "errors": [f"{type(exc).__name__}: {exc}"],
            "duration_ms": round((time.monotonic() - start) * 1000),
            "cost": dict(_ZERO_COST),
            "resumed": True,
            "refine_iterations": 0,
        }
    finally:
        # run() does this in its own finally; mirroring it is what populates the
        # usage totals and writes the trace to disk.
        trace.finalize(session=session, state=state, result=result, errors=errors)

    predicted = extract_predicted_label(result)
    summary = (result.trace or trace.trace or {}).get("summary") or {}
    return {
        "claim_id": sample.id,
        "ground_truth": sample.label.value,
        "predicted": predicted,
        "predicted_score": extract_predicted_score(result),
        "correct": predicted == sample.label.value if predicted is not None else False,
        "errors": list(result.errors),
        "duration_ms": round((time.monotonic() - start) * 1000),
        "cost": {
            "cost_usd": summary.get("total_cost_usd", 0.0),
            "input_tokens": summary.get("total_input_tokens", 0),
            "output_tokens": summary.get("total_output_tokens", 0),
            "total_tokens": summary.get("total_input_tokens", 0) + summary.get("total_output_tokens", 0),
        },
        "resumed": True,
        "evidence_before": n_before,
        "evidence_after": len(state.evidences),
        "refine_iterations": state.node_history.count(REFINE_NODE_ID),
        "open_checks_at_entry": open_at_entry,
    }


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    out_dir = Path(args.out) if args.out else Path(f"{run_dir}-refined")
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.set_experiment_dir(out_dir)
    logger.set_log_level(args.log_level.lower())
    # Reuse the ORIGINAL run's registry: media references inside recovered
    # evidence are ids in that registry and resolve nowhere else.
    ezmm.set_ezmm_path(run_dir / "temp")

    config = BenchmarkRunConfig.from_yaml(run_dir / "config.yaml")
    if config.blueprints is None:
        raise SystemExit("this script resumes blueprint runs; the config has no 'blueprints' section")
    config.blueprints.enable_refine_node = True

    benchmark = VeriTaS(data_path=args.data_dir, variant=args.split, label_scheme=args.label_scheme)
    samples = list(benchmark)
    ids = _resolve_ids(args.sample_ids)
    if ids is not None:
        samples = [s for s in samples if s.id in ids]
    elif args.first_n is not None:
        samples = samples[: args.first_n]

    registry = BlueprintRegistry.from_path(config.blueprints.config_dir)
    blueprint_by_name = {bp.name: bp for bp in registry.get_all()}

    original = {}
    with open(run_dir / "results.jsonl") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                original[str(r["claim_id"])] = r

    agent = build_fact_check_agent(config, benchmark, out_dir / "traces" if config.run.traces else None)
    agent._resume_run_dir = str(run_dir)

    # Eligibility is deterministic from the recorded state, so it can be counted
    # without spending anything — and it is what decides the size of the bill.
    eligible: list = []
    for sample in samples:
        raw = load_trace(run_dir / "traces" / f"benchmark_{sample.id}.fact_check_trace.json")
        if raw is None:
            continue
        bp = blueprint_by_name.get((raw.get("blueprint") or {}).get("name"))
        if bp is None:
            continue
        if agent._should_refine(state_from_trace(raw, bp)):
            eligible.append(sample)

    logger.info(
        f"[resume] {len(eligible)}/{len(samples)} claims would divert into refine "
        f"({len(eligible) / max(len(samples), 1):.1%}); the rest are copied unchanged."
    )
    if args.dry_run:
        (out_dir / "eligible_ids.json").write_text(
            json.dumps([s.id for s in eligible], indent=2), encoding="utf-8"
        )
        return

    (out_dir / "traces").mkdir(parents=True, exist_ok=True)
    resumed: dict[str, dict] = {}
    if eligible:
        pbar = tqdm(total=len(eligible), desc="refine", unit="claim", dynamic_ncols=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(_resume_one, s, agent, out_dir / "traces", blueprint_by_name): s for s in eligible
            }
            for future in as_completed(futures):
                sample = futures[future]
                try:
                    row = future.result()
                except Exception as exc:
                    logger.error(f"[resume] {sample.id}: {type(exc).__name__}: {exc}")
                    row = None
                if row is not None:
                    resumed[row["claim_id"]] = row
                pbar.update(1)
        pbar.close()

    merged = []
    for sample in samples:
        row = resumed.get(sample.id) or original.get(sample.id)
        if row is None:
            continue
        row = {**row, **benchmark.sample_extra_fields(sample)}
        row.setdefault("resumed", False)
        merged.append(row)

    with open(out_dir / "results.jsonl", "w") as f:
        for row in merged:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    metrics = benchmark.compute_metrics(merged)
    n_res = sum(1 for r in merged if r.get("resumed"))
    cost = sum((r.get("cost") or {}).get("cost_usd", 0.0) for r in merged if r.get("resumed"))
    summary = {
        "total": len(merged),
        "resumed": n_res,
        "carried_over": len(merged) - n_res,
        "refine_cost_usd": round(cost, 4),
        "metrics": metrics,
    }
    logger.write_benchmark_summary(summary)
    if metrics:
        (out_dir / "metrics_report.txt").write_text(
            f"Refine-node resume of {run_dir}\n"
            f"resumed {n_res} of {len(merged)} claims; cost ${cost:.2f}\n"
            + "=" * 72
            + "\n"
            + benchmark.format_metrics_report(metrics),
            encoding="utf-8",
        )
    logger.info(
        f"[resume] done. resumed={n_res} carried_over={len(merged) - n_res} "
        f"mse={metrics.get('mse')} acc={metrics.get('accuracy')} cost=${cost:.2f} -> {out_dir}"
    )


if __name__ == "__main__":
    main()
