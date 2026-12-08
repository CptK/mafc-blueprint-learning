#!/usr/bin/env python3
"""Step 2 of the ground-truth-evidence ablation: claim + ground-truth evidence -> label.

    python scripts/ablations/gt_evidence/judge_gt_evidence.py \
        --data-dir data/veritas_2026_q1_with_fact_checks --split 2026_q1 --mode evidence_only

Runs ONLY the judge. No blueprint, no planner, no web search, no media agent —
the evidence comes from `gt_evidence.json` (step 1) instead of retrieval, so what
the number measures is the judge's ceiling given perfect evidence.

Modes, from honest ceiling to trivial one:

    evidence_only   findings only, the fact-checker's rating withheld (default)
    with_verdict    findings plus the fact-checker's stated conclusion
    raw_article     the whole article as one source (needs no step 1)

Writes results.jsonl, summary.json, and metrics_report.txt in the same shape as
a normal benchmark run, so the output is directly comparable to out/<run>/ and
readable by the existing metrics tooling. Resumes automatically from results.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

import ezmm
from ezmm.common.registry import ItemRegistry
from tqdm import tqdm

from mafc.agents.common import AgentSession
from mafc.agents.judge.agent import JudgeAgent
from mafc.common.logger import logger
from mafc.common.modeling import make_model
from mafc.common.modeling.prompt import Prompt
from mafc.eval.veritas.gt_evidence.assembly import MODES, build_evidences, build_pipeline_evidences
from mafc.eval.veritas.gt_evidence.comparison import (
    GOLD_INJECTIONS,
    PIPELINE_FILTERS,
    load_comparisons,
    load_pipeline_evidence,
    select_gold_indices,
    select_indices,
)
from mafc.eval.veritas.gt_evidence.models import load_gt_evidence
from mafc.eval.veritas.benchmark import VeriTaS

# ezmm's ItemRegistry shares one SQLite cursor across threads; without a lock
# concurrent media resolution segfaults (same patch as scripts/run_benchmark.py).
# Applied after imports but before any registry is instantiated, which happens
# at set_ezmm_path/benchmark-load time in main().
_registry_lock = threading.RLock()
for _name in ("get", "get_by_path", "add_item", "get_cached", "update_file_path", "contains"):
    _orig = getattr(ItemRegistry, _name)

    def _make_locked(m):
        def _locked(self, *args, **kwargs):
            with _registry_lock:
                return m(self, *args, **kwargs)

        return _locked

    setattr(ItemRegistry, _name, _make_locked(_orig))


# Bound ezmm's in-memory item cache with an LRU policy (same patch as
# scripts/run_benchmark.py). ezmm caches every loaded Image/Video — each holding
# its decoded bitmap — in a process-wide dict that is never evicted, so a run over
# a full split grows until the OS kills the process. That shows up as a bare
# "killed" with no traceback, which is what a long arm here looks like when it
# dies. Evicted items reload transparently from disk on the next get().
_ITEM_CACHE_MAX = int(os.environ.get("MAFC_ITEM_CACHE_MAX", "512"))


def _lru_get_cached(self, kind, identifier):
    with _registry_lock:
        key = (kind, identifier)
        item = self.cache.get(key)
        if item is not None:  # touch -> most-recently-used
            self.cache.pop(key, None)
            self.cache[key] = item
        return item


def _lru_add_to_cache(self, item, identifier):
    with _registry_lock:
        key = (item.kind, identifier)
        self.cache.pop(key, None)  # refresh recency if already present
        self.cache[key] = item
        while len(self.cache) > _ITEM_CACHE_MAX:
            self.cache.pop(next(iter(self.cache)), None)  # evict least-recently-used


ItemRegistry._get_cached = _lru_get_cached
ItemRegistry._add_to_cache = _lru_add_to_cache

_ZERO_COST = {"cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="Dataset dir with claims.json and gt_evidence.json.")
    p.add_argument("--split", default="2026_q1", help="Benchmark variant label (default: 2026_q1).")
    p.add_argument("--label-scheme", type=int, default=7, choices=(3, 7), help="Default: 7.")
    p.add_argument(
        "--mode",
        default="evidence_only",
        choices=[
            *MODES,
            *(f"pipeline_{f}" for f in PIPELINE_FILTERS),
            *(f"augment_{g}" for g in GOLD_INJECTIONS),
        ],
        help="Gold arms: evidence_only (default), with_verdict, raw_article. "
        "Filtered-pipeline arms: pipeline_none/_oracle/_relevance/_random. "
        "Augmented arms (pipeline evidence PLUS gold findings): augment_missing "
        "(counterfactual repair), augment_found (volume control), augment_all. "
        "All pipeline_*/augment_* modes need --run-dir; all but pipeline_none need --comparison.",
    )
    p.add_argument("--run-dir", default=None, help="Pipeline run dir with traces/ (pipeline_* modes).")
    p.add_argument(
        "--comparison",
        default=None,
        help="evidence_comparison.json driving the filters. Default: <run-dir>/evidence_comparison.json.",
    )
    p.add_argument("--seed", type=int, default=0, help="Seed for the pipeline_random arm (default: 0).")
    p.add_argument(
        "--gt-evidence",
        default=None,
        help="Path to gt_evidence.json (default: <data-dir>/gt_evidence.json). Unused for raw_article.",
    )
    p.add_argument("--model", default="gemini_3_flash", help="Judge model (default: gemini_3_flash).")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-response-length", type=int, default=64000)
    p.add_argument(
        "--n-samples",
        type=int,
        default=3,
        help="Independent judge samples per claim, aggregated by mean numeric label (default: 3, "
        "matching the pipeline runs this ablation is compared against).",
    )
    p.add_argument("--workers", type=int, default=8, help="Claims judged in parallel (default: 8).")
    p.add_argument(
        "--out", default=None, help="Run directory (default: out/gt_evidence-<split>-<mode>-<ts>)."
    )
    p.add_argument("--first-n", type=int, default=None, help="Judge only the first N claims.")
    p.add_argument(
        "--sample-ids", default=None, help="Comma-separated claim ids, or a JSON file with a list."
    )
    p.add_argument("--traces", action="store_true", help="Write per-claim judge traces to <out>/traces/.")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def _resolve_sample_ids(raw: str | None) -> set[str] | None:
    if not raw:
        return None
    if Path(raw).exists():
        with open(raw) as f:
            return {str(x) for x in json.load(f)}
    return {x.strip() for x in raw.split(",") if x.strip()}


def _judge_one(
    sample,
    agent: JudgeAgent,
    benchmark: VeriTaS,
    evidences: list,
    mode: str,
) -> dict[str, Any]:
    """Run the judge on one claim's ground-truth evidence."""
    start = time.monotonic()
    predicted: str | None = None
    predicted_score: float | None = None
    justification: str | None = None
    errors: list[str] = []
    cost = dict(_ZERO_COST)

    try:
        session = AgentSession(
            id=f"gt_evidence:{sample.id}",
            goal=Prompt(text="Judge this claim using the fact-checker's own evidence."),
            claim=sample.input,
            evidences=evidences,
        )
        result = agent.run(session)
        trace = result.trace or {}
        decision = trace.get("decision") or {}
        predicted = decision.get("label")
        score = decision.get("score")
        predicted_score = float(score) if isinstance(score, (int, float)) else None
        justification = decision.get("justification")
        errors = list(result.errors)
        summary = trace.get("summary") or {}
        cost = {
            "cost_usd": summary.get("total_cost_usd", 0.0),
            "input_tokens": summary.get("total_input_tokens", 0),
            "output_tokens": summary.get("total_output_tokens", 0),
            "total_tokens": summary.get("total_input_tokens", 0) + summary.get("total_output_tokens", 0),
        }
    except Exception as e:
        errors.append(f"{type(e).__name__}: {e}")
        logger.error(f"[gt_evidence] Exception for claim {sample.id}: {type(e).__name__}: {e}")

    ground_truth = sample.label.value
    result_dict: dict[str, Any] = {
        "claim_id": sample.id,
        "ground_truth": ground_truth,
        "predicted": predicted,
        "predicted_score": predicted_score,
        "correct": predicted == ground_truth if predicted is not None else False,
        "errors": errors,
        "duration_ms": round((time.monotonic() - start) * 1000),
        "cost": cost,
        "judge_reason": justification,
        "mode": mode,
        "n_evidence": len(evidences),
    }
    result_dict.update(benchmark.sample_extra_fields(sample))
    return result_dict


def _summarize(results: list[dict[str, Any]], benchmark: VeriTaS, run_duration_s: float) -> dict[str, Any]:
    total = len(results)
    scored = [r for r in results if r.get("predicted") is not None]
    correct = sum(1 for r in scored if r.get("correct"))
    summary: dict[str, Any] = {
        "total": total,
        "completed": len(scored),
        "errored": total - len(scored),
        "correct": correct,
        "accuracy": correct / len(scored) if scored else None,
        "run_duration_s": round(run_duration_s, 1),
        "avg_n_evidence": (round(sum(r.get("n_evidence", 0) for r in results) / total, 2) if total else None),
        "cost": {
            "cost_usd": round(sum((r.get("cost") or {}).get("cost_usd", 0.0) for r in results), 6),
            "input_tokens": sum((r.get("cost") or {}).get("input_tokens", 0) for r in results),
            "output_tokens": sum((r.get("cost") or {}).get("output_tokens", 0) for r in results),
        },
    }
    if scored:
        summary["metrics"] = benchmark.compute_metrics(results)
    return summary


def main() -> None:
    args = parse_args()

    valid = {
        *MODES,
        *(f"pipeline_{f}" for f in PIPELINE_FILTERS),
        *(f"augment_{g}" for g in GOLD_INJECTIONS),
    }
    if args.mode not in valid:
        raise SystemExit(f"unknown mode {args.mode!r}")

    data_dir = Path(args.data_dir)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = (
        Path(args.out) if args.out else Path("out") / f"gt_evidence-{args.split}-{args.mode}-{timestamp}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    logger.set_experiment_dir(run_dir)
    logger.set_log_level(args.log_level.lower())
    ezmm.set_ezmm_path(run_dir / "temp")

    (run_dir / "run_meta.json").write_text(
        json.dumps({**vars(args), "run_dir": str(run_dir)}, indent=2), encoding="utf-8"
    )

    benchmark = VeriTaS(data_path=str(data_dir), variant=args.split, label_scheme=args.label_scheme)
    samples = list(benchmark)

    sample_ids = _resolve_sample_ids(args.sample_ids)
    if sample_ids is not None:
        samples = [s for s in samples if s.id in sample_ids]
    elif args.first_n is not None:
        samples = samples[: args.first_n]

    is_pipeline_arm = args.mode.startswith("pipeline_")
    is_augment_arm = args.mode.startswith("augment_")
    injection = args.mode.removeprefix("augment_") if is_augment_arm else ""
    n_injected: dict[str, tuple[int, int]] = {}
    gt_path = Path(args.gt_evidence) if args.gt_evidence else data_dir / "gt_evidence.json"
    gt_evidence = {}
    if not is_pipeline_arm and args.mode != "raw_article":
        gt_evidence = load_gt_evidence(gt_path)
        if not gt_evidence:
            raise SystemExit(
                f"No extractions found at {gt_path}. Run extract_gt_evidence.py first, "
                f"or use --mode raw_article which needs no extraction step."
            )
        logger.info(f"[gt_evidence] Loaded {len(gt_evidence)} extractions from {gt_path}")

    traces: dict[str, Path] = {}
    comparisons = {}
    filter_name = ""
    if is_pipeline_arm or is_augment_arm:
        filter_name = args.mode.removeprefix("pipeline_") if is_pipeline_arm else ""
        if not args.run_dir:
            raise SystemExit(f"--mode {args.mode} needs --run-dir pointing at a pipeline run")
        pipeline_run = Path(args.run_dir)
        for pattern in ("traces/benchmark_*.fact_check_trace.json", "traces/benchmark_*.strategy_trace.json"):
            for path in pipeline_run.glob(pattern):
                traces[path.name.split("_", 1)[1].split(".")[0]] = path
        if not traces:
            raise SystemExit(f"No traces under {pipeline_run}/traces")
        if filter_name != "none":
            cmp_path = Path(args.comparison) if args.comparison else pipeline_run / "evidence_comparison.json"
            comparisons = load_comparisons(cmp_path)
            if not comparisons:
                raise SystemExit(
                    f"No usable comparisons at {cmp_path}. Run compare_evidence.py first "
                    f"(a file from an older taxonomy is discarded rather than reused)."
                )
            logger.info(f"[gt_evidence] Loaded {len(comparisons)} comparisons from {cmp_path}")
        logger.info(f"[gt_evidence] {len(traces)} traces from {pipeline_run}")

    # Assemble evidence up front so claims with nothing usable are reported as a
    # skip count rather than silently judged on an empty evidence set — which the
    # judge would (correctly) abort on, quietly shrinking the eval set.
    jobs: list[tuple[Any, list]] = []
    skipped: list[str] = []
    # Per-claim RNG seeded from the claim id so the random arm is reproducible and
    # independent of how many workers run or in what order they finish.
    for sample in samples:
        if is_augment_arm:
            trace_path = traces.get(sample.id)
            items = load_pipeline_evidence(trace_path) if trace_path else []
            c = comparisons.get(sample.id)
            gt = gt_evidence.get(sample.id)
            if c is None or gt is None or len(c.gold_found) != len(gt.items):
                evidences = []
            else:
                idx = select_gold_indices(
                    injection, c.gold_found, rng=random.Random(f"{args.seed}:{sample.id}")
                )
                injected = replace(gt, items=[gt.items[i] for i in idx])
                # Gold is appended after the pipeline's own evidence, identically in
                # every augmentation arm, so position effects cannot differ between them.
                evidences = build_pipeline_evidences(items) + build_evidences(
                    "evidence_only", gt=injected, review_url=sample.review_url
                )
                n_injected[sample.id] = (len(idx), sum(1 for f in c.gold_found if not f))
        elif is_pipeline_arm:
            trace_path = traces.get(sample.id)
            items = load_pipeline_evidence(trace_path) if trace_path else []
            if filter_name == "none":
                kept = items
            else:
                c = comparisons.get(sample.id)
                # A claim with evidence but no comparison cannot be filtered, and
                # silently passing it through unfiltered would contaminate the arm.
                if c is None or len(c.pipeline_status) != len(items):
                    kept = []
                else:
                    idx = select_indices(
                        filter_name,
                        c.pipeline_status,
                        c.pipeline_kinds,
                        rng=random.Random(f"{args.seed}:{sample.id}"),
                    )
                    kept = [items[i] for i in idx]
            evidences = build_pipeline_evidences(kept)
        else:
            evidences = build_evidences(
                args.mode,
                gt=gt_evidence.get(sample.id),
                article_content=sample.article_content,
                review_url=sample.review_url,
            )
        if evidences:
            jobs.append((sample, evidences))
        else:
            skipped.append(sample.id)

    done_ids = logger.load_completed_ids()
    if done_ids:
        jobs = [(s, e) for s, e in jobs if s.id not in done_ids]
        logger.info(f"[gt_evidence] Resuming: {len(done_ids)} claims already judged.")

    logger.info(
        f"[gt_evidence] mode={args.mode} | {len(jobs)} claims to judge | "
        f"{len(skipped)} skipped for lack of evidence | model={args.model} n_samples={args.n_samples}"
    )
    if skipped:
        logger.warning(
            f"[gt_evidence] Skipped claim ids (no evidence): {', '.join(skipped[:20])}"
            + (f" … +{len(skipped) - 20} more" if len(skipped) > 20 else "")
        )
        (run_dir / "skipped_ids.json").write_text(json.dumps(skipped, indent=2), encoding="utf-8")

    if n_injected:
        # The 'found' control cannot always match 'missing' on a low-recall claim —
        # there simply are not enough found findings to draw. Recording the shortfall
        # per claim lets the volume control be read only where it actually holds.
        total = sum(n for n, _ in n_injected.values())
        target = sum(t for _, t in n_injected.values())
        short = sorted(cid for cid, (n, t) in n_injected.items() if n < t)
        logger.info(
            f"[gt_evidence] injected {total} gold findings over {len(n_injected)} claims "
            f"({total / max(len(n_injected), 1):.1f}/claim)"
            + (f"; target was {target}" if target != total else "")
        )
        if short:
            logger.warning(
                f"[gt_evidence] {len(short)} claim(s) could not be count-matched to the "
                f"'missing' arm (too few findings of the required kind)."
            )
        (run_dir / "injection_counts.json").write_text(
            json.dumps(
                {cid: {"injected": n, "n_missing": t} for cid, (n, t) in n_injected.items()}, indent=2
            ),
            encoding="utf-8",
        )

    judge_model = make_model(
        args.model, temperature=args.temperature, max_response_length=args.max_response_length
    )
    agent = JudgeAgent(
        model=judge_model,
        class_definitions=benchmark.class_definitions,
        extra_judge_rules=benchmark.extra_judge_rules,
        n_samples=args.n_samples,
        label_numeric=getattr(benchmark, "label_numeric", None),
        trace_dir=(run_dir / "traces") if args.traces else None,
    )
    if args.traces:
        (run_dir / "traces").mkdir(parents=True, exist_ok=True)

    run_start = time.monotonic()
    if jobs:
        pbar = tqdm(total=len(jobs), desc=f"gt_evidence/{args.mode}", unit="claim", dynamic_ncols=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_judge_one, s, agent, benchmark, e, args.mode): s for s, e in jobs}
            for future in as_completed(futures):
                sample = futures[future]
                try:
                    result = future.result()
                except Exception as e:
                    result = {
                        "claim_id": sample.id,
                        "ground_truth": sample.label.value,
                        "predicted": None,
                        "predicted_score": None,
                        "correct": False,
                        "errors": [f"{type(e).__name__}: {e}"],
                        "duration_ms": 0,
                        "cost": dict(_ZERO_COST),
                        "mode": args.mode,
                        **benchmark.sample_extra_fields(sample),
                    }
                logger.save_benchmark_result(result)
                pbar.set_postfix_str(
                    f"{'✓' if result['correct'] else '✗'} {result['claim_id']} "
                    f"{result['predicted']} / {result['ground_truth']}"
                )
                pbar.update(1)
        pbar.close()

    # Summarize over everything in results.jsonl, so resumed runs report the full set.
    all_results: list[dict[str, Any]] = []
    if logger.results_path.exists():
        with open(logger.results_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        all_results.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass

    summary = _summarize(all_results, benchmark, time.monotonic() - run_start)
    summary["mode"] = args.mode
    summary["skipped_no_evidence"] = len(skipped)
    logger.write_benchmark_summary(summary)

    metrics = summary.get("metrics") or {}
    if metrics:
        report = benchmark.format_metrics_report(metrics)
        header = (
            f"Ground-truth-evidence ablation — mode={args.mode}\n"
            f"data={data_dir}  judge={args.model} (n_samples={args.n_samples})\n"
            f"judged={summary['completed']}  skipped_no_evidence={len(skipped)}\n"
            f"avg_evidence_items={summary.get('avg_n_evidence')}\n" + "=" * 72 + "\n"
        )
        (run_dir / "metrics_report.txt").write_text(header + report, encoding="utf-8")
        for plot in benchmark.save_metric_plots(metrics, run_dir):
            logger.info(f"[gt_evidence] Plot saved to {plot}")

    acc = f"{summary['accuracy']:.1%}" if summary["accuracy"] is not None else "n/a"
    mse = metrics.get("mse")
    logger.info(
        f"[gt_evidence] Done ({args.mode}). Accuracy: {acc} "
        f"({summary['correct']}/{summary['completed']})"
        + (f" | MSE: {mse:.4f}" if isinstance(mse, (int, float)) else "")
        + f" | Cost: ${summary['cost']['cost_usd']:.4f} | -> {run_dir}"
    )


if __name__ == "__main__":
    main()
