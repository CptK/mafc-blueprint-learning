#!/usr/bin/env python3
"""Re-judge a finished run's stored evidence with one judge config.

    python scripts/rejudge_run.py --run-dir out/example-run --model claude_5_opus
    python scripts/rejudge_run.py --run-dir out/example-run --model gemini_3.6_flash \
        --out-dir out/example-run/rejudge --n-samples 5

One invocation, one judge. Results land in ``<out-dir>/<name>/`` (default
``<run-dir>/rejudge/<model>``) in the same shape as a normal benchmark run —
results.jsonl, summary.json, metrics_report.txt, confusion_matrix_*.pdf — so
every existing metrics tool reads them without special-casing.

The investigation evidence is never re-run: each claim's judge input is recovered
from its trace, so any delta against the original run is attributable to the
judge alone. Run the script again with a different --model to add a sibling
directory; each run prints a paired comparison over every sibling found plus the
original judge, and writes it to ``<out-dir>/comparison.txt``.

The judge takes the same knobs as a normal run's ``agents.judge`` block — model,
temperature, max_response_length, n_samples — defaulting to the source run's own
config.yaml, so re-judging with only ``--model`` changes exactly one thing. The
replay-specific options:

    --replay prompt     replay the recorded judge prompt verbatim (default,
                        highest fidelity: byte-identical to what was judged)
    --replay evidence   parse the evidence back out and let JudgeAgent rebuild the
                        prompt, so changed class definitions / judge rules /
                        referent handling take effect. NOT byte-identical: the
                        referent block is regenerated from Evidence.referent,
                        which the prompt does not carry, so it comes out empty
                        unless --verify-referents re-resolves it. Use this to
                        change the judge's contract, not to measure a model swap.
    --system current    rebuild the system prompt from the current benchmark judge
                        rules. Under --replay prompt this is the only thing that
                        changes, which makes it the A/B for a judge-rules edit.
    --verify-referents  re-resolve referent status over the network
                        (--replay evidence only; costs requests, non-deterministic)
    --no-keep-referent  drop per-item "Referent status:" annotations when parsing
                        evidence back out (--replay evidence only)

Re-judging with no options changed reproduces the original judge, which is how you
measure resampling noise at temperature > 0 — read any other delta against that,
not against zero.

Resumes automatically from the output directory's results.jsonl.

Runs moved to another machine keep the absolute media paths their registry was
built with, so dataset media has to be found again: the run's own config.yaml
(benchmark.data_path) is used as a search root, and --media-root adds more.

Each re-judge works on its own copy of the run's item registry, so re-judging one
run with several models in parallel does not contend for one SQLite DB. Put that
copy on local disk with --registry-dir when the run sits on a network filesystem.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ezmm
import yaml
from ezmm.common.registry import ItemRegistry, item_registry
from tqdm import tqdm

import mafc  # noqa: F401 — loads config/.env

from mafc.agents.common import AgentSession
from mafc.agents.judge.agent import JudgeAgent
from mafc.common.claim import Claim
from mafc.common.logger import logger
from mafc.common.modeling import make_model
from mafc.common.modeling.message import Message, MessageRole
from mafc.common.modeling.prompt import Prompt
from mafc.eval.run_config import JudgeAgentConfig
from mafc.eval.veritas.benchmark import VeriTaS
from mafc.eval.veritas.gt_evidence.pipeline_evidence import (
    TRACE_GLOBS,
    claim_id_from_trace_path,
    parse_evidence_block,
)
from mafc.eval.veritas.labels import (
    CLASS_DEFINITIONS_3,
    CLASS_DEFINITIONS_7,
    judge_contract_7,
    EXTRA_JUDGE_RULES_3,
    EXTRA_JUDGE_RULES_7,
    LABEL_NUMERIC_3,
    LABEL_NUMERIC_7,
)
from mafc.utils.media import deduplicate_media
from mafc.utils.registry_paths import clone_registry, install_path_healer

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


# Bound ezmm's in-memory item cache with an LRU policy (same patch as
# scripts/run_benchmark.py). ezmm caches every loaded Image/Video — each holding
# its decoded bitmap — in a process-wide dict that is never evicted, so a full
# split grows until the OS kills the process, which looks like a bare "killed"
# with no traceback. Evicted items reload transparently from disk.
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

SOURCE_ROW = "source (original judge)"


class RejudgeConfig(JudgeAgentConfig):
    """The judge config for this re-judge: a normal run's judge block plus replay options."""

    replay: Literal["prompt", "evidence"] = "prompt"
    system: Literal["recorded", "current"] = "recorded"
    keep_referent: bool = True
    verify_referents: bool = False
    workers: int = 8
    traces: bool = False
    retry_errors: bool = False


class LabelSchemeOnly(VeriTaS):
    """VeriTaS's label scheme and metrics, without loading its dataset.

    A rejudge needs class definitions, judge rules and the metric functions but
    not the claims — ground truth is carried over from the source run's own
    results.jsonl, which is also the only way the two are guaranteed to line up.
    Skipping the data load keeps a rejudge runnable after the dataset has moved,
    and keeps it from registering dataset media into the source run's ezmm
    registry (which this script has to point at to resolve evidence media).
    """

    def __init__(self, label_scheme: int = 7):  # deliberately does not call super().__init__
        if label_scheme not in (3, 7):
            raise ValueError(f"Unsupported label_scheme: {label_scheme}. Choose 3 or 7.")
        self.label_scheme = label_scheme
        if label_scheme == 7:
            # Mirrors VeriTaS.__init__: MAFC_JUDGE_CONTRACT can swap in the
            # baseline-matched contract, which only --system current applies.
            self.class_definitions, self.extra_judge_rules = judge_contract_7()
            self.label_numeric = LABEL_NUMERIC_7
        else:
            self.class_definitions = CLASS_DEFINITIONS_3
            self.extra_judge_rules = EXTRA_JUDGE_RULES_3
            self.label_numeric = LABEL_NUMERIC_3


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, help="Finished run to re-judge (needs traces/ and temp/).")
    p.add_argument("--out-dir", default=None, help="Parent for the result dir (default: <run-dir>/rejudge).")
    p.add_argument("--name", default=None, help="Result dir name under --out-dir (default: the model).")

    judge = p.add_argument_group("judge config (defaults: the source run's own config.yaml)")
    judge.add_argument("--model", default=None, help="Judge model shorthand, e.g. claude_5_opus.")
    judge.add_argument("--temperature", type=float, default=None)
    judge.add_argument("--max-response-length", type=int, default=None)
    judge.add_argument("--n-samples", type=int, default=None, help="Independent judge samples per claim.")

    replay = p.add_argument_group("replay")
    replay.add_argument("--replay", choices=("prompt", "evidence"), default="prompt")
    replay.add_argument("--system", choices=("recorded", "current"), default="recorded")
    replay.add_argument("--keep-referent", action=argparse.BooleanOptionalAction, default=True)
    replay.add_argument("--verify-referents", action="store_true")

    p.add_argument("--workers", type=int, default=8, help="Claims judged in parallel (default: 8).")
    p.add_argument("--traces", action="store_true", help="Write per-claim judge traces to <out>/traces/.")
    p.add_argument("--label-scheme", type=int, default=None, choices=(3, 7), help="Default: the run's own.")
    p.add_argument("--first-n", type=int, default=None, help="Re-judge only the first N claims.")
    p.add_argument("--only-ids", default=None, help="Comma-separated claim ids, or a JSON file with a list.")
    p.add_argument("--log-level", default="INFO")
    p.add_argument(
        "--retry-errors",
        action="store_true",
        help="On resume, re-judge claims whose stored row has no prediction (they count as done "
        "otherwise). Use it after fixing an environment failure.",
    )
    p.add_argument(
        "--media-root",
        action="append",
        default=None,
        metavar="DIR",
        help="Extra directory to look for media whose registered path is gone (repeatable). "
        "The run config's benchmark.data_path is searched anyway.",
    )
    p.add_argument(
        "--private-registry",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Work on a copy of the source run's item registry (default), so re-judges of one "
        "run do not contend for its SQLite DB. --no-private-registry uses the run's own.",
    )
    p.add_argument(
        "--registry-dir",
        default=None,
        metavar="DIR",
        help="Where to put that copy (default: <out>/temp). Use local disk when the run sits on "
        "a network filesystem.",
    )
    return p.parse_args()


def _resolve_ids(raw: str | None) -> set[str] | None:
    if not raw:
        return None
    if Path(raw).exists():
        with open(raw) as f:
            return {str(x) for x in json.load(f)}
    return {x.strip() for x in raw.split(",") if x.strip()}


def resolve_config(args: argparse.Namespace, run_config: dict[str, Any]) -> RejudgeConfig:
    """Merge the source run's judge block with whatever the CLI overrode."""
    merged: dict[str, Any] = dict((run_config.get("agents") or {}).get("judge") or {})
    overrides = {
        "model": args.model,
        "temperature": args.temperature,
        "max_response_length": args.max_response_length,
        "n_samples": args.n_samples,
        "replay": args.replay,
        "system": args.system,
        "keep_referent": args.keep_referent,
        "verify_referents": args.verify_referents,
        "workers": args.workers,
        "traces": args.traces,
        "retry_errors": args.retry_errors,
    }
    merged.update({k: v for k, v in overrides.items() if v is not None})
    if "model" not in merged:
        raise SystemExit(
            "No judge model: pass --model, or point --run-dir at a run whose config.yaml has one."
        )
    return RejudgeConfig(**merged)


def media_search_roots(
    args: argparse.Namespace, run_config: dict[str, Any], run_dir: Path
) -> list[Path]:
    """Where to look for media the source run registered under paths of its own machine.

    The registry only ever stores absolute paths, so a run copied to another
    machine (or another checkout) points its dataset media at directories that do
    not exist there. The run's config.yaml is the natural place to say where the
    dataset went — this makes editing benchmark.data_path in the copy do what it
    looks like it does — and --media-root covers everything else.
    """
    candidates: list[Path] = [Path(r) for r in (args.media_root or [])]

    bm = run_config.get("benchmark") or {}
    data_path = bm.get("data_path")
    if not data_path and bm.get("name") and bm.get("split"):
        data_path = f"data/{bm['name']}_{bm['split']}"
    if data_path:
        raw = Path(data_path).expanduser()
        # Relative paths in a run config are relative to wherever it was launched
        # from; try the obvious bases rather than guessing one.
        bases = [Path.cwd(), Path(__file__).resolve().parent.parent, run_dir]
        candidates += [raw] if raw.is_absolute() else [base / raw for base in bases]

    roots: list[Path] = []
    for candidate in candidates:
        candidate = candidate.expanduser().absolute()
        candidate = candidate.parent if candidate.is_file() else candidate  # claims.json -> its dir
        if candidate.is_dir() and candidate not in roots:
            roots.append(candidate)
    return roots


def prepare_registry(run_dir: Path, out: Path, private: bool, registry_dir: Path | None) -> Path:
    """Return the ezmm registry root for this re-judge, giving it a private copy by default.

    Re-judging one run with two models means two processes on the run's registry at
    once, which SQLite grants to one writer at a time and only where file locking
    works. On a network filesystem the second process instead fails at connect time
    with "locking protocol", and since ezmm assigns the connection before the
    failing PRAGMA, every later call trips over a cursor that was never created
    ("NoneType has no attribute execute"). A copy per re-judge avoids all of it.
    """
    source = run_dir / "temp"
    return clone_registry(source, registry_dir or (out / "temp")) if private else source


def connect_registry(registry: Path) -> None:
    """Open the registry now, so a locking failure is one clear error, not one per claim."""
    try:
        item_registry.connect()
    except sqlite3.Error as e:
        raise SystemExit(
            f"Cannot open the item registry at {registry}: {type(e).__name__}: {e}\n"
            "SQLite allows one writer and needs working file locks, which network "
            "filesystems often lack. Re-judging with --registry-dir on local disk "
            "(e.g. $TMPDIR) usually clears this."
        )


def dir_name_for(config: RejudgeConfig, explicit: str | None) -> str:
    """Directory name for this re-judge — the model, unless --name says otherwise."""
    return explicit or re.sub(r"[^A-Za-z0-9._-]+", "-", config.model).strip("-")


# ---------------------------------------------------------------------------
# Reading the source run
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TraceRecord:
    """One claim's recorded judge input."""

    claim_id: str
    claim_data: dict[str, Any]
    system_text: str
    user_text: str


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    return content.get("text", "") if isinstance(content, dict) else str(content)


def load_traces(run_dir: Path) -> dict[str, TraceRecord]:
    """Recover the recorded judge prompt for every claim that reached the judge.

    Both agents record a judge_run with the same prompt shape, so blueprint runs
    (.fact_check_trace.json) and Strategy.md runs (.strategy_trace.json) replay
    identically. Claims whose run errored before judging have no prompt and are
    omitted rather than judged on nothing.
    """
    records: dict[str, TraceRecord] = {}
    for pattern in TRACE_GLOBS:
        for path in sorted(run_dir.glob(pattern)):
            with open(path) as f:
                trace = json.load(f)
            judge_run = trace.get("judge_run") or {}
            system_text = user_text = None
            for message in judge_run.get("prompt_messages") or []:
                if message.get("role") == "system":
                    system_text = _message_text(message)
                elif message.get("role") == "user":
                    user_text = _message_text(message)
            if system_text is None or user_text is None:
                continue
            claim_id = claim_id_from_trace_path(path)
            records[claim_id] = TraceRecord(
                claim_id=claim_id,
                claim_data=judge_run.get("claim") or trace.get("claim") or {},
                system_text=system_text,
                user_text=user_text,
            )
    return records


def load_results(path: Path) -> dict[str, dict[str, Any]]:
    """Read a results.jsonl into {claim_id: row}; later rows win."""
    rows: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "claim_id" in row:
                rows[str(row["claim_id"])] = row
    return rows


def ground_truth_fields(row: dict[str, Any]) -> dict[str, Any]:
    """Carry over the benchmark's ground-truth columns, whatever they are named."""
    return {k: v for k, v in row.items() if k == "ground_truth" or k.startswith("gt_")}


def claim_from_trace(data: dict[str, Any]) -> Claim:
    """Rebuild the Claim the judge saw, media references included."""
    raw_date = data.get("date")
    date = None
    if raw_date:
        try:
            date = datetime.fromisoformat(raw_date)
        except ValueError:
            date = None
    return Claim(
        data.get("text") or "",
        id=data.get("id"),
        dataset=data.get("dataset"),
        author=data.get("author"),
        date=date,
        origin=data.get("origin"),
        meta_info=data.get("meta_info"),
    )


# ---------------------------------------------------------------------------
# Judging
# ---------------------------------------------------------------------------


class ReplayJudgeAgent(JudgeAgent):
    """A JudgeAgent that replays each claim's recorded prompt instead of building one.

    Subclassing rather than calling the model directly is what buys judge-config
    parity: sampling, aggregation, JSON repair, tracing and cost accounting all
    stay on the one code path a normal run uses, so only the prompt differs.
    """

    def __init__(self, *args, recorded: dict[str, tuple[str, str]], system_mode: str = "recorded", **kwargs):
        super().__init__(*args, **kwargs)
        self._recorded = recorded  # read-only after construction; safe across threads
        self.system_mode = system_mode

    def _build_messages(self, claim: Claim, evidences) -> list[Message]:
        recorded = self._recorded.get(str(claim.id))
        if recorded is None:
            raise KeyError(f"No recorded judge prompt for claim {claim.id}")
        system_text, user_text = recorded
        if self.system_mode == "current":
            # Take the system message the current benchmark rules would produce,
            # from the real builder, so this cannot drift from a normal run.
            system_text = str(super()._build_messages(claim, evidences)[0].content)
        return [
            Message(role=MessageRole.SYSTEM, content=Prompt(text=system_text)),
            Message(role=MessageRole.USER, content=deduplicate_media(Prompt(text=user_text))),
        ]


def judge_one(
    record: TraceRecord,
    agent: JudgeAgent,
    config: RejudgeConfig,
    source_row: dict[str, Any],
    run_name: str,
) -> dict[str, Any]:
    """Re-judge one claim, returning a row in normal-run results.jsonl shape."""
    start = time.monotonic()
    predicted: str | None = None
    predicted_score: float | None = None
    justification: str | None = None
    errors: list[str] = []
    cost = dict(_ZERO_COST)
    n_evidence = 0

    try:
        claim = claim_from_trace(record.claim_data)
        # Media stays resolvable because ezmm points at the source run's temp/;
        # the ids in the recorded prompt were assigned by that run's registry.
        evidences = parse_evidence_block(
            record.user_text,
            run=run_name,
            keep_referent=config.keep_referent,
            strip_media=False,
        )
        n_evidence = len(evidences)
        session = AgentSession(
            id=f"rejudge:{record.claim_id}",
            goal=Prompt(text="Re-judge this claim on the evidence the original run collected."),
            claim=claim,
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
        logger.error(f"[rejudge] Exception for claim {record.claim_id}: {type(e).__name__}: {e}")

    gt = ground_truth_fields(source_row)
    return {
        "claim_id": record.claim_id,
        "predicted": predicted,
        "predicted_score": predicted_score,
        "correct": predicted == gt.get("ground_truth") if predicted is not None else False,
        "errors": errors,
        "duration_ms": round((time.monotonic() - start) * 1000),
        "cost": cost,
        "judge_reason": justification,
        "n_evidence": n_evidence,
        "source_predicted": source_row.get("predicted"),
        **gt,
    }


def summarize(results: list[dict[str, Any]], benchmark: VeriTaS, run_duration_s: float) -> dict[str, Any]:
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


def rejudge(
    config: RejudgeConfig,
    out: Path,
    records: list[TraceRecord],
    all_records: dict[str, TraceRecord],
    source_rows: dict[str, dict[str, Any]],
    benchmark: VeriTaS,
    run_dir: Path,
    log_level: str,
) -> dict[str, Any]:
    """Judge every claim and write a full run-shaped output dir. Returns the summary."""
    logger.set_experiment_dir(out)
    logger.set_log_level(log_level.lower())
    (out / "rejudge_config.json").write_text(
        json.dumps({"source_run": str(run_dir), **config.model_dump()}, indent=2), encoding="utf-8"
    )

    todo = records
    done_ids = logger.load_completed_ids()
    if done_ids and config.retry_errors:
        # An errored row counts as done on resume, which is wrong after the failure
        # was in the environment rather than in the claim (a registry that would not
        # open, a dataset that was not mounted yet).
        errored = {i for i, r in load_results(logger.results_path).items() if r.get("predicted") is None}
        done_ids -= errored
        logger.info(f"[rejudge] Retrying {len(errored)} claims that errored earlier.")
    if done_ids:
        todo = [r for r in records if r.claim_id not in done_ids]
        logger.info(f"[rejudge] Resuming: {len(done_ids)} claims already judged.")

    model = make_model(
        config.model,
        temperature=config.temperature,
        max_response_length=config.max_response_length,
        # Each claim is judged n_samples times from one prompt, so the whole request
        # is a reusable prefix and the judge is this script's only model cost. Reuse
        # is within a claim, not across them: a sweep that varies the judge rules
        # changes the system text, which sits ahead of everything else in the prefix
        # and so starts a fresh cache entry per variant.
        cache="prompt",
    )
    judge_kwargs: dict[str, Any] = dict(
        model=model,
        class_definitions=benchmark.class_definitions,
        extra_judge_rules=benchmark.extra_judge_rules,
        n_samples=config.n_samples,
        label_numeric=getattr(benchmark, "label_numeric", None),
        trace_dir=(out / "traces") if config.traces else None,
    )
    if config.replay == "prompt":
        agent: JudgeAgent = ReplayJudgeAgent(
            recorded={r.claim_id: (r.system_text, r.user_text) for r in all_records.values()},
            system_mode=config.system,
            **judge_kwargs,
        )
    else:
        agent = JudgeAgent(verify_referents=config.verify_referents, **judge_kwargs)
    if config.traces:
        (out / "traces").mkdir(parents=True, exist_ok=True)

    logger.info(
        f"[rejudge] {len(todo)} claims | model={config.model} n_samples={config.n_samples} "
        f"replay={config.replay} system={config.system} workers={config.workers}"
    )

    run_start = time.monotonic()
    if todo:
        pbar = tqdm(total=len(todo), desc="rejudge", unit="claim", dynamic_ncols=True)
        with ThreadPoolExecutor(max_workers=config.workers) as pool:
            futures = {
                pool.submit(judge_one, r, agent, config, source_rows.get(r.claim_id, {}), run_dir.name): r
                for r in todo
            }
            for future in as_completed(futures):
                record = futures[future]
                try:
                    result = future.result()
                except Exception as e:
                    result = {
                        "claim_id": record.claim_id,
                        "predicted": None,
                        "predicted_score": None,
                        "correct": False,
                        "errors": [f"{type(e).__name__}: {e}"],
                        "duration_ms": 0,
                        "cost": dict(_ZERO_COST),
                        **ground_truth_fields(source_rows.get(record.claim_id, {})),
                    }
                logger.save_benchmark_result(result)
                pbar.set_postfix_str(
                    f"{'✓' if result['correct'] else '✗'} {result['claim_id']} "
                    f"{result['predicted']} / {result.get('ground_truth')}"
                )
                pbar.update(1)
        pbar.close()

    # Summarize over everything in results.jsonl, so a resumed run reports the full set.
    all_results = list(load_results(logger.results_path).values())
    summary = summarize(all_results, benchmark, time.monotonic() - run_start)
    summary["rejudge"] = {"source_run": str(run_dir), **config.model_dump()}
    logger.write_benchmark_summary(summary)

    metrics = summary.get("metrics") or {}
    if metrics:
        header = (
            f"Re-judge of {run_dir}\n"
            f"judge={config.model} (n_samples={config.n_samples}, temperature={config.temperature})  "
            f"replay={config.replay}  system={config.system}\n"
            f"judged={summary['completed']}  errored={summary['errored']}\n" + "=" * 72 + "\n"
        )
        (out / "metrics_report.txt").write_text(
            header + benchmark.format_metrics_report(metrics), encoding="utf-8"
        )
        for plot in benchmark.save_metric_plots(metrics, out):
            logger.info(f"[rejudge] Plot saved to {plot}")

    acc = f"{summary['accuracy']:.1%}" if summary["accuracy"] is not None else "n/a"
    mse = metrics.get("mse")
    logger.info(
        f"[rejudge] Done. Accuracy: {acc} ({summary['correct']}/{summary['completed']})"
        + (f" | MSE: {mse:.4f}" if isinstance(mse, (int, float)) else "")
        + f" | Cost: ${summary['cost']['cost_usd']:.4f} | -> {out}"
    )
    return summary


# ---------------------------------------------------------------------------
# Comparison over every re-judge done so far
# ---------------------------------------------------------------------------


def comparison_table(
    out_dir: Path, source_rows: dict[str, dict[str, Any]], benchmark: VeriTaS
) -> tuple[str, dict[str, Any]]:
    """Score every re-judge under out_dir, and the original judge, on shared claims.

    Reading the siblings off disk rather than from memory is what lets one
    invocation per model still produce a joint table: each run picks up whatever
    its predecessors left behind.

    Paired on purpose: claim difficulty varies far more than judges do, so an
    unpaired difference is mostly between-claim noise.
    """
    judged: dict[str, dict[str, dict[str, Any]]] = {}
    models: dict[str, str] = {}
    for child in sorted(p for p in out_dir.iterdir() if p.is_dir()):
        rows = load_results(child / "results.jsonl")
        if not rows:
            continue
        judged[child.name] = rows
        config_path = child / "rejudge_config.json"
        if config_path.exists():
            models[child.name] = (json.loads(config_path.read_text()) or {}).get("model", "")
    judged[SOURCE_ROW] = source_rows

    common: set[str] | None = None
    for rows in judged.values():
        scored = {i for i, r in rows.items() if r.get("predicted") is not None}
        common = scored if common is None else (common & scored)
    common = common or set()

    stats: dict[str, Any] = {}
    for name, rows in judged.items():
        subset = [rows[i] for i in sorted(common)]
        metrics = benchmark.compute_metrics(subset) if subset else {}
        stats[name] = {
            "n": len(subset),
            "model": models.get(name),
            "accuracy": metrics.get("accuracy"),
            "mse": metrics.get("mse"),
            "accuracy_3class": (metrics.get("coarsened_3class") or {}).get("accuracy"),
        }

    base = stats.get(SOURCE_ROW, {}).get("mse")
    lines = [
        "Re-judge comparison — same evidence, different judges",
        "=" * 84,
        f"paired on {len(common)} claims scored by every re-judge and by the original run",
        "",
        f"{'judge':<34}{'MSE':>10}{'vs source':>12}{'acc':>10}{'acc (3-class)':>16}",
        "-" * 84,
    ]
    for name, s in stats.items():
        mse = s["mse"]
        delta = f"{(mse - base) / base:+.0%}" if isinstance(mse, float) and base else "—"
        lines.append(
            f"{name:<34}"
            + (f"{mse:>10.4f}" if isinstance(mse, float) else f"{'—':>10}")
            + f"{delta:>12}"
            + (f"{s['accuracy']:>10.1%}" if isinstance(s["accuracy"], float) else f"{'—':>10}")
            + (f"{s['accuracy_3class']:>16.1%}" if isinstance(s["accuracy_3class"], float) else f"{'—':>16}")
        )
    lines += [
        "",
        "Lower MSE is better. The source row was judged inside the original run, on the",
        "same evidence — a re-judge that only changes the model is directly comparable to it.",
        "Re-judging with nothing changed measures resampling noise at temperature > 0;",
        "read every other delta against that, not against zero.",
    ]
    return "\n".join(lines) + "\n", {"paired_n": len(common), "judges": stats}


# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        raise SystemExit(f"No such run dir: {run_dir}")
    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "rejudge"

    run_config: dict[str, Any] = {}
    config_path = run_dir / "config.yaml"
    if config_path.exists():
        run_config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}

    config = resolve_config(args, run_config)
    out = out_dir / dir_name_for(config, args.name)
    out.mkdir(parents=True, exist_ok=True)

    # Media referenced by the recorded prompts belongs to the source run's registry.
    registry = prepare_registry(
        run_dir, out, args.private_registry, Path(args.registry_dir) if args.registry_dir else None
    )
    ezmm.set_ezmm_path(registry)
    connect_registry(registry)

    # Media registered by the source run under paths of its own machine has to be
    # found again before anything resolves it.
    roots = install_path_healer(*media_search_roots(args, run_config, run_dir))
    if not roots:
        print(
            "[rejudge] No media search root found — dataset media will only resolve if it sits "
            "where the source run left it. Set benchmark.data_path in the run's config.yaml, or "
            "pass --media-root."
        )

    label_scheme = args.label_scheme or (run_config.get("benchmark") or {}).get("label_scheme") or 7
    benchmark = LabelSchemeOnly(label_scheme=int(label_scheme))

    source_rows = load_results(run_dir / "results.jsonl")
    if not source_rows:
        raise SystemExit(f"No results.jsonl at {run_dir} — ground truth is carried over from the source run.")
    records = load_traces(run_dir)
    if not records:
        raise SystemExit(f"No traces with a recorded judge prompt under {run_dir}/traces")

    only_ids = _resolve_ids(args.only_ids)
    selected = [records[i] for i in sorted(records)]
    if only_ids is not None:
        selected = [r for r in selected if r.claim_id in only_ids]
    elif args.first_n is not None:
        selected = selected[: args.first_n]

    # Without a source row there is no ground truth, so the claim could be judged
    # but never scored — dropping it keeps summary.json honest.
    missing_gt = {r.claim_id for r in selected if r.claim_id not in source_rows}
    selected = [r for r in selected if r.claim_id not in missing_gt]

    print(
        f"run={run_dir} | traces_with_judge_prompt={len(records)} | claims={len(selected)}"
        + (f" | dropped_no_ground_truth={len(missing_gt)}" if missing_gt else "")
        + f" | label_scheme={label_scheme} | judge={config.model} -> {out}"
        + f"\nregistry: {registry}"
        + (f" | media search roots: {', '.join(str(r) for r in roots)}" if roots else "")
    )

    rejudge(config, out, selected, records, source_rows, benchmark, run_dir, args.log_level)

    table, payload = comparison_table(out_dir, source_rows, benchmark)
    (out_dir / "comparison.txt").write_text(table, encoding="utf-8")
    (out_dir / "comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n" + table)


if __name__ == "__main__":
    main()
