# mafc-blueprint-learning

This repo implements a multi-agent fact-checking system for multimodal claims (text, images, video). Claims are verified through a pipeline of delegated agents — web search, media analysis, synthesis — orchestrated by a blueprint: a declarative specification that defines the verification strategy for a given claim type. Four blueprints are included covering generic claims, dated events, quote attributions, and media-centric claims.

## Usage

### Running a benchmark

Benchmarks are configured via a YAML file (see `config/experiments/` for examples) and run with:

```bash
python -m scripts.run_benchmark --config config/experiments/baselines/veritas_baseline.yaml
```

Results and per-claim traces are written to `out/<run>/`.

### Geolocator server

Media geolocation uses a separate model server to avoid CUDA/fork issues when running claims in parallel. Start it before running a benchmark that requires geolocation:

```bash
python -m scripts.geolocator_server --port 5555 --workers 5
```

By default this serves the `llm` backend on `gemini_3_flash`: the image goes to a multimodal LLM, which returns its top three countries or abstains when the image carries no location cues. Pass `--model` for a different model (any shorthand from `config/available_models.csv`) or `--llm-top-k` for a longer shortlist.

The original CLIP classifier is still available. It scores the image against the fixed country list in `config/default_countries_list.txt` and always names a country, never abstaining:

```bash
python -m scripts.geolocator_server --backend clip --port 5555 --workers 5
```

## Trace Viewer

The repo includes a web-based viewer for fact-check execution traces. It renders the full pipeline as an interactive graph: claim, blueprint selection, iterations, delegated tasks, web searches, evidence retrieval, synthesis, and verdict. A separate view covers the blueprints themselves.

### Hosted version

Sample traces can be explored without any local setup at **https://cptk.github.io/mafc-blueprint-learning/**. Media attachments (images/video) are not available in the hosted version.

### Local setup

1. Generate a trace:
   ```bash
   python -m scripts.run_first_veritas_sample --trace-dir traces
   ```
2. Serve the viewer:
   ```bash
   python -m scripts.serve_trace_viewer
   ```
3. Open [http://127.0.0.1:8000](http://127.0.0.1:8000) — sample traces load automatically, or upload any JSON file from `traces/`.

### Viewing traces from a benchmark run

Traces reference media by registry ID (`<video:212>`, `<image:57>`). These IDs are row IDs in an
`item_registry.db` and are **only meaningful within the registry that was active when the trace was
written**. Every benchmark run creates its own registry at `<run_dir>/temp/item_registry.db`, so the
same ID means a different file in every run.

The viewer defaults to `temp/item_registry.db` in the repo root. When viewing a trace from
`out/<run>/traces/`, you must point it at that run's registry instead:

```bash
python -m scripts.serve_trace_viewer \
    --registry out/<run>/temp/item_registry.db
```

Without `--registry`, media IDs resolve against the wrong database and the viewer silently displays
**unrelated images and videos** — the lookup succeeds, so there is no error to notice. Always pass
the registry belonging to the run whose trace you are viewing.
