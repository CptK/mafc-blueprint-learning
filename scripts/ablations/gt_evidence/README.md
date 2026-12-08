# Ground-truth evidence ablation

**Question:** if retrieval were perfect, how well would the judge do?

Skips the whole investigation pipeline — no blueprint, no planner, no web search,
no media agent — and hands the judge the evidence a human fact-checker actually
found, recovered from the fact-check article that adjudicated the claim.

Whatever the judge cannot get right here, no amount of retrieval work can fix.
The gap between this number and a pipeline run is the part of the deficit that
retrieval is responsible for; the residual is the judge's.

## Data flow

```
claims.json  (needs article_content — the *_with_fact_checks dirs have it)
    |
    |  extract_gt_evidence.py      LLM recovers source-attributed findings,
    v                              isolating the fact-checker's own rating
gt_evidence.json
    |
    |  judge_gt_evidence.py        JudgeAgent only, evidence from the file
    v                              instead of from retrieval
out/gt_evidence-<split>-<mode>-<ts>/
    results.jsonl, summary.json, metrics_report.txt, confusion matrices

gt_evidence.json + a pipeline run's traces/
    |
    |  compare_evidence.py          post-mortem: what did retrieval miss?
    v
<run-dir>/evidence_comparison.json + evidence_comparison_report.txt
    |
    |  score_accessibility.py       which misses was retrieval even allowed to make?
    v
<data-dir>/gt_evidence_accessibility.json
<run-dir>/evidence_accessibility_report.txt
    |
    |  select_clean_claims.py       which claims did retrieval actually serve?
    v
<run-dir>/clean_retrieval_ids.json  (+ _health.json, _report.txt)
```

Output is written in the same shape as a normal benchmark run, so it is directly
comparable to anything in `out/` and readable by the existing metrics tooling.

## Modes

A ladder, not a single number. The article states its own verdict, so a run that
includes it measures verdict transcription rather than evidence quality.

| Mode | Judge receives | Measures |
|---|---|---|
| `evidence_only` *(default)* | source-attributed findings, rating withheld | **the honest ceiling** — judge must still map evidence onto the 7-point scale |
| `with_verdict` | the same findings, plus the fact-checker's stated conclusion | upper bound when handed the answer |
| `raw_article` | the whole article as one source (no step 1 needed) | whether extraction loses anything vs. the raw text |

Two fields stay out of the judge's prompt in every mode: `relevance`
(`refutes_claim` on a decisive finding is a verdict in disguise) and `aspect`
(retrieval would never supply it). Both remain in `gt_evidence.json` for
analysis. `tests/eval/veritas/test_gt_evidence.py` pins this.

Library code lives in `mafc/eval/veritas/gt_evidence/`.

## Running it

```bash
# 1. extract (resumable, cached per claim id; ~$3.5/1000 claims with gemini_3_flash)
PYTHONPATH=. python scripts/ablations/gt_evidence/extract_gt_evidence.py \
    --data-dir data/veritas_2026_q1_with_fact_checks

# 2. judge — one run per mode
PYTHONPATH=. python scripts/ablations/gt_evidence/judge_gt_evidence.py \
    --data-dir data/veritas_2026_q1_with_fact_checks --split 2026_q1 \
    --mode evidence_only --n-samples 3 --workers 8
```

`--n-samples 3` matches the pipeline runs this is compared against; anything else
changes the aggregation and makes the MSE non-comparable. Both steps resume
automatically — re-running skips completed work. `--first-n N` for a smoke test.

## Choice of extraction model

`gemini_3_flash`, measured — not assumed. Head-to-head on a 150-claim stratified
sample of 2026 Q1, same judge (`gemini_3_flash`, `n_samples 3`), paired:

| Extractor | Findings/claim | Accuracy | MSE | Verdict leakage | URL-sourced | Cost /1000 |
|---|---|---|---|---|---|---|
| `gemini_3_flash` | 6.1 | **63.3%** | **0.0209** | 0.3% | 29% | **$3.51** |
| `claude_5_sonnet` | 10.0 | 58.4% | 0.0258 | 1.2% | 1% | $40.20 |

McNemar p=0.28, Wilcoxon on paired squared error p=0.08 — Sonnet is not better,
and trends worse at 11.5× the cost. Its extra findings are largely redundant, it
leaks 4× more verdict language, and it attributes findings to outlet names rather
than the URLs the article cites, which is *less* faithful to what retrieval would
produce. `gemini_3.1_pro` and `gemini_3.5_flash` were also checked on a smaller
sample and showed no advantage.

Re-run this comparison if the prompt changes materially — the conclusion is about
this task shape, not about the models in general.

## Reading the output

`metrics_report.txt` carries the headline. Its regression block reports MSE and
MAE together with the **direction-flip decomposition**, which every VeriTaS run
now writes by default:

```
=== Regression Metrics ===
  MSE: 0.0448   MAE: 0.1298   (n=998)
  Direction flips: 9 / 998 (0.9%)   [neutral band ±0.167] — 8 reversed, 1 hedged into the band
  Share of squared error from flips: 46.0%
  MSE excl. flips: 0.0244   MAE excl. flips: 0.1176   (n=989)
  MSE on flips only: 2.2839
```

A **flip** is a claim whose prediction does not carry the ground truth's
direction. Each side is scored intact / unknown / compromised against the
benchmark's own neutral bracket (±1/6 for 7-class runs, ±1/3 for 3-class), and any
disagreement counts — an abstention onto `unknown` misses the direction as surely
as a reversal does, and `flips_opposite` isolates the true reversals when only
those matter. Flips carry a squared error near 4 and dominate MSE, so the two
lines answer different questions: the flip rate is whether the system got the
direction right, and `MSE excl. flips` is how well calibrated it is on the claims
whose direction it already had. The same fields live in
`summary.json["metrics"]` (`flips`, `flip_rate`, `flips_opposite`,
`flips_neutral`, `flip_se_share`, `mse_excl_flips`, `mae_excl_flips`,
`n_excl_flips`, `mse_flips_only`), and in `coarsened_3class` for 7-class runs.

For a run finished before these fields existed, recompute from `results.jsonl`
without re-judging anything:

```bash
python scripts/report_metrics.py out/<run-dir>          # print
python scripts/report_metrics.py out/<run-dir> --write  # also rewrite summary.json + metrics_report.txt
```

Two more things to check before trusting the headline:

- **`skipped_no_evidence`** in `summary.json`. Claims whose extraction produced
  nothing are skipped rather than judged on an empty evidence set — which would
  otherwise shrink the eval set silently and flatter the result. Ids land in
  `skipped_ids.json`. Re-run step 1 to retry them.
- **Findings by aspect**, printed by step 1. VeriTaS integrity combines textual
  veracity, media authenticity, and media contextualization; an evidence set that
  systematically misses one caps the ceiling for reasons that have nothing to do
  with the judge.

## Post-mortem: what did retrieval miss?

Once the ceiling is established, `compare_evidence.py` scores a pipeline run's
evidence against the gold findings, in both directions:

```bash
python -m scripts.ablations.gt_evidence.compare_evidence \
    --data-dir data/veritas_2026_q1_with_fact_checks \
    --run-dir out/<pipeline-run> --workers 16
```

| Metric | Meaning |
|---|---|
| **recall** | gold findings present in the pipeline's evidence — broken out by aspect |
| **noise** | pipeline items matching no gold finding |
| **contradiction** | pipeline items asserting something the gold findings refute |
| **url overlap** | gold-cited URLs the pipeline also retrieved (no model involved) |

Pipeline evidence is recovered from the judge prompt recorded in each trace, not
from a structured field — that text is by definition what the judge actually saw,
so nothing filtered upstream can sneak into the comparison. Media tokens are
stripped: RIS summaries embed `<image:N>` refs into the *originating run's* ezmm
registry, which this process never loads.

Recall is micro-averaged over findings rather than claims, since claims carry
between 1 and ~20 gold findings and per-claim averaging would weight them equally.

The report's last block crosses recall against the pipeline's own per-claim
squared error. A downward MSE trend from the lowest-recall quartile to the highest
means the misses are what cost accuracy; a flat one means recall is not the
binding constraint, and the answer lies in how evidence is used rather than in
what was found.

## Correcting recall for the cutoff

Recall against the full gold set is biased low, and structurally so. The pipeline
may only use sources provably published before the claim date
(`mafc/tools/web_search/serper.py:189`). A human fact-checker may cite anything,
including a statement they solicited that morning. Charging retrieval for findings
that no cutoff-respecting run could have reached measures the benchmark's rules
rather than the pipeline.

`score_accessibility.py` labels every gold finding on two independent axes, then
recomputes recall over the subset the cutoff actually permitted:

```bash
python -m scripts.ablations.gt_evidence.score_accessibility \
    --data-dir data/veritas_2026_q1_with_fact_checks \
    --run-dir out/<pipeline-run> --workers 10
```

| Axis | Values | Question |
|---|---|---|
| **origin** | `pre_existing_public`, `post_claim_publication`, `factchecker_generated`, `unknown` | how the fact-checker came by it |
| **reachable** | `reachable`, `unreachable`, `unclear` | was it establishable from public material pre-dating the claim? |

`reachable` models the temporal constraint and nothing else. It does not ask
whether search would have surfaced the page or whether the pipeline owns the right
tool, both of which are retrieval quality and are already what the recall figure
measures. Folding them in would make the corrected number unfalsifiable.

The axes cross in both off-diagonal directions, which is the whole reason two
fields exist rather than one:

- A reverse-image-search record is `factchecker_generated` but usually
  `reachable`. The tool run is not the evidence; the original photo it locates has
  been public for years.
- An article published the day after the claim, cited for a long-settled fact, is
  `post_claim_publication` but `reachable`. Fact-checkers cite the most convenient
  recent write-up of old facts, so source date alone over-counts blocking badly.

Labels live in the **data** dir rather than a run dir, since they are a property of
the dataset. Every run scored against that data reuses them. They join to gold
findings by position, so a claim whose finding count changed under re-extraction is
relabeled rather than silently mis-joined.

Read the report's last block first:

```
CORRECTED RECALL
  subset                       found      of    recall
  all gold findings             2604    6321     41.2%
  reachable                     2541    5077     50.0%  <- the fair number
  unreachable                     12    1102      1.1%  <- matcher control
```

Report the reachable-only figure as retrieval recall with the raw figure beside it.
The gap is the share of the deficit that was never retrieval's to close.

### The unreachable row is a matcher control

It is not only a check on the labels. Those findings were not on the public web
before the cutoff, so the pipeline almost never has them. A "found" verdict there
is therefore usually `compare_evidence.py` crediting a topically adjacent item, and
the rate is a **lower bound on the matcher's false-positive rate**. Subtract that
optimism from every recall number in the report.

A high rate has two possible causes and they look identical in aggregate, so hand
check a sample of the overlap before deciding which you have. On 2026 Q1 that
sample was decisive. Reading seven cases: six were matcher false positives, one a
labelling error. Representative:

| gold finding | credited pipeline item |
|---|---|
| 2,058 children returned as of Mar 25 | Zelenskyy says 2,000 returned |
| police cited 25 refused orders to move | an article on the arrest, no such detail |
| NTRA: no price rise decided | a 2024 piece on NTRA *approving* rises |

The last one is credited despite contradicting the gold finding, which is the shape
to watch for. `compare_evidence.py` is told to be strict and literal, and on this
evidence it is not strict enough.

### Cutoff semantics, learned the hard way

The cutoff is the **fact-check's publication date**, not the date the claim first
circulated. In 2026 Q1 it sits a median of 3 days after the latest source the
pipeline could still use, and 65% of claims have usable sources within 7 days of it.
Coverage of the event, the claim's own viral spread, and rival outlets' earlier
debunks are therefore usually all available.

Schema v1 described this to the model as "the claim date." It read that as when the
claim appeared and labelled all three categories `unreachable`. That alone put 9.6%
of findings out of bounds; the corrected prompt gives 5.2%. If you change this
prompt, `test_accessibility.py` pins the corrected framing.

One caution on generalizing. Recycled-media claims are almost entirely reachable,
since the original footage predates the claim by construction. Claims turning on a
fresh official denial are not. A small sample skewed toward either type will
mislead, so read the per-aspect breakdown before quoting a headline share.

## Isolating the claims retrieval actually served

Retrieval failure dominates the error, so an A/B over the full split mostly
measures which arm fetched more pages. `select_clean_claims.py` selects the claims
where the retrieval channel was close to clean and writes their ids, so a strategy
comparison can be scored where the strategy is what varies:

```bash
python -m scripts.ablations.gt_evidence.select_clean_claims \
    --data-dir data/veritas_2026_q1_with_fact_checks \
    --run-dir out/<arm-a> --run-dir out/<arm-b> \
    --score-run out/<arm-c> --baseline out/<arm-b> \
    --max-failed-share 1.0 --min-recall-reachable 0.4
```

`--run-dir` runs need an `evidence_comparison.json` and are what the subset is
selected on; `--score-run` runs are only scored on it, which is how an arm without
a comparison joins in — and the honest way to enter a new arm, since the subset
was not chosen using its retrieval outcomes.

No model, no cost: it joins `evidence_comparison.json` to
`gt_evidence_accessibility.json`, so both steps above must have run first. Three
signals, one per failure mode, plus one guard:

| Criterion | Keeps out |
|---|---|
| `--max-failed-share` | claims whose evidence was largely unfetchable pages — retrieval failing loudly |
| `--min-recall-reachable` | claims that missed most of the *reachable* gold — retrieval failing quietly, and the signal that tracks error |
| `--max-unreachable-share` | claims whose gold was mostly out of bounds under the cutoff — unwinnable for reasons unrelated to the arm |
| `--min-pipeline-items` | claims with almost no evidence, where "no failures" only means "no retrieval" |

Pass `--run-dir` once per arm. A claim is kept only if retrieval was clean in
**all** of them, which keeps the subset symmetric between the arms rather than
tuned to one arm's luck. That matters: across the two runs here, per-claim
reachable recall correlates 0.64 and the clean sets overlap at Jaccard 0.36, so
retrieval health is partly a claim property and partly a run property.

Outputs land in the first run dir: `clean_retrieval_ids.json` (paste into
`benchmark.sample_ids`), `clean_retrieval_health.json` (the per-claim numbers and
thresholds behind it), `clean_retrieval_report.txt`.

Finished runs can be re-scored on the subset without re-running anything:

```bash
python scripts/report_metrics.py out/<arm-a> out/<arm-b> \
    --ids out/<run>/clean_retrieval_ids.json
```

The report's own headline is the **paired ΔMSE** block: each arm against the
baseline, on the subset, on the subset minus any claim either arm flipped, and on
the excluded half. Read the first two together. MSE is mostly a count of direction
flips — a flip costs a squared error near 4, a well-directed claim rarely more than
0.2 — so an effect that appears on the subset but not on `subset x-flips` is an
effect on how often the system points the wrong way, not on how it reasons about
evidence it already had. An arm that only wins on the excluded half is winning at
coping with broken retrieval, which is a real result but not the one a strategy
ablation usually claims.

Two things the report will not let you forget. The subset is chosen using these
runs' own retrieval outcomes, so its absolute numbers are optimistic and are not a
headline — what it supports is the between-arm comparison on a shared claim set.
And cleanliness costs power, sharply so for MSE: the flips a clean subset removes
are most of MSE's variance, so a tighter subset can resolve a *smaller* effect than
the full split only if the effect is concentrated there. The sensitivity grid prints
both numbers per cell — the subset size and the smallest ΔMSE that many claims can
distinguish — so the threshold can be chosen against the effect size being looked
for rather than by taste. On 2026 Q1 the full pool resolves about ±0.04, and no
subset of it resolves better; the useful settings are the loosest thresholds whose
retrieval-health block still separates subset from excluded.

## Searching the filter space

`select_clean_claims.py` applies one filter you chose. `sweep_clean_filters.py`
searches thousands of them for the subset where an arm wins, and prices the search
that found it:

```bash
python -m scripts.ablations.gt_evidence.sweep_clean_filters \
    --data-dir data/veritas_2026_q1_with_fact_checks \
    --run-dir out/<selection-run-a> --run-dir out/<selection-run-b> \
    --arm out/<arm> --baseline out/<baseline>
```

The grid crosses failed-page share, failed-page **count** (`max_failed_items`, also
available in `select_clean_claims.py`), reachable recall, unreachable share, and
minimum evidence items, then deduplicates by the claim set each config selects,
leaving around 1300 distinct subsets of at least 100 claims on 2026 Q1.

With that many cells something always wins, so the report never shows the winner
alone. Three readings, in increasing order of how much they should be trusted:

| Output | Question | Guard |
|---|---|---|
| best cell + nominal p | where does the arm look best? | none, this is the searched number |
| `p_selective` | does the winner beat a null searched the same way? | paired sign-flip permutation over the whole grid |
| holdout block | what is the winner worth on claims that did not choose it? | best filter picked on a random half, scored on the other, 200 times |

The holdout block is the one to read. On 2026 Q1 it puts the **selection effect at
about -0.10 MSE**: the best cell of a grid this size looks that much better than it
is, whether or not any real effect exists. It also reports whether the filtered
validation ΔMSE beats the unfiltered whole-pool ΔMSE, which is the only question
that decides whether a filter earns its place.

A filter found by sweeping is a hypothesis. State it in advance and test it on
claims the sweep never saw before it appears in a results table.

## What this is not

`ConsultFactCheckArticle` is not a real investigative action — no pipeline can
perform it at inference time, since it consults the answer key. Any run produced
here is a **ceiling measurement, not pipeline performance**, and must never be
reported alongside pipeline numbers without that label.
