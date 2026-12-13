# NeMo Curator

[NeMo Curator](https://github.com/NVIDIA-NeMo/Curator) 1.4.0's own Common Crawl text pipeline,
run once per HTML extractor on the 30,000-page sample:

- `htmlsift`: `HtmlSiftExtractor`, a drop-in `HTMLExtractorAlgorithm` (htmlsift 0.4.0 `mini`);
- `trafilatura`, `resiliparse`, `justext`: Curator's built-in extractors, by name.

`pipeline.py` passes `html_extraction=HtmlSiftExtractor()` where the built-ins pass their name.
Everything else is Curator's code and configs as shipped. The pipeline ends in two pools of final
docs per method, `english` and `non_english`; quality scoring is not part of it and lives in
[`../evaluators/`](../evaluators/), which reads the pools.

## Steps

| Step | Command | Curator code used unchanged | Output (`WORK/curator/<method>/`) |
|---|---|---|---|
| 1. Extract | `filter` (CPU) | `CommonCrawlDownloadExtractStage` (its iterate + extract stage), `JsonlWriter` | `extracted/` |
| 2. Language split | `filter` | `Filter` on the extractor's `language` field (`ENGLISH` vs the rest), then on blank text | `english/`, `non_english/` |
| 3. Heuristic filters | `filter` | `config/text/heuristic_filter_{english,non_english}_pipeline.yaml` | `{lang}_heuristic/` |
| 4. Exact dedup | `dedup` (GPU) | `config/text/exact_deduplication_pipeline.yaml`, `TextDuplicatesRemovalWorkflow` | `{lang}_exact/kept/` |
| 5. Fuzzy dedup | `dedup` (GPU) | `config/text/fuzzy_deduplication_pipeline.yaml`, `TextDuplicatesRemovalWorkflow` | `{lang}_fuzzy/kept/` (the pools) |

The YAMLs are loaded from the installed package and built with Curator's own
`create_pipeline_from_yaml`; only `input_path`, `output_path` and the fuzzy `cache_path` are set.
Dedup runs per method and language, exact first, fuzzy on its output.

The pools are `english_fuzzy/kept/` (`english`) and `non_english_fuzzy/kept/` (`non_english`).
Language is the extractor's own (pycld2), as Curator's pipeline sets it.

## What differs from a stock Curator run

- The extractor: `HtmlSiftExtractor` for the `htmlsift` method. Like Curator's
  `TrafilaturaExtractor`, it keeps paragraphs with a stopword density ≥ 0.32 (not for
  non-spaced languages), so all methods get the same paragraph filter.
- Input: the sample's local WARC shards are fed straight to the iterate + extract stage of
  `CommonCrawlDownloadExtractStage`, one task per shard. The URL generation and download
  stages are skipped; the snapshot arguments are unused.
- Paths: local input and output folders.
- Blank docs: docs whose text is only whitespace are dropped at the language split. In 1.4.0 the
  non-English YAML's first filter, `SymbolsToWordsFilter`, raises `ZeroDivisionError` on them
  (resiliparse can return text such as `"\xa0\n\n\xa0"`). Every heuristic YAML would drop them anyway.
- Executor: every pipeline runs on Curator's `RayDataExecutor` (`backend: ray_data` in its YAML
  runner). The default, Xenna in streaming mode, needs one CPU per stage (about 30 for the
  heuristic YAMLs), more than a Colab runtime has; Xenna's batch mode works but is about 8×
  slower here. The executor changes scheduling, not results.
- Fuzzy dedup with no candidate pairs: Curator's fuzzy workflow then writes no duplicate ids, and
  `pipeline.py` copies the exact-dedup output to `{lang}_fuzzy/kept/` unchanged.

## Run

Colab (GPU runtime): open [`nemo_curator.ipynb`](nemo_curator.ipynb) and run all.

Locally (Linux, [uv](https://docs.astral.sh/uv/), from the repo root):

```bash
uv run loader/loader.py sample --out WORK
uv run nemo-curator/pipeline.py filter WORK
uv run nemo-curator/pipeline.py dedup WORK
uv run nemo-curator/pipeline.py metrics WORK
uv run report.py WORK/curator/metrics.csv
```

`dedup` needs RAPIDS on a Volta or newer GPU with CUDA 12. The script depends on
`nemo-curator[deduplication-cuda12]`, so every step runs in one environment (RAPIDS layered on
with `uv run --with` resolves its own CUDA 12.1 stack, and fuzzy dedup then fails to load
cuGraph). It pins torch's CUDA 12.6 build, so it runs on CUDA 12 drivers (the default PyPI build
needs a CUDA 13 driver), and transformers 4.57.6 (Curator 1.4.0 is built against transformers 4).
`uv run nemo-curator/pipeline.py metrics WORK` rewrites `metrics.csv` and `pools.json` from
whatever stages exist.

Runtime: `filter` took about 13 minutes for the four methods on the 2-WARC test sample (8 CPU
cores). Extraction dominates, at about 2 to 4 CPU-minutes per WARC per method and one CPU per
WARC, so for 20 WARCs expect about 30 minutes on 8 cores and about 2 hours on a 2-core Colab
runtime. `dedup` takes minutes on a Colab GPU.

## Metrics and pools

`WORK/curator/metrics.csv` has one row per method × stage × WARC (zeros included), stages in
pipeline order: `extracted`; per language `{lang}`, `{lang}_heuristic`, `{lang}_exact`,
`{lang}_fuzzy`. Stages that were not run are left out.

- `docs`: documents in the stage's output. Each doc maps to its WARC through Curator's
  `source_id` field (`shard_XX.warc.gz`).
- `tokens`: GPT-2 tokens (`tiktoken` `gpt2`, `encode_ordinary`) for `extracted` and the
  `english*` stages; XLM-R tokens (`FacebookAI/xlm-roberta-base`, no special tokens) for the
  `non_english*` stages.
- `tokens_capped`: the same, with each doc capped at 8,192 tokens.

`metrics` also writes `WORK/curator/pools.json`, the folder of each pool's final docs per method,
relative to `WORK/curator/`:

```json
{"english": {"htmlsift": "htmlsift/english_fuzzy/kept", "...": "..."},
 "non_english": {"htmlsift": "htmlsift/non_english_fuzzy/kept", "...": "..."}}
```

`report.py` turns `metrics.csv` into per-1,000-page tables with htmlsift's relative difference
against each other method and WARC-bootstrap 95% CIs.

## Results

Same 30,000 pages (`CC-MAIN-2026-43`) through NeMo Curator 1.4.0 (`RayDataExecutor`, Colab L4 / 12 vCPU).
Tokens 8,192-capped (GPT-2 for English, XLM-R for non-English); per 1,000 pages; baseline cells show
`htmlsift`'s relative difference to that baseline (`*` = 95% CI from 5,000 WARC-clustered bootstrap
replicates excludes 0).

**English (`english_fuzzy`, GPT-2 tokens)**

| Metric (per 1,000 pages) | `htmlsift mini` | `trafilatura` | `resiliparse` | `justext` |
|---|---:|---:|---:|---:|
| Kept docs | **190.9** | 182.1 (+4.8%*) | 186.5 (+2.3%*) | 178.3 (+7.0%*) |
| Retained tokens | 145,507 | 124,554 (+16.8%*) | 137,323 (+6.0%*) | **152,356** (-4.5%*) |
| `dclm` tokens | **58,136** | 50,293 (+15.6%*) | 48,304 (+20.4%*) | 54,667 (+6.3%*) |
| `edu3` tokens | **12,505** | 10,864 (+15.1%*) | 12,067 (+3.6%) | 11,560 (+8.2%) |
| `dclm+edu3` tokens | **10,013** | 8,853 (+13.1%*) | 8,475 (+18.2%*) | 8,700 (+15.1%*) |

**Non-English (`non_english_fuzzy`, XLM-R tokens)**

| Metric (per 1,000 pages) | `htmlsift mini` | `trafilatura` | `resiliparse` | `justext` |
|---|---:|---:|---:|---:|
| Kept docs | **228.7** | 221.7 (+3.2%*) | 223.0 (+2.5%*) | 221.7 (+3.1%*) |
| Retained tokens | 181,459 | 160,138 (+13.3%*) | 172,179 (+5.4%*) | **194,917** (-6.9%*) |
| `hq_plus` tokens | **23,754** | 22,221 (+6.9%) | 21,187 (+12.1%*) | 22,617 (+5.0%) |
| `medu3` tokens | **18,063** | 17,418 (+3.7%) | 16,290 (+10.9%*) | 16,977 (+6.4%*) |
| `mdclm` tokens | 7,896 | 5,580 (+41.5%*) | 6,030 (+30.9%*) | **7,935** (-0.5%) |
| `mdclm+medu3` tokens | 1,019 | 1,079 (-5.5%) | 698 (+46.0%*) | **1,086** (-6.2%) |
| `all3` tokens | 734 | **757** (-3.0%) | 469 (+56.6%) | 680 (+7.9%) |

- **Extraction wall time** (Colab L4, 12 vCPU, `RayDataExecutor`, 30,000 pages): `htmlsift` **194.7 s** (**1.55× faster than `trafilatura`**) · `trafilatura` 302.3 s · `justext` 122.1 s (`extractor_max_calls_per_worker=2`) · `resiliparse` 34.0 s.
- **Filter & dedup cleanliness:** `htmlsift` has the highest English heuristic-filter survival (64.3% vs 51.4% `trafilatura`, 55.5% `resiliparse`) and lowest non-English dedup drop (`0.2` docs/1k vs `4.2` `trafilatura`, `5.2` `justext`).
