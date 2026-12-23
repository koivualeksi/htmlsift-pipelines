# datatrove: FineWeb and FineWeb-2 with htmlsift

`pipeline.py` runs datatrove's own FineWeb pipeline,
[`examples/fineweb.py` at v0.10.1](https://github.com/huggingface/datatrove/blob/v0.10.1/examples/fineweb.py),
and, on its non-English rejects, FineWeb-2's
[`fineweb-2-pipeline.py` at `d0defb2`](https://github.com/huggingface/fineweb-2/blob/d0defb24f193bb9a5a11b8b14524a03c4858e1b6/fineweb-2-pipeline.py),
twice on the sample from `loader/`: once with the example's `Trafilatura(favour_precision=True)`
and once with `HtmlSiftExtractor` (htmlsift 0.5.0, `mini` model) in the same slot. It counts docs
and tokens at each stage and writes two pools of final docs per method: `english` (FineWeb after
MinHash dedup) and `non_english` (FineWeb-2's final docs, all languages).

Quality scoring is not part of the pipeline; it lives in [`../evaluators/`](../evaluators/),
which reads the pools.

## Steps

Outputs are under `WORK/datatrove/<method>/`.

| Step | Command | Upstream blocks | Output |
|---|---|---|---|
| FineWeb stage 1 | `filter` | `WarcReader` -> `URLFilter` -> extractor -> `LanguageFilter` -> `GopherRepetitionFilter` -> `GopherQualityFilter` -> `C4QualityFilter` -> `FineWebQualityFilter` -> `JsonlWriter` | `output/<dump>/`, `2_non_english/<lang>/<dump>/`, `removed/` |
| FineWeb MinHash | `dedup` | `MinhashDedupSignature`, `MinhashDedupBuckets`, `MinhashDedupCluster`, then `TokensCounter` -> `MinhashDedupFilter` -> `PIIFormatter` -> `JsonlWriter` | `minhash/<dump>/deduped_output/` (**`english` pool**) |
| FineWeb-2 2. GlotLID | `fw2` | `LanguageFilter(backend="glotlid", label_only=True, keep_top_pairs_threshold=0.01)` | `glotlid/<lang_script>/<dump>/` |
| FineWeb-2 3. language score | `fw2` | `LambdaFilter` (score ≥ the language's `language_score`) | `language/<lang_script>/language_filtering/` |
| FineWeb-2 4. MinHash | `fw2` | the four MinHash stages, per language (`xxhash`, word tokenizer of the language, `save_cluster_size=True`) | `language/<lang_script>/minhash/output/` |
| FineWeb-2 5. quality filters | `fw2` | `GopherRepetitionFilter` -> `FineWebQualityFilter` -> `GopherQualityFilter`, with the language's thresholds and stopwords | `language/<lang_script>/filtering/` |
| FineWeb-2 6. final touches | `fw2` | `FTFYFormatter` -> `PIIFormatter` -> `SymbolLinesFormatter` | `final_touches/<lang_script>/` (**`non_english` pool**) |

FineWeb-2's per-language thresholds and stopwords are its own `configs/<lang_script>.yml`, downloaded
at the pinned commit when `fw2` runs (cached in `WORK/datatrove/fw2_configs/`). `fw2` runs every
language GlotLID finds that has such a config. It skips, and lists in
`WORK/datatrove/<method>/fw2_skipped.json` and on stdout, the languages with no config (FineWeb-2
has none for English, for example) and those whose datatrove word tokenizer can't run because its
package isn't installed (see Dependencies). Skipped docs are counted in the `fw2_skipped` stage.

Each step clears its own earlier outputs and logs before it runs (datatrove skips the tasks its
logging folder marks complete, and `filter` clears the whole method folder, since every later step
reads it). Task counts don't depend on `--workers`, so outputs are the same for any number of workers.

## Differences from upstream

Common to both pipelines:

1. `LocalPipelineExecutor` instead of `SlurmPipelineExecutor`; the Slurm-only arguments
   (`time`, `partition`, `mem_per_cpu_gb`, `cpus_per_task`, `randomize_start_duration`,
   `slurm_logs_folder`, `job_name`) are dropped.
2. Local paths: input `WORK/sample/shard_*.warc.gz` instead of the S3 dump; everything else under
   `WORK/datatrove/<method>/` (the scripts' `MAIN_OUTPUT_PATH`) with the scripts' own folder layout,
   except where listed below. `DUMP_TO_PROCESS = "CC-MAIN-2026-43"`, one dump.
3. Task counts, see each step below.

`examples/fineweb.py`, stage 1 (`filter`):

4. The extractor: `HtmlSiftExtractor` for the `htmlsift` method; the example's own
   `Trafilatura(favour_precision=True)` for the `trafilatura` method (both inside `Timed`, see 6).
5. One task per WARC shard (so datatrove's per-rank stats are per WARC) instead of 8,000.
   `FILTERING_OUTPUT_PATH` is the method folder itself (no `base_processing/` level).
6. Extractor timeout 30 s per page for both extractors instead of datatrove's default 1 s, and
   each extracted doc's extraction time is recorded in `metadata["extract_s"]` (the `Timed`
   wrapper, which also runs one warmup `extract("")` before datatrove's sandbox starts, so the
   first page of each WARC doesn't carry the library import or model load). The 1 s default
   makes results depend on the CPU: on a slow machine more of the largest pages time out, and
   after a timeout datatrove's fresh sandbox process must re-import trafilatura within the same
   1 s, which can make every following page of that WARC time out too. FineWeb's 1 s setting
   is reported from the same run instead, by removing the docs whose `extract_s` is over 1 s
   (`metrics_1s.csv`).
7. `LanguageFilter(languages=["en"])`. The example passes no `languages`; it was written when
   datatrove's default was English, but since datatrove 0.3.0 the default is `None`, which keeps
   every language scoring ≥ 0.65. Setting English restores the example's intent (FineWeb is
   English, and its rejects go to `2_non_english/`).

`examples/fineweb.py`, MinHash (`dedup`):

8. Signatures and the final filter run one task per stage-1 output file (one per WARC) instead of
   1,000; buckets run one task per bucket (14) instead of 50 per bucket (700); clustering one task,
   as upstream. Every block and parameter is otherwise the example's, including `TokensCounter` and
   `PIIFormatter` in the final stage and the per-dump folders `minhash/<dump>/{signatures,buckets,remove_ids,deduped_output}`.
   When no duplicates are found, `MinhashDedupCluster` writes no `remove_ids/` and the filter
   passes every doc.

`fineweb-2-pipeline.py`, steps 2-6 (`fw2`):

9. Step 1 is FineWeb stage 1 above. The FineWeb-2 script's step 1 writes the non-English docs to
   `2_non_english/<dump>/`; `examples/fineweb.py` (and so `filter`) writes them to
   `2_non_english/<language>/<dump>/`, so GlotLID reads all of `2_non_english/`.
10. GlotLID runs one task per WARC instead of 1,000, for the one dump (the script's loop over dumps
    is not needed). Its logs are under `logs/fineweb-2/` (the script's `LOGS_PATH`).
11. Languages: the script lists four (`por_Latn`, `swh_Latn`, `tha_Thai`, `ces_Latn`, "..."); `fw2`
    runs every language GlotLID finds that has a config, and skips the rest (see above).
12. Steps 3-6 run one task per language (MinHash buckets: one per bucket, 14) instead of 1,000
    (700). When a step leaves no docs for a language, its later steps are not run for it.
13. Step 6 writes to `final_touches/<lang_script>/` instead of `language/<lang_script>/final_touches/`,
    so that all languages' final docs are under one folder (the `non_english` pool).

Every other block, argument and exclusion writer is the scripts' own.

## Dependencies

`pipeline.py` pins its dependencies inline. datatrove picks a word tokenizer per language (its
`tokenizer_assignment.csv`); most are spaCy's. The script also installs those for Chinese
(`jieba`), Japanese (`sudachipy`), Korean (`kiwipiepy`), Vietnamese (`pyvi`), Thai (`pythainlp`)
and Indic languages (`indic-nlp-library`). It does not install `stanza` (it needs PyTorch and
per-language model downloads) or the tokenizers for Khmer, Lao, Tibetan and Burmese, so FineWeb-2
skips the languages that use them (for example Galician, Welsh, Maltese, Belarusian, Kazakh).

## Run

On Colab: open [`datatrove.ipynb`](datatrove.ipynb) and run all cells.

Locally (Linux, [uv](https://docs.astral.sh/uv/)), from the repo root:

```bash
uv run loader/loader.py sample --out WORK
uv run datatrove/pipeline.py filter WORK [--methods htmlsift trafilatura] [--workers N]
uv run datatrove/pipeline.py dedup WORK
uv run datatrove/pipeline.py fw2 WORK
uv run datatrove/pipeline.py metrics WORK
uv run report.py WORK/datatrove/metrics.csv
uv run report.py WORK/datatrove/metrics_1s.csv
```

Every command takes `--methods` and `--workers`.

## Runtime

Colab T4 High-RAM (8 vCPUs), 20 WARCs: `filter` 18 min (htmlsift 7 min, trafilatura 11 min).
The extraction step averaged 33.95 ms per page for htmlsift (`0.5.0`) and 54.16 ms for trafilatura (1.60× faster, 6 workers on Ryzen 5 3600); no page hit
the 30 s timeout. `filter` runs one task per WARC, so it uses up to 20 cores; per core, extraction
is the bulk of the time. `fw2` downloads the GlotLID model (1.7 GB, loaded by each GlotLID
worker, so mind the RAM with many workers) and then runs the languages one after another, a few
seconds each plus their docs. On the 2-WARC test sample (8 cores), `dedup` took under a minute and
`fw2` 8 minutes for the two methods (about 100 languages each).

With the 30 s timeout, pages should practically never time out; the extractor's `timeout` stat in
`WORK/datatrove/<method>/logs/base_processing/*/stats.json` shows how many did. How many pages
would have hit FineWeb's 1 s timeout on the machine used is the `over_1s` stage.

## Metrics and pools

`metrics` writes, one row per method × stage × WARC (`method,stage,warc,docs,tokens,tokens_capped`):

- `WORK/datatrove/metrics.csv`: as run (30 s timeout);
- `WORK/datatrove/metrics_1s.csv`: the same without the docs whose extraction took over 1 s,
  i.e. FineWeb's 1 s timeout on this machine (`extract_s` is kept through every later step).

Docs and tokens are counted from the files the pipeline wrote. Tokens are GPT-2 tokens (`tiktoken`
`gpt2`) for the English stages and `extracted`, XLM-R tokens (`FacebookAI/xlm-roberta-base`, no
special tokens) for the non-English stages; `tokens_capped` caps each doc at 8,192.

| stage | docs after | tokens |
|---|---|---|
| `extracted` | URL filter and extraction (non-empty text) | GPT-2 |
| `over_1s` | `extracted` docs whose extraction took over 1 s (`metrics.csv` only) | GPT-2 |
| `english` | `LanguageFilter` (English, score ≥ 0.65) | GPT-2 |
| `kept` | the Gopher, C4 and FineWeb quality filters: FineWeb's stage-1 output | GPT-2 |
| `deduped` | FineWeb's MinHash dedup and PII formatting: the `english` pool | GPT-2 |
| `glotlid` | GlotLID, which labels every non-English doc (FineWeb-2's input) | XLM-R |
| `fw2_skipped` | `glotlid` docs in languages FineWeb-2 skips (no config or no tokenizer) | XLM-R |
| `fw2_lang` | the per-language language-score threshold | XLM-R |
| `fw2_minhash` | per-language MinHash dedup | XLM-R |
| `fw2_quality` | the per-language Gopher and FineWeb quality filters | XLM-R |
| `fw2_final` | FTFY, PII and symbol-line formatting: the `non_english` pool | XLM-R |

`metrics` also writes `WORK/datatrove/pools.json`, the folder of each pool's final docs per method,
relative to `WORK/datatrove/`:

```json
{"english": {"htmlsift": "htmlsift/minhash/CC-MAIN-2026-43/deduped_output", "trafilatura": "..."},
 "non_english": {"htmlsift": "htmlsift/final_touches", "trafilatura": "trafilatura/final_touches"}}
```

`report.py` turns a metrics CSV into per-1,000-page tables with htmlsift's relative difference
and 95% CIs from a bootstrap over WARCs.

## Results

20 WARCs (`CC-MAIN-2026-43`), 30,000 pages (`1,500`/WARC), 6 workers on Ryzen 5 3600 (`datatrove 0.10.1`,
`trafilatura 1.11.0`, `lxml 6.2.1`, `htmlsift 0.5.0 mini`). Per 1,000 pages; 95% CIs from 5,000
WARC-clustered bootstrap replicates.

**English — FineWeb** (GPT-2 tokens)

| Stage | `htmlsift mini` docs | `trafilatura` docs | Δ Docs | Δ Tokens | Δ Tokens (8k capped) |
|---|---:|---:|---|---|---|
| `extracted` *(all langs)* | 890.8 | 969.4 | -8.1% [-8.6%, -7.6%] | -5.0% [-10.2%, -0.1%] | **+0.9%** [+0.1%, +1.8%] |
| `english` | 310.6 | 357.4 | -13.1% [-14.3%, -12.0%] | **+15.2%** [+7.7%, +25.1%] | **+9.8%** [+7.5%, +12.2%] |
| `kept` | 142.5 | 146.0 | -2.4% [-4.4%, -0.5%] | **+27.0%** [+16.2%, +40.8%] | **+16.4%** [+12.6%, +20.3%] |
| `deduped` *(pool)* | 141.7 | 143.1 | -1.0% [-3.1%, +1.1%] | **+26.8%** [+16.0%, +40.5%] | **+16.0%** [+12.3%, +19.9%] |
| `deduped` *(1s timeout)* | 141.6 | 143.0 | -1.0% [-3.0%, +1.1%] | **+21.3%** [+14.6%, +29.5%] | **+16.2%** [+12.4%, +20.1%] |
| **`dclm`** | 39.1 | 40.0 | -2.3% [-5.5%, +1.0%] | **+18.5%** [+7.7%, +34.5%] | **+10.0%** [+5.4%, +15.2%] |
| **`edu3`** | 8.7 | 9.1 | -4.0% [-11.6%, +4.5%] | +29.4% [-6.2%, +96.4%] | +3.1% [-6.7%, +13.6%] |
| **`dclm+edu3`** | 5.9 | 6.0 | -2.2% [-11.7%, +7.9%] | +36.4% [-8.3%, +123.7%] | +2.0% [-8.6%, +13.0%] |

**Multilingual — FineWeb-2** (XLM-R tokens)

| Stage | `htmlsift mini` docs | `trafilatura` docs | Δ Docs | Δ Tokens | Δ Tokens (8k capped) |
|---|---:|---:|---|---|---|
| `glotlid` | 580.2 | 612.0 | -5.2% [-5.8%, -4.6%] | -9.1% [-16.1%, -2.5%] | -2.3% [-3.4%, -1.3%] |
| `fw2_skipped` | 45.0 | 55.5 | -19.0% [-23.6%, -14.1%] | -20.4% [-45.2%, +11.4%] | -21.7% [-33.0%, -10.6%] |
| `fw2_lang` | 476.9 | 507.7 | -6.1% [-6.7%, -5.4%] | -3.2% [-7.8%, +1.1%] | +0.6% [-0.7%, +1.9%] |
| `fw2_minhash` | 476.3 | 501.5 | -5.0% [-5.6%, -4.4%] | -2.8% [-7.4%, +1.7%] | +1.2% [-0.1%, +2.5%] |
| `fw2_quality` | 228.1 | 230.9 | -1.2% [-2.5%, +0.2%] | **+16.0%** [+14.0%, +18.2%] | **+15.0%** [+13.4%, +16.7%] |
| `fw2_final` *(pool)* | 228.1 | 230.9 | -1.2% [-2.5%, +0.2%] | **+16.0%** [+14.0%, +18.2%] | **+15.0%** [+13.4%, +16.7%] |
| `fw2_final` *(1s timeout)* | 227.8 | 230.8 | -1.3% [-2.6%, +0.0%] | **+15.9%** [+14.0%, +18.1%] | **+14.9%** [+13.4%, +16.6%] |
| **`hq_plus`** | 20.3 | 22.8 | -10.7% [-15.1%, -6.3%] | +12.8% [-1.9%, +30.6%] | +4.9% [-4.4%, +15.6%] |
| **`medu3`** | 14.5 | 15.0 | -3.5% [-7.6%, +0.2%] | +1.5% [-2.4%, +5.5%] | +1.5% [-2.4%, +5.5%] |
| **`mdclm`** | 3.0 | 2.8 | **+9.6%** [+1.1%, +20.3%] | **+70.1%** [+33.0%, +133.5%] | **+52.8%** [+26.3%, +90.3%] |
| **`mdclm+medu3`** | 1.1 | 1.2 | -8.6% [-25.0%, +6.7%] | -6.4% [-26.4%, +6.6%] | -6.4% [-26.4%, +6.6%] |
| **`all3`** | 0.9 | 1.0 | -12.9% [-32.0%, +5.3%] | -4.8% [-37.9%, +41.7%] | -4.8% [-37.9%, +41.7%] |

- **Speed (6 workers, Ryzen 5 3600):** `htmlsift` **33.95 ms/doc** vs `trafilatura` **54.16 ms/doc** (**1.60× faster**).
- **Notes:** Uncapped `edu3` (+29.4%) is skewed by a few docs > 8,192 tokens (lead with 8k-capped +3.1%); `hq_plus` favours short fragments; `mdclm+medu3` and `all3` are sparse on 30k pages.
