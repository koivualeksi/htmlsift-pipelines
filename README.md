# htmlsift-pipelines

[htmlsift](https://pypi.org/project/htmlsift/) as a drop-in HTML extractor inside two
existing web-data pipelines, run on a fixed 30,000-page Common Crawl sample:

- [datatrove](https://github.com/huggingface/datatrove)'s FineWeb pipeline (`examples/fineweb.py`,
  stage 1 and MinHash dedup) and, on its non-English docs, FineWeb-2's pipeline,
  `HtmlSiftExtractor` in place of `Trafilatura`;
- [NeMo Curator](https://github.com/NVIDIA-NeMo/Curator)'s Common Crawl pipeline,
  `HtmlSiftExtractor` next to its built-in extractors.

Each pipeline uses the framework's own stages and configs as shipped. The only custom code
is the `HtmlSiftExtractor` adapter and the output counting. Each pipeline ends in two pools of
final docs per extractor, `english` and `non_english`, which the shared evaluators score with
external quality classifiers.

## Layout

```
loader/          rebuilds the sample (loader.py, records.tsv, warcs.tsv)
datatrove/       datatrove FineWeb + FineWeb-2 pipeline + Colab notebook
nemo-curator/    NeMo Curator Common Crawl pipeline + Colab notebook
evaluators/      quality classifiers for the pools (english.py, multilingual.py)
report.py        any metrics.csv -> tables with bootstrap CIs
```

## Pools

| pool | datatrove | NeMo Curator |
|---|---|---|
| `english` | FineWeb stage 1 output after FineWeb's MinHash dedup | `english` after heuristic filters, exact and fuzzy dedup |
| `non_english` | FineWeb-2 steps 2-6 (GlotLID, per-language filters and dedup) on FineWeb's non-English docs | `non_english` after heuristic filters, exact and fuzzy dedup |

Each pipeline lists its pools in `WORK/<framework>/pools.json`. The evaluators score `english` with
DCLM and FineWeb-Edu (GPT-2 tokens) and `non_english` with FineWeb2-HQ-Plus and FineWeb2-HQ-PlusPlus
(XLM-R tokens); see [`evaluators/`](evaluators/). The pools are defined differently in each
framework, so compare htmlsift's deltas within a framework only.

## Reproduce

On Colab (GPU runtime), one notebook per framework; it runs the pipeline, the evaluators and
`report.py`, and optionally saves the results to Google Drive:

| Framework | Notebook |
|---|---|
| datatrove | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/koivualeksi/htmlsift-pipelines/blob/main/datatrove/datatrove.ipynb) |
| NeMo Curator | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/koivualeksi/htmlsift-pipelines/blob/main/nemo-curator/nemo_curator.ipynb) |

Locally (Linux, [uv](https://docs.astral.sh/uv/)); add `--warcs 2` to the loader for a quick run:

```bash
uv run loader/loader.py sample --out WORK

uv run datatrove/pipeline.py filter WORK
uv run datatrove/pipeline.py dedup WORK
uv run datatrove/pipeline.py fw2 WORK
uv run datatrove/pipeline.py metrics WORK
uv run evaluators/english.py WORK/datatrove           # GPU for full pools
uv run evaluators/multilingual.py WORK/datatrove
uv run report.py WORK/datatrove/metrics.csv
uv run report.py WORK/datatrove/metrics_1s.csv        # without docs over FineWeb's 1 s timeout
uv run report.py WORK/datatrove/eval/english/metrics.csv
uv run report.py WORK/datatrove/eval/non_english/metrics.csv

uv run nemo-curator/pipeline.py filter WORK
uv run nemo-curator/pipeline.py dedup WORK            # GPU
uv run nemo-curator/pipeline.py metrics WORK
uv run evaluators/english.py WORK/curator
uv run evaluators/multilingual.py WORK/curator
uv run report.py WORK/curator/metrics.csv
uv run report.py WORK/curator/eval/english/metrics.csv
uv run report.py WORK/curator/eval/non_english/metrics.csv
```

See each folder's README for options and runtimes.

## Results

Per 1,000 pages, with htmlsift's relative difference and a 95% CI from bootstrap
resampling over WARCs.

### datatrove

30,000 pages (`CC-MAIN-2026-43`), `htmlsift 0.4.0 mini` (`dedup=True, drop_title=True`) vs
`Trafilatura(favour_precision=True)` (`datatrove 0.10.1`, `trafilatura 1.11.0`, `lxml 6.2.1`, Colab T4 High-RAM).
Extraction averaged **65.8 ms/doc** for `htmlsift` vs **128.0 ms/doc** for `trafilatura` (**1.95× faster**).
See [`datatrove/README.md`](datatrove/README.md#results) for full stage-by-stage tables.

**English — FineWeb** (GPT-2 tokens)

| Pool / scorer | `htmlsift mini` docs | `trafilatura` docs | Δ Docs | Δ Tokens | Δ Tokens (8k capped) |
|---|---:|---:|---|---|---|
| `deduped` *(English pool)* | 139.6 | 143.1 | -2.4% [-4.3%, -0.5%] | **+32.1%** [+22.0%, +44.1%] | **+20.3%** [+17.4%, +23.5%] |
| `deduped` *(1s timeout)* | 139.2 | 142.7 | -2.4% [-4.3%, -0.5%] | **+27.0%** [+20.9%, +34.5%] | **+20.8%** [+17.5%, +24.2%] |
| **`dclm`** | 36.5 | 40.0 | -8.6% [-13.0%, -4.2%] | **+15.1%** [+3.0%, +33.4%] | **+6.2%** [+1.3%, +11.2%] |
| **`edu3`** | 8.8 | 9.1 | -3.7% [-10.7%, +3.8%] | **+44.3%** [+4.8%, +109.3%] | +9.4% [-1.3%, +19.8%] |
| **`dclm+edu3`** | 5.7 | 6.0 | -5.0% [-17.3%, +7.9%] | +40.8% [-7.4%, +127.6%] | +3.1% [-11.4%, +17.6%] |

**Non-English — FineWeb-2** (XLM-R tokens)

| Pool / scorer | `htmlsift mini` docs | `trafilatura` docs | Δ Docs | Δ Tokens | Δ Tokens (8k capped) |
|---|---:|---:|---|---|---|
| `fw2_final` *(non-English pool)* | 230.5 | 230.9 | -0.2% [-1.7%, +1.4%] | **+21.3%** [+18.7%, +24.2%] | **+20.1%** [+18.0%, +22.2%] |
| `fw2_final` *(1s timeout)* | 229.4 | 230.1 | -0.3% [-1.8%, +1.2%] | **+20.3%** [+17.6%, +23.3%] | **+19.5%** [+17.5%, +21.5%] |
| **`hq_plus`** | 18.4 | 22.4 | -18.1% [-23.7%, -12.3%] | -1.9% [-14.3%, +14.6%] | -5.3% [-13.7%, +3.9%] |
| **`medu3`** | 13.7 | 15.0 | -8.9% [-13.1%, -4.4%] | -0.3% [-4.9%, +4.5%] | -0.3% [-4.9%, +4.5%] |
| **`mdclm`** | 3.2 | 2.7 | **+19.8%** [+7.6%, +34.4%] | **+119.5%** [+71.1%, +214.4%] | **+103.7%** [+67.9%, +166.4%] |
| **`mdclm+medu3`** | 1.0 | 1.1 | -8.8% [-25.9%, +12.5%] | +6.3% [-22.9%, +52.0%] | +6.3% [-22.9%, +52.0%] |
| **`all3`** | 0.7 | 1.0 | -33.3% [-57.7%, -7.7%] | -21.0% [-58.1%, +35.3%] | -21.0% [-58.1%, +35.3%] |

*Notes: uncapped `edu3` (+44.3%) is skewed by 6 docs > 8,192 tokens (lead with 8k-capped +9.4%); `hq_plus` favours short fragments; `mdclm+medu3` (31 vs 34 docs) and `all3` (20 vs 30 docs) are sparse on 30k pages.*

### NeMo Curator

Same 30,000 pages through NeMo Curator 1.4.0 (`RayDataExecutor`, Colab L4 / 12 vCPU).
Tokens 8,192-capped (GPT-2 for English, XLM-R for non-English); baseline cells show `htmlsift`'s
relative difference to that baseline (`*` = 95% CI excludes 0).
Extraction wall time: `htmlsift` **194.7 s** (**1.55× faster than `trafilatura`**) · `trafilatura` 302.3 s · `justext` 122.1 s · `resiliparse` 34.0 s.
See [`nemo-curator/README.md`](nemo-curator/README.md#results) for full details.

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

## Versions and licence

htmlsift 0.4.0 (`mini` model). Code in this repository is licensed under Apache-2.0.
