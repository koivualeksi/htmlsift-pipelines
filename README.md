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

30,000 pages (`CC-MAIN-2026-43`), `htmlsift 0.5.0 mini` (`dedup=True, drop_title=True`) vs
`Trafilatura(favour_precision=True)` (`datatrove 0.10.1`, `trafilatura 1.11.0`, `lxml 6.2.1`, 6 workers, Ryzen 5 3600).
Extraction averaged **33.95 ms/doc** for `htmlsift` vs **54.16 ms/doc** for `trafilatura` (**1.60× faster**).
See [`datatrove/README.md`](datatrove/README.md#results) for full stage-by-stage tables.

**English — FineWeb** (GPT-2 tokens)

| Pool / scorer | `htmlsift mini` docs | `trafilatura` docs | Δ Docs | Δ Tokens | Δ Tokens (8k capped) |
|---|---:|---:|---|---|---|
| `deduped` *(English pool)* | 141.7 | 143.1 | -1.0% [-3.1%, +1.1%] | **+26.8%** [+16.0%, +40.5%] | **+16.0%** [+12.3%, +19.9%] |
| `deduped` *(1s timeout)* | 141.6 | 143.0 | -1.0% [-3.0%, +1.1%] | **+21.3%** [+14.6%, +29.5%] | **+16.2%** [+12.4%, +20.1%] |
| **`dclm`** | 39.1 | 40.0 | -2.3% [-5.5%, +1.0%] | **+18.5%** [+7.7%, +34.5%] | **+10.0%** [+5.4%, +15.2%] |
| **`edu3`** | 8.7 | 9.1 | -4.0% [-11.6%, +4.5%] | +29.4% [-6.2%, +96.4%] | +3.1% [-6.7%, +13.6%] |
| **`dclm+edu3`** | 5.9 | 6.0 | -2.2% [-11.7%, +7.9%] | +36.4% [-8.3%, +123.7%] | +2.0% [-8.6%, +13.0%] |

**Non-English — FineWeb-2** (XLM-R tokens)

| Pool / scorer | `htmlsift mini` docs | `trafilatura` docs | Δ Docs | Δ Tokens | Δ Tokens (8k capped) |
|---|---:|---:|---|---|---|
| `fw2_final` *(non-English pool)* | 228.1 | 230.9 | -1.2% [-2.5%, +0.2%] | **+16.0%** [+14.0%, +18.2%] | **+15.0%** [+13.4%, +16.7%] |
| `fw2_final` *(1s timeout)* | 227.8 | 230.8 | -1.3% [-2.6%, +0.0%] | **+15.9%** [+14.0%, +18.1%] | **+14.9%** [+13.4%, +16.6%] |
| **`hq_plus`** | 20.3 | 22.8 | -10.7% [-15.1%, -6.3%] | +12.8% [-1.9%, +30.6%] | +4.9% [-4.4%, +15.6%] |
| **`medu3`** | 14.5 | 15.0 | -3.5% [-7.6%, +0.2%] | +1.5% [-2.4%, +5.5%] | +1.5% [-2.4%, +5.5%] |
| **`mdclm`** | 3.0 | 2.8 | **+9.6%** [+1.1%, +20.3%] | **+70.1%** [+33.0%, +133.5%] | **+52.8%** [+26.3%, +90.3%] |
| **`mdclm+medu3`** | 1.1 | 1.2 | -8.6% [-25.0%, +6.7%] | -6.4% [-26.4%, +6.6%] | -6.4% [-26.4%, +6.6%] |
| **`all3`** | 0.9 | 1.0 | -12.9% [-32.0%, +5.3%] | -4.8% [-37.9%, +41.7%] | -4.8% [-37.9%, +41.7%] |

*Notes: uncapped `edu3` (+29.4%) is skewed by a few docs > 8,192 tokens (lead with 8k-capped +3.1%); `hq_plus` favours short fragments; `mdclm+medu3` and `all3` are sparse on 30k pages.*

### NeMo Curator

Same 30,000 pages through NeMo Curator 1.4.0 (`RayDataExecutor`, 6 vCPU / RTX 4060).
Tokens 8,192-capped (GPT-2 for English, XLM-R for non-English); baseline cells show `htmlsift`'s
relative difference to that baseline (`*` = 95% CI excludes 0).
Extraction wall time: `htmlsift` **173.1 s** (**1.35× faster than `trafilatura`**) · `trafilatura` 232.8 s · `justext` 81.7 s · `resiliparse` 29.2 s.
See [`nemo-curator/README.md`](nemo-curator/README.md#results) for full details.

**English (`english_fuzzy`, GPT-2 tokens)**

| Metric (per 1,000 pages) | `htmlsift mini` (0.5.0) | `trafilatura` | `resiliparse` | `justext` |
|---|---:|---:|---:|---:|
| Kept docs | **188.9** | 182.1 (+3.7%*) | 186.5 (+1.3%) | 178.3 (+5.9%*) |
| Retained tokens | 135,677 | 124,554 (+8.9%*) | 137,323 (-1.2%) | **152,350** (-10.9%*) |
| `dclm` tokens | **56,284** | 50,293 (+11.9%*) | 48,304 (+16.5%*) | 54,665 (+3.0%) |
| `edu3` tokens | 11,729 | 10,864 (+8.0%) | **12,067** (-2.8%) | 11,560 (+1.5%) |
| `dclm+edu3` tokens | **9,278** | 8,853 (+4.8%) | 8,475 (+9.5%) | 8,700 (+6.6%) |

**Non-English (`non_english_fuzzy`, XLM-R tokens)**

| Metric (per 1,000 pages) | `htmlsift mini` (0.5.0) | `trafilatura` | `resiliparse` | `justext` |
|---|---:|---:|---:|---:|
| Kept docs | **223.5** | 221.6 (+0.9%*) | 223.1 (+0.2%) | 221.7 (+0.8%) |
| Retained tokens | 173,119 | 160,133 (+8.1%*) | 172,183 (+0.5%) | **194,910** (-11.2%*) |
| `hq_plus` tokens | **23,617** | 22,218 (+6.3%) | 21,187 (+11.5%*) | 22,574 (+4.6%) |
| `medu3` tokens | **18,229** | 17,276 (+5.5%*) | 16,333 (+11.6%*) | 16,977 (+7.4%*) |
| `mdclm` tokens | 6,468 | 5,580 (+15.9%) | 6,030 (+7.3%) | **8,006** (-19.2%) |
| `mdclm+medu3` tokens | **1,187** | 1,079 (+10.1%) | 698 (+70.1%*) | 1,158 (+2.5%) |
| `all3` tokens | **778** | 757 (+2.7%) | 469 (+65.9%) | 752 (+3.4%) |

## Versions and licence

htmlsift 0.5.0 (`mini` model, pure NumPy). Code in this repository is licensed under Apache-2.0.
