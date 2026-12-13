# AGENTS.md — htmlsift-pipelines

Public, Apache-2.0. Reproduces htmlsift as a drop-in HTML extractor inside other
projects' own data pipelines, on a fixed 30,000-page Common Crawl sample.

## Layout

- `loader/` — rebuilds the sample (`loader.py`, `records.tsv`, `warcs.tsv`).
- `datatrove/` — datatrove's FineWeb pipeline (stage 1 + MinHash dedup) and FineWeb-2's pipeline
  on its non-English docs, `HtmlSiftExtractor` vs `Trafilatura`.
- `nemo-curator/` — NeMo Curator's Common Crawl pipeline, `HtmlSiftExtractor` vs its built-in extractors.
- `evaluators/` — external quality classifiers for the pools (`english.py`, `multilingual.py`),
  the same code for both frameworks.
- `report.py` — any `metrics.csv` -> tables with WARC-clustered bootstrap CIs.

## Rules

- Keep each pipeline as close to upstream as possible: their stages and configs,
  unchanged; the only custom code is the `HtmlSiftExtractor` adapter (plus counting).
- Pipeline folders contain no quality scorers. Each pipeline ends in two pools of final docs,
  `english` and `non_english`, listed in `WORK/<framework>/pools.json`; scoring lives only in `evaluators/`.
- Folders share files on disk (`WORK/sample/`, `WORK/<framework>/pools.json`,
  `WORK/<framework>/metrics.csv`), not code.
- Every `metrics.csv` has the columns `method,stage,warc,docs,tokens,tokens_capped`: GPT-2 tokens
  for `extracted` and English stages, XLM-R tokens for non-English stages; `tokens_capped` caps
  each doc at 8,192.
- Every script pins its dependencies inline (PEP 723) and runs with `uv run`.
- Pin `htmlsift` to a PyPI release; inference code lives only in the `htmlsift` package.
- Run and test on Linux (libxml2 versions change extraction output).
- No private data, paths or repo references in this repo.
