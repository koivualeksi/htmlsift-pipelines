#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "nemo-curator[deduplication-cuda12]==1.4.0", "htmlsift==0.4.0", "onnxruntime==1.32.0", "w3lib==2.6.0", "tiktoken==0.14.0",
#     # Curator's text-cpu extras that this pipeline needs (its fasttext==0.9.3 sdist often fails to build)
#     "trafilatura==2.0.0", "justext==5.0.0", "lxml-html-clean==0.4.7", "resiliparse==2.1.0", "pycld2==0.42",
#     "warcio==1.8.2", "lxml==6.2.1", "beautifulsoup4==4.15.0",
#     "torch==2.14.1",  # CUDA 12 build, like the deduplication-cuda12 extra
#     "transformers==4.57.6",  # Curator 1.4.0 is built against transformers 4 (its audio extra caps it at <5)
#     "tokenizers==0.22.2",
# ]
# [tool.uv]
# exclude-newer = "2026-12-10T16:40:00Z"
# [tool.uv.sources]
# torch = { index = "pytorch-cu126" }
# [[tool.uv.index]]
# name = "pytorch-cu126"
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
# ///
"""htmlsift vs trafilatura / resiliparse / justext through NeMo Curator 1.4.0's own Common Crawl pipeline.

    uv run pipeline.py filter WORK    # CPU: extract, split by language, heuristic filters
    uv run pipeline.py dedup WORK     # GPU: exact, then fuzzy
    uv run pipeline.py metrics WORK   # WORK/curator/metrics.csv and pools.json

Reads WORK/sample/shard_XX.warc.gz from ../loader/loader.py; writes WORK/curator/<method>/<stage>/.
"""
import argparse
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("RAY_AUTH_MODE", "disabled")  # read by Ray at import

import nemo_curator
import tiktoken
from hydra import compose, initialize_config_dir
from htmlsift import Extractor
from nemo_curator.backends.ray_data import RayDataExecutor
from nemo_curator.config.run import create_pipeline_from_yaml
from nemo_curator.core.client import RayClient
from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.deduplication.id_generator import CURATOR_DEDUP_ID_STR
from nemo_curator.stages.text.deduplication.removal_workflow import TextDuplicatesRemovalWorkflow
from nemo_curator.stages.text.download import CommonCrawlDownloadExtractStage
from nemo_curator.stages.text.download.html_extractors import HTMLExtractorAlgorithm
from nemo_curator.stages.text.filters import Filter
from nemo_curator.stages.text.io.reader import JsonlReader
from nemo_curator.stages.text.io.writer import JsonlWriter
from nemo_curator.tasks import FileGroupTask
from tokenizers import Tokenizer

METHODS = ("htmlsift", "trafilatura", "resiliparse", "justext")
LANGS = ("english", "non_english")
CONFIGS = Path(nemo_curator.__file__).parent / "config" / "text"
EXECUTOR = RayDataExecutor()  # the default (Xenna streaming) needs a CPU per stage, 30 in the YAMLs
XLMR, XLMR_REVISION = "FacebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"
TOKEN_CAP = 8192
STAGES = [("extracted", "extracted")] + [
    (f"{lang}{s}", f"{lang}{s}{'/kept' * (s in ('_exact', '_fuzzy'))}")
    for lang in LANGS for s in ("", "_heuristic", "_exact", "_fuzzy")]
POOLS = {lang: f"{lang}_fuzzy/kept" for lang in LANGS}


class HtmlSiftExtractor(HTMLExtractorAlgorithm):
    """htmlsift mini with TrafilaturaExtractor's 0.32 stopword filter."""

    def extract_text(self, html, stop_words, language):
        self.model = getattr(self, "model", None) or Extractor("mini", threads=1)
        paragraphs = list(filter(None, self.model.extract(html, dedup=True, drop_title=True).split("\n")))
        if language not in self.NON_SPACED_LANGUAGES:
            paragraphs = [p for p in paragraphs
                          if (w := p.split()) and sum(x in stop_words for x in w) / len(w) >= 0.32]
        return paragraphs or None


def shipped(config, **paths):
    """One of Curator's shipped YAMLs, unchanged apart from its paths, as its own runner builds it."""
    with initialize_config_dir(str(CONFIGS), version_base=None):
        cfg = compose(config, [f"{k}={v}" for k, v in paths.items()])
    return cfg, create_pipeline_from_yaml(cfg)


def run_filter(work):
    """Step 1 extract, step 2 split on language == ENGLISH, step 3 shipped heuristic filters."""
    shards = sorted(str(s) for s in (work / "sample").glob("shard_*.warc.gz"))
    if not shards:
        raise FileNotFoundError(f"no shard_*.warc.gz in {work / 'sample'}")
    ray = RayClient()
    ray.start()
    try:
        for name in METHODS:
            d = work / "curator" / name
            shutil.rmtree(d, ignore_errors=True)  # the YAMLs' writers keep old files
            cc = CommonCrawlDownloadExtractStage("2024-10", "2024-10", str(work / "sample"),
                                                 html_extraction=HtmlSiftExtractor() if name == "htmlsift" else name)
            tasks = [FileGroupTask(dataset_name=name, data=[s], _metadata={"source_files": [s]}) for s in shards]
            Pipeline(name, stages=[cc.decompose()[-1], JsonlWriter(str(d / "extracted"), mode="overwrite")]).run(
                executor=EXECUTOR, initial_tasks=tasks)
            for lang in LANGS:
                Pipeline(f"{name}_{lang}", stages=[
                    JsonlReader(str(d / "extracted")),
                    Filter(filter_fn=lambda x: x == "ENGLISH", filter_field="language", invert=lang != "english"),
                    Filter(filter_fn=lambda t: t.strip() != "", filter_field="text"),  # blank docs crash SymbolsToWordsFilter
                    JsonlWriter(str(d / lang), mode="overwrite")]).run(EXECUTOR)
                _, pipeline = shipped(f"heuristic_filter_{lang}_pipeline", input_path=d / lang,
                                      output_path=d / f"{lang}_heuristic")
                pipeline.run(EXECUTOR)
    finally:
        ray.stop()


def run_dedup(work):
    """Step 4: shipped exact, then fuzzy dedup; duplicates removed by TextDuplicatesRemovalWorkflow."""
    ray = RayClient(num_gpus=1)
    ray.start()
    try:
        for name in METHODS:
            for lang in LANGS:
                d = work / "curator" / name
                src = d / f"{lang}_heuristic"
                cache = {"cache_path": d / f"{lang}_fuzzy_cache"}
                shutil.rmtree(cache["cache_path"], ignore_errors=True)  # LSH reads every MinHash file in the cache
                for kind, ids, extra in (("exact", "ExactDuplicateIds", {}), ("fuzzy", "FuzzyDuplicateIds", cache)):
                    out = d / f"{lang}_{kind}"
                    shutil.rmtree(out, ignore_errors=True)
                    cfg, workflow = shipped(f"{kind}_deduplication_pipeline", input_path=src,
                                            output_path=out / "ids", **extra)
                    workflow.run()
                    ids_dir = out / "ids" / ids
                    if any(ids_dir.glob("*.parquet")):
                        TextDuplicatesRemovalWorkflow(
                            input_path=str(src), ids_to_remove_path=str(ids_dir), output_path=str(out / "kept"),
                            input_filetype="jsonl", output_filetype="jsonl",
                            input_blocksize=cfg.workflow[0].input_blocksize,
                            id_generator_path=str(out / "ids" / f"{kind}_id_generator.json"),
                            duplicate_id_field=CURATOR_DEDUP_ID_STR, drop_id_field=True).run(executor=EXECUTOR)
                    else:  # fuzzy writes no ids when LSH finds no candidate pairs
                        shutil.copytree(src, out / "kept")
                    src = out / "kept"
    finally:
        ray.stop()


def run_metrics(work):
    """Docs and tokens per method, stage and WARC (XLM-R for non_english stages, GPT-2 for the rest);
    stages never run are left out. Also pools.json, the final docs of each language."""
    gpt2 = tiktoken.get_encoding("gpt2")
    xlmr = Tokenizer.from_pretrained(XLMR, revision=XLMR_REVISION)
    xlmr.no_truncation()
    xlmr.no_padding()
    warcs = sorted(int(s.name[6:8]) for s in (work / "sample").glob("shard_*.warc.gz"))
    rows = ["method,stage,warc,docs,tokens,tokens_capped"]
    for stage, sub in STAGES:
        for name in METHODS:
            if not (d := work / "curator" / name / sub).is_dir():
                continue
            counts = {w: [0, 0, 0] for w in warcs}
            for f in sorted(d.rglob("*.jsonl")):
                with f.open(encoding="utf-8") as fh:
                    docs = [json.loads(line) for line in fh if line.strip()]
                if not docs:
                    continue
                texts = [doc["text"] for doc in docs]
                if stage.startswith("non_english"):
                    lens = [len(e.ids) for e in xlmr.encode_batch(texts, add_special_tokens=False)]
                else:
                    lens = [len(ids) for ids in gpt2.encode_ordinary_batch(texts)]
                for doc, n in zip(docs, lens):
                    c = counts[int(doc["source_id"][6:8])]  # shard_XX.warc.gz
                    c[0], c[1], c[2] = c[0] + 1, c[1] + n, c[2] + min(n, TOKEN_CAP)
            rows += [f"{name},{stage},{w},{a},{b},{c}" for w, (a, b, c) in counts.items()]
    (work / "curator" / "metrics.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    pools = {lang: {name: f"{name}/{sub}" for name in METHODS} for lang, sub in POOLS.items()}
    (work / "curator" / "pools.json").write_text(json.dumps(pools, indent=1) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("filter", "dedup", "metrics"), help="pipeline step to run")
    p.add_argument("work", type=Path, help="work directory")
    args = p.parse_args()
    {"filter": run_filter, "dedup": run_dedup, "metrics": run_metrics}[args.step](args.work)


if __name__ == "__main__":
    main()
