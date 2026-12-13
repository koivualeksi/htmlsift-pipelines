#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "datatrove[io,processing]==0.10.1",
#     "trafilatura==1.11.0",
#     "justext==5.1.0",
#     "lxml==6.2.1",
#     "aiohttp==3.14.5",
#     "requests==2.34.2",
#     "htmlsift==0.4.0",
#     "onnxruntime==1.32.0",
#     "w3lib==2.6.0",
#     "fasttext-numpy2-wheel==0.9.2",
#     "spacy[ja]==3.8.18",
#     "numpy==2.5.5",
#     "pyyaml==6.0.3",
#     "tiktoken==0.12.0",
#     "tokenizers==0.22.2",
#     # word tokenizers datatrove assigns to FineWeb-2 languages, beyond spaCy's own
#     "sudachipy==0.7.0",
#     "sudachidict-core==20261015",
#     "jieba==0.42.1",
#     "kiwipiepy==0.21.0",
#     "pyvi==0.1.1",
#     "pythainlp==5.4.1",
#     "indic-nlp-library==0.92",
# ]
# [tool.uv]
# exclude-newer = "2026-12-10T16:40:00Z"
# ///
"""datatrove's FineWeb (examples/fineweb.py) and FineWeb-2 (fineweb-2-pipeline.py) pipelines with htmlsift in place of Trafilatura.

    uv run pipeline.py filter WORK     # FineWeb stage 1: WORK/sample/shard_*.warc.gz -> WORK/datatrove/<method>/
    uv run pipeline.py dedup WORK      # FineWeb MinHash dedup of output/ -> minhash/<dump>/deduped_output/
    uv run pipeline.py fw2 WORK        # FineWeb-2 steps 2-6 on 2_non_english/ -> final_touches/<lang_script>/
    uv run pipeline.py metrics WORK    # metrics.csv, metrics_1s.csv, pools.json
"""

import argparse
import csv
import gzip
import json
import os
import re
import shutil
import time
from functools import partial
from pathlib import Path

import requests
import yaml
from datatrove.executor import LocalPipelineExecutor
from datatrove.pipeline.dedup import MinhashDedupCluster, MinhashDedupFilter, MinhashDedupSignature
from datatrove.pipeline.dedup.minhash import MinhashConfig, MinhashDedupBuckets
from datatrove.pipeline.extractors import Trafilatura
from datatrove.pipeline.extractors.base import BaseExtractor
from datatrove.pipeline.filters import (
    C4QualityFilter,
    FineWebQualityFilter,
    GopherQualityFilter,
    GopherRepetitionFilter,
    LambdaFilter,
    LanguageFilter,
    URLFilter,
)
from datatrove.pipeline.formatters import FTFYFormatter, PIIFormatter, SymbolLinesFormatter
from datatrove.pipeline.readers import JsonlReader, WarcReader
from datatrove.pipeline.tokens import TokensCounter
from datatrove.pipeline.writers.jsonl import JsonlWriter
from datatrove.utils.hashing import HashConfig
from datatrove.utils.word_tokenizers import load_word_tokenizer

DUMP_TO_PROCESS = "CC-MAIN-2026-43"
METHODS = ("htmlsift", "trafilatura")
FW2_CONFIG_URL = ("https://raw.githubusercontent.com/huggingface/fineweb-2/"
                  "d0defb24f193bb9a5a11b8b14524a03c4858e1b6/configs/{}.yml")
XLMR, XLMR_REVISION = "FacebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"
TOKEN_CAP = 8192
TIMEOUT = 30  # per doc, both extractors; the 1 s view (FineWeb's default) is derived from extract_s
FINEWEB_TIMEOUT = 1
ENGLISH = ["output", "removed/3_gopher_rep", "removed/4_gopher_qual", "removed/5_c4", "removed/6_fineweb_qual"]
STAGES = {  # stage -> folders (globs) under WORK/datatrove/<method>/
    "extracted": ["2_non_english", *ENGLISH],
    "english": ENGLISH,
    "kept": ["output"],
    "deduped": [f"minhash/{DUMP_TO_PROCESS}/deduped_output"],
    "glotlid": ["glotlid"],
    "fw2_skipped": [],  # glotlid/<lang_script> of the skipped languages
    "fw2_lang": ["language/*/language_filtering/output"],
    "fw2_minhash": ["language/*/minhash/output"],
    "fw2_quality": ["language/*/filtering/output"],
    "fw2_final": ["final_touches"],
}
GPT2_STAGES = {"extracted", "english", "kept", "deduped"}
POOLS = {"english": f"minhash/{DUMP_TO_PROCESS}/deduped_output", "non_english": "final_touches"}


class HtmlSiftExtractor(BaseExtractor):
    """htmlsift as a datatrove extractor."""

    name = "🔎 HtmlSift"
    _requires_dependencies = ["htmlsift"]

    def __init__(self, model: str = "mini", timeout: float = 1):
        super().__init__(timeout)
        self.model = model
        self._extractor = None

    def _load(self):
        if self._extractor is None:
            from htmlsift import Extractor

            self._extractor = Extractor(self.model, threads=1)
            self._extractor.model  # load now, not on the first extract()
        return self._extractor

    def run(self, data, rank: int = 0, world_size: int = 1):
        self._load()  # before the sandbox forks, so its warmup fits in the timeout
        yield from super().run(data, rank, world_size)

    def extract(self, text: str) -> str:
        return self._load().extract(text, dedup=True, drop_title=True)


class Timed:
    """Warms the extractor before datatrove's sandbox starts, then records each extracted doc's
    extraction time in metadata["extract_s"]."""

    def run(self, data, rank: int = 0, world_size: int = 1):
        self.extract("")  # the sandbox's own warmup call, so its children start with everything imported
        started = {}

        def stamped():
            for doc in data:
                started[doc.id] = time.perf_counter()
                yield doc

        for doc in super().run(stamped(), rank, world_size):
            doc.metadata["extract_s"] = round(time.perf_counter() - started.pop(doc.id), 4)
            yield doc


class TimedHtmlSift(Timed, HtmlSiftExtractor):
    pass


class TimedTrafilatura(Timed, Trafilatura):
    pass


def clear(*paths):
    """Removes earlier outputs and logs, so datatrove reruns every task."""
    for p in map(Path, paths):
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()


def jsonl_files(folder):
    return sorted(Path(folder).rglob("*.jsonl.gz"))


def has_docs(folder):
    for f in jsonl_files(folder):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            if fh.readline():
                return True
    return False


def filter_(args):
    shards = len(list((args.work / "sample").glob("shard_*.warc.gz")))
    for method in args.methods:
        FILTERING_OUTPUT_PATH = f"{args.work}/datatrove/{method}"
        clear(FILTERING_OUTPUT_PATH)
        LocalPipelineExecutor(
            pipeline=[
                WarcReader(
                    f"{args.work}/sample",
                    glob_pattern="shard_*.warc.gz",
                    default_metadata={"dump": DUMP_TO_PROCESS},
                ),
                URLFilter(exclusion_writer=JsonlWriter(f"{FILTERING_OUTPUT_PATH}/removed/1_url/{DUMP_TO_PROCESS}")),
                TimedHtmlSift(timeout=TIMEOUT) if method == "htmlsift"
                else TimedTrafilatura(favour_precision=True, timeout=TIMEOUT),
                LanguageFilter(
                    languages=["en"],
                    exclusion_writer=JsonlWriter(
                        f"{FILTERING_OUTPUT_PATH}/2_non_english/",
                        output_filename="${language}/" + DUMP_TO_PROCESS + "/${rank}.jsonl.gz",
                    )
                ),
                GopherRepetitionFilter(
                    exclusion_writer=JsonlWriter(f"{FILTERING_OUTPUT_PATH}/removed/3_gopher_rep/{DUMP_TO_PROCESS}")
                ),
                GopherQualityFilter(
                    exclusion_writer=JsonlWriter(f"{FILTERING_OUTPUT_PATH}/removed/4_gopher_qual/{DUMP_TO_PROCESS}")
                ),
                C4QualityFilter(
                    filter_no_terminal_punct=False,
                    exclusion_writer=JsonlWriter(f"{FILTERING_OUTPUT_PATH}/removed/5_c4/{DUMP_TO_PROCESS}"),
                ),
                FineWebQualityFilter(
                    exclusion_writer=JsonlWriter(f"{FILTERING_OUTPUT_PATH}/removed/6_fineweb_qual/{DUMP_TO_PROCESS}")
                ),
                JsonlWriter(f"{FILTERING_OUTPUT_PATH}/output/{DUMP_TO_PROCESS}"),
            ],
            tasks=shards,
            workers=args.workers,
            logging_dir=f"{FILTERING_OUTPUT_PATH}/logs/base_processing/{DUMP_TO_PROCESS}",
        ).run()


def dedup(args):
    """examples/fineweb.py's MinHash deduplication of stage 1's output, per dump."""
    minhash_config = MinhashConfig(
        hash_config=HashConfig(
            hash_fc="sha1",
            precision=64,
        ),
        num_buckets=14,
        hashes_per_bucket=8,
        n_grams=5,
    )
    for method in args.methods:
        MAIN_OUTPUT_PATH = f"{args.work}/datatrove/{method}"
        FILTERING_OUTPUT_PATH = MAIN_OUTPUT_PATH
        S3_MINHASH_BASE_PATH = f"{MAIN_OUTPUT_PATH}/minhash"
        S3_LOGS_FOLDER = f"{MAIN_OUTPUT_PATH}/logs/minhash"
        clear(S3_MINHASH_BASE_PATH, S3_LOGS_FOLDER)
        TOTAL_TASKS = len(jsonl_files(f"{FILTERING_OUTPUT_PATH}/output/{DUMP_TO_PROCESS}"))
        if not TOTAL_TASKS:
            print(f"{method}: no stage-1 output to deduplicate")
            continue
        workers = min(args.workers, TOTAL_TASKS)

        INPUT_READER = JsonlReader(f"{FILTERING_OUTPUT_PATH}/output/{DUMP_TO_PROCESS}")
        stage1 = LocalPipelineExecutor(
            pipeline=[
                INPUT_READER,
                MinhashDedupSignature(
                    output_folder=f"{S3_MINHASH_BASE_PATH}/{DUMP_TO_PROCESS}/signatures", config=minhash_config
                ),
            ],
            tasks=TOTAL_TASKS,
            workers=workers,
            logging_dir=f"{S3_LOGS_FOLDER}/signatures",
        )
        stage2 = LocalPipelineExecutor(
            pipeline=[
                MinhashDedupBuckets(
                    input_folder=f"{S3_MINHASH_BASE_PATH}/{DUMP_TO_PROCESS}/signatures",
                    output_folder=f"{S3_MINHASH_BASE_PATH}/{DUMP_TO_PROCESS}/buckets",
                    config=MinhashConfig(hash_config=minhash_config.hash_config),
                ),
            ],
            tasks=minhash_config.num_buckets,
            workers=min(args.workers, minhash_config.num_buckets),
            logging_dir=f"{S3_LOGS_FOLDER}/buckets",
            depends=stage1,
        )
        stage3 = LocalPipelineExecutor(
            pipeline=[
                MinhashDedupCluster(
                    input_folder=f"{S3_MINHASH_BASE_PATH}/{DUMP_TO_PROCESS}/buckets",
                    output_folder=f"{S3_MINHASH_BASE_PATH}/{DUMP_TO_PROCESS}/remove_ids",
                    config=minhash_config,
                ),
            ],
            tasks=1,
            logging_dir=f"{S3_LOGS_FOLDER}/clustering",
            depends=stage2,
        )
        stage4 = LocalPipelineExecutor(
            pipeline=[
                INPUT_READER,
                TokensCounter(),
                MinhashDedupFilter(input_folder=f"{S3_MINHASH_BASE_PATH}/{DUMP_TO_PROCESS}/remove_ids"),
                PIIFormatter(),
                JsonlWriter(f"{S3_MINHASH_BASE_PATH}/{DUMP_TO_PROCESS}/deduped_output"),
            ],
            tasks=TOTAL_TASKS,
            workers=workers,
            logging_dir=f"{S3_LOGS_FOLDER}/filtering",
            depends=stage3,
        )
        stage4.run()
        Path(f"{S3_MINHASH_BASE_PATH}/{DUMP_TO_PROCESS}/deduped_output").mkdir(parents=True, exist_ok=True)


def above_lang_threshold(doc, threshold):
    return doc.metadata["language_score"] >= threshold


def fw2_config(work, lang_script):
    """FineWeb-2's configs/<lang_script>.yml at the pinned commit, or None if it has none."""
    path = work / "datatrove" / "fw2_configs" / f"{lang_script}.yml"
    if not path.exists():
        r = requests.get(FW2_CONFIG_URL.format(lang_script), timeout=60)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r.content)
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def tokenizer_error(lang_script):
    """Why datatrove's word tokenizer for lang_script can't run, or None if it can."""
    try:
        load_word_tokenizer(lang_script).word_tokenize("test")
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    finally:
        load_word_tokenizer.cache_clear()  # the steps get fresh, unused tokenizers (deepcopy-safe)


def fw2_language(MAIN_OUTPUT_PATH, LOGS_PATH, GLOTLID_OUTPUT_PATH, lang_script, filter_config):
    """FineWeb-2 steps 3-6 for one language; stops when a step leaves no docs."""
    LANGUAGE_OUTPUT_PATH = f"{MAIN_OUTPUT_PATH}/language/{lang_script}"

    # 3. language score threshold
    LocalPipelineExecutor(
        pipeline=[
            JsonlReader(f"{GLOTLID_OUTPUT_PATH}/{lang_script}"),
            LambdaFilter(
                filter_function=partial(above_lang_threshold, threshold=filter_config["language_score"]),
                exclusion_writer=JsonlWriter(f"{LANGUAGE_OUTPUT_PATH}/language_filtering/removed"),
            ),
            JsonlWriter(f"{LANGUAGE_OUTPUT_PATH}/language_filtering/output"),
        ],
        logging_dir=f"{LOGS_PATH}/language_filtering/{lang_script}",
    ).run()
    if not has_docs(f"{LANGUAGE_OUTPUT_PATH}/language_filtering/output"):
        return

    # 4. MinHash deduplication
    minhash_config = MinhashConfig(
        hash_config=HashConfig(
            hash_fc="xxhash",
            precision=64,
        ),
        num_buckets=14,
        hashes_per_bucket=8,
        n_grams=5,
    )
    S3_MINHASH_BASE_PATH = f"{LANGUAGE_OUTPUT_PATH}/minhash"
    MINHASH_LOGS_FOLDER = f"{LOGS_PATH}/minhash/{lang_script}"
    INPUT_READER = JsonlReader(f"{LANGUAGE_OUTPUT_PATH}/language_filtering/output")
    stage1 = LocalPipelineExecutor(
        pipeline=[
            INPUT_READER,
            MinhashDedupSignature(
                output_folder=f"{S3_MINHASH_BASE_PATH}/signatures", config=minhash_config, language=lang_script
            ),
        ],
        logging_dir=f"{MINHASH_LOGS_FOLDER}/signatures",
    )
    stage2 = LocalPipelineExecutor(
        pipeline=[
            MinhashDedupBuckets(
                input_folder=f"{S3_MINHASH_BASE_PATH}/signatures",
                output_folder=f"{S3_MINHASH_BASE_PATH}/buckets",
                config=MinhashConfig(hash_config=minhash_config.hash_config),
            ),
        ],
        tasks=minhash_config.num_buckets,
        workers=1,
        logging_dir=f"{MINHASH_LOGS_FOLDER}/buckets",
        depends=stage1,
    )
    stage3 = LocalPipelineExecutor(
        pipeline=[
            MinhashDedupCluster(
                input_folder=f"{S3_MINHASH_BASE_PATH}/buckets",
                output_folder=f"{S3_MINHASH_BASE_PATH}/remove_ids",
                config=minhash_config,
                save_cluster_size=True,
            ),
        ],
        logging_dir=f"{MINHASH_LOGS_FOLDER}/clusters",
        depends=stage2,
    )
    stage4 = LocalPipelineExecutor(
        pipeline=[
            INPUT_READER,
            MinhashDedupFilter(input_folder=f"{S3_MINHASH_BASE_PATH}/remove_ids"),
            JsonlWriter(f"{S3_MINHASH_BASE_PATH}/output"),
        ],
        logging_dir=f"{MINHASH_LOGS_FOLDER}/filter",
        depends=stage3,
    )
    stage4.run()
    if not has_docs(f"{S3_MINHASH_BASE_PATH}/output"):
        return

    # 5. language-specific quality filters
    FILTERING_OUTPUT_PATH = f"{LANGUAGE_OUTPUT_PATH}/filtering"
    LocalPipelineExecutor(
        pipeline=[
            JsonlReader(f"{S3_MINHASH_BASE_PATH}/output"),
            GopherRepetitionFilter(
                language=lang_script,
                dup_para_frac=0,
                dup_line_char_frac=0,
                dup_para_char_frac=0,
                dup_line_frac=filter_config["dup_line_frac"],
                top_n_grams=filter_config["top_n_grams"],
                dup_n_grams=filter_config["dup_n_grams"],
                exclusion_writer=JsonlWriter(f"{FILTERING_OUTPUT_PATH}/removed/goph_rep/"),
            ),
            FineWebQualityFilter(
                language=lang_script,
                short_line_thr=999,
                char_duplicates_ratio=0.1,
                line_punct_thr=filter_config["line_punct_thr"],
                new_line_ratio=filter_config["new_line_ratio"],
                exclusion_writer=JsonlWriter(f"{FILTERING_OUTPUT_PATH}/removed/fw_qual/"),
            ),
            GopherQualityFilter(
                language=lang_script,
                max_avg_word_length=filter_config["max_avg_word_length"],
                min_avg_word_length=filter_config["min_avg_word_length"],
                stop_words=filter_config["stopwords"],
                max_non_alpha_words_ratio=filter_config["max_non_alpha_words_ratio"],
                min_stop_words=2,
                exclusion_writer=JsonlWriter(f"{FILTERING_OUTPUT_PATH}/removed/goph_qual/"),
            ),
            JsonlWriter(f"{FILTERING_OUTPUT_PATH}/output"),
        ],
        logging_dir=f"{LOGS_PATH}/filtering/{lang_script}",
    ).run()
    if not has_docs(f"{FILTERING_OUTPUT_PATH}/output"):
        return

    # 6. final touches
    LocalPipelineExecutor(
        pipeline=[
            JsonlReader(f"{FILTERING_OUTPUT_PATH}/output"),
            FTFYFormatter(),
            PIIFormatter(),
            SymbolLinesFormatter(symbols_to_remove=["|"], replace_char="\n"),
            JsonlWriter(f"{MAIN_OUTPUT_PATH}/final_touches/{lang_script}"),
        ],
        logging_dir=f"{LOGS_PATH}/final_touches/{lang_script}",
    ).run()


def fw2(args):
    """fineweb-2-pipeline.py steps 2-6 on stage 1's non-English docs, every language FineWeb-2 has a config for."""
    shards = len(list((args.work / "sample").glob("shard_*.warc.gz")))
    for method in args.methods:
        MAIN_OUTPUT_PATH = f"{args.work}/datatrove/{method}"
        BASE_OUTPUT_PATH = MAIN_OUTPUT_PATH
        LOGS_PATH = f"{MAIN_OUTPUT_PATH}/logs/fineweb-2"
        GLOTLID_OUTPUT_PATH = f"{MAIN_OUTPUT_PATH}/glotlid"
        skipped_file = Path(MAIN_OUTPUT_PATH) / "fw2_skipped.json"
        clear(GLOTLID_OUTPUT_PATH, f"{MAIN_OUTPUT_PATH}/language", f"{MAIN_OUTPUT_PATH}/final_touches",
              LOGS_PATH, skipped_file)

        # 2. GlotLID
        LocalPipelineExecutor(
            pipeline=[
                JsonlReader(f"{BASE_OUTPUT_PATH}/2_non_english"),
                LanguageFilter(backend="glotlid", label_only=True, keep_top_pairs_threshold=0.01),
                JsonlWriter(GLOTLID_OUTPUT_PATH,
                            output_filename="${language}_${language_script}/" + DUMP_TO_PROCESS + "/${rank}.jsonl.gz")
            ],
            tasks=shards,
            workers=min(args.workers, shards),
            logging_dir=f"{LOGS_PATH}/glotlid/{DUMP_TO_PROCESS}",
        ).run()

        # 3-6, per language
        skipped = {}
        lang_scripts = sorted(p.name for p in Path(GLOTLID_OUTPUT_PATH).iterdir() if p.is_dir()) if has_docs(
            GLOTLID_OUTPUT_PATH) else []
        for lang_script in lang_scripts:
            filter_config = fw2_config(args.work, lang_script)
            if filter_config is None:
                skipped[lang_script] = "no config"
            elif error := tokenizer_error(lang_script):
                skipped[lang_script] = error
            else:
                fw2_language(MAIN_OUTPUT_PATH, LOGS_PATH, GLOTLID_OUTPUT_PATH, lang_script, filter_config)
        Path(f"{MAIN_OUTPUT_PATH}/final_touches").mkdir(parents=True, exist_ok=True)
        skipped_file.write_text(json.dumps(skipped, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{method}: FineWeb-2 ran {len(lang_scripts) - len(skipped)} of {len(lang_scripts)} languages; "
              f"skipped {len(skipped)}:")
        for lang_script, reason in skipped.items():
            print(f"  {lang_script}: {reason}")


def metrics(args):
    """Docs and tokens per method, stage and WARC (GPT-2 for English stages, XLM-R for the rest):
    metrics.csv as run, with the docs whose extraction took over FineWeb's 1 s timeout also counted as
    stage over_1s; metrics_1s.csv without those docs. Also pools.json, the final docs of each pool."""
    import tiktoken
    from tokenizers import Tokenizer

    gpt2 = tiktoken.get_encoding("gpt2")
    xlmr = Tokenizer.from_pretrained(XLMR, revision=XLMR_REVISION)
    xlmr.no_truncation()
    xlmr.no_padding()
    count = {
        True: lambda texts: [len(ids) for ids in gpt2.encode_ordinary_batch(texts)],
        False: lambda texts: [len(e.ids) for e in xlmr.encode_batch(texts, add_special_tokens=False)],
    }
    warcs = sorted(int(re.search(r"shard_(\d+)\.warc\.gz", p.name)[1])
                   for p in (args.work / "sample").glob("shard_*.warc.gz"))
    rows = {"metrics.csv": [], "metrics_1s.csv": []}
    for method in args.methods:
        base = args.work / "datatrove" / method
        skipped = base / "fw2_skipped.json"
        skipped = json.loads(skipped.read_text(encoding="utf-8")) if skipped.exists() else {}
        for stage, globs in STAGES.items():
            if stage == "fw2_skipped":
                globs = [f"glotlid/{lang_script}" for lang_script in skipped]
            counts = {k: {warc: [0, 0, 0] for warc in warcs} for k in ("all", "fast", "slow")}
            for path in sorted({f for g in globs for d in base.glob(g) for f in jsonl_files(d)}):
                with gzip.open(path, "rt", encoding="utf-8") as fh:
                    docs = [json.loads(line) for line in fh if line.strip()]
                for d, n in zip(docs, count[stage in GPT2_STAGES]([d["text"] for d in docs])):
                    warc = int(re.search(r"shard_(\d+)\.warc\.gz", d["metadata"]["file_path"])[1])
                    slow = d["metadata"]["extract_s"] > FINEWEB_TIMEOUT
                    for k in ("all", "slow" if slow else "fast"):
                        c = counts[k][warc]
                        c[0] += 1
                        c[1] += n
                        c[2] += min(n, TOKEN_CAP)
            rows["metrics.csv"] += [[method, stage, warc, *c] for warc, c in counts["all"].items()]
            rows["metrics_1s.csv"] += [[method, stage, warc, *c] for warc, c in counts["fast"].items()]
            if stage == "extracted":
                rows["metrics.csv"] += [[method, "over_1s", warc, *c] for warc, c in counts["slow"].items()]
    for name, r in rows.items():
        out = args.work / "datatrove" / name
        with open(out, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["method", "stage", "warc", "docs", "tokens", "tokens_capped"], *r])
        print(f"wrote {out}")
    pools = {pool: {m: f"{m}/{folder}" for m in args.methods} for pool, folder in POOLS.items()}
    out = args.work / "datatrove" / "pools.json"
    out.write_text(json.dumps(pools, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd, help_ in (
        ("filter", "FineWeb stage 1: URL filter, extraction, language and quality filters"),
        ("dedup", "FineWeb MinHash deduplication of the stage-1 output"),
        ("fw2", "FineWeb-2 steps 2-6 on the stage-1 non-English docs"),
        ("metrics", "metrics.csv, metrics_1s.csv and pools.json"),
    ):
        q = sub.add_parser(cmd, help=help_)
        q.add_argument("work", type=Path)
        q.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
        q.add_argument("--workers", type=int, default=os.cpu_count())
    args = p.parse_args()
    {"filter": filter_, "dedup": dedup, "fw2": fw2, "metrics": metrics}[args.cmd](args)


if __name__ == "__main__":
    main()
