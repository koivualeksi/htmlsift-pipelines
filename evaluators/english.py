#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "fasttext-numpy2-wheel==0.9.2",
#     "huggingface-hub==2.7.0",
#     "numpy==2.5.5",
#     "tiktoken==0.12.0",
#     "torch==2.14.1",  # CUDA 12 build, so it runs on CUDA 12 and 13 drivers
#     "transformers==5.25.1",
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
"""DCLM and FineWeb-Edu quality scores for the English pool of a pipeline run.

    uv run evaluators/english.py WORK/<framework> [--limit N] [--batch-size B]

Reads the `english` pool of WORK/<framework>/pools.json and writes
WORK/<framework>/eval/english/scores.jsonl.gz and metrics.csv.
"""

import argparse
import csv
import gzip
import json
import re
from itertools import islice
from pathlib import Path

POOL = "english"
DCLM_REPO, DCLM_REVISION = "mlfoundations/fasttext-oh-eli5", "cd8b714a90f2dbcd3b02cf5fc972e5d7c7f4f107"
DCLM_FILE = "openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train.bin"
DCLM_THRESHOLD = 0.018112
EDU_MODEL, EDU_REVISION = "HuggingFaceFW/fineweb-edu-classifier", "284663cbb2dabf9bda30d8f8cc49601251ee1631"
EDU_THRESHOLD = 3
TOKEN_CAP = 8192
STAGES = {"pool": (), "dclm": ("dclm_pass",), "edu3": ("edu3_pass",), "dclm+edu3": ("dclm_pass", "edu3_pass")}
WARC = re.compile(r"shard_(\d+)\.warc\.gz")


def read_docs(folder):
    """Docs from every *.jsonl / *.jsonl.gz file under folder, in sorted path order."""
    paths = sorted(p for p in folder.rglob("*") if p.is_file() and p.name.endswith((".jsonl", ".jsonl.gz")))
    for path in paths:
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as fh:
            yield from (json.loads(line) for line in fh if line.strip())


def doc_fields(doc):
    """id, WARC and language of a datatrove or Curator doc."""
    meta = doc.get("metadata", {})
    source = meta["file_path"] if "file_path" in meta else doc["source_id"]
    language = "_".join(filter(None, (meta.get("language"), meta.get("language_script")))) or doc.get("language")
    return doc["id"] if "id" in doc else doc["warc_id"], int(WARC.search(source)[1]), language


def dclm_score(model, text):
    """P(hq) from the DCLM fastText classifier, preprocessed as in DCLM's own enricher."""
    labels, probs = model.predict(" ".join(text.strip().splitlines()))
    return float(1 - probs[0] if labels[0] == "__label__cc" else probs[0])


def edu_scores(tokenizer, model, texts, batch_size):
    """Raw FineWeb-Edu scores, batched over texts sorted by length."""
    import torch

    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    scores = [0.0] * len(texts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        inputs = tokenizer([texts[i] for i in idx], return_tensors="pt", padding="longest", truncation=True)
        with torch.inference_mode():
            logits = model(**inputs.to(model.device)).logits.squeeze(-1).float().cpu().tolist()
        for i, score in zip(idx, logits):
            scores[i] = score
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("work", type=Path, help="WORK/<framework>")
    p.add_argument("--limit", type=int, default=None, help="first N docs per method (for testing)")
    p.add_argument("--batch-size", type=int, default=64, help="FineWeb-Edu batch size (default 64)")
    args = p.parse_args()

    import fasttext
    import tiktoken
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    pools = json.loads((args.work / "pools.json").read_text(encoding="utf-8"))[POOL]
    sample_dir = args.work.resolve().parent / "sample"
    warcs = sorted(int(WARC.search(p.name)[1]) for p in sample_dir.glob("shard_*.warc.gz"))
    if not warcs:
        raise FileNotFoundError(f"no shard_*.warc.gz files in {sample_dir}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = tiktoken.get_encoding("gpt2")
    dclm = fasttext.load_model(hf_hub_download(DCLM_REPO, DCLM_FILE, revision=DCLM_REVISION))
    tokenizer = AutoTokenizer.from_pretrained(EDU_MODEL, revision=EDU_REVISION)
    edu = AutoModelForSequenceClassification.from_pretrained(EDU_MODEL, revision=EDU_REVISION).to(device).eval()

    out = args.work / "eval" / POOL
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with gzip.open(out / "scores.jsonl.gz", "wt", encoding="utf-8") as fh:
        for method, folder in pools.items():
            docs = list(islice(read_docs(args.work / folder), args.limit))
            texts = [d["text"] for d in docs]
            print(f"{method}: {len(docs):,} docs on {device}", flush=True)
            records = []
            for doc, ids, edu_raw in zip(docs, enc.encode_ordinary_batch(texts),
                                         edu_scores(tokenizer, edu, texts, args.batch_size)):
                doc_id, warc, language = doc_fields(doc)
                dclm_hq = dclm_score(dclm, doc["text"])
                edu_int = int(round(max(0, min(edu_raw, 5))))
                r = {"method": method, "id": doc_id, "warc": warc, "language": language,
                     "tokens": len(ids), "tokens_capped": min(len(ids), TOKEN_CAP),
                     "dclm_hq": dclm_hq, "edu_score": edu_raw, "edu_int_score": edu_int,
                     "dclm_pass": dclm_hq >= DCLM_THRESHOLD, "edu3_pass": edu_int >= EDU_THRESHOLD}
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                records.append(r)
            for stage, flags in STAGES.items():
                counts = {warc: [0, 0, 0] for warc in warcs}
                for r in records:
                    if all(r[f] for f in flags):
                        c = counts[r["warc"]]
                        c[0] += 1
                        c[1] += r["tokens"]
                        c[2] += r["tokens_capped"]
                rows += [[method, stage, warc, *c] for warc, c in counts.items()]
    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["method", "stage", "warc", "docs", "tokens", "tokens_capped"], *rows])
    print(f"wrote {out / 'scores.jsonl.gz'} and {out / 'metrics.csv'}")


if __name__ == "__main__":
    main()
