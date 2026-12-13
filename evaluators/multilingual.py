#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "huggingface-hub==2.7.0",
#     "numpy==2.5.5",
#     "tokenizers==0.23.3",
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
"""FineWeb2-HQ-Plus and FineWeb2-HQ-PlusPlus quality scores for the non-English pool of a pipeline run.

    uv run evaluators/multilingual.py WORK/<framework> [--limit N] [--batch-size B]

Reads the `non_english` pool of WORK/<framework>/pools.json and writes
WORK/<framework>/eval/non_english/scores.jsonl.gz and metrics.csv.
"""

import argparse
import csv
import gzip
import json
import re
from itertools import islice
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from transformers import AutoModel, AutoTokenizer

POOL = "non_english"
XLMR, XLMR_REVISION = "FacebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"
MMBERT, MMBERT_REVISION = "jhu-clsp/mmBERT-base", "c5955035435e2bf121cde7f3c8863ef52ff35d82"
PLUS, PLUS_REVISION = "epfml/FineWeb2-HQ-Plus-Classifier", "bf13b1ac9448e874d0eb545891a58524d3f9afd1"
PLUSPLUS, PLUSPLUS_REVISION = "epfml/FineWeb2-HQ-PlusPlus-Classifier", "d66455806e468f9fb71a54fca4f980eac3e6e723"
XLMR_MAX_LENGTH = 512
MMBERT_MAX_LENGTH = 8192
TOKEN_CAP = 8192
STAGES = {"pool": (), "hq_plus": ("hq_plus_pass",), "medu3": ("medu3_pass",), "mdclm": ("mdclm_pass",),
          "mdclm+medu3": ("mdclm_pass", "medu3_pass"), "all3": ("hq_plus_pass", "medu3_pass", "mdclm_pass")}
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


class Encoder:
    """Mean-pooled last hidden states of an encoder, over all tokens including the special ones.
    bfloat16 on GPUs with native support, else float32."""

    def __init__(self, name, revision, max_length, device):
        native_bf16 = device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
        dtype = torch.bfloat16 if native_bf16 else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        self.model = AutoModel.from_pretrained(name, revision=revision, dtype=dtype).to(device).eval()
        self.max_length = max_length

    def __call__(self, texts, batch_size):
        """One embedding per text (first max_length tokens). Longest first, so memory limits show at once;
        a batch holds at most batch_size docs and batch_size x 512² attention cells."""
        ids = self.tokenizer(texts, truncation=True, max_length=self.max_length)["input_ids"]
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]), reverse=True)
        out = torch.empty(len(ids), self.model.config.hidden_size)
        batch = []
        for i in order + [None]:
            if batch and (i is None or len(batch) == batch_size
                          or (len(batch) + 1) * len(ids[batch[0]]) ** 2 > batch_size * 512 ** 2):
                inputs = self.tokenizer.pad({"input_ids": [ids[j] for j in batch]}, return_tensors="pt")
                inputs = inputs.to(self.model.device)
                with torch.inference_mode():
                    hidden = self.model(**inputs).last_hidden_state.float()
                mask = inputs["attention_mask"].unsqueeze(-1).float()
                out[batch] = ((hidden * mask).sum(1) / mask.sum(1)).cpu()
                batch = []
            batch.append(i)
        return out


def load_head(repo, revision, filename, *layers):
    """An MLP head with the authors' `classifier` Sequential layout, weights from the Hub."""
    head = torch.nn.Module()
    head.classifier = torch.nn.Sequential(*layers)
    path = hf_hub_download(repo, filename, revision=revision)
    head.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return head.eval().classifier


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("work", type=Path, help="WORK/<framework>")
    p.add_argument("--limit", type=int, default=None, help="first N docs per method (for testing)")
    p.add_argument("--batch-size", type=int, default=32, help="encoder batch size (default 32)")
    args = p.parse_args()

    pools = json.loads((args.work / "pools.json").read_text(encoding="utf-8"))[POOL]
    sample_dir = args.work.resolve().parent / "sample"
    warcs = sorted(int(WARC.search(p.name)[1]) for p in sample_dir.glob("shard_*.warc.gz"))
    if not warcs:
        raise FileNotFoundError(f"no shard_*.warc.gz files in {sample_dir}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    counter = Tokenizer.from_pretrained(XLMR, revision=XLMR_REVISION)
    counter.no_truncation()
    counter.no_padding()
    xlmr = Encoder(XLMR, XLMR_REVISION, XLMR_MAX_LENGTH, device)
    mmbert = Encoder(MMBERT, MMBERT_REVISION, MMBERT_MAX_LENGTH, device)
    linear, relu = torch.nn.Linear, torch.nn.ReLU
    plus = load_head(PLUS, PLUS_REVISION, "model.pt", linear(768, 256), relu(), torch.nn.Dropout(0.2), linear(256, 1))
    medu, mdclm = (load_head(PLUSPLUS, PLUSPLUS_REVISION, f, linear(768, 3072), relu(), linear(3072, 3072), relu(),
                             linear(3072, 1)) for f in ("mfwedu.pt", "mdclm.pt"))

    out = args.work / "eval" / POOL
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with gzip.open(out / "scores.jsonl.gz", "wt", encoding="utf-8") as fh:
        for method, folder in pools.items():
            docs = list(islice(read_docs(args.work / folder), args.limit))
            texts = [d["text"] for d in docs]
            print(f"{method}: {len(docs):,} docs on {device}", flush=True)
            if not docs:
                rows += [[method, stage, warc, 0, 0, 0] for stage in STAGES for warc in warcs]
                continue
            lengths = [len(e.ids) for e in counter.encode_batch(texts, add_special_tokens=False)]
            x, m = xlmr(texts, args.batch_size), mmbert(texts, args.batch_size)
            with torch.inference_mode():
                scores = zip(torch.sigmoid(plus(x)).squeeze(-1).tolist(), medu(m).squeeze(-1).tolist(),
                             torch.sigmoid(mdclm(m)).squeeze(-1).tolist())
            records = []
            for doc, n, (hq_plus, medu_raw, mdclm_p) in zip(docs, lengths, scores):
                doc_id, warc, language = doc_fields(doc)
                medu_int = int(round(max(0, min(medu_raw, 5))))
                r = {"method": method, "id": doc_id, "warc": warc, "language": language,
                     "tokens": n, "tokens_capped": min(n, TOKEN_CAP),
                     "hq_plus_score": hq_plus, "medu_score": medu_raw, "medu_int_score": medu_int,
                     "mdclm_score": mdclm_p, "hq_plus_pass": hq_plus >= 0.5, "medu3_pass": medu_int >= 3,
                     "mdclm_pass": mdclm_p >= 0.5}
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
