# evaluators

External quality classifiers for the two pools of final docs each pipeline writes. The same
scripts score both frameworks; they read only the pipeline's output files and do not use the
classifier wrappers that datatrove or NeMo Curator ship.

```bash
uv run evaluators/english.py WORK/<framework> [--limit N] [--batch-size B]       # english pool
uv run evaluators/multilingual.py WORK/<framework> [--limit N] [--batch-size B]  # non_english pool
```

`<framework>` is `datatrove` or `curator`. Each script reads `WORK/<framework>/pools.json`, scores
every method listed for its pool and writes `WORK/<framework>/eval/<pool>/`:

- `scores.jsonl.gz`: one line per doc: `method`, `id`, `warc`, `language`, `tokens`, `tokens_capped`,
  the raw scores and the pass flags;
- `metrics.csv`: `method,stage,warc,docs,tokens,tokens_capped`, one row per method × stage × WARC
  (zeros included), the same format as the pipelines' `metrics.csv`, so `report.py` reads it as is.

`--limit N` scores only the first N docs per method, for testing. Both scripts use a GPU if one is
available, else the CPU; full pools need a GPU.

## english.py

| stage | model (pinned revision) | usage | pass |
|---|---|---|---|
| `dclm` | [`mlfoundations/fasttext-oh-eli5`](https://huggingface.co/mlfoundations/fasttext-oh-eli5) @ `cd8b714`, `openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train.bin` | fastText on the text stripped and with its lines joined by spaces, as DCLM's own classifier code; score P(`__label__hq`) | ≥ 0.018112 (DCLM-Baseline's threshold) |
| `edu3` | [`HuggingFaceFW/fineweb-edu-classifier`](https://huggingface.co/HuggingFaceFW/fineweb-edu-classifier) @ `284663c` | as the model card: tokenizer truncation (first 512 tokens), regression logit, fp32 | `int(round(clip(score, 0, 5))) >= 3` |
| `dclm+edu3` | | | both |

`pool` counts every doc in the pool.

## multilingual.py

| stage | model (pinned revision) | usage | pass |
|---|---|---|---|
| `hq_plus` | [`epfml/FineWeb2-HQ-Plus-Classifier`](https://huggingface.co/epfml/FineWeb2-HQ-Plus-Classifier) @ `bf13b1a`, `model.pt` | MLP head on the mean-pooled last hidden state of [`FacebookAI/xlm-roberta-base`](https://huggingface.co/FacebookAI/xlm-roberta-base) @ `e73636d`, first 512 tokens, as the model card; sigmoid | ≥ 0.5 |
| `medu3` | [`epfml/FineWeb2-HQ-PlusPlus-Classifier`](https://huggingface.co/epfml/FineWeb2-HQ-PlusPlus-Classifier) @ `d664558`, `mfwedu.pt` | MLP head on the mean-pooled last hidden state of [`jhu-clsp/mmBERT-base`](https://huggingface.co/jhu-clsp/mmBERT-base) @ `c595503`, up to 8,192 tokens, as the model card; regression score | `int(round(clip(score, 0, 5))) >= 3` |
| `mdclm` | same, `mdclm.pt` | same embeddings; sigmoid | ≥ 0.5 |
| `mdclm+medu3` | | | both |
| `all3` | | | `hq_plus`, `medu3` and `mdclm` |

Mean pooling is over all tokens, special tokens included. The encoders run in bf16 on GPUs with
native bf16 (Ampere or newer) and in fp32 elsewhere (T4, CPU); the heads run in fp32. Docs are
batched by length, longest first, with the batch size capped by the attention matrix (length²).

## Token counting

`tokens` is the doc's full length, `tokens_capped` the same capped at 8,192 per doc:

- English: GPT-2 (`tiktoken` `gpt2`, `encode_ordinary`);
- non-English: XLM-R (`FacebookAI/xlm-roberta-base` @ `e73636d`, no special tokens, no truncation).

The units differ on purpose. The comparison is the relative Δ between two extractors on the same
pages, so within a language the tokenizer cancels out of it. The `non_english` pool mixes many
languages; GPT-2's English vocabulary would split some scripts into far more tokens than others and
so weight those languages up, while a multilingual tokenizer keeps the languages' weights fair.
The pipelines count their stages the same way, so pool totals match the pipelines' last stage.

## Caveats

- FineWeb2-HQ-Plus scores very short texts at about 1.0, so `hq_plus` can favour an extractor
  that leaves short fragments.
- No source states the context length the FineWeb2-HQ-PlusPlus heads were trained on. The
  evaluator embeds up to mmBERT's 8,192 tokens, as the model card's example does.
- The pools are defined differently in each framework: datatrove splits English with fastText
  `lid.176` and the non-English languages with GlotLID; Curator uses the language its extraction
  step sets (pycld2). Compare htmlsift-vs-baseline deltas within one framework only, not across frameworks.
