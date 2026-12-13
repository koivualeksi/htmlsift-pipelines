# loader

Rebuilds the fixed Common Crawl sample that both pipelines read.

## The sample

30,000 pages: 1,500 WARC records from each of 20 WARCs of the `CC-MAIN-2026-43` crawl.
Records are copied byte for byte from Common Crawl into `WORK/sample/shard_XX.warc.gz`,
where `XX` is the WARC index (00-19) in `warcs.tsv`.

## How it was drawn

- The 20 WARCs were drawn with a fixed seed from the crawl's `warc.paths.gz`.
- In each WARC, the HTTP 200 responses were put in a random order, fixed by a seed and the WARC's name.
- The first 1,500 records that datatrove's `WarcReader` record decoding and `URLFilter` accept were kept.

`records.tsv` is the frozen result of that draw: one row per record with the WARC index,
byte offset, length, SHA-256 and `WARC-Record-ID`. `warcs.tsv` maps each WARC index to
its Common Crawl path. The loader only replays this list; it does not redraw.

## Run

```bash
uv run loader.py sample --out WORK               # all 20 WARCs
uv run loader.py sample --out WORK --warcs 2     # quick mode: first 2 WARCs, 3,000 pages
```

Each WARC is downloaded whole from `data.commoncrawl.org` (about 1 GB each, so about 20 GB
for the full sample) into `WORK/warcs/`, or `--warc-dir` if given. Finished WARCs are kept,
so an interrupted run resumes where it stopped.

## Verification

Every record is hashed with SHA-256 and checked against `records.tsv`. A shard is written
only if all 1,500 of its records match; the run ends with
`all shards match the published sample` and exit code 0, or reports the mismatches and exits 1.
