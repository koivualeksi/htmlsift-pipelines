#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""The htmlsift-pipelines sample: 30,000 Common Crawl pages from CC-MAIN-2026-43.

    uv run loader.py sample --out WORK               # all 20 WARCs, ~20 GB
    uv run loader.py sample --out WORK --warcs 2     # quick check, ~2 GB

Writes <out>/sample/shard_XX.warc.gz: the 1,500 listed records of WARC XX, byte for byte
as Common Crawl serves them, in sample order. Every record is checked against records.tsv
(WARC index, byte offset, length, SHA-256, WARC-Record-ID); warcs.tsv maps the WARC index
to its Common Crawl path. Both files are kept next to this script.
"""

import argparse
import hashlib
import http.client
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE_URL = "https://data.commoncrawl.org/"
USER_AGENT = "htmlsift-pipelines/1.0"
PAGES_PER_WARC = 1500

HERE = Path(__file__).parent
with open(HERE / "warcs.tsv", encoding="utf-8") as _f:
    WARCS = tuple(line.rstrip("\n").split("\t")[1] for line in list(_f)[1:])


def _download(warc_path, warc_dir, retries=8):
    """The whole WARC into warc_dir unless already there; resumes after a dropped connection."""
    dest = warc_dir / Path(warc_path).name
    if dest.exists():
        return dest
    tmp = dest.with_name(dest.name + ".part")
    attempt = 0
    while True:
        done = tmp.stat().st_size if tmp.exists() else 0
        headers = {"User-Agent": USER_AGENT}
        if done:
            headers["Range"] = f"bytes={done}-"
        try:
            req = urllib.request.Request(BASE_URL + warc_path, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "ab" if r.status == 206 else "wb") as f:
                total = int(r.headers["Content-Range"].rsplit("/", 1)[1] if r.status == 206
                            else r.headers["Content-Length"])
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            if tmp.stat().st_size != total:  # a clean early close is not an error in http.client
                raise ConnectionError(f"short read: {tmp.stat().st_size} of {total} bytes")
            tmp.replace(dest)
            return dest
        except (OSError, http.client.HTTPException) as e:
            code = getattr(e, "code", None)
            if code == 416 and done and e.headers.get("Content-Range", "").endswith(f"/{done}"):
                tmp.replace(dest)  # the .part file was already complete
                return dest
            if code == 403:
                raise SystemExit("data.commoncrawl.org answered 403: it blocks clients that send too "
                                 "many requests. Wait a while, then run again; finished WARCs are kept.")
            if tmp.exists() and tmp.stat().st_size > done:
                attempt = 0
            if code is not None and code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                raise
            time.sleep(min(120, 2 ** (attempt + 2) + random.random()))
            attempt += 1


def _records(path):
    """records.tsv rows grouped by WARC index: [(offset, length, sha256), ...]."""
    rows = [[] for _ in WARCS]
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            i, offset, length, sha, _ = line.rstrip("\n").split("\t")
            rows[int(i)].append((int(offset), int(length), sha))
    return rows


def sample_one(i, rows, warc_dir, out):
    """Download WARC i and cut its listed records into shard i; True if every record matches."""
    t, path = time.time(), _download(WARCS[i], warc_dir)
    shard = out / f"shard_{i:02d}.warc.gz"
    tmp = out / (shard.name + ".part")
    bad = 0
    with open(path, "rb") as src, open(tmp, "wb") as dst:
        for offset, length, sha in rows:
            src.seek(offset)
            raw = src.read(length)
            bad += hashlib.sha256(raw).hexdigest() != sha
            dst.write(raw)
    good = len(rows) == PAGES_PER_WARC and bad == 0
    if good:
        tmp.replace(shard)
    else:
        tmp.unlink(missing_ok=True)
        shard.unlink(missing_ok=True)
    print(f"shard {i:02d}: {len(rows)} records, {bad} mismatched, {time.time() - t:.0f} s, "
          f"{'OK' if good else 'MISMATCH'}", flush=True)
    return good


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample", help="rebuild the 30,000-page sample")
    s.add_argument("--out", type=Path, required=True, help="work directory")
    s.add_argument("--warcs", type=int, default=len(WARCS), choices=range(1, len(WARCS) + 1),
                   metavar="N", help="only the first N WARCs (default: all 20)")
    s.add_argument("--warc-dir", type=Path, help="WARC cache (default: <out>/warcs)")
    s.add_argument("--records", type=Path, default=HERE / "records.tsv",
                   help="record list (default: records.tsv next to this script)")
    s.add_argument("--jobs", type=int, default=4, help="WARCs processed in parallel (default 4)")
    args = p.parse_args()
    out, warc_dir, n = args.out / "sample", args.warc_dir or args.out / "warcs", args.warcs
    out.mkdir(parents=True, exist_ok=True)
    warc_dir.mkdir(parents=True, exist_ok=True)
    rows = _records(args.records)
    with ThreadPoolExecutor(args.jobs) as pool:
        ok = all(list(pool.map(sample_one, range(n), rows, [warc_dir] * n, [out] * n)))  # every shard runs
    print("all shards match the published sample" if ok else "MISMATCH: see above")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
