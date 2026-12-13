#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy==2.2.6", "pandas==2.3.3"]
# ///
"""Per-stage yields per 1,000 pages from a metrics.csv, with htmlsift's relative Δ and 95% CIs.

    uv run report.py WORK/datatrove/metrics.csv [--baseline trafilatura]

Prints the tables and writes them next to the CSV, as <name>.md. CIs come from bootstrap
replicates that resample WARCs with replacement.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "htmlsift"
METRICS = ("docs", "tokens", "tokens_capped")
PAGES_PER_WARC = 1500
REPLICATES = 5000


def delta(ours, theirs, idx):
    """'+x% [lo, hi]': relative difference of WARC sums, CI from the resampled WARC indices."""
    if theirs.sum() == 0:
        return "–"
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = ours[idx].sum(1) / theirs[idx].sum(1) - 1
    lo, hi = np.nanpercentile(np.where(np.isfinite(boot), boot, np.nan), [2.5, 97.5])
    return f"{ours.sum() / theirs.sum() - 1:+.1%} [{lo:+.1%}, {hi:+.1%}]"


def report(df, baseline, title):
    """The markdown report for one metrics.csv."""
    warcs = sorted(df.warc.unique())
    pages = PAGES_PER_WARC * len(warcs)
    others = [m for m in df.method.unique() if m != TARGET]
    if TARGET not in set(df.method) or not others:
        raise SystemExit(f"need {TARGET} and at least one other method")
    if baseline in others:
        others.insert(0, others.pop(others.index(baseline)))
    idx = np.random.default_rng(0).integers(0, len(warcs), (REPLICATES, len(warcs)))
    lines = [f"# {title}", "",
             f"{pages:,} pages ({len(warcs)} WARC{'s' * (len(warcs) > 1)}). Values per 1,000 pages. Δ is {TARGET} relative "
             f"to each method, with a 95% CI from {REPLICATES:,} bootstrap replicates over WARCs.", ""]
    for stage in df.stage.unique():
        sub = df[df.stage == stage]
        cols = [c for c in METRICS if sub[c].notna().any()]
        per = {m: sub[sub.method == m].groupby("warc")[cols].sum().reindex(warcs, fill_value=0)
               for m in [TARGET, *others]}
        lines += [f"## {stage}", "", "| | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for m, t in per.items():
            vals = [f"{t[c].sum() * 1000 / pages:,.{1 if c == 'docs' else 0}f}" for c in cols]
            lines.append(f"| {m} | " + " | ".join(vals) + " |")
        for m in others:
            vals = [delta(per[TARGET][c].to_numpy(float), per[m][c].to_numpy(float), idx) for c in cols]
            lines.append(f"| Δ vs {m} | " + " | ".join(vals) + " |")
        lines.append("")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("csv", type=Path, help="WORK/<framework>/metrics.csv")
    p.add_argument("--baseline", default="trafilatura", help="first comparison column (default trafilatura)")
    args = p.parse_args()
    df = pd.read_csv(args.csv)
    md = report(df, args.baseline, f"{args.csv.parent.name} {args.csv.stem}")
    print(md)
    args.csv.with_suffix(".md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
