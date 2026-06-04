#!/usr/bin/env python3
"""SBC shard aggregator.

Reads all `records.jsonl` files under the given local or S3 prefix,
groups rank records by scalar name, computes the pooled normalised-rank
histogram, and reports per-scalar chi-squared uniformity p-values.

Usage:
    # Local (after `aws s3 sync ... /tmp/sbc/`):
    python3 scripts/sbc/aggregate.py /tmp/sbc/

    # Directly from S3:
    python3 scripts/sbc/aggregate.py s3://tkf-mixdom-gpu-618647024028/evolmoves/sbc/sbc-4leaf-k0.95/

The S3 form invokes `aws s3 sync` into a temp dir first; requires
`AWS_PROFILE=tkf-gpu` (or equivalent).

Output: human-readable per-scalar table to stdout; full JSON summary
to `aggregate-summary.json` in cwd (or `-o <path>` to override).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from collections import defaultdict


def chi2_cdf_upper(x: float, df: int) -> float:
    """Upper-tail chi-squared CDF via the regularised gamma function Q(df/2, x/2).

    Standard library doesn't include the regularised gamma directly,
    so we implement it via Lanczos+series.  Sufficient for SBC sizes
    (chi² < 100, df < 50).
    """
    if x <= 0:
        return 1.0
    if df <= 0:
        raise ValueError(f"df must be > 0, got {df}")
    a = df / 2.0
    z = x / 2.0
    # Use scipy if available for accuracy; otherwise a basic series.
    try:
        from scipy.special import gammaincc
        return float(gammaincc(a, z))
    except ImportError:
        pass
    # Fallback: incomplete gamma series Q(a, z) ≈ exp(-z) z^a / Γ(a+1) × series.
    # This converges slowly for large z; use the continued fraction for z > a+1.
    if z < a + 1:
        # Series form for the lower incomplete gamma P(a, z), then Q = 1 - P.
        term = 1.0 / a
        s = term
        for n in range(1, 200):
            term *= z / (a + n)
            s += term
            if abs(term) < abs(s) * 1e-14:
                break
        P = s * math.exp(-z + a * math.log(z) - math.lgamma(a))
        return max(0.0, 1.0 - P)
    else:
        # Continued fraction for Q(a, z).
        b = z + 1 - a
        c = 1e300
        d = 1.0 / b
        h = d
        for i in range(1, 200):
            an = -i * (i - a)
            b += 2
            d = an * d + b
            if abs(d) < 1e-300:
                d = 1e-300
            c = b + an / c
            if abs(c) < 1e-300:
                c = 1e-300
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < 1e-14:
                break
        return h * math.exp(-z + a * math.log(z) - math.lgamma(a))


def histogram(ranks, K):
    counts = [0] * K
    for r in ranks:
        b = int(r * K)
        if b < 0:
            b = 0
        if b >= K:
            b = K - 1
        counts[b] += 1
    return counts


def chi2_uniformity(counts):
    N = sum(counts)
    K = len(counts)
    expected = N / K
    return sum((c - expected) ** 2 / expected for c in counts)


def gather_records(root: Path):
    """Walk `root` for `records.jsonl` files; yield each parsed record."""
    for path in root.rglob("records.jsonl"):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    print(f"WARN: bad JSON in {path}: {line[:80]}", file=sys.stderr)


def s3_sync(s3_url: str, local_dir: Path):
    cmd = ["aws", "s3", "sync", s3_url, str(local_dir), "--no-progress"]
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", help="local directory or s3:// URL")
    p.add_argument("-K", "--bins", type=int, default=10,
                   help="histogram bins (default 10)")
    p.add_argument("-o", "--out", default="aggregate-summary.json",
                   help="JSON summary output path")
    args = p.parse_args()

    if args.source.startswith("s3://"):
        with tempfile.TemporaryDirectory() as td:
            local = Path(td)
            print(f"Syncing {args.source} -> {local}...", file=sys.stderr)
            s3_sync(args.source, local)
            do_aggregate(local, args.bins, args.out)
    else:
        do_aggregate(Path(args.source), args.bins, args.out)


def do_aggregate(root: Path, K: int, out_path: str):
    by_scalar = defaultdict(list)
    record_count = 0
    for rec in gather_records(root):
        record_count += 1
        s = rec["normalisedRank"]
        if s is None:
            continue
        by_scalar[rec["scalarName"]].append(s)

    print(f"# Aggregated {record_count} records from {root}")
    print(f"# {len(by_scalar)} scalars: {sorted(by_scalar)}")
    print("")
    summary = {"root": str(root), "K": K, "scalars": {}}
    print(f"{'scalar':<25s}  {'n':>5s}  {'chi2':>8s}  {'df':>2s}  {'p':>8s}  histogram")
    for name in sorted(by_scalar):
        ranks = by_scalar[name]
        n = len(ranks)
        counts = histogram(ranks, K)
        chi2 = chi2_uniformity(counts)
        df = K - 1
        p = chi2_cdf_upper(chi2, df) if n > 0 else float("nan")
        print(f"{name:<25s}  {n:>5d}  {chi2:>8.3f}  {df:>2d}  {p:>8.4f}  {counts}")
        summary["scalars"][name] = {"n": n, "chi2": chi2, "df": df, "p_upper": p, "counts": counts}

    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary written to {out_path}")


if __name__ == "__main__":
    main()
