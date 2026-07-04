#!/usr/bin/env python3
"""Aggregate R=910 SBC results: per-scalar histogram + chi^2."""
import json, sys, glob, os
from collections import defaultdict

ranks = defaultdict(list)   # scalar -> [normalisedRank, ...]
truth = defaultdict(list)   # scalar -> [(truth, normalisedRank), ...]
seen = set()

for f in sorted(glob.glob("/Users/yam/evolmoves/sbc-R910-results/shard-*/*/records.jsonl")):
    with open(f) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"): continue
            r = json.loads(line)
            key = (r["globalReplicate"], r["scalarName"])
            if key in seen: continue
            seen.add(key)
            ranks[r["scalarName"]].append(r["normalisedRank"])
            truth[r["scalarName"]].append((r["truth"], r["normalisedRank"]))

K = 10  # bins
def histogram(vs):
    h = [0]*K
    for v in vs:
        b = min(K-1, max(0, int(v*K)))
        h[b] += 1
    return h

def chi2(h):
    N = sum(h); e = N/K
    return sum((c-e)**2/e for c in h)

print(f"{'scalar':<24} N    chi2(df=9)    histogram")
print("-"*80)
for sc in sorted(ranks):
    h = histogram(ranks[sc])
    c = chi2(h)
    print(f"{sc:<24} {sum(h):<4} {c:>10.1f}    {h}")
