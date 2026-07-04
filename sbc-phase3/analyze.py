#!/usr/bin/env python3
"""Quick per-scalar histogram + chi² from a streamed records.jsonl,
plus per-replicate signal-gap stats from the companion truths.jsonl
if present.

Usage: python3 analyze.py <path-to-records.jsonl> [K]"""
import json, sys, os
from collections import defaultdict
path = sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 5
truths_path = os.path.join(os.path.dirname(os.path.abspath(path)), 'truths.jsonl')
if os.path.exists(truths_path):
    gaps = []
    for line in open(truths_path):
        s = line.strip()
        if not s or s.startswith('#'): continue
        t = json.loads(s)
        if 'signalGap' in t: gaps.append(t['signalGap'])
    if gaps:
        gaps.sort()
        n = len(gaps)
        print(f'Signal gaps (truthLogL - nullLogL) across {n} truths:')
        print(f'  min  = {gaps[0]:>10.1f}    (saturated if << 0)')
        print(f'  p10  = {gaps[n//10]:>10.1f}')
        print(f'  med  = {gaps[n//2]:>10.1f}')
        print(f'  p90  = {gaps[(9*n)//10]:>10.1f}')
        print(f'  max  = {gaps[-1]:>10.1f}')
        n_low = sum(1 for g in gaps if g < 10)
        if n_low: print(f'  {n_low}/{n} reps have signalGap < 10 nats (potentially convergence-limited)')
        print()
ranks = defaultdict(list); seen=set()
for line in open(path):
    line=line.strip()
    if not line or line.startswith('#'): continue
    r=json.loads(line)
    key=(r['globalReplicate'], r['scalarName'])
    if key in seen: continue
    seen.add(key)
    if r.get('normalisedRank') is None: continue
    ranks[r['scalarName']].append(r['normalisedRank'])
def hist(vs):
    h=[0]*K
    for v in vs: h[min(K-1,max(0,int(v*K)))]+=1
    return h
def chi2(h): N=sum(h); e=N/K if N else 1; return sum((c-e)**2/e for c in h) if N else 0
print(f'{"scalar":<24} N    chi2(df={K-1})    histogram(K={K})')
print('-'*70)
for sc in sorted(ranks):
    h=hist(ranks[sc]); c=chi2(h)
    print(f'{sc:<24} {sum(h):<4} {c:>10.1f}    {h}')
