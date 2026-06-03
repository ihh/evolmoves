#!/usr/bin/env python3
"""Extract per-rung swap-acceptance statistics from recovery-harness
snapshot files.  Usage:
    python3 extract-swap-stats.py <config_name> [<config_name> ...]

Looks for ${TMPDIR}/recovery-ckpt-<config_name>/r*-c*.ckpt.json files
(written by ts/replica-mcmc.ts:writeReplicaSnapshot via the recovery
harness with snapshotInterval set).  Aggregates swap counters across
all 8 chains within each replicate and reports per-pair acceptance.

Filed under benchmarks/ rather than experiments/ because it's a survey
analysis tool, not a debug probe.
"""
import json, os, glob, sys

base = os.environ.get('TMPDIR', '/tmp').rstrip('/')

def main(configs):
    for cfg in configs:
        d = f'{base}/recovery-ckpt-{cfg}'
        if not os.path.isdir(d):
            print(f'--- {cfg}: dir missing ({d}) ---')
            continue
        print(f'\n=== {cfg} ===')
        files = sorted(glob.glob(f'{d}/r*-c*.ckpt.json'))
        if not files:
            print('  (no snapshots)')
            continue
        by_rep = {}
        for f in files:
            try:
                snap = json.load(open(f))
            except Exception as e:
                print(f'  skip {os.path.basename(f)}: {e}')
                continue
            rep = int(os.path.basename(f).split('-')[0][1:])
            swap = snap.get('swapStats', [])
            if not swap:
                continue
            by_rep.setdefault(rep, []).append(swap)
        for rep in sorted(by_rep):
            pairs = {}
            for sw in by_rep[rep]:
                for s in sw:
                    i = s['i']
                    pairs.setdefault(i, [0, 0])
                    pairs[i][0] += s['accepted']
                    pairs[i][1] += s['proposed']
            rates = []
            for i in sorted(pairs):
                a, p = pairs[i]
                rate = a / p if p > 0 else float('nan')
                marker = ' (~ARR optimum)' if 0.20 <= rate <= 0.27 else ''
                rates.append(f'pair({i},{i+1}): {a}/{p}={rate:.3f}{marker}')
            print(f'  rep {rep}: ' + ' | '.join(rates))

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: extract-swap-stats.py <config_name> [<config_name> ...]')
        sys.exit(1)
    main(sys.argv[1:])
