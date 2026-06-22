#!/usr/bin/env python3
"""Aggregate kernel-move-screen replicate logs (config x seeds) → ranked table.

Groups <FAM>.<config>.s<seed>.log by config, averages over seeds.  Primary
metric = mean WALL to reach the matched alignment-ESS target (lower = less
runtime = better), with std and the fraction of seeds that actually reached the
target.  Also reports mean alignment/topology/logL ESS, topology-move RF/s, and
per-1000s efficiencies, plus the per-move esjd/s breakdown (seed-summed) for the
fastest config.
"""
import sys, re, glob, os, statistics
from collections import defaultdict

OUT, FAM = sys.argv[1], sys.argv[2]
ESS = sys.argv[3] if len(sys.argv) > 3 else "?"
target = float(ESS) if ESS not in ("?", "") else None

def num(s):
    try: return float(s)
    except (TypeError, ValueError): return None
def last(p, t):
    m = re.findall(p, t); return m[-1] if m else None
def fmt(x, nd=1):
    return "NA" if x is None else f"{x:.{nd}f}"
MOVE_RE = re.compile(r'^\s{2}(\S.*?)\s{2,}(\d+)\s*/\s*(\d+)\s+\(([\d.]+)%\)\s+esjd/s=([\d.]+)(?:.*?RF/s=([\d.]+))?', re.MULTILINE)

byconfig = defaultdict(list)
for log in glob.glob(f"{OUT}/{FAM}.*.s*.log"):
    m = re.match(rf"{re.escape(FAM)}\.(.+)\.s(\d+)\.log$", os.path.basename(log))
    if m: byconfig[m.group(1)].append(log)

def ms(xs): return (statistics.mean(xs), statistics.pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)

rows = []
for cfg, logs in byconfig.items():
    walls, essA, essT, essL, rfs, reached = [], [], [], [], [], 0
    moves = defaultdict(lambda: [0, 0, 0.0, 0.0])  # acc, prop, esjd_sum, rf_sum
    for log in logs:
        t = open(log, errors='ignore').read()
        wf = log[:-4] + '.wall'
        w = num(open(wf).read().strip()) if os.path.exists(wf) else None
        eA = num(last(r'ESS \(alignment\)\s+([\d.]+)', t))
        eT = num(last(r'ESS \(topology\)\s+([\d.]+)', t))
        eL = num(last(r'ESS \(lugsail\)\s+([\d.]+)', t)) or num(last(r'ESS \(Geyer\)\s+([\d.]+)', t))
        if w is not None: walls.append(w)
        if eA is not None: essA.append(eA)
        if eT is not None: essT.append(eT)
        if eL is not None: essL.append(eL)
        rfs.append(sum(float(x) for x in re.findall(r'RF/s=([\d.]+)', t)))
        # reached the matched target ⇔ the run stopped on the ESS criterion (metric-agnostic)
        if re.search(r'stop reason: targetESS|reached target ESS', t): reached += 1
        for mv in MOVE_RE.findall(t):
            d = moves[mv[0].strip()]
            d[0] += int(mv[1]); d[1] += int(mv[2]); d[2] += float(mv[4]); d[3] += float(mv[5]) if mv[5] else 0.0
    mw, sw = ms(walls); maA, _ = ms(essA); maT, _ = ms(essT); maL, _ = ms(essL); mrf, _ = ms(rfs)
    n = len(logs)
    rows.append(dict(cfg=cfg, n=n, reached=reached, mw=mw, sw=sw, eA=maA, eT=maT, eL=maL, rf=mrf,
                     alnks=(maA/mw*1000 if maA and mw else None),
                     topoks=(maT/mw*1000 if maT and mw else None),
                     moves={k: (v[0], v[1], v[2]/n, v[3]/n) for k, v in moves.items()}))

# fastest-to-target first; configs that didn't always reach the target sink
rows.sort(key=lambda r: (r['reached'] < r['n'], r['mw'] if r['mw'] is not None else 9e9))
print(f"\n=== {FAM}  (matched alignESS≈{ESS}; ranked by mean WALL to reach it — lower = less runtime) ===")
hdr = (f"{'config':<11}{'seeds':>6}{'reach':>6}{'meanWall':>10}{'±sd':>7}"
       f"{'essAln':>8}{'essTopo':>8}{'essLogL':>8}{'topoRF/s':>9}{'alnESS/ks':>10}{'topoESS/ks':>11}")
print(hdr); print('-' * len(hdr))
for r in rows:
    print(f"{r['cfg']:<11}{r['n']:>6}{r['reached']:>6}{fmt(r['mw'],0):>10}{fmt(r['sw'],0):>7}"
          f"{fmt(r['eA']):>8}{fmt(r['eT']):>8}{fmt(r['eL']):>8}{fmt(r['rf'],2):>9}"
          f"{fmt(r['alnks']):>10}{fmt(r['topoks']):>11}")

if rows and rows[0]['moves']:
    top = rows[0]
    print(f"\n--- per-move (config '{top['cfg']}', seed-summed): acc% + esjd/s + RF/s ---")
    for mv, d in sorted(top['moves'].items(), key=lambda kv: -kv[1][2]):
        pct = 100.0 * d[0] / d[1] if d[1] else 0.0
        rf = f"  RF/s={d[3]:.3f}" if d[3] else ""
        print(f"  {mv:<38} {d[0]:>5}/{d[1]:<7} {pct:>5.1f}%  esjd/s={d[2]:.1f}{rf}")
