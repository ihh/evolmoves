#!/usr/bin/env python3
"""Parse kernel-move-screen logs → ranked efficiency table.

Per config: wall, alignment/topology/logL ESS, distinct topologies, and total
topology RF/s (sum of per-move RF/s = topology-mixing rate).  Efficiency =
ESS per kilosecond of wall (higher = better).  Also dumps the per-move esjd/s +
RF/s breakdown for the most alignment-efficient config.
"""
import sys, re, glob, os

OUT, FAM = sys.argv[1], sys.argv[2]
ESS = sys.argv[3] if len(sys.argv) > 3 else "?"

def num(s):
    try: return float(s)
    except (TypeError, ValueError): return None
def fmt(x, nd=1):
    return "NA" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))

def last(pat, txt):
    m = re.findall(pat, txt)
    return m[-1] if m else None

# per-move acceptance line:  <name>  <acc> /  <prop>  (<pct>%)  esjd/s=<e>  [RF/s=<r> (<n> topo-Δ)]
MOVE_RE = re.compile(r'^\s{2}(\S.*?)\s{2,}(\d+)\s*/\s*(\d+)\s+\(([\d.]+)%\)\s+esjd/s=([\d.]+)(?:.*?RF/s=([\d.]+))?', re.MULTILINE)

rows = []
for log in sorted(glob.glob(f"{OUT}/{FAM}.*.log")):
    name = os.path.basename(log)[len(FAM)+1:-4]
    if name == "warm":
        continue
    txt = open(log, errors='ignore').read()
    wallf = log[:-4] + '.wall'
    wall = num(open(wallf).read().strip()) if os.path.exists(wallf) else None
    essAln = num(last(r'ESS \(alignment\)\s+([\d.]+)', txt))
    essTopo = num(last(r'ESS \(topology\)\s+([\d.]+)', txt))
    nTopo = last(r'\((\d+) distinct topolog', txt)
    essLog = num(last(r'ESS \(lugsail\)\s+([\d.]+)', txt)) or num(last(r'ESS \(Geyer\)\s+([\d.]+)', txt))
    rfs = [float(x) for x in re.findall(r'RF/s=([\d.]+)', txt)]
    totalRF = sum(rfs) if rfs else 0.0
    moves = MOVE_RE.findall(txt)  # last accept-report wins via dict
    movemap = {m[0].strip(): dict(acc=int(m[1]), prop=int(m[2]), pct=float(m[3]),
                                  esjd=float(m[4]), rf=float(m[5]) if m[5] else 0.0)
               for m in moves}
    rows.append(dict(name=name, wall=wall, essAln=essAln, essTopo=essTopo, essLog=essLog,
                     nTopo=nTopo, totalRF=totalRF, moves=movemap))

for r in rows:
    r['aln_ks'] = (r['essAln']/r['wall']*1000) if r['essAln'] and r['wall'] else None
    r['topo_ks'] = (r['essTopo']/r['wall']*1000) if r['essTopo'] and r['wall'] else None

rows.sort(key=lambda r: -(r['aln_ks'] or 0))
print(f"\n=== {FAM}  (target alignESS≈{ESS}; ranked by alignESS per 1000s — higher = more efficient) ===")
hdr = (f"{'config':<11}{'wall_s':>8}{'essAln':>8}{'essTopo':>8}{'essLogL':>8}"
       f"{'nTopo':>6}{'topoRF/s':>9}{'alnESS/ks':>10}{'topoESS/ks':>11}")
print(hdr); print('-'*len(hdr))
for r in rows:
    print(f"{r['name']:<11}{fmt(r['wall'],0):>8}{fmt(r['essAln']):>8}{fmt(r['essTopo']):>8}"
          f"{fmt(r['essLog']):>8}{str(r['nTopo'] or 'NA'):>6}{fmt(r['totalRF'],2):>9}"
          f"{fmt(r['aln_ks']):>10}{fmt(r['topo_ks']):>11}")

# per-move breakdown for the top alignment-efficient config
if rows and rows[0]['moves']:
    top = rows[0]
    print(f"\n--- per-move (config '{top['name']}'): acc% and esjd/s + RF/s (topology movers) ---")
    for mv, d in sorted(top['moves'].items(), key=lambda kv: -kv[1]['esjd']):
        rf = f"  RF/s={d['rf']:.3f}" if d['rf'] else ""
        print(f"  {mv:<38} {d['acc']:>5}/{d['prop']:<6} {d['pct']:>5.1f}%  esjd/s={d['esjd']:.2f}{rf}")
