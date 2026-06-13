#!/usr/bin/env python3
"""By-reference-set summary of a BAliBASE campaign results.tsv.

Reports mean accuracy (SPS = sum-of-pairs / pair recall, TCS = total-column
recall; full-length and core-block) for the three methods — the TCS-objective
MEA consensus, the SPS-objective MEA consensus, and the MUSCLE baseline —
grouped by BAliBASE reference set (RV11/12/20/30/40/50) and overall.

Usage: summarize.py results.tsv
"""
import sys

COLS = {  # name -> column index in results.tsv
    'tcs_fSPS': 9,  'tcs_fTCS': 10, 'tcs_cSPS': 11, 'tcs_cTCS': 12,
    'sps_fSPS': 13, 'sps_fTCS': 14, 'sps_cSPS': 15, 'sps_cTCS': 16,
    'mus_fSPS': 17, 'mus_fTCS': 18, 'mus_cSPS': 19, 'mus_cTCS': 20,
}
METHODS = [('TCS-MEA', 'tcs'), ('SPS-MEA', 'sps'), ('MUSCLE', 'mus')]

def fnum(x):
    try:
        return float(x)
    except (ValueError, TypeError):
        return None

def main():
    path = sys.argv[1]
    rows = []
    with open(path) as fh:
        header = next(fh, None)
        for line in fh:
            f = line.rstrip('\n').split('\t')
            if len(f) <= max(COLS.values()):
                continue
            if f[3] != 'OK':           # status column
                continue
            rows.append(f)

    # group rows by reference set ("BB11..." -> "RV11")
    groups = {}
    for f in rows:
        fam = f[0]
        rv = 'RV' + fam[2:4] if fam.startswith('BB') and len(fam) >= 4 else 'other'
        groups.setdefault(rv, []).append(f)

    def block(label, rs):
        n = len(rs)
        print(f"\n=== {label}  (n={n} OK families) ===")
        print(f"  {'method':8s}  {'fSPS':>6s} {'fTCS':>6s} {'cSPS':>6s} {'cTCS':>6s}")
        for mname, pre in METHODS:
            cells = []
            for metric in ('fSPS', 'fTCS', 'cSPS', 'cTCS'):
                vals = [fnum(f[COLS[f'{pre}_{metric}']]) for f in rs]
                vals = [v for v in vals if v is not None]
                cells.append(f"{sum(vals)/len(vals):.4f}" if vals else "  -   ")
            print(f"  {mname:8s}  {cells[0]:>6s} {cells[1]:>6s} {cells[2]:>6s} {cells[3]:>6s}")

    print(f"BAliBASE campaign summary — {len(rows)} OK families")
    print("SPS = pair recall, TCS = column recall; f = full-length, c = core blocks.")
    for rv in sorted(groups):
        block(rv, groups[rv])
    block('OVERALL', rows)

if __name__ == '__main__':
    main()
