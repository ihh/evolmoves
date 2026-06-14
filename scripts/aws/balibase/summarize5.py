#!/usr/bin/env python3
"""5-method by-reference-set summary of a BAliBASE campaign.

Extends summarize.py (the 3-method MUSCLE / TCS-MEA / SPS-MEA report baked into
the campaign's results.tsv) with the two methods the cloud run captured but did
NOT score inline:

  * warm-init    — EvolMoves' sequence-annealing warm start (warm/<F>.stk),
                   the MCMC starting alignment, modelled on FSA/AMAP.
  * FSA-on-trace — FSA sequence-annealing run on the trace-implied posterior
                   pairwise residue-alignment marginals (consensus-alignment
                   --method fsa), i.e. FSA used as an MCMC consensus.

The two extra methods are scored post-hoc with the same `score-msa` (full +
core) the campaign used, producing space-separated "<F> fSPS fTCS cSPS cTCS"
score files (dashes where unscorable).

Accuracy is reported on the MATCHED subset — families OK in results.tsv AND
fully scored by all five methods — so every column is over the same families.
Families dropped for incompleteness are listed.

Usage: summarize5.py results.tsv warm.scores fsa.scores
  results.tsv  campaign table (header + per-family rows; status col = OK/…)
  warm.scores  "<F> fSPS fTCS cSPS cTCS" per line (EvolMoves warm-init)
  fsa.scores   "<F> fSPS fTCS cSPS cTCS" per line (FSA-on-trace consensus)
"""
import sys

# results.tsv column indices for the three inline-scored methods.
RES_COLS = {
    'tcs': (9, 10, 11, 12),    # MCMC + TCS-MEA   (fSPS fTCS cSPS cTCS)
    'sps': (13, 14, 15, 16),   # MCMC + SPS-MEA
    'mus': (17, 18, 19, 20),   # MUSCLE baseline
}
METRICS = ('fSPS', 'fTCS', 'cSPS', 'cTCS')
# Display order + labels.
METHODS = [
    ('MUSCLE',        'mus'),
    ('EM warm-init',  'warm'),
    ('EM MCMC+TCS',   'tcs'),
    ('EM MCMC+SPS',   'sps'),
    ('EM MCMC+FSA',   'fsa'),
]


def fnum(x):
    try:
        return float(x)
    except (ValueError, TypeError):
        return None


def load_scores(path):
    """'<F> a b c d' -> {F: (a,b,c,d)} with floats or None."""
    out = {}
    with open(path) as fh:
        for line in fh:
            p = line.split()
            if len(p) >= 5:
                out[p[0]] = tuple(fnum(x) for x in p[1:5])
    return out


def main():
    res_path, warm_path, fsa_path = sys.argv[1], sys.argv[2], sys.argv[3]
    warm = load_scores(warm_path)
    fsa = load_scores(fsa_path)

    # Read results.tsv -> per-family 4-tuples for mus/tcs/sps (OK rows only).
    fams = {}
    with open(res_path) as fh:
        next(fh, None)  # header
        for line in fh:
            f = line.rstrip('\n').split('\t')
            if len(f) <= max(c for cols in RES_COLS.values() for c in cols):
                continue
            if f[3] != 'OK':
                continue
            fam = f[0]
            rec = {}
            for key, cols in RES_COLS.items():
                rec[key] = tuple(fnum(f[c]) for c in cols)
            rec['warm'] = warm.get(fam, (None,) * 4)
            rec['fsa'] = fsa.get(fam, (None,) * 4)
            fams[fam] = rec

    def complete(rec):
        return all(all(v is not None for v in rec[key]) for _, key in METHODS)

    matched = {f: r for f, r in fams.items() if complete(r)}
    dropped = sorted(set(fams) - set(matched))

    groups = {}
    for fam, rec in matched.items():
        rv = 'RV' + fam[2:4] if fam.startswith('BB') and len(fam) >= 4 else 'other'
        groups.setdefault(rv, []).append(rec)

    def block(label, recs):
        n = len(recs)
        print(f"\n=== {label}  (n={n}) ===")
        print(f"  {'method':13s}  {'fSPS':>6s} {'fTCS':>6s} {'cSPS':>6s} {'cTCS':>6s}")
        for mname, key in METHODS:
            cells = []
            for mi in range(4):
                vals = [rec[key][mi] for rec in recs]
                cells.append(f"{sum(vals)/len(vals):.4f}" if vals else "  -   ")
            print(f"  {mname:13s}  {cells[0]:>6s} {cells[1]:>6s} {cells[2]:>6s} {cells[3]:>6s}")

    print(f"BAliBASE 5-method summary — {len(matched)}/{len(fams)} OK families "
          f"fully scored by all 5 methods.")
    print("SPS = pair recall, TCS = column recall; f = full-length, c = core blocks.")
    for rv in sorted(groups):
        block(rv, groups[rv])
    block('OVERALL', list(matched.values()))
    if dropped:
        print(f"\nDropped {len(dropped)} OK families missing >=1 method's score: "
              + ", ".join(dropped))


if __name__ == '__main__':
    main()
