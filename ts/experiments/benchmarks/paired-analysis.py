#!/usr/bin/env python3
"""Paired-statistics analysis of recovery harness runs.

Designed for survey configs that share `seedBase` so each replicate
indexes the same truth — the paired-difference test is then the cleanest
way to compare kernels.  Avoids the false comfort of comparing
independent SEs when the data is paired.

Usage:
    python3 paired-analysis.py <output_file> <configA_name> <configB_name>

Where `output_file` is the recovery harness stdout (typically the bash
bg-task output file).  `configA_name` and `configB_name` are the JSON
config names without the `.json` extension — the script greps for the
"=== <name> ===" section delimiters.

Reports for the paired scalars {pTopo, pTopo_T, pTopo_D}:
  - per-rep differences d_i = B_i − A_i (filtered to has_signal)
  - mean_diff ± SE_diff (paired SE, not naïve)
  - 95% bootstrap CI
  - Wilcoxon signed-rank p-value (two-sided, non-parametric)
  - paired t-test p-value (assumes normality; reported for cross-check)

Filed under benchmarks/ because it's a survey analysis tool, not a
debugging probe.
"""
import sys, re, math
import random

SIGNAL_THRESH = 15.0  # mean_len threshold for has_signal subset

def parse_section(text, name):
    """Returns list of per-rep dicts with mean_len, pTopo, pTopo_T, pTopo_D."""
    marker = f'=========== {name} ==========='
    if marker not in text:
        raise ValueError(f'Config {name!r} not found in output')
    section = text.split(marker, 1)[1]
    # End at next === marker or end of file.
    section = section.split('\n===========', 1)[0]
    rows = []
    # Match per-rep data rows: rep | mean_len | T/D | n | pTopo | pTopo_T | pTopo_D | ...
    row_re = re.compile(
        r'^\s*(\d+)\s*\|\s*([\d.NaN]+)\s*\|\s*\d+/\s*\d+\s*\|\s*\d+\s*\|'
        r'\s*([\d.NaN]+)\s*\|\s*([\d.NaN]+)\s*\|\s*([\d.NaN]+)'
    )
    for line in section.splitlines():
        m = row_re.match(line)
        if m:
            rep, mlen, pt, ptT, ptD = m.groups()
            rows.append({
                'rep': int(rep),
                'mean_len': float(mlen) if mlen != 'NaN' else float('nan'),
                'pTopo': float(pt) if pt != 'NaN' else float('nan'),
                'pTopo_T': float(ptT) if ptT != 'NaN' else float('nan'),
                'pTopo_D': float(ptD) if ptD != 'NaN' else float('nan'),
            })
    return rows

def paired_t(diffs):
    n = len(diffs)
    if n < 2:
        return float('nan'), float('nan'), float('nan')
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    sd = math.sqrt(var)
    se = sd / math.sqrt(n)
    t_stat = mean / se if se > 0 else float('nan')
    # Approximate two-sided p via normal CDF (n is small but this gives
    # a ballpark — use Wilcoxon for the actual non-parametric p).
    p = 2 * (1 - normal_cdf(abs(t_stat))) if not math.isnan(t_stat) else float('nan')
    return mean, se, p

def normal_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))

def wilcoxon_signed_rank(diffs):
    """Two-sided Wilcoxon signed-rank p-value via exact enumeration for
       n ≤ 12 (enough for our use cases)."""
    # Drop zeros.
    nz = [d for d in diffs if d != 0]
    n = len(nz)
    if n == 0:
        return 1.0
    if n > 14:
        return float('nan')  # Would need normal approximation; skip for now.
    abs_d = sorted([abs(d) for d in nz])
    rank = {a: i + 1 for i, a in enumerate(abs_d)}  # Naïve ranks (ties not handled).
    w_obs = sum(rank[abs(d)] for d in nz if d > 0)
    # Exact null distribution: each of 2^n sign assignments equally likely.
    count_ge = 0
    total_n = 1 << n
    for mask in range(total_n):
        w = 0
        for i in range(n):
            if mask & (1 << i):
                w += i + 1
        if w >= w_obs:
            count_ge += 1
    p_one_side = count_ge / total_n
    return min(2 * min(p_one_side, 1 - p_one_side + count_ge / total_n), 1.0)

def bootstrap_ci(diffs, n_boot=10000, alpha=0.05, seed=0):
    if not diffs:
        return float('nan'), float('nan')
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(alpha / 2 * n_boot)]
    hi = means[int((1 - alpha / 2) * n_boot) - 1]
    return lo, hi

def main(argv):
    if len(argv) < 4:
        print('Usage: paired-analysis.py <output_file> <configA_name> <configB_name>')
        sys.exit(1)
    out_file, name_a, name_b = argv[1], argv[2], argv[3]
    with open(out_file) as f:
        text = f.read()
    rows_a = parse_section(text, name_a)
    rows_b = parse_section(text, name_b)
    if not rows_a or not rows_b:
        print(f'No rows parsed; check config names')
        sys.exit(1)
    if len(rows_a) != len(rows_b):
        print(f'Mismatched rep counts: A={len(rows_a)} B={len(rows_b)}')
        sys.exit(1)
    by_rep_a = {r['rep']: r for r in rows_a}
    by_rep_b = {r['rep']: r for r in rows_b}
    paired = []
    for rep in sorted(by_rep_a):
        if rep in by_rep_b:
            paired.append((by_rep_a[rep], by_rep_b[rep]))
    print(f'\nPaired analysis: B = {name_b}  vs  A = {name_a}')
    print(f'                 (B − A; positive means B better)')
    print(f'                 n_paired = {len(paired)}')
    print()
    for scalar in ['pTopo', 'pTopo_T', 'pTopo_D']:
        for filt_label, filt_fn in [
            ('all reps', lambda a, b: True),
            ('has_signal (mean_len ≥ 15)', lambda a, b: a['mean_len'] >= SIGNAL_THRESH and b['mean_len'] >= SIGNAL_THRESH),
        ]:
            diffs = [b[scalar] - a[scalar] for a, b in paired if filt_fn(a, b) and not math.isnan(a[scalar]) and not math.isnan(b[scalar])]
            mean_a = sum(a[scalar] for a, b in paired if filt_fn(a, b)) / max(1, sum(1 for a, b in paired if filt_fn(a, b)))
            mean_b = sum(b[scalar] for a, b in paired if filt_fn(a, b)) / max(1, sum(1 for a, b in paired if filt_fn(a, b)))
            n = len(diffs)
            if n == 0:
                continue
            mean, se, p_t = paired_t(diffs)
            lo, hi = bootstrap_ci(diffs)
            p_w = wilcoxon_signed_rank(diffs)
            ratio = (mean_b / mean_a) if mean_a > 1e-12 else float('inf')
            print(f'  {scalar} ({filt_label}, n={n}):')
            print(f'    mean_A={mean_a:.4f}  mean_B={mean_b:.4f}  ratio={ratio:.2f}x')
            print(f'    Δ = {mean:+.4f} ± {se:.4f} (paired SE)')
            print(f'    95% bootstrap CI for Δ: [{lo:+.4f}, {hi:+.4f}]')
            print(f'    paired-t p (approx) = {p_t:.3f}')
            print(f'    Wilcoxon p (two-sided) = {p_w:.3f}')
            print()

if __name__ == '__main__':
    main(sys.argv)
