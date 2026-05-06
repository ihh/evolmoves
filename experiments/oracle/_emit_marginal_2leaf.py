"""
Emit a 2-leaf marginal-likelihood fixture by enumerating every column-
token alignment of the leaves, running boss --loglike on each, and
logSumExp-ing.

Inputs come via env vars:
    BOSS_BIN  Path to boss binary
    NEWICK    Newick string for a 2-leaf tree (A and B)
    PARAMS    JSON string of params (boss --params format)
    LEN_A     Length of leaf A (unary alphabet, so just an integer)
    LEN_B     Length of leaf B
    NAME      Case name to embed in the fixture
    BOSSV     boss revision string
    OUT       Output JSON path
"""

import json
import math
import os
import subprocess
import sys
import tempfile


def enumerate_unary_alignments(a, b):
    """Yield each column-token list (alignment) for unary leaves of
    length a and b.  Each column token is one of:
       'X:X'   match (one residue from each leaf)
       'X:'    A-only insertion
       ':X'    B-only insertion
    The total number of alignments is C(a + b, a) * (no — see below).

    For unary leaves, an alignment is a sequence of these three column
    types where #('X:X') + #('X:') = a and #('X:X') + #(':X') = b.
    Equivalently: pick #matches k in [0, min(a,b)], then pick an
    ordering of (k matches, a-k A-only, b-k B-only) columns.
    """
    from math import comb
    for k in range(min(a, b) + 1):
        n_match, n_a_only, n_b_only = k, a - k, b - k
        # Generate all distinct orderings of these column types.
        yield from _orderings(n_match, n_a_only, n_b_only)


def _orderings(n_m, n_a, n_b):
    """All distinct orderings of n_m 'X:X', n_a 'X:', n_b ':X' tokens."""
    if n_m == 0 and n_a == 0 and n_b == 0:
        yield []
        return
    if n_m > 0:
        for tail in _orderings(n_m - 1, n_a, n_b):
            yield ['X:X'] + tail
    if n_a > 0:
        for tail in _orderings(n_m, n_a - 1, n_b):
            yield ['X:'] + tail
    if n_b > 0:
        for tail in _orderings(n_m, n_a, n_b - 1):
            yield [':X'] + tail


def boss_loglike(boss, newick, params_path, alignment):
    """Run boss --loglike for the given alignment column-token list.
    Returns log P(alignment | tree, params).
    """
    leaves_doc = {'name': 'leaves', 'sequence': alignment}
    with tempfile.NamedTemporaryFile(
            mode='w', suffix='.json', delete=False) as f:
        json.dump(leaves_doc, f)
        leaves_path = f.name
    try:
        proc = subprocess.run(
            [boss,
             '--tkf92-root-unary-id', '=>',
             '--begin',
             '--tkf92-branch-unary-id',
             '--phylo-tree-string', newick,
             '--end',
             '--params', params_path,
             '--evaluate',
             '--output-json', leaves_path,
             '--loglike'],
            capture_output=True, text=True, check=True,
        )
    finally:
        os.unlink(leaves_path)
    out = proc.stdout.strip().splitlines()[-1]
    parsed = json.loads(out)
    log_p_str = str(parsed[0][2])
    if log_p_str == '-Infinity':
        return float('-inf')
    if log_p_str == 'Infinity':
        return float('inf')
    return float(log_p_str)


def logsumexp(values):
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return float('-inf')
    m = max(finite)
    return m + math.log(sum(math.exp(v - m) for v in finite))


def main():
    boss = os.environ['BOSS_BIN']
    newick = os.environ['NEWICK']
    params = json.loads(os.environ['PARAMS'])
    len_a = int(os.environ['LEN_A'])
    len_b = int(os.environ['LEN_B'])
    name = os.environ['NAME']
    bossv = os.environ['BOSSV']
    out_path = os.environ['OUT']

    with tempfile.NamedTemporaryFile(
            mode='w', suffix='.json', delete=False) as f:
        json.dump(params, f)
        params_path = f.name

    try:
        per_alignment = []
        alignments = list(enumerate_unary_alignments(len_a, len_b))
        for align in alignments:
            log_p = boss_loglike(boss, newick, params_path, align)
            per_alignment.append({
                'alignment': align,
                'log_p': log_p,
            })
        log_z = logsumexp([entry['log_p'] for entry in per_alignment])
    finally:
        os.unlink(params_path)

    fixture = {
        'name': name,
        'newick': newick,
        'params': params,
        'leaf_lengths': {'A': len_a, 'B': len_b},
        'leaf_alphabet': 'unary',
        'leaf_seq_template': 'X',
        'log_z': log_z,
        'per_alignment': per_alignment,
        'oracle': 'machine-boss',
        'oracle_version': bossv,
        'boss_command': (
            "boss --tkf92-root-unary-id '=>' --begin "
            "--tkf92-branch-unary-id "
            f"--phylo-tree-string '{newick}' --end "
            "--params <params> --evaluate --output-json <leaves> --loglike"
        ),
    }
    with open(out_path, 'w') as f:
        json.dump(fixture, f, indent=2, sort_keys=True)


if __name__ == '__main__':
    sys.exit(main())
