"""
Emit a 2-leaf marginal-likelihood fixture by enumerating every column-
token alignment of the leaves, running boss --loglike on each, and
logSumExp-ing.

Inputs come via env vars:
    BOSS_BIN    Path to boss binary
    NEWICK      Newick string for a 2-leaf tree (A and B)
    PARAMS      JSON string of params (boss --params format)
    NAME        Case name to embed in the fixture
    BOSSV       boss revision string
    OUT         Output JSON path
    ALPHABET    'unary' | 'binary' | 'dna' (selects boss preset family)
    SEQ_A       Leaf A residues (concatenated string; ignored for unary
                where LEN_A is used instead)
    SEQ_B       Leaf B residues (concatenated string; ignored for unary
                where LEN_B is used instead)
    LEN_A       Unary-only: length of leaf A
    LEN_B       Unary-only: length of leaf B
"""

import json
import math
import os
import subprocess
import sys
import tempfile


def enumerate_alignments(seq_a, seq_b):
    """Yield each column-token list (alignment) consistent with the
    given leaf residue strings.  Each column token has the form
    `<a-residue>:<b-residue>` with `<x-residue>` either a single
    alphabet character or empty (for a gap on that leaf).  Three
    column types: 'a:b' (match), 'a:' (A-only), ':b' (B-only).
    """
    yield from _gen(seq_a, seq_b, 0, 0)


def _gen(seq_a, seq_b, i, j):
    if i == len(seq_a) and j == len(seq_b):
        yield []
        return
    if i < len(seq_a) and j < len(seq_b):
        for tail in _gen(seq_a, seq_b, i + 1, j + 1):
            yield [f'{seq_a[i]}:{seq_b[j]}'] + tail
    if i < len(seq_a):
        for tail in _gen(seq_a, seq_b, i + 1, j):
            yield [f'{seq_a[i]}:'] + tail
    if j < len(seq_b):
        for tail in _gen(seq_a, seq_b, i, j + 1):
            yield [f':{seq_b[j]}'] + tail


ALPHABET_PRESETS = {
    'unary':  ('--tkf92-root-unary-id',  '--tkf92-branch-unary-id'),
    'binary': ('--tkf92-root-binary-jc', '--tkf92-branch-binary-jc'),
    'dna':    ('--tkf92-root-dna-jc',    '--tkf92-branch-dna-jc'),
}


def boss_loglike(boss, newick, params_path, alignment, alphabet):
    """Run boss --loglike for the given alignment column-token list.
    Returns log P(alignment | tree, params).
    """
    root_flag, branch_flag = ALPHABET_PRESETS[alphabet]
    leaves_doc = {'name': 'leaves', 'sequence': alignment}
    with tempfile.NamedTemporaryFile(
            mode='w', suffix='.json', delete=False) as f:
        json.dump(leaves_doc, f)
        leaves_path = f.name
    try:
        # `--pair-sep ":" --pair-delim "{}"` reverts to the legacy
        # pair-token format (`{a:b}:c`).  See _emit_marginal_3leaf.py
        # for the rationale (boss commit 68dc504 changed the default).
        proc = subprocess.run(
            [boss,
             '--pair-sep', ':',
             '--pair-delim', '{}',
             root_flag, '=>',
             '--begin',
             branch_flag,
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
    name = os.environ['NAME']
    bossv = os.environ['BOSSV']
    out_path = os.environ['OUT']
    alphabet = os.environ.get('ALPHABET', 'unary')

    if alphabet == 'unary':
        len_a = int(os.environ['LEN_A'])
        len_b = int(os.environ['LEN_B'])
        seq_a = 'X' * len_a
        seq_b = 'X' * len_b
    else:
        seq_a = os.environ['SEQ_A']
        seq_b = os.environ['SEQ_B']
        len_a = len(seq_a)
        len_b = len(seq_b)

    root_flag, branch_flag = ALPHABET_PRESETS[alphabet]

    with tempfile.NamedTemporaryFile(
            mode='w', suffix='.json', delete=False) as f:
        json.dump(params, f)
        params_path = f.name

    try:
        per_alignment = []
        alignments = list(enumerate_alignments(seq_a, seq_b))
        for align in alignments:
            log_p = boss_loglike(
                boss, newick, params_path, align, alphabet,
            )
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
        'leaf_alphabet': alphabet,
        'seq_A': seq_a,
        'seq_B': seq_b,
        'log_z': log_z,
        'per_alignment': per_alignment,
        'oracle': 'machine-boss',
        'oracle_version': bossv,
        'boss_command': (
            f"boss {root_flag} '=>' --begin "
            f"{branch_flag} "
            f"--phylo-tree-string '{newick}' --end "
            "--params <params> --evaluate --output-json <leaves> --loglike"
        ),
    }
    with open(out_path, 'w') as f:
        json.dump(fixture, f, indent=2, sort_keys=True)


if __name__ == '__main__':
    sys.exit(main())
