"""
Emit a 3-leaf marginal-likelihood fixture by enumerating every column-
token alignment for the tree shape ((A, B)P, C)R; , running
boss --loglike on each, and logSumExp-ing.

Inputs come via env vars:
    BOSS_BIN  Path to boss binary
    NEWICK    Newick string (must be ((A:tA,B:tB)P:tP,C:tC)R; shape)
    PARAMS    JSON string of params (boss --params format)
    SEQ_A,SEQ_B,SEQ_C   Leaf-residue strings (binary alphabet)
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


def enumerate_3leaf_alignments(seq_a, seq_b, seq_c):
    """Yield every column-token sequence consistent with the leaves.
    Each column has a non-empty subset of {A, B, C} present, with
    residues drawn in order from each leaf's sequence."""
    yield from _gen(seq_a, seq_b, seq_c, 0, 0, 0)


def _gen(sa, sb, sc, i, j, k):
    if i == len(sa) and j == len(sb) and k == len(sc):
        yield []
        return
    has_a = i < len(sa)
    has_b = j < len(sb)
    has_c = k < len(sc)
    # Try all 2^3 - 1 = 7 non-empty subsets of {A, B, C} that are
    # achievable from the current cursor.
    for mask in range(1, 8):
        use_a = bool(mask & 1) and has_a
        use_b = bool(mask & 2) and has_b
        use_c = bool(mask & 4) and has_c
        if (mask & 1) and not has_a: continue
        if (mask & 2) and not has_b: continue
        if (mask & 4) and not has_c: continue
        if not (use_a or use_b or use_c): continue
        token = _build_token(
            sa[i] if use_a else '',
            sb[j] if use_b else '',
            sc[k] if use_c else '',
        )
        for tail in _gen(
                sa, sb, sc,
                i + (1 if use_a else 0),
                j + (1 if use_b else 0),
                k + (1 if use_c else 0)):
            yield [token] + tail


def _build_token(a, b, c):
    """Boss column-token format for tree ((A,B)P, C)R:
        '{<a>:<b>}:<c>' if inner pair has any content, else ':<c>'.
    Empty residue characters become empty strings between/around colons.
    """
    if a == '' and b == '':
        return f':{c}'
    return f'{{{a}:{b}}}:{c}'


def boss_loglike(boss, newick, params_path, alignment):
    leaves_doc = {'name': 'leaves', 'sequence': alignment}
    with tempfile.NamedTemporaryFile(
            mode='w', suffix='.json', delete=False) as f:
        json.dump(leaves_doc, f)
        leaves_path = f.name
    try:
        # `--pair-sep ":" --pair-delim "{}"` reverts to the legacy
        # pair-token format used by older fixtures (`{a:b}:c`), so we
        # can re-bake against new boss versions whose default switched
        # to JSON-array-style tokens (`[a,b],c`) in commit 68dc504.
        proc = subprocess.run(
            [boss,
             '--pair-sep', ':',
             '--pair-delim', '{}',
             '--tkf92-root-binary-jc', '=>',
             '--begin',
             '--tkf92-branch-binary-jc',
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
    seq_a = os.environ['SEQ_A']
    seq_b = os.environ['SEQ_B']
    seq_c = os.environ['SEQ_C']

    with tempfile.NamedTemporaryFile(
            mode='w', suffix='.json', delete=False) as f:
        json.dump(params, f)
        params_path = f.name

    try:
        per_alignment = []
        alignments = list(enumerate_3leaf_alignments(seq_a, seq_b, seq_c))
        for n, align in enumerate(alignments):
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
        'tree_shape': '((A,B)P,C)R',
        'params': params,
        'leaves': ['A', 'B', 'C'],
        'leaf_alphabet': 'binary',
        'seq_A': seq_a,
        'seq_B': seq_b,
        'seq_C': seq_c,
        'leaf_lengths': {'A': len(seq_a), 'B': len(seq_b), 'C': len(seq_c)},
        'log_z': log_z,
        'per_alignment': per_alignment,
        'oracle': 'machine-boss',
        'oracle_version': bossv,
    }
    with open(out_path, 'w') as f:
        json.dump(fixture, f, indent=2, sort_keys=True)


if __name__ == '__main__':
    sys.exit(main())
