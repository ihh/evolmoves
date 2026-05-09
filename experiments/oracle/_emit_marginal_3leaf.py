"""
Emit a 3-leaf marginal-likelihood fixture by enumerating every column-
token alignment for the tree shape ((A, B)P, C)R; and computing each
alignment's log-probability via the in-tree exact-LSE Python Forward
(_phylo_ref.column_constrained_forward).

The boss machine JSON is read from `MACHINE` (the boss-emitted phylo
machine, baked once by regenerate.sh's raw-machine step).  This
replaces the per-alignment `boss --loglike` subprocess loop, which was
slower (process launch per call) AND used boss's lookup-table
log-sum-exp (~5e-5 noise floor on the per-alignment log_p values).

Inputs come via env vars:
    MACHINE   Path to boss-emitted machine JSON (raw composed machine).
    NEWICK    Newick string (must be ((A:tA,B:tB)P:tP,C:tC)R; shape).
    PARAMS    JSON string of params (boss --params format).
    SEQ_A,SEQ_B,SEQ_C   Leaf-residue strings (binary alphabet).
    NAME      Case name to embed in the fixture.
    BOSSV     boss revision string (recorded in fixture metadata).
    OUT       Output JSON path.
"""

import json
import math
import os
import sys

from _phylo_ref import (
    compile_machine, column_constrained_forward_compiled,
)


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


def logsumexp(values):
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return float('-inf')
    m = max(finite)
    return m + math.log(sum(math.exp(v - m) for v in finite))


def main():
    machine_path = os.environ['MACHINE']
    newick = os.environ['NEWICK']
    params = json.loads(os.environ['PARAMS'])
    name = os.environ['NAME']
    bossv = os.environ['BOSSV']
    out_path = os.environ['OUT']
    seq_a = os.environ['SEQ_A']
    seq_b = os.environ['SEQ_B']
    seq_c = os.environ['SEQ_C']

    with open(machine_path) as f:
        machine = json.load(f)
    compiled = compile_machine(machine, params)
    leaves = [list(seq_a), list(seq_b), list(seq_c)]

    per_alignment = []
    for align in enumerate_3leaf_alignments(seq_a, seq_b, seq_c):
        log_p = column_constrained_forward_compiled(compiled, leaves, align)
        per_alignment.append({'alignment': align, 'log_p': log_p})
    log_z = logsumexp([entry['log_p'] for entry in per_alignment])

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
        'oracle': 'evolmoves-phylo-ref',
        'oracle_version': bossv,
    }
    with open(out_path, 'w') as f:
        json.dump(fixture, f, indent=2, sort_keys=True)


if __name__ == '__main__':
    sys.exit(main())
