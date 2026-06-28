#!/usr/bin/env python
"""Dump golden (fixture, params, log_Z_forward) vectors from the MixDom JAX reference for the
EvolMoves TypeScript parity test (P0 of doc/proposals/mixdom-phylohmm-target.md).

The JAX implementation in ~/tkf-mixdom is the numerical ORACLE for the TS port of the O(L^2)
partition Forward.  This script loads the trained plain-d3f1 checkpoint, runs the reference forward
on a handful of small fixtures, and serialises everything the TS test needs (tree, leaf residues,
the EXACT per-node presence profile the JAX used, the d3f1 model params, and the gold
`log_Z_forward`) to f64.

CRITICAL (verifier-caught — do not regress):
  * run with the uv venv:  /home/yam/tkf-mixdom/python/.venv/bin/python
  * JAX_ENABLE_X64=1 MUST be set, else JAX silently truncates to f32 and the gold is wrong
    (-45.188194188 f32  vs  -45.188194714767285 f64).
  * parse_newick lives in tkfmixdom.jax.util.io (NOT partition_recon).

Per-domain Q is built by the reference as build_Q_from_S_pi(S_exch[n], pi[n]) = raw S[a,b]*pi[b]
(reversible, NO unit-rate normalisation) — the TS port must build Q the same way and SKIP EvolMoves's
default unit-rate normalisation for these matrices (cf. parametric-rate-matrix-unit-normalize).

Usage:
  JAX_ENABLE_X64=1 /home/yam/tkf-mixdom/python/.venv/bin/python scripts/mixdom-oracle-dump.py \
      > ts/__tests__/__data__/mixdom-oracle.json
"""
import os
os.environ.setdefault('JAX_ENABLE_X64', '1')
import json
import sys
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)

from tkfmixdom.jax.util.io import parse_newick
from tkfmixdom.jax.tree.partition_recon import build_inputs, PartitionReconModel
from tkfmixdom.jax.tree.partition_recon_jax import partition_recon_forward_backward_jax
from tkfmixdom.jax.distill.maraschino import load_params

CKPT = '/home/yam/tkf-mixdom/python/pfam/svi_bw_d3f1_postfix_best_val.npz'
GAP = -1  # gap marker in aligned leaf int sequences

# Small fixtures with NAMED internal nodes (so presence keys map cleanly to the TS tree).  Gap
# patterns chosen to exercise: a leaf-only deletion run (f1 col 3-5); a 2-leaf insertion+deletion
# mix (f2); a column where an internal branch is UNTOUCHED, both endpoints absent (f3 col 4, the
# last-touched-carry path).
FIXTURES = [
    {
        'name': '3leaf-7col',
        'newick': '((A:0.1,B:0.2)X:0.15,C:0.3)R;',
        'leaf_seqs': {
            'A': [0, 1, 2, 3, GAP, GAP, 4],
            'B': [0, 1, 2, 3, 5, 6, 4],
            'C': [0, 1, 2, GAP, GAP, GAP, 4],
        },
    },
    {
        'name': '2leaf-5col',
        'newick': '(A:0.25,B:0.4)R;',
        'leaf_seqs': {
            'A': [7, 8, GAP, 9, 2],
            'B': [7, 8, 10, GAP, 2],
        },
    },
    {
        'name': '4leaf-untouched-internal',
        'newick': '((A:0.12,B:0.18)X:0.2,(C:0.15,D:0.25)Y:0.22)R;',
        'leaf_seqs': {
            # col 4: present only in {A,B} ⇒ branch R-Y and its subtree are untouched there.
            'A': [0, 1, 2, 3, 11, 4],
            'B': [0, 1, 2, 3, 12, 4],
            'C': [0, 1, 2, GAP, GAP, 4],
            'D': [0, 1, 2, GAP, GAP, 4],
        },
    },
]


def main():
    raw = load_params(CKPT)
    p, n_dom, n_class = raw if isinstance(raw, tuple) else (raw, None, None)
    p = {k: np.asarray(v) for k, v in p.items() if isinstance(p[k], (np.ndarray, float, int))
         or hasattr(p[k], 'shape')}
    lam0 = float(np.asarray(p['lam0'])); mu0 = float(np.asarray(p['mu0']))
    model = {
        'checkpoint': CKPT,
        'n_dom': int(n_dom) if n_dom is not None else int(np.asarray(p['v']).shape[0]),
        'n_frag': int(np.asarray(p['frag_weights']).shape[1]),
        'kappa_main': lam0 / mu0,
        'lam0': lam0, 'mu0': mu0,
        'dom_weights': np.asarray(p['v']).tolist(),         # v[n], Σ=1
        'dom_ins': np.asarray(p['lam']).tolist(),           # per-domain TKF λ
        'dom_del': np.asarray(p['mu']).tolist(),            # per-domain TKF μ
        'dom_r': np.asarray(p['r']).tolist(),               # per-domain TKF92 frag extension
        'ext_matrix': np.asarray(p['ext_matrix']).tolist(), # (N,F,F)
        'frag_weights': np.asarray(p['frag_weights']).tolist(),  # (N,F)
        'S_exch': np.asarray(p['S_exch']).tolist(),         # (N,20,20) exchangeabilities
        'pi': np.asarray(p['pi']).tolist(),                 # (N,20) per-domain eqm
        # Q[n] = build_Q_from_S_pi(S_exch[n], pi[n]) = S[a,b]*pi[b] off-diag, NO unit-rate normalise.
        'q_construction': 'Q[a,b]=S_exch[a,b]*pi[b] (a!=b); diag=-rowsum; NO unit-rate normalisation',
    }

    jmodel = PartitionReconModel.from_mixdom_checkpoint(CKPT)
    fixtures_out = []
    for fx in FIXTURES:
        tree = parse_newick(fx['newick'])
        leaf = {k: np.array(v, dtype=np.int32) for k, v in fx['leaf_seqs'].items()}
        inputs = build_inputs(tree, leaf)
        res = partition_recon_forward_backward_jax(inputs, jmodel)
        gold = float(res.log_Z_forward)
        presence = {name: np.asarray(arr).astype(int).tolist()
                    for name, arr in inputs.presence.items()}
        fixtures_out.append({
            'name': fx['name'],
            'newick': fx['newick'],
            'L': len(next(iter(fx['leaf_seqs'].values()))),
            'alphabet_size': int(np.asarray(p['pi']).shape[1]),
            'leaf_seqs': fx['leaf_seqs'],          # -1 = gap
            'presence': presence,                  # ALL nodes (leaves + internals), per column
            'gold_log_Z_forward': gold,
        })
        print(f"[oracle] {fx['name']}: log_Z_forward = {gold!r}", file=sys.stderr)

    out = {
        '_comment': 'MixDom JAX-oracle golden vectors for the TS O(L^2) partition Forward parity '
                    'test. Generated by scripts/mixdom-oracle-dump.py (JAX f64). Do not hand-edit.',
        'model': model,
        'fixtures': fixtures_out,
    }
    json.dump(out, sys.stdout, indent=1)


if __name__ == '__main__':
    main()
