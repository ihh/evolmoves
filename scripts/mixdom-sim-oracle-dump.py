#!/usr/bin/env python
"""Dump SIMULATOR-produced MixDom golden fixtures for the EvolMoves generative cross-check (#242).

Unlike scripts/mixdom-oracle-dump.py (hand-typed alignments → recon), this SIMULATES histories under
the d3f1 model with the fixed hierarchical Gillespie simulator (~/tkf-mixdom `assemble_mixdom_columns`,
which emits columns in GENERATIVE CHAIN ORDER), then runs the reconstruction Forward on the resulting
chain-order MSA.  This validates, end to end, that EvolMoves' `mixdomColumnOrder` composer reproduces
the generative chain order (the ψ-driven order) AND that the TS forward matches the JAX recon on it.

Shared model (no mapping ambiguity): the recon uses `PartitionReconModel.from_mixdom_checkpoint`; the
simulator is fed a params dict converted from the SAME checkpoint, with the d3f1 per-domain Q expressed
as N classes (domain d → class d, classdist = δ).  The converter is asserted exactly consistent with
the recon (max|sim class_Q − recon.Q| ~ 1e-15) before any fixture is emitted.

Run (uv venv, JAX_ENABLE_X64 — both mandatory, else f32):
  JAX_ENABLE_X64=1 /home/yam/tkf-mixdom/python/.venv/bin/python scripts/mixdom-sim-oracle-dump.py \
      > ts/__tests__/__data__/mixdom-sim-oracle.json
"""
import os
os.environ.setdefault('JAX_ENABLE_X64', '1')
import json
import sys
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)

from tkfmixdom.jax.distill.maraschino import load_params
from tkfmixdom.jax.util.io import parse_newick
from tkfmixdom.jax.tree.partition_recon import build_inputs, PartitionReconModel
from tkfmixdom.jax.tree.partition_recon_jax import partition_recon_forward_backward_jax
from tkfmixdom.jax.simulate.mixdom_gillespie import (
    simulate_mixdom_tree_gillespie, assemble_mixdom_columns, _normalize_mixdom_params)

CKPT = '/home/yam/tkf-mixdom/python/pfam/svi_bw_d3f1_postfix_best_val.npz'
GAP = -1

# Trees written with children in LEAF-LABEL order (so the simulator's newick-preorder cross-branch
# tie-break coincides with EvolMoves' canonical least-leaf-label preorder).  Each (newick, seed,
# root_dom_count) is chosen to yield a non-trivial alignment (indels + >=2 domain blocks).
SIM_CASES = [
    ('((A:0.3,B:0.3)X:0.2,C:0.5)R;', 0, 2),
    ('((A:0.3,B:0.3)X:0.2,C:0.5)R;', 4, 3),
    ('(A:0.4,B:0.5)R;', 2, 2),
    ('(((A:0.2,B:0.2)X:0.15,C:0.3)Y:0.2,D:0.5)R;', 7, 3),
]


def main() -> int:
    raw = load_params(CKPT)
    p, n_dom, _ = raw if isinstance(raw, tuple) else (raw, None, None)
    g = lambda k: np.asarray(p[k])
    N = int(g('v').shape[0])

    recon = PartitionReconModel.from_mixdom_checkpoint(CKPT)

    # d3f1 (load_params format) -> simulator current format: per-domain Q as N classes, δ classdist.
    classdist = np.zeros((N, 1, N), dtype=np.float64)
    for d in range(N):
        classdist[d, 0, d] = 1.0
    sim_params = dict(
        main_ins=float(g('lam0')), main_del=float(g('mu0')),
        dom_ins=g('lam'), dom_del=g('mu'), dom_weights=g('v'),
        frag_weights=np.ones((N, 1)), ext_rates=g('r').reshape(N, 1),
        class_S_exch=g('S_exch'), class_pis=g('pi'), classdist=classdist)
    norm = _normalize_mixdom_params(sim_params)
    md = float(np.max(np.abs(np.asarray(norm['class_Q']) - np.asarray(recon.Q))))
    assert md < 1e-12, f'd3f1->sim converter inconsistent with recon: max|Δ class_Q| = {md}'
    print(f'[sim-oracle] converter consistency max|sim class_Q - recon.Q| = {md:.2e}', file=sys.stderr)

    model = {
        'checkpoint': CKPT,
        'n_dom': N, 'n_frag': int(g('frag_weights').shape[1]),
        'kappa_main': float(g('lam0')) / float(g('mu0')),
        'dom_weights': g('v').tolist(), 'dom_ins': g('lam').tolist(), 'dom_del': g('mu').tolist(),
        'ext_matrix': g('ext_matrix').tolist(), 'frag_weights': g('frag_weights').tolist(),
        'S_exch': g('S_exch').tolist(), 'pi': g('pi').tolist(),
        'converter_consistency_maxabs': md,
    }

    fixtures = []
    for i, (newick, seed, rdc) in enumerate(SIM_CASES):
        rng = np.random.RandomState(seed)
        tree = parse_newick(newick)
        out = simulate_mixdom_tree_gillespie(rng, tree, sim_params, root_dom_count=rdc)
        asm = assemble_mixdom_columns(out)
        L = len(asm['columns'])
        if L == 0:
            print(f'[sim-oracle] case {i} (seed {seed}) produced 0 columns; skipping', file=sys.stderr)
            continue
        leaf_seqs = {lf: np.asarray(asm['msa'][lf], dtype=np.int32) for lf in asm['leaf_order']}
        inputs = build_inputs(tree, leaf_seqs)
        res = partition_recon_forward_backward_jax(inputs, recon)
        gold = float(res.log_Z_forward)
        presence = {name: np.asarray(arr).astype(int).tolist() for name, arr in inputs.presence.items()}
        fixtures.append({
            'name': f'sim-{i}-seed{seed}',
            'newick': newick,
            'L': L,
            'alphabet_size': int(g('pi').shape[1]),
            'leaf_seqs': {lf: leaf_seqs[lf].tolist() for lf in asm['leaf_order']},  # chain order; -1 = gap
            'presence': presence,                                                   # ALL nodes, chain order
            'col_block': np.asarray(asm['col_block']).astype(int).tolist(),         # domain LINEAGE per col
            'gold_log_Z_forward': gold,
        })
        print(f"[sim-oracle] {fixtures[-1]['name']}: L={L}, blocks={len(set(fixtures[-1]['col_block']))}, "
              f"log_Z_forward = {gold!r}", file=sys.stderr)

    json.dump({'model': model, 'fixtures': fixtures}, sys.stdout, indent=1)
    sys.stdout.write('\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
