//! `#[wasm_bindgen]` wrappers exposing the kernel API to TypeScript.
//!
//! Build with:
//!   wasm-pack build --target web --features wasm
//! Or for Node:
//!   wasm-pack build --target nodejs --features wasm
//!
//! TS callers receive a `Float64Array`-of-results / accept
//! `Float64Array`-of-inputs through `wasm-bindgen`'s standard
//! marshalling.  Per `doc/plans/rust-port.md` §9, this is a thin layer
//! over the per-kernel free functions; the stateful structs (e.g.
//! reusable Forward matrices) are added in a follow-on as the TS
//! shim's caller API requires.

use wasm_bindgen::prelude::*;

use crate::envelope::FullEnvelope;
use crate::felsenstein::{column_log_prob, FelsensteinParams, FelsensteinScratch};
use crate::hmm::{LogProfile, LogTrans5};
use crate::math::NEG_INF;
use crate::smide::SmideForwardMatrix;
use crate::triad_gap_block::{GapStateType, TriadGapBlockMatrix};

/// SMIDE log-Forward likelihood over a full (unbanded) envelope.
///
/// Inputs (all row-major where 2D):
/// - `log_trans`: flat 5×5 SMIDE log-transition matrix.
/// - `log_sub`:   flat A×A log-emission for match states.
/// - `log_ins`:   length-A log-emission for insert states.
/// - `log_del`:   length-A log-emission for delete states.
/// - `x_log_profile`: flat Lx×A log-profile of ancestor sequence.
/// - `y_log_profile`: flat Ly×A log-profile of descendant sequence.
/// - `alphabet_size`, `lx`, `ly`: shape metadata (must match input
///   buffer lengths exactly).
///
/// Returns `getLogForward()` (= internal + logDelTotal + logInsTotal).
#[wasm_bindgen]
pub fn smide_log_forward_full(
    log_trans: &[f64],
    log_sub: &[f64],
    log_ins: &[f64],
    log_del: &[f64],
    x_log_profile: &[f64],
    y_log_profile: &[f64],
    alphabet_size: usize,
    lx: usize,
    ly: usize,
) -> f64 {
    if log_trans.len() != 25 {
        return f64::NAN;
    }
    let mut t: LogTrans5 = [[NEG_INF; 5]; 5];
    for i in 0..5 {
        for j in 0..5 {
            t[i][j] = log_trans[i * 5 + j];
        }
    }
    let x: LogProfile = (0..lx)
        .map(|i| {
            x_log_profile[i * alphabet_size..(i + 1) * alphabet_size].to_vec()
        })
        .collect();
    let y: LogProfile = (0..ly)
        .map(|i| {
            y_log_profile[i * alphabet_size..(i + 1) * alphabet_size].to_vec()
        })
        .collect();
    let env = FullEnvelope::new(lx as u32, ly as u32, 5);
    let fwd = SmideForwardMatrix::new(t, log_sub, log_ins, log_del, &x, &y, &env, alphabet_size);
    fwd.get_log_forward()
}

/// Felsenstein column log-prob.
///
/// Inputs:
/// - `log_pi`: length-A equilibrium log-prior.
/// - `log_branch_matrices`: flat `n_nodes × A × A` row-major.  Entry
///   `[c * A * A + s * A + t]` = log P(child=c at symbol t | parent=s, branch).
///   Root entry (no parent) is ignored.
/// - `postorder`: length-`n_nodes` array of node ids (u32).
/// - `n_children`: length-`n_nodes` array; `n_children[n]` is the
///   number of children of node n.
/// - `children_flat`: concatenation of `children_of[n]` lists in
///   node-id order; length = Σ n_children[n].
/// - `column_nodes`: nodes present in this MSA column.
/// - `leaf_residue_nodes`, `leaf_residue_obs`: parallel arrays giving
///   the per-leaf observation symbols.
/// - `root`, `alphabet_size`, `n_nodes`: shape metadata.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn felsenstein_column_log_prob(
    log_pi: &[f64],
    log_branch_matrices: &[f64],
    postorder: &[u32],
    n_children: &[u32],
    children_flat: &[u32],
    column_nodes: &[u32],
    leaf_residue_nodes: &[u32],
    leaf_residue_obs: &[u8],
    root: u32,
    alphabet_size: usize,
    n_nodes: usize,
) -> f64 {
    if log_pi.len() != alphabet_size {
        return f64::NAN;
    }
    if log_branch_matrices.len() != n_nodes * alphabet_size * alphabet_size {
        return f64::NAN;
    }
    if n_children.len() != n_nodes || postorder.len() != n_nodes {
        return f64::NAN;
    }
    if leaf_residue_nodes.len() != leaf_residue_obs.len() {
        return f64::NAN;
    }
    let mut children_of: Vec<Vec<u32>> = Vec::with_capacity(n_nodes);
    let mut cur = 0usize;
    for n in 0..n_nodes {
        let cnt = n_children[n] as usize;
        children_of.push(children_flat[cur..cur + cnt].to_vec());
        cur += cnt;
    }
    let log_branch_matrix_per_child: Vec<Vec<f64>> = (0..n_nodes)
        .map(|c| {
            log_branch_matrices[c * alphabet_size * alphabet_size
                ..(c + 1) * alphabet_size * alphabet_size]
                .to_vec()
        })
        .collect();
    let params = FelsensteinParams {
        alphabet_size,
        postorder: postorder.to_vec(),
        children_of,
        log_branch_matrix_per_child,
        log_pi: log_pi.to_vec(),
        n_nodes,
    };
    let leaf_residues: Vec<(u32, u8)> = leaf_residue_nodes
        .iter()
        .zip(leaf_residue_obs.iter())
        .map(|(&n, &s)| (n, s))
        .collect();
    let mut scratch = FelsensteinScratch::new(n_nodes, alphabet_size);
    column_log_prob(&params, column_nodes, &leaf_residues, root, &mut scratch)
}

/// Batched Felsenstein column log-prob across all MSA columns for one
/// `(tree, branch_lengths, rate_matrix)` set.  Replaces the per-call
/// marshalling overhead of `felsenstein_column_log_prob` for the common
/// hot path in `makeTKFLogLikelihood`: build the precomputed params
/// once (TS side), pass them ONCE, and get back a `Float64Array` of
/// `n_columns` log-probs.
///
/// Inputs:
/// - `log_pi`: length-A equilibrium prior.
/// - `log_branch_matrices`: flat `n_nodes × A × A` row-major.
/// - `postorder`, `n_children`, `children_flat`: tree-shape arrays
///   (same as `felsenstein_column_log_prob`).
/// - `column_offsets`: length `n_columns + 1`; `column_offsets[c]` is
///   the start index in `column_nodes_flat` / `column_leaf_obs_flat`
///   for column `c`'s nodes.
/// - `column_nodes_flat`: concatenation of per-column node-id lists.
/// - `column_leaf_obs_offsets`: length `n_columns + 1`; `[c]` is the
///   start index in `column_leaf_residue_nodes_flat` /
///   `column_leaf_residue_obs_flat` for column `c`'s leaf residues.
/// - `column_leaf_residue_nodes_flat`, `column_leaf_residue_obs_flat`:
///   concatenations of per-column `(leaf_node, observed_sym)` pairs.
/// - `root`, `alphabet_size`, `n_nodes`, `n_columns`: shape metadata.
///
/// Returns `Float64Array` of length `n_columns`.  Per-column ordering
/// matches the input column indexing.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn felsenstein_batch_columns_log_prob(
    log_pi: &[f64],
    log_branch_matrices: &[f64],
    postorder: &[u32],
    n_children: &[u32],
    children_flat: &[u32],
    column_offsets: &[u32],
    column_nodes_flat: &[u32],
    column_leaf_obs_offsets: &[u32],
    column_leaf_residue_nodes_flat: &[u32],
    column_leaf_residue_obs_flat: &[u8],
    // Per-column "subtree root": the node at which to read the final
    // per-symbol log profile (TS reference's
    // `SubtreeRoot(ColumnNodes(col), root, tree)`).  Required because
    // the chain's nominal root may not be in every column.
    column_subtree_roots: &[u32],
    alphabet_size: usize,
    n_nodes: usize,
    n_columns: usize,
) -> Vec<f64> {
    if log_pi.len() != alphabet_size
        || log_branch_matrices.len() != n_nodes * alphabet_size * alphabet_size
        || n_children.len() != n_nodes
        || postorder.len() != n_nodes
        || column_offsets.len() != n_columns + 1
        || column_leaf_obs_offsets.len() != n_columns + 1
        || column_subtree_roots.len() != n_columns
    {
        return vec![f64::NAN; n_columns];
    }
    let mut children_of: Vec<Vec<u32>> = Vec::with_capacity(n_nodes);
    let mut cur = 0usize;
    for n in 0..n_nodes {
        let cnt = n_children[n] as usize;
        children_of.push(children_flat[cur..cur + cnt].to_vec());
        cur += cnt;
    }
    let log_branch_matrix_per_child: Vec<Vec<f64>> = (0..n_nodes)
        .map(|c| {
            log_branch_matrices[c * alphabet_size * alphabet_size
                ..(c + 1) * alphabet_size * alphabet_size]
                .to_vec()
        })
        .collect();
    let params = FelsensteinParams {
        alphabet_size,
        postorder: postorder.to_vec(),
        children_of,
        log_branch_matrix_per_child,
        log_pi: log_pi.to_vec(),
        n_nodes,
    };
    let mut scratch = FelsensteinScratch::new(n_nodes, alphabet_size);
    let mut out = Vec::with_capacity(n_columns);
    for c in 0..n_columns {
        let n_start = column_offsets[c] as usize;
        let n_end = column_offsets[c + 1] as usize;
        let l_start = column_leaf_obs_offsets[c] as usize;
        let l_end = column_leaf_obs_offsets[c + 1] as usize;
        let column_nodes: Vec<u32> = column_nodes_flat[n_start..n_end].to_vec();
        let leaf_residues: Vec<(u32, u8)> = column_leaf_residue_nodes_flat[l_start..l_end]
            .iter()
            .zip(column_leaf_residue_obs_flat[l_start..l_end].iter())
            .map(|(&n, &s)| (n, s))
            .collect();
        let subtree_root = column_subtree_roots[c];
        out.push(column_log_prob(&params, &column_nodes, &leaf_residues, subtree_root, &mut scratch));
    }
    out
}

/// Triad gap-block 2D Forward — fill once, batch-query many `(d, s)`
/// blocks on the host.
///
/// Inputs:
/// - `log_t`: flat `N × N` log-transition matrix.
/// - `state_type_codes`: length `N`, each entry one of
///   `0 = Start, 1 = End, 2 = D, 3 = I, 4 = M, 5 = N`.
/// - `d_max`, `s_max`: matrix dimensions.
/// - `d_queries`, `s_queries`: parallel arrays of `(d, s)` to read.
///
/// Returns a `Float64Array` of log-prob values, one per query, in the
/// same order as the input arrays.
#[wasm_bindgen]
pub fn triad_gap_block_log_probs(
    log_t: &[f64],
    state_type_codes: &[u8],
    d_max: usize,
    s_max: usize,
    d_queries: &[u32],
    s_queries: &[u32],
) -> Vec<f64> {
    if d_queries.len() != s_queries.len() {
        return vec![f64::NAN];
    }
    let n = state_type_codes.len();
    if log_t.len() != n * n {
        return vec![f64::NAN];
    }
    let types: Vec<GapStateType> = state_type_codes
        .iter()
        .map(|&c| match c {
            0 => GapStateType::Start,
            1 => GapStateType::End,
            2 => GapStateType::D,
            3 => GapStateType::I,
            4 => GapStateType::M,
            5 => GapStateType::N,
            _ => GapStateType::N, // treat unknown as null
        })
        .collect();
    let dp = TriadGapBlockMatrix::new(log_t, &types, d_max, s_max);
    d_queries
        .iter()
        .zip(s_queries.iter())
        .map(|(&d, &s)| dp.get_log_prob(d as usize, s as usize))
        .collect()
}
