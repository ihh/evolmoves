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

use crate::envelope::{
    make_alignment_banded_envelope, CoordEnvelope, FullEnvelope, LocalAlignmentEnvelope,
    StatePathEnvelope, STATE_D,
};
use crate::felsenstein::{column_log_prob, column_log_profile_into, FelsensteinParams, FelsensteinScratch};
use crate::hmm::{LogProfile, LogTrans5};
use crate::math::NEG_INF;
use crate::smide::{SmideForwardBandCompact, SmideForwardMatrix};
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

/// `SmideForwardMatrix` exposed across the WASM boundary.  Owns the
/// fully-computed Forward DP; TS callers read `get_log_forward()` and
/// per-cell `get_log_f(i, j, state)` (for stochastic traceback) without
/// re-marshalling the DP buffer.  Construction is via the
/// envelope-specific factory functions
/// (`smide_forward_full_wasm`, `smide_forward_banded_wasm`,
/// `smide_forward_local_wasm`).
/// Backing for `SmideForwardMatrixWasm`: the materialize-everything
/// `SmideForwardMatrix` (full / local envelopes), or the band-compact
/// analytic-delete `SmideForwardBandCompact` (banded / coordinate envelopes).
/// Both expose the same `get_log_forward` / `get_log_f` / lx / ly, so the TS
/// boundary is identical regardless of which is used.
enum SmideFwdInner {
    Full(SmideForwardMatrix),
    Band(SmideForwardBandCompact),
}

#[wasm_bindgen]
pub struct SmideForwardMatrixWasm {
    inner: SmideFwdInner,
}

#[wasm_bindgen]
impl SmideForwardMatrixWasm {
    /// Total log-Forward likelihood (= internal + logDelTotal + logInsTotal).
    pub fn get_log_forward(&self) -> f64 {
        match &self.inner {
            SmideFwdInner::Full(m) => m.get_log_forward(),
            SmideFwdInner::Band(m) => m.get_log_forward(),
        }
    }

    /// Log forward at `(i, j, state)` — bridge to TS `getLogF`.
    pub fn get_log_f(&self, i: u32, j: u32, state: u8) -> f64 {
        match &self.inner {
            SmideFwdInner::Full(m) => m.get_log_f(i as usize, j as usize, state),
            SmideFwdInner::Band(m) => m.get_log_f(i as usize, j as usize, state),
        }
    }

    pub fn lx(&self) -> u32 {
        match &self.inner {
            SmideFwdInner::Full(m) => m.lx as u32,
            SmideFwdInner::Band(m) => m.lx as u32,
        }
    }
    pub fn ly(&self) -> u32 {
        match &self.inner {
            SmideFwdInner::Full(m) => m.ly as u32,
            SmideFwdInner::Band(m) => m.ly as u32,
        }
    }
}

/// Helper: unpack a 5x5 flat `log_trans` row-major into the `LogTrans5`
/// array layout used by `SmideForwardMatrix`.  Returns `None` if the
/// length is wrong.
fn unpack_log_trans(log_trans: &[f64]) -> Option<LogTrans5> {
    if log_trans.len() != 25 {
        return None;
    }
    let mut t: LogTrans5 = [[NEG_INF; 5]; 5];
    for i in 0..5 {
        for j in 0..5 {
            t[i][j] = log_trans[i * 5 + j];
        }
    }
    Some(t)
}

/// Helper: unpack a flat (length, A) profile to `LogProfile`.
fn unpack_log_profile(buf: &[f64], length: usize, alphabet_size: usize) -> Option<LogProfile> {
    if buf.len() != length * alphabet_size {
        return None;
    }
    Some(
        (0..length)
            .map(|i| buf[i * alphabet_size..(i + 1) * alphabet_size].to_vec())
            .collect(),
    )
}

/// Build a `SmideForwardMatrixWasm` over a `FullEnvelope`.  Equivalent
/// to `smide_log_forward_full` but returns the matrix object (so the
/// caller can also stochastic-traceback via `get_log_f`).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn smide_forward_full_wasm(
    log_trans: &[f64],
    log_sub: &[f64],
    log_ins: &[f64],
    log_del: &[f64],
    x_log_profile: &[f64],
    y_log_profile: &[f64],
    alphabet_size: usize,
    lx: usize,
    ly: usize,
) -> Option<SmideForwardMatrixWasm> {
    let t = unpack_log_trans(log_trans)?;
    let x = unpack_log_profile(x_log_profile, lx, alphabet_size)?;
    let y = unpack_log_profile(y_log_profile, ly, alphabet_size)?;
    let env = FullEnvelope::new(lx as u32, ly as u32, 5);
    let inner = SmideFwdInner::Full(SmideForwardMatrix::new(
        t, log_sub, log_ins, log_del, &x, &y, &env, alphabet_size,
    ));
    Some(SmideForwardMatrixWasm { inner })
}

/// Build a `SmideForwardMatrixWasm` over an
/// `AlignmentBandedEnvelope(pair_xs, pair_ys, bandwidth)`.  `pair_xs` and
/// `pair_ys` are the matched-pair positions of the guide alignment
/// (0-indexed, ascending in both axes).  See `make_alignment_banded_envelope`.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn smide_forward_banded_wasm(
    log_trans: &[f64],
    log_sub: &[f64],
    log_ins: &[f64],
    log_del: &[f64],
    x_log_profile: &[f64],
    y_log_profile: &[f64],
    alphabet_size: usize,
    lx: usize,
    ly: usize,
    pair_xs: &[u32],
    pair_ys: &[u32],
    bandwidth: u32,
) -> Option<SmideForwardMatrixWasm> {
    let t = unpack_log_trans(log_trans)?;
    let x = unpack_log_profile(x_log_profile, lx, alphabet_size)?;
    let y = unpack_log_profile(y_log_profile, ly, alphabet_size)?;
    if pair_xs.len() != pair_ys.len() {
        return None;
    }
    let env = make_alignment_banded_envelope(
        lx as u32, ly as u32, 5, STATE_D, pair_xs, pair_ys, bandwidth,
    );
    // Banded ⇒ coordinate envelope ⇒ band-compact analytic-delete Forward
    // (materializes only the band; value-identical to SmideForwardMatrix,
    // validated cell-for-cell in rust/src/smide.rs tests).
    let inner = SmideFwdInner::Band(SmideForwardBandCompact::new(
        t, log_sub, log_ins, log_del, &x, &y, &env, alphabet_size,
    ));
    Some(SmideForwardMatrixWasm { inner })
}

/// Build a `SmideForwardMatrixWasm` over a `LocalAlignmentEnvelope`:
/// inside `[x1, x2) × [y1, y2)`, a shifted `AlignmentBandedEnvelope`
/// (with the LOCAL pairs); outside, a `StatePathEnvelope` over the
/// supplied `outside_state_path`.  `outside_state_path` is the most-
/// probable-state-path over the FULL guide alignment (the TS code
/// computes `MostProbableStatePath(A, Lx, Ly)`).
///
/// SMIDE state codes: M=1, I=2, D=3.  Other state types are treated as
/// no-advance (S, E).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn smide_forward_local_wasm(
    log_trans: &[f64],
    log_sub: &[f64],
    log_ins: &[f64],
    log_del: &[f64],
    x_log_profile: &[f64],
    y_log_profile: &[f64],
    alphabet_size: usize,
    lx: usize,
    ly: usize,
    x1: u32,
    y1: u32,
    x2: u32,
    y2: u32,
    inside_pair_xs: &[u32], // matched-pair xs for the sub-region (0-indexed within sub-region)
    inside_pair_ys: &[u32],
    bandwidth: u32,
    outside_state_path: &[u8], // most-probable-state-path over the FULL guide
) -> Option<SmideForwardMatrixWasm> {
    let t = unpack_log_trans(log_trans)?;
    let x = unpack_log_profile(x_log_profile, lx, alphabet_size)?;
    let y = unpack_log_profile(y_log_profile, ly, alphabet_size)?;
    if inside_pair_xs.len() != inside_pair_ys.len() {
        return None;
    }
    if x2 < x1 || y2 < y1 || x2 > lx as u32 || y2 > ly as u32 {
        return None;
    }
    let banded = make_alignment_banded_envelope(
        x2 - x1,
        y2 - y1,
        5,
        STATE_D,
        inside_pair_xs,
        inside_pair_ys,
        bandwidth,
    );
    // SMIDE state-type bool tables: M=1 is match, I=2 is insert, D=3 is delete.
    let is_match = [false, true, false, false, false];
    let is_insert = [false, false, true, false, false];
    let is_delete = [false, false, false, true, false];
    let state_path_env = StatePathEnvelope::new(
        lx as u32,
        ly as u32,
        5,
        outside_state_path,
        &is_match,
        &is_insert,
        &is_delete,
    );
    let env = LocalAlignmentEnvelope::new(
        lx as u32,
        ly as u32,
        5,
        x1,
        y1,
        x2,
        y2,
        banded,
        state_path_env,
    );
    let inner = SmideFwdInner::Full(SmideForwardMatrix::new(
        t, log_sub, log_ins, log_del, &x, &y, &env, alphabet_size,
    ));
    Some(SmideForwardMatrixWasm { inner })
}

// Suppress unused-import warning for CoordEnvelope when the helpers are
// the only direct consumers (compiler reports it incorrectly with
// re-exports in some configurations).
#[allow(dead_code)]
fn _coord_envelope_used(_: &CoordEnvelope) {}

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
    if n_children.len() != n_nodes || postorder.len() > n_nodes {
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
        block_size: alphabet_size, // single-column entry: single-class (one block)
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
    block_size: usize,
    n_nodes: usize,
    n_columns: usize,
) -> Vec<f64> {
    // Postorder may be shorter than n_nodes (sparse trees with
    // gaps in node-id space — happens when histories are derived from
    // larger histories via SplitBranch/MergeBranches).  The algorithm
    // visits only the nodes in `postorder`; absent nodes contribute
    // nothing.  Only the per-node arrays sized by `n_nodes` need to
    // match exactly.
    if log_pi.len() != alphabet_size
        || log_branch_matrices.len() != n_nodes * alphabet_size * alphabet_size
        || n_children.len() != n_nodes
        || postorder.len() > n_nodes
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
        block_size,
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

/// Batched Felsenstein per-column root-node log-profile.  Returns a
/// flat `n_columns × alphabet_size` row-major buffer of per-symbol log
/// probabilities at the column's subtree root.  Replaces the per-call
/// marshalling cost of running `column_log_profile_into` once per
/// column from the TS side — the hot path of `logHistoryRootPSWM`.
///
/// Inputs match `felsenstein_batch_columns_log_prob`.  Differs only in
/// the output: instead of a `Float64Array` of `n_columns` scalars,
/// returns `Float64Array` of `n_columns * alphabet_size` values, in
/// `[col * A + sym]` row-major order.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn felsenstein_batch_columns_log_profile(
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
    column_subtree_roots: &[u32],
    alphabet_size: usize,
    block_size: usize,
    n_nodes: usize,
    n_columns: usize,
) -> Vec<f64> {
    if log_pi.len() != alphabet_size
        || log_branch_matrices.len() != n_nodes * alphabet_size * alphabet_size
        || n_children.len() != n_nodes
        || postorder.len() > n_nodes
        || column_offsets.len() != n_columns + 1
        || column_leaf_obs_offsets.len() != n_columns + 1
        || column_subtree_roots.len() != n_columns
    {
        return vec![f64::NAN; n_columns * alphabet_size];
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
        block_size,
        postorder: postorder.to_vec(),
        children_of,
        log_branch_matrix_per_child,
        log_pi: log_pi.to_vec(),
        n_nodes,
    };
    let mut scratch = FelsensteinScratch::new(n_nodes, alphabet_size);
    let mut out = vec![0.0; n_columns * alphabet_size];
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
        column_log_profile_into(&params, &column_nodes, &leaf_residues, subtree_root, &mut scratch);
        let prof = scratch.node_profile(subtree_root);
        out[c * alphabet_size..(c + 1) * alphabet_size].copy_from_slice(prof);
    }
    out
}

/// `TriadGapBlockMatrix` exposed across the WASM boundary.  Owns the
/// fully-computed 2D Forward DP; TS callers query per-(d, s) without
/// re-marshalling the DP buffer.  See `TriadGapBlockMatrix` in
/// `ts/tkf.ts`.
#[wasm_bindgen]
pub struct TriadGapBlockMatrixWasm {
    inner: TriadGapBlockMatrix,
}

#[wasm_bindgen]
impl TriadGapBlockMatrixWasm {
    pub fn get_log_prob(&self, d: u32, s: u32) -> f64 {
        self.inner.get_log_prob(d as usize, s as usize)
    }
}

/// Build a `TriadGapBlockMatrixWasm`.  `state_type_codes` is the array
/// of per-state type codes:
/// `0 = Start, 1 = End, 2 = D, 3 = I, 4 = M, 5 = N`.
#[wasm_bindgen]
pub fn triad_gap_block_matrix_wasm(
    log_t: &[f64],
    state_type_codes: &[u8],
    d_max: usize,
    s_max: usize,
) -> Option<TriadGapBlockMatrixWasm> {
    let n = state_type_codes.len();
    if log_t.len() != n * n {
        return None;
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
            _ => GapStateType::N,
        })
        .collect();
    let inner = TriadGapBlockMatrix::new(log_t, &types, d_max, s_max);
    Some(TriadGapBlockMatrixWasm { inner })
}

/// Triad gap-block 2D Forward — fill once, batch-query many `(d, s)`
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
