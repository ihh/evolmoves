//! Rescaled probability-space Felsenstein pruning — the fast Rust counterpart of
//! the log-space [`crate::kernels::felsenstein::column_log_prob`], and the port of the
//! validated TypeScript reference `ts/felsenstein-probspace.ts`
//! (`columnLogProbProbspace` / `felsensteinMSALogLikelihoodProbspace`).
//!
//! The log-space pruning spends a per-internal-node, per-symbol `logSumExp` over
//! the substitution block for EVERY child (the block reduction), so a single
//! column pays O(N·A²) transcendentals — the dominant cost of a substitution
//! re-score.  This runs the SAME pruning recurrence in LINEAR probability space:
//! the per-branch log-exponentials `log exp(Q·ℓ)` are exponentiated back to
//! probabilities ONCE ([`ProbspaceBranchMatrices`], built from the same
//! [`crate::kernels::felsenstein::FelsensteinParams`] — NO new matrix exponentials), so
//! the per-node CLV combine is a plain mul-add block reduction with ZERO per-cell
//! transcendentals.  Numerical range is held by a per-node RESCALE by the CLV max
//! with a running `log_scale` (the `crate::models::dynfield` `mm_rescale` pattern), and
//! the log is taken only ONCE at the root: `log(Σ π·clv_root) + log_scale_root`.
//! Matches `column_log_prob` to ~1e-12.
//!
//! Gaps / missing residues are handled EXACTLY as the log-space code does — fully
//! ambiguous: a node absent from the column keeps its all-ones CLV and is skipped
//! by the pruning (contributing a transition row-sum of 1, i.e. no factor).  This
//! mirrors `column_log_profile_into`'s `column_set.contains` skip + the leaf
//! observation-indicator init.
//!
//! HOT-LOOP: the DP body allocates NOTHING — the per-node CLV buffers, the
//! per-node running scale, and the exponentiated branch matrices are all
//! pre-allocated in [`FelsensteinProbspaceScratch`] / built ONCE up front.  The
//! inner reduction is mul-add only; the block bounds come from `block_size`.

use crate::numerics::detm::DetMath;
use crate::kernels::felsenstein::FelsensteinParams;
use crate::tree::Node;

/// Exponentiated per-child branch matrices (block-packed, PROBABILITY space).
/// Built ONCE from the log-space [`FelsensteinParams::log_branch_matrix_per_child`]
/// (`exp` of each stored log-transition; a structural `-∞` → `0`, an exact zero
/// factor, matching the log-space `+ -∞`).  Layout is IDENTICAL to the log-space
/// block-packed source: for a child, `numBlocks` contiguous `bs×bs` row-major
/// blocks; the entry for parent `s`, child `t` (same block `b = s/bs`) is at
/// `b·bs² + (s%bs)·bs + (t%bs)`.
pub struct ProbspaceBranchMatrices {
    /// `per_child[child]` = the exp'd block-packed matrix (or empty for leaves).
    per_child: Vec<Vec<f64>>,
    /// `π_s = exp(log_pi[s])`, the linear-space equilibrium prior.
    pi: Vec<f64>,
    alphabet_size: usize,
    block_size: usize,
}

impl ProbspaceBranchMatrices {
    /// Exponentiate the log-space params ONCE.  Reuses the existing precompute
    /// (branch matrices, blocks) from `FelsensteinParams` — no matrix exp here.
    /// The exp'd (linear-space) block-packed branch matrix for `child` (empty for leaves).  Read by the
    /// INC-O6a GPU Felsenstein offload so it ships the EXACT matrices the CPU probspace peel uses (no
    /// separate `exp`, no det-math seam violation).
    pub fn per_child_mat(&self, child: usize) -> &[f64] {
        &self.per_child[child]
    }

    pub fn from_params(params: &FelsensteinParams) -> Self {
        let per_child: Vec<Vec<f64>> = params
            .log_branch_matrix_per_child
            .iter()
            .map(|lbm| lbm.iter().map(|&v| v.dexp()).collect())
            .collect();
        let pi: Vec<f64> = params.log_pi.iter().map(|&v| v.dexp()).collect();
        Self {
            per_child,
            pi,
            alphabet_size: params.alphabet_size,
            block_size: params.block_size,
        }
    }
}

/// Reusable per-column scratch (linear-space CLVs + running log-scales).
/// Allocate ONCE, reuse across MSA columns — the DP touches only these buffers.
pub struct FelsensteinProbspaceScratch {
    /// `clv[n*A + s]` — the per-node conditional likelihood (linear space),
    /// NORMALISED by the accumulated per-node max divisors.
    clv: Vec<f64>,
    /// `log_scale[n]` — the log of the divisors folded through node `n`.
    log_scale: Vec<f64>,
    /// Reusable per-node column-membership marker (`in_col[n]` = node `n` is in the current
    /// column).  Set from `column_nodes` at the top of each prune + cleared at the bottom
    /// (both O(|col|)), giving O(1) membership — vs the old `column_nodes.contains(&node)`
    /// linear scan invoked per postorder node + per child, which was O(N²)/column (asymptotic
    /// regression vs TS's `msaColumn.has` Map O(1); rust-port.md §18 fix 1).  Allocation-free
    /// across columns (this buffer is reused).
    in_col: Vec<bool>,
}

impl FelsensteinProbspaceScratch {
    pub fn new(n_nodes: usize, alphabet_size: usize) -> Self {
        Self {
            clv: vec![0.0; n_nodes * alphabet_size],
            log_scale: vec![0.0; n_nodes],
            in_col: vec![false; n_nodes],
        }
    }
}

/// Shared per-column probability-space prune: reset + postorder CLV combine with
/// a per-node rescale-by-max.  Fills `scratch.clv` (normalised by the folded
/// per-node divisors) and `scratch.log_scale` (the log of those divisors).
///
/// ROOT-INDEPENDENT — the pruning recurrence never references a root; the
/// read-out node is chosen by the caller.  Extracted so BOTH the scalar
/// log-likelihood read-out ([`column_log_prob_probspace`]) and the per-symbol
/// log-profile read-out ([`column_log_profile_probspace_into`]) share ONE
/// pruning pass with byte-identical CLVs.
fn prune_column_probspace_into(
    params: &FelsensteinParams,
    branch: &ProbspaceBranchMatrices,
    column_nodes: &[Node],
    leaf_residues: &[(Node, u8)],
    scratch: &mut FelsensteinProbspaceScratch,
) {
    // INC-O2c `--fast`: route the per-symbol block reduction through the reassociated f64x4 FMA dot
    // (one atomic read per column, negligible).  Audit/ledger default keeps the scalar loop ⇒ bit-identical.
    let throughput = !crate::numerics::exec_mode::mode().is_audit();
    let a = params.alphabet_size;
    debug_assert_eq!(a, branch.alphabet_size);
    debug_assert_eq!(params.block_size, branch.block_size);
    let bs = params.block_size;
    let n_blocks = a / bs;

    // --- Per-column reset (mirrors reset_for_column, but in probability space) ---
    // A node absent from the column (a gap) keeps its default all-ones CLV
    // (fully ambiguous) with log_scale 0.  A leaf present in the column starts
    // all-zeros and lights up its observed augmented states to 1.
    //
    // We mark column membership + which nodes are leaves-with-observation by
    // initialising the whole clv to 1 (all-ones), then overwriting the
    // observation-carrying leaves.  Internal in-column nodes are re-initialised
    // to all-ones at their visit (they only *acquire* factors from children).
    for v in scratch.clv.iter_mut() {
        *v = 1.0;
    }
    for s in scratch.log_scale.iter_mut() {
        *s = 0.0;
    }
    let use_table = !params.obs_to_aug_offsets.is_empty();
    for &(leaf, obs) in leaf_residues {
        let base = (leaf as usize) * a;
        for k in 0..a {
            scratch.clv[base + k] = 0.0;
        }
        if use_table {
            let o = obs as usize;
            if o + 1 < params.obs_to_aug_offsets.len() {
                let start = params.obs_to_aug_offsets[o] as usize;
                let end = params.obs_to_aug_offsets[o + 1] as usize;
                for &aug in &params.obs_to_aug_flat[start..end] {
                    scratch.clv[base + aug as usize] = 1.0;
                }
            } else {
                // A lookup MISS used to fall through silently, leaving this leaf's CLV all-zero — i.e. a
                // zero column likelihood manufactured by an INCOHERENT (generator, table) pair rather than
                // by the data.  The branch already existed, so naming it costs nothing and turns the second
                // half of the `(q, pi, table)` coherence invariant (the first half is asserted in
                // `engine/likelihood.rs build_felsenstein_params_spec`) into a loud failure at its source.
                panic!(
                    "Felsenstein leaf fill: observed symbol {o} is outside the observation table \
                     (covers 0..{}) — an incoherent (generator, table) pair, not a data condition.",
                    params.obs_to_aug_offsets.len().saturating_sub(1)
                );
            }
        } else {
            for c in 0..n_blocks {
                scratch.clv[base + obs as usize + c * bs] = 1.0;
            }
        }
    }

    // --- Postorder pruning ---
    // Mark column membership in the reusable `scratch.in_col` buffer (O(|col|) set here + O(|col|)
    // clear at the end), giving O(1) membership tests.  Replaces the old `column_nodes.contains(&node)`
    // linear scan (O(N²)/column — an asymptotic regression vs TS's `msaColumn.has` Map; §18 fix 1).
    for &node in column_nodes {
        scratch.in_col[node as usize] = true;
    }

    for &node in params.postorder.iter() {
        if !scratch.in_col[node as usize] {
            continue;
        }
        let children = &params.children_of[node as usize];
        if children.is_empty() {
            continue; // leaf: CLV already set
        }
        let node_base = (node as usize) * a;
        let mut child_log_scale_sum = 0.0f64;
        for &child in children {
            if !scratch.in_col[child as usize] {
                continue;
            }
            let mat = &branch.per_child[child as usize];
            let child_base = (child as usize) * a;
            child_log_scale_sum += scratch.log_scale[child as usize];
            // For each parent symbol s: msg = Σ_{t ∈ block(s)} P[s][t]·childClv[t].
            for s in 0..a {
                let b = s / bs;
                let block_start = b * bs;
                let row_base = b * bs * bs + (s - block_start) * bs;
                let clv_off = child_base + block_start;
                let msg = if throughput {
                    dot_fast_reassoc(&mat[row_base..row_base + bs], &scratch.clv[clv_off..clv_off + bs])
                } else {
                    let mut m = 0.0f64;
                    for k in 0..bs {
                        m += mat[row_base + k] * scratch.clv[clv_off + k];
                    }
                    m
                };
                scratch.clv[node_base + s] *= msg;
            }
        }
        // Rescale by the CLV max; fold the max into the running log-scale.
        let mut mx = 0.0f64;
        for s in 0..a {
            let v = scratch.clv[node_base + s];
            if v > mx {
                mx = v;
            }
        }
        if mx > 0.0 && mx.is_finite() {
            let inv = 1.0 / mx;
            for s in 0..a {
                scratch.clv[node_base + s] *= inv;
            }
            scratch.log_scale[node as usize] = child_log_scale_sum + mx.dln();
        } else {
            scratch.log_scale[node as usize] = child_log_scale_sum;
        }
    }

    // Clear the membership marker for reuse (O(|col|), not O(n_nodes)).
    for &node in column_nodes {
        scratch.in_col[node as usize] = false;
    }
}

/// Compute one column's Felsenstein log-likelihood via rescaled linear-space
/// pruning — the probability-space equivalent of
/// [`crate::kernels::felsenstein::column_log_prob`].  Same inputs (same params, same
/// column nodes, same leaf residues, same root); matches its value to ~1e-12.
///
/// `column_nodes` is the set of nodes present in this column (internal nodes not
/// in the set are skipped, all-ones CLV); `leaf_residues` are the per-leaf
/// observed residues; `root` is the root node.
pub fn column_log_prob_probspace(
    params: &FelsensteinParams,
    branch: &ProbspaceBranchMatrices,
    column_nodes: &[Node],
    leaf_residues: &[(Node, u8)],
    root: Node,
    scratch: &mut FelsensteinProbspaceScratch,
) -> f64 {
    prune_column_probspace_into(params, branch, column_nodes, leaf_residues, scratch);

    // --- Root read-out: log(Σ_s π_s · clv_root[s]) + log_scale_root ---
    let a = params.alphabet_size;
    let root_base = (root as usize) * a;
    let mut sum = 0.0f64;
    for s in 0..a {
        sum += branch.pi[s] * scratch.clv[root_base + s];
    }
    if sum > 0.0 {
        sum.dln() + scratch.log_scale[root as usize]
    } else {
        f64::NEG_INFINITY
    }
}

/// Compute one column's per-symbol UN-priored log-profile at `subtree_root` via
/// the rescaled probability-space prune — the probability-space equivalent of
/// [`crate::kernels::felsenstein::column_log_profile_into`] followed by
/// `node_profile(subtree_root)` (the "root PSWM" read-out).
///
/// Writes, for each state `s`, `out[s] = ln(clv_root[s]) + log_scale_root`
/// (`−∞` where `clv_root[s] == 0`), i.e. `log P(leaves in subtree(subtree_root)
/// | subtree_root = s)` — the same un-priored per-symbol log-likelihood the
/// log-space `node_profile` returns, matched to ~1e-12.  `out.len()` must equal
/// `alphabet_size`.
///
/// The reconstruction `ln(clv) + log_scale` is exact because the prune stores
/// `clv` NORMALISED by the folded per-node divisors and `log_scale` the log of
/// those divisors, so their combination is the un-normalised conditional
/// likelihood; a structural zero (`clv == 0`) maps to `−∞`, matching the
/// log-space `+ -∞`.
pub fn column_log_profile_probspace_into(
    params: &FelsensteinParams,
    branch: &ProbspaceBranchMatrices,
    column_nodes: &[Node],
    leaf_residues: &[(Node, u8)],
    subtree_root: Node,
    scratch: &mut FelsensteinProbspaceScratch,
    out: &mut [f64],
) {
    prune_column_probspace_into(params, branch, column_nodes, leaf_residues, scratch);

    let a = params.alphabet_size;
    debug_assert_eq!(out.len(), a);
    let root_base = (subtree_root as usize) * a;
    let log_scale_root = scratch.log_scale[subtree_root as usize];
    for s in 0..a {
        let v = scratch.clv[root_base + s];
        out[s] = if v > 0.0 {
            v.dln() + log_scale_root
        } else {
            f64::NEG_INFINITY
        };
    }
}

// ============================================================================
// Inside + OUTSIDE (up-down) sweep — the regraft-candidate peel core (rust-port
// §5 P1 / doc/proposals/incremental-subst-clv.md §8b Phase 0b).
//
// The TS `reattach-peel-probspace.ts` runs an inside+outside sweep of the
// contracted tree PER COLUMN to store two directional messages per edge — the
// amortisation that lets ONE sweep serve every reattachment candidate.  Its
// dense inner loop (`pullUpProb`) is the ~25% "regraft peel" hot spot in the
// §2 profile.  This is the Rust port of that sweep: the INSIDE pass is exactly
// [`prune_column_probspace_into`] (fills the per-node CLV = `down`); the OUTSIDE
// pass below mirrors `outsideProbspaceRestAtP` node-for-node (preorder, rescaled
// prob space, all-ones root mask — the contentKeyedWholeTreePeel convention),
// yielding `restAtP` per node.  The two are read out in LOG space
// (`ln(prob)+logScale`, −∞ for 0) so the TS side is a drop-in for the
// `scaledVecToLog(down/restAtP)` it computes today.  Bit-parity ~1e-12 with the
// TS sweep (same exp'd transitions, same left-to-right rescale order).
// ============================================================================

/// Prob-space upward (child→parent) message into `out`: `out[s] = Σ_{k in
/// block(s)} mat[row(s)+k]·vec[block_start(s)+k]`.  Mirrors the TS `pullUpProb`
/// and the inside prune's inner reduction (block-restricted mul-add, NO
/// transcendentals).  `mat` is a child's exp'd block-packed transition matrix.
/// Throughput-mode reassociated `f64x4` FMA dot — the shared `--fast` block-reduction primitive for the
/// up-down sweep (the callgrind-measured ~80% of the reattach move).  NOT bit-identical to the strict
/// left-to-right scalar sum (4-lane partials + FMA reorder rounding), so it is selected ONLY under
/// [`ExecMode::Throughput`] (`--fast`), NEVER on Audit/ledger (which keeps the scalar loop ⇒
/// engine-logsub-parity + native⇔wasm stay exactly 0.00e+0).  `wide::f64x4` lowers to AVX natively; the
/// browser/wasm tier stays Audit (needs simd128 to vectorize) ⇒ this is a native-CLI throughput lever.
#[inline]
pub(crate) fn dot_fast_reassoc(a: &[f64], b: &[f64]) -> f64 {
    use wide::f64x4;
    // TWO independent FMA accumulators (even/odd 4-lanes) to break the ~4-cycle FMA latency chain, +
    // a contiguous `[f64;4]` load (check-free; lowers to one 256-bit move) rather than element-wise
    // `new([x[0]..])`.  Still Throughput-only (reassociated + FMA).
    let mut acc0 = f64x4::splat(0.0);
    let mut acc1 = f64x4::splat(0.0);
    let mut ca = a.chunks_exact(4);
    let mut cb = b.chunks_exact(4);
    loop {
        let (x0, y0) = match (ca.next(), cb.next()) {
            (Some(x), Some(y)) => (x, y),
            _ => break,
        };
        let ax0: &[f64; 4] = x0.try_into().unwrap();
        let ay0: &[f64; 4] = y0.try_into().unwrap();
        acc0 = f64x4::from(*ax0).mul_add(f64x4::from(*ay0), acc0);
        let (x1, y1) = match (ca.next(), cb.next()) {
            (Some(x), Some(y)) => (x, y),
            _ => break,
        };
        let ax1: &[f64; 4] = x1.try_into().unwrap();
        let ay1: &[f64; 4] = y1.try_into().unwrap();
        acc1 = f64x4::from(*ax1).mul_add(f64x4::from(*ay1), acc1);
    }
    let s = (acc0 + acc1).to_array();
    let mut msg = (s[0] + s[1]) + (s[2] + s[3]);
    for (x, y) in ca.remainder().iter().zip(cb.remainder()) {
        msg += x * y;
    }
    msg
}

fn pull_up_prob_into(mat: &[f64], vec: &[f64], a: usize, bs: usize, out: &mut [f64], throughput: bool) {
    for s in 0..a {
        let b = s / bs;
        let block_start = b * bs;
        let row_base = b * bs * bs + (s - block_start) * bs;
        out[s] = if throughput {
            dot_fast_reassoc(&mat[row_base..row_base + bs], &vec[block_start..block_start + bs])
        } else {
            let mut msg = 0.0f64;
            for k in 0..bs {
                msg += mat[row_base + k] * vec[block_start + k];
            }
            msg
        };
    }
}

/// In-place rescale of `prob` by its max; returns `ln(max)` to fold into a
/// logScale (0 if max ≤ 0 / non-finite).  Mirrors the TS `rescale`.
fn rescale_prob(prob: &mut [f64]) -> f64 {
    let mut mx = 0.0f64;
    for &v in prob.iter() {
        if v > mx {
            mx = v;
        }
    }
    if mx > 0.0 && mx.is_finite() {
        let inv = 1.0 / mx;
        for v in prob.iter_mut() {
            *v *= inv;
        }
        mx.dln()
    } else {
        0.0
    }
}

/// Reusable scratch for the inside+outside sweep: the inside CLV/logScale plus
/// the outside `A_out` / `restAtP` / per-child-up buffers.  Allocate ONCE, reuse
/// across columns.
pub struct FelsensteinUpDownScratch {
    inside: FelsensteinProbspaceScratch,
    aout: Vec<f64>,          // [n*A] rescaled outside prob per node
    aout_scale: Vec<f64>,    // [n]
    restatp: Vec<f64>,       // [n*A] rescaled restAtP prob per node
    restatp_scale: Vec<f64>, // [n]
    childup: Vec<f64>,       // [n*A] per-child pulled-up inside message
    childup_scale: Vec<f64>, // [n]
    acc: Vec<f64>,           // [A] per-(p,c) accumulator
    outp: Vec<f64>,          // [A] per-(p,c) pulled-up outside message
}

impl FelsensteinUpDownScratch {
    pub fn new(n_nodes: usize, alphabet_size: usize) -> Self {
        Self {
            inside: FelsensteinProbspaceScratch::new(n_nodes, alphabet_size),
            aout: vec![0.0; n_nodes * alphabet_size],
            aout_scale: vec![0.0; n_nodes],
            restatp: vec![1.0; n_nodes * alphabet_size],
            restatp_scale: vec![0.0; n_nodes],
            childup: vec![0.0; n_nodes * alphabet_size],
            childup_scale: vec![0.0; n_nodes],
            acc: vec![0.0; alphabet_size],
            outp: vec![0.0; alphabet_size],
        }
    }
}

/// One column's inside + outside sweep, rooted at `root`, in rescaled probability space.
/// Leaves, in `scratch`, for EVERY node `v`:
///   `scratch.inside.clv[v*A+s]` / `scratch.inside.log_scale[v]`     — the c-side / inside CLV (prob+scale)
///   `scratch.restatp[v*A+s]`    / `scratch.restatp_scale[v]`        — the p-side / outside message
///        (EXCLUDING v's own emission and the root prior — the `contentKeyedWholeTreePeel` convention)
/// Both in RESCALED probability space (each node's max entry is 1, the log of the rescale folded into
/// its scale).  The root's `restatp` is left neutral (never read: the max-id root is never an edge's
/// child).  Mirrors the TS `insideProbspace` + `outsideProbspaceRestAtP`.  The two read-out wrappers
/// below expose it either in LOG space (`updown_column_probspace_into`) or directly as prob+scale
/// (`updown_column_probspace_prob_into`); factoring the sweep keeps them byte-for-byte consistent (O3b).
///
/// `root_mask`: prob-space root mask (0/1 per augmented state) folded into `A_out[root]` — the outside
/// pass's `rootMask` (ts/reattach-peel-probspace.ts outsideProbspaceRestAtP): used by the edge-peel
/// midpoint (`content_keyed_edge_peel`, rooted at `l`) to fold l's own observation into the l-side
/// message.  `None` ⇒ all-ones root (the contentKeyedWholeTreePeel case).
fn updown_sweep_fill(
    params: &FelsensteinParams,
    branch: &ProbspaceBranchMatrices,
    column_nodes: &[Node],
    leaf_residues: &[(Node, u8)],
    root: Node,
    scratch: &mut FelsensteinUpDownScratch,
    root_mask: Option<&[f64]>,
) {
    let a = params.alphabet_size;
    let bs = params.block_size;
    // INC-O2c `--fast`: the up-down sweep is callgrind-measured ~80% of a reattach move; its inside prune
    // (self-gates) + the outside `pull_up_prob_into` mat-vecs route through the f64x4 FMA dot under
    // Throughput.  One atomic read per sweep.  Audit/ledger default keeps scalar ⇒ bit-identical.
    let throughput = !crate::numerics::exec_mode::mode().is_audit();

    // --- INSIDE pass (the shared prune): fills scratch.inside.clv / log_scale. ---
    prune_column_probspace_into(params, branch, column_nodes, leaf_residues, &mut scratch.inside);

    // Destructure for disjoint field borrows in the outside loop.
    let FelsensteinUpDownScratch {
        inside,
        aout,
        aout_scale,
        restatp,
        restatp_scale,
        childup,
        childup_scale,
        acc,
        outp,
    } = scratch;
    let clv = &inside.clv;
    let clv_scale = &inside.log_scale;

    // --- OUTSIDE pass (preorder = reverse postorder) ---
    // A_out[root] = rootMask (0/1 per aug state), or all-ones when absent (the
    // contentKeyedWholeTreePeel case), logScale 0.
    let rbase = (root as usize) * a;
    match root_mask {
        Some(mask) => {
            for s in 0..a {
                aout[rbase + s] = mask[s];
            }
        }
        None => {
            for s in 0..a {
                aout[rbase + s] = 1.0;
            }
        }
    }
    aout_scale[root as usize] = 0.0;

    for &p in params.postorder.iter().rev() {
        let children = &params.children_of[p as usize];
        if children.is_empty() {
            continue;
        }
        let pbase = (p as usize) * a;
        // childUp[c] = pullUp(edge p→c, down[c].prob); logScale = down[c].logScale.  (down[c] for an
        // absent node is all-ones ⇒ childUp all-ones ⇒ a no-op in the products below, matching TS.)
        for &c in children {
            let cbase = (c as usize) * a;
            let mat = &branch.per_child[c as usize];
            pull_up_prob_into(mat, &clv[cbase..cbase + a], a, bs, &mut childup[cbase..cbase + a], throughput);
            childup_scale[c as usize] = clv_scale[c as usize];
        }
        for &c in children {
            let cbase = (c as usize) * a;
            // acc = above ⊙ Π_{c2≠c} childUp[c2] ; scale = above.logScale + Σ logScale.
            for s in 0..a {
                acc[s] = aout[pbase + s];
            }
            let mut scale = aout_scale[p as usize];
            for &c2 in children {
                if c2 == c {
                    continue;
                }
                let c2base = (c2 as usize) * a;
                for s in 0..a {
                    acc[s] *= childup[c2base + s];
                }
                scale += childup_scale[c2 as usize];
            }
            scale += rescale_prob(acc);
            for s in 0..a {
                restatp[cbase + s] = acc[s];
            }
            restatp_scale[c as usize] = scale;
            // A_out[c] = pullUp(edge p→c, restAtP[c]) — for the recursion below c.
            let mat = &branch.per_child[c as usize];
            pull_up_prob_into(mat, acc, a, bs, outp, throughput);
            let out_scale = scale + rescale_prob(outp);
            for s in 0..a {
                aout[cbase + s] = outp[s];
            }
            aout_scale[c as usize] = out_scale;
        }
    }
}

/// One column's up-down sweep, read out in LOG space:
///   `down_out[v*A + s]    = ln(inside_clv[v][s]) + inside_logScale[v]`   (the c-side / inside CLV)
///   `restatp_out[v*A + s] = ln(restAtP[v][s])    + restAtP_logScale[v]`  (the p-side / outside msg)
/// (`−∞` where the probability is exactly 0).  For callers that consume the directional messages in
/// log space directly (the per-edge `logSumExp` in `content_keyed_whole_tree_peel`).  See
/// [`updown_sweep_fill`]; `root_mask` as there.
pub fn updown_column_probspace_into(
    params: &FelsensteinParams,
    branch: &ProbspaceBranchMatrices,
    column_nodes: &[Node],
    leaf_residues: &[(Node, u8)],
    root: Node,
    scratch: &mut FelsensteinUpDownScratch,
    down_out: &mut [f64],
    restatp_out: &mut [f64],
    root_mask: Option<&[f64]>,
) {
    updown_sweep_fill(params, branch, column_nodes, leaf_residues, root, scratch, root_mask);
    let a = params.alphabet_size;
    let n = params.n_nodes;
    let clv = &scratch.inside.clv;
    let clv_scale = &scratch.inside.log_scale;
    let restatp = &scratch.restatp;
    let restatp_scale = &scratch.restatp_scale;
    // --- Read out both messages in LOG space (ln(prob)+logScale; −∞ for 0). ---
    for v in 0..n {
        let vb = v * a;
        let ds = clv_scale[v];
        let rs = restatp_scale[v];
        for s in 0..a {
            let d = clv[vb + s];
            down_out[vb + s] = if d > 0.0 { d.dln() + ds } else { f64::NEG_INFINITY };
            let r = restatp[vb + s];
            restatp_out[vb + s] = if r > 0.0 { r.dln() + rs } else { f64::NEG_INFINITY };
        }
    }
}

/// One column's up-down sweep, read out directly as RESCALED PROBABILITY + per-node scale (NO `ln`):
///   `down_prob_out[v*A+s]`   = inside_clv[v][s]       (rescaled, max 1), `down_scale_out[v]`   = inside_logScale[v]
///   `restatp_prob_out[v*A+s]`= restAtP[v][s]          (rescaled, max 1), `restatp_scale_out[v]`= restAtP_logScale[v]
/// This is the O3b hot-path read-out: a pull-up consumer ([`pull_up_prob`] / TS `pullUpScaledVec`)
/// takes the prob vector as `vecProb` and the scale as `vmax` directly, so the `ln(prob)+scale` read-out
/// and the consumer's re-`exp` round-trip are both removed.  Numerically equal (not byte-identical) to
/// routing through [`updown_column_probspace_into`] + `pull_up_log_via_prob`; see [`updown_sweep_fill`].
#[allow(clippy::too_many_arguments)]
pub fn updown_column_probspace_prob_into(
    params: &FelsensteinParams,
    branch: &ProbspaceBranchMatrices,
    column_nodes: &[Node],
    leaf_residues: &[(Node, u8)],
    root: Node,
    scratch: &mut FelsensteinUpDownScratch,
    down_prob_out: &mut [f64],
    down_scale_out: &mut [f64],
    restatp_prob_out: &mut [f64],
    restatp_scale_out: &mut [f64],
    root_mask: Option<&[f64]>,
) {
    updown_sweep_fill(params, branch, column_nodes, leaf_residues, root, scratch, root_mask);
    let a = params.alphabet_size;
    let n = params.n_nodes;
    let clv = &scratch.inside.clv;
    let clv_scale = &scratch.inside.log_scale;
    let restatp = &scratch.restatp;
    let restatp_scale = &scratch.restatp_scale;
    for v in 0..n {
        let vb = v * a;
        down_scale_out[v] = clv_scale[v];
        restatp_scale_out[v] = restatp_scale[v];
        for s in 0..a {
            down_prob_out[vb + s] = clv[vb + s];
            restatp_prob_out[vb + s] = restatp[vb + s];
        }
    }
}

/// Whole-MSA log-likelihood via the rescaled probspace column pruning — the sum
/// of [`column_log_prob_probspace`] over every column whose node set contains the
/// root.  The probspace analogue of summing `column_log_prob` across the MSA.
/// `columns` is a slice of `(column_nodes, leaf_residues)` pairs; a column whose
/// `column_nodes` omits the root is skipped (matches `logRootProfile`).
#[allow(clippy::too_many_arguments)]
pub fn felsenstein_msa_log_likelihood_probspace(
    params: &FelsensteinParams,
    branch: &ProbspaceBranchMatrices,
    columns: &[(Vec<Node>, Vec<(Node, u8)>)],
    root: Node,
    scratch: &mut FelsensteinProbspaceScratch,
) -> f64 {
    let mut total = 0.0f64;
    for (nodes, residues) in columns {
        if !nodes.contains(&root) {
            continue;
        }
        total += column_log_prob_probspace(params, branch, nodes, residues, root, scratch);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::felsenstein::{column_log_prob, column_log_profile_into, FelsensteinScratch};
    use std::time::Instant;

    /// Deterministic LCG (Numerical-Recipes style) — reproducible without an rng dep.
    struct Lcg(u64);
    impl Lcg {
        fn next_f64(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
        }
    }

    /// A random single-class row-stochastic log-transition matrix (block_size = A).
    fn rand_log_branch(a: usize, rng: &mut Lcg) -> Vec<f64> {
        let mut m = vec![0.0f64; a * a];
        for i in 0..a {
            let mut w = vec![0.0f64; a];
            let mut sum = 0.0;
            for x in w.iter_mut() {
                *x = 0.02 + rng.next_f64();
                sum += *x;
            }
            for j in 0..a {
                m[i * a + j] = (w[j] / sum).dln();
            }
        }
        m
    }

    fn rand_log_pi(a: usize, rng: &mut Lcg) -> Vec<f64> {
        let mut w = vec![0.0f64; a];
        let mut sum = 0.0;
        for x in w.iter_mut() {
            *x = 0.1 + rng.next_f64();
            sum += *x;
        }
        w.iter().map(|&v| (v / sum).dln()).collect()
    }

    /// Build a cherry: leaves 0,1; root 2.  children_of[2] = [0,1].
    fn cherry_params(a: usize, rng: &mut Lcg) -> FelsensteinParams {
        FelsensteinParams {
            alphabet_size: a,
            block_size: a,
            postorder: vec![0, 1, 2],
            children_of: vec![vec![], vec![], vec![0, 1]],
            log_branch_matrix_per_child: vec![
                rand_log_branch(a, rng),
                rand_log_branch(a, rng),
                vec![],
            ],
            log_pi: rand_log_pi(a, rng),
            n_nodes: 3,
            obs_to_aug_offsets: vec![],
            obs_to_aug_flat: vec![],
        }
    }

    /// Balanced 4-leaf tree: leaves 0,1,2,3; internal 4 (=0,1), 5 (=2,3); root 6.
    /// postorder: 0,1,4,2,3,5,6.  children_of[4]=[0,1], [5]=[2,3], [6]=[4,5].
    fn balanced_params(a: usize, rng: &mut Lcg) -> FelsensteinParams {
        let mut lbm = vec![vec![]; 7];
        // children 0,1,2,3,4,5 each carry a branch matrix (their edge to parent).
        for c in 0..6 {
            lbm[c] = rand_log_branch(a, rng);
        }
        FelsensteinParams {
            alphabet_size: a,
            block_size: a,
            postorder: vec![0, 1, 4, 2, 3, 5, 6],
            children_of: vec![
                vec![],       // 0
                vec![],       // 1
                vec![],       // 2
                vec![],       // 3
                vec![0, 1],   // 4
                vec![2, 3],   // 5
                vec![4, 5],   // 6
            ],
            log_branch_matrix_per_child: lbm,
            log_pi: rand_log_pi(a, rng),
            n_nodes: 7,
            obs_to_aug_offsets: vec![],
            obs_to_aug_flat: vec![],
        }
    }

    /// Compare probspace vs log-space on a set of columns, return max |Δ|.
    fn parity_over_columns(
        params: &FelsensteinParams,
        root: Node,
        columns: &[(Vec<Node>, Vec<(Node, u8)>)],
    ) -> f64 {
        let branch = ProbspaceBranchMatrices::from_params(params);
        let mut ps_scratch = FelsensteinProbspaceScratch::new(params.n_nodes, params.alphabet_size);
        let mut log_scratch = FelsensteinScratch::new(params.n_nodes, params.alphabet_size);
        let mut max_d = 0.0f64;
        for (nodes, residues) in columns {
            let log_v = column_log_prob(params, nodes, residues, root, &mut log_scratch);
            let ps_v =
                column_log_prob_probspace(params, &branch, nodes, residues, root, &mut ps_scratch);
            if log_v.is_finite() {
                let d = (log_v - ps_v).abs();
                assert!(d < 1e-9, "parity Δ={d}: log={log_v} ps={ps_v}");
                max_d = max_d.max(d);
            } else {
                assert!(!ps_v.is_finite() || ps_v == f64::NEG_INFINITY,
                        "finiteness mismatch: log={log_v} ps={ps_v}");
            }
        }
        max_d
    }

    /// Compare the per-symbol probspace log-PROFILE at the read-out node against
    /// the log-space `column_log_profile_into` + `node_profile`, over a set of
    /// columns; return max |Δ| across all (column, symbol) pairs.  This is the
    /// per-state analogue of `parity_over_columns` and the make-or-break gate for
    /// the probspace root-PSWM batch conversion.
    fn profile_parity_over_columns(
        params: &FelsensteinParams,
        read_out: Node,
        columns: &[(Vec<Node>, Vec<(Node, u8)>)],
    ) -> f64 {
        let a = params.alphabet_size;
        let branch = ProbspaceBranchMatrices::from_params(params);
        let mut ps_scratch = FelsensteinProbspaceScratch::new(params.n_nodes, a);
        let mut log_scratch = FelsensteinScratch::new(params.n_nodes, a);
        let mut out = vec![0.0f64; a];
        let mut max_d = 0.0f64;
        for (nodes, residues) in columns {
            // Log-space reference profile at the read-out node.
            column_log_profile_into(params, nodes, residues, read_out, &mut log_scratch);
            let log_prof = log_scratch.node_profile(read_out).to_vec();
            // Probspace profile.
            column_log_profile_probspace_into(
                params, &branch, nodes, residues, read_out, &mut ps_scratch, &mut out,
            );
            for s in 0..a {
                let lv = log_prof[s];
                let pv = out[s];
                if lv.is_finite() {
                    let d = (lv - pv).abs();
                    assert!(d < 1e-9, "profile parity Δ={d} at s={s}: log={lv} ps={pv}");
                    max_d = max_d.max(d);
                } else {
                    // structural −∞ must map to −∞ (or an underflowed 0-prob).
                    assert!(
                        !pv.is_finite() || pv == f64::NEG_INFINITY,
                        "profile finiteness mismatch at s={s}: log={lv} ps={pv}"
                    );
                }
            }
        }
        max_d
    }

    #[test]
    fn profile_probspace_matches_logspace_cherry_dna() {
        let a = 4;
        let mut rng = Lcg(0x1111_2222);
        let params = cherry_params(a, &mut rng);
        let cols = vec![
            (vec![0, 1, 2], vec![(0u32, 0u8), (1, 2)]),
            (vec![0, 1, 2], vec![(0u32, 3u8), (1, 3)]),
            (vec![1, 2], vec![(1u32, 1u8)]),   // leaf 0 gapped
            (vec![2], vec![]),                  // all-gap (only read-out node in column)
        ];
        let md = profile_parity_over_columns(&params, 2, &cols);
        println!("Felsenstein PROFILE cherry DNA (A=4) max|Δ|: {md:.3e}");
    }

    #[test]
    fn profile_probspace_matches_logspace_balanced_protein() {
        let a = 20;
        let mut rng = Lcg(0x7777_8888);
        let params = balanced_params(a, &mut rng);
        let cols = vec![
            (vec![0, 1, 4, 2, 3, 5, 6], vec![(0u32, 1u8), (1, 3), (2, 9), (3, 15)]),
            (vec![0, 1, 4, 2, 3, 5, 6], vec![(0u32, 10u8), (1, 10), (2, 10), (3, 10)]),
            (vec![0, 1, 4, 2, 5, 6], vec![(0u32, 4u8), (1, 4), (2, 8)]), // leaf 3 gapped
        ];
        // Read out at the root (6) and at an internal subtree root (4) — the batch
        // kernel reads whichever node is the column's SubtreeRoot.
        let md_root = profile_parity_over_columns(&params, 6, &cols);
        let md_sub = profile_parity_over_columns(&params, 4, &cols);
        println!(
            "Felsenstein PROFILE balanced protein (A=20) max|Δ|: root={md_root:.3e} subtree(4)={md_sub:.3e}"
        );
    }

    #[test]
    fn probspace_matches_logspace_cherry_dna() {
        let a = 4;
        let mut rng = Lcg(0x1111_2222);
        let params = cherry_params(a, &mut rng);
        // all-present + one leaf gapped + all-gap column.
        let cols = vec![
            (vec![0, 1, 2], vec![(0u32, 0u8), (1, 2)]),
            (vec![0, 1, 2], vec![(0u32, 3u8), (1, 3)]),
            (vec![1, 2], vec![(1u32, 1u8)]),          // leaf 0 gapped
            (vec![2], vec![]),                         // all-gap (only root in column)
        ];
        let md = parity_over_columns(&params, 2, &cols);
        println!("Felsenstein cherry DNA (A=4) max|Δ|: {md:.3e}");
    }

    #[test]
    fn probspace_matches_logspace_balanced_dna() {
        let a = 4;
        let mut rng = Lcg(0x3333_4444);
        let params = balanced_params(a, &mut rng);
        let cols = vec![
            (vec![0, 1, 4, 2, 3, 5, 6], vec![(0u32, 0u8), (1, 1), (2, 2), (3, 3)]),
            (vec![0, 1, 4, 2, 3, 5, 6], vec![(0u32, 2u8), (1, 2), (2, 2), (3, 2)]),
            // leaf 3 gapped (its parent 5 still present via leaf 2).
            (vec![0, 1, 4, 2, 5, 6], vec![(0u32, 0u8), (1, 0), (2, 1)]),
        ];
        let md = parity_over_columns(&params, 6, &cols);
        println!("Felsenstein balanced DNA (A=4) max|Δ|: {md:.3e}");
    }

    #[test]
    fn probspace_matches_logspace_cherry_protein() {
        let a = 20;
        let mut rng = Lcg(0x5555_6666);
        let params = cherry_params(a, &mut rng);
        let cols = vec![
            (vec![0, 1, 2], vec![(0u32, 5u8), (1, 12)]),
            (vec![0, 1, 2], vec![(0u32, 19u8), (1, 19)]),
            (vec![1, 2], vec![(1u32, 7u8)]),
        ];
        let md = parity_over_columns(&params, 2, &cols);
        println!("Felsenstein cherry protein (A=20) max|Δ|: {md:.3e}");
    }

    #[test]
    fn probspace_matches_logspace_balanced_protein() {
        let a = 20;
        let mut rng = Lcg(0x7777_8888);
        let params = balanced_params(a, &mut rng);
        let cols = vec![
            (vec![0, 1, 4, 2, 3, 5, 6], vec![(0u32, 1u8), (1, 3), (2, 9), (3, 15)]),
            (vec![0, 1, 4, 2, 3, 5, 6], vec![(0u32, 10u8), (1, 10), (2, 10), (3, 10)]),
            (vec![0, 1, 4, 2, 5, 6], vec![(0u32, 4u8), (1, 4), (2, 8)]), // leaf 3 gapped
        ];
        let md = parity_over_columns(&params, 6, &cols);
        println!("Felsenstein balanced protein (A=20) max|Δ|: {md:.3e}");
    }

    /// Numerically-stable logSumExp for the test.
    fn log_sum_exp(xs: &[f64]) -> f64 {
        let mut mx = f64::NEG_INFINITY;
        for &x in xs {
            if x > mx {
                mx = x;
            }
        }
        if mx == f64::NEG_INFINITY {
            return f64::NEG_INFINITY;
        }
        let mut acc = 0.0;
        for &x in xs {
            acc += (x - mx).dexp();
        }
        mx + acc.dln()
    }

    /// Rust-internal sanity for the up-down sweep: (1) the INSIDE read-out
    /// `down_log[root]` equals the standalone probspace profile (the P0.1-validated
    /// inside), and (2) the OUTSIDE messages are finite/structural where expected.
    /// The AUTHORITATIVE outside-pass gate is the TS↔Rust bit-parity test
    /// (`carried-clv` / `reattach-wholetree-peel` — the message convention is the
    /// reversible-model directional peel, tailored to the midpoint-PSWM
    /// reconstruction, so it is pinned against the validated TS sweep, not a
    /// textbook inside-outside identity).
    #[test]
    fn updown_inside_matches_profile_and_outside_finite() {
        for &a in &[4usize, 20usize] {
            let mut rng = Lcg(0xC0FFEE ^ (a as u64));
            let params = balanced_params(a, &mut rng);
            let branch = ProbspaceBranchMatrices::from_params(&params);
            let mut scratch = FelsensteinUpDownScratch::new(params.n_nodes, a);
            let residues: Vec<(Node, u8)> = vec![
                (0, (1 % a) as u8),
                (1, (3 % a) as u8),
                (2, (7 % a) as u8),
                (3, (2 % a) as u8),
            ];
            let nodes: Vec<Node> = vec![0, 1, 4, 2, 3, 5, 6];
            let root: Node = 6;
            let mut down = vec![0.0f64; params.n_nodes * a];
            let mut rest = vec![0.0f64; params.n_nodes * a];
            updown_column_probspace_into(
                &params, &branch, &nodes, &residues, root, &mut scratch, &mut down, &mut rest, None,
            );
            // (1) down_log[root] == the standalone probspace profile at root (inside parity).
            let rb = (root as usize) * a;
            let mut prof = vec![0.0f64; a];
            let mut ps = FelsensteinProbspaceScratch::new(params.n_nodes, a);
            column_log_profile_probspace_into(&params, &branch, &nodes, &residues, root, &mut ps, &mut prof);
            for s in 0..a {
                assert!((prof[s] - down[rb + s]).abs() < 1e-12, "down_log[root] != profile at s={s} (A={a})");
            }
            // (2) Every non-root node's restAtP has at least one finite (non −∞) entry
            //     (the outside message is not degenerate), and no NaN anywhere.
            for &c in &nodes {
                if c == root {
                    continue;
                }
                let cb = (c as usize) * a;
                let mut any_finite = false;
                for s in 0..a {
                    assert!(!rest[cb + s].is_nan(), "restAtP NaN at node {c} s={s} (A={a})");
                    if rest[cb + s].is_finite() {
                        any_finite = true;
                    }
                }
                assert!(any_finite, "restAtP all −∞ at node {c} (A={a})");
            }
            // sanity: the root evidence is finite.
            assert!(log_sum_exp(&down[rb..rb + a]).is_finite(), "root evidence not finite (A={a})");
            println!("up-down inside==profile + outside finite OK (A={a})");
        }
    }

    /// A genuinely REVERSIBLE 7-node fixture: one GTR generator `Q` reversible w.r.t. `π`, with each
    /// branch matrix `exp(Q·t)` at a DISTINCT `t`.
    ///
    /// ⛔⛔ This exists because `balanced_params` CANNOT carry the identity below, and that is the
    /// increment's finding.  Its `rand_log_branch` rows are random row-stochastic matrices and its
    /// `rand_log_pi` an unrelated random simplex, so detailed balance does not hold — ✔ MEASURED, on
    /// that fixture the root-invariance identity is satisfied at the two nodes whose PARENT IS THE
    /// ROOT and nowhere else (π is only in the right place there).  A reader who assumed "any valid
    /// Felsenstein fixture" would have concluded the engine's outside pass was wrong.
    fn reversible_params(a: usize) -> FelsensteinParams {
        // π: a deliberately NON-uniform simplex (a flat π makes the π-placement unobservable).
        let raw: Vec<f64> = (0..a).map(|i| 1.0 + (i as f64) * 0.37 + ((i * 7) % 5) as f64 * 0.11).collect();
        let z: f64 = raw.iter().sum();
        let pi: Vec<f64> = raw.iter().map(|v| v / z).collect();
        // Exchangeabilities: the a(a−1)/2 upper triangle, all positive and non-constant.
        let exch: Vec<f64> = (0..(a * (a - 1) / 2)).map(|k| 0.4 + ((k * 13) % 7) as f64 * 0.23).collect();
        let q_flat = crate::kernels::block_gibbs::build_gtr_q(&exch, &pi, true);
        let q = nalgebra::DMatrix::from_row_slice(a, a, &q_flat);
        let rev = crate::numerics::matexp::ReversibleExp::new(&q, &pi);
        let ts = [0.11_f64, 0.27, 0.43, 0.19, 0.33, 0.61];
        let mut lbm = vec![vec![]; 7];
        for (c, &t) in ts.iter().enumerate() {
            let m = rev.log_exp_at(t);
            let mut flat = vec![0.0f64; a * a];
            for i in 0..a {
                for j in 0..a {
                    flat[i * a + j] = m[(i, j)];
                }
            }
            lbm[c] = flat;
        }
        FelsensteinParams {
            alphabet_size: a,
            block_size: a,
            postorder: vec![0, 1, 4, 2, 3, 5, 6],
            children_of: vec![vec![], vec![], vec![], vec![], vec![0, 1], vec![2, 3], vec![4, 5]],
            log_branch_matrix_per_child: lbm,
            log_pi: pi.iter().map(|p| p.ln()).collect(),
            n_nodes: 7,
            obs_to_aug_offsets: vec![],
            obs_to_aug_flat: vec![],
        }
    }

    /// ★★ W12 port of `ts/__tests__/felsenstein-marginals.test.ts` — the ROOT-INVARIANCE readout
    /// identity, which CLOSES A STATED DEPENDENCY ON AN ORACLE THE PROGRAMME IS DELETING.
    ///
    /// ⛔ The sibling test's own doc comment says: *"The AUTHORITATIVE outside-pass gate is the TS↔Rust
    /// bit-parity test … so it is pinned against the validated TS sweep, NOT a textbook inside-outside
    /// identity."*  ⇒ after the retirement the outside pass would have NO oracle: what the sibling
    /// asserts is that the messages are finite and non-degenerate, which says nothing about what the
    /// outside pass is FOR.
    ///
    /// ★ The surviving spec claim, asserted here at EVERY non-root node:
    ///
    /// ```text
    /// logSumExp_s [ logπ_s + childUp_v[s] + restAtP_v[s] ] == ColumnLogProb
    /// ```
    ///
    /// — rooting a REVERSIBLE tree at any node gives the same likelihood.  A textbook identity,
    /// independent of this implementation, so it survives TypeScript: exactly what a replacement
    /// oracle needs.
    ///
    /// ⚠ The combine is at the EDGE, not the node: `restAtP_v` lives in the PARENT's state space (it
    /// is "everything except v's subtree, read AT p"), so v's inside must first be pulled UP through
    /// the p→v branch.  ✔ My first version combined `logπ + down[v] + rest[v]` — the TS convention,
    /// where `aOut` has ALREADY been pulled through — and it was wrong by 1.8 nats at the first leaf.
    /// The two implementations expose DIFFERENT points of the same sweep.
    #[test]
    fn the_node_marginals_read_the_same_column_likelihood_at_every_present_node() {
        for &a in &[4usize, 20usize] {
            let params = reversible_params(a);
            let branch = ProbspaceBranchMatrices::from_params(&params);
            let residues: Vec<(Node, u8)> = vec![
                (0, (1 % a) as u8),
                (1, (3 % a) as u8),
                (2, (7 % a) as u8),
                (3, (2 % a) as u8),
            ];
            let nodes: Vec<Node> = vec![0, 1, 4, 2, 3, 5, 6];
            let root: Node = 6;

            // The reference, from the INDEPENDENT single-pass pruner.
            let mut ps = FelsensteinProbspaceScratch::new(params.n_nodes, a);
            let reference = column_log_prob_probspace(&params, &branch, &nodes, &residues, root, &mut ps);
            assert!(reference.is_finite(), "the reference column likelihood is {reference} (A={a})");

            let mut scratch = FelsensteinUpDownScratch::new(params.n_nodes, a);
            let mut down = vec![0.0f64; params.n_nodes * a];
            let mut rest = vec![0.0f64; params.n_nodes * a];
            updown_column_probspace_into(
                &params, &branch, &nodes, &residues, root, &mut scratch, &mut down, &mut rest, None,
            );

            let (mut leaves, mut internals) = (0usize, 0usize);
            for &v in &nodes {
                if v == root {
                    continue;
                }
                let b = (v as usize) * a;
                let up = crate::engine::pull_up_log(
                    &params.log_branch_matrix_per_child[v as usize], &down[b..b + a], a,
                );
                let gamma: Vec<f64> = (0..a).map(|i| params.log_pi[i] + up[i] + rest[b + i]).collect();
                let got = log_sum_exp(&gamma);
                assert!(
                    (got - reference).abs() < 1e-9,
                    "the edge into node {v} (A={a}) reads {got}, the root reads {reference} — the \
                     tree is not root-invariant, so the outside message is wrong on that edge"
                );
                if params.children_of[v as usize].is_empty() { leaves += 1 } else { internals += 1 }
            }
            // ⛔ NON-VACUITY, split by node KIND: the identity must be exercised at internal nodes,
            //    where the outside message carries a genuine sibling product, not only at leaves.
            assert!(leaves >= 4, "only {leaves} leaves checked (A={a})");
            assert!(internals >= 2, "only {internals} non-root internal nodes — the outside pass is barely exercised");

            // ⛔ The fixture must really be reversible, or the identity above is not the one claimed.
            for &c in &[0usize, 4usize] {
                let m = &params.log_branch_matrix_per_child[c];
                for i in 0..a {
                    for j in 0..a {
                        let lhs = params.log_pi[i] + m[i * a + j];
                        let rhs = params.log_pi[j] + m[j * a + i];
                        assert!((lhs - rhs).abs() < 1e-9, "branch {c} is not reversible at ({i},{j})");
                    }
                }
            }
        }
    }

    #[test]
    fn probspace_whole_msa_matches_sum() {
        let a = 20;
        let mut rng = Lcg(0x9999_AAAA);
        let params = balanced_params(a, &mut rng);
        let branch = ProbspaceBranchMatrices::from_params(&params);
        let mut ps_scratch = FelsensteinProbspaceScratch::new(params.n_nodes, a);
        let mut log_scratch = FelsensteinScratch::new(params.n_nodes, a);
        let cols: Vec<(Vec<Node>, Vec<(Node, u8)>)> = vec![
            (vec![0, 1, 4, 2, 3, 5, 6], vec![(0u32, 1u8), (1, 2), (2, 3), (3, 4)]),
            (vec![0, 1, 4, 2, 3, 5, 6], vec![(0u32, 5u8), (1, 6), (2, 7), (3, 8)]),
            (vec![0, 1, 4, 6], vec![(0u32, 9u8), (1, 10)]), // clade 5 gapped
        ];
        let mut log_total = 0.0;
        for (nodes, residues) in &cols {
            if !nodes.contains(&6) {
                continue;
            }
            log_total += column_log_prob(&params, nodes, residues, 6, &mut log_scratch);
        }
        let ps_total =
            felsenstein_msa_log_likelihood_probspace(&params, &branch, &cols, 6, &mut ps_scratch);
        assert!((log_total - ps_total).abs() < 1e-9, "MSA Δ={}", (log_total - ps_total).abs());
    }

    /// ★★ **W12 port of `ts/__tests__/felsenstein-probspace.test.ts` — the two things the tests above
    /// structurally cannot reach.**
    ///
    /// The census claimed the Rust module already covered *"every structural case the TS suite
    /// covers"*. ✔ Measured 2026-11-29, wrong on two counts:
    ///
    /// ⛔ **(1) NO REAL GENERATOR.** `rand_log_branch` builds a random ROW-STOCHASTIC matrix straight
    /// from an LCG. That is a valid transition matrix but it is not `exp(Q·t)`: its rows carry no
    /// relationship to any equilibrium, so the reversibility structure a real generator induces —
    /// `π_i P_ij = π_j P_ji`, the near-identity at small `t`, the strongly off-diagonal mass at large
    /// `t` — is never present. The reference drives JC69, a GTR-ish `Q_ij = r·π_j`, and LG08.
    ///
    /// ⛔ **(2) NO DEPTH-3 TREE.** The fixtures are a 3-node cherry and a 7-node depth-2 balanced tree;
    /// the reference also runs an 8-taxon depth-3 tree. This adds it — for INPUT BREADTH.
    ///
    /// ⚠⚠ **AND A CORRECTION TO MY OWN FIRST CLAIM, which said depth-3 reaches the rescaling cascade
    /// that depth-2 cannot.** ✔ MEASURED: it does not, and neither does any other test here. With the
    /// rescale at `:227` disabled outright, **all eleven tests in this module still pass** — so none of
    /// them exercises the rescaling at all. Three levels is nowhere near f64's underflow floor. The
    /// depth at which it bites is measured and pinned by
    /// [`probspace_rescaling_is_required_on_a_deep_tree`]; what THIS test adds is a real generator and
    /// a deeper topology, not rescaling pressure.
    ///
    /// ⚠ The alphabet here is DNA + protein rather than reading `lg.json`: the property under test is
    /// the probspace/log-space IDENTITY, which is generator-agnostic, and a test that read a model
    /// file would couple this module to `ts/__tests__/__data__/` — a directory bound for the attic.
    #[test]
    fn probspace_matches_logspace_under_a_real_generator_and_a_depth_3_tree() {
        use crate::numerics::matexp::ReversibleExp;
        use nalgebra::DMatrix;

        /// JC69: every off-diagonal equal, rows summing to zero, uniform equilibrium.
        fn jc69(a: usize) -> (Vec<f64>, Vec<f64>) {
            let mut q = vec![0.0; a * a];
            for (i, row) in q.chunks_mut(a).enumerate() {
                for (j, v) in row.iter_mut().enumerate() {
                    *v = if i == j { -1.0 } else { 1.0 / (a as f64 - 1.0) };
                }
            }
            (q, vec![1.0 / a as f64; a])
        }

        /// The reference's GTR-ish generator `Q_ij = r·π_j` with a NON-uniform π — reversible, and
        /// (unlike JC69) its equilibrium actually distinguishes the states.
        fn f81_like(a: usize) -> (Vec<f64>, Vec<f64>) {
            let raw: Vec<f64> = (0..a).map(|i| 1.0 + (i % 5) as f64 * 0.7).collect();
            let tot: f64 = raw.iter().sum();
            let pi: Vec<f64> = raw.iter().map(|x| x / tot).collect();
            let mut q = vec![0.0; a * a];
            for i in 0..a {
                let mut off = 0.0;
                for j in 0..a {
                    if i != j {
                        q[i * a + j] = pi[j];
                        off += pi[j];
                    }
                }
                q[i * a + i] = -off;
            }
            (q, pi)
        }

        /// `log exp(Q·t)` in row-major order — the thing `rand_log_branch` is NOT.
        fn log_p(q: &[f64], pi: &[f64], a: usize, t: f64) -> Vec<f64> {
            let rev = ReversibleExp::new(&DMatrix::from_row_slice(a, a, q), pi);
            let m = rev.log_exp_at(t);
            let mut out = vec![0.0; a * a];
            for i in 0..a {
                for j in 0..a {
                    out[i * a + j] = m[(i, j)];
                }
            }
            out
        }

        // ⛔ DEPTH-3, 8 leaves: 0..7 leaves, 8..11 cherries, 12/13 the two halves, 14 the root.
        //    Postorder = children strictly before parents.
        fn depth3_params(a: usize, q: &[f64], pi: &[f64], lens: &[f64]) -> FelsensteinParams {
            let mut lbm: Vec<Vec<f64>> = vec![vec![]; 15];
            for (c, &t) in lens.iter().enumerate().take(14) {
                lbm[c] = log_p(q, pi, a, t);
            }
            FelsensteinParams {
                alphabet_size: a,
                block_size: a,
                postorder: vec![0, 1, 8, 2, 3, 9, 12, 4, 5, 10, 6, 7, 11, 13, 14],
                children_of: vec![
                    vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![], // 0-7 leaves
                    vec![0, 1],   // 8
                    vec![2, 3],   // 9
                    vec![4, 5],   // 10
                    vec![6, 7],   // 11
                    vec![8, 9],   // 12
                    vec![10, 11], // 13
                    vec![12, 13], // 14 root
                ],
                log_branch_matrix_per_child: lbm,
                log_pi: pi.iter().map(|p| p.ln()).collect(),
                n_nodes: 15,
                obs_to_aug_offsets: vec![],
                obs_to_aug_flat: vec![],
            }
        }

        // Branch lengths spanning four decades: the near-identity regime (1e-3) where probspace is
        // least stressed, and the near-equilibrium one (1.5) where the deepest CLVs are smallest.
        let lens = [0.3, 0.05, 0.4, 0.02, 0.25, 0.6, 0.1, 0.35, 0.2, 0.15, 0.5, 0.08, 1.5, 0.001];

        let mut checked = 0usize;
        for (a, label) in [(4usize, "DNA"), (20, "protein")] {
            for (q, pi, gen) in [(jc69(a).0, jc69(a).1, "JC69"), (f81_like(a).0, f81_like(a).1, "F81-like")] {
                let params = depth3_params(a, &q, &pi, &lens);
                let branch = ProbspaceBranchMatrices::from_params(&params);
                let mut ps = FelsensteinProbspaceScratch::new(params.n_nodes, a);
                let mut ls = FelsensteinScratch::new(params.n_nodes, a);
                let all: Vec<Node> = (0..15u32).collect();

                let cols: Vec<(Vec<Node>, Vec<(Node, u8)>)> = vec![
                    // full column
                    (all.clone(), (0..8u32).map(|n| (n, (n as u8 * 3) % a as u8)).collect()),
                    // all leaves the same residue — the maximal-CLV case
                    (all.clone(), (0..8u32).map(|n| (n, 1u8)).collect()),
                    // a gapped clade: nodes 10/11/13 and leaves 4..7 absent
                    (vec![0, 1, 8, 2, 3, 9, 12, 14], (0..4u32).map(|n| (n, (n as u8 + 2) % a as u8)).collect()),
                    // a single leaf present — the deepest, most rescaling-sensitive read-out
                    (vec![0, 8, 12, 14], vec![(0u32, 2u8)]),
                ];

                for (k, (nodes, residues)) in cols.iter().enumerate() {
                    let lv = column_log_prob(&params, nodes, residues, 14, &mut ls);
                    let pv = column_log_prob_probspace(&params, &branch, nodes, residues, 14, &mut ps);
                    assert!(
                        lv.is_finite() && pv.is_finite(),
                        "{label}/{gen} col {k}: non-finite (log={lv}, probspace={pv})"
                    );
                    assert!(
                        (lv - pv).abs() < 1e-9,
                        "{label}/{gen} col {k}: probspace {pv} vs log-space {lv} (Δ={:.3e}) — a depth-3 \
                         disagreement is the rescaling cascade, which depth-2 fixtures cannot reach",
                        (lv - pv).abs()
                    );
                    checked += 1;
                }
            }
        }
        // ⛔ NON-VACUITY: if the column set or the generator loop ever emptied, every assertion above
        //    would vanish silently. 2 alphabets × 2 generators × 4 columns.
        assert_eq!(checked, 16, "the comparison matrix shrank to {checked} cells");
    }

    /// ★★ **The rescaling is REQUIRED here — and was exercised by nothing before this.**
    ///
    /// ⛔ ✔ MEASURED 2026-11-30: with the rescale at `:227` disabled, every other test in this module
    /// still passes. The probspace peel carries a per-node SCALE instead of working in logs, so its
    /// whole reason for existing is that a long chain of multiplications underflows — and no fixture
    /// was deep enough to make that happen. A depth-2 or depth-3 tree lands around `logL ≈ −13 … −130`,
    /// comfortably inside f64.
    ///
    /// The measured threshold, on a 20-state JC69 caterpillar at branch length 0.5:
    ///
    /// | levels | logL | probspace WITHOUT rescaling |
    /// |---|---|---|
    /// | 40 | −130.3 | agrees |
    /// | 120 | −391.6 | agrees |
    /// | **300** | **−979.5** | **`-inf`** |
    ///
    /// ⇒ 300 levels puts the running product past `ln(f64::MIN_POSITIVE) ≈ −708`, the CLV flushes to
    /// zero, and the read-out is `-inf` against a perfectly finite true answer. That is a SILENT WRONG
    /// ANSWER of the worst kind — a likelihood of zero for a state the chain can reach — and it is what
    /// this test pins.
    ///
    /// ⚠ A caterpillar rather than a balanced tree ON PURPOSE: depth is what accumulates scale, and a
    /// balanced tree deep enough to underflow would need 2^300 leaves.
    #[test]
    fn probspace_rescaling_is_required_on_a_deep_tree() {
        use crate::numerics::matexp::ReversibleExp;
        use nalgebra::DMatrix;

        let a = 20usize;
        let levels = 300usize;
        let t = 0.5f64;

        let mut q = vec![0.0f64; a * a];
        for (i, row) in q.chunks_mut(a).enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = if i == j { -1.0 } else { 1.0 / (a as f64 - 1.0) };
            }
        }
        let pi = vec![1.0 / a as f64; a];
        let lp = {
            let rev = ReversibleExp::new(&DMatrix::from_row_slice(a, a, &q), &pi);
            let m = rev.log_exp_at(t);
            let mut o = vec![0.0f64; a * a];
            for i in 0..a {
                for j in 0..a {
                    o[i * a + j] = m[(i, j)];
                }
            }
            o
        };

        // Caterpillar: leaf k (0..levels) hangs off internal node `levels + k`, which also carries the
        // previous internal node as its second child — a chain `levels` deep.
        let n = 2 * levels + 1;
        let mut children: Vec<Vec<Node>> = vec![vec![]; n];
        let mut lbm: Vec<Vec<f64>> = vec![vec![]; n];
        let mut postorder: Vec<Node> = Vec::with_capacity(2 * levels);
        for k in 0..levels {
            let internal = (levels + k) as Node;
            let leaf = k as Node;
            children[internal as usize].push(leaf);
            lbm[leaf as usize] = lp.clone();
            if k > 0 {
                let prev = (levels + k - 1) as Node;
                children[internal as usize].push(prev);
                lbm[prev as usize] = lp.clone();
            }
            postorder.push(leaf);
            postorder.push(internal);
        }
        let root = (2 * levels - 1) as Node;
        let params = FelsensteinParams {
            alphabet_size: a,
            block_size: a,
            postorder: postorder.clone(),
            children_of: children,
            log_branch_matrix_per_child: lbm,
            log_pi: pi.iter().map(|p| p.ln()).collect(),
            n_nodes: n,
            obs_to_aug_offsets: vec![],
            obs_to_aug_flat: vec![],
        };
        let residues: Vec<(Node, u8)> = (0..levels).map(|k| (k as Node, (k % a) as u8)).collect();

        let branch = ProbspaceBranchMatrices::from_params(&params);
        let mut ps = FelsensteinProbspaceScratch::new(params.n_nodes, a);
        let mut ls = FelsensteinScratch::new(params.n_nodes, a);
        let lv = column_log_prob(&params, &postorder, &residues, root, &mut ls);
        let pv = column_log_prob_probspace(&params, &branch, &postorder, &residues, root, &mut ps);

        // ⛔ The load-bearing assertion: FINITE. Without rescaling this is `-inf`.
        assert!(
            pv.is_finite(),
            "probspace returned {pv} on a {levels}-level tree — the per-node rescaling did not fire, so \
             the CLV underflowed to zero and a reachable state scored likelihood 0"
        );
        assert!((lv - pv).abs() < 1e-6, "deep tree: log-space {lv} vs probspace {pv}");

        // ⛔ NON-VACUITY: the tree must actually be deep enough to need rescaling, or this is just
        //    another shallow case. ln(f64::MIN_POSITIVE) ≈ −708.4.
        assert!(
            lv < -709.0,
            "the fixture scores {lv}, which is INSIDE f64's range — it no longer exercises rescaling, \
             and the assertion above has gone vacuous"
        );
    }

    /// Micro-benchmark: probspace vs log-space ns/column at protein scale (A=20),
    /// balanced 4-leaf tree.  Printed with `cargo test -- --nocapture`.
    #[test]
    fn probspace_speedup_protein() {
        let a = 20;
        let mut rng = Lcg(0xF00D_5678);
        let params = balanced_params(a, &mut rng);
        let branch = ProbspaceBranchMatrices::from_params(&params);
        let nodes = vec![0, 1, 4, 2, 3, 5, 6];
        let residues = vec![(0u32, 1u8), (1, 3), (2, 9), (3, 15)];

        let mut ps_scratch = FelsensteinProbspaceScratch::new(params.n_nodes, a);
        let mut log_scratch = FelsensteinScratch::new(params.n_nodes, a);
        // warm-up + correctness.
        let log_v = column_log_prob(&params, &nodes, &residues, 6, &mut log_scratch);
        let ps_v =
            column_log_prob_probspace(&params, &branch, &nodes, &residues, 6, &mut ps_scratch);
        assert!((log_v - ps_v).abs() < 1e-9);

        let reps = 20_000u32;
        let mut acc = 0.0f64;
        let t0 = Instant::now();
        for _ in 0..reps {
            acc += column_log_prob(&params, &nodes, &residues, 6, &mut log_scratch);
        }
        let log_ns = t0.elapsed().as_nanos() as f64 / reps as f64;

        let t1 = Instant::now();
        for _ in 0..reps {
            acc += column_log_prob_probspace(&params, &branch, &nodes, &residues, 6, &mut ps_scratch);
        }
        let ps_ns = t1.elapsed().as_nanos() as f64 / reps as f64;

        std::hint::black_box(acc);
        println!(
            "Felsenstein A=20 (4-leaf balanced): log-space={log_ns:.0} ns/col  \
             probspace={ps_ns:.0} ns/col ({:.2}×)",
            log_ns / ps_ns
        );
    }

    /// INC-O3 DB-NEUTRALITY GATE for the up-down sweep.  The Throughput path (O2c's `--fast` reassociated
    /// `wide::f64x4` `dot_fast_reassoc`, and any future O3 sweep reordering) must stay within a tight
    /// tolerance of the Audit path: a reassociation preserves the value up to float, so the sampler's
    /// acceptance probabilities match to tolerance (DB-neutral; only measure-zero accept flips, which the
    /// governing plan permits for the throughput tier).  The `engine-logsub-parity` backstop pins Audit
    /// EXACTLY to TS but runs the lib at its Audit default, so it CANNOT see the Audit↔Throughput delta —
    /// THIS test bounds it.  It also retroactively validates O2c (landed with "Audit 0.00e+0 + reasoning",
    /// no formal throughput gate until now) and is the harness every subsequent O3 sweep reordering lands
    /// against.
    #[test]
    fn updown_sweep_throughput_db_neutral_vs_audit() {
        use crate::numerics::exec_mode::{ExecModeGuard, ExecMode};
        // ★ This test used to call `exec_mode::set_mode` directly, WITHOUT taking EXEC_MODE_TEST_LOCK —
        // racing the four engine tests that do take it (a latent flake that surfaced as a trajectory-digest
        // mismatch once cargo's scheduling shifted).  The guard holds the lock for the whole test and
        // restores Audit on drop, so neither obligation can be forgotten.
        let mode_guard = ExecModeGuard::audit();
        for &a in &[4usize, 20usize] {
            let mut rng = Lcg(0x00DB_0000 ^ (a as u64));
            let params = balanced_params(a, &mut rng);
            let branch = ProbspaceBranchMatrices::from_params(&params);
            let nodes: Vec<Node> = vec![0, 1, 4, 2, 3, 5, 6];
            let residues: Vec<(Node, u8)> =
                vec![(0, (1 % a) as u8), (1, (3 % a) as u8), (2, (7 % a) as u8), (3, (2 % a) as u8)];
            let root: Node = 6;
            let run = |mode: ExecMode| {
                mode_guard.set(mode);
                let mut scratch = FelsensteinUpDownScratch::new(params.n_nodes, a);
                let mut down = vec![0.0f64; params.n_nodes * a];
                let mut rest = vec![0.0f64; params.n_nodes * a];
                updown_column_probspace_into(
                    &params, &branch, &nodes, &residues, root, &mut scratch, &mut down, &mut rest, None,
                );
                (down, rest)
            };
            let (da, ra) = run(ExecMode::Audit);
            let (dt, rt) = run(ExecMode::Throughput);
            mode_guard.set(ExecMode::Audit); // back to the default for the next `a` (the guard also restores on drop)
            let mut maxd = 0.0f64;
            for i in 0..da.len() {
                if da[i].is_finite() && dt[i].is_finite() {
                    maxd = maxd.max((da[i] - dt[i]).abs());
                } else {
                    assert_eq!(da[i].is_finite(), dt[i].is_finite(), "down finiteness mismatch at [{i}] (A={a})");
                }
                if ra[i].is_finite() && rt[i].is_finite() {
                    maxd = maxd.max((ra[i] - rt[i]).abs());
                } else {
                    assert_eq!(ra[i].is_finite(), rt[i].is_finite(), "restAtP finiteness mismatch at [{i}] (A={a})");
                }
            }
            println!("INC-O3 up-down sweep Audit-vs-Throughput max|Δ| (A={a}): {maxd:.3e}");
            assert!(maxd < 1e-9, "throughput sweep Δ={maxd:.3e} exceeds DB-neutral tol 1e-9 (A={a})");
        }
    }
}
