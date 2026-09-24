//! Rescaled probability-space Felsenstein pruning — the fast Rust counterpart of
//! the log-space [`crate::felsenstein::column_log_prob`], and the port of the
//! validated TypeScript reference `ts/felsenstein-probspace.ts`
//! (`columnLogProbProbspace` / `felsensteinMSALogLikelihoodProbspace`).
//!
//! The log-space pruning spends a per-internal-node, per-symbol `logSumExp` over
//! the substitution block for EVERY child (the block reduction), so a single
//! column pays O(N·A²) transcendentals — the dominant cost of a substitution
//! re-score.  This runs the SAME pruning recurrence in LINEAR probability space:
//! the per-branch log-exponentials `log exp(Q·ℓ)` are exponentiated back to
//! probabilities ONCE ([`ProbspaceBranchMatrices`], built from the same
//! [`crate::felsenstein::FelsensteinParams`] — NO new matrix exponentials), so
//! the per-node CLV combine is a plain mul-add block reduction with ZERO per-cell
//! transcendentals.  Numerical range is held by a per-node RESCALE by the CLV max
//! with a running `log_scale` (the `crate::dynfield` `mm_rescale` pattern), and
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

use crate::felsenstein::FelsensteinParams;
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
    pub fn from_params(params: &FelsensteinParams) -> Self {
        let per_child: Vec<Vec<f64>> = params
            .log_branch_matrix_per_child
            .iter()
            .map(|lbm| lbm.iter().map(|&v| v.exp()).collect())
            .collect();
        let pi: Vec<f64> = params.log_pi.iter().map(|&v| v.exp()).collect();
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
}

impl FelsensteinProbspaceScratch {
    pub fn new(n_nodes: usize, alphabet_size: usize) -> Self {
        Self {
            clv: vec![0.0; n_nodes * alphabet_size],
            log_scale: vec![0.0; n_nodes],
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
            }
        } else {
            for c in 0..n_blocks {
                scratch.clv[base + obs as usize + c * bs] = 1.0;
            }
        }
    }

    // --- Postorder pruning ---
    // `column_nodes` is the membership set.  It is small (≤ n_nodes) and the
    // membership test is done with a pre-cleared boolean buffer reused via the
    // clv indices — but to avoid a per-call allocation we test membership by a
    // linear precompute into log_scale's sign is unsafe; instead use a small
    // stack-free membership by marking.  We reuse a dedicated marker in
    // `log_scale`?  No — keep correctness simple & allocation-free by encoding
    // membership in a reused bitset built ONCE per column into a scratch we own.
    //
    // The postorder is short; we test membership against `column_nodes` via a
    // membership buffer packed into the first `n_nodes` of a reused vector.  To
    // stay allocation-free in the DP we mark membership in the (already-cleared)
    // log_scale-adjacent `in_col` — but we don't have one.  So we test with a
    // linear scan ONLY at the (few) node visits, NOT per cell: this is O(N) per
    // node-visit membership at worst O(N²) node-visits total, which is off the
    // hot per-cell path (the per-cell work is the A×bs reduction).  For the
    // child-membership test we do the same.  No per-cell allocation, no per-cell
    // visits().
    let in_col = |node: Node| -> bool { column_nodes.contains(&node) };

    for &node in params.postorder.iter() {
        if !in_col(node) {
            continue;
        }
        let children = &params.children_of[node as usize];
        if children.is_empty() {
            continue; // leaf: CLV already set
        }
        let node_base = (node as usize) * a;
        let mut child_log_scale_sum = 0.0f64;
        for &child in children {
            if !in_col(child) {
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
                let mut msg = 0.0f64;
                for k in 0..bs {
                    msg += mat[row_base + k] * scratch.clv[child_base + block_start + k];
                }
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
            scratch.log_scale[node as usize] = child_log_scale_sum + mx.ln();
        } else {
            scratch.log_scale[node as usize] = child_log_scale_sum;
        }
    }
}

/// Compute one column's Felsenstein log-likelihood via rescaled linear-space
/// pruning — the probability-space equivalent of
/// [`crate::felsenstein::column_log_prob`].  Same inputs (same params, same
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
        sum.ln() + scratch.log_scale[root as usize]
    } else {
        f64::NEG_INFINITY
    }
}

/// Compute one column's per-symbol UN-priored log-profile at `subtree_root` via
/// the rescaled probability-space prune — the probability-space equivalent of
/// [`crate::felsenstein::column_log_profile_into`] followed by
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
            v.ln() + log_scale_root
        } else {
            f64::NEG_INFINITY
        };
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
    use crate::felsenstein::{column_log_prob, column_log_profile_into, FelsensteinScratch};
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
                m[i * a + j] = (w[j] / sum).ln();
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
        w.iter().map(|&v| (v / sum).ln()).collect()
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
}
