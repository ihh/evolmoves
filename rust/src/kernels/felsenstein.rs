//! Felsenstein pruning algorithm: column-wise likelihood under a
//! continuous-time Markov substitution model on a rooted tree.
//!
//! Mirrors `ts/felsenstein.ts`.  The hot path is the postorder
//! traversal that accumulates conditional log-likelihoods bottom-up:
//!
//!   F[node][symbol] = log P(observed leaves in subtree(node) | node = symbol)
//!
//! For each internal node, with children `c₁, c₂, ...`,
//!
//!   F[node][s] = Σ_i log Σ_t exp(log P_branch(s → t; child_i) + F[c_i][t])
//!
//! Leaves: F[leaf][observed_sym] = 0, all other F[leaf][s] = -∞.
//!
//! Final column log-prob: `log Σ_s π_s · exp(F[root][s])`.

use crate::numerics::math::log_sum_exp;
use crate::tree::Node;

/// Precomputed Felsenstein parameters for one tree topology +
/// branch-length set.  Build once per `(tree, bls, rate_matrix)`
/// combination, reuse across MSA columns.
///
/// `Clone` supports the branch-ω "Route-A masked params" (build one params per ω-class, then merge
/// per-branch matrices from the branch's assigned class into a class-0 clone) — all fields are plain
/// owned data (`Vec`/`usize`), so the derive is a straight deep copy.
#[derive(Clone)]
pub struct FelsensteinParams {
    pub alphabet_size: usize,
    /// Per-class block size for site-class mixtures (immutable classes).
    /// The augmented alphabet is `C` contiguous blocks of `block_size`
    /// states; a source state `s` can only transition within its block
    /// `[⌊s/block_size⌋·block_size, +block_size)` (cross-block entries are
    /// −∞).  Restricting the pruning inner sum to the block makes it
    /// O(C·A²) instead of O((C·A)²).  For a single-class (irreducible)
    /// matrix this equals `alphabet_size` (one block) and is a no-op.
    pub block_size: usize,
    /// Per-node postorder ranking.  `postorder[i]` is the i-th node
    /// to visit (leaves first, root last).
    pub postorder: Vec<Node>,
    /// `children_of[n]` is the list of children of node `n` (in tree
    /// direction, so excluding the parent).  Empty for leaves.
    pub children_of: Vec<Vec<Node>>,
    /// Per-child branch log-transition matrix, BLOCK-PACKED: `numBlocks`
    /// (= `alphabet_size / block_size`) contiguous `block_size × block_size`
    /// row-major blocks — the block diagonal of the augmented matrix, never the
    /// dense `alphabet_size × alphabet_size` (the off-block entries are −∞).
    /// Length per child = `numBlocks · block_size²` = `alphabet_size · block_size`.
    /// Entry for parent `s`, child `t` (both in block `b = s/block_size`) is at
    /// `b·block_size² + (s%block_size)·block_size + (t%block_size)`.  Single-class
    /// ⇒ `block_size == alphabet_size` ⇒ the familiar dense `a×a` layout.
    pub log_branch_matrix_per_child: Vec<Vec<f64>>,
    /// Equilibrium log-prior on the root.
    pub log_pi: Vec<f64>,
    /// Number of nodes in the tree (so callers can allocate per-node
    /// buffers).
    pub n_nodes: usize,
    /// IUPAC observation-expansion table (CSR).  For observed symbol `o`,
    /// `obs_to_aug_flat[obs_to_aug_offsets[o] .. obs_to_aug_offsets[o+1]]` is the
    /// set of augmented states a leaf observing `o` lights up — already
    /// including the C site-class replicates and any IUPAC degeneracy (a
    /// degenerate code maps to the union of its constituent bases' states).
    /// EMPTY ⇒ fall back to the legacy `{obs, obs+block_size, …}` block
    /// replication (no degenerate support).  Built host-side from
    /// `buildObservationMap` (ts/felsenstein.ts) so the three tiers share one
    /// source of truth.
    pub obs_to_aug_offsets: Vec<u32>,
    pub obs_to_aug_flat: Vec<u32>,
}

/// Reusable per-column Felsenstein matrix.  Allocate once, reuse
/// across MSA columns.
pub struct FelsensteinScratch {
    /// `matrix[n][s]` for n in [0, n_nodes) and s in [0, alphabet).
    /// Row-major: index `n * alphabet_size + s`.
    pub matrix: Vec<f64>,
    /// Per-symbol scratch buffer for the LSE step.
    pub child_buf: Vec<f64>,
    pub alphabet_size: usize,
    pub n_nodes: usize,
}

impl FelsensteinScratch {
    pub fn new(n_nodes: usize, alphabet_size: usize) -> Self {
        Self {
            matrix: vec![f64::NEG_INFINITY; n_nodes * alphabet_size],
            child_buf: vec![f64::NEG_INFINITY; alphabet_size],
            alphabet_size,
            n_nodes,
        }
    }

    /// Reset matrix entries to 0 for nodes IN the column (so the
    /// postorder accumulator works) and `-∞` for nodes NOT in the
    /// column (so they don't contribute).  Then write observation
    /// indicators for leaves with observed residues.
    pub fn reset_for_column(&mut self, column_nodes: &[Node], leaf_residues: &[(Node, u8)],
                            block_size: usize, obs_to_aug_offsets: &[u32], obs_to_aug_flat: &[u32]) {
        // Set ALL cells to 0 first (so internal nodes start neutral).
        for v in self.matrix.iter_mut() {
            *v = 0.0;
        }
        // For leaves with observations, force log P(obs | leaf=s) = 0 for the
        // states consistent with the observed residue, −∞ otherwise.
        //
        // Two encodings, identical for canonical residues:
        //  - Table-driven (obs_to_aug_offsets non-empty): the leaf lights up
        //    exactly `obs_to_aug_flat[offsets[obs]..offsets[obs+1]]` — the
        //    augmented states for `obs`, already including the C site-class
        //    replicates AND any IUPAC degeneracy (a degenerate `obs` ≥ baseSize
        //    maps to the union of its constituent bases' states).
        //  - Legacy (empty table): the observed residue maps to its local state
        //    in EVERY class block (`{obs, obs+block_size, …}`).  No degeneracy.
        let use_table = !obs_to_aug_offsets.is_empty();
        let n_blocks = self.alphabet_size / block_size;
        for &(leaf, obs) in leaf_residues {
            let base = (leaf as usize) * self.alphabet_size;
            for s in 0..self.alphabet_size {
                self.matrix[base + s] = f64::NEG_INFINITY;
            }
            if use_table {
                let o = obs as usize;
                if o + 1 < obs_to_aug_offsets.len() {
                    let start = obs_to_aug_offsets[o] as usize;
                    let end = obs_to_aug_offsets[o + 1] as usize;
                    for &aug in &obs_to_aug_flat[start..end] {
                        self.matrix[base + aug as usize] = 0.0;
                    }
                } else {
                    // A lookup MISS used to fall through silently, leaving this leaf's row all −∞ — a zero
                    // column likelihood manufactured by an INCOHERENT (generator, table) pair rather than by
                    // the data.  The branch already existed, so naming it is free.  (The probspace twin in
                    // `felsenstein_probspace.rs` carries the same panic.)
                    panic!(
                        "Felsenstein leaf fill: observed symbol {o} is outside the observation table \
                         (covers 0..{}) — an incoherent (generator, table) pair, not a data condition.",
                        obs_to_aug_offsets.len().saturating_sub(1)
                    );
                }
            } else {
                for c in 0..n_blocks {
                    self.matrix[base + obs as usize + c * block_size] = 0.0;
                }
            }
        }
        // Nodes NOT in this column should leave their contribution as
        // 0 (acts as identity under multiplication = logSumExp+0 in
        // log space).  The `column_nodes` filter at internal-node
        // visits below ensures we only propagate from in-column
        // children.
        let _ = column_nodes; // currently informational; filtering happens at the visit site
    }

    /// Read a node's column profile.
    pub fn node_profile(&self, node: Node) -> &[f64] {
        let base = (node as usize) * self.alphabet_size;
        &self.matrix[base..base + self.alphabet_size]
    }
}

/// Compute one column's Felsenstein log-likelihood under the given
/// tree + parameters.  `column_nodes` is the set of nodes present in
/// this column (the TS reference's `MSAColumn.has(node)` check):
/// internal nodes not in this set are skipped.  `leaf_residues` is
/// the per-leaf observed residue.  `root` is the root node id.
///
/// Mirrors `ColumnLogProb` in `ts/felsenstein.ts:196-207`.
pub fn column_log_prob(
    params: &FelsensteinParams,
    column_nodes: &[Node],
    leaf_residues: &[(Node, u8)],
    root: Node,
    scratch: &mut FelsensteinScratch,
) -> f64 {
    column_log_profile_into(params, column_nodes, leaf_residues, root, scratch);
    // Final: logSumExp(log_pi[s] + F[root][s] for s in 0..A)
    let root_profile = scratch.node_profile(root);
    let mut acc = vec![f64::NEG_INFINITY; params.alphabet_size];
    for s in 0..params.alphabet_size {
        acc[s] = params.log_pi[s] + root_profile[s];
    }
    log_sum_exp(&acc)
}

/// Compute one column's root-node log profile (the unprior-weighted
/// per-symbol log P(leaves | root=s)).  Equivalent to
/// `ColumnLogProfile` in `ts/felsenstein.ts:175-185`.  Writes the
/// per-node matrix into `scratch.matrix`.
pub fn column_log_profile_into(
    params: &FelsensteinParams,
    column_nodes: &[Node],
    leaf_residues: &[(Node, u8)],
    _root: Node,
    scratch: &mut FelsensteinScratch,
) {
    scratch.reset_for_column(column_nodes, leaf_residues, params.block_size,
                             &params.obs_to_aug_offsets, &params.obs_to_aug_flat);

    let a = params.alphabet_size;
    // Postorder traversal: visit leaves first, then internal nodes.
    let column_set: std::collections::HashSet<Node> = column_nodes.iter().copied().collect();

    for &node in params.postorder.iter() {
        // Skip nodes not in the column (mirrors TS `if (!msaColumn.has(node)) continue;`).
        if !column_set.contains(&node) {
            continue;
        }
        let children = &params.children_of[node as usize];
        if children.is_empty() {
            // Leaf: already set by reset_for_column.
            continue;
        }
        // For each parent symbol s, accumulate log Σ_t (P_t→s · F[c][t]) across each child.
        let base_node = (node as usize) * a;
        for s in 0..a {
            let mut log_likelihood_for_s = 0.0;
            for &child in children {
                if !column_set.contains(&child) {
                    continue;
                }
                // `lbm` is the BLOCK-PACKED per-child log-exp: `numBlocks`
                // contiguous bs×bs blocks (row-major), never the dense a×a
                // augmented matrix.  Confine the sum to s's block (cross-block
                // transitions are −∞): exact, and O(C·A²) overall.  Single-class
                // ⇒ bs == a, b == 0, row_base == s*a ⇒ identical to the dense loop.
                let lbm = &params.log_branch_matrix_per_child[child as usize];
                let child_base = (child as usize) * a;
                let bs = params.block_size;
                let b = s / bs; // block containing parent symbol s
                let block_start = b * bs; // global start of that block
                let row_base = b * bs * bs + (s - block_start) * bs; // block-packed row offset
                for k in 0..bs {
                    let t = block_start + k;
                    scratch.child_buf[k] = scratch.matrix[child_base + t] + lbm[row_base + k];
                }
                log_likelihood_for_s += log_sum_exp(&scratch.child_buf[0..bs]);
            }
            scratch.matrix[base_node + s] += log_likelihood_for_s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerics::detm::DetMath;

    /// Trivial 1-leaf "tree": just a leaf, no branches.  The column
    /// log-prob with observation `s` should be `log π_s`.
    #[test]
    fn single_leaf_no_branches() {
        let a = 4;
        let params = FelsensteinParams {
            alphabet_size: a,
            block_size: a,
            postorder: vec![0],
            children_of: vec![vec![]],
            log_branch_matrix_per_child: vec![vec![]],
            log_pi: (0..a).map(|_| (1.0_f64 / a as f64).dln()).collect(),
            n_nodes: 1,
            obs_to_aug_offsets: vec![],
            obs_to_aug_flat: vec![],
        };
        let mut scratch = FelsensteinScratch::new(1, a);
        let col_log_prob = column_log_prob(&params, &[0], &[(0, 2)], 0, &mut scratch);
        let expected = (0.25_f64).dln();
        assert!(
            (col_log_prob - expected).abs() < 1e-15,
            "got {col_log_prob}, expected {expected}"
        );
    }

    /// Two-leaf tree (a)─root─(b).  Each leaf observes the same
    /// residue under a Jukes-Cantor (4-letter) model.  Under JC at
    /// long branch length the observation is effectively iid and
    /// `log P(obs)` = `log π[obs]` for either leaf — the column
    /// log-prob should approach `log(π[obs] · π[obs])` as the branch
    /// length goes to infinity… wait, no, it should approach
    /// `log π[obs] + log P(obs at other leaf | independent)`.  Under
    /// JC the marginal is `log(π[obs]) + log(π[obs])` only at infinite
    /// branch length; at finite branch length there's positive
    /// correlation.  Just check this is consistent with a hand
    /// calculation at one branch length: at `t = ∞`, F[root][s] →
    /// log(0.25) for both leaves, so total = log(0.25) + log(0.25) +
    /// log(Σ_s π_s · exp(F[root][s])) = ...  This is fragile.
    /// Instead, just confirm the algorithm terminates and produces a
    /// finite result.
    #[test]
    fn two_leaves_one_root_runs() {
        let a = 4;
        // Tree: node 0 (leaf a), node 1 (leaf b), node 2 (root)
        // Branches: 0→2, 1→2 — but in Felsenstein convention parent →
        // child means node 2 is parent.
        // children_of[2] = [0, 1]; children_of[0] = []; children_of[1] = [].
        // log_branch_matrix_per_child[0] = log P(child=0 | parent=2),
        // log_branch_matrix_per_child[1] = same for child 1.
        // For simplicity, identity matrix: P(child=t | parent=s) = δ(s,t)
        // → log matrix is 0 on diagonal, -∞ off-diagonal.
        let mut log_id = vec![f64::NEG_INFINITY; a * a];
        for s in 0..a {
            log_id[s * a + s] = 0.0;
        }
        let params = FelsensteinParams {
            alphabet_size: a,
            block_size: a,
            postorder: vec![0, 1, 2],
            children_of: vec![vec![], vec![], vec![0, 1]],
            log_branch_matrix_per_child: vec![log_id.clone(), log_id, vec![]],
            log_pi: (0..a).map(|_| (1.0_f64 / a as f64).dln()).collect(),
            n_nodes: 3,
            obs_to_aug_offsets: vec![],
            obs_to_aug_flat: vec![],
        };
        let mut scratch = FelsensteinScratch::new(3, a);
        // Both leaves observe symbol 2.  Under identity branches, root MUST
        // also be 2 → contributes log π[2] = log(0.25) once.
        let col_log_prob = column_log_prob(&params, &[0, 1, 2], &[(0, 2), (1, 2)], 2, &mut scratch);
        let expected = (0.25_f64).dln();
        assert!(
            (col_log_prob - expected).abs() < 1e-12,
            "got {col_log_prob}, expected {expected}"
        );
    }
}
