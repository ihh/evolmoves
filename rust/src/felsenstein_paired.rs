//! Paired-column Felsenstein log-probability for the cap-2 TKF-DP
//! coevolution model (LaTeX `\secref{tkfdp-pair-ctmc}`).
//!
//! Mirrors `ts/felsenstein-paired.ts`.  A 2-key cluster `{i, j}` with
//! site-class assignment `(n₁, n₂)` evolves under a joint CTMC on the
//! `k²`-state pair alphabet `(a, b)` indexed `a·k + b`.  The pair rate
//! matrix `Q_pair` Boltzmann-modulates the two per-class single-site
//! rate matrices `Q₁`, `Q₂` by the shared symmetric Potts matrix `H`;
//! its stationary is `π_ab ∝ π_a^(n₁) · π_b^(n₂) · exp(-H[a,b])`.
//!
//! Felsenstein pruning on a pair cluster proceeds exactly as for a
//! singleton column, with per-node CLV vectors of length `k²` rather
//! than `k`.  This reuses the existing `DenseRateMatrix::exp` (Padé) on a
//! fresh `k²`-size pair generator, then runs a postorder pruning whose
//! recurrence is byte-for-byte the single-block path of
//! `felsenstein::column_log_profile_into` — but over `usize` joint leaf
//! states, because `k²` can exceed `u8` (the `leaf_residues: &[(Node,
//! u8)]` type used by `column_log_prob` would overflow at `k ≥ 16`).
//!
//! Validated by the factorable-null reduction (`\secref{tkfdp-reduction}`):
//! at `H ≡ 0`, `Q_pair = Q₁ ⊕ Q₂` (Kronecker sum) and `π_ab = π_a π_b`,
//! so the joint Felsenstein factorises through the tensor-product leaf
//! observations and
//!   log p_pair(c_i, c_j) = log p_single(c_i; Q₁) + log p_single(c_j; Q₂).

use crate::math::{log_sum_exp, Real};
use crate::submat::{DenseRateMatrix, RateMatrix};
use crate::tree::Node;
use nalgebra::{DMatrix, DVector};

/// Build the `k²×k²` pair rate matrix `Q_pair` for class-pair `(n₁, n₂)`
/// from the two per-class single-site rate matrices and the shared
/// symmetric Potts matrix `H` (`k×k`, row-major).  Only single-coordinate
/// moves are non-zero; the joint equilibrium is
/// `π_ab ∝ π_a · π_b · exp(-H[a,b])`, normalised over the `k²` states.
///
/// Inputs are flat row-major slices:
/// - `q1`: `k·k` full rate matrix `M₁` (off-diagonal entries are read).
/// - `pi1`: length-`k` equilibrium of `Q₁`.
/// - `q2`, `pi2`: likewise for `Q₂`.
/// - `h`: `k·k` symmetric Potts matrix.
///
/// Mirrors `buildPairRateMatrix` in `ts/felsenstein-paired.ts`.
pub fn build_pair_rate_matrix(
    q1: &[Real],
    pi1: &[Real],
    q2: &[Real],
    pi2: &[Real],
    h: &[Real],
    k: usize,
) -> DenseRateMatrix {
    assert_eq!(q1.len(), k * k, "build_pair_rate_matrix: q1 must be k×k");
    assert_eq!(q2.len(), k * k, "build_pair_rate_matrix: q2 must be k×k");
    assert_eq!(h.len(), k * k, "build_pair_rate_matrix: h must be k×k");
    assert_eq!(pi1.len(), k, "build_pair_rate_matrix: pi1 must be length k");
    assert_eq!(pi2.len(), k, "build_pair_rate_matrix: pi2 must be length k");

    let k2 = k * k;

    // Joint equilibrium π_ab ∝ π_a π_b exp(-H[a,b]), normalised over k² states.
    let mut joint_eqm = vec![0.0_f64; k2];
    let mut z = 0.0_f64;
    for a in 0..k {
        for b in 0..k {
            let p = pi1[a] * pi2[b] * (-h[a * k + b]).exp();
            joint_eqm[a * k + b] = p;
            z += p;
        }
    }
    for s in joint_eqm.iter_mut() {
        *s /= z;
    }

    let rates = DMatrix::<Real>::zeros(k2, k2);
    let eqm = DVector::<Real>::from_vec(joint_eqm);
    let mut q = DenseRateMatrix::new(rates, eqm);

    for a in 0..k {
        for b in 0..k {
            let src = a * k + b;
            let hab = h[a * k + b];
            // (a,b) → (a',b): M₁[a,a'] · exp(-½(H[a',b] - H[a,b]))
            for ap in 0..k {
                if ap != a {
                    let rate = q1[a * k + ap] * (-0.5 * (h[ap * k + b] - hab)).exp();
                    q.set_rate(src, ap * k + b, rate);
                }
            }
            // (a,b) → (a,b'): M₂[b,b'] · exp(-½(H[a,b'] - H[a,b]))
            for bp in 0..k {
                if bp != b {
                    let rate = q2[b * k + bp] * (-0.5 * (h[a * k + bp] - hab)).exp();
                    q.set_rate(src, a * k + bp, rate);
                }
            }
            // double moves (a≠a' AND b≠b') stay 0.
        }
    }
    q.set_negative_diagonal();
    q
}

/// One-time reversible eigendecomposition of a rate matrix `Q` (reversible
/// w.r.t. equilibrium `π`), so `exp(Q·t)` at MANY branch lengths amortises the
/// O(n³) factorisation instead of re-running Padé scaling-and-squaring per `t`.
///
/// For reversible `Q` (detailed balance `π_i Q_ij = π_j Q_ji`), the symmetrised
/// `S = D^{½} Q D^{-½}` (`D = diag π`) is real-symmetric, so `S = U Λ Uᵀ` with `U`
/// orthonormal; then `exp(Q·t) = D^{-½} U exp(Λt) Uᵀ D^{½}`.  The decomposition
/// runs once; each branch costs one column-scale + one matmul (≈1 O(n³) op) vs a
/// full Padé (≈10-20 O(n³) ops + a solve) per branch.  This is the same scheme
/// the TS `DenseRateMatrix` uses on its reversible fast path (so the WASM kernel
/// also tracks the TS reference's exp algorithm, tightening parity).  `Q_pair` is
/// reversible by construction (it inherits DB from the reversible `Q₁`, `Q₂`).
struct ReversibleExp {
    d_half: Vec<Real>,     // √π_i
    d_inv_half: Vec<Real>, // 1/√π_i
    u: DMatrix<Real>,      // eigenvectors of S (columns)
    lambda: DVector<Real>, // eigenvalues of S
    n: usize,
}

impl ReversibleExp {
    fn new(q: &DMatrix<Real>, pi: &[Real]) -> Self {
        let n = pi.len();
        let d_half: Vec<Real> = pi.iter().map(|&p| p.max(0.0).sqrt()).collect();
        let d_inv_half: Vec<Real> = d_half.iter().map(|&x| if x > 0.0 { 1.0 / x } else { 0.0 }).collect();
        // S = D^{½} Q D^{-½} (symmetric for reversible Q); force exact symmetry to
        // kill rounding asymmetry before the symmetric eigensolver.
        let mut s = DMatrix::<Real>::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                s[(i, j)] = d_half[i] * q[(i, j)] * d_inv_half[j];
            }
        }
        for i in 0..n {
            for j in (i + 1)..n {
                let m = 0.5 * (s[(i, j)] + s[(j, i)]);
                s[(i, j)] = m;
                s[(j, i)] = m;
            }
        }
        let se = s.symmetric_eigen();
        Self { d_half, d_inv_half, u: se.eigenvectors, lambda: se.eigenvalues, n }
    }

    /// `exp(Q·t)` as a dense `n×n` matrix.
    fn exp_at(&self, t: Real) -> DMatrix<Real> {
        let n = self.n;
        // W = U · diag(exp(λ·t)) — scale each eigenvector column.
        let mut w = self.u.clone();
        for m in 0..n {
            let e = (self.lambda[m] * t).exp();
            for i in 0..n {
                w[(i, m)] *= e;
            }
        }
        // P_sym = W · Uᵀ = U exp(Λt) Uᵀ; then de-symmetrise by D^{∓½}.
        let p_sym = &w * self.u.transpose();
        let mut p = DMatrix::<Real>::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                p[(i, j)] = self.d_inv_half[i] * p_sym[(i, j)] * self.d_half[j];
            }
        }
        p
    }
}

/// `P_pair(c_i, c_j | history, Q_pair)` — the joint Felsenstein
/// log-probability of a coevolving column pair.  Builds `Q_pair`, takes
/// the per-branch matrix exponential, and prunes over the tree.
///
/// Tree marshalling matches `felsenstein::column_log_prob` /
/// `wasm_api::felsenstein_column_log_prob`:
/// - `n_nodes`: number of nodes (sizes the per-node arrays).
/// - `postorder`: node ids in postorder (leaves first, root last);
///   may be shorter than `n_nodes` for sparse node-id spaces.
/// - `children_of[n]`: children of node `n` (tree direction), empty for
///   leaves.  Length `n_nodes`.
/// - `branch_lengths[n]`: branch length on the edge from node `n` to its
///   parent (the value used to build `n`'s child-transition matrix).
///   Length `n_nodes`.  Root entry is ignored.
/// - `column_nodes`: nodes present in this column (internal nodes not in
///   the set are skipped, exactly as TS `MSAColumn.has(node)`).
/// - `leaf_joint_obs`: `(leaf_node, joint_state)` pairs where
///   `joint_state = res_i·k + res_j` in `0..k²`.
/// - `root`: the (subtree) root node at which the final prior-weighted
///   sum is read.
#[allow(clippy::too_many_arguments)]
pub fn pair_column_log_prob(
    q1: &[Real],
    pi1: &[Real],
    q2: &[Real],
    pi2: &[Real],
    h: &[Real],
    k: usize,
    n_nodes: usize,
    postorder: &[Node],
    children_of: &[Vec<Node>],
    branch_lengths: &[Real],
    column_nodes: &[Node],
    leaf_joint_obs: &[(Node, usize)],
    root: Node,
) -> Real {
    let k2 = k * k;
    let qpair = build_pair_rate_matrix(q1, pi1, q2, pi2, h, k);
    // Diagonalise Q_pair ONCE (reversible symmetric eigendecomposition); each
    // branch's exp(Q_pair·t) is then a cheap recombination instead of a fresh
    // Padé.  The tree has B branches per call, so this amortises the O(n³)
    // factorisation across all of them.
    let rev = ReversibleExp::new(qpair.matrix(), &qpair.eqm());

    // Per-child log branch matrix: ln(max(exp(Q_pair · t_c)[parent][child], 0)),
    // exactly as `precomputeFelsensteinParams` clamps with `Math.max(value,0)`
    // before `ln` (a true-zero entry can reconstruct to a tiny negative; clamp
    // ⇒ ln(0) = −∞ rather than NaN poisoning the logSumExp).  Single block ⇒
    // the dense k²×k² row-major layout, indexed `[parent*k² + child]`.
    let mut log_branch_matrix_per_child: Vec<Vec<Real>> = vec![Vec::new(); n_nodes];
    for &node in postorder.iter() {
        let n = node as usize;
        if children_of[n].is_empty() {
            continue;
        }
        for &child in children_of[n].iter() {
            let c = child as usize;
            if !log_branch_matrix_per_child[c].is_empty() {
                continue;
            }
            let p = rev.exp_at(branch_lengths[c]);
            let mut lbm = vec![f64::NEG_INFINITY; k2 * k2];
            for parent in 0..k2 {
                for cs in 0..k2 {
                    let v = p[(parent, cs)];
                    lbm[parent * k2 + cs] = v.max(0.0).ln();
                }
            }
            log_branch_matrix_per_child[c] = lbm;
        }
    }

    let log_pi: Vec<Real> = (0..k2).map(|s| qpair.eqm()[s].ln()).collect();

    // Local postorder pruning over usize joint states (k² can exceed u8).
    // Byte-for-byte the single-block recurrence of
    // `felsenstein::column_log_profile_into`.
    let column_set: std::collections::HashSet<Node> = column_nodes.iter().copied().collect();

    // F[node][s] for nodes in [0, n_nodes), s in [0, k²).  Row-major.
    // Start ALL cells at 0.0 (internal nodes neutral; nodes outside the
    // column contribute nothing because they are skipped at the visit).
    let mut matrix = vec![0.0_f64; n_nodes * k2];
    // Leaf observation indicators: light up the observed joint state, −∞ else.
    for &(leaf, obs) in leaf_joint_obs {
        let base = (leaf as usize) * k2;
        for s in 0..k2 {
            matrix[base + s] = f64::NEG_INFINITY;
        }
        matrix[base + obs] = 0.0;
    }

    let mut child_buf = vec![f64::NEG_INFINITY; k2];
    for &node in postorder.iter() {
        if !column_set.contains(&node) {
            continue;
        }
        let n = node as usize;
        if children_of[n].is_empty() {
            // Leaf: already set above.
            continue;
        }
        let base_node = n * k2;
        for s in 0..k2 {
            let mut log_likelihood_for_s = 0.0_f64;
            for &child in children_of[n].iter() {
                if !column_set.contains(&child) {
                    continue;
                }
                let child_base = (child as usize) * k2;
                let lbm = &log_branch_matrix_per_child[child as usize];
                let row_base = s * k2;
                for t in 0..k2 {
                    child_buf[t] = matrix[child_base + t] + lbm[row_base + t];
                }
                log_likelihood_for_s += log_sum_exp(&child_buf[0..k2]);
            }
            matrix[base_node + s] += log_likelihood_for_s;
        }
    }

    // Final: logSumExp(log_pi[s] + F[root][s] for s in 0..k²).
    let root_base = (root as usize) * k2;
    let mut acc = vec![f64::NEG_INFINITY; k2];
    for s in 0..k2 {
        acc[s] = log_pi[s] + matrix[root_base + s];
    }
    log_sum_exp(&acc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::felsenstein::{column_log_prob, FelsensteinParams, FelsensteinScratch};

    /// Build a reversible 2-state rate matrix `q[i][j] = pi[j]·rho` (off
    /// diagonal), with the negative diagonal set so rows sum to 0.
    /// Returns `(q_rowmajor, pi)`.
    fn reversible_2state(pi: [Real; 2], rho: Real) -> (Vec<Real>, Vec<Real>) {
        let k = 2;
        let mut q = vec![0.0_f64; k * k];
        for i in 0..k {
            for j in 0..k {
                if i != j {
                    q[i * k + j] = pi[j] * rho;
                }
            }
        }
        // negative diagonal
        for i in 0..k {
            let mut row_sum = 0.0;
            for j in 0..k {
                if i != j {
                    row_sum += q[i * k + j];
                }
            }
            q[i * k + i] = -row_sum;
        }
        (q, pi.to_vec())
    }

    /// Single-site column log-prob under a `DenseRateMatrix` built from a
    /// flat row-major rate matrix + equilibrium, mirroring
    /// `felsenstein::column_log_prob` exactly.  Used to compute the
    /// `single_i` referents for the factorable-null reduction.
    #[allow(clippy::too_many_arguments)]
    fn single_column_log_prob(
        q: &[Real],
        pi: &[Real],
        k: usize,
        n_nodes: usize,
        postorder: &[Node],
        children_of: &[Vec<Node>],
        branch_lengths: &[Real],
        column_nodes: &[Node],
        leaf_obs: &[(Node, u8)],
        root: Node,
    ) -> Real {
        let rates = DMatrix::<Real>::from_row_slice(k, k, q);
        let eqm = DVector::<Real>::from_column_slice(pi);
        let qm = DenseRateMatrix::new(rates, eqm);

        // Per-child dense k×k log branch matrix (single block).
        let mut lbm_per_child: Vec<Vec<Real>> = vec![Vec::new(); n_nodes];
        for &node in postorder.iter() {
            let n = node as usize;
            for &child in children_of[n].iter() {
                let c = child as usize;
                if !lbm_per_child[c].is_empty() {
                    continue;
                }
                let p = qm.exp(branch_lengths[c]);
                let mut lbm = vec![f64::NEG_INFINITY; k * k];
                for parent in 0..k {
                    for cs in 0..k {
                        lbm[parent * k + cs] = p[(parent, cs)].max(0.0).ln();
                    }
                }
                lbm_per_child[c] = lbm;
            }
        }
        let log_pi: Vec<Real> = (0..k).map(|s| qm.eqm()[s].ln()).collect();
        let params = FelsensteinParams {
            alphabet_size: k,
            block_size: k,
            postorder: postorder.to_vec(),
            children_of: children_of.to_vec(),
            log_branch_matrix_per_child: lbm_per_child,
            log_pi,
            n_nodes,
            obs_to_aug_offsets: vec![],
            obs_to_aug_flat: vec![],
        };
        let mut scratch = FelsensteinScratch::new(n_nodes, k);
        column_log_prob(&params, column_nodes, leaf_obs, root, &mut scratch)
    }

    /// DP-0 gate: at `H ≡ 0`, the joint pair log-prob must equal the sum of
    /// the two independent single-site column log-probs.
    #[test]
    fn factorable_null_reduction() {
        let k = 2;
        // Tree: node 0 (leaf), node 1 (leaf), node 2 (root).
        // children_of[2] = [0, 1].  Branch lengths on edges 0→2 and 1→2.
        let n_nodes = 3usize;
        let postorder: Vec<Node> = vec![0, 1, 2];
        let children_of: Vec<Vec<Node>> = vec![vec![], vec![], vec![0, 1]];
        let branch_lengths: Vec<Real> = vec![0.37, 0.81, 0.0]; // node 2 (root) unused
        let column_nodes: Vec<Node> = vec![0, 1, 2];
        let root: Node = 2;

        // Two DISTINCT reversible 2-state matrices.
        let (q1, pi1) = reversible_2state([0.3, 0.7], 1.1);
        let (q2, pi2) = reversible_2state([0.6, 0.4], 0.5);

        // Distinct leaf residues per column.
        //  col i: leaf 0 = residue 0, leaf 1 = residue 1
        //  col j: leaf 0 = residue 1, leaf 1 = residue 0
        let res_i: [usize; 2] = [0, 1]; // index by leaf node 0,1
        let res_j: [usize; 2] = [1, 0];

        let leaf_obs_i: Vec<(Node, u8)> = vec![(0, res_i[0] as u8), (1, res_i[1] as u8)];
        let leaf_obs_j: Vec<(Node, u8)> = vec![(0, res_j[0] as u8), (1, res_j[1] as u8)];

        let single1 = single_column_log_prob(
            &q1, &pi1, k, n_nodes, &postorder, &children_of, &branch_lengths,
            &column_nodes, &leaf_obs_i, root,
        );
        let single2 = single_column_log_prob(
            &q2, &pi2, k, n_nodes, &postorder, &children_of, &branch_lengths,
            &column_nodes, &leaf_obs_j, root,
        );

        // Joint leaf observation: res_i·k + res_j.
        let leaf_joint: Vec<(Node, usize)> = vec![
            (0, res_i[0] * k + res_j[0]),
            (1, res_i[1] * k + res_j[1]),
        ];

        // H ≡ 0.
        let h0 = vec![0.0_f64; k * k];
        let pair0 = pair_column_log_prob(
            &q1, &pi1, &q2, &pi2, &h0, k, n_nodes, &postorder, &children_of,
            &branch_lengths, &column_nodes, &leaf_joint, root,
        );

        let dev = (pair0 - (single1 + single2)).abs();
        assert!(
            dev < 1e-9,
            "factorable-null reduction failed: pair={pair0}, single1+single2={}, dev={dev}",
            single1 + single2
        );

        // Second assertion: a NONZERO H must return a finite value that
        // differs from the H=0 case (the coevolution coupling is active).
        let h_nonzero: Vec<Real> = vec![0.0, 0.9, 0.9, 0.0]; // off-diagonal repulsion
        let pair_h = pair_column_log_prob(
            &q1, &pi1, &q2, &pi2, &h_nonzero, k, n_nodes, &postorder, &children_of,
            &branch_lengths, &column_nodes, &leaf_joint, root,
        );
        assert!(pair_h.is_finite(), "nonzero-H pair log-prob must be finite, got {pair_h}");
        assert!(
            (pair_h - pair0).abs() > 1e-6,
            "nonzero-H must change the log-prob: H=0 → {pair0}, H≠0 → {pair_h}"
        );
    }
}
