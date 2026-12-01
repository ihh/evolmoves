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

use crate::numerics::detm::DetMath;
use crate::numerics::math::{log_sum_exp, Real};
use crate::numerics::matexp::ReversibleExp;
use crate::models::submat::{DenseRateMatrix, RateMatrix};
use crate::tree::Node;
use nalgebra::{DMatrix, DVector};
use std::cell::RefCell;

/// Build the `k²×k²` pair rate matrix `Q_pair` for class-pair `(n₁, n₂)`
/// from the two per-class single-site rate matrices and the shared
/// symmetric Potts matrix `H` (`k×k`, row-major).  Only single-coordinate
/// moves are non-zero.
///
/// A1 (main.tex `\secref{tkfdp}`, `eq:tkfdp-pair-marginal-consistency`): the
/// joint equilibrium is the MARGINAL-CONSISTENT
/// `π_ab ∝ π_a · π_b · exp(-h₁(a) - h₂(b) - H[a,b])`, where the side
/// potentials `h₁,h₂` (here as the multiplicative scalings `r=e^{-h₁}`,
/// `c=e^{-h₂}`) are the Sinkhorn/IPF correction that makes the pair stationary
/// marginalise to the per-class backgrounds `π₁,π₂`.  That marginal-consistency
/// is what makes the cluster substitution process REVERSIBLE under partial
/// presence (without it the partial-presence pair likelihood is root-dependent).
/// At `H ≡ 0`, `r = c = 1` and this reduces exactly to the independent product
/// `π₁ ⊗ π₂` (no change to the factorable-null path).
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

    // Sinkhorn/IPF side-potential scalings r=e^{-h₁}, c=e^{-h₂} making the joint
    // stationary K-kernel marginalise to π₁,π₂.  Kernel K[a,b] = π_a π_b e^{-H[a,b]};
    // at H≡0, r=c=1 (one pass converges trivially).
    let mut kern = vec![0.0_f64; k2];
    for a in 0..k {
        for b in 0..k {
            kern[a * k + b] = pi1[a] * pi2[b] * (-h[a * k + b]).dexp();
        }
    }
    let mut r = vec![1.0_f64; k];
    let mut c = vec![1.0_f64; k];
    for _ in 0..1000 {
        let mut max_err = 0.0_f64;
        for a in 0..k {
            let mut s = 0.0;
            for b in 0..k {
                s += kern[a * k + b] * c[b];
            }
            let rn = if s > 0.0 { pi1[a] / s } else { 0.0 };
            max_err = max_err.max((rn - r[a]).abs());
            r[a] = rn;
        }
        for b in 0..k {
            let mut s = 0.0;
            for a in 0..k {
                s += r[a] * kern[a * k + b];
            }
            let cn = if s > 0.0 { pi2[b] / s } else { 0.0 };
            max_err = max_err.max((cn - c[b]).abs());
            c[b] = cn;
        }
        if max_err < 1e-14 {
            break;
        }
    }
    // Fix the Sinkhorn GAUGE (r→rt, c→c/t leaves the joint invariant but rescales
    // the per-coordinate flip rates, so it must be pinned or the generator is
    // ill-defined and not symmetric under column swap).  Normalise so π₁·r and π₂·c
    // are probabilities — the gauge-invariant convention matching the bare-π
    // destination used at H≡0.
    let mut nr = 0.0_f64;
    let mut nc = 0.0_f64;
    for a in 0..k {
        nr += pi1[a] * r[a];
    }
    for b in 0..k {
        nc += pi2[b] * c[b];
    }
    if nr > 0.0 {
        for a in 0..k {
            r[a] /= nr;
        }
    }
    if nc > 0.0 {
        for b in 0..k {
            c[b] /= nc;
        }
    }

    // Joint equilibrium π_ab ∝ r[a]·c[b]·K[a,b], normalised over k² states.
    let mut joint_eqm = vec![0.0_f64; k2];
    let mut z = 0.0_f64;
    for a in 0..k {
        for b in 0..k {
            let p = r[a] * c[b] * kern[a * k + b];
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
            // (a,b) → (a',b): M₁[a,a'] · r[a'] · exp(-½(H[a',b] - H[a,b])); M₁ carries
            // the bare π₁[a'] destination, so multiply by r[a'] for π₁^eff ∝ π₁ e^{-h₁}.
            for ap in 0..k {
                if ap != a {
                    let rate = q1[a * k + ap] * r[ap] * (-0.5 * (h[ap * k + b] - hab)).dexp();
                    q.set_rate(src, ap * k + b, rate);
                }
            }
            // (a,b) → (a,b'): M₂[b,b'] · c[b'] · exp(-½(H[a,b'] - H[a,b]))
            for bp in 0..k {
                if bp != b {
                    let rate = q2[b * k + bp] * c[bp] * (-0.5 * (h[a * k + bp] - hab)).dexp();
                    q.set_rate(src, a * k + bp, rate);
                }
            }
            // double moves (a≠a' AND b≠b') stay 0.
        }
    }
    q.set_negative_diagonal();
    q
}

// The reversible eigendecomposition `exp(Q·t)` helper (`ReversibleExp`) now lives
// in the shared `crate::numerics::matexp` module (imported above), so `wasm_api.rs` can
// expose it as a general capability.  `Q_pair` is reversible by construction (it
// inherits detailed balance from the reversible `Q₁`, `Q₂`), so it uses the same
// one-time symmetric-eigendecomposition fast path as before, unchanged.

/// The expensive, column-INDEPENDENT artifacts of a pair-column evaluation:
/// the per-child log-branch matrices and the joint-equilibrium log-prior.
/// These are a deterministic function of `(q1,pi1,q2,pi2,h,k, branch_lengths,
/// children topology)` alone — NOT of the column being scored — so the cap-2
/// reassign sweep, which calls `pair_column_log_prob` many times with the same
/// `Q_pair`+tree but different column pairs, can memoise them across calls.
struct PairBranchMatrices {
    /// Per-child `ln(max(exp(Q_pair·t_c), 0))`, row-major `k²×k²`, indexed by
    /// child node id; empty `Vec` for nodes that are never a child.
    log_branch_matrix_per_child: Vec<Vec<Real>>,
    /// `ln π_ab` for the joint equilibrium, length `k²`.
    log_pi: Vec<Real>,
}

/// Build the column-independent branch matrices + log-prior (the expensive
/// part: one `Q_pair` build + one reversible eigendecomposition + one
/// `exp(Q_pair·t)` recombination per distinct child branch length).
///
/// Pure function of its inputs — wrapped by a thread-local LRU memo in
/// `pair_column_log_prob`.  Mirrors the inline build that the no-cache path
/// would do, so a cache HIT is bit-identical to a fresh build.
#[allow(clippy::too_many_arguments)]
fn pair_branch_matrices(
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
) -> PairBranchMatrices {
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
                    lbm[parent * k2 + cs] = v.max(0.0).dln();
                }
            }
            log_branch_matrix_per_child[c] = lbm;
        }
    }

    let log_pi: Vec<Real> = (0..k2).map(|s| qpair.eqm()[s].dln()).collect();
    PairBranchMatrices { log_branch_matrix_per_child, log_pi }
}

/// Local postorder pruning for ONE column pair, given the already-built
/// column-independent matrices.  Byte-for-byte the single-block recurrence of
/// `felsenstein::column_log_profile_into`, over `usize` joint states (k² can
/// exceed u8).  Depends on the column data (`column_nodes`, `leaf_joint_obs`,
/// `root`); the matrices are reused across columns.
fn prune(
    bm: &PairBranchMatrices,
    k2: usize,
    n_nodes: usize,
    postorder: &[Node],
    children_of: &[Vec<Node>],
    column_nodes: &[Node],
    leaf_joint_obs: &[(Node, usize)],
    root: Node,
) -> Real {
    let log_branch_matrix_per_child = &bm.log_branch_matrix_per_child;
    let log_pi = &bm.log_pi;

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

/// A single LRU entry: the COLLISION-SAFE key bytes (the actual input slices
/// that determine the matrices) plus the cached matrices.  A cheap FNV-1a hash
/// gates the linear scan, but EQUALITY of the stored key bytes is what
/// authorises a hit (a hash collision returning the wrong matrices would
/// silently corrupt the likelihood, so we never trust the hash alone).
struct CacheEntry {
    hash: u64,
    // Float key slices (exact f64-bit `==` comparison — same values passed in,
    // not recomputed, so exact equality is correct and intended).
    q1: Vec<Real>,
    pi1: Vec<Real>,
    q2: Vec<Real>,
    pi2: Vec<Real>,
    h: Vec<Real>,
    branch_lengths: Vec<Real>,
    // Shape / topology key.
    k: usize,
    n_nodes: usize,
    postorder: Vec<Node>,
    // Flattened children topology: per node, the child count then the child ids.
    n_children: Vec<u32>,
    children_flat: Vec<Node>,
    // The memoised, column-independent artifacts.
    bm: PairBranchMatrices,
}

impl CacheEntry {
    /// True iff EVERY stored key field equals the call's inputs.  This is the
    /// authorising comparison for a cache hit — the FNV hash only pre-filters.
    #[allow(clippy::too_many_arguments)]
    fn key_matches(
        &self,
        q1: &[Real],
        pi1: &[Real],
        q2: &[Real],
        pi2: &[Real],
        h: &[Real],
        k: usize,
        n_nodes: usize,
        postorder: &[Node],
        n_children: &[u32],
        children_flat: &[Node],
        branch_lengths: &[Real],
    ) -> bool {
        self.k == k
            && self.n_nodes == n_nodes
            && self.q1 == q1
            && self.pi1 == pi1
            && self.q2 == q2
            && self.pi2 == pi2
            && self.h == h
            && self.branch_lengths == branch_lengths
            && self.postorder == postorder
            && self.n_children == n_children
            && self.children_flat == children_flat
    }
}

/// Capacity of the thread-local pair-matrix LRU.  The cap-2 reassign sweep
/// groups its calls by class-pair, so a handful of recently-used `Q_pair`+tree
/// keys covers the working set; 4 is ample headroom.
const PAIR_MATRIX_CACHE_CAP: usize = 4;

thread_local! {
    /// Thread-local move-to-front LRU of the column-independent pair-matrix
    /// artifacts.  WASM is single-threaded, so a `thread_local!` `RefCell`
    /// is a sound (lock-free) per-call memo.
    static PAIR_MATRIX_CACHE: RefCell<Vec<CacheEntry>> = const { RefCell::new(Vec::new()) };
}

/// FNV-1a over the raw bytes of all key fields.  ONLY a fast pre-filter for
/// the LRU scan — never the sole basis for a hit (see `key_matches`).
#[allow(clippy::too_many_arguments)]
fn fnv1a_key(
    q1: &[Real],
    pi1: &[Real],
    q2: &[Real],
    pi2: &[Real],
    h: &[Real],
    k: usize,
    n_nodes: usize,
    postorder: &[Node],
    n_children: &[u32],
    children_flat: &[Node],
    branch_lengths: &[Real],
) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    let mut mix = |bytes: &[u8]| {
        for &byte in bytes {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
    };
    let mix_f64 = |mix: &mut dyn FnMut(&[u8]), xs: &[Real]| {
        for &x in xs {
            mix(&x.to_bits().to_le_bytes());
        }
    };
    let mix_u32 = |mix: &mut dyn FnMut(&[u8]), xs: &[u32]| {
        for &x in xs {
            mix(&x.to_le_bytes());
        }
    };
    mix_f64(&mut mix, q1);
    mix_f64(&mut mix, pi1);
    mix_f64(&mut mix, q2);
    mix_f64(&mut mix, pi2);
    mix_f64(&mut mix, h);
    mix_f64(&mut mix, branch_lengths);
    mix(&(k as u64).to_le_bytes());
    mix(&(n_nodes as u64).to_le_bytes());
    mix_u32(&mut mix, postorder);
    mix_u32(&mut mix, n_children);
    mix_u32(&mut mix, children_flat);
    hash
}

/// `P_pair(c_i, c_j | history, Q_pair)` — the joint Felsenstein
/// log-probability of a coevolving column pair.  Builds `Q_pair`, takes
/// the per-branch matrix exponential, and prunes over the tree.
///
/// The expensive, column-independent build (`Q_pair` + eigendecomposition +
/// branch matrices + log-prior) is memoised in a thread-local LRU keyed on the
/// inputs that determine it, so repeated calls with the same `Q_pair`+tree but
/// different column pairs skip the rebuild and only re-run the pruning.  A
/// cache hit is bit-identical to a fresh build (pure memo).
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

    // Flatten the children topology into the cache-key form (child counts +
    // child ids), reconstructible without the `Vec<Vec<Node>>` allocation on a
    // hit and cheap to compare/hash.
    let mut n_children: Vec<u32> = Vec::with_capacity(n_nodes);
    let mut children_flat: Vec<Node> = Vec::new();
    for kids in children_of.iter() {
        n_children.push(kids.len() as u32);
        children_flat.extend_from_slice(kids);
    }

    let hash = fnv1a_key(
        q1, pi1, q2, pi2, h, k, n_nodes, postorder, &n_children, &children_flat,
        branch_lengths,
    );

    PAIR_MATRIX_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();

        // Move-to-front LRU lookup: FNV pre-filter, then exact key-byte equality.
        let mut hit_idx: Option<usize> = None;
        for (i, entry) in cache.iter().enumerate() {
            if entry.hash == hash
                && entry.key_matches(
                    q1, pi1, q2, pi2, h, k, n_nodes, postorder, &n_children,
                    &children_flat, branch_lengths,
                )
            {
                hit_idx = Some(i);
                break;
            }
        }

        if let Some(i) = hit_idx {
            // HIT: promote to front, prune fresh for THIS column pair.
            if i != 0 {
                let entry = cache.remove(i);
                cache.insert(0, entry);
            }
            return prune(
                &cache[0].bm, k2, n_nodes, postorder, children_of, column_nodes,
                leaf_joint_obs, root,
            );
        }

        // MISS: build the column-independent artifacts, insert at front
        // (evicting the oldest if at capacity), then prune.
        let bm = pair_branch_matrices(
            q1, pi1, q2, pi2, h, k, n_nodes, postorder, children_of, branch_lengths,
        );
        let result = prune(
            &bm, k2, n_nodes, postorder, children_of, column_nodes, leaf_joint_obs,
            root,
        );
        if cache.len() >= PAIR_MATRIX_CACHE_CAP {
            cache.pop(); // evict oldest (back of the LRU)
        }
        cache.insert(
            0,
            CacheEntry {
                hash,
                q1: q1.to_vec(),
                pi1: pi1.to_vec(),
                q2: q2.to_vec(),
                pi2: pi2.to_vec(),
                h: h.to_vec(),
                branch_lengths: branch_lengths.to_vec(),
                k,
                n_nodes,
                postorder: postorder.to_vec(),
                n_children,
                children_flat,
                bm,
            },
        );
        result
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::felsenstein::{column_log_prob, FelsensteinParams, FelsensteinScratch};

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
                        lbm[parent * k + cs] = p[(parent, cs)].max(0.0).dln();
                    }
                }
                lbm_per_child[c] = lbm;
            }
        }
        let log_pi: Vec<Real> = (0..k).map(|s| qm.eqm()[s].dln()).collect();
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

    /// The thread-local pair-matrix LRU is a PURE MEMO: repeated calls that
    /// share `Q_pair`+tree but differ in the column pair must reuse the cached
    /// matrices (a HIT) and still produce per-column-correct results, while a
    /// changed key (different column-independent input, here `H`) must change
    /// the answer.  Concretely:
    ///   (a) re-using the first call's column args returns bit-identical (`==`);
    ///   (b) a different column pair (same `Q_pair`+tree) returns a different
    ///       value — proving the cache keys on the right (column-independent)
    ///       things and the pruning still varies per column;
    ///   (c) a different `H` (a key field) changes the result.
    #[test]
    fn cache_is_a_pure_memo() {
        let k = 2;
        let n_nodes = 3usize;
        let postorder: Vec<Node> = vec![0, 1, 2];
        let children_of: Vec<Vec<Node>> = vec![vec![], vec![], vec![0, 1]];
        let branch_lengths: Vec<Real> = vec![0.37, 0.81, 0.0];
        let column_nodes: Vec<Node> = vec![0, 1, 2];
        let root: Node = 2;

        let (q1, pi1) = reversible_2state([0.3, 0.7], 1.1);
        let (q2, pi2) = reversible_2state([0.6, 0.4], 0.5);
        let h: Vec<Real> = vec![0.0, 0.9, 0.9, 0.0]; // nonzero coupling

        // Column pair A: leaf 0 = (0,1)=1, leaf 1 = (1,0)=2.
        let leaf_joint_a: Vec<(Node, usize)> = vec![(0, 0 * k + 1), (1, 1 * k + 0)];
        // Column pair B: DIFFERENT joint leaf states (leaf 0 = (0,0)=0,
        // leaf 1 = (1,1)=3) — same Q_pair+tree, so a cache HIT, but the prune
        // must yield a different number.
        let leaf_joint_b: Vec<(Node, usize)> = vec![(0, 0 * k + 0), (1, 1 * k + 1)];

        // 1st call: column pair A (MISS → builds + caches).
        let a1 = pair_column_log_prob(
            &q1, &pi1, &q2, &pi2, &h, k, n_nodes, &postorder, &children_of,
            &branch_lengths, &column_nodes, &leaf_joint_a, root,
        );
        // 2nd call: column pair B, identical Q_pair+tree (HIT → reuses matrices,
        // prunes B).
        let b = pair_column_log_prob(
            &q1, &pi1, &q2, &pi2, &h, k, n_nodes, &postorder, &children_of,
            &branch_lengths, &column_nodes, &leaf_joint_b, root,
        );
        // 3rd call: RE-USE column pair A's args (HIT → must be bit-identical to a1).
        let a2 = pair_column_log_prob(
            &q1, &pi1, &q2, &pi2, &h, k, n_nodes, &postorder, &children_of,
            &branch_lengths, &column_nodes, &leaf_joint_a, root,
        );

        // (a) Re-running pair A through the cache is bit-identical.
        assert_eq!(
            a1, a2,
            "cache must be a pure memo: re-using column pair A's args must be bit-identical (a1={a1}, a2={a2})"
        );
        // (b) A different column pair (cache HIT, different prune) differs.
        assert!(
            (a1 - b).abs() > 1e-9,
            "different column pair must give a different log-prob (a1={a1}, b={b}); the cache must NOT memoise column-dependent output"
        );
        assert!(a1.is_finite() && b.is_finite(), "both results must be finite (a1={a1}, b={b})");

        // (c) A different H (a key field) must change the result for the SAME
        // column pair A — proving H is part of the cache key.
        let h_other: Vec<Real> = vec![0.0, 0.2, 0.2, 0.0];
        let a_other_h = pair_column_log_prob(
            &q1, &pi1, &q2, &pi2, &h_other, k, n_nodes, &postorder, &children_of,
            &branch_lengths, &column_nodes, &leaf_joint_a, root,
        );
        assert!(
            (a1 - a_other_h).abs() > 1e-9,
            "different H (a key field) must change the result for the same column: H={h:?} → {a1}, H'={h_other:?} → {a_other_h}"
        );
    }

    // ========================================================================
    // ★★ W12 port of the remaining 3 blocks of `ts/__tests__/felsenstein-paired.test.ts`.
    //
    // ✔ MEASURED: `factorable_null_reduction` above already covers TS block 1. The three below have no
    // Rust counterpart — and two of them are the only assertions anywhere that the COUPLING `H` reaches
    // the joint generator at all. At `H ≡ 0` (the case the existing test uses) the whole Sinkhorn
    // scaling is the identity, so a build that IGNORED `H` entirely passes the pre-existing test.
    // ========================================================================

    /// **TS block: "joint equilibrium: π_ab = π_a·π_b at H≡0; normalised simplex at H≠0".**
    ///
    /// ⛔ The `H ≠ 0` half is the contract the Sinkhorn/IPF side-potential scaling exists to deliver:
    /// the coupled joint must STILL marginalise to the two given marginals. Without it a coupling term
    /// silently re-weights the equilibrium, and every pair score is computed against the wrong prior.
    #[test]
    fn the_joint_equilibrium_factorises_at_zero_coupling_and_stays_normalised_under_coupling() {
        let k = 3usize;
        let q1 = make_q(k, 1.0);
        let q2 = make_q(k, 1.7);
        let pi1 = vec![0.5f64, 0.3, 0.2];
        let pi2 = vec![0.25f64, 0.25, 0.5];

        // H ≡ 0 ⇒ the joint equilibrium is the OUTER PRODUCT, exactly.
        let zero = vec![0.0f64; k * k];
        let m0 = build_pair_rate_matrix(&q1, &pi1, &q2, &pi2, &zero, k);
        let eq0 = m0.eqm();
        assert_eq!(eq0.len(), k * k);
        for a in 0..k {
            for b in 0..k {
                let want = pi1[a] * pi2[b];
                assert!(
                    (eq0[a * k + b] - want).abs() < 1e-12,
                    "π_{a}{b} = {} , want π_a·π_b = {want}",
                    eq0[a * k + b]
                );
            }
        }

        // H ≠ 0 ⇒ still a normalised simplex, and still marginalising to π1 and π2.
        let mut h = vec![0.0f64; k * k];
        h[0] = -0.8;
        h[4] = 0.6;
        h[5] = -0.35;
        let m1 = build_pair_rate_matrix(&q1, &pi1, &q2, &pi2, &h, k);
        let eq1 = m1.eqm();
        assert!((eq1.iter().sum::<f64>() - 1.0).abs() < 1e-10, "coupled eqm sums to {}", eq1.iter().sum::<f64>());
        assert!(eq1.iter().all(|&v| v > 0.0), "a coupled equilibrium entry is non-positive");
        for a in 0..k {
            let marg: f64 = (0..k).map(|b| eq1[a * k + b]).sum();
            assert!((marg - pi1[a]).abs() < 1e-9, "row marginal {a} = {marg}, want π1 = {}", pi1[a]);
        }
        for b in 0..k {
            let marg: f64 = (0..k).map(|a| eq1[a * k + b]).sum();
            assert!((marg - pi2[b]).abs() < 1e-9, "col marginal {b} = {marg}, want π2 = {}", pi2[b]);
        }
        // ⛔ NON-VACUITY: the coupled equilibrium must NOT be the outer product, or the marginal checks
        //    above are being satisfied by the H≡0 answer and `H` is being ignored.
        let worst = (0..k * k).map(|i| (eq1[i] - eq0[i]).abs()).fold(0.0f64, f64::max);
        assert!(worst > 1e-3, "the coupled equilibrium equals the factorised one (worst Δ {worst}) — H is inert");
    }

    /// **TS block: "non-zero H changes the pair score (coupling is real) and stays finite".**
    #[test]
    fn a_non_zero_coupling_changes_the_pair_score_and_stays_finite() {
        let k = 2usize;
        let q1 = make_q(k, 1.0);
        let q2 = make_q(k, 1.3);
        let pi = vec![0.5f64, 0.5];
        let n_nodes = 3usize;
        let postorder: Vec<Node> = vec![0, 1, 2];
        let children_of: Vec<Vec<Node>> = vec![vec![], vec![], vec![0, 1]];
        let bl: Vec<Real> = vec![0.37, 0.81, 0.0];
        let column_nodes: Vec<Node> = vec![0, 1, 2];
        let obs: Vec<(Node, usize)> = vec![(0, 0 * k + 1), (1, 1 * k + 0)];

        let score = |h: &[f64]| {
            pair_column_log_prob(
                &q1, &pi, &q2, &pi, h, k, n_nodes, &postorder, &children_of, &bl, &column_nodes, &obs, 2,
            )
        };
        let zero = score(&vec![0.0f64; k * k]);
        let coupled = score(&[-0.9f64, 0.4, 0.4, -0.9]);
        assert!(zero.is_finite() && coupled.is_finite(), "a pair score is non-finite: {zero} / {coupled}");
        assert!(zero < 0.0 && coupled < 0.0, "a log-probability is non-negative");
        assert!(
            (zero - coupled).abs() > 1e-6,
            "H made no difference to the score ({zero} vs {coupled}) — the coupling is not reaching the peel"
        );
        // A LARGER coupling must move it further, so this is a response and not a one-off constant.
        let stronger = score(&[-2.0f64, 0.9, 0.9, -2.0]);
        assert!(
            (zero - stronger).abs() > (zero - coupled).abs(),
            "doubling H did not move the score further: {zero} / {coupled} / {stronger}"
        );
    }

    /// **TS block: "rejects column pairs with mismatched present-node sets (DP-0 scope)" — ⛔ DECLARED
    /// NOT TO PORT, with the measurement that settles it.**
    ///
    /// ✔ MEASURED 2026-12-01. The reference has TWO two-column entries: `pairColumnLogProb`, which
    /// THROWS *"colI and colJ must share a present-node set (identical-presence pairs only)"*, and
    /// `pairColumnLogProbPartial`, which handles the mismatch (`\secref{tkfdp-pair-ctmc}` "Partial
    /// presence"). ⇒ the refusal is a SCOPE RESTRICTION on the narrower of two siblings, not a property
    /// of the pair CTMC.
    ///
    /// Rust has no function with that restriction to refuse FROM:
    /// * `pair_column_log_prob` (this module) takes ONE fused `column_nodes` plus
    ///   `leaf_joint_obs` carrying `res_i·k + res_j`, so "the two columns disagree about which nodes
    ///   are present" is **unrepresentable in the signature** — there is only one node set;
    /// * `tkfdp::pair_column_log_prob_partial` is the two-column entry, and it is the PARTIAL one: it
    ///   computes the present-set overlap and takes an independent-factorisation fast path when the
    ///   two columns share no node. It is a strict GENERALISATION of the DP-0 scope.
    ///
    /// ⇒ porting the throw would mean ADDING a narrowing the port does not have — the opposite of what
    /// a faithful port does, and a capability loss under D-C. The partial path's own correctness is
    /// `felsenstein-paired-partial.test.ts`'s row, not this one.
    ///
    /// What IS assertable here, and is asserted below, is the premise that makes the declaration
    /// checkable: the low-level kernel reads its observations THROUGH `column_nodes`, so a stray
    /// observation naming a node outside the column cannot perturb the answer.
    #[test]
    fn an_observation_outside_the_column_cannot_perturb_the_fused_kernel() {
        let k = 2usize;
        let q = make_q(k, 1.0);
        let pi = vec![0.5f64, 0.5];
        let bl: Vec<Real> = vec![0.37, 0.81, 0.0];
        let children_of: Vec<Vec<Node>> = vec![vec![], vec![], vec![0, 1]];
        let score = |column_nodes: &[Node], obs: &[(Node, usize)]| {
            pair_column_log_prob(
                &q, &pi, &q, &pi, &vec![0.0f64; k * k], k, 3,
                &[0, 1, 2], &children_of, &bl, column_nodes, obs, 2,
            )
        };
        let full = score(&[0, 1, 2], &[(0, 1), (1, 2)]);
        assert!(full.is_finite() && full < 0.0, "the control scored {full}");

        // Drop node 1 from the column but LEAVE its observation: the kernel must return exactly what
        // the column-without-node-1 returns, i.e. the stray observation is not read.
        let dropped = score(&[0, 2], &[(0, 1)]);
        let stray = score(&[0, 2], &[(0, 1), (1, 2)]);
        assert_eq!(
            dropped.to_bits(),
            stray.to_bits(),
            "an observation on a node OUTSIDE column_nodes changed the score ({dropped} vs {stray}) — \
             the kernel is not reading its observations through the column"
        );
        // ⛔ NON-VACUITY: dropping the node must MATTER, or the equality above is comparing two copies
        //    of the same trivial answer.
        assert!(
            (dropped - full).abs() > 1e-6,
            "dropping a node did not change the score ({dropped} vs {full}) — the fixture is degenerate"
        );
    }

    /// A simple reversible k-state generator with uniform π, scaled by `rate`.
    fn make_q(k: usize, rate: Real) -> Vec<Real> {
        let mut q = vec![0.0f64; k * k];
        for i in 0..k {
            for j in 0..k {
                q[i * k + j] = if i == j { -rate } else { rate / (k as f64 - 1.0) };
            }
        }
        q
    }

}
