//! P2 engine layer (doc/plans/rust-port.md §5) — `History` + `BuildMSA` + the
//! target log-likelihood, assembled on top of the leaf kernels
//! (`felsenstein_probspace`, `matexp`).  This is the start of moving the ENGINE
//! (not just the kernels) into Rust so the TS↔WASM boundary is crossed once per
//! move (P2), instead of per-kernel.
//!
//! Slice 1a-i: `BuildMSA` + the substitution half `logSub` — the Rust port of
//! `ts/history.ts` `BuildMSA` + `ts/mcmc.ts` `computeLogSub`.  Validated to ~1e-9
//! against the TS reference (`engine-logsub-parity.test.ts`).  The indel half
//! `logIndel` and the moves follow in later slices.

use crate::detm::DetMath;
use crate::felsenstein::FelsensteinParams;
use crate::felsenstein_probspace::{
    column_log_prob_probspace, column_log_profile_probspace_into, updown_column_probspace_into,
    FelsensteinProbspaceScratch, ProbspaceBranchMatrices,
};
use crate::envelope::{make_alignment_banded_envelope, make_minimal_realign_band, Envelope, LocalAlignmentEnvelope, StatePathEnvelope, STATE_D, STATE_E, STATE_I, STATE_M, STATE_S};
use crate::math::{log_1m_exp, log_add_exp, log_hypergeom_2f1, log_sum_exp, NEG_INF};
use crate::matexp::ReversibleExp;
use crate::rng::MersenneTwister;
use crate::smide_probspace::{
    build_probspace_forward_matrix, build_probspace_forward_matrix_enveloped, ProbspaceForwardMatrix,
};
use crate::tkf92::{tkf92_joint_log_transition, tkf92_root_length_log_prob, tkf92_triad_log_transition};
use crate::tree::{
    anc, canonical_root, degree, desc, directed_topology, get_tree_nodes, make_branch_key,
    parse_branch, postorder, BranchKey, Directed, Node, Tree,
};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::VecDeque;

// SMIDE states — match `ts` `SmideStateIndex` / `envelope.rs` `STATE_*`.
const ST_S: u8 = 0;
const ST_M: u8 = 1;
const ST_I: u8 = 2;
const ST_D: u8 = 3;
const ST_E: u8 = 4;

/// Serialized History from the TS loader.  `pairwise` is stored CANONICALLY, the
/// same way `ts` `PairwiseAlignmentMap` stores it: keyed by branch `(lo, hi)` with
/// `pairs[k] = [loPos, hiPos]` sorted by loPos (`history.pairwise.get(lo, hi)
/// .getPairs()` on the TS side, `lo < hi`).  `build_msa` re-orients to ancestor→
/// descendant per branch; `log_indel` consumes the canonical form directly (as TS
/// `computeLogIndel` does, iterating `history.pairwise` with `[m,n]=parseBranch`).
#[derive(Deserialize)]
pub struct HistoryData {
    /// Undirected branch endpoints.
    pub edges: Vec<[Node; 2]>,
    /// `(nodeA, nodeB, branch length)`.
    pub branch_length: Vec<(Node, Node, f64)>,
    /// `(node, sequence length)`.
    pub seq_len: Vec<(Node, usize)>,
    /// `(node, residue SymIndex per position)`.
    pub seqs: Vec<(Node, Vec<u32>)>,
    /// Per branch: `lo`, `hi` (`lo < hi`), canonical `[[loPos, hiPos]]` sorted by loPos.
    pub pairwise: Vec<PairwiseData>,
}

#[derive(Deserialize)]
pub struct PairwiseData {
    pub lo: Node,
    pub hi: Node,
    pub pairs: Vec<[usize; 2]>,
}

#[derive(Clone)]
struct History {
    tree: Tree,
    branch_length: FxHashMap<BranchKey, f64>,
    seq_len: FxHashMap<Node, usize>,
    seqs: FxHashMap<Node, Vec<u32>>,
    pairwise: FxHashMap<BranchKey, Vec<[usize; 2]>>,
}

impl History {
    fn from_data(d: &HistoryData) -> Self {
        let mut tree = Tree::default();
        for e in &d.edges {
            tree.insert(make_branch_key(e[0], e[1]));
        }
        let mut branch_length = FxHashMap::default();
        for &(a, b, l) in &d.branch_length {
            branch_length.insert(make_branch_key(a, b), l);
        }
        let mut seq_len = FxHashMap::default();
        for &(n, l) in &d.seq_len {
            seq_len.insert(n, l);
        }
        let mut seqs = FxHashMap::default();
        for (n, s) in &d.seqs {
            seqs.insert(*n, s.clone());
        }
        let mut pairwise = FxHashMap::default();
        for p in &d.pairwise {
            pairwise.insert(make_branch_key(p.lo, p.hi), p.pairs.clone());
        }
        History { tree, branch_length, seq_len, seqs, pairwise }
    }
}

/// Port of `ts/smide.ts` `MostProbableStatePath` — a pairwise alignment (pairs of
/// `[ancPos, descPos]`, sorted by ancPos) → the descendant's SMIDE state path.
fn most_probable_state_path(pairs: &[[usize; 2]], len_x: usize, len_y: usize) -> Vec<u8> {
    let mut path = Vec::with_capacity(len_x + len_y + 2);
    path.push(ST_S);
    let (mut x, mut y) = (0usize, 0usize);
    for p in pairs {
        let (i, j) = (p[0], p[1]);
        while y < j {
            path.push(ST_I);
            y += 1;
        }
        while x < i {
            path.push(ST_D);
            x += 1;
        }
        path.push(ST_M);
        x += 1;
        y += 1;
    }
    while y < len_y {
        path.push(ST_I);
        y += 1;
    }
    while x < len_x {
        path.push(ST_D);
        x += 1;
    }
    path.push(ST_E);
    path
}

/// Port of `ts/history.ts` `BuildMSA`.  Returns per-column `(node, seqPos)` lists.
/// The column ORDER can differ from TS (canonical child order), but the column
/// SET is homology-determined, so the per-column-summed likelihood is invariant.
fn build_msa(h: &History, root: Node, dir: &Directed, post: &[Node]) -> Vec<Vec<(Node, usize)>> {
    if h.tree.is_empty() {
        return vec![];
    }
    let mut state_path: FxHashMap<Node, Vec<u8>> = FxHashMap::default();
    let root_len = *h.seq_len.get(&root).unwrap_or(&0);
    let mut rp = Vec::with_capacity(root_len + 2);
    rp.push(ST_S);
    for _ in 0..root_len {
        rp.push(ST_I);
    }
    rp.push(ST_E);
    state_path.insert(root, rp);
    for &bk in h.tree.iter() {
        let (lo, hi) = parse_branch(bk); // lo < hi (canonical pairwise orientation x=lo, y=hi)
        let m = anc(lo, hi, dir);
        let n = desc(lo, hi, dir);
        let canon: &[[usize; 2]] = h.pairwise.get(&bk).map(|v| v.as_slice()).unwrap_or(&[]);
        // Orient canonical (x=lo, y=hi) → (ancPos, descPos) for MostProbableStatePath.
        let oriented: Vec<[usize; 2]> = if m == lo {
            canon.to_vec()
        } else {
            // ancestor is `hi`: transpose (swap) then re-sort by the new x (= hiPos),
            // mirroring ts PairwiseAlignment.transpose() + the constructor's sort-by-x.
            let mut t: Vec<[usize; 2]> = canon.iter().map(|p| [p[1], p[0]]).collect();
            t.sort_unstable_by_key(|p| p[0]);
            t
        };
        let lx = *h.seq_len.get(&m).unwrap_or(&0);
        let ly = *h.seq_len.get(&n).unwrap_or(&0);
        state_path.insert(n, most_probable_state_path(&oriented, lx, ly));
    }

    let nodes = get_tree_nodes(&h.tree);
    let mut jc: FxHashMap<Node, usize> = FxHashMap::default();
    let mut kc: FxHashMap<Node, usize> = FxHashMap::default();
    for &n in &nodes {
        jc.insert(n, 0);
        kc.insert(n, 0);
    }
    let mut msa: Vec<Vec<(Node, usize)>> = Vec::new();
    loop {
        let rk = *kc.get(&root).unwrap();
        if state_path[&root][rk] == ST_E {
            break;
        }
        // First postorder node whose NEXT state is an insertion (bounds-guarded:
        // an out-of-range index is TS `undefined !== I` ⇒ skip).
        let mut m = root;
        for &n in post {
            let kn = *kc.get(&n).unwrap();
            let sp = &state_path[&n];
            if kn + 1 < sp.len() && sp[kn + 1] == ST_I {
                m = n;
                break;
            }
        }
        let mut column: Vec<(Node, usize)> = Vec::new();
        let mut unexpanded = vec![m];
        while let Some(cur) = unexpanded.pop() {
            let knew = *kc.get(&cur).unwrap() + 1;
            kc.insert(cur, knew);
            let state = state_path[&cur][knew];
            if state == ST_M || state == ST_I {
                let jj = *jc.get(&cur).unwrap();
                column.push((cur, jj));
                jc.insert(cur, jj + 1);
            }
            if state != ST_D {
                if let Some(kids) = dir.children.get(&cur) {
                    for &c in kids {
                        unexpanded.push(c);
                    }
                }
            }
        }
        if !column.is_empty() {
            msa.push(column);
        }
    }
    msa
}

/// Port of `ts/tree.ts` `SubtreeRoot`: BFS down from `root`, the FIRST column-present
/// node reached — the read-out node for the column's induced subtree (reversible-Q
/// root-independence holds within it).  `present` is the column's node set.
fn subtree_root(present: &FxHashSet<Node>, root: Node, dir: &Directed) -> Node {
    let mut q = VecDeque::new();
    q.push_back(root);
    let mut visited: FxHashSet<Node> = FxHashSet::default();
    visited.insert(root);
    while let Some(n) = q.pop_front() {
        if present.contains(&n) {
            return n;
        }
        if let Some(kids) = dir.children.get(&n) {
            for &c in kids {
                if visited.insert(c) {
                    q.push_back(c);
                }
            }
        }
    }
    root // unreachable for a valid (connected) column; matches "no node reachable" guard shape
}

/// The substitution half of the target log-likelihood — the Rust port of
/// `ts/mcmc.ts` `computeLogSub` for a single-class REVERSIBLE `Q` (row-major
/// `q_row_major`, equilibrium `pi`).  `BuildMSA`, then per column the rescaled
/// probability-space Felsenstein at the column's subtree root, summed.  Matches
/// `computeLogSub` to ~1e-9 (probspace machine precision + summation-order ULP).
pub fn engine_log_sub(d: &HistoryData, q_row_major: &[f64], pi: &[f64], table: &ObsTable) -> f64 {
    log_sub_history(&History::from_data(d), q_row_major, pi, table)
}

/// The CSR observed→augmented expansion table (§27 IUPAC): `flat[offsets[o]..offsets[o+1]]` is the set
/// of augmented (C·A) states an observed symbol `o` lights up.  Built HOST-side by TS `buildObservationMap`
/// (`ts/wasm/felsenstein-wasm.ts obsExpansionTableCSR`) — the SINGLE source of truth shared by all tiers —
/// and threaded in verbatim; the engine NEVER reconstructs it (that would need alphabet info + risk
/// divergence).  EMPTY ⇒ the legacy `obs + c·bs` block-replication fallback (bit-identical for canonical
/// residues, where table == legacy).  NOT `Copy` (held separately from `SubModel`).
#[derive(Clone, Default)]
pub struct ObsTable {
    pub offsets: Vec<u32>,
    pub flat: Vec<u32>,
}

/// Light up the augmented CLV states an observed symbol maps to — matching the kernel's `use_table`
/// branch (`felsenstein.rs` / `felsenstein_probspace.rs`) EXACTLY.  `aug_dim` = full CLV dim (C·A),
/// `bs` = per-class block size (A).  With a non-empty table + in-range `obs`, iterates the CSR set;
/// else the legacy `c·bs + obs` replication over the `aug_dim/bs` blocks.  `set1(aug)` marks state `aug`.
#[inline]
fn light_up(obs: u8, aug_dim: usize, bs: usize, table: &ObsTable, mut set1: impl FnMut(usize)) {
    let o = obs as usize;
    if !table.offsets.is_empty() && o + 1 < table.offsets.len() {
        let (s, e) = (table.offsets[o] as usize, table.offsets[o + 1] as usize);
        for &aug in &table.flat[s..e] {
            set1(aug as usize);
        }
    } else {
        let n_blocks = if bs == 0 { 1 } else { aug_dim / bs };
        for c in 0..n_blocks {
            set1(c * bs + o);
        }
    }
}

/// Build the single-class `FelsensteinParams` (block_size = A) + its exp'd `ProbspaceBranchMatrices`,
/// for the tree ROOTED
/// AT `root` (directed topology + postorder + per-child `ln(max(exp(Q·t),0))`).  Shared by
/// `log_sub_history` (rooted at the canonical root) and `log_history_root_pswm` (rooted at
/// the profile node), mirroring the TS `precomputeFelsensteinParams(rateMatrix, bl, tree, root)`.
fn build_felsenstein_params(
    h: &History, root: Node, q_row_major: &[f64], pi: &[f64], table: &ObsTable,
) -> (FelsensteinParams, ProbspaceBranchMatrices) {
    let a = pi.len();
    // SUBSTITUTION-SCOPE contract (P2): THIS builder handles a single-class dense REVERSIBLE generator
    // (`ReversibleExp` symmetrises `Q` via `pi` and assumes detailed balance `π_i Q_ij = π_j Q_ji`).
    // Rate MIXTURES (+Γ / +I / +I+Γ) — INCLUDING at the codon alphabet (A=61, "codon-blocky") — are
    // handled by [`build_felsenstein_params_mixture`] (a BlockyRateMatrix of rate-scaled copies of one
    // reversible base Q); IUPAC / gaps-as-missing leaf observations are handled by the CSR observation
    // table threaded into `FelsensteinParams` (`ObsTable`/`light_up`).  Genuinely OUT of scope: a
    // BlockyRateMatrix whose C blocks are DIFFERENT generators (`mix.*` C-mixture / CAT-GTR, per-class
    // π_c — future step 10), and a NON-reversible `Q` (bit-identity to TS `math.expm` is infeasible +
    // no production model triggers it ⇒ GATED, not ported — §27).  A non-reversible `Q` here would give
    // SILENTLY WRONG results (ReversibleExp force-symmetrises), so assert reversibility.  (rust-port.md
    // §15/§27 substitution-scope.)
    debug_assert!(
        {
            let mut ok = true;
            for i in 0..a {
                for j in 0..a {
                    let lhs = pi[i] * q_row_major[i * a + j];
                    let rhs = pi[j] * q_row_major[j * a + i];
                    if (lhs - rhs).abs() > 1e-9 * (1.0 + lhs.abs() + rhs.abs()) {
                        ok = false;
                    }
                }
            }
            ok
        },
        "engine substitution factor requires a REVERSIBLE single-class Q (π_i Q_ij = π_j Q_ji); \
         mixtures/IUPAC/non-reversible models are out of P2 scope — route them to the TS fallback."
    );
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let n_nodes = (get_tree_nodes(&h.tree).into_iter().max().unwrap() as usize) + 1;
    let rev = ReversibleExp::new(&nalgebra::DMatrix::from_row_slice(a, a, q_row_major), pi);
    let mut children_of: Vec<Vec<Node>> = vec![Vec::new(); n_nodes];
    for (&p, kids) in &dir.children {
        children_of[p as usize] = kids.clone();
    }
    let mut log_branch: Vec<Vec<f64>> = vec![Vec::new(); n_nodes];
    for c in 0..n_nodes {
        if let Some(&p) = dir.parent.get(&(c as Node)) {
            let bk = make_branch_key(p, c as Node);
            let len = *h.branch_length.get(&bk).unwrap_or(&0.0);
            let le = rev.log_exp_at(len); // ln(max(exp(Q·t), 0)), dense A×A
            let mut flat = vec![0.0f64; a * a];
            for i in 0..a {
                for jj in 0..a {
                    flat[i * a + jj] = le[(i, jj)];
                }
            }
            log_branch[c] = flat;
        }
    }
    let log_pi: Vec<f64> = pi.iter().map(|&p| p.dln()).collect();
    let params = FelsensteinParams {
        alphabet_size: a,
        block_size: a,
        postorder: post,
        children_of,
        log_branch_matrix_per_child: log_branch,
        log_pi,
        n_nodes,
        obs_to_aug_offsets: table.offsets.clone(),
        obs_to_aug_flat: table.flat.clone(),
    };
    let branch = ProbspaceBranchMatrices::from_params(&params);
    (params, branch)
}

/// A rate-mixture block for the augmented-alphabet Felsenstein (+Γ / +I).  One rate class:
/// `Invariant` (a zero generator ⇒ identity transition ⇒ the invariable-sites class) or `Scaled(s)`
/// (the base Q with off-diagonals ×s ⇒ rate s), with mixing weight `weight`.  The augmented alphabet
/// is `C·A` with `log_pi[c·A+i] = ln(weight_c · π_i)` and block-diagonal transitions — the layout
/// `column_log_prob_probspace` already consumes.  Block ORDER is load-bearing for byte-identity (TS
/// tkf92ParamsFromState: invariant FIRST, then the gamma/base blocks).
#[derive(Clone, Copy)]
enum RateBlockKind {
    Invariant,
    Scaled(f64),
}
#[derive(Clone, Copy)]
struct MixtureBlock {
    kind: RateBlockKind,
    weight: f64,
}

/// Mixture variant of [`build_felsenstein_params`]: the C-block augmented (C·A) params from `blocks`
/// (in order).  A `Scaled(s)` block builds `ReversibleExp` on the scaled generator constructed the
/// SAME way as TS `scaleDenseRateMatrix` (off-diagonals ×s, then `setNegativeDiagonal` = `diag_i =
/// −Σ_{j≠i} s·Q_ij`, j ascending — byte-identical to TS, and −(Σ)≡Σ(−) in IEEE), then `log_exp_at(t)`
/// — the P0.3 scale-then-exp discipline (NOT base-Q at length s·t, which forms the eigen-product in a
/// different order ⇒ last-ULP drift).  The `Invariant` block is the identity log-transition (0 on the
/// diagonal, −∞ off) — NOT fed through `ReversibleExp` (the zero-matrix eigensolve is degenerate).
/// `log_pi[c·A+i] = ln(weight_c · π_i)` (the PRODUCT then ln, per TS — see the body).  A single
/// `Scaled(1.0)` block at weight 1 is byte-identical to [`build_felsenstein_params`] (Q·1 ≡ Q, ln(1·π) = ln π).
fn build_felsenstein_params_mixture(
    h: &History, root: Node, q_row_major: &[f64], pi: &[f64], blocks: &[MixtureBlock], table: &ObsTable,
) -> (FelsensteinParams, ProbspaceBranchMatrices) {
    let a = pi.len();
    // The BASE `Q` must be REVERSIBLE w.r.t. `pi` — each `Scaled` block reuses `ReversibleExp` on a
    // ×s-scaled copy (which inherits reversibility), so a non-reversible base would be silently
    // force-symmetrised and mis-scored.  Dev backstop (release-gated at the boundary); GY94/GTR/+Γ pass.
    debug_assert!(
        {
            let mut ok = true;
            for i in 0..a {
                for j in 0..a {
                    let (lhs, rhs) = (pi[i] * q_row_major[i * a + j], pi[j] * q_row_major[j * a + i]);
                    if (lhs - rhs).abs() > 1e-9 * (1.0 + lhs.abs() + rhs.abs()) { ok = false; }
                }
            }
            ok
        },
        "build_felsenstein_params_mixture requires a REVERSIBLE base Q (π_i Q_ij = π_j Q_ji); mix.* \
         per-class-different-generator blocky + non-reversible Q are out of scope (§27)."
    );
    let c = blocks.len();
    let aug = c * a;
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let n_nodes = (get_tree_nodes(&h.tree).into_iter().max().unwrap() as usize) + 1;
    // One ReversibleExp per non-invariant block, on the scaled generator (scaleDenseRateMatrix-exact).
    let revs: Vec<Option<ReversibleExp>> = blocks
        .iter()
        .map(|b| match b.kind {
            RateBlockKind::Invariant => None,
            RateBlockKind::Scaled(s) => {
                let mut scaled = vec![0.0f64; a * a];
                for i in 0..a {
                    let mut diag = 0.0f64;
                    for jj in 0..a {
                        if i != jj {
                            let v = q_row_major[i * a + jj] * s;
                            scaled[i * a + jj] = v;
                            diag -= v; // −Σ_{j≠i} s·Q_ij, j ascending (== TS setNegativeDiagonal)
                        }
                    }
                    scaled[i * a + i] = diag;
                }
                Some(ReversibleExp::new(&nalgebra::DMatrix::from_row_slice(a, a, &scaled), pi))
            }
        })
        .collect();
    let mut children_of: Vec<Vec<Node>> = vec![Vec::new(); n_nodes];
    for (&p, kids) in &dir.children {
        children_of[p as usize] = kids.clone();
    }
    let mut log_branch: Vec<Vec<f64>> = vec![Vec::new(); n_nodes];
    for cn in 0..n_nodes {
        if let Some(&p) = dir.parent.get(&(cn as Node)) {
            let bk = make_branch_key(p, cn as Node);
            let len = *h.branch_length.get(&bk).unwrap_or(&0.0);
            let mut flat = vec![0.0f64; c * a * a]; // C contiguous a×a blocks (block-packed)
            for (bi, blk) in blocks.iter().enumerate() {
                let base = bi * a * a;
                match &revs[bi] {
                    None => {
                        // invariant: exp(0·t) = I ⇒ log-transition is 0 on the diagonal, −∞ off.
                        for i in 0..a {
                            for jj in 0..a {
                                flat[base + i * a + jj] = if i == jj { 0.0 } else { NEG_INF };
                            }
                        }
                        let _ = blk;
                    }
                    Some(rev) => {
                        let le = rev.log_exp_at(len);
                        for i in 0..a {
                            for jj in 0..a {
                                flat[base + i * a + jj] = le[(i, jj)];
                            }
                        }
                    }
                }
            }
            log_branch[cn] = flat;
        }
    }
    // log_pi[c·A+i] = ln(w_c · π_i) — the PRODUCT then ln, matching TS BlockyRateMatrix
    // `eqmProbs[c·A+i] = weights[c]·blockEqm_c[i]` then `logPi = eqmProbs.map(ln)` (submat.ts:558 +
    // felsenstein.ts:214).  NOT ln(w_c)+ln(π_i) — that differs by a ULP (the +Γ DNA-4 divergence).
    let mut log_pi = vec![0.0f64; aug];
    for (bi, blk) in blocks.iter().enumerate() {
        for i in 0..a {
            log_pi[bi * a + i] = (blk.weight * pi[i]).dln();
        }
    }
    let params = FelsensteinParams {
        alphabet_size: aug,
        block_size: a,
        postorder: post,
        children_of,
        log_branch_matrix_per_child: log_branch,
        log_pi,
        n_nodes,
        obs_to_aug_offsets: table.offsets.clone(),
        obs_to_aug_flat: table.flat.clone(),
    };
    let branch = ProbspaceBranchMatrices::from_params(&params);
    (params, branch)
}

/// The C-block augmented Felsenstein params for a PROFILE mixture (C-mixture / LG+C) — the per-class-
/// GENERATOR sibling of [`build_felsenstein_params_mixture`] (which rate-SCALES one shared base Q).  Each
/// block `c` is its OWN reversible generator `Q_c` (reversible w.r.t. its OWN stationary `π^(c)`), and the
/// root prior is per-class `log_pi[c·A+i] = ln(w_c·π^(c)_i)` — the PRODUCT then ln, matching TS
/// `BlockyRateMatrix.eqmProbs[c·A+i]=weights[c]·blockEqm_c[i]` then `logPi=eqmProbs.map(ln)`.  The blocks are
/// block-diagonal (no cross-class transitions), so `column_log_prob_probspace` gives `Σ_col log Σ_c
/// w_c·f_c(col)` — the marginalised profile mixture — == TS `computeLogSub(BlockyRateMatrix)`.
fn build_felsenstein_params_profile_mixture(
    h: &History, root: Node, class_q: &[Vec<f64>], class_pi: &[Vec<f64>], weights: &[f64], table: &ObsTable,
) -> (FelsensteinParams, ProbspaceBranchMatrices) {
    let a = class_pi[0].len();
    let c = class_q.len();
    let aug = c * a;
    // Each class Q_c must be reversible w.r.t. its own π^(c) (build_gtr_q guarantees it); dev backstop.
    debug_assert!(
        {
            let mut ok = true;
            for k in 0..c {
                for i in 0..a {
                    for j in 0..a {
                        let (lhs, rhs) = (class_pi[k][i] * class_q[k][i * a + j], class_pi[k][j] * class_q[k][j * a + i]);
                        if (lhs - rhs).abs() > 1e-9 * (1.0 + lhs.abs() + rhs.abs()) { ok = false; }
                    }
                }
            }
            ok
        },
        "build_felsenstein_params_profile_mixture requires each class Q_c reversible w.r.t. its own π^(c)"
    );
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let n_nodes = (get_tree_nodes(&h.tree).into_iter().max().unwrap() as usize) + 1;
    let revs: Vec<ReversibleExp> = (0..c)
        .map(|k| ReversibleExp::new(&nalgebra::DMatrix::from_row_slice(a, a, &class_q[k]), &class_pi[k]))
        .collect();
    let mut children_of: Vec<Vec<Node>> = vec![Vec::new(); n_nodes];
    for (&p, kids) in &dir.children {
        children_of[p as usize] = kids.clone();
    }
    let mut log_branch: Vec<Vec<f64>> = vec![Vec::new(); n_nodes];
    for cn in 0..n_nodes {
        if let Some(&p) = dir.parent.get(&(cn as Node)) {
            let bk = make_branch_key(p, cn as Node);
            let len = *h.branch_length.get(&bk).unwrap_or(&0.0);
            let mut flat = vec![0.0f64; c * a * a];
            for (bi, rev) in revs.iter().enumerate() {
                let base = bi * a * a;
                let le = rev.log_exp_at(len);
                for i in 0..a {
                    for jj in 0..a {
                        flat[base + i * a + jj] = le[(i, jj)];
                    }
                }
            }
            log_branch[cn] = flat;
        }
    }
    let mut log_pi = vec![0.0f64; aug];
    for (bi, w) in weights.iter().enumerate() {
        for i in 0..a {
            log_pi[bi * a + i] = (w * class_pi[bi][i]).dln();
        }
    }
    let params = FelsensteinParams {
        alphabet_size: aug,
        block_size: a,
        postorder: post,
        children_of,
        log_branch_matrix_per_child: log_branch,
        log_pi,
        n_nodes,
        obs_to_aug_offsets: table.offsets.clone(),
        obs_to_aug_flat: table.flat.clone(),
    };
    let branch = ProbspaceBranchMatrices::from_params(&params);
    (params, branch)
}

/// `logSub` for a rate-MIXTURE (+Γ / +I) history: the C-block augmented Felsenstein.  Reuses the
/// (already block-aware) `column_log_prob_probspace` per column — the per-class marginalisation is
/// implicit in the block-diagonal peel + the root `Σ_s (w_c·π_i)·clv[s]`.  A single `Scaled(1.0)`
/// block reduces to `log_sub_history`.
fn log_sub_history_mixture(h: &History, q_row_major: &[f64], pi: &[f64], blocks: &[MixtureBlock], table: &ObsTable) -> f64 {
    if h.tree.is_empty() {
        return 0.0;
    }
    let a = pi.len();
    let aug = blocks.len() * a;
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let msa = build_msa(h, root, &dir, &post);
    let (params, branch) = build_felsenstein_params_mixture(h, root, q_row_major, pi, blocks, table);
    let n_nodes = params.n_nodes;
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, aug);
    let mut total = 0.0f64;
    for col in &msa {
        let present: FxHashSet<Node> = col.iter().map(|&(n, _)| n).collect();
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    leaf_residues.push((n, seq[pos] as u8)); // OBSERVED symbol; the kernel broadcasts to all C blocks
                }
            }
        }
        let sroot = subtree_root(&present, root, &dir);
        total += column_log_prob_probspace(&params, &branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
    }
    total
}

/// WASM/test entry: `logSub` under the +I (invariable-sites) mixture at a FIXED `p_inv` — the 2-class
/// mixture `[Invariant(w=p_inv), Scaled(1/(1−p_inv), w=1−p_inv)]` (invariant-first, MrBayes rescale
/// so the mixture-mean rate stays 1).  Parity target: TS `computeLogSub` on the `tkf92ParamsFromState`
/// blocky matrix with `rates.invariantFraction = p_inv`.  `p_inv=0` ⇒ single-class (== engine_log_sub).
pub fn engine_log_sub_invariable(d: &HistoryData, q_row_major: &[f64], pi: &[f64], p_inv: f64, table: &ObsTable) -> f64 {
    let h = History::from_data(d);
    // +I alone == the k=1 gamma case: MixtureCfg::blocks gives [Invariant(p_inv), Scaled(1/(1−p_inv), 1−p_inv)].
    log_sub_history_mix(&h, q_row_major, pi, MixtureCfg { p_inv, gamma_alpha: 0.0, gamma_k: 1 }, table)
}

/// WASM/test entry: `logSub` under the discretised-Γ (+Γ) rate mixture — K classes with Yang-median
/// rates `r_k = yang_gamma_rates(K, α)` (mean 1), optionally with a +I invariant class (`p_inv>0`).
/// Blocks (invariant-FIRST if present): `Scaled(r_k · invScale)` at weight `(1−p_inv)/K`, `invScale =
/// 1/(1−p_inv)` (the MrBayes rescale ⇒ mixture-mean rate 1).  `K==1 && p_inv≤0` ⇒ single-class (== the
/// TS `tkf92ParamsFromState` K==1-&&-!pInv bail).  Parity target: TS `computeLogSub` on the +Γ (/+I+G)
/// BlockyRateMatrix from `tkf92ParamsFromState` with `rates.gammaAlpha`/`rates.gammaK`
/// (/`rates.invariantFraction`).
pub fn engine_log_sub_gamma(d: &HistoryData, q_row_major: &[f64], pi: &[f64], alpha: f64, k: usize, p_inv: f64, table: &ObsTable) -> f64 {
    let h = History::from_data(d);
    log_sub_history_mix(&h, q_row_major, pi, MixtureCfg { p_inv, gamma_alpha: alpha, gamma_k: k }, table)
}

// ============================================================================
// Rate-mixture STATE + substitution-parameter MOVE config (P2 1b/2b: +I pInvSlide, +Γ alphaSlide).
// ============================================================================

/// The MUTABLE rate-mixture state read by every move's `logSub`.  `p_inv` (+I invariant fraction; ≤0
/// ⇒ no +I) + `gamma_alpha`/`gamma_k` (discretised-Γ shape + category count; `gamma_k ≤ 1` ⇒ no +Γ).
/// `pInvSlide` mutates `p_inv`, `alphaSlide` mutates `gamma_alpha`; `gamma_k` is fixed for the run.
#[derive(Clone, Copy)]
pub struct MixtureCfg {
    pub p_inv: f64,
    pub gamma_alpha: f64,
    pub gamma_k: usize,
}
impl MixtureCfg {
    /// No mixture (single-class Q) — the DEFAULT; `log_sub_history_mix` routes it to `log_sub_history`.
    pub fn trivial() -> Self {
        MixtureCfg { p_inv: 0.0, gamma_alpha: 0.0, gamma_k: 0 }
    }
    fn is_trivial(&self) -> bool {
        self.p_inv <= 0.0 && self.gamma_k <= 1
    }
    /// The number of mixture blocks (== `blocks().len()`) without recomputing the Yang rates — the
    /// invariant block (if `p_inv>0`) plus `max(1, gamma_k)` scaled blocks.
    fn block_count(&self) -> usize {
        let k = self.gamma_k.max(1);
        if self.p_inv > 0.0 {
            k + 1
        } else {
            k
        }
    }
    /// The ordered mixture blocks — invariant FIRST (if `p_inv>0`), then `K = max(1, gamma_k)` scaled
    /// blocks `Scaled(r_k · invScale)` at weight `(1−p_inv)/K`.  EXACTLY the `engine_log_sub_gamma`
    /// assembly (so the +Γ/+I byte-identity gate validates the runtime path); the +I-alone case is `K=1`.
    fn blocks(&self) -> Vec<MixtureBlock> {
        let pv = if self.p_inv > 0.0 { self.p_inv } else { 0.0 };
        let k = self.gamma_k.max(1);
        let inv_scale = if pv > 0.0 { 1.0 / (1.0 - pv) } else { 1.0 };
        let w = (1.0 - pv) / k as f64;
        let rates = crate::gamma::yang_gamma_rates(k, self.gamma_alpha);
        let mut blocks: Vec<MixtureBlock> = Vec::with_capacity(k + 1);
        if pv > 0.0 {
            blocks.push(MixtureBlock { kind: RateBlockKind::Invariant, weight: pv });
        }
        for &rk in &rates {
            blocks.push(MixtureBlock { kind: RateBlockKind::Scaled(rk * inv_scale), weight: w });
        }
        blocks
    }
}

/// `logSub` under the current mixture STATE: single-Q when trivial (byte-identical to the default
/// chain), else the C-block augmented Felsenstein.
fn log_sub_history_mix(h: &History, q_row_major: &[f64], pi: &[f64], mix: MixtureCfg, table: &ObsTable) -> f64 {
    if mix.is_trivial() {
        log_sub_history(h, q_row_major, pi, table)
    } else {
        log_sub_history_mixture(h, q_row_major, pi, &mix.blocks(), table)
    }
}

/// The Holmes-Rubin E-step root — port of `ts/substmodels/holmes-rubin.ts chooseRoot`: the
/// HIGHEST-degree node (degree ≥ 2), ties broken by SMALLEST node id.  DISTINCT from
/// [`canonical_root`] (max id); the E-step's `rootOcc` + its numerical scaling path key off it, so
/// it must match TS for byte-identity.  (No degree-≥2 node — a lone edge — is not a real fixture;
/// falls back to the smallest id, deterministically.)
fn choose_root_hr(t: &Tree) -> Node {
    let mut nodes: Vec<Node> = get_tree_nodes(t).into_iter().collect();
    nodes.sort_unstable();
    let mut best = nodes[0];
    let mut best_deg: i64 = -1;
    for &n in &nodes {
        let d = degree(n, t) as i64;
        if d >= 2 && d > best_deg {
            best = n;
            best_deg = d;
        }
        // ties: nodes ascending ⇒ the first (smallest id) at the max degree already wins (no `<` needed).
    }
    best
}

/// Engine-side Holmes-Rubin E-step from a resident `History` + the current generator — the adapter
/// that packs the CSR inputs EXACTLY as `ts/wasm/holmes-rubin-wasm.ts holmesRubinEStepAuto` does (so
/// the shared `holmes_rubin_estep` returns byte-identical stats): the tree orientation from
/// [`choose_root_hr`] (parentOf + branchLen), the columns from [`build_msa`] (canonical root —
/// byte-matched to TS `BuildMSA`/`computeLogSub`), present nodes per column + leaf residues (nodes in
/// `seqs`).  Returns the expected sufficient stats `{ti, root_occ, nij}` the GTR block conditionals read.
fn engine_holmes_rubin_estep(
    h: &History, q: &[f64], pi: &[f64],
) -> crate::holmes_rubin::HrResult {
    let a = pi.len();
    let nodes = get_tree_nodes(&h.tree);
    let n_nodes = (nodes.iter().copied().max().unwrap_or(0) as usize) + 1;
    // Tree orientation: the chooseRoot DFS (parentOf/branchLen).
    let root_hr = choose_root_hr(&h.tree);
    let dir_hr = directed_topology(&h.tree, root_hr);
    let mut parent_of = vec![-1i32; n_nodes];
    for (&c, &p) in &dir_hr.parent {
        parent_of[c as usize] = p as i32;
    }
    let mut branch_len = vec![0.0f64; n_nodes];
    for c in 0..n_nodes {
        if parent_of[c] >= 0 {
            let bk = make_branch_key(parent_of[c] as Node, c as Node);
            branch_len[c] = *h.branch_length.get(&bk).unwrap_or(&0.0);
        }
    }
    // Columns via BuildMSA (canonical root — the construction byte-matched to TS BuildMSA in log_sub).
    let root_c = canonical_root(&h.tree);
    let dir_c = directed_topology(&h.tree, root_c);
    let post_c = postorder(&h.tree, root_c);
    let msa = build_msa(h, root_c, &dir_c, &post_c);
    let mut col_offsets = vec![0u32];
    let mut col_nodes: Vec<u32> = Vec::new();
    let mut res_offsets = vec![0u32];
    let mut res_nodes: Vec<u32> = Vec::new();
    let mut res_obs: Vec<i32> = Vec::new();
    for col in &msa {
        for &(n, _pos) in col {
            col_nodes.push(n as u32);
        }
        col_offsets.push(col_nodes.len() as u32);
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    res_nodes.push(n as u32);
                    res_obs.push(seq[pos] as i32);
                }
            }
        }
        res_offsets.push(res_nodes.len() as u32);
    }
    let n_columns = msa.len();
    crate::holmes_rubin::holmes_rubin_estep(
        a, q, pi, n_nodes, &parent_of, &branch_len, &col_offsets, &col_nodes, &res_offsets,
        &res_nodes, &res_obs, n_columns,
    )
}

/// Expected substitution rate of a generator at equilibrium: `Σ_i π_i·(−M_ii)` (i ascending — the
/// summation order matched to TS `equilibriumRate` in `holmes-rubin.ts` for bit-identity).
fn equilibrium_rate(m: &[f64], pi: &[f64], a: usize) -> f64 {
    let mut s = 0.0;
    for i in 0..a {
        s += pi[i] * (-m[i * a + i]);
    }
    s
}

/// Mixture-aware GTR Holmes–Rubin E-step: the SHARED-ρ/π pooled statistics of `\secref{gtrmixgibbs}`
/// (`\eqref{eq:gtrmixpool}`).  Base generator `base_q` + equilibrium `pi`; the rate mixture `mix`
/// supplies per-class weights + scales.  Builds each class generator `s_c·Q_base` the SAME way as
/// [`build_felsenstein_params_mixture`] (off-diagonals ×s, `setNegativeDiagonal`; invariant ⇒ zero),
/// recovers `s_c` as the equilibrium-flux ratio (matching TS `holmesRubinGtrMixtureEStep` bit-for-bit,
/// 0 for the invariant class), runs [`holmes_rubin_mixture_estep`], and pools: `N_ij=Σ_c N^(c)_ij`,
/// `T̃_i=Σ_c s_c·T^(c)_i`, `r_x=Σ_c r^(c)_x`.  Returns the base-alphabet `HrResult` the GTR conditionals
/// consume with the BASE Q/π.  Only reached when the mixture is non-trivial (`sub.mix.is_trivial()`
/// ⇒ the single-class [`engine_holmes_rubin_estep`] path, byte-identical to the pre-mixture code).
/// The GTR block-Gibbs E-step, mixture-gated: a trivial mixture uses the single-class
/// [`engine_holmes_rubin_estep`] (byte-identical to the pre-mixture path); a +I/+Γ mixture uses the
/// pooled [`engine_holmes_rubin_estep_gtrmix`] (`\secref{gtrmixgibbs}`).
fn hr_estep_gated(h: &History, q: &[f64], pi: &[f64], mix: &MixtureCfg) -> crate::holmes_rubin::HrResult {
    if mix.is_trivial() {
        engine_holmes_rubin_estep(h, q, pi)
    } else {
        engine_holmes_rubin_estep_gtrmix(h, q, pi, mix)
    }
}

fn engine_holmes_rubin_estep_gtrmix(h: &History, base_q: &[f64], pi: &[f64], mix: &MixtureCfg) -> crate::holmes_rubin::HrResult {
    let a = pi.len();
    let blocks = mix.blocks();
    let rate_base = equilibrium_rate(base_q, pi, a);
    let mut class_q: Vec<Vec<f64>> = Vec::with_capacity(blocks.len());
    let mut class_w: Vec<f64> = Vec::with_capacity(blocks.len());
    let mut scale: Vec<f64> = Vec::with_capacity(blocks.len());
    for b in &blocks {
        // Class weight = TS `BlockyRateMatrix.getClassWeight(c)` = Σ_i (w_c·π_i) — the block's total
        // weighted-equilibrium mass (block eqm = the shared base π for a rate mixture), NOT the raw w_c.
        // For π summing to ~1 they match to the bit (why the GTR×mixture gate was already 0.00e+0 with the
        // raw weight), but computing the sum makes this consistent with the C-mixture `cmixture_estep` fix
        // and robust if π ever departs from unit sum.  Accumulated i-order/mult-first (== getClassWeight).
        let mut w = 0.0f64;
        for &p in pi {
            w += b.weight * p;
        }
        class_w.push(w);
        match b.kind {
            RateBlockKind::Invariant => {
                class_q.push(vec![0.0f64; a * a]); // exp(0·t)=I ⇒ no substitutions; rate 0 ⇒ drops out
                scale.push(0.0);
            }
            RateBlockKind::Scaled(s) => {
                let mut sq = vec![0.0f64; a * a];
                for i in 0..a {
                    let mut diag = 0.0f64;
                    for jj in 0..a {
                        if i != jj {
                            let v = base_q[i * a + jj] * s;
                            sq[i * a + jj] = v;
                            diag -= v;
                        }
                    }
                    sq[i * a + i] = diag;
                }
                scale.push(equilibrium_rate(&sq, pi, a) / rate_base); // == s (recovered identically to TS)
                class_q.push(sq);
            }
        }
    }
    // CSR pack (identical to `engine_holmes_rubin_estep`): tree orientation + BuildMSA columns/residues.
    let nodes = get_tree_nodes(&h.tree);
    let n_nodes = (nodes.iter().copied().max().unwrap_or(0) as usize) + 1;
    let root_hr = choose_root_hr(&h.tree);
    let dir_hr = directed_topology(&h.tree, root_hr);
    let mut parent_of = vec![-1i32; n_nodes];
    for (&c, &p) in &dir_hr.parent {
        parent_of[c as usize] = p as i32;
    }
    let mut branch_len = vec![0.0f64; n_nodes];
    for c in 0..n_nodes {
        if parent_of[c] >= 0 {
            let bk = make_branch_key(parent_of[c] as Node, c as Node);
            branch_len[c] = *h.branch_length.get(&bk).unwrap_or(&0.0);
        }
    }
    let root_c = canonical_root(&h.tree);
    let dir_c = directed_topology(&h.tree, root_c);
    let post_c = postorder(&h.tree, root_c);
    let msa = build_msa(h, root_c, &dir_c, &post_c);
    let mut col_offsets = vec![0u32];
    let mut col_nodes: Vec<u32> = Vec::new();
    let mut res_offsets = vec![0u32];
    let mut res_nodes: Vec<u32> = Vec::new();
    let mut res_obs: Vec<i32> = Vec::new();
    for col in &msa {
        for &(n, _pos) in col {
            col_nodes.push(n as u32);
        }
        col_offsets.push(col_nodes.len() as u32);
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    res_nodes.push(n as u32);
                    res_obs.push(seq[pos] as i32);
                }
            }
        }
        res_offsets.push(res_nodes.len() as u32);
    }
    let n_columns = msa.len();
    // GTR × rate-mixture shares ONE π across rate classes ⇒ pass it per-class (bit-identical).
    let class_pi: Vec<Vec<f64>> = vec![pi.to_vec(); class_q.len()];
    let (log_l, per_class, _class_mass) = crate::holmes_rubin::holmes_rubin_mixture_estep(
        a, &class_q, &class_w, &class_pi, n_nodes, &parent_of, &branch_len, &col_offsets, &col_nodes,
        &res_offsets, &res_nodes, &res_obs, n_columns,
    );
    // Pool: N_ij summed, T̃_i RATE-weighted, r_x summed (`\eqref{eq:gtrmixpool}`).
    let mut ti = vec![0.0f64; a];
    let mut root_occ = vec![0.0f64; a];
    let mut nij = vec![0.0f64; a * a];
    for (c, pc) in per_class.iter().enumerate() {
        let sc = scale[c];
        for i in 0..a {
            ti[i] += sc * pc.ti[i];
            root_occ[i] += pc.root_occ[i];
            for jj in 0..a {
                nij[i * a + jj] += pc.nij[i * a + jj];
            }
        }
    }
    crate::holmes_rubin::HrResult { log_l, ti, root_occ, nij }
}

/// WASM/test entry: the engine-side Holmes-Rubin E-step from a serialized History + generator, as
/// `[Ti(A) ‖ rootOcc(A) ‖ Nij(A·A row-major)]` (length `A·(A+2)`).  Parity target: TS
/// `holmesRubinEStepAuto(h, buildGtrRateMatrix(...))`.  Empty on a malformed payload.
pub fn engine_holmes_rubin_estep_flat(d: &HistoryData, q: &[f64], pi: &[f64]) -> Vec<f64> {
    let h = History::from_data(d);
    let r = engine_holmes_rubin_estep(&h, q, pi);
    let mut out = Vec::with_capacity(pi.len() * (pi.len() + 2));
    out.extend_from_slice(&r.ti);
    out.extend_from_slice(&r.root_occ);
    out.extend_from_slice(&r.nij);
    out
}

/// The POOLED mixture Holmes-Rubin E-step as flat `[Ti(A) ‖ rootOcc(A) ‖ Nij(A·A row-major)]` — the
/// production entry TS `foldedStats` routes the mixture E-step to (so it is bit-identical to the engine's
/// own move-time E-step).  Mirrors [`engine_holmes_rubin_estep_flat`] for the mixture.
pub fn engine_holmes_rubin_estep_gtrmix_flat(d: &HistoryData, q: &[f64], pi: &[f64], alpha: f64, k: usize, p_inv: f64) -> Vec<f64> {
    let h = History::from_data(d);
    let mix = MixtureCfg { p_inv, gamma_alpha: alpha, gamma_k: k };
    let r = engine_holmes_rubin_estep_gtrmix(&h, q, pi, &mix);
    let mut out = Vec::with_capacity(pi.len() * (pi.len() + 2));
    out.extend_from_slice(&r.ti);
    out.extend_from_slice(&r.root_occ);
    out.extend_from_slice(&r.nij);
    out
}

/// IMMUTABLE +I/+Γ move config (weights, slide σ, prior params, term-presence flags).  `Copy` so it
/// rides in [`SubModel`] through every move without borrow-threading.  `has_invariable`/`has_gamma`
/// mirror the TS `terms[]` presence (a term contributes its op to the pool even at weight 0), so the
/// term-op selection order + tail fall-through match the runner.
#[derive(Clone, Copy)]
pub struct SubMoveCfg {
    pub has_invariable: bool,
    pub w_pinv: f64,
    pub p_inv_sigma: f64, // logit-RW σ (TS default 0.5)
    pub beta_a: f64,      // Beta(a,b) prior on p_inv (TS default 1,1 ⇒ uniform ⇒ logProb 0)
    pub beta_b: f64,
    pub has_gamma: bool,
    pub w_alpha: f64,
    pub alpha_sigma: f64,      // log-RW σ (TS default 0.3)
    pub alpha_prior_rate: f64, // Exp(rate) prior on α (TS default rate 1); lognormal prior is DEFERRED
}

/// The substitution model threaded through every move: mutable mixture STATE + immutable MOVE config.
/// `Copy` (all scalars/bools) so it passes by value; the moves read it for scoring, only `run_move`'s
/// param arms mutate the resident copy.  Default = `{ trivial, None }` ⇒ byte-identical to the pre-1b engine.
#[derive(Clone, Copy)]
pub struct SubModel {
    pub mix: MixtureCfg,
    pub moves: Option<SubMoveCfg>,
}
impl SubModel {
    pub fn none() -> Self {
        SubModel { mix: MixtureCfg::trivial(), moves: None }
    }
}

/// JSON wire form of the substitution-model config at the wasm boundary (the initial mixture STATE +
/// the +I/+Γ move config).  An empty JSON string ⇒ [`SubModel::none`] (the default, byte-identical).
#[derive(serde::Deserialize)]
pub struct SubModelWire {
    pub p_inv: f64,
    pub gamma_alpha: f64,
    pub gamma_k: usize,
    pub has_invariable: bool,
    pub w_pinv: f64,
    pub p_inv_sigma: f64,
    pub beta_a: f64,
    pub beta_b: f64,
    pub has_gamma: bool,
    pub w_alpha: f64,
    pub alpha_sigma: f64,
    pub alpha_prior_rate: f64,
}
impl SubModelWire {
    pub fn to_sub_model(&self) -> SubModel {
        SubModel {
            mix: MixtureCfg { p_inv: self.p_inv, gamma_alpha: self.gamma_alpha, gamma_k: self.gamma_k },
            moves: Some(SubMoveCfg {
                has_invariable: self.has_invariable,
                w_pinv: self.w_pinv,
                p_inv_sigma: self.p_inv_sigma,
                beta_a: self.beta_a,
                beta_b: self.beta_b,
                has_gamma: self.has_gamma,
                w_alpha: self.w_alpha,
                alpha_sigma: self.alpha_sigma,
                alpha_prior_rate: self.alpha_prior_rate,
            }),
        }
    }
}

/// Parse the wasm sub-model JSON (`""` ⇒ [`SubModel::none`]; malformed ⇒ also none).
pub fn parse_sub_model_json(s: &str) -> SubModel {
    if s.is_empty() {
        return SubModel::none();
    }
    match serde_json::from_str::<SubModelWire>(s) {
        Ok(w) => w.to_sub_model(),
        Err(_) => SubModel::none(),
    }
}

/// Log density of `Beta(a,b)` at `x∈(0,1)` — port of `ts/substmodels/invariable.ts logBetaDensity`
/// (boundary ⇒ −∞).  `Beta(1,1)` ⇒ 0 (uniform).
fn log_beta_density(x: f64, a: f64, b: f64) -> f64 {
    if !(x > 0.0) || !(x < 1.0) {
        return NEG_INF;
    }
    let log_b = crate::gamma::log_gamma(a) + crate::gamma::log_gamma(b) - crate::gamma::log_gamma(a + b);
    -log_b + (a - 1.0) * x.dln() + (b - 1.0) * (1.0 - x).dln()
}

/// Log density of the Γ-shape α under the Exp(rate) prior — port of `ts/substmodels/gamma.ts
/// logAlphaPrior` (`'exp'` kind): `ln(rate) − rate·α`; `α≤0` ⇒ −∞.  (The `lognormal` prior is DEFERRED.)
fn log_alpha_prior_exp(alpha: f64, rate: f64) -> f64 {
    if !(alpha > 0.0) {
        return NEG_INF;
    }
    rate.dln() - rate * alpha
}

// ============================================================================
// GTR Holmes-Rubin block-Gibbs substitution sampler (P2 GTR — freq default + exch).
// ============================================================================

/// The GTR substitution model when the chain SAMPLES the generator (`gtrBlockGibbsPrior`): the
/// mutable exchangeabilities + frequencies (the resident `q`/`pi` are DERIVED from them via
/// `build_gtr_q`, rebuilt on an accepted freq/exch move) + the two block-Gibbs moves' config +
/// their K/S ADAPTATION state.  A GTR chain's `q`/`pi` are STATE-derived (not a fixed input);
/// every move's `logSub` uses the current GTR Q, and freq/exch resample it.  NOT `Copy` (Vec
/// fields); lives only in [`EngineState`] and is touched only by `run_move`'s freq/exch arms.
#[derive(Clone)]
pub struct GtrModel {
    pub exch: Vec<f64>, // upper-tri i<j lex, length A(A−1)/2
    pub freq: Vec<f64>, // length A (= the GTR Q's eqm)
    pub normalize: bool,
    // frequency block move (`freqBlockGibbs`, CLI default weight 1) + Dirichlet(a_pi) prior.
    pub w_freq: f64,
    pub freq_k: usize, // adaptive block size (init clamp(round(K0),2,A))
    pub freq_s: f64,   // adaptive concentration (init max(2,S0))
    pub a_pi: f64,
    // freq K-throughput hill-climb + S acceptance-target adaptation state.
    pub freq_n_adapt: usize,
    pub freq_last_tput: f64,
    pub freq_k_dir: i64,
    pub freq_win: (u32, u32), // (proposed, accepted) since last adapt
    // exchangeability block move (`exchBlockGibbs`, CLI default weight 0) + Gamma(a_rho,b_rho) prior.
    pub w_exch: f64,
    pub exch_k: usize, // adaptive block size (init clamp(round(K0),1,numPairs))
    pub a_rho: f64,
    pub b_rho: f64,
    pub exch_win: (u32, u32),
}

/// The GTR-frequency conditional pseudocount vector `Dirichlet(a_pi,…,a_pi)` (length A) — the term's
/// frequency prior (`gtrBlockGibbsPrior.logProb`'s Dirichlet part).
fn gtr_freq_prior_alpha(a: usize, a_pi: f64) -> Vec<f64> {
    vec![a_pi; a]
}

/// The FULL GTR term prior `Σ_index logGammaPdf(exch_i; a_ρ,b_ρ) + logDirichletDensity(freq; a_π)`,
/// summed in index order EXACTLY as TS `gtrBlockGibbsPrior.logProb`.  A GTR move's prior delta is the
/// difference of this over the proposed vs current (exch, freq), matching the runner's
/// `sumPrior(proposed) − sumPrior(current)` bit-for-bit — including the f64 association of adding the
/// (unchanged) other block to BOTH sums before subtracting.  This replaced the per-block Gamma delta
/// (`Σ_block(new−old)`), which is the same math in a different association (~2e-15 off — a Phase-1
/// summation-STRATEGY discrepancy).
fn gtr_full_prior(exch: &[f64], freq: &[f64], a_rho: f64, b_rho: f64, a_pi: f64) -> f64 {
    let mut lp = 0.0f64;
    for &x in exch {
        lp += crate::block_gibbs::log_gamma_pdf(x, a_rho, b_rho);
    }
    lp += crate::block_gibbs::log_dirichlet_density(freq, &gtr_freq_prior_alpha(freq.len(), a_pi));
    lp
}

/// JSON wire form of the GTR block-Gibbs config at the wasm boundary.  Empty string ⇒ `None`.
#[derive(serde::Deserialize)]
pub struct GtrModelWire {
    pub exch: Vec<f64>,
    pub freq: Vec<f64>,
    pub normalize: bool,
    pub w_freq: f64,
    pub freq_k: usize,
    pub freq_s: f64,
    pub a_pi: f64,
    pub w_exch: f64,
    pub exch_k: usize,
    pub a_rho: f64,
    pub b_rho: f64,
}
impl GtrModelWire {
    pub fn to_gtr_model(self) -> GtrModel {
        let a = self.freq.len();
        let num_pairs = a * (a.saturating_sub(1)) / 2;
        // TS FreqBlockOperator / ExchBlockOperator constructor clamps (freq K∈[2,A], S≥2; exch K∈[1,numPairs]).
        let freq_k = self.freq_k.clamp(2, a.max(2));
        let exch_k = self.exch_k.clamp(1, num_pairs.max(1));
        GtrModel {
            exch: self.exch,
            freq: self.freq,
            normalize: self.normalize,
            w_freq: self.w_freq,
            freq_k,
            freq_s: self.freq_s.max(2.0),
            a_pi: self.a_pi,
            freq_n_adapt: 0,
            freq_last_tput: -1.0,
            freq_k_dir: 1,
            freq_win: (0, 0),
            w_exch: self.w_exch,
            exch_k,
            a_rho: self.a_rho,
            b_rho: self.b_rho,
            exch_win: (0, 0),
        }
    }
}

/// Parse the wasm GTR JSON (`""` ⇒ `None`; malformed ⇒ also `None`).
pub fn parse_gtr_model_json(s: &str) -> Option<GtrModel> {
    if s.is_empty() {
        return None;
    }
    serde_json::from_str::<GtrModelWire>(s).ok().map(|w| w.to_gtr_model())
}

// ---------------------------------------------------------------------------
// Goldman-Yang (GY94) codon substitution factor (§18.1) — port of
// `ts/substmodels/goldman-yang.ts goldmanYangKaKsPrior`.
// ---------------------------------------------------------------------------

/// GY94 codon model state (`--sample-gy-omega`).  Owns ω (dN/dS) + κ (ts/tv) — the resident `q`/`pi`
/// are DERIVED from them + the FIXED `codon_freqs` via [`crate::codon::build_gy94_rate_matrix`], `q`
/// rebuilt on an accepted ω/κ slide (`pi` never changes — the codon freqs are not resampled, UNLIKE
/// GTR).  The sibling of [`GtrModel`] but simpler: a multiplicative scalar slide (arm 12/13 pattern),
/// no block-Gibbs / E-step, and σ is FIXED at `initialSigma` (`ScalarLogSlideOperator.adapt` guards
/// `if(!isBurnIn) return` ⇒ never fires for the engine's `burnIn=0`, so no adaptation state).  Mutually
/// exclusive with `gtr` (both own the substitution generator).  NOT `Copy` (Vec field).
#[derive(Clone)]
pub struct Gy94Model {
    pub omega: f64,            // current ω (mutated by omegaSlide on accept)
    pub kappa: f64,            // current κ (mutated by kappaSlide on accept, if sample_kappa)
    pub codon_freqs: Vec<f64>, // length 61, STANDARD_CODON_ORDER order (FIXED — the codon eqm)
    pub normalize: bool,
    pub w_omega: f64,          // omegaSlide selection weight
    pub w_kappa: f64,          // kappaSlide selection weight (only pooled when sample_kappa)
    pub sample_kappa: bool,
    pub sigma: f64,            // log-space RW step σ (fixed — burn-in-only adapt never fires)
    pub omega_shape: f64,      // ω ~ Gamma(shape, rate) prior
    pub omega_rate: f64,
    pub kappa_shape: f64,      // κ ~ Gamma(shape, rate) prior
    pub kappa_rate: f64,
}

/// GY94 prior arguments `(ω, κ, ω_shape, ω_rate, κ_shape, κ_rate, sample_kappa)` for [`engine_prior`];
/// `None` ⇒ no GY94 term (contributes +0).  A GY94 arm passes the PROPOSED ω/κ for `newPrior` and the
/// resident ones for `curPrior`.  All scalars (no borrow), so it is `Copy`.
type Gy94PriorArgs = Option<(f64, f64, f64, f64, f64, f64, bool)>;

/// The FULL GY94 term prior `logGammaPdf(ω; ω_shape,ω_rate) [+ logGammaPdf(κ; κ_shape,κ_rate) when
/// sample_kappa]`, summed in ω-then-κ order EXACTLY as TS `goldmanYangKaKsPrior.logProb`.  Reuses
/// [`crate::block_gibbs::log_gamma_pdf`], which is byte-identical to the TS `logGammaDensity` (same
/// Lanczos `logGamma`, same `sh·ln(rt) − logΓ(sh) + (sh−1)·ln(x) − rt·x` form).
fn gy94_full_prior(omega: f64, kappa: f64, o_sh: f64, o_rt: f64, k_sh: f64, k_rt: f64, sample_kappa: bool) -> f64 {
    let mut lp = crate::block_gibbs::log_gamma_pdf(omega, o_sh, o_rt);
    if sample_kappa {
        lp += crate::block_gibbs::log_gamma_pdf(kappa, k_sh, k_rt);
    }
    lp
}

/// JSON wire form of the GY94 config at the wasm boundary.  Empty string ⇒ `None`.
#[derive(serde::Deserialize)]
pub struct Gy94ModelWire {
    pub omega: f64,
    pub kappa: f64,
    pub codon_freqs: Vec<f64>,
    pub normalize: bool,
    pub w_omega: f64,
    pub w_kappa: f64,
    pub sample_kappa: bool,
    pub sigma: f64,
    pub omega_shape: f64,
    pub omega_rate: f64,
    pub kappa_shape: f64,
    pub kappa_rate: f64,
}
impl Gy94ModelWire {
    pub fn to_gy94_model(self) -> Gy94Model {
        Gy94Model {
            omega: self.omega,
            kappa: self.kappa,
            codon_freqs: self.codon_freqs,
            normalize: self.normalize,
            w_omega: self.w_omega,
            w_kappa: self.w_kappa,
            sample_kappa: self.sample_kappa,
            sigma: self.sigma,
            omega_shape: self.omega_shape,
            omega_rate: self.omega_rate,
            kappa_shape: self.kappa_shape,
            kappa_rate: self.kappa_rate,
        }
    }
}

/// Parse the wasm GY94 JSON (`""` ⇒ `None`; malformed ⇒ also `None`).
pub fn parse_gy94_model_json(s: &str) -> Option<Gy94Model> {
    if s.is_empty() {
        return None;
    }
    serde_json::from_str::<Gy94ModelWire>(s).ok().map(|w| w.to_gy94_model())
}

/// RASER-global-ν covarion/SSRV substitution sampler state (`--sample-raser`).  Owns ν (switching rate)
/// + optionally α (the +Γ shape of the m rate classes) — the resident `q` is the DENSE m·A COMPOUND
/// generator DERIVED from the FIXED base A×A `base_q`/`base_pi` + the current ν/α via
/// [`crate::raser::build_raser_compound_q`] (rebuilt on an accepted ν/α slide; the compound STATIONARY
/// `π(k,x)=w_k·base_pi(x)` is ν- AND α-independent ⇒ `pi` never changes).  Sibling of [`Gy94Model`]: a
/// multiplicative scalar slide (arm 16/17 pattern), σ FIXED (`LogSlideOperator.adapt` guards
/// `if(!isBurnIn) return` ⇒ never fires for the engine's `burnIn=0`).  Because the compound is a bigger
/// (m·A) alphabet the LIKELIHOOD peel uses the m·A leaf-broadcast ObsTable (set in [`EngineState::new`]);
/// RASER × align/topology (whose PROPOSAL scores at the A-alphabet base — see
/// [[align-proposal-base-vs-current-sub]]) needs a dual obs-table and is DEFERRED-BY-NAME.  Mutually
/// exclusive with `gtr`/`gy94` (all own the substitution generator).  NOT `Copy` (Vec fields).
#[derive(Clone)]
pub struct RaserModel {
    pub base_q: Vec<f64>,   // A×A base generator (row-major, FIXED)
    pub base_pi: Vec<f64>,  // A base eqm (FIXED)
    pub m: usize,           // # Γ rate classes (FIXED)
    pub nu: f64,            // current ν switching rate (mutated by nuSlide on accept)
    pub alpha: f64,         // current Γ shape α (mutated by alphaSlide on accept, if sample_alpha)
    pub sample_alpha: bool,
    pub sigma: f64,         // log-space RW step σ (fixed — burn-in-only adapt never fires at burnIn=0)
    pub w_nu: f64,          // nuSlide selection weight
    pub w_alpha: f64,       // alphaSlide selection weight (only pooled when sample_alpha)
    pub nu_shape: f64,      // ν ~ Gamma(shape, rate) prior (raserPrior default {1,1})
    pub nu_rate: f64,
    pub alpha_shape: f64,   // α ~ Gamma(shape, rate) prior (raserPrior default {2,1})
    pub alpha_rate: f64,
}

impl RaserModel {
    /// The dense m·A compound generator + stationary at the CURRENT (ν, α), via the shared
    /// [`crate::raser::build_raser_compound_q`] (uniform switch weights 1/m).
    fn compound(&self) -> (Vec<f64>, Vec<f64>) {
        let rates = crate::gamma::yang_gamma_rates(self.m, self.alpha);
        let sw = vec![1.0 / self.m as f64; self.m];
        crate::raser::build_raser_compound_q(&self.base_q, &self.base_pi, &rates, self.nu, &sw)
    }
}

/// The FULL RASER term prior `logGammaPdf(ν; ν_shape,ν_rate) [+ logGammaPdf(α; α_shape,α_rate) when
/// sample_alpha]`, in ν-then-α order EXACTLY as TS `raserPrior.logProb`.  Reuses
/// [`crate::block_gibbs::log_gamma_pdf`] (byte-identical to the TS `logGammaDensity`).
fn raser_scalar_prior(nu: f64, alpha: f64, nu_sh: f64, nu_rt: f64, a_sh: f64, a_rt: f64, sample_alpha: bool) -> f64 {
    let mut lp = crate::block_gibbs::log_gamma_pdf(nu, nu_sh, nu_rt);
    if sample_alpha {
        lp += crate::block_gibbs::log_gamma_pdf(alpha, a_sh, a_rt);
    }
    lp
}

/// JSON wire form of the RASER config at the wasm boundary.  Empty string ⇒ `None`.
#[derive(serde::Deserialize)]
pub struct RaserModelWire {
    pub base_q: Vec<f64>,
    pub base_pi: Vec<f64>,
    pub m: usize,
    pub nu: f64,
    pub alpha: f64,
    pub sample_alpha: bool,
    pub sigma: f64,
    pub w_nu: f64,
    pub w_alpha: f64,
    pub nu_shape: f64,
    pub nu_rate: f64,
    pub alpha_shape: f64,
    pub alpha_rate: f64,
}
impl RaserModelWire {
    pub fn to_raser_model(self) -> RaserModel {
        RaserModel {
            base_q: self.base_q, base_pi: self.base_pi, m: self.m, nu: self.nu, alpha: self.alpha,
            sample_alpha: self.sample_alpha, sigma: self.sigma, w_nu: self.w_nu, w_alpha: self.w_alpha,
            nu_shape: self.nu_shape, nu_rate: self.nu_rate, alpha_shape: self.alpha_shape, alpha_rate: self.alpha_rate,
        }
    }
}

/// Parse the wasm RASER JSON (`""` ⇒ `None`; malformed ⇒ also `None`).
pub fn parse_raser_model_json(s: &str) -> Option<RaserModel> {
    if s.is_empty() {
        return None;
    }
    serde_json::from_str::<RaserModelWire>(s).ok().map(|w| w.to_raser_model())
}

/// MutSel (mutation-selection) codon substitution sampler state (`--sample-mutsel`).  Owns a
/// length-`dim` scaled-fitness vector (`dim`=20 AA [default] or 61 codon; one coordinate is the FIXED
/// reference held at its initial value, the rest are the `free_indices`) + optionally κ (ts/tv) — the
/// resident `q`/`pi` are DERIVED from them + the FIXED `nuc_freqs` via `crate::codon::build_mutsel_*`.
/// SAME 61-codon alphabet as GY94 (no compound alphabet ⇒ composes with align/topology, unlike RASER).
/// Two DIVERGENCES from [`Gy94Model`]: (a) the fitness is a VECTOR ⇒ fitnessSlide picks a random free
/// index (an rng draw) then an ADDITIVE Gaussian step (logHR=0); (b) `pi ∝ (∏φ)·e^{F}` CHANGES with F
/// ⇒ a fitnessSlide accept rebuilds BOTH `q` and `pi` (a κ-slide rebuilds only `q` — π is κ-independent).
/// Mutually exclusive with `gtr`/`gy94`/`raser`.  NOT `Copy` (Vec fields).
#[derive(Clone)]
pub struct MutSelModel {
    pub fitness: Vec<f64>,        // scaled fitness (len 20 aa / 61 codon; reference held fixed)
    pub free_indices: Vec<usize>, // the sampled coordinates (reference excluded)
    pub kappa: f64,               // current κ (mutated by kappaSlide on accept, if sample_kappa)
    pub nuc_freqs: Vec<f64>,      // length-4 ACGT mutation freqs (FIXED)
    pub codon_mode: bool,         // false ⇒ 20-AA fitness (build_mutsel_rate_matrix); true ⇒ 61-codon
    pub sample_kappa: bool,
    pub normalize: bool,
    pub sigma_fitness: f64,       // additive-RW step σ (fitnessSlide; fixed at burnIn=0)
    pub sigma_kappa: f64,         // multiplicative-RW step σ (kappaSlide; fixed at burnIn=0)
    pub w_fitness: f64,           // fitnessSlide selection weight
    pub w_kappa: f64,             // kappaSlide selection weight (only pooled when sample_kappa)
    pub fitness_prior_sd: f64,    // zero-mean Gaussian prior SD per free fitness
    pub kappa_shape: f64,         // κ ~ Gamma(shape, rate) prior
    pub kappa_rate: f64,
}

impl MutSelModel {
    /// The 61-codon MutSel generator + stationary at the given fitness/κ (mode-appropriate builder).
    fn build_q(&self, fitness: &[f64], kappa: f64) -> (Vec<f64>, Vec<f64>) {
        if self.codon_mode {
            crate::codon::build_mutsel_rate_matrix_codon(fitness, kappa, &self.nuc_freqs, self.normalize)
                .expect("engine: MutSel codon-level Q build")
        } else {
            crate::codon::build_mutsel_rate_matrix(fitness, kappa, &self.nuc_freqs, self.normalize)
                .expect("engine: MutSel AA-level Q build")
        }
    }
}

/// `log N(x | 0, sd²)` with the full normaliser — byte-identical to TS `mutsel.ts logNormalZeroMean`
/// (`−0.5·ln(2π·v) − x²/(2v)`, `v=sd²`; same libm ln on WASM via det-math).
fn mutsel_log_normal_zero_mean(x: f64, sd: f64) -> f64 {
    let v = sd * sd;
    -0.5 * (2.0 * std::f64::consts::PI * v).dln() - (x * x) / (2.0 * v)
}

/// The FULL MutSel term prior `Σ_{k free} logN(F_k;0,sd) [+ logGammaPdf(κ) when sample_kappa]`, in the
/// free-index-then-κ order of TS `mutSelPrior.logProb` (the free indices in their stored order).
fn mutsel_scalar_prior(fitness: &[f64], free_indices: &[usize], sd: f64, kappa: f64, k_sh: f64, k_rt: f64, sample_kappa: bool) -> f64 {
    let mut lp = 0.0f64;
    for &k in free_indices {
        lp += mutsel_log_normal_zero_mean(fitness[k], sd);
    }
    if sample_kappa {
        lp += crate::block_gibbs::log_gamma_pdf(kappa, k_sh, k_rt);
    }
    lp
}

/// JSON wire form of the MutSel config at the wasm boundary.  Empty string ⇒ `None`.
#[derive(serde::Deserialize)]
pub struct MutSelModelWire {
    pub fitness: Vec<f64>,
    pub free_indices: Vec<usize>,
    pub kappa: f64,
    pub nuc_freqs: Vec<f64>,
    pub codon_mode: bool,
    pub sample_kappa: bool,
    pub normalize: bool,
    pub sigma_fitness: f64,
    pub sigma_kappa: f64,
    pub w_fitness: f64,
    pub w_kappa: f64,
    pub fitness_prior_sd: f64,
    pub kappa_shape: f64,
    pub kappa_rate: f64,
}
impl MutSelModelWire {
    pub fn to_mutsel_model(self) -> MutSelModel {
        MutSelModel {
            fitness: self.fitness, free_indices: self.free_indices, kappa: self.kappa, nuc_freqs: self.nuc_freqs,
            codon_mode: self.codon_mode, sample_kappa: self.sample_kappa, normalize: self.normalize,
            sigma_fitness: self.sigma_fitness, sigma_kappa: self.sigma_kappa, w_fitness: self.w_fitness, w_kappa: self.w_kappa,
            fitness_prior_sd: self.fitness_prior_sd, kappa_shape: self.kappa_shape, kappa_rate: self.kappa_rate,
        }
    }
}

/// Parse the wasm MutSel JSON (`""` ⇒ `None`; malformed ⇒ also `None`).
pub fn parse_mutsel_model_json(s: &str) -> Option<MutSelModel> {
    if s.is_empty() {
        return None;
    }
    serde_json::from_str::<MutSelModelWire>(s).ok().map(|w| w.to_mutsel_model())
}

/// codon-site-ω (FUBAR) resident state (`--sample-site-omega`).  The FIRST per-COLUMN-latent substitution
/// override: owns a coord-key→ω-grid-cell map (`z_map`, resampled by reassignGibbs) + the grid mixture
/// weights (`weights`, resampled by weightGibbs); the substitution factor is `Σ_col ColumnLogProb(col |
/// Q^(z_col))` over the FIXED GY94 ω-grid (`grid_omegas` × κ × `codon_freqs`).  FIXED-alignment (the z is
/// column-keyed) — mutually exclusive with align/topology (guarded in `new`).  NOT `Copy` (Vec/map fields).
#[derive(Clone)]
pub struct SiteOmegaResident {
    pub grid_omegas: Vec<f64>,     // the fixed ω-grid (defaultOmegaGrid or explicit)
    pub kappa: f64,
    pub codon_freqs: Vec<f64>,     // length 61 (need not be normalised)
    pub normalize: bool,
    pub z_map: FxHashMap<String, usize>, // coord-key → grid cell (mutated by reassignGibbs); absent ⇒ 0
    pub weights: Vec<f64>,         // length G mixture weights (mutated by weightGibbs)
    pub delta: f64,                // Dirichlet prior concentration
    pub leaf_names: Option<FxHashMap<Node, String>>, // for the name-primary coord-key canonicalization
    pub w_reassign: f64,           // reassignGibbs selection weight
    pub w_weight: f64,             // weightGibbs selection weight
    pub subsample: f64,            // reassign per-sweep column subsample (>=1 ⇒ all, no filter rng)
}

impl SiteOmegaResident {
    /// The per-column ω-mixture log-sub reading the resident z-map (the SubFactor::SiteOmega dispatch).
    /// Threads the RESIDENT obs-table into the per-cell Felsenstein leaf CLVs (IUPAC/ambiguity expansion),
    /// exactly as the GY94/RASER/MutSel arms do — for a plain 61-codon input this is the default per-state
    /// broadcast (byte-identical to `ObsTable::default()`), but codon IUPAC ambiguity must use the CSR.
    fn log_sub(&self, h: &History, obs_table: &ObsTable) -> f64 {
        site_omega_log_sub_h(h, &self.grid_omegas, self.kappa, &self.codon_freqs, self.normalize, self.leaf_names.as_ref(), Some(&self.z_map), None, obs_table)
    }
    fn g(&self) -> usize {
        self.grid_omegas.len()
    }
}

/// JSON wire form of the codon-site-ω config at the wasm boundary.  Empty string ⇒ `None`.
#[derive(serde::Deserialize)]
pub struct SiteOmegaWire {
    pub grid_omegas: Vec<f64>,
    pub kappa: f64,
    pub codon_freqs: Vec<f64>,
    pub normalize: bool,
    #[serde(default)]
    pub z_map: Vec<(String, usize)>,       // seed (usually empty ⇒ all cell 0)
    pub weights: Vec<f64>,                 // length G (usually uniform 1/G)
    pub delta: f64,
    #[serde(default)]
    pub leaf_names: Vec<(Node, String)>,   // node→name (empty ⇒ id-order canonicalization)
    pub w_reassign: f64,
    pub w_weight: f64,
    pub subsample: f64,
}
impl SiteOmegaWire {
    pub fn to_resident(self) -> SiteOmegaResident {
        SiteOmegaResident {
            grid_omegas: self.grid_omegas, kappa: self.kappa, codon_freqs: self.codon_freqs, normalize: self.normalize,
            z_map: self.z_map.into_iter().collect(),
            weights: self.weights, delta: self.delta,
            leaf_names: if self.leaf_names.is_empty() { None } else { Some(self.leaf_names.into_iter().collect()) },
            w_reassign: self.w_reassign, w_weight: self.w_weight, subsample: self.subsample,
        }
    }
}

/// Parse the wasm codon-site-ω JSON (`""` ⇒ `None`; malformed ⇒ also `None`).
pub fn parse_site_omega_json(s: &str) -> Option<SiteOmegaResident> {
    if s.is_empty() {
        return None;
    }
    serde_json::from_str::<SiteOmegaWire>(s).ok().map(|w| w.to_resident())
}

/// branch-ω (PAML two-ratio branch model) resident state (`--branch-omega`).  The per-BRANCH
/// generator-dispatch override (distinct from codon-site-ω's per-COLUMN latent): each branch is assigned
/// to an ω-class — `fg_set` members ⇒ class 1 (foreground), all others ⇒ class 0 (background) — and that
/// class's GY94 `Q(ω_c,κ,π)` supplies the branch's `exp(Q·t)` in the ORDINARY Felsenstein peel
/// (`branch_masked_felsenstein_params`).  FIXED-topology (the `fg_set` is a run constant, resolved TS-side
/// against the SAME canonical root); the per-class ω's slide (C `ClassOmegaSlide` ops).  NOT `Copy`.
#[derive(Clone)]
pub struct BranchOmegaResident {
    pub grid_omegas: Vec<f64>,          // the C per-class ω's (=branchSub.classParams; MUTATED by the slides)
    pub kappa: f64,
    pub codon_freqs: Vec<f64>,          // length 61 (need not be normalised)
    pub normalize: bool,
    pub fg_set: FxHashSet<BranchKey>,   // foreground branches (class 1); every other branch is class 0
    pub omega_shape: f64,               // per-class ω ~ Gamma(shape, rate) prior
    pub omega_rate: f64,
    pub sigma: Vec<f64>,                // per-class RW σ (adapted in burn-in; classOf is {0,1} but all C slide)
    pub w_omega: f64,                   // per-class slide selection weight (same for every class, like TS)
}

impl BranchOmegaResident {
    /// classOf(b) = fg ? 1 : 0 — ALWAYS {0,1} (matches TS `fgSet.has(b) ? 1 : 0`), even when C>2 (classes
    /// ≥2 exist in `grid_omegas` + get slide ops + enter the prior, but are never assigned to a branch).
    fn class_of(&self, bk: BranchKey) -> usize {
        if self.fg_set.contains(&bk) { 1 } else { 0 }
    }
    /// The per-branch masked ω-model log-sub (the SubFactor::BranchOmega dispatch), threading the resident
    /// obs-table (IUPAC/ambiguity CSR) into the per-class Felsenstein leaf CLVs.
    fn log_sub(&self, h: &History, obs_table: &ObsTable) -> f64 {
        branch_omega_log_sub_h(h, &self.grid_omegas, self.kappa, &self.codon_freqs, self.normalize, &self.fg_set, obs_table)
    }
    fn c(&self) -> usize {
        self.grid_omegas.len()
    }
}

/// JSON wire form of the branch-ω config at the wasm boundary.  Empty string ⇒ `None`.  `fg_set` is a list
/// of `[lo, hi]` canonical node pairs (the foreground BranchKeys, resolved TS-side against the canonical
/// root — a fixed-topology run constant; topology-move re-keying is the named later increment).
#[derive(serde::Deserialize)]
pub struct BranchOmegaWire {
    pub grid_omegas: Vec<f64>,
    pub kappa: f64,
    pub codon_freqs: Vec<f64>,
    pub normalize: bool,
    #[serde(default)]
    pub fg_set: Vec<(Node, Node)>,
    pub omega_shape: f64,
    pub omega_rate: f64,
    pub sigma: Vec<f64>,
    pub w_omega: f64,
}
impl BranchOmegaWire {
    pub fn to_resident(self) -> BranchOmegaResident {
        BranchOmegaResident {
            grid_omegas: self.grid_omegas, kappa: self.kappa, codon_freqs: self.codon_freqs, normalize: self.normalize,
            fg_set: self.fg_set.into_iter().map(|(lo, hi)| make_branch_key(lo, hi)).collect(),
            omega_shape: self.omega_shape, omega_rate: self.omega_rate, sigma: self.sigma, w_omega: self.w_omega,
        }
    }
}

/// Parse the wasm branch-ω JSON (`""` ⇒ `None`; malformed ⇒ also `None`).
pub fn parse_branch_omega_json(s: &str) -> Option<BranchOmegaResident> {
    if s.is_empty() {
        return None;
    }
    serde_json::from_str::<BranchOmegaWire>(s).ok().map(|w| w.to_resident())
}

/// branch-site-ω (Yang-Nielsen model A) resident (`--branch-site-omega`).  The FIRST two-plugin composition:
/// a per-COLUMN 4-class mixture (codon-site-ω pattern) whose per-class factor is a per-BRANCH masked
/// Felsenstein peel (branch-ω pattern) over THREE GY94 generators `Q(ω0)/Q(1)/Q(ω2)`.  The 4 site-classes
/// (0/1/2a/2b) assign each branch a generator jointly by class AND foreground status (`SITE_CLASS_GRIDQ`).
/// z-map is coord-key→class(0..3); weights length 4; ω0/ω2 sampled (ω1≡1 fixed).  FIXED alignment + topology.
#[derive(Clone)]
pub struct BranchSiteOmegaResident {
    pub kappa: f64,
    pub codon_freqs: Vec<f64>,
    pub normalize: bool,
    pub fg_set: FxHashSet<BranchKey>,   // foreground branches (carry ω2 in classes 2a/2b)
    pub omega0: f64,                    // ω0 (mutated by omega0Slide)
    pub omega2: f64,                    // ω2 ≥ 1 (mutated by omega2Slide)
    pub z_map: FxHashMap<String, usize>, // coord-key → site-class 0..3 (mutated by reassignGibbs); absent ⇒ 0
    pub weights: Vec<f64>,              // length 4 site-class weights (mutated by weightGibbs)
    pub delta: f64,                     // Dirichlet prior concentration
    pub omega0_shape: f64,              // ω0 ~ Gamma(shape, rate)
    pub omega0_rate: f64,
    pub omega2_shape: f64,              // ω2 ~ Gamma(shape, rate) (+ the ω2≥1 reject in the prior)
    pub omega2_rate: f64,
    pub leaf_names: Option<FxHashMap<Node, String>>,
    pub sigma0: f64,                    // omega0Slide RW σ
    pub sigma2: f64,                    // omega2Slide RW σ
    pub w_reassign: f64,
    pub w_weight: f64,
    pub w_omega0: f64,
    pub w_omega2: f64,
    pub subsample: f64,
}

/// The per-branch gridQ index (into `[Q(ω0)=0, Q(1)=1, Q(ω2)=2]`) for site-class `k` (0/1/2a/2b) on a branch
/// with foreground status `fg` — the Zhang-Nielsen-Yang 2005 Table 1, one explicit table (the error-prone
/// cell is class-2b BACKGROUND = Q(1)=1, NOT Q(ω0)).  Port of `SITE_CLASS_OF`.
fn site_class_gridq(site_class: usize, fg: bool) -> usize {
    match site_class {
        0 => 0,                              // ω0 everywhere
        1 => 1,                              // ω1≡1 everywhere
        2 => if fg { 2 } else { 0 },         // 2a: fg Q(ω2), bg Q(ω0)
        _ => if fg { 2 } else { 1 },         // 2b: fg Q(ω2), bg Q(1)   (bg is Q(1), NOT Q(ω0))
    }
}

impl BranchSiteOmegaResident {
    fn log_sub(&self, h: &History, obs_table: &ObsTable) -> f64 {
        branch_site_omega_log_sub_h(h, self.kappa, &self.codon_freqs, self.normalize, &self.fg_set, self.omega0, self.omega2, self.leaf_names.as_ref(), Some(&self.z_map), None, obs_table)
    }
}

/// JSON wire form of the branch-site-ω config.  Empty ⇒ `None`.  `fg_set` = `[lo,hi]` pairs (fixed-topology
/// run constant, resolved TS-side against the canonical root).
#[derive(serde::Deserialize)]
pub struct BranchSiteOmegaWire {
    pub kappa: f64,
    pub codon_freqs: Vec<f64>,
    pub normalize: bool,
    #[serde(default)]
    pub fg_set: Vec<(Node, Node)>,
    pub omega0: f64,
    pub omega2: f64,
    #[serde(default)]
    pub z_map: Vec<(String, usize)>,
    pub weights: Vec<f64>,
    pub delta: f64,
    pub omega0_shape: f64,
    pub omega0_rate: f64,
    pub omega2_shape: f64,
    pub omega2_rate: f64,
    #[serde(default)]
    pub leaf_names: Vec<(Node, String)>,
    pub sigma0: f64,
    pub sigma2: f64,
    pub w_reassign: f64,
    pub w_weight: f64,
    pub w_omega0: f64,
    pub w_omega2: f64,
    pub subsample: f64,
}
impl BranchSiteOmegaWire {
    pub fn to_resident(self) -> BranchSiteOmegaResident {
        BranchSiteOmegaResident {
            kappa: self.kappa, codon_freqs: self.codon_freqs, normalize: self.normalize,
            fg_set: self.fg_set.into_iter().map(|(lo, hi)| make_branch_key(lo, hi)).collect(),
            omega0: self.omega0, omega2: self.omega2,
            z_map: self.z_map.into_iter().collect(), weights: self.weights, delta: self.delta,
            omega0_shape: self.omega0_shape, omega0_rate: self.omega0_rate, omega2_shape: self.omega2_shape, omega2_rate: self.omega2_rate,
            leaf_names: if self.leaf_names.is_empty() { None } else { Some(self.leaf_names.into_iter().collect()) },
            sigma0: self.sigma0, sigma2: self.sigma2,
            w_reassign: self.w_reassign, w_weight: self.w_weight, w_omega0: self.w_omega0, w_omega2: self.w_omega2, subsample: self.subsample,
        }
    }
}

/// Parse the wasm branch-site-ω JSON (`""` ⇒ `None`; malformed ⇒ also `None`).
pub fn parse_branch_site_omega_json(s: &str) -> Option<BranchSiteOmegaResident> {
    if s.is_empty() {
        return None;
    }
    serde_json::from_str::<BranchSiteOmegaWire>(s).ok().map(|w| w.to_resident())
}

/// MutSel-sites (fixed-K MutSel-CAT) resident state (`--sample-mutsel-sites`).  The mutation-selection
/// analogue of codon-site-ω: a per-COLUMN K-class mixture, but the mixing axis is a full amino-acid
/// SAMPLED fitness PROFILE (not a fixed ω-grid cell), so each class carries its OWN 20-AA scaled-fitness
/// vector and the K MutSel generators `Q(F^{(k)})` are rebuilt whenever a profile changes.  The substitution
/// factor is `Σ_col ColumnLogProb(col | Q(F^{(z_col)}))` over the resident z-map (the TS `mutSelSitesPrior`
/// subOverride).  Three moves: reassignGibbs (per-column class), weightGibbs (conjugate Dirichlet), and the
/// per-class ADDITIVE fitness slide.  FIXED-alignment (z column-keyed) ⇒ align/topology guarded off in `new`.
/// Mutually exclusive with the other substitution owners.  NOT `Copy` (Vec/map fields).
#[derive(Clone)]
pub struct MutSelSitesResident {
    pub profiles: Vec<Vec<f64>>,         // K × 20 AA scaled-fitness profiles (reference AA held at 0)
    pub free_indices: Vec<usize>,        // the sampled AA coords within each profile (shared across K)
    pub kappa: f64,                      // FIXED ts/tv ratio (MutSel-sites does not sample κ)
    pub nuc_freqs: Vec<f64>,             // length-4 ACGT mutation freqs (FIXED)
    pub normalize: bool,
    pub z_map: FxHashMap<String, usize>, // coord-key → class 0..K-1 (mutated by reassignGibbs); absent ⇒ 0
    pub weights: Vec<f64>,               // length-K mixture weights (mutated by weightGibbs)
    pub delta: f64,                      // symmetric Dirichlet concentration on the weights
    pub fitness_prior_sd: f64,           // zero-mean Gaussian prior SD per free fitness
    pub leaf_names: Option<FxHashMap<Node, String>>, // name-primary coord-key canonicalization
    pub sigma_fitness: f64,              // additive-RW step σ (fitnessSlide; FIXED at burnIn=0 — adapt is burn-in-only)
    pub w_reassign: f64,
    pub w_weight: f64,
    pub w_fitness: f64,
}

impl MutSelSitesResident {
    /// The per-column MutSel-profile mixture log-sub reading the resident z-map (the SubFactor::MutSelSites
    /// dispatch).  Threads the RESIDENT obs-table into the per-class Felsenstein leaf CLVs (codon IUPAC).
    fn log_sub(&self, h: &History, obs_table: &ObsTable) -> f64 {
        mutsel_sites_log_sub_h(h, &self.profiles, self.kappa, &self.nuc_freqs, self.normalize, self.leaf_names.as_ref(), Some(&self.z_map), None, obs_table)
    }
    fn k(&self) -> usize {
        self.profiles.len()
    }
}

/// JSON wire form of the MutSel-sites config at the wasm boundary.  Empty string ⇒ `None`.  `profiles` is a
/// nested `K × 20` array (`profile k = profiles[k]`); the reference AA is held at 0 by the TS caller.
#[derive(serde::Deserialize)]
pub struct MutSelSitesWire {
    pub profiles: Vec<Vec<f64>>,
    pub free_indices: Vec<usize>,
    pub kappa: f64,
    pub nuc_freqs: Vec<f64>,
    pub normalize: bool,
    #[serde(default)]
    pub z_map: Vec<(String, usize)>,
    pub weights: Vec<f64>,
    pub delta: f64,
    pub fitness_prior_sd: f64,
    #[serde(default)]
    pub leaf_names: Vec<(Node, String)>,
    pub sigma_fitness: f64,
    pub w_reassign: f64,
    pub w_weight: f64,
    pub w_fitness: f64,
}
impl MutSelSitesWire {
    pub fn to_resident(self) -> MutSelSitesResident {
        MutSelSitesResident {
            profiles: self.profiles, free_indices: self.free_indices, kappa: self.kappa, nuc_freqs: self.nuc_freqs, normalize: self.normalize,
            z_map: self.z_map.into_iter().collect(), weights: self.weights, delta: self.delta, fitness_prior_sd: self.fitness_prior_sd,
            leaf_names: if self.leaf_names.is_empty() { None } else { Some(self.leaf_names.into_iter().collect()) },
            sigma_fitness: self.sigma_fitness, w_reassign: self.w_reassign, w_weight: self.w_weight, w_fitness: self.w_fitness,
        }
    }
}

/// Parse the wasm MutSel-sites JSON (`""` ⇒ `None`; malformed ⇒ also `None`).
pub fn parse_mutsel_sites_json(s: &str) -> Option<MutSelSitesResident> {
    if s.is_empty() {
        return None;
    }
    serde_json::from_str::<MutSelSitesWire>(s).ok().map(|w| w.to_resident())
}

/// CAT (PhyloBayes-style Dirichlet-process site-profile mixture) resident state (`--sample-cat`).  A
/// per-COLUMN class assignment under a GROWABLE-K Dirichlet process (unlike the FIXED-K codon-site-ω /
/// MutSel-sites): a class is a single-column substitution PROFILE (an A-vector equilibrium π^(c)), its
/// generator the F81/Poisson `Q_ij=π_j` (CAT-Poisson) or the shared-exchangeability `Q_ij=ρ_ij·π_j`
/// (CAT-GTR).  The substitution factor is `Σ_col ColumnLogProb(col | Q^(class(col)))`; the prior is the
/// Ewens CRP over class occupancies + a symmetric Dirichlet(a_π) on each occupied profile + a Gamma(α)
/// on the concentration [+ a Dirichlet(a_ρ) on the shared ρ under CAT-GTR].  Moves (added per slice):
/// reassignGibbs (Neal Alg-8 growable), alphaZSlice (slice sampler), profileSlide + rhoSlide
/// (Dirichlet-RW).  FIXED-alignment (z column-keyed) ⇒ align/topology guarded off.  NOT `Copy`.
#[derive(Clone)]
pub struct CatResident {
    pub z_map: FxHashMap<String, usize>, // coord-key → class-id 0..K-1 (absent ⇒ 0); growable across reassign
    pub profiles: Vec<Vec<f64>>,         // K × A profiles (class c = profiles[c]); K grows/shrinks with the DP
    pub alpha_z: f64,                    // DP concentration (mutated by the α slice)
    pub rho: Option<Vec<f64>>,           // CAT-GTR shared exchangeabilities (None ⇒ F81/Poisson; bit-identical)
    pub base_eqm: Vec<f64>,              // base equilibrium (absent-class guard + the alphabet size A)
    pub a_pi: f64,                       // symmetric Dirichlet base-measure concentration on each profile
    pub alpha_shape: f64,                // α ~ Gamma(shape, rate) prior
    pub alpha_rate: f64,
    pub a_rho: f64,                      // CAT-GTR: symmetric Dirichlet concentration on the shared ρ simplex
    pub normalize: bool,
    pub leaf_names: Option<FxHashMap<Node, String>>,
    pub aux_classes: usize,              // Neal Alg-8 auxiliary count m
    pub subsample: f64,                  // reassign per-sweep column subsample (>=1 ⇒ all, no filter rng)
    pub profile_kappa: f64,              // profileSlide Dirichlet-RW proposal concentration
    pub rho_kappa: f64,                  // rhoSlide Dirichlet-RW proposal concentration
    pub slice_width: f64,                // α slice-sampler stepping-out width
    pub w_reassign: f64,
    pub w_alpha: f64,
    pub w_profile: f64,
    pub w_rho: f64,
}

impl CatResident {
    /// The per-column CAT profile-mixture log-sub reading the resident z-map (the SubFactor::Cat dispatch).
    fn log_sub(&self, h: &History, obs_table: &ObsTable) -> f64 {
        cat_log_sub_h(h, &self.profiles, &self.base_eqm, self.rho.as_deref(), self.normalize, self.leaf_names.as_ref(), Some(&self.z_map), None, obs_table)
    }
}

/// JSON wire form of the CAT config at the wasm boundary.  Empty string ⇒ `None`.  `profiles` is a nested
/// `K × A` array; `rho` empty ⇒ CAT-Poisson.
#[derive(serde::Deserialize)]
pub struct CatWire {
    #[serde(default)]
    pub z_map: Vec<(String, usize)>,
    pub profiles: Vec<Vec<f64>>,
    pub alpha_z: f64,
    #[serde(default)]
    pub rho: Vec<f64>,
    pub base_eqm: Vec<f64>,
    pub a_pi: f64,
    pub alpha_shape: f64,
    pub alpha_rate: f64,
    pub a_rho: f64,
    pub normalize: bool,
    #[serde(default)]
    pub leaf_names: Vec<(Node, String)>,
    pub aux_classes: usize,
    pub subsample: f64,
    pub profile_kappa: f64,
    pub rho_kappa: f64,
    pub slice_width: f64,
    pub w_reassign: f64,
    pub w_alpha: f64,
    pub w_profile: f64,
    pub w_rho: f64,
}
impl CatWire {
    pub fn to_resident(self) -> CatResident {
        CatResident {
            z_map: self.z_map.into_iter().collect(), profiles: self.profiles, alpha_z: self.alpha_z,
            rho: if self.rho.is_empty() { None } else { Some(self.rho) },
            base_eqm: self.base_eqm, a_pi: self.a_pi, alpha_shape: self.alpha_shape, alpha_rate: self.alpha_rate,
            a_rho: self.a_rho, normalize: self.normalize,
            leaf_names: if self.leaf_names.is_empty() { None } else { Some(self.leaf_names.into_iter().collect()) },
            aux_classes: self.aux_classes, subsample: self.subsample, profile_kappa: self.profile_kappa,
            rho_kappa: self.rho_kappa, slice_width: self.slice_width,
            w_reassign: self.w_reassign, w_alpha: self.w_alpha, w_profile: self.w_profile, w_rho: self.w_rho,
        }
    }
}

/// Parse the wasm CAT JSON (`""` ⇒ `None`; malformed ⇒ also `None`).
pub fn parse_cat_json(s: &str) -> Option<CatResident> {
    if s.is_empty() {
        return None;
    }
    serde_json::from_str::<CatWire>(s).ok().map(|w| w.to_resident())
}

/// Partitions (F2.6 within-locus category partitions) resident state (`--partition`).  The GIVEN-label
/// per-column substitution selector: each build_msa column j carries a FIXED category `labels[j]` (0..K-1,
/// from `--partition codon`/ranges), and category k evolves at relative rate `r_k = q_k/p_k` (q = the
/// sampled rate-mass simplex, p_k = the fixed category column-proportion) implemented by SCALING the branch
/// lengths by r_k (reusing the base generator's eigendecomp — exp(Q·r_k·b)).  `linked-rate` (default) shares
/// the base Q; `unlinked-gtr` gives each category its OWN GTR `Q_k=build_gtr_q(exch_k,freq_k)` ON TOP of r_k.
/// FIXED-alignment (labels column-keyed) ⇒ align/topology guarded off.  NOT `Copy`.
#[derive(Clone)]
pub struct PartitionResident {
    pub labels: Vec<usize>,      // per build_msa column → category 0..K-1 (GIVEN, fixed; build_msa order)
    pub p: Vec<f64>,             // category column-proportions p_k = m_k/m (fixed, derived from labels)
    pub q: Vec<f64>,             // rate-mass simplex (length K; q_k=p_k·r_k; mutated by rateSlide); r_k=q_k/p_k
    pub unlinked: bool,          // unlinked-gtr ⇒ per-category own GTR; else linked-rate (shared base Q)
    pub base_q: Vec<f64>,        // the base generator (row-major A², linked-rate); unused under unlinked
    pub base_pi: Vec<f64>,       // the base equilibrium (length A)
    pub freqs: Vec<Vec<f64>>,    // unlinked: per-category π_k (K×A); mutated by freqSlide
    pub exch: Vec<Vec<f64>>,     // unlinked: per-category ρ_k (K×E, scale-free); mutated by exchSlide
    pub delta: f64,              // symmetric Dirichlet concentration on q
    pub a_freq: f64,             // unlinked: Dirichlet concentration on each π_k
    pub a_exch: f64,             // unlinked: Dirichlet concentration on each normalised ρ_k
    pub normalize: bool,
    pub rate_kappa: f64,         // rateSlide Dirichlet-RW proposal concentration
    pub freq_kappa: f64,
    pub exch_kappa: f64,
    pub w_rate: f64,
    pub w_freq: f64,
    pub w_exch: f64,
}

impl PartitionResident {
    /// The partitioned per-column log-sub reading the resident labels + rate-mass q (the SubFactor::Partition
    /// dispatch): each column peeled under its category's generator (base Q [linked] or Q_k [unlinked]) with
    /// branch lengths scaled by r_k=q_k/p_k.
    fn log_sub(&self, h: &History, obs_table: &ObsTable) -> f64 {
        partition_log_sub_h(h, self, obs_table)
    }
    fn k(&self) -> usize {
        self.p.len()
    }
}

/// JSON wire form of the partition config at the wasm boundary.  Empty string ⇒ `None`.  `freqs`/`exch` are
/// nested `K × ·` arrays (empty under linked-rate).
#[derive(serde::Deserialize)]
pub struct PartitionWire {
    pub labels: Vec<usize>,
    pub p: Vec<f64>,
    pub q: Vec<f64>,
    pub unlinked: bool,
    pub base_q: Vec<f64>,
    pub base_pi: Vec<f64>,
    #[serde(default)]
    pub freqs: Vec<Vec<f64>>,
    #[serde(default)]
    pub exch: Vec<Vec<f64>>,
    pub delta: f64,
    pub a_freq: f64,
    pub a_exch: f64,
    pub normalize: bool,
    pub rate_kappa: f64,
    pub freq_kappa: f64,
    pub exch_kappa: f64,
    pub w_rate: f64,
    pub w_freq: f64,
    pub w_exch: f64,
}
impl PartitionWire {
    pub fn to_resident(self) -> PartitionResident {
        PartitionResident {
            labels: self.labels, p: self.p, q: self.q, unlinked: self.unlinked, base_q: self.base_q, base_pi: self.base_pi,
            freqs: self.freqs, exch: self.exch, delta: self.delta, a_freq: self.a_freq, a_exch: self.a_exch,
            normalize: self.normalize, rate_kappa: self.rate_kappa, freq_kappa: self.freq_kappa, exch_kappa: self.exch_kappa,
            w_rate: self.w_rate, w_freq: self.w_freq, w_exch: self.w_exch,
        }
    }
}

/// Parse the wasm partition JSON (`""` ⇒ `None`; malformed ⇒ also `None`).
pub fn parse_partition_json(s: &str) -> Option<PartitionResident> {
    if s.is_empty() {
        return None;
    }
    serde_json::from_str::<PartitionWire>(s).ok().map(|w| w.to_resident())
}

/// C-mixture (immutable site-class PROFILE mixture, LG+C / `--sample-cmixture`) resident state.  The
/// substitution model is a C-class BlockyRateMatrix `Q_c = ρ·π^(c)` — classes SHARE one exchangeability
/// vector ρ and differ only in their equilibria π^(c) — folded into the canonical `mix.*` slots (NOT a
/// factorOverride; scored via the profile-mixture augmented peel).  Three data-informed block-Gibbs moves
/// (Holmes-Rubin mixture E-step): mixing weights (Dir(α_w+n_c)), per-class profile (uniformization-Dirichlet
/// sub-simplex block), shared-ρ (pooled Gamma block, default off).  Mutually exclusive with the other
/// substitution owners.  NOT `Copy`.
#[derive(Clone)]
pub struct CMixtureResident {
    pub weights: Vec<f64>,           // C class weights (mutated by weightGibbs)
    pub frequencies: Vec<Vec<f64>>,  // C × A per-class equilibria π^(c) (mutated by profileGibbs)
    pub exchangeabilities: Vec<f64>, // shared ρ, length A(A−1)/2 (mutated by exchGibbs)
    pub normalize: bool,             // per-class unit-rate normalisation
    pub a: usize,                    // alphabet size A
    pub alpha_w: f64,                // symmetric Dirichlet prior concentration on the weights
    pub a_pi: f64,                   // Dirichlet prior pseudocount on each class's π^(c)
    pub a_rho: f64,                  // Gamma prior shape on each shared exchangeability
    pub b_rho: f64,                  // Gamma prior rate on each shared exchangeability
    pub w_weight: f64,
    pub w_profile: f64,
    pub w_exch: f64,
    // Adaptive block-move state (profileGibbs K/S hill-climb; exchGibbs K) — mutated by the adapt hooks.
    pub profile_k: usize,
    pub profile_s: f64,
    pub profile_n_adapt: i64,
    pub profile_last_tput: f64,
    pub profile_k_dir: i64,
    pub exch_k: usize,
    // (proposed, accepted) acceptance windows since the last adapt (profileGibbs / exchGibbs).
    pub profile_win: (u32, u32),
    pub exch_win: (u32, u32),
}

impl CMixtureResident {
    /// The profile-mixture log-sub (the SubFactor::CMixture dispatch): `Σ_col log Σ_c w_c·f_c(col)` over the
    /// C class generators `Q_c=build_gtr_q(ρ,π^(c))`, the C-block augmented Felsenstein == TS computeLogSub
    /// on the folded BlockyRateMatrix.
    fn log_sub(&self, h: &History, obs_table: &ObsTable) -> f64 {
        cmixture_log_sub_h(h, self, obs_table)
    }
    fn c(&self) -> usize {
        self.weights.len()
    }
    /// The per-class generators `Q_c = build_gtr_q(ρ, π^(c), normalize)` (shared ρ) — == TS
    /// `mixtureRateMatrixFromSlots` `buildGtrRateMatrix(exch, π^(c), normalize)` per class.
    fn class_qs(&self) -> Vec<Vec<f64>> {
        self.frequencies
            .iter()
            .map(|pi_c| crate::block_gibbs::build_gtr_q(&self.exchangeabilities, pi_c, self.normalize))
            .collect()
    }
}

/// JSON wire form of the C-mixture config at the wasm boundary.  Empty string ⇒ `None`.  `frequencies` is a
/// nested `C × A` array; `exchangeabilities` is the shared length-A(A−1)/2 vector.
#[derive(serde::Deserialize)]
pub struct CMixtureWire {
    pub weights: Vec<f64>,
    pub frequencies: Vec<Vec<f64>>,
    pub exchangeabilities: Vec<f64>,
    pub normalize: bool,
    pub a: usize,
    pub alpha_w: f64,
    pub a_pi: f64,
    pub a_rho: f64,
    pub b_rho: f64,
    pub w_weight: f64,
    pub w_profile: f64,
    pub w_exch: f64,
    pub profile_k: usize,
    pub profile_s: f64,
    pub exch_k: usize,
}
impl CMixtureWire {
    pub fn to_resident(self) -> CMixtureResident {
        // Clamp the adaptive block sizes / concentration to the TS operator-constructor bounds
        // (MixProfileOperator: K∈[2,A], S≥2; MixExchOperator: K∈[1,numPairs]) so a chain starts where TS does.
        let a = self.a;
        let num_pairs = (a * (a.saturating_sub(1)) / 2).max(1);
        CMixtureResident {
            weights: self.weights, frequencies: self.frequencies, exchangeabilities: self.exchangeabilities,
            normalize: self.normalize, a, alpha_w: self.alpha_w, a_pi: self.a_pi, a_rho: self.a_rho, b_rho: self.b_rho,
            w_weight: self.w_weight, w_profile: self.w_profile, w_exch: self.w_exch,
            profile_k: self.profile_k.clamp(2, a.max(2)), profile_s: self.profile_s.max(2.0),
            profile_n_adapt: 0, profile_last_tput: -1.0, profile_k_dir: 1,
            exch_k: self.exch_k.clamp(1, num_pairs),
            profile_win: (0, 0), exch_win: (0, 0),
        }
    }
}

/// Parse the wasm C-mixture JSON (`""` ⇒ `None`; malformed ⇒ also `None`).
pub fn parse_cmixture_json(s: &str) -> Option<CMixtureResident> {
    if s.is_empty() {
        return None;
    }
    serde_json::from_str::<CMixtureWire>(s).ok().map(|w| w.to_resident())
}

// ============================================================================
// Mode-2 (dated time-tree) — FOUNDATION increment (task #29).
//
// TS ("--time-tree") holds three state slots (`ts/tree-state.ts`): `tree.nodeTimes`
// (node AGES, time-before-present), `tree.clockRates` (one rate per parent-edge,
// canonical `BranchKey`), `tree.root` (the explicit root). Branch length is DERIVED
// (never stored): `B_n = clockRate_n · (t_parent − t_n)` (`deriveBranchLengths`,
// `tree-state.ts:154`). The Felsenstein/indel likelihood reads `history.branchLength`
// directly, so every Mode-2 move re-derives it from the proposed times/rates.
//
// This increment ports: the state + derivation, the DEFAULT tree prior (constant-Ne
// coalescent + Ne-Gibbs, `ts/timetree/coalescent.ts`), the STRICT clock lognormal
// prior (`ts/timetree/clocks.ts`), and the core dated moves nodeHeightSlide /
// timesScaling / rootHeightSlide / upDown(strict) (`ts/timetree/moves.ts`). Bundled
// into ONE `mode2_json` wasm arg (empty ⇒ Mode-1, byte-identical); future increments
// (other tree priors, UCLN, timeValidSlide, tip-dating, calibration) EXTEND the JSON,
// not the positional args. DEFERRED per the spec: those + the 10 other tree priors.
// ============================================================================

/// Which dated tree prior the Mode-2 chain runs under.  The DISPATCH DISCRIMINANT of the
/// tree-prior seam: `mode2_log_prior`'s density term and the leading tree-prior param-op
/// (priorTerms[0]) both switch on it, while the node-time / clock-rate moves (nodeHeightSlide
/// … clockRateSwap) are SHARED across every dated prior.  Adding a prior = one enum variant +
/// one arm in `tree_prior_log_density` / `tree_prior_op_weight` / `push_tree_prior_ops` (+ its
/// flat wire params + its param-op run_move arm).  Default = Coalescent ⇒ wires that omit the
/// field are byte-identical to the pre-seam engine.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TreePriorKind {
    #[default]
    Coalescent,
    /// Yule pure-birth diversification prior (`ts/timetree/yule.ts`, `\secref{yuleprior}`).
    Yule,
    /// Exponential-growth coalescent (`ts/timetree/growth-coalescent.ts`, `\secref{growthcoalescent}`):
    /// `Ne(t) = Ne0·e^{−g·t}`.
    GrowthExp,
    /// Logistic-growth coalescent (`ts/timetree/growth-coalescent.ts`): `Ne(t) = K/(1 + q·e^{−g·t})`,
    /// `q = (K − N0)/N0`.
    GrowthLogistic,
    /// Constant-rate birth-death (`ts/timetree/birth-death.ts`, `\secref{bdpriors}`): reparam net
    /// diversification `d = λ − μ`, turnover `ε = μ/λ`.
    BirthDeath,
    /// Fossilised birth-death, serially-sampled, removal r=1 (`ts/timetree/fbd.ts`, `\secref{fbd}`):
    /// crBD (shared d/ε) + serial sampling rate ψ; dated (serial) tips at age>0.
    Fbd,
    /// Birth-death skyline (`ts/timetree/bdsky.ts`, `\secref{bdsky}`): piecewise-constant per-interval
    /// R_e over L intervals; shared δ (becoming-uninfectious), s (sampling proportion), ρ; serial epidemic.
    Bdsky,
    /// Birth-death SIR (`ts/timetree/bdsir.ts`, `\secref{bdsir}`): the skyline with per-interval R_e
    /// PINNED by a deterministic SIR RK4 solve; free scalars R_0, δ, s, N (I0=1 fixed).
    Bdsir,
    /// PhyDyn (`ts/timetree/phydyn.ts`, `\secref{phydyn}`): the SIR COALESCENT (Volz) — a deterministic
    /// SIR pins Ne(age)=N·I/(2β·S); δ≡γ PURE RECOVERY (no ψ, no sampling s); origin SAMPLED above the root.
    Phydyn,
    /// EpiInf (`ts/timetree/epiinf.ts`, `\secref{epiinf}`): the exact stochastic-epidemic tree density
    /// (Vaughan et al. 2019); v1 = the LINEAR BD-sampling limit = serial-BD density from a NUMERICAL RK4
    /// of the master-equation ODEs (E, logQ). Scalar R_e (LogNormal), δ (Exp), s (Uniform); ρ default 0.
    Epiinf,
    /// BDMM (`ts/timetree/bdmm.ts`, `\secref{bdmm}`): multi-type / structured birth-death-migration —
    /// per-type R_e skyline + shared δ/s + FORWARD migration matrix (+ optional sampled origin-freq π),
    /// via a coupled E-system + per-lineage g-propagator RK4. Leaf types carried across the wasm boundary.
    Bdmm,
    /// MASCO / MASCOT structured coalescent (`ts/phylogeo/mascot.ts`, `\secref{masco}`): lineages carry a
    /// discrete DEME; per-deme Ne (constant or skyline) + BACKWARD migration generator; the first-order
    /// approximation propagates a per-lineage deme-PROBABILITY vector through `exp(Gᵀ·dt)` (the shared Padé
    /// expm). K=1 ⇒ Kingman coalescent. Leaf demes carried across the wasm boundary.
    Masco,
}

/// serde default for `bdsir_substeps`: −1 ⇒ None (TS `undefined` ⇒ `20·L`); any ≥0 ⇒ Some(v).  A plain
/// `#[serde(default)]` would give 0, mapping "omitted" → `max(200,0)=200` (wrong for L>10) — the sentinel canary.
fn bdsir_substeps_default() -> i64 {
    -1
}

/// serde defaults for the dated-topology moves: slideReach ?? Infinity, pendantTries ?? 4 (mcmc-runner.ts).
fn timevalid_reach_default() -> f64 {
    f64::INFINITY
}
fn timevalid_tries_default() -> usize {
    4
}
/// serde default for `fbd_removal_prob`: r=1 (Gavryushkina removal FBD; a bare `#[serde(default)]` = 0.0
/// = all-SA = wrong).  At r=1 the density routes through `fbd_log_density` (byte-identical Inc 7).
fn fbd_removal_prob_default() -> f64 {
    1.0
}

/// serde default for `mascot_nsub`: 16 no-coalescence integral sub-steps (matches `mascotTerm`'s default).
/// A bare `#[serde(default)]` = 0 would collapse the integral ⇒ silent ~1e-11 canary; wire it explicitly.
fn mascot_nsub_default() -> usize {
    16
}
/// serde default for the MASCO NeSlide/migSlide step sizes (matches `mascotTerm`'s 0.4).
fn mascot_sigma_default() -> f64 {
    0.4
}
/// serde default for the MASCO Ne/migration prior rates (matches `mascotTerm`'s `?? 1`).
fn mascot_rate_default() -> f64 {
    1.0
}

/// serde default for `phydyn_substeps`: −1 ⇒ None ⇒ `phydyn_substeps_for` (TS `undefined` ⇒ `subStepsFor`).
fn phydyn_substeps_default() -> i64 {
    -1
}

/// A leaf-age prior family (AGE units) — port of `ts/timetree/tip-dates.ts LeafAgePriorFamily`.
#[derive(Clone, Copy)]
pub enum LeafAgeFamily {
    Uniform { lo: f64, hi: f64 },
    Normal { mean: f64, sd: f64 },
}

/// A per-tip uncertainty declaration (resident): the uncertain leaf + its age prior.
#[derive(Clone, Copy)]
pub struct TipDateSpec {
    pub node: Node,
    pub family: LeafAgeFamily,
}

/// Wire form of a tip-date spec (flat: `kind` selects the family; unused fields default).
#[derive(Clone, serde::Deserialize)]
pub struct TipDateSpecWire {
    pub node: Node,
    pub kind: String, // "uniform" | "normal"
    #[serde(default)]
    pub lo: f64,
    #[serde(default)]
    pub hi: f64,
    #[serde(default)]
    pub mean: f64,
    #[serde(default)]
    pub sd: f64,
}

/// Port of `leafAgeLogDensity`: uniform `−ln(hi−lo)` on `[lo,hi]` (−∞ outside / degenerate);
/// normal Gaussian log-pdf (−∞ if sd≤0).  The `ln(2π)` is computed as `(2π).dln()` = libm::log(2π),
/// bit-identical to TS's module const `LOG_2PI = Util.log(2·Math.PI)`.
fn leaf_age_log_density(family: &LeafAgeFamily, age: f64) -> f64 {
    if !age.is_finite() {
        return f64::NEG_INFINITY;
    }
    match *family {
        LeafAgeFamily::Uniform { lo, hi } => {
            if !(hi > lo) {
                return f64::NEG_INFINITY;
            }
            if age < lo || age > hi {
                return f64::NEG_INFINITY;
            }
            -(hi - lo).dln()
        }
        LeafAgeFamily::Normal { mean, sd } => {
            if !(sd > 0.0) {
                return f64::NEG_INFINITY;
            }
            let log_2pi = (2.0 * std::f64::consts::PI).dln();
            let z = (age - mean) / sd;
            -0.5 * log_2pi - sd.dln() - 0.5 * z * z
        }
    }
}

/// Port of `leafAgeFamilyScale`: the RW window base (uniform half-width; normal 2σ).
fn leaf_age_family_scale(family: &LeafAgeFamily) -> f64 {
    match *family {
        LeafAgeFamily::Uniform { lo, hi } => (hi - lo) / 2.0,
        LeafAgeFamily::Normal { mean: _, sd } => 2.0 * sd,
    }
}

/// A node-age calibration family (`ts/timetree/calibration.ts CalibrationFamily`).
#[derive(Clone, Copy)]
pub enum CalibrationFamily {
    Lognormal { log_mean: f64, log_sd: f64 },
    Exponential { mean: f64 },
    Gamma { shape: f64, rate: f64 },
    Uniform { width: f64 },
    Normal { mean: f64, sd: f64 },
}

/// A resident node-age calibration: the taxon set (its MRCA is scored), the hard-minimum offset, family.
#[derive(Clone)]
pub struct CalibrationSpec {
    pub taxa: Vec<Node>,
    pub offset: f64,
    pub family: CalibrationFamily,
    /// Heled-Drummond correction (`--calibrate-correction`): subtract the coalescent's own marginal on
    /// t_MRCA.  false ⇒ naive (density alone).  Only valid under the constant coalescent (fixed Ne).
    pub hd_correction: bool,
    /// Which marginal: true ⇒ root partial-fraction hypoexponential (S = all leaves); false ⇒ the
    /// monophyly-conditioned clade DP.  Stored EXPLICITLY (the two agree only to ~d=9, NOT bit-for-bit —
    /// mirrors TS's taxa-set-equality check, NOT inferred from m==n).
    pub is_root: bool,
}

/// Flat wire form of a calibration (kind selects the family; unused fields default).
#[derive(Clone, serde::Deserialize)]
pub struct CalibrationSpecWire {
    pub taxa: Vec<Node>,
    #[serde(default)]
    pub offset: f64,
    pub kind: String, // "lognormal" | "exponential" | "gamma" | "uniform" | "normal"
    #[serde(default)]
    pub log_mean: f64,
    #[serde(default)]
    pub log_sd: f64,
    #[serde(default)]
    pub mean: f64,
    #[serde(default)]
    pub sd: f64,
    #[serde(default)]
    pub shape: f64,
    #[serde(default)]
    pub rate: f64,
    #[serde(default)]
    pub width: f64,
    #[serde(default)]
    pub hd_correction: bool,
    #[serde(default)]
    pub is_root: bool,
}

/// Port of `ts/timetree/calibration.ts logGamma` — its OWN Lanczos copy, which differs from
/// `ts/substmodels/gamma.ts` (and thus `gamma::log_gamma`) by ONE f64 op: `t = x + 7.5` (a single add)
/// vs `z + g + 0.5` (two adds).  Bit-identical to `gamma::log_gamma` at power-of-two-friendly shapes,
/// but ≤1 ULP different otherwise — so the gamma CALIBRATION family MUST use this form, not
/// `gamma::log_gamma`, to be bit-identical to `calibrationLogDensity`.  (The divergence cancels in the
/// chain — `logΓ(shape)` is a shape-only constant — but a faithful port matches the fn exactly.)
fn calibration_log_gamma(x: f64) -> f64 {
    const C: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_1,
        -1259.139_216_722_402_8,
        771.323_428_777_653_13,
        -176.615_029_162_140_59,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_571_6e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        return (std::f64::consts::PI / (std::f64::consts::PI * x).dsin()).dln() - calibration_log_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = C[0];
    let t = x + 7.5; // ← calibration.ts's single-add form (the whole point of this copy)
    for i in 1..9 {
        a += C[i] / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).dln() + (x + 0.5) * t.dln() - t + a.dln()
}

/// Port of `calibrationLogDensity` (`\eqref{eq:nodeagecalibration}`): normal scores the age directly
/// (offset absorbed into the mean); every other family shifts the base onto `y = age − offset ≥ 0`
/// (below offset ⇒ −∞).  ln2π = (2π).dln(); gamma reuses the shared Lanczos `gamma::log_gamma`.
fn calibration_log_density(age: f64, offset: f64, family: &CalibrationFamily) -> f64 {
    if let CalibrationFamily::Normal { mean, sd } = *family {
        let log_2pi = (2.0 * std::f64::consts::PI).dln();
        let z = (age - mean) / sd;
        return -0.5 * log_2pi - sd.dln() - 0.5 * z * z;
    }
    let y = age - offset;
    match *family {
        CalibrationFamily::Lognormal { log_mean, log_sd } => {
            if !(y > 0.0) {
                return f64::NEG_INFINITY;
            }
            let log_2pi = (2.0 * std::f64::consts::PI).dln();
            let z = (y.dln() - log_mean) / log_sd;
            -0.5 * log_2pi - y.dln() - log_sd.dln() - 0.5 * z * z
        }
        CalibrationFamily::Exponential { mean } => {
            if !(y >= 0.0) {
                return f64::NEG_INFINITY;
            }
            -mean.dln() - y / mean
        }
        CalibrationFamily::Gamma { shape, rate } => {
            if !(y > 0.0) {
                return f64::NEG_INFINITY;
            }
            shape * rate.dln() - calibration_log_gamma(shape) + (shape - 1.0) * y.dln() - rate * y
        }
        CalibrationFamily::Uniform { width } => {
            if !(y >= 0.0) || !(y <= width) {
                return f64::NEG_INFINITY;
            }
            -width.dln()
        }
        CalibrationFamily::Normal { .. } => unreachable!("normal handled above"),
    }
}

/// Port of `coalescentInternalAgeMarginalLogDensity` (ts/timetree/coalescent.ts) — the constant-Ne
/// Kingman TMRCA marginal of a `clade_size`-tip contemporaneous coalescent = Σ_{k=2..clade_size} Exp(λ_k),
/// λ_k = k(k−1)/(2Ne) (all distinct ⇒ hypoexponential, distinct-rate partial-fraction mixture).  The
/// Heled-Drummond correction's own marginal.  det-math; EXACT f64 order preserved (canary — see comments).
fn coalescent_internal_age_marginal_log_density(clade_size: u32, ne: f64, age: f64) -> f64 {
    // clade_size ≥ 2 is a construction invariant (TS throws); NaN-safe guards (mirror `!(x>0)`).
    if !(ne > 0.0) || !ne.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !age.is_finite() || age < 0.0 {
        return f64::NEG_INFINITY;
    }
    // lam[k−2] = (k*(k−1))/(2*Ne), k ASCENDING 2..=clade_size; numerator k*(k−1) first, denom 2*Ne first,
    // ONE division (NOT (k*(k−1)/2)/Ne).  lam[0] = λ_2 = 1/Ne = the smallest rate.
    let mut lam: Vec<f64> = Vec::new();
    for k in 2..=clade_size {
        lam.push(((k as f64) * ((k - 1) as f64)) / (2.0 * ne));
    }
    let lam_min = lam[0];
    let mut sum = 0.0f64;
    for k in 0..lam.len() {
        // Ck = ∏_{j≠k} lam[j]/(lam[j]−lam[k]): subtraction first, division, left-to-right accumulate.
        let mut ck = 1.0f64;
        for j in 0..lam.len() {
            if j != k {
                ck *= lam[j] / (lam[j] - lam[k]);
            }
        }
        // addend = (Ck·lam[k])·exp(−(lam[k]−lamMin)·age); JS left-to-right (Ck·lam[k] first).
        sum += (ck * lam[k]) * (-(lam[k] - lam_min) * age).dexp();
    }
    if !(sum > 0.0) {
        return f64::NEG_INFINITY;
    }
    -lam_min * age + sum.dln()
}

/// Port of `coalescentRootAgeMarginalLogDensity` — a THIN DELEGATE to the internal core with cladeSize=N
/// (bit-identical to the internal marginal at cladeSize=N; only the error-message string differs in TS).
fn coalescent_root_age_marginal_log_density(n: u32, ne: f64, age: f64) -> f64 {
    coalescent_internal_age_marginal_log_density(n, ne, age)
}

/// Insertion-ordered coefficient accumulate — replicates JS `Map.set(c,(get(c)??0)+v)` EXACTLY: a new key
/// APPENDS (preserving first-insertion order), an existing key updates in place.  A `Vec` (not HashMap /
/// BTreeMap) is REQUIRED — the DP coeffs alternate sign, so the summation order is bit-identity-critical.
fn hd_coeff_add(coeffs: &mut Vec<(i64, f64)>, c: i64, v: f64) {
    if let Some(e) = coeffs.iter_mut().find(|(k, _)| *k == c) {
        e.1 += v;
    } else {
        coeffs.push((c, v));
    }
}

/// The (a,b) DP of `coalescentMonophyleticCladeAgeMarginalLogDensity`: returns φ_sub^{(a,b)} coeffs
/// {C(k,2) → A} (τ=t/Ne units), memoised.  IN-IN (rii=C(a,2)) phase FIRST, then OUT-OUT (roo=C(b,2), b≥2)
/// — the exact insertion + accumulation order of the TS `recurse`.  In-out is the absorbing FAIL (never
/// added) ⇒ φ_sub is defective (integrates to P_mono ≤ 1).
fn hd_clade_recurse(a: u32, b: u32, memo: &mut FxHashMap<(u32, u32), Vec<(i64, f64)>>) -> Vec<(i64, f64)> {
    if let Some(hit) = memo.get(&(a, b)) {
        return hit.clone();
    }
    let ab = (a + b) as i64;
    let cc = (ab * (ab - 1)) / 2; // binom2(a+b) = C, the total pairwise-coalescence rate index
    let mut result: Vec<(i64, f64)> = Vec::new();
    let rii = (a as i64) * (a as i64 - 1) / 2; // binom2(a)
    if a == 2 {
        hd_coeff_add(&mut result, cc, rii as f64);
    } else {
        let child = hd_clade_recurse(a - 1, b, memo);
        for &(c, a_coef) in &child {
            let al = (cc - c) as f64;
            let t = (rii as f64 * a_coef) / al;
            hd_coeff_add(&mut result, c, t);
            hd_coeff_add(&mut result, cc, -t);
        }
    }
    let roo = (b as i64) * (b as i64 - 1) / 2; // binom2(b)
    if roo > 0 {
        let child = hd_clade_recurse(a, b - 1, memo);
        for &(c, a_coef) in &child {
            let al = (cc - c) as f64;
            let t = (roo as f64 * a_coef) / al;
            hd_coeff_add(&mut result, c, t);
            hd_coeff_add(&mut result, cc, -t);
        }
    }
    memo.insert((a, b), result.clone());
    result
}

/// Port of `coalescentMonophyleticCladeAgeMarginalLogDensity(n, m, Ne, age)` — the EXACT
/// monophyly-conditioned clade-MRCA age marginal (the (a,b) DP; \eqref{eq:coalmonoclademarginal}).
/// `2 ≤ m ≤ n` is a construction invariant (TS throws).  det-math; sums in coeff insertion order.
fn coalescent_monophyletic_clade_age_marginal_log_density(n: u32, m: u32, ne: f64, age: f64) -> f64 {
    if !(ne > 0.0) || !ne.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !age.is_finite() || age < 0.0 {
        return f64::NEG_INFINITY;
    }
    let mut memo: FxHashMap<(u32, u32), Vec<(i64, f64)>> = FxHashMap::default();
    let coeffs = hd_clade_recurse(m, n - m, &mut memo);
    // P_mono = Σ A/c (in coeff insertion order); the Ne factors cancel so this is in τ-units.
    let mut p_mono = 0.0f64;
    for &(c, a_coef) in &coeffs {
        p_mono += a_coef / (c as f64);
    }
    if !(p_mono > 0.0) {
        return f64::NEG_INFINITY;
    }
    let tau = age / ne;
    let mut c_min = i64::MAX;
    for &(c, _) in &coeffs {
        if c < c_min {
            c_min = c;
        }
    }
    let mut inner = 0.0f64;
    for &(c, a_coef) in &coeffs {
        inner += a_coef * (-((c - c_min) as f64) * tau).dexp();
    }
    if !(inner > 0.0) {
        return f64::NEG_INFINITY;
    }
    // −ln Ne (the t↦τ Jacobian) − cMin·τ + ln(inner) − ln(P_mono); left-assoc, matching TS.
    -ne.dln() - (c_min as f64) * tau + inner.dln() - p_mono.dln()
}

/// Collect the leaf-descendants (degree ≤ 1) of `node` in the directed topology into `out`.
fn subtree_leaves_into(node: Node, dir: &Directed, tree: &Tree, out: &mut FxHashSet<Node>) {
    match dir.children.get(&node) {
        Some(kids) if !kids.is_empty() => {
            for &c in kids {
                subtree_leaves_into(c, dir, tree, out);
            }
        }
        _ => {
            if degree(node, tree) <= 1 {
                out.insert(node);
            }
        }
    }
}

/// Port of `mrca(S, T, root)`: climb from `taxa[0]` via parent until the subtree covers all taxa.
/// The MRCA is start-independent, so `taxa[0]` (vs TS's Set-first element) gives the SAME node.
fn mrca_of(taxa: &[Node], dir: &Directed) -> Node {
    let mut node = taxa[0];
    loop {
        let mut sub = FxHashSet::default();
        // Whole subtree node-set (not just leaves) — the taxa are leaves, but a general Descendants ⊇ S check.
        collect_subtree_nodes(node, dir, &mut sub);
        if taxa.iter().all(|t| sub.contains(t)) {
            return node;
        }
        match dir.parent.get(&node) {
            Some(&p) => node = p,
            None => return node, // reached the root
        }
    }
}

fn collect_subtree_nodes(node: Node, dir: &Directed, out: &mut FxHashSet<Node>) {
    out.insert(node);
    if let Some(kids) = dir.children.get(&node) {
        for &c in kids {
            collect_subtree_nodes(c, dir, out);
        }
    }
}

/// Port of `isMonophyletic(S, T, root)`: the MRCA's leaf-descendant set equals `taxa` exactly.
fn is_monophyletic_clade(taxa: &[Node], dir: &Directed, tree: &Tree) -> bool {
    if taxa.is_empty() {
        return true;
    }
    let m = mrca_of(taxa, dir);
    let mut leaves = FxHashSet::default();
    subtree_leaves_into(m, dir, tree, &mut leaves);
    if leaves.len() != taxa.len() {
        return false;
    }
    taxa.iter().all(|t| leaves.contains(t))
}

/// Port of `prunedLeafSet(x, anc, tree)` (ts/timetree/monophyly.ts): the leaves of the subtree rooted at
/// `x` when the branch `(anc, x)` is cut (x's side) — BFS from `x` not crossing back to `anc`, collecting
/// degree-1 nodes.  Used for the Inc 17 monophyly candidate filter (the pruned subtree's leaf set).
fn pruned_leaf_set(x: Node, anc: Node, tree: &Tree) -> FxHashSet<Node> {
    let mut out = FxHashSet::default();
    let mut seen = FxHashSet::default();
    seen.insert(anc); // the frontier never crosses to the ancestor side
    seen.insert(x);
    let mut stack = vec![x];
    while let Some(v) = stack.pop() {
        if degree(v, tree) == 1 {
            out.insert(v);
        }
        for nb in neighbours_of(v, tree) {
            if seen.insert(nb) {
                stack.push(nb);
            }
        }
    }
    out
}

/// Port of `graftKeepsClades` (ts/timetree/monophyly.ts): would grafting the pruned subtree (root `x`,
/// leaf set `x_leaves`) onto candidate edge `(l,n)` of `contracted` keep EVERY required clade monophyletic?
/// Builds the collapsed candidate tree (split `(l,n)` with a fresh node `j = maxId+1`, attach `x` as a
/// degree-1 super-leaf) + tests each clade with `x`'s members collapsed to the single node `x`.  `C ⊆ X`
/// ⇒ preserved inside the moved subtree (feasible); else test whether `C` is reconstituted as a clade.
/// Empty clades ⇒ true.  Extension I: applied SYMMETRICALLY to fwd+rev candidate sets ⇒ DB-preserving.
fn graft_keeps_clades(contracted: &Tree, root: Node, x: Node, x_leaves: &FxHashSet<Node>, l: Node, n: Node, clades: &[Vec<Node>]) -> bool {
    if clades.is_empty() {
        return true;
    }
    let mut max_id = x;
    for nd in get_tree_nodes(contracted) {
        if nd > max_id {
            max_id = nd;
        }
    }
    let j = max_id + 1;
    let mut cand: Tree = contracted.clone();
    cand.remove(&make_branch_key(l, n));
    cand.insert(make_branch_key(l, j));
    cand.insert(make_branch_key(j, n));
    cand.insert(make_branch_key(j, x)); // x is a degree-1 super-leaf in `cand`
    let dir = directed_topology(&cand, root);
    for c in clades {
        let mut any_in_x = false;
        let mut all_in_x = true;
        let mut collapsed: Vec<Node> = Vec::new();
        for &m in c {
            if x_leaves.contains(&m) {
                any_in_x = true;
            } else {
                collapsed.push(m);
                all_in_x = false;
            }
        }
        if all_in_x {
            continue; // C ⊆ X: preserved inside the moved subtree ⇒ feasible
        }
        if any_in_x {
            collapsed.push(x); // X ⊂ C: x stands in for C's pruned members
        }
        if !is_monophyletic_clade(&collapsed, &dir, &cand) {
            return false;
        }
    }
    true
}

/// Wire form of the Mode-2 config + initial state (JSON across the wasm boundary).
#[derive(Clone, serde::Deserialize)]
pub struct Mode2Wire {
    pub root: Node,
    /// Which dated tree prior (default Coalescent ⇒ byte-identical to the pre-seam wire).
    #[serde(default)]
    pub tree_prior_kind: TreePriorKind,
    /// (node, age) — leaves at 0 unless tip-dated; root oldest.
    pub node_times: Vec<(Node, f64)>,
    /// (a, b, rate) — one per parent-edge; keyed canonical.
    pub clock_rates: Vec<(Node, Node, f64)>,
    /// Coalescent effective size (resident; resampled by neGibbs when sample_ne).
    pub ne: f64,
    /// true ⇒ constantCoalescentTerm (sampled Ne, + neHyperLogPrior + the neGibbs op);
    /// false ⇒ constantCoalescentTermFixedNe (no Ne prior, no neGibbs op).
    pub sample_ne: bool,
    /// `1/Ne ~ Exp(ne_hyper_rate)` hyperprior rate (used only when sample_ne).
    pub ne_hyper_rate: f64,
    /// Strict clock lognormal(M, σ) on the single shared rate ρ.
    pub clock_log_mean: f64,
    pub clock_log_sd: f64,
    /// Per-move selection weights (0 ⇒ that term-op is absent from the pool).
    pub w_node_height: f64,
    pub w_times_scaling: f64,
    pub w_root_height: f64,
    pub w_up_down: f64,
    pub w_ne_gibbs: f64,
    /// logScaleBound D for timesScaling / rootHeightSlide (the timeTreeMovesTerm opts).
    pub time_log_scale_bound: f64,
    /// logScaleBound D for upDown (the timeTreeRateMovesTerm opts).
    pub ud_log_scale_bound: f64,
    /// true ⇒ UCLN relaxed clock (per-branch i.i.d. lognormal rates; the clock prior sums per-branch,
    /// upDown κ↓=nRates, + clockRateSlide/Swap moves).  false ⇒ strict clock (one shared rate; κ↓=1).
    #[serde(default)]
    pub ucln: bool,
    /// logScaleBound D for clockRateSlide (the timeTreeRateMovesTerm opts; UCLN only).
    #[serde(default)]
    pub clock_rate_log_scale_bound: f64,
    /// clockRateSlide / clockRateSwap selection weights (UCLN only; 0 ⇒ absent).
    #[serde(default)]
    pub w_clock_rate_slide: f64,
    #[serde(default)]
    pub w_clock_rate_swap: f64,
    // --- Yule tree prior (tree_prior_kind = "yule"); flat params, read only by the Yule arm. ---
    /// Resident birth rate λ (resampled by yule.lambdaGibbs when sample_yule_lambda).
    #[serde(default)]
    pub yule_lambda: f64,
    /// true ⇒ yuleTerm (sampled λ + λ~Exp hyperprior + the lambdaGibbs op); false ⇒ fixed λ.
    #[serde(default)]
    pub sample_yule_lambda: bool,
    /// `λ ~ Exp(yule_lambda_prior_rate)` hyperprior rate (also the Erlang-Gibbs prior rate).
    #[serde(default)]
    pub yule_lambda_prior_rate: f64,
    /// `t_root ~ Exp(yule_root_age_prior_rate)` root-age hyperprior rate (fixes the height scale).
    #[serde(default)]
    pub yule_root_age_prior_rate: f64,
    /// yule.lambdaGibbs selection weight (0 ⇒ absent from the pool).
    #[serde(default)]
    pub w_yule_lambda_gibbs: f64,
    // --- Exponential-growth coalescent (tree_prior_kind = "growth_exp"); flat params. ---
    /// Resident present size Ne0 (resampled by growth.Ne0Gibbs).
    #[serde(default)]
    pub growth_ne0: f64,
    /// Resident SIGNED growth rate g (resampled by growth.growthRateSlide).  SHARED with the
    /// logistic growth coalescent (Inc 5).
    #[serde(default)]
    pub growth_rate: f64,
    /// true ⇒ growthCoalescentExpTerm (sampled Ne0/g + hyperpriors + the two moves); false ⇒
    /// growthCoalescentExpTermFixed (density only, no hyperpriors, no moves).
    #[serde(default)]
    pub sample_growth: bool,
    /// `1/Ne0 ~ Exp(growth_ne_hyper_rate)` present-size hyperprior rate.
    #[serde(default)]
    pub growth_ne_hyper_rate: f64,
    /// SD σ_g of the signed growth-rate prior `g ~ Normal(0, σ_g)`.  SHARED with the logistic.
    #[serde(default)]
    pub growth_rate_sd: f64,
    /// Initial RW step σ for the growth-rate slide (default 0.3; FIXED at burnIn=0 — the slide's
    /// adapt guards `if(!isBurnIn) return`, so it never fires for the engine).  SHARED with the logistic.
    #[serde(default)]
    pub growth_slide_sigma: f64,
    /// growth.Ne0Gibbs / growth.growthRateSlide selection weights (0 ⇒ absent).
    #[serde(default)]
    pub w_growth_ne0_gibbs: f64,
    #[serde(default)]
    pub w_growth_rate_slide: f64,
    // --- Logistic-growth coalescent (tree_prior_kind = "growth_logistic"); adds N0, K to the shared g. ---
    /// Resident present size N0 (resampled by growth.N0Slide).
    #[serde(default)]
    pub growth_n0: f64,
    /// Resident carrying capacity K (resampled by growth.KSlide).
    #[serde(default)]
    pub growth_k: f64,
    /// `1/N0 ~ Exp(rate)` / `1/K ~ Exp(rate)` hyperprior rates.
    #[serde(default)]
    pub growth_n0_hyper_rate: f64,
    #[serde(default)]
    pub growth_k_hyper_rate: f64,
    /// growth.N0Slide / growth.KSlide selection weights (0 ⇒ absent).
    #[serde(default)]
    pub w_growth_n0_slide: f64,
    #[serde(default)]
    pub w_growth_k_slide: f64,
    // --- Constant-rate birth-death (tree_prior_kind = "birth_death"); reparam (d, ε). ---
    /// Resident net diversification d = λ−μ (>0; resampled by bd.diversificationSlide).
    #[serde(default)]
    pub bd_diversification: f64,
    /// Resident turnover ε = μ/λ (∈ [0,1); resampled by bd.turnoverSlide).
    #[serde(default)]
    pub bd_turnover: f64,
    /// true ⇒ birthDeathTerm (sampled d/ε + priors + the two slides); false ⇒ birthDeathTermFixed.
    #[serde(default)]
    pub sample_bd: bool,
    /// Exp(rate) prior on d.
    #[serde(default)]
    pub bd_diversification_prior_rate: f64,
    /// Present-day sampling fraction ρ ∈ (0,1] (default 1).
    #[serde(default)]
    pub bd_rho: f64,
    /// Condition on survival of both root children (subtract 2·ln(1−p_0(rootAge))).
    #[serde(default)]
    pub bd_condition_on_survival: bool,
    /// Exp(rate) prior on the root age (sets the height scale).
    #[serde(default)]
    pub bd_root_age_prior_rate: f64,
    /// Initial RW step σ for both bd slides (FIXED at exp(ln σ) — adapt guards isBurnIn).
    #[serde(default)]
    pub bd_slide_sigma: f64,
    /// bd.diversificationSlide / bd.turnoverSlide selection weights (0 ⇒ absent).
    #[serde(default)]
    pub w_bd_diversification_slide: f64,
    #[serde(default)]
    pub w_bd_turnover_slide: f64,
    // --- FBD (tree_prior_kind = "fbd"); reuses bd_diversification/bd_turnover (d,ε) + bd_slide_sigma +
    //     bd_diversification_prior_rate (dRate) + bd_rho (ρ) + bd_root_age_prior_rate + the bd d/ε slides. ---
    /// Resident serial sampling rate ψ (>0; resampled by fbd.serialRateSlide).
    #[serde(default)]
    pub fbd_serial_rate: f64,
    /// true ⇒ fbdTerm (sampled d/ε/ψ + priors + slides); false ⇒ fbdTermFixed (density only).
    #[serde(default)]
    pub sample_fbd: bool,
    /// Exp(rate) prior on ψ.
    #[serde(default)]
    pub fbd_serial_rate_prior_rate: f64,
    /// Condition on sampling ≥1 lineage (subtract ln(1−E(rootAge))) — FBD's conditioning (DISTINCT
    /// from crBD's conditionOnSurvival formula).
    #[serde(default)]
    pub fbd_condition_on_sampling: bool,
    /// fbd.serialRateSlide selection weight (0 ⇒ absent).
    #[serde(default)]
    pub w_fbd_serial_rate_slide: f64,
    /// Inc 18: removal probability r ∈ [0,1] (Gavryushkina 2014 SA).  DEFAULT 1.0 (a bare `#[serde(default)]`
    /// would give 0.0 = all-SA = wrong) ⇒ r=1 ⇒ the density routes through fbd_log_density (byte-identical Inc 7).
    #[serde(default = "fbd_removal_prob_default")]
    pub fbd_removal_prob: f64,
    /// Inc 18: fbd.sampledAncestorToggle selection weight (0 ⇒ absent).
    #[serde(default)]
    pub w_fbd_sa_toggle: f64,
    /// Inc 18: the sampled-ancestor node set (RESOLVED node ids, ascending; empty ⇒ no SAs).
    #[serde(default)]
    pub fbd_sampled_ancestors: Vec<Node>,
    // --- Tip-date uncertainty (`ts/timetree/tip-dates.ts`); an ADDITIVE term composing with ANY tree
    //     prior.  Empty specs ⇒ inert (byte-identical). ---
    /// Uncertain leaves + their age priors (flat wire; scored into mode2_log_prior, moved by tipDateSlide).
    #[serde(default)]
    pub tip_date_specs: Vec<TipDateSpecWire>,
    /// Proposal-window scale for the tip-date slide (mixing-only; default 1).
    #[serde(default)]
    pub tip_date_window_scale: f64,
    /// tipDateSlide selection weight (0 ⇒ absent).
    #[serde(default)]
    pub w_tip_date_slide: f64,
    /// Node-age calibrations (scoring-only additive terms; no move — the node-height moves sample the
    /// MRCA age).  Empty ⇒ inert.  NAIVE (Heled-Drummond correction is Inc 10).
    #[serde(default)]
    pub calibration_specs: Vec<CalibrationSpecWire>,
    /// Inc 17: monophyly constraints (Extension I) — each clade as its RESOLVED leaf node-id set.  The
    /// dated topology move applies `graft_keeps_clades` symmetrically to fwd+rev candidate sets (DB by
    /// support-restriction), and `mode2_log_prior` adds the −∞-or-0 indicator (root-monophyly of each clade).
    /// Empty ⇒ inert (no filter, no indicator) ⇒ byte-identical.
    #[serde(default)]
    pub monophyly_clades: Vec<Vec<Node>>,
    // --- BDSKY (tree_prior_kind = "bdsky"); piecewise-constant per-interval R_e over L intervals. ---
    #[serde(default)]
    pub bdsky_re: Vec<f64>, // per-interval R_e, length L (L = bdsky_re.len())
    #[serde(default)]
    pub bdsky_delta: f64, // shared δ = becoming-uninfectious rate
    #[serde(default)]
    pub bdsky_s: f64, // shared sampling proportion s ∈ (0,1)
    #[serde(default)]
    pub sample_bdsky: bool, // true ⇒ bdskyTerm; false ⇒ bdskyTermFixed
    #[serde(default)]
    pub bdsky_rho: f64, // ρ (DEFAULT 0 — serial epidemic)
    #[serde(default)]
    pub bdsky_condition_on_sampling: bool,
    #[serde(default)]
    pub bdsky_change_times: Vec<f64>, // explicit interior boundaries (len L−1), or empty ⇒ equidistant
    #[serde(default)]
    pub bdsky_re_log_mean: f64, // R_e ~ LogNormal(M, σ) prior
    #[serde(default)]
    pub bdsky_re_log_sd: f64,
    #[serde(default)]
    pub bdsky_delta_prior_rate: f64, // δ ~ Exp(rate)
    #[serde(default)]
    pub bdsky_root_age_prior_rate: f64,
    #[serde(default)]
    pub bdsky_slide_sigma: f64, // shared initialSigma for all 3 slides
    #[serde(default)]
    pub w_bdsky_re_slide: f64,
    #[serde(default)]
    pub w_bdsky_delta_slide: f64,
    #[serde(default)]
    pub w_bdsky_s_slide: f64,
    // --- BDSIR (tree_prior_kind = "bdsir"); per-interval R_e PINNED by the SIR RK4 solve. ---
    #[serde(default)]
    pub bdsir_r0: f64,
    #[serde(default)]
    pub bdsir_delta: f64,
    #[serde(default)]
    pub bdsir_s: f64,
    #[serde(default)]
    pub bdsir_n: f64,
    #[serde(default)]
    pub sample_bdsir: bool,
    #[serde(default)]
    pub sample_bdsir_n: bool,
    #[serde(default)]
    pub bdsir_intervals: usize, // L (wire MUST send it — no serde-0 fallback)
    #[serde(default)]
    pub bdsir_rho: f64, // ρ (default 0 — serial epidemic)
    #[serde(default)]
    pub bdsir_condition_on_sampling: bool,
    #[serde(default = "bdsir_substeps_default")]
    pub bdsir_substeps: i64, // −1 ⇒ None (undefined ⇒ 20·L); else Some(v)
    #[serde(default)]
    pub bdsir_r0_log_mean: f64,
    #[serde(default)]
    pub bdsir_r0_log_sd: f64,
    #[serde(default)]
    pub bdsir_delta_prior_rate: f64,
    #[serde(default)]
    pub bdsir_n_log_mean: f64,
    #[serde(default)]
    pub bdsir_n_log_sd: f64,
    #[serde(default)]
    pub bdsir_root_age_prior_rate: f64,
    #[serde(default)]
    pub bdsir_slide_sigma: f64,
    #[serde(default)]
    pub w_bdsir_r0_slide: f64,
    #[serde(default)]
    pub w_bdsir_delta_slide: f64,
    #[serde(default)]
    pub w_bdsir_s_slide: f64,
    #[serde(default)]
    pub w_bdsir_n_slide: f64,
    // --- PhyDyn (tree_prior_kind = "phydyn"); SIR-coalescent Ne pinned by RK4 + hazard accumulator. ---
    #[serde(default)]
    pub phydyn_r0: f64,
    #[serde(default)]
    pub phydyn_gamma: f64,
    #[serde(default)]
    pub phydyn_origin: f64, // SAMPLED scalar strictly above the root
    #[serde(default)]
    pub phydyn_n: f64,
    #[serde(default)]
    pub sample_phydyn: bool,
    #[serde(default)]
    pub sample_phydyn_n: bool,
    #[serde(default = "phydyn_substeps_default")]
    pub phydyn_substeps: i64, // −1 ⇒ None ⇒ phydyn_substeps_for
    #[serde(default)]
    pub phydyn_r0_log_mean: f64,
    #[serde(default)]
    pub phydyn_r0_log_sd: f64,
    #[serde(default)]
    pub phydyn_gamma_prior_rate: f64,
    #[serde(default)]
    pub phydyn_origin_prior_rate: f64,
    #[serde(default)]
    pub phydyn_n_log_mean: f64,
    #[serde(default)]
    pub phydyn_n_log_sd: f64,
    #[serde(default)]
    pub phydyn_slide_sigma: f64,
    #[serde(default)]
    pub w_phydyn_r0_slide: f64,
    #[serde(default)]
    pub w_phydyn_gamma_slide: f64,
    #[serde(default)]
    pub w_phydyn_origin_slide: f64,
    #[serde(default)]
    pub w_phydyn_n_slide: f64,
    // --- EpiInf (tree_prior_kind = "epiinf"); scalar R_e/δ/s; ρ default 0; origin = root age. ---
    #[serde(default)]
    pub epiinf_re: f64,
    #[serde(default)]
    pub epiinf_delta: f64,
    #[serde(default)]
    pub epiinf_s: f64,
    #[serde(default)]
    pub sample_epiinf: bool,
    #[serde(default)]
    pub epiinf_rho: f64, // ρ (default 0 — ongoing serial epidemic)
    #[serde(default)]
    pub epiinf_condition_on_sampling: bool,
    #[serde(default = "epiinf_substeps_default")]
    pub epiinf_substeps: i64, // −1 ⇒ None ⇒ 100
    #[serde(default)]
    pub epiinf_re_log_mean: f64,
    #[serde(default)]
    pub epiinf_re_log_sd: f64,
    #[serde(default)]
    pub epiinf_delta_prior_rate: f64,
    #[serde(default)]
    pub epiinf_root_age_prior_rate: f64,
    #[serde(default)]
    pub epiinf_slide_sigma: f64,
    #[serde(default)]
    pub w_epiinf_re_slide: f64,
    #[serde(default)]
    pub w_epiinf_delta_slide: f64,
    #[serde(default)]
    pub w_epiinf_s_slide: f64,
    // --- BDMM (tree_prior_kind = "bdmm"); per-type R_e skyline + forward migration + optional origin-freq. ---
    #[serde(default)]
    pub sample_bdmm: bool,
    #[serde(default)]
    pub bdmm_k: usize, // #types (EXPLICIT)
    #[serde(default)]
    pub bdmm_intervals: usize, // L (default 1)
    #[serde(default)]
    pub bdmm_change_times: Vec<f64>, // L−1 interior boundaries; [] ⇒ equidistant
    #[serde(default)]
    pub bdmm_re: Vec<f64>, // L·K interval-major Re[ℓ·K+i]
    #[serde(default)]
    pub bdmm_delta: Vec<f64>, // len 1 (shared) or L
    #[serde(default)]
    pub bdmm_s: Vec<f64>, // len 1 or L
    #[serde(default)]
    pub bdmm_migration: Vec<f64>, // K(K−1) row-major, or L·K(K−1) interval-major
    #[serde(default)]
    pub bdmm_origin_freq: Vec<f64>, // K (opt-in) or [] ⇒ uniform 1/K
    #[serde(default)]
    pub bdmm_rho: Vec<f64>, // K per-type sampling fraction (default 0)
    #[serde(default)]
    pub bdmm_condition_on_sampling: bool,
    #[serde(default)]
    pub bdmm_re_log_mean: f64,
    #[serde(default)]
    pub bdmm_re_log_sd: f64,
    #[serde(default)]
    pub bdmm_delta_prior_rate: f64,
    #[serde(default)]
    pub bdmm_mig_prior_rate: f64,
    #[serde(default)]
    pub bdmm_root_age_prior_rate: f64,
    #[serde(default)]
    pub bdmm_origin_freq_alpha: f64,
    #[serde(default)]
    pub bdmm_skyline_delta: bool,
    #[serde(default)]
    pub bdmm_skyline_s: bool,
    #[serde(default)]
    pub bdmm_skyline_mig: bool,
    #[serde(default)]
    pub bdmm_slide_sigma: f64, // scalar slides (log-round-tripped in-arm)
    #[serde(default)]
    pub bdmm_mig_sigma: f64, // mig PositiveVectorSlide (NOT round-tripped; adapts at iter 99)
    #[serde(default)]
    pub bdmm_origin_freq_conc: f64,
    #[serde(default)]
    pub sample_bdmm_origin_freq: bool,
    #[serde(default)]
    pub bdmm_leaf_types: Vec<(Node, i64)>, // TS-resolved integer type per leaf (TOTAL over leaves)
    #[serde(default)]
    pub w_bdmm_re_slide: f64,
    #[serde(default)]
    pub w_bdmm_delta_slide: f64,
    #[serde(default)]
    pub w_bdmm_s_slide: f64,
    #[serde(default)]
    pub w_bdmm_mig_slide: f64,
    #[serde(default)]
    pub w_bdmm_origin_freq_slide: f64,
    // --- MASCO / MASCOT structured coalescent (tree_prior_kind = "masco"); per-deme Ne (constant or
    // skyline) + BACKWARD migration; per-lineage deme-prob propagated through the shared Padé expm. ---
    #[serde(default)]
    pub mascot_k: usize, // K = #demes (EXPLICIT)
    #[serde(default)]
    pub mascot_ne: Vec<f64>, // K or L·K, interval-major [interval][deme]
    #[serde(default)]
    pub mascot_migration: Vec<f64>, // K(K−1) row-major off-diagonal backward rates
    #[serde(default)]
    pub mascot_intervals: usize, // L (default 1 = constant Ne)
    #[serde(default)]
    pub mascot_change_times: Vec<f64>, // L−1 interior boundaries; [] ⇒ equidistant
    #[serde(default)]
    pub mascot_leaf_demes: Vec<(Node, i64)>, // TS-resolved integer deme per leaf (TOTAL over leaves)
    #[serde(default = "mascot_rate_default")]
    pub mascot_ne_hyper_rate: f64, // 1/Ne_k ~ Exp(rate); default 1
    #[serde(default = "mascot_rate_default")]
    pub mascot_mig_prior_rate: f64, // M_{kl} ~ Exp(rate); default 1
    #[serde(default = "mascot_nsub_default")]
    pub mascot_nsub: usize, // no-coalescence integral sub-steps; default 16 (EXPLICIT — mismatch = ~1e-11 canary)
    #[serde(default = "mascot_sigma_default")]
    pub mascot_ne_sigma: f64, // NeSlide PositiveVectorSlide step (NOT round-tripped; adapts at iter 99)
    #[serde(default = "mascot_sigma_default")]
    pub mascot_mig_sigma: f64, // migSlide PositiveVectorSlide step
    #[serde(default)]
    pub w_mascot_ne_slide: f64,
    #[serde(default)]
    pub w_mascot_mig_slide: f64,
    // --- dated-topology moves (timeValidSlide / timeValidSlideMtm; require UCLN). BUILTIN CoreMoves. ---
    #[serde(default)]
    pub w_time_valid_slide: f64,
    #[serde(default)]
    pub w_time_valid_slide_mtm: f64,
    #[serde(default = "timevalid_reach_default")]
    pub slide_reach: f64, // ∞ ⇒ no reach filter
    #[serde(default = "timevalid_tries_default")]
    pub pendant_tries: usize, // K for the mtm variant
}

/// Resident Mode-2 state (the source of truth; `history.branch_length` is derived from it).
#[derive(Clone)]
pub struct Mode2State {
    pub root: Node,
    pub tree_prior_kind: TreePriorKind,
    pub node_times: FxHashMap<Node, f64>,
    pub clock_rates: FxHashMap<BranchKey, f64>,
    pub ne: f64,
    pub sample_ne: bool,
    pub ne_hyper_rate: f64,
    pub clock_log_mean: f64,
    pub clock_log_sd: f64,
    pub w_node_height: f64,
    pub w_times_scaling: f64,
    pub w_root_height: f64,
    pub w_up_down: f64,
    pub w_ne_gibbs: f64,
    pub time_log_scale_bound: f64,
    pub ud_log_scale_bound: f64,
    pub ucln: bool,
    pub clock_rate_log_scale_bound: f64,
    pub w_clock_rate_slide: f64,
    pub w_clock_rate_swap: f64,
    pub yule_lambda: f64,
    pub sample_yule_lambda: bool,
    pub yule_lambda_prior_rate: f64,
    pub yule_root_age_prior_rate: f64,
    pub w_yule_lambda_gibbs: f64,
    pub growth_ne0: f64,
    pub growth_rate: f64,
    pub sample_growth: bool,
    pub growth_ne_hyper_rate: f64,
    pub growth_rate_sd: f64,
    pub growth_slide_sigma: f64,
    pub w_growth_ne0_gibbs: f64,
    pub w_growth_rate_slide: f64,
    pub growth_n0: f64,
    pub growth_k: f64,
    pub growth_n0_hyper_rate: f64,
    pub growth_k_hyper_rate: f64,
    pub w_growth_n0_slide: f64,
    pub w_growth_k_slide: f64,
    pub bd_diversification: f64,
    pub bd_turnover: f64,
    pub sample_bd: bool,
    pub bd_diversification_prior_rate: f64,
    pub bd_rho: f64,
    pub bd_condition_on_survival: bool,
    pub bd_root_age_prior_rate: f64,
    pub bd_slide_sigma: f64,
    pub w_bd_diversification_slide: f64,
    pub w_bd_turnover_slide: f64,
    pub fbd_serial_rate: f64,
    pub sample_fbd: bool,
    pub fbd_serial_rate_prior_rate: f64,
    pub fbd_condition_on_sampling: bool,
    pub w_fbd_serial_rate_slide: f64,
    /// Inc 18: removal probability r ∈ [0,1] (r=1 ⇒ Inc-7 density path).
    pub fbd_removal_prob: f64,
    /// Inc 18: fbd.sampledAncestorToggle selection weight (0 ⇒ absent).
    pub w_fbd_sa_toggle: f64,
    /// Inc 18: the RESIDENT sampled-ancestor node set (mirrors the TS `fbd.sampledAncestors` slot; empty at start).
    pub sampled_ancestors: FxHashSet<Node>,
    pub tip_date_specs: Vec<TipDateSpec>,
    pub tip_date_window_scale: f64,
    pub w_tip_date_slide: f64,
    pub calibration_specs: Vec<CalibrationSpec>,
    /// Inc 17: monophyly clades as resolved leaf node-id sets (empty ⇒ inert).
    pub monophyly_clades: Vec<Vec<Node>>,
    pub bdsky_re: Vec<f64>,
    pub bdsky_delta: f64,
    pub bdsky_s: f64,
    pub sample_bdsky: bool,
    pub bdsky_rho: f64,
    pub bdsky_condition_on_sampling: bool,
    pub bdsky_change_times: Vec<f64>,
    pub bdsky_re_log_mean: f64,
    pub bdsky_re_log_sd: f64,
    pub bdsky_delta_prior_rate: f64,
    pub bdsky_root_age_prior_rate: f64,
    pub bdsky_slide_sigma: f64,
    pub w_bdsky_re_slide: f64,
    pub w_bdsky_delta_slide: f64,
    pub w_bdsky_s_slide: f64,
    pub bdsir_r0: f64,
    pub bdsir_delta: f64,
    pub bdsir_s: f64,
    pub bdsir_n: f64,
    pub sample_bdsir: bool,
    pub sample_bdsir_n: bool,
    pub bdsir_intervals: usize,
    pub bdsir_rho: f64,
    pub bdsir_condition_on_sampling: bool,
    pub bdsir_substeps: i64,
    pub bdsir_r0_log_mean: f64,
    pub bdsir_r0_log_sd: f64,
    pub bdsir_delta_prior_rate: f64,
    pub bdsir_n_log_mean: f64,
    pub bdsir_n_log_sd: f64,
    pub bdsir_root_age_prior_rate: f64,
    pub bdsir_slide_sigma: f64,
    pub w_bdsir_r0_slide: f64,
    pub w_bdsir_delta_slide: f64,
    pub w_bdsir_s_slide: f64,
    pub w_bdsir_n_slide: f64,
    pub phydyn_r0: f64,
    pub phydyn_gamma: f64,
    pub phydyn_origin: f64,
    pub phydyn_n: f64,
    pub sample_phydyn: bool,
    pub sample_phydyn_n: bool,
    pub phydyn_substeps: i64,
    pub phydyn_r0_log_mean: f64,
    pub phydyn_r0_log_sd: f64,
    pub phydyn_gamma_prior_rate: f64,
    pub phydyn_origin_prior_rate: f64,
    pub phydyn_n_log_mean: f64,
    pub phydyn_n_log_sd: f64,
    pub phydyn_slide_sigma: f64,
    pub w_phydyn_r0_slide: f64,
    pub w_phydyn_gamma_slide: f64,
    pub w_phydyn_origin_slide: f64,
    pub w_phydyn_n_slide: f64,
    pub epiinf_re: f64,
    pub epiinf_delta: f64,
    pub epiinf_s: f64,
    pub sample_epiinf: bool,
    pub epiinf_rho: f64,
    pub epiinf_condition_on_sampling: bool,
    pub epiinf_substeps: i64,
    pub epiinf_re_log_mean: f64,
    pub epiinf_re_log_sd: f64,
    pub epiinf_delta_prior_rate: f64,
    pub epiinf_root_age_prior_rate: f64,
    pub epiinf_slide_sigma: f64,
    pub w_epiinf_re_slide: f64,
    pub w_epiinf_delta_slide: f64,
    pub w_epiinf_s_slide: f64,
    pub sample_bdmm: bool,
    pub bdmm_k: usize,
    pub bdmm_intervals: usize,
    pub bdmm_change_times: Vec<f64>,
    pub bdmm_re: Vec<f64>,
    pub bdmm_delta: Vec<f64>,
    pub bdmm_s: Vec<f64>,
    pub bdmm_migration: Vec<f64>,
    pub bdmm_origin_freq: Vec<f64>,
    pub bdmm_rho: Vec<f64>,
    pub bdmm_condition_on_sampling: bool,
    pub bdmm_re_log_mean: f64,
    pub bdmm_re_log_sd: f64,
    pub bdmm_delta_prior_rate: f64,
    pub bdmm_mig_prior_rate: f64,
    pub bdmm_root_age_prior_rate: f64,
    pub bdmm_origin_freq_alpha: f64,
    pub bdmm_skyline_delta: bool,
    pub bdmm_skyline_s: bool,
    pub bdmm_skyline_mig: bool,
    pub bdmm_slide_sigma: f64,
    pub bdmm_mig_sigma: f64,
    pub bdmm_origin_freq_conc: f64,
    pub sample_bdmm_origin_freq: bool,
    pub bdmm_leaf_types: FxHashMap<Node, usize>,
    pub w_bdmm_re_slide: f64,
    pub w_bdmm_delta_slide: f64,
    pub w_bdmm_s_slide: f64,
    pub w_bdmm_mig_slide: f64,
    pub w_bdmm_origin_freq_slide: f64,
    /// mig-slide (op 52) acceptance window (proposed, accepted) — adapts bdmm_mig_sigma at iter 99 (the
    /// PositiveVectorSlide has NO isBurnIn guard, unlike the scalar slides). Runtime state, not wired.
    pub bdmm_mig_win: (u64, u64),
    // --- MASCO / MASCOT structured coalescent ---
    pub mascot_k: usize,
    pub mascot_ne: Vec<f64>,
    pub mascot_migration: Vec<f64>,
    pub mascot_intervals: usize,
    pub mascot_change_times: Vec<f64>,
    pub mascot_leaf_demes: FxHashMap<Node, usize>,
    pub mascot_ne_hyper_rate: f64,
    pub mascot_mig_prior_rate: f64,
    pub mascot_nsub: usize,
    pub mascot_ne_sigma: f64,
    pub mascot_mig_sigma: f64,
    pub w_mascot_ne_slide: f64,
    pub w_mascot_mig_slide: f64,
    /// NeSlide (op 57) / migSlide (op 58) acceptance windows (proposed, accepted) — BOTH adapt their
    /// sigma at iter 99 (no isBurnIn guard, clamp max 10). Runtime state, not wired.
    pub mascot_ne_win: (u64, u64),
    pub mascot_mig_win: (u64, u64),
    pub w_time_valid_slide: f64,
    pub w_time_valid_slide_mtm: f64,
    pub slide_reach: f64,
    pub pendant_tries: usize,
}

pub fn parse_mode2_json(s: &str) -> Option<Mode2State> {
    if s.is_empty() {
        return None;
    }
    let w: Mode2Wire = serde_json::from_str(s).ok()?;
    let mut node_times = FxHashMap::default();
    for &(n, t) in &w.node_times {
        node_times.insert(n, t);
    }
    let mut clock_rates = FxHashMap::default();
    for &(a, b, rate) in &w.clock_rates {
        clock_rates.insert(make_branch_key(a, b), rate);
    }
    // Reproduce TS runMCMC's setup-time refusal (ts/mcmc-runner.ts ~4146): timeValidSlide/-Mtm require a
    // UCLN clock (only uclnClockTerm carries clockHyper; strictClockTerm does not).  TS THROWS when a
    // dated-topology weight is set without UCLN; the engine must refuse the same config (not silently zero
    // the weight and run a differently-weighted chain).  Unreachable via the CLI (which refuses it) but a
    // faithful-port guard, matching the §27c non-reversible-Q release-gate pattern.
    if !w.ucln && (w.w_time_valid_slide > 0.0 || w.w_time_valid_slide_mtm > 0.0) {
        panic!("timeValidSlide/timeValidSlideMtm require a UCLN clock (uclnClockTerm); got a strict clock — refuse (matches TS runMCMC)");
    }
    Some(Mode2State {
        root: w.root,
        tree_prior_kind: w.tree_prior_kind,
        node_times,
        clock_rates,
        ne: w.ne,
        sample_ne: w.sample_ne,
        ne_hyper_rate: w.ne_hyper_rate,
        clock_log_mean: w.clock_log_mean,
        clock_log_sd: w.clock_log_sd,
        w_node_height: w.w_node_height,
        w_times_scaling: w.w_times_scaling,
        w_root_height: w.w_root_height,
        w_up_down: w.w_up_down,
        w_ne_gibbs: w.w_ne_gibbs,
        time_log_scale_bound: w.time_log_scale_bound,
        ud_log_scale_bound: w.ud_log_scale_bound,
        ucln: w.ucln,
        clock_rate_log_scale_bound: w.clock_rate_log_scale_bound,
        w_clock_rate_slide: w.w_clock_rate_slide,
        w_clock_rate_swap: w.w_clock_rate_swap,
        yule_lambda: w.yule_lambda,
        sample_yule_lambda: w.sample_yule_lambda,
        yule_lambda_prior_rate: w.yule_lambda_prior_rate,
        yule_root_age_prior_rate: w.yule_root_age_prior_rate,
        w_yule_lambda_gibbs: w.w_yule_lambda_gibbs,
        growth_ne0: w.growth_ne0,
        growth_rate: w.growth_rate,
        sample_growth: w.sample_growth,
        growth_ne_hyper_rate: w.growth_ne_hyper_rate,
        growth_rate_sd: w.growth_rate_sd,
        growth_slide_sigma: w.growth_slide_sigma,
        w_growth_ne0_gibbs: w.w_growth_ne0_gibbs,
        w_growth_rate_slide: w.w_growth_rate_slide,
        growth_n0: w.growth_n0,
        growth_k: w.growth_k,
        growth_n0_hyper_rate: w.growth_n0_hyper_rate,
        growth_k_hyper_rate: w.growth_k_hyper_rate,
        w_growth_n0_slide: w.w_growth_n0_slide,
        w_growth_k_slide: w.w_growth_k_slide,
        bd_diversification: w.bd_diversification,
        bd_turnover: w.bd_turnover,
        sample_bd: w.sample_bd,
        bd_diversification_prior_rate: w.bd_diversification_prior_rate,
        bd_rho: w.bd_rho,
        bd_condition_on_survival: w.bd_condition_on_survival,
        bd_root_age_prior_rate: w.bd_root_age_prior_rate,
        bd_slide_sigma: w.bd_slide_sigma,
        w_bd_diversification_slide: w.w_bd_diversification_slide,
        w_bd_turnover_slide: w.w_bd_turnover_slide,
        fbd_serial_rate: w.fbd_serial_rate,
        sample_fbd: w.sample_fbd,
        fbd_serial_rate_prior_rate: w.fbd_serial_rate_prior_rate,
        fbd_condition_on_sampling: w.fbd_condition_on_sampling,
        w_fbd_serial_rate_slide: w.w_fbd_serial_rate_slide,
        fbd_removal_prob: w.fbd_removal_prob,
        w_fbd_sa_toggle: w.w_fbd_sa_toggle,
        sampled_ancestors: w.fbd_sampled_ancestors.iter().copied().collect(),
        tip_date_specs: w
            .tip_date_specs
            .iter()
            .map(|s| TipDateSpec {
                node: s.node,
                family: if s.kind == "uniform" {
                    LeafAgeFamily::Uniform { lo: s.lo, hi: s.hi }
                } else {
                    LeafAgeFamily::Normal { mean: s.mean, sd: s.sd }
                },
            })
            .collect(),
        tip_date_window_scale: w.tip_date_window_scale,
        w_tip_date_slide: w.w_tip_date_slide,
        calibration_specs: w
            .calibration_specs
            .iter()
            .map(|c| CalibrationSpec {
                taxa: c.taxa.clone(),
                offset: c.offset,
                family: match c.kind.as_str() {
                    "lognormal" => CalibrationFamily::Lognormal { log_mean: c.log_mean, log_sd: c.log_sd },
                    "exponential" => CalibrationFamily::Exponential { mean: c.mean },
                    "gamma" => CalibrationFamily::Gamma { shape: c.shape, rate: c.rate },
                    "uniform" => CalibrationFamily::Uniform { width: c.width },
                    _ => CalibrationFamily::Normal { mean: c.mean, sd: c.sd },
                },
                hd_correction: c.hd_correction,
                is_root: c.is_root,
            })
            .collect(),
        monophyly_clades: w.monophyly_clades,
        bdsky_re: w.bdsky_re,
        bdsky_delta: w.bdsky_delta,
        bdsky_s: w.bdsky_s,
        sample_bdsky: w.sample_bdsky,
        bdsky_rho: w.bdsky_rho,
        bdsky_condition_on_sampling: w.bdsky_condition_on_sampling,
        bdsky_change_times: w.bdsky_change_times,
        bdsky_re_log_mean: w.bdsky_re_log_mean,
        bdsky_re_log_sd: w.bdsky_re_log_sd,
        bdsky_delta_prior_rate: w.bdsky_delta_prior_rate,
        bdsky_root_age_prior_rate: w.bdsky_root_age_prior_rate,
        bdsky_slide_sigma: w.bdsky_slide_sigma,
        w_bdsky_re_slide: w.w_bdsky_re_slide,
        w_bdsky_delta_slide: w.w_bdsky_delta_slide,
        w_bdsky_s_slide: w.w_bdsky_s_slide,
        bdsir_r0: w.bdsir_r0,
        bdsir_delta: w.bdsir_delta,
        bdsir_s: w.bdsir_s,
        bdsir_n: w.bdsir_n,
        sample_bdsir: w.sample_bdsir,
        sample_bdsir_n: w.sample_bdsir_n,
        bdsir_intervals: w.bdsir_intervals,
        bdsir_rho: w.bdsir_rho,
        bdsir_condition_on_sampling: w.bdsir_condition_on_sampling,
        bdsir_substeps: w.bdsir_substeps,
        bdsir_r0_log_mean: w.bdsir_r0_log_mean,
        bdsir_r0_log_sd: w.bdsir_r0_log_sd,
        bdsir_delta_prior_rate: w.bdsir_delta_prior_rate,
        bdsir_n_log_mean: w.bdsir_n_log_mean,
        bdsir_n_log_sd: w.bdsir_n_log_sd,
        bdsir_root_age_prior_rate: w.bdsir_root_age_prior_rate,
        bdsir_slide_sigma: w.bdsir_slide_sigma,
        w_bdsir_r0_slide: w.w_bdsir_r0_slide,
        w_bdsir_delta_slide: w.w_bdsir_delta_slide,
        w_bdsir_s_slide: w.w_bdsir_s_slide,
        w_bdsir_n_slide: w.w_bdsir_n_slide,
        phydyn_r0: w.phydyn_r0,
        phydyn_gamma: w.phydyn_gamma,
        phydyn_origin: w.phydyn_origin,
        phydyn_n: w.phydyn_n,
        sample_phydyn: w.sample_phydyn,
        sample_phydyn_n: w.sample_phydyn_n,
        phydyn_substeps: w.phydyn_substeps,
        phydyn_r0_log_mean: w.phydyn_r0_log_mean,
        phydyn_r0_log_sd: w.phydyn_r0_log_sd,
        phydyn_gamma_prior_rate: w.phydyn_gamma_prior_rate,
        phydyn_origin_prior_rate: w.phydyn_origin_prior_rate,
        phydyn_n_log_mean: w.phydyn_n_log_mean,
        phydyn_n_log_sd: w.phydyn_n_log_sd,
        phydyn_slide_sigma: w.phydyn_slide_sigma,
        w_phydyn_r0_slide: w.w_phydyn_r0_slide,
        w_phydyn_gamma_slide: w.w_phydyn_gamma_slide,
        w_phydyn_origin_slide: w.w_phydyn_origin_slide,
        w_phydyn_n_slide: w.w_phydyn_n_slide,
        epiinf_re: w.epiinf_re,
        epiinf_delta: w.epiinf_delta,
        epiinf_s: w.epiinf_s,
        sample_epiinf: w.sample_epiinf,
        epiinf_rho: w.epiinf_rho,
        epiinf_condition_on_sampling: w.epiinf_condition_on_sampling,
        epiinf_substeps: w.epiinf_substeps,
        epiinf_re_log_mean: w.epiinf_re_log_mean,
        epiinf_re_log_sd: w.epiinf_re_log_sd,
        epiinf_delta_prior_rate: w.epiinf_delta_prior_rate,
        epiinf_root_age_prior_rate: w.epiinf_root_age_prior_rate,
        epiinf_slide_sigma: w.epiinf_slide_sigma,
        w_epiinf_re_slide: w.w_epiinf_re_slide,
        w_epiinf_delta_slide: w.w_epiinf_delta_slide,
        w_epiinf_s_slide: w.w_epiinf_s_slide,
        sample_bdmm: w.sample_bdmm,
        bdmm_k: w.bdmm_k,
        bdmm_intervals: w.bdmm_intervals,
        bdmm_change_times: w.bdmm_change_times.clone(),
        bdmm_re: w.bdmm_re.clone(),
        bdmm_delta: w.bdmm_delta.clone(),
        bdmm_s: w.bdmm_s.clone(),
        bdmm_migration: w.bdmm_migration.clone(),
        bdmm_origin_freq: w.bdmm_origin_freq.clone(),
        bdmm_rho: w.bdmm_rho.clone(),
        bdmm_condition_on_sampling: w.bdmm_condition_on_sampling,
        bdmm_re_log_mean: w.bdmm_re_log_mean,
        bdmm_re_log_sd: w.bdmm_re_log_sd,
        bdmm_delta_prior_rate: w.bdmm_delta_prior_rate,
        bdmm_mig_prior_rate: w.bdmm_mig_prior_rate,
        bdmm_root_age_prior_rate: w.bdmm_root_age_prior_rate,
        bdmm_origin_freq_alpha: w.bdmm_origin_freq_alpha,
        bdmm_skyline_delta: w.bdmm_skyline_delta,
        bdmm_skyline_s: w.bdmm_skyline_s,
        bdmm_skyline_mig: w.bdmm_skyline_mig,
        bdmm_slide_sigma: w.bdmm_slide_sigma,
        bdmm_mig_sigma: w.bdmm_mig_sigma,
        bdmm_origin_freq_conc: w.bdmm_origin_freq_conc,
        sample_bdmm_origin_freq: w.sample_bdmm_origin_freq,
        bdmm_leaf_types: w.bdmm_leaf_types.iter().map(|&(n, ty)| (n, ty as usize)).collect(),
        w_bdmm_re_slide: w.w_bdmm_re_slide,
        w_bdmm_delta_slide: w.w_bdmm_delta_slide,
        w_bdmm_s_slide: w.w_bdmm_s_slide,
        w_bdmm_mig_slide: w.w_bdmm_mig_slide,
        w_bdmm_origin_freq_slide: w.w_bdmm_origin_freq_slide,
        bdmm_mig_win: (0, 0),
        mascot_k: w.mascot_k,
        mascot_ne: w.mascot_ne,
        mascot_migration: w.mascot_migration,
        mascot_intervals: w.mascot_intervals,
        mascot_change_times: w.mascot_change_times,
        mascot_leaf_demes: w.mascot_leaf_demes.iter().map(|&(n, d)| (n, d as usize)).collect(),
        mascot_ne_hyper_rate: w.mascot_ne_hyper_rate,
        mascot_mig_prior_rate: w.mascot_mig_prior_rate,
        mascot_nsub: w.mascot_nsub,
        mascot_ne_sigma: w.mascot_ne_sigma,
        mascot_mig_sigma: w.mascot_mig_sigma,
        w_mascot_ne_slide: w.w_mascot_ne_slide,
        w_mascot_mig_slide: w.w_mascot_mig_slide,
        mascot_ne_win: (0, 0),
        mascot_mig_win: (0, 0),
        w_time_valid_slide: w.w_time_valid_slide,
        w_time_valid_slide_mtm: w.w_time_valid_slide_mtm,
        slide_reach: w.slide_reach,
        pendant_tries: w.pendant_tries,
    })
}

/// Port of `ts/tree-state.ts deriveBranchLengths`: `B_n = clockRate_n·(t_parent − t_n)`
/// for every non-root node, keyed by the canonical parent-edge `BranchKey`. The parent
/// orientation comes from the EXPLICIT `root` (NOT `canonical_root`).
fn derive_branch_lengths_into(
    node_times: &FxHashMap<Node, f64>,
    clock_rates: &FxHashMap<BranchKey, f64>,
    tree: &Tree,
    root: Node,
    out: &mut FxHashMap<BranchKey, f64>,
) {
    let dir = directed_topology(tree, root);
    out.clear();
    for &n in get_tree_nodes(tree).iter() {
        if n == root {
            continue;
        }
        let p = *dir.parent.get(&n).expect("deriveBranchLengths: non-root node has no parent");
        let bk = make_branch_key(n, p);
        let rate = *clock_rates.get(&bk).unwrap_or(&0.0);
        let tp = *node_times.get(&p).unwrap_or(&0.0);
        let tn = *node_times.get(&n).unwrap_or(&0.0);
        out.insert(bk, rate * (tp - tn));
    }
}

/// One merged-coalescent interval: `k` lineages coexist over `[a, b]`, width `w = b − a ≥ 0`.
struct CoalIv {
    k: i64,
    a: f64,
    b: f64,
    w: f64,
}

/// Port of `ts/timetree/coalescent.ts coalescentIntervalList` — the heterochronous merged
/// sampling+coalescence timeline as a per-interval list, in EXACT event order (bit-identity-
/// critical). Leaf (degree ≤ 1) = sampling(+1), internal = coalescence(−1); sort by (age asc,
/// then delta desc); `prev = events[0].age`; push `{k,a=prev,b=age,w}` only when `age > prev`;
/// then `k += delta`, `prev = age`. Returns `(N leaves, internal ages ASCENDING, intervals)`.
/// The SHARED backbone of the constant-Ne coalescent (`S = Σ C(k,2)·w`) AND the growth coalescent
/// (`Σ C(k,2)·∫dt/Ne`) — both walk the SAME intervals in the SAME order, so the growth `g → 0`
/// reduction is bit-identical to constant-Ne.
fn coalescent_interval_list(
    tree: &Tree,
    node_times: &FxHashMap<Node, f64>,
) -> (usize, Vec<f64>, Vec<CoalIv>) {
    let mut n_leaves = 0usize;
    let mut internal_ages: Vec<f64> = Vec::new();
    let mut events: Vec<(f64, i32)> = Vec::new();
    for &node in get_tree_nodes(tree).iter() {
        let t = *node_times.get(&node).expect("coalescent: missing age for node");
        if degree(node, tree) <= 1 {
            n_leaves += 1;
            events.push((t, 1)); // leaf = sampling
        } else {
            internal_ages.push(t);
            events.push((t, -1)); // internal = coalescence
        }
    }
    internal_ages.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    // Stable sort (JS Array.sort is stable) by age asc, then delta desc (+1 before −1 at ties).
    events.sort_by(|a, b| {
        a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal).then(b.1.cmp(&a.1))
    });
    let mut intervals: Vec<CoalIv> = Vec::new();
    let mut k: i64 = 0;
    let mut prev = if events.is_empty() { 0.0 } else { events[0].0 };
    for &(age, delta) in &events {
        if age > prev {
            intervals.push(CoalIv { k, a: prev, b: age, w: age - prev });
        }
        k += delta as i64;
        prev = age;
    }
    (n_leaves, internal_ages, intervals)
}

/// Port of `coalescentIntervals`: `(N leaves, S = Σ_i C(k_i,2)·w_i)`. Delegates to
/// `coalescent_interval_list` and sums `S` over the returned intervals in event order — the SAME
/// `+= C(k,2)·w` sequence as the prior inline walk, so `S` is bit-identical (matching TS's own
/// delegation refactor, which kept `S` Object.is-identical).
fn coalescent_intervals(tree: &Tree, node_times: &FxHashMap<Node, f64>) -> (usize, f64) {
    let (n_leaves, _internal, intervals) = coalescent_interval_list(tree, node_times);
    let mut s = 0.0f64;
    for iv in &intervals {
        let kk = iv.k as f64;
        s += kk * (kk - 1.0) / 2.0 * iv.w; // C(k,2)·w
    }
    (n_leaves, s)
}

/// Port of `coalescentLogDensityFromS`: `−(N−1)·ln(Ne) − S/Ne`, `−∞` guards on Ne≤0 / S<0.
fn coalescent_log_density(n: usize, ne: f64, s: f64) -> f64 {
    if !(ne > 0.0) || !ne.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(s >= 0.0) || !s.is_finite() {
        return f64::NEG_INFINITY;
    }
    -(n as f64 - 1.0) * ne.dln() - s / ne
}

/// Port of `neHyperLogPrior`: `1/Ne ~ Exp(rate)` (Jacobian 1/Ne²): `ln(rate) − rate/Ne − 2·ln(Ne)`.
fn ne_hyper_log_prior(ne: f64, rate: f64) -> f64 {
    if !(ne > 0.0) || !ne.is_finite() {
        return f64::NEG_INFINITY;
    }
    rate.dln() - rate / ne - 2.0 * ne.dln()
}

/// Port of `ts/timetree/yule.ts yuleTreeStats`: N = #leaves (degree ≤ 1), treeLen = Σ_branches
/// |t_i − t_j| summed in ASCENDING BranchKey order (ledger reproducibility — the f64 sum is
/// order-dependent), rootAge = max node time.  A negative branch duration surfaces via the abs()
/// (still ≥ 0); TS's NaN-guard is subsumed by `yule_log_density`'s finiteness checks.
fn yule_tree_stats(tree: &Tree, node_times: &FxHashMap<Node, f64>) -> (usize, f64, f64) {
    let mut n = 0usize;
    let mut root_age = 0.0f64;
    // Leaf count + root age: membership/max only ⇒ enumeration order irrelevant.
    for &node in get_tree_nodes(tree).iter() {
        if degree(node, tree) <= 1 {
            n += 1;
        }
        let t = *node_times.get(&node).expect("yule: missing age for node");
        if t > root_age {
            root_age = t;
        }
    }
    // treeLen: ascending-BranchKey sum, matching TS `[...tree].sort((a,b)=>a−b)`.
    let mut keys: Vec<BranchKey> = tree.iter().copied().collect();
    keys.sort_unstable();
    let mut tree_len = 0.0f64;
    for bk in keys {
        let (i, j) = parse_branch(bk);
        let ti = *node_times.get(&i).expect("yule: missing age for node");
        let tj = *node_times.get(&j).expect("yule: missing age for node");
        tree_len += (ti - tj).abs();
    }
    (n, tree_len, root_age)
}

/// Port of `yuleLogDensity`: `(N−2)·ln(λ) − λ·treeLen` (data part, no hyperpriors).
fn yule_log_density(n: usize, tree_len: f64, lambda: f64) -> f64 {
    if !(lambda > 0.0) || !lambda.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(tree_len >= 0.0) || !tree_len.is_finite() {
        return f64::NEG_INFINITY;
    }
    (n as f64 - 2.0) * lambda.dln() - lambda * tree_len
}

/// Port of `rootAgeLogPrior`: `t_root ~ Exp(rate)` = `ln(rate) − rate·rootAge`.
fn root_age_log_prior(root_age: f64, rate: f64) -> f64 {
    if !(root_age >= 0.0) || !root_age.is_finite() {
        return f64::NEG_INFINITY;
    }
    rate.dln() - rate * root_age
}

/// Port of `lambdaLogPrior`: `λ ~ Exp(rate)` = `ln(rate) − rate·λ`.
fn yule_lambda_log_prior(lambda: f64, rate: f64) -> f64 {
    if !(lambda > 0.0) || !lambda.is_finite() {
        return f64::NEG_INFINITY;
    }
    rate.dln() - rate * lambda
}

/// `|g|` below this uses the exact `g → 0` limit — port of `ts/timetree/growth-coalescent.ts G_EPS`.
const GROWTH_G_EPS: f64 = 1e-8;

/// Port of `expGrowthB`: `B(g) = Σ_i C(k_i,2)·(e^{g·b_i} − e^{g·a_i})/g` over the merged-coalescent
/// intervals (the `1/Ne0` factor pulled out).  At `g = 0` (⇒ term = w_i), `B(0) = Σ C(k_i,2)·w_i = S`
/// walked in the SAME order as `coalescent_intervals`'s S ⇒ the `g → 0` density is bit-identical.
fn exp_growth_b(intervals: &[CoalIv], g: f64) -> f64 {
    let mut b = 0.0f64;
    let small_g = g.abs() < GROWTH_G_EPS;
    for iv in intervals {
        let kk = iv.k as f64;
        let c_choose_2 = kk * (kk - 1.0) / 2.0;
        let term = if small_g { iv.w } else { ((g * iv.b).dexp() - (g * iv.a).dexp()) / g };
        b += c_choose_2 * term;
    }
    b
}

/// Port of `growthCoalescentExpLogDensity` (data part, no hyperpriors): `−B(g)/Ne0 − (N−1)·ln(Ne0)
/// + g·Σ_j internalAge_j` (internal ages ASCENDING).  Terminal non-finite → −∞ clamp.
fn growth_coalescent_exp_log_density(
    intervals: &[CoalIv],
    internal_ages_asc: &[f64],
    n: usize,
    ne0: f64,
    g: f64,
) -> f64 {
    if !(ne0 > 0.0) || !ne0.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !g.is_finite() {
        return f64::NEG_INFINITY;
    }
    let b = exp_growth_b(intervals, g);
    let mut sum_internal_ages = 0.0f64;
    for &t in internal_ages_asc {
        sum_internal_ages += t;
    }
    let lp = -b / ne0 - (n as f64 - 1.0) * ne0.dln() + g * sum_internal_ages;
    if !lp.is_finite() {
        return f64::NEG_INFINITY;
    }
    lp
}

/// Port of `growthRateLogPrior`: `g ~ Normal(0, σ_g)` = `−0.5·ln(2π·σ_g²) − g²/(2σ_g²)`.
fn growth_rate_log_prior(g: f64, sigma_g: f64) -> f64 {
    if !g.is_finite() {
        return f64::NEG_INFINITY;
    }
    -0.5 * (2.0 * std::f64::consts::PI * sigma_g * sigma_g).dln() - (g * g) / (2.0 * sigma_g * sigma_g)
}

/// Port of `logisticIntervalIntegral` (`∫_a^b dt/Ne`, `Ne(t) = K/(1 + q·e^{−g·t})`, `q = (K−N0)/N0`)
/// in the numerically-STABLE `expm1` form: `|g| < G_EPS → (b−a)/N0`; else
/// `(1/K)·[dTau − q·e^{−g·a}·expm1(−g·dTau)/g]`, `dTau = b − a`.  det-math throughout.
fn logistic_interval_integral(a: f64, b: f64, n0: f64, k: f64, g: f64) -> f64 {
    if g.abs() < GROWTH_G_EPS {
        return (b - a) / n0;
    }
    let q = (k - n0) / n0;
    let d_tau = b - a;
    (1.0 / k) * (d_tau - q * (-g * a).dexp() * (-g * d_tau).dexp_m1() / g)
}

/// Port of `growthCoalescentLogisticLogDensity` (data part, no hyperpriors):
/// `−Σ_i C(k_i,2)·logisticIntervalIntegral(a_i,b_i,N0,K,g) − Σ_j ln Ne(age_j)`, `Ne(age) =
/// K/(1 + q·e^{−g·age})`, `q = (K−N0)/N0`.  Guards N0>0, K>0, finite g, denom>0, NeAge>0; terminal −∞ clamp.
fn growth_coalescent_logistic_log_density(
    intervals: &[CoalIv],
    internal_ages_asc: &[f64],
    n0: f64,
    k: f64,
    g: f64,
) -> f64 {
    if !(n0 > 0.0) || !n0.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(k > 0.0) || !k.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !g.is_finite() {
        return f64::NEG_INFINITY;
    }
    let q = (k - n0) / n0;
    let mut lp = 0.0f64;
    for iv in intervals {
        let kk = iv.k as f64;
        lp -= kk * (kk - 1.0) / 2.0 * logistic_interval_integral(iv.a, iv.b, n0, k, g);
    }
    for &age in internal_ages_asc {
        let denom = 1.0 + q * (-g * age).dexp();
        if !(denom > 0.0) {
            return f64::NEG_INFINITY;
        }
        let ne_age = k / denom;
        if !(ne_age > 0.0) || !ne_age.is_finite() {
            return f64::NEG_INFINITY;
        }
        lp -= ne_age.dln();
    }
    if !lp.is_finite() {
        return f64::NEG_INFINITY;
    }
    lp
}

/// Port of `bdDenominator`: `D(t) = ρλ − ((1−ρ)λ + μ)·e^{−r·t}`, `r = λ − μ` (= `λ − μ e^{−rt}` at ρ=1).
fn bd_denominator(age: f64, lambda: f64, mu: f64, rho: f64) -> f64 {
    let r = lambda - mu;
    let lam_d = rho * lambda;
    let mu_d = (1.0 - rho) * lambda + mu;
    lam_d - mu_d * (-r * age).dexp()
}

/// Port of `bdP0`: `p_0(t) = μ·(1 − e^{−r·t}) / D(t)` (extinction/non-sampling by the present).
fn bd_p0(age: f64, lambda: f64, mu: f64, rho: f64) -> f64 {
    let r = lambda - mu;
    (mu * (1.0 - (-r * age).dexp())) / bd_denominator(age, lambda, mu, rho)
}

/// Port of `bdLogP1`: `2·ln(r) − r·t − 2·ln(D(t))`; −∞ on r≤0 or a non-positive/non-finite denominator.
fn bd_log_p1(age: f64, lambda: f64, mu: f64, rho: f64) -> f64 {
    let r = lambda - mu;
    if !(r > 0.0) {
        return f64::NEG_INFINITY;
    }
    let den = bd_denominator(age, lambda, mu, rho);
    if !(den > 0.0) || !den.is_finite() {
        return f64::NEG_INFINITY;
    }
    2.0 * r.dln() - r * age - 2.0 * den.dln()
}

/// Port of `birthDeathLogDensity` (`\eqref{eq:bddensity}`, no hyperpriors): `N·ln ρ + (N−1)·ln λ +
/// Σ_j bdLogP1(t_j) + bdLogP1(rootAge) [− 2·ln(1 − p_0(rootAge)) if conditioning on survival]`.
fn birth_death_log_density(
    internal_ages_asc: &[f64],
    n: usize,
    lambda: f64,
    mu: f64,
    rho: f64,
    condition_on_survival: bool,
) -> f64 {
    if !(lambda > 0.0) || !lambda.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(mu >= 0.0) || !(mu < lambda) || !mu.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(rho > 0.0) || !(rho <= 1.0) || !rho.is_finite() {
        return f64::NEG_INFINITY;
    }
    let n_internal = internal_ages_asc.len();
    if n_internal < 1 || n < 2 {
        return f64::NEG_INFINITY;
    }
    let root_age = internal_ages_asc[n_internal - 1];
    let mut lp = (n as f64) * rho.dln() + (n as f64 - 1.0) * lambda.dln();
    for &t in internal_ages_asc {
        if !(t >= 0.0) || !t.is_finite() {
            return f64::NEG_INFINITY;
        }
        lp += bd_log_p1(t, lambda, mu, rho);
    }
    lp += bd_log_p1(root_age, lambda, mu, rho); // the root's extra factor (the "2·" on t_1)
    if condition_on_survival {
        let one_minus_p0 = 1.0 - bd_p0(root_age, lambda, mu, rho);
        if !(one_minus_p0 > 0.0) {
            return f64::NEG_INFINITY;
        }
        lp -= 2.0 * one_minus_p0.dln();
    }
    lp
}

/// Port of `lambdaMuFromDiversificationTurnover`: `(d, ε) → (λ = d/(1−ε), μ = εd/(1−ε))`.
fn lambda_mu_from_diversification_turnover(d: f64, eps: f64) -> (f64, f64) {
    (d / (1.0 - eps), (eps * d) / (1.0 - eps))
}

/// A tip with age ≤ this is EXTANT (age 0, ρ-sampled); above it is SERIAL (dated) — port of
/// `ts/timetree/fbd.ts EXTANT_AGE_TOL`.
const FBD_EXTANT_AGE_TOL: f64 = 1e-9;

/// Port of `fbdC1C2`: `c1 = √((λ−μ−ψ)² + 4λψ)`, `c2 = −(λ−μ−2λρ−ψ)/c1`.
fn fbd_c1_c2(lambda: f64, mu: f64, psi: f64, rho: f64) -> (f64, f64) {
    let c1 = ((lambda - mu - psi) * (lambda - mu - psi) + 4.0 * lambda * psi).sqrt();
    let c2 = -(lambda - mu - 2.0 * lambda * rho - psi) / c1;
    (c1, c2)
}

/// Port of `fbdE`: `E(τ)` = no-sampled-descendant probability (`E(0)=1−ρ`).
fn fbd_e(age: f64, lambda: f64, mu: f64, psi: f64, rho: f64) -> f64 {
    let (c1, c2) = fbd_c1_c2(lambda, mu, psi, rho);
    let e = (-c1 * age).dexp();
    let num = e * (1.0 - c2) - (1.0 + c2);
    let den = e * (1.0 - c2) + (1.0 + c2);
    ((lambda + mu + psi) + c1 * (num / den)) / (2.0 * lambda)
}

/// Port of `fbdLogQ`: `ln 4 − c1·τ − 2·ln D(τ)`, `D(τ) = e^{−c1τ}(1−c2)+(1+c2)`; −∞ on c1≤0 or D≤0.
fn fbd_log_q(age: f64, lambda: f64, mu: f64, psi: f64, rho: f64) -> f64 {
    let (c1, c2) = fbd_c1_c2(lambda, mu, psi, rho);
    if !(c1 > 0.0) {
        return f64::NEG_INFINITY;
    }
    let den = (-c1 * age).dexp() * (1.0 - c2) + (1.0 + c2);
    if !(den > 0.0) || !den.is_finite() {
        return f64::NEG_INFINITY;
    }
    (4.0f64).dln() - c1 * age - 2.0 * den.dln()
}

/// Port of `fbdLogDensity` (`\eqref{eq:fbddensity}`, removal r=1, no hyperpriors): `[nExtant·lnρ] +
/// (N−1)·lnλ + [nSerial·lnψ] + Σ_j fbdLogQ(t_j) + fbdLogQ(rootAge) − Σ_k fbdLogQ(y_k) [− ln(1−E(rootAge))]`.
fn fbd_log_density(
    internal_ages_asc: &[f64],
    serial_tip_ages: &[f64],
    n_extant: usize,
    lambda: f64,
    mu: f64,
    psi: f64,
    rho: f64,
    condition_on_sampling: bool,
) -> f64 {
    if !(lambda > 0.0) || !lambda.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(mu >= 0.0) || !mu.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(psi >= 0.0) || !psi.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(rho > 0.0) || !(rho <= 1.0) || !rho.is_finite() {
        return f64::NEG_INFINITY;
    }
    let n_internal = internal_ages_asc.len();
    let n_serial = serial_tip_ages.len();
    let n = n_extant + n_serial;
    if n_internal < 1 || n < 2 {
        return f64::NEG_INFINITY;
    }
    if n_internal != n - 1 {
        return f64::NEG_INFINITY;
    }
    let root_age = internal_ages_asc[n_internal - 1];
    let mut lp = (if n_extant > 0 { n_extant as f64 * rho.dln() } else { 0.0 })
        + (n as f64 - 1.0) * lambda.dln()
        + (if n_serial > 0 { n_serial as f64 * psi.dln() } else { 0.0 });
    for &t in internal_ages_asc {
        if !(t >= 0.0) || !t.is_finite() {
            return f64::NEG_INFINITY;
        }
        let lq = fbd_log_q(t, lambda, mu, psi, rho);
        if lq == f64::NEG_INFINITY {
            return f64::NEG_INFINITY;
        }
        lp += lq;
    }
    lp += fbd_log_q(root_age, lambda, mu, psi, rho); // the origin's extra q(t_root)
    for &y in serial_tip_ages {
        if !(y > 0.0) || !y.is_finite() {
            return f64::NEG_INFINITY;
        }
        let lq = fbd_log_q(y, lambda, mu, psi, rho);
        if lq == f64::NEG_INFINITY {
            return f64::NEG_INFINITY;
        }
        lp -= lq;
    }
    if condition_on_sampling {
        let one_minus_e = 1.0 - fbd_e(root_age, lambda, mu, psi, rho);
        if !(one_minus_e > 0.0) {
            return f64::NEG_INFINITY;
        }
        lp -= one_minus_e.dln();
    }
    lp
}

/// Port of `fbdTreeStats`: tips (degree ≤ 1) split EXTANT (age ≤ tol) / SERIAL (age > tol);
/// internal ages ascending; rootAge = last.  Returns (nExtant, serialTipAges, internalAgesAsc).
fn fbd_tree_stats(tree: &Tree, node_times: &FxHashMap<Node, f64>) -> (usize, Vec<f64>, Vec<f64>) {
    let mut internal_ages: Vec<f64> = Vec::new();
    let mut serial_tip_ages: Vec<f64> = Vec::new();
    let mut n_extant = 0usize;
    // serial_tip_ages is summed UNSORTED in fbd_log_density, so it must be built in the SAME node
    // order TS uses — ASCENDING node-id (TS GetTreeNodes sorts), NOT get_tree_nodes hash order
    // (else the Σ log q(y) sum diverges by f64 association).  n_extant + the age-sorted internal_ages
    // are order-independent, but the node iteration is canonicalised once for the serial tips.
    let mut nodes: Vec<Node> = get_tree_nodes(tree).into_iter().collect();
    nodes.sort_unstable();
    for &node in &nodes {
        let t = *node_times.get(&node).expect("fbd: missing age for node");
        if degree(node, tree) <= 1 {
            if t <= FBD_EXTANT_AGE_TOL {
                n_extant += 1;
            } else {
                serial_tip_ages.push(t);
            }
        } else {
            internal_ages.push(t);
        }
    }
    internal_ages.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    (n_extant, serial_tip_ages, internal_ages)
}

/// Inc 18: port of `fbdLogDensitySA` (Gavryushkina 2014 removal-prob r<1, \secref{fbdsa}).  A serial sample
/// is removed on sampling with prob `r`, else continues as a DEGREE-2 sampled ancestor.  Differences from
/// `fbd_log_density`: (i) NO `n_serial·ln(ψ)` prefactor — ψ folds into each per-fossil weight; (ii) a serial
/// tip at age z weights `ψ(r + (1−r)·E(z))`; (iii) a sampled ancestor at age a weights `ψ(1−r)` (a per-SA
/// LOOP add of `ln(saWeight)`, NOT `n_sa·ln(saWeight)` — f64-association-matched to TS).  SAs are NOT tips:
/// `N = n_extant + n_serial`.  At r=1 with zero SAs this equals `fbd_log_density` only to ~1e-14 (the ψ
/// association differs) — so the DISPATCH must route r≥1 through `fbd_log_density`, NOT here.
#[allow(clippy::too_many_arguments)]
fn fbd_log_density_sa(
    internal_ages_asc: &[f64],
    serial_tip_ages: &[f64],
    sampled_ancestor_ages: &[f64],
    n_extant: usize,
    lambda: f64,
    mu: f64,
    psi: f64,
    rho: f64,
    removal_prob: f64,
    condition_on_sampling: bool,
) -> f64 {
    if !(lambda > 0.0) || !lambda.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(mu >= 0.0) || !mu.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(psi >= 0.0) || !psi.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(rho > 0.0) || !(rho <= 1.0) || !rho.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(removal_prob >= 0.0) || !(removal_prob <= 1.0) || !removal_prob.is_finite() {
        return f64::NEG_INFINITY;
    }
    let n_internal = internal_ages_asc.len();
    let n_serial = serial_tip_ages.len();
    let n_sa = sampled_ancestor_ages.len();
    let n = n_extant + n_serial; // SAs are NOT tips
    if n_internal < 1 || n < 2 {
        return f64::NEG_INFINITY;
    }
    if n_internal != n - 1 {
        return f64::NEG_INFINITY;
    }
    let root_age = internal_ages_asc[n_internal - 1];
    // NO n_serial·ln(ψ) prefactor — ψ moves into the per-fossil weights below.
    let mut lp = (if n_extant > 0 { n_extant as f64 * rho.dln() } else { 0.0 }) + (n as f64 - 1.0) * lambda.dln();
    for &t in internal_ages_asc {
        if !(t >= 0.0) || !t.is_finite() {
            return f64::NEG_INFINITY;
        }
        let lq = fbd_log_q(t, lambda, mu, psi, rho);
        if lq == f64::NEG_INFINITY {
            return f64::NEG_INFINITY;
        }
        lp += lq;
    }
    lp += fbd_log_q(root_age, lambda, mu, psi, rho);
    for &z in serial_tip_ages {
        if !(z > 0.0) || !z.is_finite() {
            return f64::NEG_INFINITY;
        }
        let lq = fbd_log_q(z, lambda, mu, psi, rho);
        if lq == f64::NEG_INFINITY {
            return f64::NEG_INFINITY;
        }
        // weight = ψ·(r + (1−r)·E(z)) — removal OR non-removal-then-no-sampled-descendant.
        let weight = psi * (removal_prob + (1.0 - removal_prob) * fbd_e(z, lambda, mu, psi, rho));
        if !(weight > 0.0) {
            return f64::NEG_INFINITY;
        }
        lp += weight.dln() - lq;
    }
    if n_sa > 0 {
        let sa_weight = psi * (1.0 - removal_prob); // r=1 ⇒ 0 ⇒ any SA gives −∞
        if !(sa_weight > 0.0) {
            return f64::NEG_INFINITY;
        }
        for &a in sampled_ancestor_ages {
            if !(a > 0.0) || !a.is_finite() {
                return f64::NEG_INFINITY;
            }
            lp += sa_weight.dln(); // per-SA add (NOT n_sa·ln — f64 association)
        }
    }
    if condition_on_sampling {
        let one_minus_e = 1.0 - fbd_e(root_age, lambda, mu, psi, rho);
        if !(one_minus_e > 0.0) {
            return f64::NEG_INFINITY;
        }
        lp -= one_minus_e.dln();
    }
    lp
}

/// Inc 18: port of `fbdTreeStatsSA` — classify by SA-MEMBERSHIP first (the `fbd.sampledAncestors` node-set),
/// then degree.  A degree-2 node in `sa_set` is a sampled ancestor; a degree-2 node NOT in `sa_set` (the
/// degree-2 root) stays a branching node.  Ascending node-id iteration (serial_tip_ages + sampled_ancestor_ages
/// are summed UNSORTED in fbd_log_density_sa ⇒ order-sensitive).  Returns (nExtant, serialTipAges,
/// sampledAncestorAges, internalAgesAsc); N counts tips only (extant+serial), SAs excluded.
fn fbd_tree_stats_sa(tree: &Tree, node_times: &FxHashMap<Node, f64>, sa_set: &FxHashSet<Node>) -> (usize, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut internal_ages: Vec<f64> = Vec::new();
    let mut serial_tip_ages: Vec<f64> = Vec::new();
    let mut sampled_ancestor_ages: Vec<f64> = Vec::new();
    let mut n_extant = 0usize;
    let mut nodes: Vec<Node> = get_tree_nodes(tree).into_iter().collect();
    nodes.sort_unstable();
    for &node in &nodes {
        let t = *node_times.get(&node).expect("fbd-sa: missing age for node");
        if sa_set.contains(&node) {
            sampled_ancestor_ages.push(t);
        } else if degree(node, tree) <= 1 {
            if t <= FBD_EXTANT_AGE_TOL {
                n_extant += 1;
            } else {
                serial_tip_ages.push(t);
            }
        } else {
            internal_ages.push(t);
        }
    }
    internal_ages.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    (n_extant, serial_tip_ages, sampled_ancestor_ages, internal_ages)
}

/// Inc 18: the reversible-jump FBD sampled-ancestor toggle (MT=56; port of `SampledAncestorToggleOperator`).
/// Flips ONE serial sample between a degree-1 terminal fossil and a degree-2 sampled ancestor.  RNG order
/// (matching TS + the runner): [fossil-pick (1, ONLY if fossils nonempty)] → [t_p (1, sa→leaf ONLY, after
/// all guards)] → [accept (1, ALWAYS)].  op_log_hr: leaf→SA = −ln(tg−tf); sa→leaf = +ln(tg−tf).  Accept =
/// op_log_hr + (newLL − curLL) + (newPrior − curPrior); newLL is the FULL likelihood (the toggle changes
/// topology + branch lengths + adds/removes a degree-2 observed node).  On accept swaps in the proposed
/// history + m2 (node_times ±p, clock_rates ±edges@1.0, sampled_ancestors ±f); on reject restores BL.
#[allow(clippy::too_many_arguments)]
fn fbd_sa_toggle_move(history: &mut History, cur_ll: &mut f64, rng: &mut MersenneTwister, m2: &mut Mode2State,
    q: &[f64], pi: &[f64], lambda: f64, mu: f64, r_frag: f64, sub: SubModel,
    site_omega: Option<&SiteOmegaResident>, branch_omega: Option<&BranchOmegaResident>, branch_site_omega: Option<&BranchSiteOmegaResident>, mutsel_sites: Option<&MutSelSitesResident>, cat: Option<&CatResident>, partition: Option<&PartitionResident>, cmixture: Option<&CMixtureResident>, indel_factor: &IndelFactor,
    caps: CapCfg, table: &ObsTable, param_prior_const: f64, bl_rate: Option<f64>) -> (u8, f64, bool) {
    const MT: u8 = 56;
    let root = m2.root;
    // Enumerate fossils = SAs ∪ serial-tips (degree≤1, age>tol), ASCENDING node-id (the pick is rng-indexed).
    let mut nodes: Vec<Node> = get_tree_nodes(&history.tree).into_iter().collect();
    nodes.sort_unstable();
    let mut fossils: Vec<Node> = Vec::new();
    for &n in &nodes {
        if m2.sampled_ancestors.contains(&n) {
            fossils.push(n);
        } else if degree(n, &history.tree) <= 1 && *m2.node_times.get(&n).unwrap() > FBD_EXTANT_AGE_TOL {
            fossils.push(n);
        }
    }
    if fossils.is_empty() {
        let _ = rng.random(); // accept draw ALWAYS consumed (self-reject, 0 propose draws)
        return (MT, NEG_INF, false);
    }
    // DRAW 1: fossil pick (randInt = min(len-1, floor(rng·len))).
    let f = fossils[((rng.random() * fossils.len() as f64).floor() as usize).min(fossils.len() - 1)];
    let dir = directed_topology(&history.tree, root);
    let is_sa = m2.sampled_ancestors.contains(&f);

    // Build the proposal (tree + pairwise + seq_len surgery) + m2_new + op_log_hr.  None ⇒ a guard rejected.
    let built: Option<(History, Mode2State, f64)> = if !is_sa {
        // leaf→SA: delete the parent branching node p; f becomes a degree-2 SA.  0 further draws.
        let p = match dir.parent.get(&f) { Some(&p) => p, None => { return reject_sa(MT, rng); } };
        let g = match dir.parent.get(&p) { Some(&g) => g, None => { return reject_sa(MT, rng); } };
        let neigh = neighbours_of(p, &history.tree);
        let others: Vec<Node> = neigh.into_iter().filter(|&n| n != g && n != f).collect();
        if others.len() != 1 { return reject_sa(MT, rng); }
        let c = others[0];
        let tf = *m2.node_times.get(&f).unwrap();
        let tg = *m2.node_times.get(&g).unwrap();
        let tc = *m2.node_times.get(&c).unwrap();
        if !(tf > tc) || !(tg > tf) { return reject_sa(MT, rng); }
        let mut hp = history.clone();
        hp.tree.remove(&make_branch_key(g, p));
        hp.tree.remove(&make_branch_key(p, f));
        hp.tree.remove(&make_branch_key(p, c));
        hp.tree.insert(make_branch_key(g, f));
        hp.tree.insert(make_branch_key(f, c));
        // Alignment surgery (compose through p, then drop p): a_gf = a_gp∘a_pf; a_fc = (a_pf)^T∘a_pc.
        if history.pairwise.contains_key(&make_branch_key(g, p)) {
            let a_gp = oriented_pairs(history, make_branch_key(g, p), g);
            let a_pf = oriented_pairs(history, make_branch_key(p, f), p);
            let a_pc = oriented_pairs(history, make_branch_key(p, c), p);
            let a_gf = compose_pairwise(&a_gp, &a_pf);
            let a_fc = compose_pairwise(&transpose_pairs(&a_pf), &a_pc);
            hp.pairwise.remove(&make_branch_key(g, p));
            hp.pairwise.remove(&make_branch_key(p, f));
            hp.pairwise.remove(&make_branch_key(p, c));
            hp.pairwise.insert(make_branch_key(g, f), canon_pairs(g, f, a_gf));
            hp.pairwise.insert(make_branch_key(f, c), canon_pairs(f, c, a_fc));
            hp.seq_len.remove(&p);
        }
        let mut m2n = m2.clone();
        m2n.node_times.remove(&p);
        m2n.sampled_ancestors.insert(f);
        m2n.clock_rates.remove(&make_branch_key(g, p));
        m2n.clock_rates.remove(&make_branch_key(p, f));
        m2n.clock_rates.remove(&make_branch_key(p, c));
        m2n.clock_rates.entry(make_branch_key(g, f)).or_insert(1.0);
        m2n.clock_rates.entry(make_branch_key(f, c)).or_insert(1.0);
        Some((hp, m2n, -(tg - tf).dln()))
    } else {
        // sa→leaf: reinsert a fresh branching node p on the g→c edge; f becomes a degree-1 leaf.  1 draw (t_p).
        let g = match dir.parent.get(&f) { Some(&g) => g, None => { return reject_sa(MT, rng); } };
        let neigh = neighbours_of(f, &history.tree);
        let others: Vec<Node> = neigh.into_iter().filter(|&n| n != g).collect();
        if others.len() != 1 { return reject_sa(MT, rng); }
        let c = others[0];
        let tf = *m2.node_times.get(&f).unwrap();
        let tg = *m2.node_times.get(&g).unwrap();
        if !(tg > tf) { return reject_sa(MT, rng); }
        let width = tg - tf;
        let tp = tf + rng.random() * width; // DRAW 2 (t_p ~ Uniform(tf, tg)) — ONLY here, after all guards
        // fresh id = max endpoint over ALL branch keys + 1.
        let mut max_node = 0u32;
        for &bk in &history.tree {
            let (lo, hi) = parse_branch(bk);
            max_node = max_node.max(lo).max(hi);
        }
        let p = max_node + 1;
        let mut hp = history.clone();
        hp.tree.remove(&make_branch_key(g, f));
        hp.tree.remove(&make_branch_key(f, c));
        hp.tree.insert(make_branch_key(g, p));
        hp.tree.insert(make_branch_key(p, f));
        hp.tree.insert(make_branch_key(p, c));
        // Alignment: reinsert p as a COPY of f — a_gp=a_gf, a_pf=identity(L_f), a_pc=a_fc.
        if history.pairwise.contains_key(&make_branch_key(g, f)) {
            let a_gf = oriented_pairs(history, make_branch_key(g, f), g);
            let a_fc = oriented_pairs(history, make_branch_key(f, c), f);
            let l_f = *history.seq_len.get(&f).unwrap();
            let ident: Vec<[usize; 2]> = (0..l_f).map(|i| [i, i]).collect();
            hp.pairwise.remove(&make_branch_key(g, f));
            hp.pairwise.remove(&make_branch_key(f, c));
            hp.pairwise.insert(make_branch_key(g, p), canon_pairs(g, p, a_gf));
            hp.pairwise.insert(make_branch_key(p, f), canon_pairs(p, f, ident));
            hp.pairwise.insert(make_branch_key(p, c), canon_pairs(p, c, a_fc));
            hp.seq_len.insert(p, l_f);
        }
        let mut m2n = m2.clone();
        m2n.node_times.insert(p, tp);
        m2n.sampled_ancestors.remove(&f);
        m2n.clock_rates.remove(&make_branch_key(g, f));
        m2n.clock_rates.remove(&make_branch_key(f, c));
        m2n.clock_rates.entry(make_branch_key(g, p)).or_insert(1.0);
        m2n.clock_rates.entry(make_branch_key(p, f)).or_insert(1.0);
        m2n.clock_rates.entry(make_branch_key(p, c)).or_insert(1.0);
        Some((hp, m2n, width.dln()))
    };

    let (mut hp, m2n, op_log_hr) = built.unwrap();
    derive_branch_lengths_into(&m2n.node_times, &m2n.clock_rates, &hp.tree, root, &mut hp.branch_length);
    // bl-prior FRESH: cur on the base `history` (pre-toggle bl), new on the proposed `hp` (derived bl) —
    // the SA toggle changes derived lengths, so a baked pre-move bl-prior would be stale (task #83).
    let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, bl_rate), m2, &history.tree);
    let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(&hp, bl_rate), &m2n, &hp.tree);
    // new_ll of the proposed (toggled) history: the ACTIVE substitution factor (sub_factor_core — an OVERRIDE
    // owner's SubFactor:: variant, NOT Folded{base q}; #86/#89A) + the resident indel_factor (ConstantZero for
    // electric-monk, the mixfrag Override, else Rates — NOT hardcoded Rates; #89A). For a RESIDENT owner
    // (gy94/gtr/raser/mutsel, q folded) + base TKF92 indel this is byte-identical to the old Folded{q}+Rates.
    let new_ll = engine_likelihood(&hp, &sub_factor_core(site_omega, branch_omega, branch_site_omega, mutsel_sites, cat, partition, cmixture, q, pi, sub.mix), indel_factor, table);
    let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
    let accept_draw = rng.random().dln();
    let accepted = accept_draw < log_accept && respects_length_cap(&hp, &caps);
    if accepted {
        *history = hp;
        *m2 = m2n;
        *cur_ll = new_ll;
    }
    (MT, log_accept, accepted)
}

/// SA-toggle guard-reject: the fossil-pick draw was already consumed; consume the accept draw + reject.
fn reject_sa(mt: u8, rng: &mut MersenneTwister) -> (u8, f64, bool) {
    let _ = rng.random(); // accept draw ALWAYS consumed
    (mt, NEG_INF, false)
}

/// Store an `anc→desc` pairwise alignment under the CANONICAL branch key (lo→hi): transpose iff `anc > desc`.
fn canon_pairs(anc: Node, desc: Node, pairs: Vec<[usize; 2]>) -> Vec<[usize; 2]> {
    if anc < desc { pairs } else { transpose_pairs(&pairs) }
}

// ── BDSKY (birth-death skyline, ts/timetree/bdsky.ts, \secref{bdsky}) — piecewise-constant per-interval
//    R_e; the FBD is the L=1 corner but the density is a SEPARATE port (ρ≥0 default 0; interleaved sum
//    association ⇒ only ~1e-10 to fbd_log_density, NOT bit-identical). ──

/// Port of `lambdaMuPsiFromReDeltaS`: λ=Re·δ, ψ=s·δ, μ=δ(1−s).  Exact TS op order.
fn lambda_mu_psi_from_re_delta_s(re: f64, delta: f64, s: f64) -> (f64, f64, f64) {
    let lambda = re * delta;
    let psi = s * delta;
    let mu = delta * (1.0 - s);
    (lambda, mu, psi)
}

/// Port of `intervalOf`: LOW-CLOSED — an age AT a boundary belongs to the UPPER (older) interval.
/// Returns i ∈ [0, change_times_asc.len()] = [0, L−1].
fn bdsky_interval_of(age: f64, change_times_asc: &[f64]) -> usize {
    let mut i = 0usize;
    while i < change_times_asc.len() && age >= change_times_asc[i] {
        i += 1;
    }
    i
}

/// Port of `equidistantChangeTimes`: `[j·rootAge/L for j in 1..L]`, length L−1, ascending.  MULTIPLY
/// then DIVIDE (`(j*rootAge)/L`, NOT `j*(rootAge/L)`).
fn equidistant_change_times(root_age: f64, l: usize) -> Vec<f64> {
    let mut ct = Vec::with_capacity(l.saturating_sub(1));
    for j in 1..l {
        ct.push((j as f64 * root_age) / l as f64);
    }
    ct
}

/// Precomputed per-interval BDSKY cache: c1/c2 (c2 fixed by CONTINUITY of E across boundaries, NOT the
/// FBD closed form) + cumLogQ at the young edge.  `alpha[i]` = young-edge age (alpha[0]=0).
struct BdskyCache {
    alpha: Vec<f64>,
    c1: Vec<f64>,
    c2: Vec<f64>,
    cum_log_q: Vec<f64>,
    lambda: Vec<f64>,
    mu: Vec<f64>,
    psi: Vec<f64>,
    change_times_asc: Vec<f64>,
}

/// Port of `buildBdskyCache`: present→past E-flow, c2 by continuity, cumLogQ accumulated young→old.
/// None on any degenerate/critical interval (⇒ caller returns −∞).  c1 uses PLAIN sqrt (NOT det-math).
fn build_bdsky_cache(change_times_asc: &[f64], lambda: &[f64], mu: &[f64], psi: &[f64], rho: f64) -> Option<BdskyCache> {
    let l = lambda.len();
    if l == 0 || change_times_asc.len() != l - 1 {
        return None; // change_times must have length L−1
    }
    let mut alpha = vec![0.0f64; l];
    for i in 1..l {
        alpha[i] = change_times_asc[i - 1];
    }
    let mut c1 = vec![0.0f64; l];
    let mut c2 = vec![0.0f64; l];
    let mut cum_log_q = vec![0.0f64; l];
    cum_log_q[0] = 0.0;
    let mut e_young = 1.0 - rho; // E(α_0=0) = 1−ρ
    for i in 0..l {
        let lam = lambda[i];
        let m = mu[i];
        let ps = psi[i];
        let sum = lam + m + ps;
        let cc1 = ((lam - m - ps) * (lam - m - ps) + 4.0 * lam * ps).sqrt();
        if !(cc1 > 0.0) || !cc1.is_finite() {
            return None;
        }
        let cc2 = (sum - 2.0 * lam * e_young) / cc1;
        if !cc2.is_finite() {
            return None;
        }
        c1[i] = cc1;
        c2[i] = cc2;
        if i < l - 1 {
            let w = alpha[i + 1] - alpha[i];
            if !(w >= 0.0) || !w.is_finite() {
                return None;
            }
            let e = (-cc1 * w).dexp();
            let dw = e * (1.0 - cc2) + (1.0 + cc2);
            if !(dw > 0.0) || !dw.is_finite() {
                return None;
            }
            let e_old = (sum + cc1 * ((e * (1.0 - cc2) - (1.0 + cc2)) / dw)) / (2.0 * lam);
            cum_log_q[i + 1] = cum_log_q[i] + ((4.0f64).dln() - cc1 * w - 2.0 * dw.dln());
            e_young = e_old; // boundary match E(α_{i+1}) = E_i(α_{i+1})
        }
    }
    Some(BdskyCache {
        alpha,
        c1,
        c2,
        cum_log_q,
        lambda: lambda.to_vec(),
        mu: mu.to_vec(),
        psi: psi.to_vec(),
        change_times_asc: change_times_asc.to_vec(),
    })
}

/// Port of `bdskyEfromCache`: E(age).  Returns NaN on a non-positive denominator (caller maps to −∞).
fn bdsky_e_from_cache(cache: &BdskyCache, age: f64) -> f64 {
    let i = bdsky_interval_of(age, &cache.change_times_asc);
    let c1 = cache.c1[i];
    let c2 = cache.c2[i];
    let sum = cache.lambda[i] + cache.mu[i] + cache.psi[i];
    let tau = age - cache.alpha[i];
    let e = (-c1 * tau).dexp();
    let d = e * (1.0 - c2) + (1.0 + c2);
    if !(d > 0.0) || !d.is_finite() {
        return f64::NAN;
    }
    (sum + c1 * ((e * (1.0 - c2) - (1.0 + c2)) / d)) / (2.0 * cache.lambda[i])
}

/// Port of `bdskyLogQfromCache`: logQ(age).  Returns NaN on a non-positive denominator (⇒ −∞).
fn bdsky_log_q_from_cache(cache: &BdskyCache, age: f64) -> f64 {
    let i = bdsky_interval_of(age, &cache.change_times_asc);
    let c1 = cache.c1[i];
    let c2 = cache.c2[i];
    let tau = age - cache.alpha[i];
    let d = (-c1 * tau).dexp() * (1.0 - c2) + (1.0 + c2);
    if !(d > 0.0) || !d.is_finite() {
        return f64::NAN;
    }
    cache.cum_log_q[i] + ((4.0f64).dln() - c1 * tau - 2.0 * d.dln())
}

/// Port of `bdskyLogDensity` (`\eqref{eq:bdskydensity}`).  INTERLEAVED rate/logQ sums (per-event
/// intervalOf lookup) — do NOT refactor into product terms (would break 0.00e+0 vs TS).  ρ default 0.
#[allow(clippy::too_many_arguments)]
fn bdsky_log_density(
    change_times_asc: &[f64],
    lambda: &[f64],
    mu: &[f64],
    psi: &[f64],
    rho: f64,
    internal_ages_asc: &[f64],
    serial_tip_ages: &[f64],
    n_extant: usize,
    condition_on_sampling: bool,
) -> f64 {
    let l = lambda.len();
    if !(rho >= 0.0) || !(rho <= 1.0) || !rho.is_finite() {
        return f64::NEG_INFINITY;
    }
    if mu.len() != l || psi.len() != l {
        return f64::NEG_INFINITY;
    }
    if l == 0 || change_times_asc.len() != l - 1 {
        return f64::NEG_INFINITY;
    }
    let n_internal = internal_ages_asc.len();
    let n_serial = serial_tip_ages.len();
    let n = n_extant + n_serial;
    if n_internal < 1 || n < 2 {
        return f64::NEG_INFINITY;
    }
    if n_internal != n - 1 {
        return f64::NEG_INFINITY;
    }
    if rho == 0.0 && n_extant > 0 {
        return f64::NEG_INFINITY;
    }
    for i in 0..l {
        if !(lambda[i] > 0.0) || !lambda[i].is_finite() {
            return f64::NEG_INFINITY;
        }
        if !(mu[i] >= 0.0) || !mu[i].is_finite() {
            return f64::NEG_INFINITY;
        }
        if !(psi[i] >= 0.0) || !psi[i].is_finite() {
            return f64::NEG_INFINITY;
        }
    }
    let cache = match build_bdsky_cache(change_times_asc, lambda, mu, psi, rho) {
        Some(c) => c,
        None => return f64::NEG_INFINITY,
    };
    let root_age = internal_ages_asc[n_internal - 1];
    let mut lp = if n_extant > 0 { n_extant as f64 * rho.dln() } else { 0.0 };
    for &t in internal_ages_asc {
        if !(t >= 0.0) || !t.is_finite() {
            return f64::NEG_INFINITY;
        }
        lp += lambda[bdsky_interval_of(t, change_times_asc)].dln(); // logλ FIRST
        let lq = bdsky_log_q_from_cache(&cache, t);
        if !lq.is_finite() {
            return f64::NEG_INFINITY;
        }
        lp += lq; // then logQ
    }
    let lq_root = bdsky_log_q_from_cache(&cache, root_age); // origin doubling of the root
    if !lq_root.is_finite() {
        return f64::NEG_INFINITY;
    }
    lp += lq_root;
    for &y in serial_tip_ages {
        if !(y >= 0.0) || !y.is_finite() {
            return f64::NEG_INFINITY;
        }
        let iy = bdsky_interval_of(y, change_times_asc);
        if !(psi[iy] > 0.0) {
            return f64::NEG_INFINITY;
        }
        lp += psi[iy].dln(); // logψ FIRST
        let lq = bdsky_log_q_from_cache(&cache, y);
        if !lq.is_finite() {
            return f64::NEG_INFINITY;
        }
        lp -= lq; // then −logQ
    }
    if condition_on_sampling {
        let one_minus_e = 1.0 - bdsky_e_from_cache(&cache, root_age);
        if !(one_minus_e > 0.0) || !one_minus_e.is_finite() {
            return f64::NEG_INFINITY;
        }
        lp -= one_minus_e.dln();
    }
    if !lp.is_finite() {
        return f64::NEG_INFINITY;
    }
    lp
}

/// Port of bdsky.ts `logNormalLogPdf` (R_e prior) — DISTINCT float association from clocks
/// `lognormal_log_density`: `−ln x − ln σ − ½ln(2π) − (ln x − M)²/(2σ²)`.  Do NOT reuse the clock fn.
fn bdsky_log_normal_log_pdf(x: f64, log_mean: f64, log_sd: f64) -> f64 {
    if !(x > 0.0) {
        return f64::NEG_INFINITY;
    }
    let lx = x.dln();
    -x.dln() - log_sd.dln() - 0.5 * (2.0 * std::f64::consts::PI).dln()
        - ((lx - log_mean) * (lx - log_mean)) / (2.0 * log_sd * log_sd)
}

/// Port of `bdskyTreeStats(tree, nodeTimes, rho)`: tips split EXTANT (ρ>0 AND age≤tol) / SERIAL, in
/// ASCENDING node-id order (matches TS GetTreeNodes sort ⇒ the unsorted serial Σ is reproducible).
fn bdsky_tree_stats(tree: &Tree, node_times: &FxHashMap<Node, f64>, rho: f64) -> (usize, Vec<f64>, Vec<f64>) {
    let mut internal_ages: Vec<f64> = Vec::new();
    let mut serial_tip_ages: Vec<f64> = Vec::new();
    let mut n_extant = 0usize;
    let mut nodes: Vec<Node> = get_tree_nodes(tree).into_iter().collect();
    nodes.sort_unstable();
    for &node in &nodes {
        let t = *node_times.get(&node).expect("bdsky: missing age for node");
        if degree(node, tree) <= 1 {
            if rho > 0.0 && t <= FBD_EXTANT_AGE_TOL {
                n_extant += 1;
            } else {
                serial_tip_ages.push(t);
            }
        } else {
            internal_ages.push(t);
        }
    }
    internal_ages.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    (n_extant, serial_tip_ages, internal_ages)
}

// ── BDSIR (birth-death SIR, ts/timetree/bdsir.ts, \secref{bdsir}) — the skyline with per-interval R_e
//    PINNED by a deterministic SIR RK4 solve; then calls the SAME bdsky_log_density. ──

/// Strict susceptible floor (relative to N) for the SIR readout — port of bdsir.ts `EPS_S`.
const BDSIR_EPS_S: f64 = 1e-12;

/// Port of `sirSusceptibleVector` (bdsir.ts): RK4 forward-time SIR solve S(t_fwd), then young-edge
/// collocation onto the per-interval young edges (t_fwd = origin − age).  NO det-math (TS uses plain
/// Math.* / no Util.* here) ⇒ plain f64 + f64::floor + std::cmp::max.  None on any blowup / S≤floor.
/// M = max(200, subSteps ?? 20·L) (a plain max, NO ceil); h = origin/M.
fn sir_susceptible_vector(r0: f64, delta: f64, n: f64, i0: f64, origin: f64, change_times_asc: &[f64], sub_steps: Option<usize>) -> Option<Vec<f64>> {
    let l = change_times_asc.len() + 1;
    let beta = r0 * delta;
    if !(r0 > 0.0) || !(delta > 0.0) || !(n > 0.0) || !(i0 >= 0.0) || !(n - i0 > 0.0) || !(origin > 0.0) {
        return None;
    }
    if !beta.is_finite() {
        return None;
    }
    let m = std::cmp::max(200usize, sub_steps.unwrap_or(20 * l));
    let h = origin / (m as f64);
    let mut s_grid = vec![0.0f64; m + 1];
    let mut s = n - i0;
    let mut i = i0;
    s_grid[0] = s;
    let d_s = |s: f64, i: f64| -beta * s * i / n;
    let d_i = |s: f64, i: f64| beta * s * i / n - delta * i;
    for k in 0..m {
        let k1s = d_s(s, i);
        let k1i = d_i(s, i);
        let k2s = d_s(s + h / 2.0 * k1s, i + h / 2.0 * k1i);
        let k2i = d_i(s + h / 2.0 * k1s, i + h / 2.0 * k1i);
        let k3s = d_s(s + h / 2.0 * k2s, i + h / 2.0 * k2i);
        let k3i = d_i(s + h / 2.0 * k2s, i + h / 2.0 * k2i);
        let k4s = d_s(s + h * k3s, i + h * k3i);
        let k4i = d_i(s + h * k3s, i + h * k3i);
        s += h / 6.0 * (k1s + 2.0 * k2s + 2.0 * k3s + k4s);
        i += h / 6.0 * (k1i + 2.0 * k2i + 2.0 * k3i + k4i);
        if !(s >= 0.0) || !(s <= n) || !(i >= 0.0) || !s.is_finite() || !i.is_finite() {
            return None;
        }
        s_grid[k + 1] = s;
    }
    let mut out = vec![0.0f64; l];
    for idx in 0..l {
        let alpha = if idx == 0 { 0.0 } else { change_times_asc[idx - 1] };
        let f = origin - alpha; // young-edge forward time
        let x = f / h;
        let kk = x.floor();
        let si: f64 = if kk >= m as f64 {
            s_grid[m]
        } else if kk < 0.0 {
            s_grid[0]
        } else {
            let frac = x - kk;
            let kku = kk as usize;
            // two-product interpolation (NOT the Horner form — algebraically equal, ULP-different).
            s_grid[kku] * (1.0 - frac) + s_grid[kku + 1] * frac
        };
        if !(si > BDSIR_EPS_S * n) || !si.is_finite() {
            return None; // strict readout floor Sᵢ > 1e-12·N (no λ=0)
        }
        out[idx] = si;
    }
    Some(out)
}

/// Port of the BDSIR rate-pinning: `λᵢ = β·Sᵢ/N` (β=R0·δ), `μ = δ(1−s)`, `ψ = s·δ` per interval.
fn bdsir_rates(r0: f64, delta: f64, s_prop: f64, n: f64, i0: f64, origin: f64, change_times_asc: &[f64], sub_steps: Option<usize>) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let s_vec = sir_susceptible_vector(r0, delta, n, i0, origin, change_times_asc, sub_steps)?;
    let beta = r0 * delta;
    let l = s_vec.len();
    let mut lambda = Vec::with_capacity(l);
    let mut mu = Vec::with_capacity(l);
    let mut psi = Vec::with_capacity(l);
    for &sv in &s_vec {
        lambda.push(beta * sv / n);
        mu.push(delta * (1.0 - s_prop));
        psi.push(s_prop * delta);
    }
    Some((lambda, mu, psi))
}

/// Port of `bdsirLogDensity`: origin = ROOT AGE (oldest internal — NOT sampled); pin the rates via the
/// SIR solve, then the SAME bdsky_log_density.  I0 is fixed at 1 by the term (exposed here for the
/// I0=0 reduction test).
#[allow(clippy::too_many_arguments)]
fn bdsir_log_density(r0: f64, delta: f64, s_prop: f64, n: f64, i0: f64, change_times_asc: &[f64], internal_ages_asc: &[f64], serial_tip_ages: &[f64], n_extant: usize, rho: f64, condition_on_sampling: bool, sub_steps: Option<usize>) -> f64 {
    let n_internal = internal_ages_asc.len();
    if n_internal < 1 {
        return f64::NEG_INFINITY;
    }
    let origin = internal_ages_asc[n_internal - 1];
    if !(origin > 0.0) {
        return f64::NEG_INFINITY;
    }
    match bdsir_rates(r0, delta, s_prop, n, i0, origin, change_times_asc, sub_steps) {
        Some((lambda, mu, psi)) => bdsky_log_density(change_times_asc, &lambda, &mu, &psi, rho, internal_ages_asc, serial_tip_ages, n_extant, condition_on_sampling),
        None => f64::NEG_INFINITY,
    }
}

// --- PhyDyn (SIR COALESCENT, Volz; `ts/timetree/phydyn.ts`, `\secref{phydyn}`) --------------------
// The coalescent analog of BDSIR: a deterministic SIR pins Ne(age)=N·I(origin−age)/(2β·S(origin−age));
// δ≡γ is PURE RECOVERY (no ψ, no sampling proportion s), origin is a SAMPLED scalar strictly above the
// root, and the tree density is the variable-Ne coalescent evaluated via a route-A hazard accumulator A.
// The whole RK4/interp/substep path is pure f64 arithmetic — the ONLY transcendental is `ln(Ne(age))`.

const PHYDYN_EPS_S: f64 = 1e-12; // phydyn.ts:72 EPS_S — the strict I>EPS·N floor (d_a NaN below it)

/// The SIR trajectory (S, I) plus the route-A hazard accumulator A(t)=∫₀ᵗ 2βS/(N·I) dτ, all on ONE
/// shared RK4 grid (port of `ts/timetree/phydyn.ts sirTrajectory`, lines 87-117).  Zero det-math (pure
/// `+ − × ÷`, `floor`, `max`).  Returns None (⇒ density −∞) on any invalid trajectory.
#[derive(Debug)]
struct PhydynTraj {
    s_grid: Vec<f64>,
    i_grid: Vec<f64>,
    a_grid: Vec<f64>,
    h: f64,
    m: usize,
}

fn sir_phydyn_trajectory(r0: f64, gamma: f64, n: f64, i0: f64, origin: f64, sub_steps: usize) -> Option<PhydynTraj> {
    if !(r0 > 0.0) || !(gamma > 0.0) || !(n > 0.0) || !(i0 >= 0.0) || !(n - i0 > 0.0) || !(origin > 0.0) {
        return None;
    }
    let beta = r0 * gamma;
    if !beta.is_finite() {
        return None;
    }
    let m = std::cmp::max(2usize, (sub_steps as f64).floor() as usize); // NOTE max(2, floor), NOT BDSIR's max(200,·)
    let h = origin / (m as f64);
    let mut s_grid = vec![0.0f64; m + 1];
    let mut i_grid = vec![0.0f64; m + 1];
    let mut a_grid = vec![0.0f64; m + 1];
    let mut s = n - i0;
    let mut i = i0;
    let mut a = 0.0f64;
    s_grid[0] = s;
    i_grid[0] = i;
    a_grid[0] = 0.0;
    let d_s = |s: f64, i: f64| -beta * s * i / n;
    let d_i = |s: f64, i: f64| beta * s * i / n - gamma * i;
    // d_a: the coalescent hazard integrand 2βS/(N·I); NaN below the strict I floor (load-bearing — a
    // NaN A propagates to !a.is_finite() ⇒ None, matching TS's `I > EPS_S*N ? … : NaN`).
    let d_a = |s: f64, i: f64| if i > PHYDYN_EPS_S * n { 2.0 * beta * s / (n * i) } else { f64::NAN };
    for k in 0..m {
        let k1s = d_s(s, i);
        let k1i = d_i(s, i);
        let k1a = d_a(s, i);
        let s2 = s + h / 2.0 * k1s;
        let i2 = i + h / 2.0 * k1i;
        let k2s = d_s(s2, i2);
        let k2i = d_i(s2, i2);
        let k2a = d_a(s2, i2);
        let s3 = s + h / 2.0 * k2s;
        let i3 = i + h / 2.0 * k2i;
        let k3s = d_s(s3, i3);
        let k3i = d_i(s3, i3);
        let k3a = d_a(s3, i3);
        let s4 = s + h * k3s;
        let i4 = i + h * k3i;
        let k4s = d_s(s4, i4);
        let k4i = d_i(s4, i4);
        let k4a = d_a(s4, i4);
        s += h / 6.0 * (k1s + 2.0 * k2s + 2.0 * k3s + k4s);
        i += h / 6.0 * (k1i + 2.0 * k2i + 2.0 * k3i + k4i);
        a += h / 6.0 * (k1a + 2.0 * k2a + 2.0 * k3a + k4a);
        // STRICTER than BDSIR: strict I>EPS·N in the loop + !finite(A). All six clauses, this order.
        if !(s >= 0.0) || !(s <= n) || !(i > PHYDYN_EPS_S * n) || !s.is_finite() || !i.is_finite() || !a.is_finite() {
            return None;
        }
        s_grid[k + 1] = s;
        i_grid[k + 1] = i;
        a_grid[k + 1] = a;
    }
    Some(PhydynTraj { s_grid, i_grid, a_grid, h, m })
}

/// Two-product linear interpolation of a grid value at forward-time `f` (port of `phydyn.ts interpGrid`,
/// byte-identical to the BDSIR readout interp).  `grid[kk]*(1−frac)+grid[kk+1]*frac`, NOT the Horner form.
fn interp_grid(grid: &[f64], f: f64, h: f64, m: usize) -> f64 {
    let x = f / h;
    let kk = x.floor();
    if kk >= m as f64 {
        return grid[m];
    }
    if kk < 0.0 {
        return grid[0];
    }
    let frac = x - kk;
    let kku = kk as usize;
    grid[kku] * (1.0 - frac) + grid[kku + 1] * frac
}

/// Port of `phydyn.ts subStepsFor`: `max(400, ceil(200·max(1, |g|·origin)))`, `|g|·origin = |(R0−1)γ|·origin`
/// e-foldings.  DIFFERENT from BDSIR's `max(200, 20·L)` (keyed on the trajectory, not intervals).
fn phydyn_substeps_for(r0: f64, gamma: f64, origin: f64) -> usize {
    let efoldings = ((r0 - 1.0) * gamma * origin).abs();
    std::cmp::max(400usize, (200.0 * efoldings.max(1.0)).ceil() as usize)
}

/// The PhyDyn SIR-coalescent log-density (port of `phydyn.ts phydynLogDensity`, lines 157-198): the
/// variable-Ne coalescent with Ne(age)=N·I/(2β·S), evaluated via the route-A accumulator over intervals
/// then −Σ ln Ne(age_j) over coalescences.  origin = a SAMPLED scalar (passed in, NOT the root age).
#[allow(clippy::too_many_arguments)]
fn phydyn_log_density(r0: f64, gamma: f64, n: f64, i0: f64, origin: f64, intervals: &[CoalIv], internal_ages_asc: &[f64], _n_leaves: usize, sub_steps: usize) -> f64 {
    if !(origin > 0.0) || !origin.is_finite() {
        return f64::NEG_INFINITY;
    }
    let root_age = internal_ages_asc.last().copied().unwrap_or(0.0);
    if !(origin > root_age) {
        return f64::NEG_INFINITY;
    }
    let traj = match sir_phydyn_trajectory(r0, gamma, n, i0, origin, sub_steps) {
        Some(t) => t,
        None => return f64::NEG_INFINITY,
    };
    let beta = r0 * gamma;
    let mut lp = 0.0f64;
    // (1) interval loop FIRST (f64 sum bit-order): −C(k,2)·[A(origin−a) − A(origin−b)].
    for iv in intervals {
        if iv.k <= 1 {
            continue; // C(k,2)=0 (integer test == TS `cChoose2 === 0`)
        }
        let kk = iv.k as f64;
        let c_choose2 = kk * (kk - 1.0) / 2.0;
        let i_old = interp_grid(&traj.i_grid, origin - iv.b, traj.h, traj.m); // older edge b
        if !(i_old >= kk) {
            return f64::NEG_INFINITY; // I≥k modeling guard
        }
        let a_new = interp_grid(&traj.a_grid, origin - iv.a, traj.h, traj.m); // younger edge a
        let a_old = interp_grid(&traj.a_grid, origin - iv.b, traj.h, traj.m);
        let integral = a_new - a_old;
        if !(integral >= 0.0) || !integral.is_finite() {
            return f64::NEG_INFINITY;
        }
        lp -= c_choose2 * integral;
    }
    // (2) coalescence loop SECOND: −Σ ln Ne(age_j), Ne(age)=N·I/(2β·S).
    for &age in internal_ages_asc {
        let f = origin - age;
        let s = interp_grid(&traj.s_grid, f, traj.h, traj.m);
        let i = interp_grid(&traj.i_grid, f, traj.h, traj.m);
        if !(s > 0.0) || !(i > 0.0) {
            return f64::NEG_INFINITY;
        }
        let ne_age = n * i / (2.0 * beta * s);
        if !(ne_age > 0.0) || !ne_age.is_finite() {
            return f64::NEG_INFINITY;
        }
        lp -= ne_age.dln(); // the ONLY transcendental
    }
    if !lp.is_finite() {
        return f64::NEG_INFINITY;
    }
    lp
}

// --- BDMM (multi-type / structured birth-death-migration; `ts/timetree/bdmm.ts`, `\secref{bdmm}`) -
// The coupled E-system + per-lineage g-propagator (both RK4 over K-vectors), FORWARD migration (no
// transpose: m_ij=G[i][j]), a CUBIC Catmull-Rom interp of the E-grid, and a per-step log-rescale on the
// g-vectors. The E/g RK4 + interp + rescale-division are pure f64; the density's only transcendentals are
// the per-flow/merge rescale ln(m), the root-readout ln(π)+ln(g), log_sum_exp, and the conditioning ln(1−ΣπE).

struct BdmmEGrid {
    e: Vec<Vec<f64>>, // e[step][type]
    h: f64,
}

/// Port of `mascot.ts migrationGenerator` (lines 44-49): the K×K FORWARD migration generator from the
/// K(K−1) off-diagonal rates (row-major, k-outer/l-inner skipping l==k, ascending l). G[k][k]=−Σ_{l≠k}.
fn bdmm_migration_generator(mig_offdiag: &[f64], k: usize) -> Vec<Vec<f64>> {
    let mut g = vec![vec![0.0f64; k]; k];
    let mut idx = 0usize;
    for kk in 0..k {
        let mut row = 0.0f64;
        for l in 0..k {
            if l != kk {
                let rr = mig_offdiag[idx];
                idx += 1;
                g[kk][l] = rr;
                row += rr;
            }
        }
        g[kk][kk] = -row;
    }
    g
}

/// E-system RHS (bdmm.ts eRHS): dE_i/dτ = −(λ+μ+ψ+migOut)E_i + λE_i² + μ + Σ_{j≠i} G[i][j]E_j (FORWARD).
fn bdmm_e_rhs(e: &[f64], out: &mut [f64], k: usize, lambda: &[f64], mu: &[f64], psi: &[f64], mig_out: &[f64], g: &[Vec<f64>]) {
    for i in 0..k {
        let mut mig_in = 0.0f64;
        for j in 0..k {
            if j != i {
                mig_in += g[i][j] * e[j];
            }
        }
        out[i] = -(lambda[i] + mu[i] + psi[i] + mig_out[i]) * e[i] + lambda[i] * e[i] * e[i] + mu[i] + mig_in;
    }
}

/// Port of `bdmmEsystemSkyline` (bdmm.ts:152-208): RK4 over the K-vector E on a uniform grid, per-step
/// interval resolved at the STEP-START age `k·h`, strict E∈[0,1] reject. Pure f64 (NO det-math).
#[allow(clippy::too_many_arguments)]
fn bdmm_esystem_skyline(k: usize, change_times_asc: &[f64], lambda_sky: &[Vec<f64>], mu_sky: &[Vec<f64>], psi_sky: &[Vec<f64>], rho: &[f64], max_age: f64, n_events: usize, sub_steps: Option<usize>, g_sky: &[Vec<Vec<f64>>], mig_out_sky: &[Vec<f64>]) -> Option<BdmmEGrid> {
    let l = lambda_sky.len();
    if l < 1 || mu_sky.len() != l || psi_sky.len() != l {
        return None;
    }
    if change_times_asc.len() != l - 1 {
        return None;
    }
    if !(max_age > 0.0) || !max_age.is_finite() {
        return None;
    }
    let m0 = sub_steps.unwrap_or_else(|| std::cmp::max(400usize, 250 * std::cmp::max(1, n_events)));
    let m = if l > 1 { m0.div_ceil(l) * l } else { m0 };
    let h = max_age / m as f64;
    let mut e_grid = vec![vec![0.0f64; k]; m + 1];
    let mut cur = vec![0.0f64; k];
    for i in 0..k {
        let r = rho[i];
        if !(r >= 0.0) || !(r <= 1.0) || !r.is_finite() {
            return None;
        }
        cur[i] = 1.0 - r;
    }
    e_grid[0].copy_from_slice(&cur);
    let (mut k1, mut k2, mut k3, mut k4, mut tmp) = (vec![0.0f64; k], vec![0.0f64; k], vec![0.0f64; k], vec![0.0f64; k], vec![0.0f64; k]);
    for step in 0..m {
        let ell = bdsky_interval_of(step as f64 * h, change_times_asc);
        let (la, mmu, pp, gg, mo) = (&lambda_sky[ell], &mu_sky[ell], &psi_sky[ell], &g_sky[ell], &mig_out_sky[ell]);
        bdmm_e_rhs(&cur, &mut k1, k, la, mmu, pp, mo, gg);
        for i in 0..k {
            tmp[i] = cur[i] + (h / 2.0) * k1[i];
        }
        bdmm_e_rhs(&tmp, &mut k2, k, la, mmu, pp, mo, gg);
        for i in 0..k {
            tmp[i] = cur[i] + (h / 2.0) * k2[i];
        }
        bdmm_e_rhs(&tmp, &mut k3, k, la, mmu, pp, mo, gg);
        for i in 0..k {
            tmp[i] = cur[i] + h * k3[i];
        }
        bdmm_e_rhs(&tmp, &mut k4, k, la, mmu, pp, mo, gg);
        for i in 0..k {
            let v = cur[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            if !(v >= 0.0) || !(v <= 1.0) || !v.is_finite() {
                return None;
            }
            cur[i] = v;
        }
        e_grid[step + 1].copy_from_slice(&cur);
    }
    Some(BdmmEGrid { e: e_grid, h })
}

/// Port of `eAt` (bdmm.ts:213-230): CUBIC Catmull-Rom interp of E at an arbitrary age. `t*t`/`t*t*t`
/// as repeated products (NOT powi); endpoint index clamps max(0,kk−1)/min(M,kk+1)/min(M,kk+2).
fn bdmm_e_at(grid: &BdmmEGrid, age: f64) -> Vec<f64> {
    let k = grid.e[0].len();
    if age <= 0.0 {
        return grid.e[0].clone();
    }
    let m = grid.e.len() - 1;
    let x = age / grid.h;
    let kkf = x.floor();
    if kkf >= m as f64 {
        return grid.e[m].clone();
    }
    let kk = if kkf < 0.0 { 0usize } else { kkf as usize };
    let t = x - kk as f64;
    let p0 = &grid.e[kk.saturating_sub(1)];
    let p1 = &grid.e[kk];
    let p2 = &grid.e[(kk + 1).min(m)];
    let p3 = &grid.e[(kk + 2).min(m)];
    let mut out = vec![0.0f64; k];
    for i in 0..k {
        out[i] = 0.5 * ((2.0 * p1[i]) + (-p0[i] + p2[i]) * t + (2.0 * p0[i] - 5.0 * p1[i] + 4.0 * p2[i] - p3[i]) * t * t + (-p0[i] + 3.0 * p1[i] - 3.0 * p2[i] + p3[i]) * t * t * t);
    }
    out
}

/// g-propagator RHS (bdmm.ts g-RHS): dg_i/dτ = g_i·[2λ_iE_i −(λ+μ+ψ+migOut)] + Σ_{j≠i} G[i][j]g_j (+ FORWARD).
fn bdmm_g_rhs(g: &[f64], out: &mut [f64], e_age: &[f64], k: usize, lambda: &[f64], mu: &[f64], psi: &[f64], mig_out: &[f64], gmat: &[Vec<f64>]) {
    for i in 0..k {
        let mut mig_in = 0.0f64;
        for j in 0..k {
            if j != i {
                mig_in += gmat[i][j] * g[j];
            }
        }
        let diag = 2.0 * lambda[i] * e_age[i] - (lambda[i] + mu[i] + psi[i] + mig_out[i]);
        out[i] = g[i] * diag + mig_in;
    }
}

/// Port of `flowBranch` (bdmm.ts:271-303): RK4-flow the g-vector from age_lo to age_hi; steps=max(1,
/// ceil(w/grid.h)); k2/k3 read E at the midpoint, k4 at the end. None on any non-finite.
#[allow(clippy::too_many_arguments)]
fn bdmm_flow_branch(g: &[f64], age_lo: f64, age_hi: f64, grid: &BdmmEGrid, k: usize, lambda: &[f64], mu: &[f64], psi: &[f64], mig_out: &[f64], gmat: &[Vec<f64>]) -> Option<Vec<f64>> {
    let w = age_hi - age_lo;
    if w <= 0.0 {
        return Some(g.to_vec());
    }
    let steps = std::cmp::max(1usize, (w / grid.h).ceil() as usize);
    let h = w / steps as f64;
    let mut cur = g.to_vec();
    let (mut k1, mut k2, mut k3, mut k4, mut tmp) = (vec![0.0f64; k], vec![0.0f64; k], vec![0.0f64; k], vec![0.0f64; k], vec![0.0f64; k]);
    for s in 0..steps {
        let a0 = age_lo + s as f64 * h;
        let e0 = bdmm_e_at(grid, a0);
        let ehalf = bdmm_e_at(grid, a0 + h / 2.0);
        let e1 = bdmm_e_at(grid, a0 + h);
        bdmm_g_rhs(&cur, &mut k1, &e0, k, lambda, mu, psi, mig_out, gmat);
        for i in 0..k {
            tmp[i] = cur[i] + (h / 2.0) * k1[i];
        }
        bdmm_g_rhs(&tmp, &mut k2, &ehalf, k, lambda, mu, psi, mig_out, gmat);
        for i in 0..k {
            tmp[i] = cur[i] + (h / 2.0) * k2[i];
        }
        bdmm_g_rhs(&tmp, &mut k3, &ehalf, k, lambda, mu, psi, mig_out, gmat);
        for i in 0..k {
            tmp[i] = cur[i] + h * k3[i];
        }
        bdmm_g_rhs(&tmp, &mut k4, &e1, k, lambda, mu, psi, mig_out, gmat);
        for i in 0..k {
            let v = cur[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            if !v.is_finite() {
                return None;
            }
            cur[i] = v;
        }
    }
    Some(cur)
}

/// Port of `flowBranchSky` (bdmm.ts:313-331): split the branch at interior change-times in (lo,hi);
/// each segment uses the interval of its MIDPOINT.
#[allow(clippy::too_many_arguments)]
fn bdmm_flow_branch_sky(g: &[f64], age_lo: f64, age_hi: f64, grid: &BdmmEGrid, k: usize, lambda_sky: &[Vec<f64>], mu_sky: &[Vec<f64>], psi_sky: &[Vec<f64>], mig_out_sky: &[Vec<f64>], g_sky: &[Vec<Vec<f64>>], change_times_asc: &[f64]) -> Option<Vec<f64>> {
    if age_hi <= age_lo {
        return Some(g.to_vec());
    }
    let mut bounds = vec![age_lo];
    for &ct in change_times_asc {
        if ct > age_lo && ct < age_hi {
            bounds.push(ct);
        }
    }
    bounds.push(age_hi);
    let mut cur = g.to_vec();
    for seg in 0..bounds.len() - 1 {
        let (lo, hi) = (bounds[seg], bounds[seg + 1]);
        let ell = bdsky_interval_of((lo + hi) / 2.0, change_times_asc);
        cur = bdmm_flow_branch(&cur, lo, hi, grid, k, &lambda_sky[ell], &mu_sky[ell], &psi_sky[ell], &mig_out_sky[ell], &g_sky[ell])?;
    }
    Some(cur)
}

/// Port of `rescale` (bdmm.ts:335-341): divide the g-vector by its max abs value; return ln(max) (the
/// only det-math in the flow). max≤0/non-finite ⇒ leave unscaled, return 0.
fn bdmm_rescale(g: &mut [f64]) -> f64 {
    let mut m = 0.0f64;
    for &x in g.iter() {
        let a = x.abs();
        if a > m {
            m = a;
        }
    }
    if !(m > 0.0) || !m.is_finite() {
        return 0.0;
    }
    for x in g.iter_mut() {
        *x /= m;
    }
    m.dln()
}

/// Max internal-node (degree>1) age — the origin/root age (bdmmEventCount.rootAge). 0 if no internal node.
fn bdmm_root_age(tree: &Tree, node_times: &FxHashMap<Node, f64>) -> f64 {
    let mut root_age = f64::NEG_INFINITY;
    for &n in get_tree_nodes(tree).iter() {
        if degree(n, tree) > 1 {
            let t = *node_times.get(&n).expect("bdmm: missing node age");
            if t > root_age {
                root_age = t;
            }
        }
    }
    if root_age.is_finite() {
        root_age
    } else {
        0.0
    }
}

// --- dated-topology moves (timeValidSlide / timeValidSlideMtm; `ts/timetree/topology.ts`) ---------
// The dated branch of the reattach machinery: regraft a subtree to a TIME-VALID attachment edge (age
// windows respect node ages) under a UCLN clock. Reuses the ported reattach weight + realign forward.

#[derive(Clone, Debug)]
struct TimeValidEdge {
    edge: BranchKey,
    parent: Node,
    child: Node,
    window_lo: f64,
    window_hi: f64,
    #[allow(dead_code)]
    width: f64,
}

/// Port of `ts/timetree/topology.ts timeValidEdges` (lines 57-81): every edge (p,n) whose parent age
/// `t_p` exceeds `max(x_age, t_n)` — a time-valid attachment window `[max(x_age,t_n), t_p]`. Sorted by
/// canonical BranchKey (LOAD-BEARING: the move rng-indexes this list ⇒ content-order, not hash-order).
fn time_valid_edges(tree: &Tree, node_times: &FxHashMap<Node, f64>, root: Node, x_age: f64) -> Vec<TimeValidEdge> {
    let dir = directed_topology(tree, root);
    let mut out: Vec<TimeValidEdge> = Vec::new();
    for &n in get_tree_nodes(tree).iter() {
        if n == root {
            continue;
        }
        let p = match dir.parent.get(&n) {
            Some(&p) => p,
            None => continue,
        };
        let t_p = *node_times.get(&p).expect("timeValidEdges: missing parent age");
        let t_n = *node_times.get(&n).expect("timeValidEdges: missing child age");
        let lo = x_age.max(t_n);
        if t_p > lo {
            out.push(TimeValidEdge { edge: make_branch_key(p, n), parent: p, child: n, window_lo: lo, window_hi: t_p, width: t_p - lo });
        }
    }
    out.sort_unstable_by_key(|e| e.edge); // canonical BranchKey order
    out
}

/// BFS hop-distances from `source` over the (undirected) tree adjacency — the reach filter's node
/// depths (port of the `topology.ts` reach BFS). Only used when `slide_reach` is finite (default ∞ ⇒
/// never called). Nodes unreachable (disconnected) are absent ⇒ treated as ∞ by the caller.
fn bfs_node_depths(tree: &Tree, source: Node) -> FxHashMap<Node, f64> {
    let mut adj: FxHashMap<Node, Vec<Node>> = FxHashMap::default();
    for &bk in tree.iter() {
        let (a, b) = parse_branch(bk);
        adj.entry(a).or_default().push(b);
        adj.entry(b).or_default().push(a);
    }
    let mut depth: FxHashMap<Node, f64> = FxHashMap::default();
    depth.insert(source, 0.0);
    let mut queue = std::collections::VecDeque::new();
    queue.push_back(source);
    while let Some(u) = queue.pop_front() {
        let du = depth[&u];
        if let Some(nbrs) = adj.get(&u) {
            for &v in nbrs {
                if !depth.contains_key(&v) {
                    depth.insert(v, du + 1.0);
                    queue.push_back(v);
                }
            }
        }
    }
    depth
}

struct BdmmEvent {
    node: Node,
    age: f64,
    sample: bool,
}

/// Port of `bdmmLogDensitySkyline` (bdmm.ts:390-520): the assembled multi-type BD-migration tree density.
/// Builds the sampling/coalescence event timeline, integrates the E-system once over [0,rootAge], then
/// walks young→old carrying a per-lineage g-vector (leaf = one-hot ψ; coalescence = flow both children up
/// + λ-merge, log-rescaling each), reads out logSumExp_i(ln π_i + ln g_root,i)+logD, and conditions on
/// sampling. `type_of` is TOTAL over leaves (a missing/invalid leaf type PANICS — matches the TS throw).
#[allow(clippy::too_many_arguments)]
fn bdmm_log_density_skyline(tree: &Tree, node_times: &FxHashMap<Node, f64>, type_of: &FxHashMap<Node, usize>, k: usize, change_times_asc: &[f64], lambda_sky: &[Vec<f64>], mu_sky: &[Vec<f64>], psi_sky: &[Vec<f64>], mig_offdiag: &[f64], rho: &[f64], condition_on_sampling: bool, origin_prior: Option<&[f64]>, sub_steps: Option<usize>, mig_offdiag_sky: Option<&[Vec<f64>]>) -> f64 {
    if k < 1 {
        return f64::NEG_INFINITY;
    }
    let l = lambda_sky.len();
    if l < 1 || mu_sky.len() != l || psi_sky.len() != l {
        return f64::NEG_INFINITY;
    }
    if change_times_asc.len() != l - 1 {
        return f64::NEG_INFINITY;
    }
    for ell in 0..l {
        for i in 0..k {
            if !(lambda_sky[ell][i] > 0.0) || !lambda_sky[ell][i].is_finite() {
                return f64::NEG_INFINITY;
            }
            if !(mu_sky[ell][i] >= 0.0) || !mu_sky[ell][i].is_finite() {
                return f64::NEG_INFINITY;
            }
            if !(psi_sky[ell][i] >= 0.0) || !psi_sky[ell][i].is_finite() {
                return f64::NEG_INFINITY;
            }
        }
    }
    for &mm in mig_offdiag {
        if !(mm >= 0.0) || !mm.is_finite() {
            return f64::NEG_INFINITY;
        }
    }
    if let Some(ms) = mig_offdiag_sky {
        if ms.len() != l {
            return f64::NEG_INFINITY;
        }
        for row in ms {
            for &mm in row {
                if !(mm >= 0.0) || !mm.is_finite() {
                    return f64::NEG_INFINITY;
                }
            }
        }
    }
    // Build events; find root (argmax internal age).
    let mut events: Vec<BdmmEvent> = Vec::new();
    let mut root: Option<Node> = None;
    let mut root_age = f64::NEG_INFINITY;
    let (mut n_leaf, mut n_internal) = (0usize, 0usize);
    for &n in get_tree_nodes(tree).iter() {
        let t = *node_times.get(&n).expect("bdmm: missing node age");
        if degree(n, tree) <= 1 {
            n_leaf += 1;
            let ty = *type_of.get(&n).unwrap_or_else(|| panic!("bdmm: leaf {n} has no type"));
            if ty >= k {
                panic!("bdmm: leaf {n} type {ty} out of range (K={k})");
            }
            events.push(BdmmEvent { node: n, age: t, sample: true });
        } else {
            n_internal += 1;
            events.push(BdmmEvent { node: n, age: t, sample: false });
            if t > root_age {
                root_age = t;
                root = Some(n);
            }
        }
    }
    let root = match root {
        Some(r) => r,
        None => return f64::NEG_INFINITY,
    };
    if n_internal != n_leaf - 1 {
        return f64::NEG_INFINITY;
    }
    if !(root_age > 0.0) || !root_age.is_finite() {
        return f64::NEG_INFINITY;
    }
    // Per-interval migration generators (shared G unless skyline overrides).
    let g_sky: Vec<Vec<Vec<f64>>> = match mig_offdiag_sky {
        Some(ms) => ms.iter().map(|m| bdmm_migration_generator(m, k)).collect(),
        None => {
            let g0 = bdmm_migration_generator(mig_offdiag, k);
            vec![g0; l]
        }
    };
    let mig_out_sky: Vec<Vec<f64>> = g_sky.iter().map(|g| (0..k).map(|i| -g[i][i]).collect()).collect();
    let grid = match bdmm_esystem_skyline(k, change_times_asc, lambda_sky, mu_sky, psi_sky, rho, root_age, events.len(), sub_steps, &g_sky, &mig_out_sky) {
        Some(gr) => gr,
        None => return f64::NEG_INFINITY,
    };
    // Sort events young→old; at ties a sampling precedes a coalescence (stable; ages distinct in practice).
    events.sort_by(|a, b| {
        a.age.partial_cmp(&b.age).unwrap_or(std::cmp::Ordering::Equal).then_with(|| match (a.sample, b.sample) {
            (x, y) if x == y => std::cmp::Ordering::Equal,
            (true, _) => std::cmp::Ordering::Less,
            _ => std::cmp::Ordering::Greater,
        })
    });
    let dir = directed_topology(tree, root);
    let mut g_map: FxHashMap<Node, Vec<f64>> = FxHashMap::default();
    let mut g_age: FxHashMap<Node, f64> = FxHashMap::default();
    let mut extant: FxHashSet<Node> = FxHashSet::default();
    let mut log_d = 0.0f64;
    for ev in &events {
        if ev.sample {
            let ty = *type_of.get(&ev.node).unwrap();
            let psi = &psi_sky[bdsky_interval_of(ev.age, change_times_asc)];
            let mut v = vec![0.0f64; k];
            v[ty] = psi[ty];
            g_map.insert(ev.node, v);
            g_age.insert(ev.node, ev.age);
            extant.insert(ev.node);
        } else {
            let kids = dir.children.get(&ev.node).cloned().unwrap_or_default();
            if kids.len() != 2 {
                return f64::NEG_INFINITY;
            }
            let mut flowed: Vec<Vec<f64>> = Vec::with_capacity(2);
            for &c in &kids {
                let gc = g_map.get(&c).expect("bdmm: child not yet extant").clone();
                let ac = *g_age.get(&c).expect("bdmm: child age missing");
                let mut fl = match bdmm_flow_branch_sky(&gc, ac, ev.age, &grid, k, lambda_sky, mu_sky, psi_sky, &mig_out_sky, &g_sky, change_times_asc) {
                    Some(f) => f,
                    None => return f64::NEG_INFINITY,
                };
                log_d += bdmm_rescale(&mut fl);
                flowed.push(fl);
                extant.remove(&c);
            }
            let lambda = &lambda_sky[bdsky_interval_of(ev.age, change_times_asc)];
            let mut merged = vec![0.0f64; k];
            for i in 0..k {
                merged[i] = lambda[i] * flowed[0][i] * flowed[1][i];
            }
            log_d += bdmm_rescale(&mut merged);
            g_map.insert(ev.node, merged);
            g_age.insert(ev.node, ev.age);
            extant.insert(ev.node);
        }
    }
    if extant.len() != 1 {
        return f64::NEG_INFINITY;
    }
    let root_g = g_map.get(&root).unwrap();
    let uniform = vec![1.0 / k as f64; k];
    let pi: &[f64] = origin_prior.unwrap_or(&uniform);
    if pi.len() != k {
        return f64::NEG_INFINITY;
    }
    let mut terms: Vec<f64> = Vec::new();
    for i in 0..k {
        if !(pi[i] >= 0.0) || !pi[i].is_finite() {
            return f64::NEG_INFINITY;
        }
        if root_g[i] > 0.0 && pi[i] > 0.0 {
            terms.push(pi[i].dln() + root_g[i].dln());
        }
    }
    if terms.is_empty() {
        return f64::NEG_INFINITY;
    }
    let mut lp = log_d + log_sum_exp(&terms);
    if condition_on_sampling {
        let e_origin = bdmm_e_at(&grid, root_age);
        let mut sum_pi_e = 0.0f64;
        for i in 0..k {
            sum_pi_e += pi[i] * e_origin[i];
        }
        let one_minus = 1.0 - sum_pi_e;
        if !(one_minus > 0.0) || !one_minus.is_finite() {
            return f64::NEG_INFINITY;
        }
        lp -= one_minus.dln();
    }
    if !lp.is_finite() {
        return f64::NEG_INFINITY;
    }
    lp
}

// --- EpiInf (exact stochastic-epidemic tree density, Vaughan et al. 2019; `ts/timetree/epiinf.ts`,
// `\secref{epiinf}`) ------------------------------------------------------------------------------
// v1 scope = the analytically tractable LINEAR birth-death-sampling limit = the serially-sampled BD
// density, assembled from a NUMERICAL RK4 integration of the master-equation ODEs (E, logQ) instead
// of the FBD closed form. Reparam R_e/δ/s; ρ default 0 (serial epidemic); origin = root age. The
// whole ODE/RK4 path is pure f64 (NO det-math); the density's only transcendentals are ln(ρ/λ/ψ/1−E).

const EPIINF_E_TOL: f64 = 1e-9; // epiinf.ts:54 — allowed E overshoot beyond [0,1] before rejecting

/// serde default for `epiinf_substeps`: −1 ⇒ None ⇒ 100 (TS `subSteps ?? 100`).
fn epiinf_substeps_default() -> i64 {
    -1
}

/// Port of `ts/timetree/epiinf.ts integrateEpiinfEQ` (lines 81-121): integrate E(τ), logQ(τ) by RK4
/// SEGMENT-BY-SEGMENT between the sorted required ages, `sub` steps PER SEGMENT (default 100), reading
/// (E, logQ) at each required age. dE/dτ=μ−(λ+μ+ψ)E+λE²; d(logQ)/dτ=2λE−(λ+μ+ψ). Pure f64 — NO det-math.
/// `required_ages_asc` must be ascending, distinct, >0. Returns (E_out, logQ_out) parallel to it, or None.
fn integrate_epiinf_eq(lambda: f64, mu: f64, psi: f64, rho: f64, required_ages_asc: &[f64], sub_steps: Option<usize>) -> Option<(Vec<f64>, Vec<f64>)> {
    if !(lambda > 0.0) || !lambda.is_finite() {
        return None;
    }
    if !(mu >= 0.0) || !mu.is_finite() {
        return None;
    }
    if !(psi >= 0.0) || !psi.is_finite() {
        return None;
    }
    if !(rho >= 0.0) || !(rho <= 1.0) || !rho.is_finite() {
        return None;
    }
    let tot = lambda + mu + psi;
    let d_e = |e: f64| mu - tot * e + lambda * e * e;
    let d_l = |e: f64| 2.0 * lambda * e - tot;
    let sub = std::cmp::max(1usize, sub_steps.unwrap_or(100));
    let mut tau = 0.0f64;
    let mut e = 1.0 - rho; // E(0) = 1 − ρ
    let mut l = 0.0f64; // logQ(0) = 0
    let mut e_out: Vec<f64> = Vec::with_capacity(required_ages_asc.len());
    let mut l_out: Vec<f64> = Vec::with_capacity(required_ages_asc.len());
    for &target in required_ages_asc {
        if !(target >= tau) || !target.is_finite() {
            return None;
        }
        let h = (target - tau) / sub as f64;
        for _ in 0..sub {
            // RK4 on the coupled (E, logQ); logQ's slope depends on E only (arg = E advanced by the E-slope).
            let k1e = d_e(e);
            let k1l = d_l(e);
            let k2e = d_e(e + h / 2.0 * k1e);
            let k2l = d_l(e + h / 2.0 * k1e);
            let k3e = d_e(e + h / 2.0 * k2e);
            let k3l = d_l(e + h / 2.0 * k2e);
            let k4e = d_e(e + h * k3e);
            let k4l = d_l(e + h * k3e);
            e += h / 6.0 * (k1e + 2.0 * k2e + 2.0 * k3e + k4e);
            l += h / 6.0 * (k1l + 2.0 * k2l + 2.0 * k3l + k4l);
            if !e.is_finite() || !l.is_finite() {
                return None;
            }
            if e < -EPIINF_E_TOL || e > 1.0 + EPIINF_E_TOL {
                return None;
            }
        }
        tau = target;
        e_out.push(e);
        l_out.push(l);
    }
    Some((e_out, l_out))
}

/// Port of `ts/timetree/epiinf.ts epiinfLogDensity` (lines 137-194): the serial-BD density assembled
/// from the numerically-integrated (E, logQ). origin = root age. The AGE-0-SERIAL-TIP LANDMINE: only
/// ages > 0 enter the required-age set (rootAge always); logQ(0)=0 ⇒ an age-0 serial tip contributes 0.
#[allow(clippy::too_many_arguments)]
fn epiinf_log_density(re: f64, delta: f64, s: f64, rho: f64, internal_ages_asc: &[f64], serial_tip_ages: &[f64], n_extant: usize, condition_on_sampling: bool, sub_steps: Option<usize>) -> f64 {
    if !(re > 0.0) || !re.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(delta > 0.0) || !delta.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(s > 0.0) || !(s < 1.0) {
        return f64::NEG_INFINITY;
    }
    if !(rho >= 0.0) || !(rho <= 1.0) || !rho.is_finite() {
        return f64::NEG_INFINITY;
    }
    let (lambda, mu, psi) = lambda_mu_psi_from_re_delta_s(re, delta, s);
    if !(psi > 0.0) {
        return f64::NEG_INFINITY; // a serial-sampling model needs ψ>0
    }
    let n_internal = internal_ages_asc.len();
    let n_serial = serial_tip_ages.len();
    let n = n_extant + n_serial;
    if n_internal < 1 || n < 2 {
        return f64::NEG_INFINITY;
    }
    if n_internal != n - 1 {
        return f64::NEG_INFINITY;
    }
    if rho == 0.0 && n_extant > 0 {
        return f64::NEG_INFINITY;
    }
    let root_age = internal_ages_asc[n_internal - 1];
    if !(root_age > 0.0) {
        return f64::NEG_INFINITY;
    }
    // Collect the distinct ages > 0 where E/logQ are needed (all branching + serial-tip ages + root),
    // sorted ascending (== TS Set-then-sort). Age 0 is EXCLUDED (logQ(0)=0 handled below).
    let mut ages: Vec<f64> = Vec::new();
    for &t in internal_ages_asc {
        if !(t >= 0.0) || !t.is_finite() {
            return f64::NEG_INFINITY;
        }
        if t > 0.0 {
            ages.push(t);
        }
    }
    for &y in serial_tip_ages {
        if !(y >= 0.0) || !y.is_finite() {
            return f64::NEG_INFINITY;
        }
        if y > 0.0 {
            ages.push(y);
        }
    }
    ages.push(root_age);
    ages.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    ages.dedup(); // sorted ⇒ removes all duplicates (== TS Set)
    let (e_vec, log_q_vec) = match integrate_epiinf_eq(lambda, mu, psi, rho, &ages, sub_steps) {
        Some(v) => v,
        None => return f64::NEG_INFINITY,
    };
    // ages is sorted+distinct ⇒ binary_search returns the exact index (the TS idxOf Map).
    let idx_of = |age: f64| ages.binary_search_by(|a| a.partial_cmp(&age).unwrap_or(std::cmp::Ordering::Equal)).expect("required age present in the integrated set");
    let log_q_at = |age: f64| if age == 0.0 { 0.0 } else { log_q_vec[idx_of(age)] };
    // Assembly (order matters): grouped prefactors, then Σ logQ(internal), + logQ(root), − Σ logQ(serial).
    let mut lp = (if n_extant > 0 { n_extant as f64 * rho.dln() } else { 0.0 }) + (n - 1) as f64 * lambda.dln() + (if n_serial > 0 { n_serial as f64 * psi.dln() } else { 0.0 });
    for &t in internal_ages_asc {
        lp += log_q_at(t);
    }
    lp += log_q_at(root_age);
    for &y in serial_tip_ages {
        lp -= log_q_at(y);
    }
    if condition_on_sampling {
        let one_minus_e = 1.0 - e_vec[idx_of(root_age)];
        if !(one_minus_e > 0.0) || !one_minus_e.is_finite() {
            return f64::NEG_INFINITY;
        }
        lp -= one_minus_e.dln();
    }
    if !lp.is_finite() {
        return f64::NEG_INFINITY;
    }
    lp
}

/// Port of `ts/timetree/clocks.ts lognormalLogDensity`: `log x ~ N(M, σ²)` ⇒
/// `−ln(x) − ln(σ) − ½ln(2π) − ½·((ln x − M)/σ)²`. Exact TS op order.
fn lognormal_log_density(x: f64, m: f64, sigma: f64) -> f64 {
    if !(x > 0.0) || !(sigma > 0.0) {
        return f64::NEG_INFINITY;
    }
    let log_sqrt_2pi = 0.5 * (2.0 * std::f64::consts::PI).dln();
    let z = (x.dln() - m) / sigma;
    -x.dln() - sigma.dln() - log_sqrt_2pi - 0.5 * z * z
}

/// Port of `ts/timetree/clocks.ts commonClockRate`: the single shared strict rate, reading
/// the FIRST entry (the runner asserts all-equal; the engine's strict moves keep them equal
/// by construction, so reading the first is sufficient and avoids a spurious ULP tie-check).
fn common_clock_rate(clock_rates: &FxHashMap<BranchKey, f64>) -> f64 {
    *clock_rates.values().next().expect("strictClock: tree.clockRates is empty")
}

/// Port of `ts/timetree/moves.ts timeOrderValid`: every non-root node strictly younger
/// than its parent (`t_parent > t_n`). Used by the scale-about-origin moves' `−∞` guard.
fn time_order_valid(node_times: &FxHashMap<Node, f64>, dir: &Directed, root: Node, tree: &Tree) -> bool {
    for &n in get_tree_nodes(tree).iter() {
        if n == root {
            continue;
        }
        let p = *dir.parent.get(&n).unwrap();
        let tp = *node_times.get(&p).unwrap();
        let tn = *node_times.get(&n).unwrap();
        if !(tp > tn) {
            return false;
        }
    }
    true
}

/// Non-root internal nodes (degree > 1, ≠ root), canonical ascending id order — the
/// nodeHeightSlide candidate list (`ts/timetree/moves.ts nonRootInternalNodes`).
fn non_root_internal_nodes(tree: &Tree, root: Node) -> Vec<Node> {
    let mut out: Vec<Node> = get_tree_nodes(tree)
        .into_iter()
        .filter(|&n| n != root && degree(n, tree) > 1)
        .collect();
    // CANONICAL ascending order — this is rng-INDEXED (`candidates[floor(rng·len)]`), so it MUST match
    // TS `nonRootInternalNodes` (which iterates the ascending-sorted `GetTreeNodes`).  `get_tree_nodes`
    // returns FxHashSet iteration (hash) order, so an explicit sort is required (canonical-enumeration
    // discipline — [[canonical-enumeration-ledger-reproducibility]]).
    out.sort_unstable();
    out
}

struct MascoEvent {
    node: Node,
    age: f64,
    sample: bool,
}

/// Port of `mascotLogDensity` (ts/phylogeo/mascot.ts) — the MASCOT structured-coalescent log-density
/// (the DATA part; the Ne / migration priors are folded in by the `Masco` arm of `tree_prior_log_density`).
///
/// PURE (no rng).  BIT-IDENTICAL to the TS reference by construction: same shared Padé expm
/// (`matexp_pade::expm_pade13`), same ASCENDING node-id event build + STABLE sort, same order-preserving
/// `extant` Vec feeding the pairwise no-coalescence penalty (the #1 f64-accumulation canary), same
/// LEFT-point interval `1/Ne`, and `DetMath::dln` as the ONLY transcendental (the coalescence-rate log —
/// the expm interior is pure `+,−,*,/`).  `skyline = Some((change_times_asc, ne_by_interval))` gives a
/// piecewise-constant `Ne_i(t)`; `None` ⇒ ONE interval reusing `ne` (bit-identical to the pre-skyline path).
#[allow(clippy::too_many_arguments)]
fn masco_log_density(
    tree: &Tree,
    node_times: &FxHashMap<Node, f64>,
    deme_of: &FxHashMap<Node, usize>,
    ne: &[f64],
    mig_offdiag: &[f64],
    nsub: usize,
    skyline: Option<(&[f64], &[Vec<f64>])>,
) -> f64 {
    let k = ne.len();
    // Per-interval per-deme sizes: no skyline ⇒ ONE interval reusing `ne`.
    let empty_ct: Vec<f64> = Vec::new();
    let default_ne_by_interval: Vec<Vec<f64>> = vec![ne.to_vec()];
    let (change_times_asc, ne_by_interval): (&[f64], &[Vec<f64>]) = match skyline {
        Some((ct, nbi)) => (ct, nbi),
        None => (&empty_ct, &default_ne_by_interval),
    };
    for row in ne_by_interval.iter() {
        if row.len() != k {
            return f64::NEG_INFINITY;
        }
        for &nev in row.iter() {
            if !(nev > 0.0) || !nev.is_finite() {
                return f64::NEG_INFINITY;
            }
        }
    }
    let inv_ne_by_interval: Vec<Vec<f64>> =
        ne_by_interval.iter().map(|row| row.iter().map(|&x| 1.0 / x).collect()).collect();
    let inv_ne_at = |age: f64| -> &Vec<f64> { &inv_ne_by_interval[bdsky_interval_of(age, change_times_asc)] };

    let g = bdmm_migration_generator(mig_offdiag, k);
    let gt = crate::matexp_pade::transpose_dense(&g); // p evolves as dp/dt = Gᵀ p

    // Build events in ASCENDING node-id order (TS GetTreeNodes sorts ascending) — the stable sort below
    // then preserves this order at (age, sample-type) ties, which feeds the extant-Vec canary.
    let mut nodes: Vec<Node> = get_tree_nodes(tree).into_iter().collect();
    nodes.sort_unstable();
    let mut events: Vec<MascoEvent> = Vec::with_capacity(nodes.len());
    let mut root: Option<Node> = None;
    let mut root_age = f64::NEG_INFINITY;
    for &n in &nodes {
        let t = *node_times.get(&n).expect("mascotLogDensity: missing age for node");
        if degree(n, tree) <= 1 {
            let d = *deme_of.get(&n).unwrap_or_else(|| panic!("mascotLogDensity: leaf {n} has no valid deme"));
            if d >= k {
                panic!("mascotLogDensity: leaf {n} deme {d} out of range (K={k})");
            }
            events.push(MascoEvent { node: n, age: t, sample: true });
        } else {
            events.push(MascoEvent { node: n, age: t, sample: false });
            if t > root_age {
                root_age = t;
                root = Some(n);
            }
        }
    }
    let root = match root {
        Some(r) => r,
        None => return 0.0, // a single leaf (no coalescences)
    };
    // Sort by age; at ties a sampling precedes a coalescence (STABLE ⇒ ascending-id build order kept).
    events.sort_by(|a, b| {
        a.age.partial_cmp(&b.age).unwrap_or(std::cmp::Ordering::Equal).then_with(|| match (a.sample, b.sample) {
            (x, y) if x == y => std::cmp::Ordering::Equal,
            (true, _) => std::cmp::Ordering::Less,
            _ => std::cmp::Ordering::Greater,
        })
    });
    let dir = directed_topology(tree, root);

    let mut p: FxHashMap<Node, Vec<f64>> = FxHashMap::default();
    let mut extant: Vec<Node> = Vec::new(); // ORDER-PRESERVING (the #1 canary) — never a HashSet
    let mut log_d = 0.0f64;
    let mut prev_age = events[0].age;
    for ev in &events {
        let w = ev.age - prev_age;
        if w < 0.0 {
            return f64::NEG_INFINITY; // time-order violation
        }
        if w > 0.0 && !extant.is_empty() {
            let substep = extant.len() >= 2;
            let steps = if substep { nsub } else { 1 };
            let dt = w / steps as f64;
            let pstep = crate::matexp_pade::expm_pade13(&crate::matexp_pade::scale_mat(&gt, dt));
            let ext = extant.clone(); // insertion order snapshot
            for s in 0..steps {
                if substep {
                    let inv_ne = inv_ne_at(prev_age + s as f64 * dt); // LEFT-point interval Ne(t)
                    let mut rate = 0.0f64;
                    for i in 0..ext.len() {
                        for j in (i + 1)..ext.len() {
                            let pa = p.get(&ext[i]).unwrap();
                            let pb = p.get(&ext[j]).unwrap();
                            let mut r = 0.0f64;
                            for kk in 0..k {
                                r += inv_ne[kk] * pa[kk] * pb[kk];
                            }
                            rate += r;
                        }
                    }
                    log_d -= rate * dt;
                }
                for n in &ext {
                    let nv = crate::matexp_pade::mat_vec(&pstep, p.get(n).unwrap());
                    p.insert(*n, nv);
                }
            }
        }
        if ev.sample {
            let d = *deme_of.get(&ev.node).unwrap();
            let mut v = vec![0.0f64; k];
            v[d] = 1.0;
            p.insert(ev.node, v);
            extant.push(ev.node);
        } else {
            let kids = dir.children.get(&ev.node).cloned().unwrap_or_default();
            if kids.len() != 2 {
                return f64::NEG_INFINITY;
            }
            let (c1, c2) = (kids[0], kids[1]);
            let pa = p.get(&c1).unwrap().clone();
            let pb = p.get(&c2).unwrap().clone();
            let inv_ne = inv_ne_at(ev.age); // interval Ne(t) at the coalescence age
            let mut lambda = 0.0f64;
            let mut merged = vec![0.0f64; k];
            for kk in 0..k {
                let m = inv_ne[kk] * pa[kk] * pb[kk];
                merged[kk] = m;
                lambda += m;
            }
            if !(lambda > 0.0) {
                return f64::NEG_INFINITY; // the two lineages share no deme support
            }
            log_d += lambda.dln();
            for kk in 0..k {
                merged[kk] /= lambda;
            }
            extant.retain(|&x| x != c1 && x != c2); // order-preserving removal
            p.insert(ev.node, merged);
            extant.push(ev.node);
        }
        prev_age = ev.age;
    }
    log_d
}

/// The full Mode-2 prior = the runner's `sumPrior` for a coalescent + strict-clock chain:
/// `coalescentLogDensityFromS(S,N,Ne) + [neHyperLogPrior(Ne) if sampled] + lognormal(ρ,M,σ)`.
/// (timeTreeMovesTerm.logProb = 0.) Order matches TS priorTerms = [coalescent, strictClock, moves].
/// The tree-prior term's `logProb` (priorTerms[0]) — dispatched on the discriminant.  The one
/// tree-prior-SPECIFIC density term; `mode2_log_prior` adds the shared clock term on top.
fn tree_prior_log_density(m2: &Mode2State, tree: &Tree) -> f64 {
    match m2.tree_prior_kind {
        TreePriorKind::Coalescent => {
            let (n, s) = coalescent_intervals(tree, &m2.node_times);
            // constantCoalescentTerm.logProb = coalescentLogDensityFromS + (neHyperLogPrior if sampled Ne).
            let mut coal = coalescent_log_density(n, m2.ne, s);
            if m2.sample_ne {
                coal += ne_hyper_log_prior(m2.ne, m2.ne_hyper_rate);
            }
            coal
        }
        TreePriorKind::Yule => {
            let (n, tree_len, root_age) = yule_tree_stats(tree, &m2.node_times);
            if m2.sample_yule_lambda {
                // yuleTerm.logProb = yuleLogDensity + lambdaLogPrior + rootAgeLogPrior (this sum order).
                yule_log_density(n, tree_len, m2.yule_lambda)
                    + yule_lambda_log_prior(m2.yule_lambda, m2.yule_lambda_prior_rate)
                    + root_age_log_prior(root_age, m2.yule_root_age_prior_rate)
            } else {
                // yuleTermFixedLambda.logProb = yuleLogDensity + rootAgeLogPrior — NO λ-prior (λ is a
                // FIXED constant, not a random variable), mirroring constantCoalescentTermFixedNe.
                yule_log_density(n, tree_len, m2.yule_lambda) + root_age_log_prior(root_age, m2.yule_root_age_prior_rate)
            }
        }
        TreePriorKind::GrowthExp => {
            let (n, internal_ages, intervals) = coalescent_interval_list(tree, &m2.node_times);
            let density = growth_coalescent_exp_log_density(&intervals, &internal_ages, n, m2.growth_ne0, m2.growth_rate);
            if m2.sample_growth {
                // growthCoalescentExpTerm.logProb = density + neHyperLogPrior + growthRateLogPrior.
                density
                    + ne_hyper_log_prior(m2.growth_ne0, m2.growth_ne_hyper_rate)
                    + growth_rate_log_prior(m2.growth_rate, m2.growth_rate_sd)
            } else {
                // growthCoalescentExpTermFixed.logProb = density only (no hyperpriors, no moves).
                density
            }
        }
        TreePriorKind::GrowthLogistic => {
            let (_n, internal_ages, intervals) = coalescent_interval_list(tree, &m2.node_times);
            let density = growth_coalescent_logistic_log_density(&intervals, &internal_ages, m2.growth_n0, m2.growth_k, m2.growth_rate);
            if m2.sample_growth {
                // growthCoalescentLogisticTerm.logProb = density + neHyper(N0) + neHyper(K) + growthRatePrior.
                density
                    + ne_hyper_log_prior(m2.growth_n0, m2.growth_n0_hyper_rate)
                    + ne_hyper_log_prior(m2.growth_k, m2.growth_k_hyper_rate)
                    + growth_rate_log_prior(m2.growth_rate, m2.growth_rate_sd)
            } else {
                density
            }
        }
        TreePriorKind::BirthDeath => {
            // birthDeathTerm.logProb: guards d>0 / 0≤ε<1 (−∞), then density + d~Exp + [ε~Uniform ⇒ +0]
            // + rootAgePrior.  Fixed variant (sample_bd=false) = density + rootAgePrior only.
            if m2.sample_bd && (!(m2.bd_diversification > 0.0) || !m2.bd_diversification.is_finite()) {
                return f64::NEG_INFINITY;
            }
            if m2.sample_bd && (!(m2.bd_turnover >= 0.0) || !(m2.bd_turnover < 1.0)) {
                return f64::NEG_INFINITY;
            }
            let (lambda, mu) = lambda_mu_from_diversification_turnover(m2.bd_diversification, m2.bd_turnover);
            let (n, internal_ages, _iv) = coalescent_interval_list(tree, &m2.node_times);
            let root_age = internal_ages.last().copied().unwrap_or(0.0);
            let density = birth_death_log_density(&internal_ages, n, lambda, mu, m2.bd_rho, m2.bd_condition_on_survival);
            if m2.sample_bd {
                // +(ln dRate − dRate·d) [d~Exp] + 0 [ε~Uniform, +0.0 is identity ⇒ omitted] + rootAgePrior.
                density
                    + (m2.bd_diversification_prior_rate.dln() - m2.bd_diversification_prior_rate * m2.bd_diversification)
                    + root_age_log_prior(root_age, m2.bd_root_age_prior_rate)
            } else {
                // birthDeathTermFixed.logProb = density + rootAgePrior (λ,μ fixed — no d-prior).
                density + root_age_log_prior(root_age, m2.bd_root_age_prior_rate)
            }
        }
        TreePriorKind::Fbd => {
            // fbdTerm.logProb (removal r=1): guards d>0/0≤ε<1/ψ>0, then fbdLogDensity + paramPrior +
            // rootAgePrior, where paramPrior = (ln dRate − dRate·d) + [ε~Uniform +0 omitted] +
            // (ln psiRate − psiRate·ψ).  Fixed variant (sample_fbd=false) = density + rootAgePrior.
            // Reuses bd_diversification/bd_turnover (d,ε) + bd_diversification_prior_rate (dRate) +
            // bd_rho (ρ) + bd_root_age_prior_rate.
            if m2.sample_fbd && (!(m2.bd_diversification > 0.0) || !m2.bd_diversification.is_finite()) {
                return f64::NEG_INFINITY;
            }
            if m2.sample_fbd && (!(m2.bd_turnover >= 0.0) || !(m2.bd_turnover < 1.0)) {
                return f64::NEG_INFINITY;
            }
            if m2.sample_fbd && (!(m2.fbd_serial_rate > 0.0) || !m2.fbd_serial_rate.is_finite()) {
                return f64::NEG_INFINITY;
            }
            let (lambda, mu) = lambda_mu_from_diversification_turnover(m2.bd_diversification, m2.bd_turnover);
            // Inc 18: r<1 ⇒ the sampled-ancestor density (fbd_log_density_sa over the SA-classified stats);
            // r≥1 ⇒ the EXISTING Inc-7 path (byte-identical — the SA form differs by ~1e-14 f64 association,
            // so routing r=1 through fbd_log_density_sa would inject a canary).
            let (density, root_age) = if m2.fbd_removal_prob < 1.0 {
                let (n_extant, serial_tip_ages, sa_ages, internal_ages) = fbd_tree_stats_sa(tree, &m2.node_times, &m2.sampled_ancestors);
                let root_age = internal_ages.last().copied().unwrap_or(0.0);
                (fbd_log_density_sa(&internal_ages, &serial_tip_ages, &sa_ages, n_extant, lambda, mu, m2.fbd_serial_rate, m2.bd_rho, m2.fbd_removal_prob, m2.fbd_condition_on_sampling), root_age)
            } else {
                let (n_extant, serial_tip_ages, internal_ages) = fbd_tree_stats(tree, &m2.node_times);
                let root_age = internal_ages.last().copied().unwrap_or(0.0);
                (fbd_log_density(&internal_ages, &serial_tip_ages, n_extant, lambda, mu, m2.fbd_serial_rate, m2.bd_rho, m2.fbd_condition_on_sampling), root_age)
            };
            if m2.sample_fbd {
                let param_prior = (m2.bd_diversification_prior_rate.dln() - m2.bd_diversification_prior_rate * m2.bd_diversification)
                    + (m2.fbd_serial_rate_prior_rate.dln() - m2.fbd_serial_rate_prior_rate * m2.fbd_serial_rate);
                density + param_prior + root_age_log_prior(root_age, m2.bd_root_age_prior_rate)
            } else {
                density + root_age_log_prior(root_age, m2.bd_root_age_prior_rate)
            }
        }
        TreePriorKind::Bdsky => {
            // bdskyTerm.logProb: guards δ>0 / 0<s<1 / Re[i]>0 (−∞), then density + rePrior + δExp
            // + [s~Uniform ⇒ +0 omitted] + rootAgePrior.  Fixed variant = density + rootAgePrior.
            let l = m2.bdsky_re.len();
            let delta = m2.bdsky_delta;
            let s = m2.bdsky_s;
            if m2.sample_bdsky {
                if !(delta > 0.0) || !delta.is_finite() {
                    return f64::NEG_INFINITY;
                }
                if !(s > 0.0) || !(s < 1.0) {
                    return f64::NEG_INFINITY;
                }
            }
            let (n_extant, serial_tip_ages, internal_ages) = bdsky_tree_stats(tree, &m2.node_times, m2.bdsky_rho);
            let root_age = internal_ages.last().copied().unwrap_or(0.0);
            let change_times = if !m2.bdsky_change_times.is_empty() {
                m2.bdsky_change_times.clone()
            } else {
                equidistant_change_times(root_age, l)
            };
            let mut re_prior = 0.0f64;
            let mut lambda = Vec::with_capacity(l);
            let mut mu = Vec::with_capacity(l);
            let mut psi = Vec::with_capacity(l);
            for i in 0..l {
                let re = m2.bdsky_re[i];
                if m2.sample_bdsky {
                    if !(re > 0.0) || !re.is_finite() {
                        return f64::NEG_INFINITY;
                    }
                    re_prior += bdsky_log_normal_log_pdf(re, m2.bdsky_re_log_mean, m2.bdsky_re_log_sd);
                }
                let (ll, mm, pp) = lambda_mu_psi_from_re_delta_s(re, delta, s);
                lambda.push(ll);
                mu.push(mm);
                psi.push(pp);
            }
            let density = bdsky_log_density(
                &change_times, &lambda, &mu, &psi, m2.bdsky_rho,
                &internal_ages, &serial_tip_ages, n_extant, m2.bdsky_condition_on_sampling,
            );
            if m2.sample_bdsky {
                // density + rePrior + (ln deltaRate − deltaRate·δ) + [s~Uniform ⇒ +0 omitted] + rootAgePrior.
                density
                    + re_prior
                    + (m2.bdsky_delta_prior_rate.dln() - m2.bdsky_delta_prior_rate * delta)
                    + root_age_log_prior(root_age, m2.bdsky_root_age_prior_rate)
            } else {
                density + root_age_log_prior(root_age, m2.bdsky_root_age_prior_rate)
            }
        }
        TreePriorKind::Bdsir => {
            // bdsirTerm.logProb: guards R0>0/δ>0/0<s<1/N>0/N>#tips (SAMPLED term only), then density
            // (SIR-pinned rates → bdsky_log_density) + R0~LogNormal + δ~Exp + [s~Uniform +0 omitted]
            // + [N~LogNormal if sampled] + rootAgePrior.  Fixed variant = density + rootAgePrior.  I0=1.
            let r0 = m2.bdsir_r0;
            let delta = m2.bdsir_delta;
            let s_prop = m2.bdsir_s;
            let n = m2.bdsir_n;
            let l = m2.bdsir_intervals;
            let sub_steps = if m2.bdsir_substeps < 0 { None } else { Some(m2.bdsir_substeps as usize) };
            let (n_extant, serial_tip_ages, internal_ages) = bdsky_tree_stats(tree, &m2.node_times, m2.bdsir_rho);
            let root_age = internal_ages.last().copied().unwrap_or(0.0);
            if m2.sample_bdsir {
                if !(r0 > 0.0) || !r0.is_finite() {
                    return f64::NEG_INFINITY;
                }
                if !(delta > 0.0) || !delta.is_finite() {
                    return f64::NEG_INFINITY;
                }
                if !(s_prop > 0.0) || !(s_prop < 1.0) {
                    return f64::NEG_INFINITY;
                }
                if !(n > 0.0) || !n.is_finite() {
                    return f64::NEG_INFINITY;
                }
                let n_tips = n_extant + serial_tip_ages.len();
                if !(n > n_tips as f64) {
                    return f64::NEG_INFINITY; // N > #tips (sampled term only)
                }
            }
            let change_times = equidistant_change_times(root_age, l); // BDSIR always equidistant
            let density = bdsir_log_density(r0, delta, s_prop, n, 1.0, &change_times, &internal_ages, &serial_tip_ages, n_extant, m2.bdsir_rho, m2.bdsir_condition_on_sampling, sub_steps);
            if m2.sample_bdsir {
                density
                    + bdsky_log_normal_log_pdf(r0, m2.bdsir_r0_log_mean, m2.bdsir_r0_log_sd)
                    + (m2.bdsir_delta_prior_rate.dln() - m2.bdsir_delta_prior_rate * delta)
                    + (if m2.sample_bdsir_n { bdsky_log_normal_log_pdf(n, m2.bdsir_n_log_mean, m2.bdsir_n_log_sd) } else { 0.0 })
                    + root_age_log_prior(root_age, m2.bdsir_root_age_prior_rate)
            } else {
                density + root_age_log_prior(root_age, m2.bdsir_root_age_prior_rate)
            }
        }
        TreePriorKind::Phydyn => {
            // phydynTerm.logProb: guards R0>0/γ>0/origin>0/N>0/N>#leaves (SAMPLED term only), then the
            // SIR-coalescent density + R0~LogNormal + γ~Exp + origin~Exp + [N~LogNormal if sampled].
            // Fixed variant (phydynTermFixed) = density + origin~Exp (no N>#leaves guard, no R0/γ priors).
            // origin = a SAMPLED scalar (NOT the root age); I0 = 1.
            let r0 = m2.phydyn_r0;
            let gamma = m2.phydyn_gamma;
            let origin = m2.phydyn_origin;
            let n = m2.phydyn_n;
            let (n_leaves, internal_ages, intervals) = coalescent_interval_list(tree, &m2.node_times);
            let sub = if m2.phydyn_substeps < 0 { phydyn_substeps_for(r0, gamma, origin) } else { m2.phydyn_substeps as usize };
            if m2.sample_phydyn {
                if !(r0 > 0.0) || !r0.is_finite() {
                    return f64::NEG_INFINITY;
                }
                if !(gamma > 0.0) || !gamma.is_finite() {
                    return f64::NEG_INFINITY;
                }
                if !(origin > 0.0) || !origin.is_finite() {
                    return f64::NEG_INFINITY;
                }
                if !(n > 0.0) || !n.is_finite() {
                    return f64::NEG_INFINITY;
                }
                if !(n > n_leaves as f64) {
                    return f64::NEG_INFINITY; // N > #leaves (sampled term only)
                }
            }
            let density = phydyn_log_density(r0, gamma, n, 1.0, origin, &intervals, &internal_ages, n_leaves, sub);
            if m2.sample_phydyn {
                density
                    + bdsky_log_normal_log_pdf(r0, m2.phydyn_r0_log_mean, m2.phydyn_r0_log_sd)
                    + (m2.phydyn_gamma_prior_rate.dln() - m2.phydyn_gamma_prior_rate * gamma)
                    + root_age_log_prior(origin, m2.phydyn_origin_prior_rate)
                    + (if m2.sample_phydyn_n { bdsky_log_normal_log_pdf(n, m2.phydyn_n_log_mean, m2.phydyn_n_log_sd) } else { 0.0 })
            } else {
                density + root_age_log_prior(origin, m2.phydyn_origin_prior_rate)
            }
        }
        TreePriorKind::Epiinf => {
            // epiinfTerm.logProb: guards Re>0/δ>0/0<s<1 (SAMPLED only), then the serial-BD density (RK4
            // master-eq) + Re~LogNormal + δ~Exp + [s~Uniform +0 omitted] + rootAgePrior. Fixed variant
            // (epiinfTermFixed) = density + rootAgePrior only. origin = root age; ρ default 0.
            let re = m2.epiinf_re;
            let delta = m2.epiinf_delta;
            let s_prop = m2.epiinf_s;
            let sub_steps = if m2.epiinf_substeps < 0 { None } else { Some(m2.epiinf_substeps as usize) };
            let (n_extant, serial_tip_ages, internal_ages) = bdsky_tree_stats(tree, &m2.node_times, m2.epiinf_rho);
            let root_age = internal_ages.last().copied().unwrap_or(0.0);
            if m2.sample_epiinf {
                if !(re > 0.0) || !re.is_finite() {
                    return f64::NEG_INFINITY;
                }
                if !(delta > 0.0) || !delta.is_finite() {
                    return f64::NEG_INFINITY;
                }
                if !(s_prop > 0.0) || !(s_prop < 1.0) {
                    return f64::NEG_INFINITY;
                }
            }
            let density = epiinf_log_density(re, delta, s_prop, m2.epiinf_rho, &internal_ages, &serial_tip_ages, n_extant, m2.epiinf_condition_on_sampling, sub_steps);
            if m2.sample_epiinf {
                density
                    + bdsky_log_normal_log_pdf(re, m2.epiinf_re_log_mean, m2.epiinf_re_log_sd)
                    + (m2.epiinf_delta_prior_rate.dln() - m2.epiinf_delta_prior_rate * delta)
                    + root_age_log_prior(root_age, m2.epiinf_root_age_prior_rate)
            } else {
                density + root_age_log_prior(root_age, m2.epiinf_root_age_prior_rate)
            }
        }
        TreePriorKind::Bdmm => {
            // bdmmTerm.logProb (bdmm.ts logProb path): slot-length guards, δ~Exp (per interval) + s∈(0,1),
            // migration~Exp (iid over ALL entries), per-(interval,type) Re~LogNormal, optional origin-freq
            // ~Dirichlet, then the multi-type density + rootAgePrior. Sum order: density + rePrior +
            // deltaPrior [+ s Uniform ⇒ 0] + migPrior + originPrior + rootAgePrior.
            let k = m2.bdmm_k;
            let l = if !m2.bdmm_change_times.is_empty() { m2.bdmm_change_times.len() + 1 } else { std::cmp::max(1, m2.bdmm_intervals) };
            let re_len = l * k;
            let n_off = k * (k - 1);
            let delta_len = if m2.bdmm_skyline_delta { l } else { 1 };
            let s_len = if m2.bdmm_skyline_s { l } else { 1 };
            let mig_len = if m2.bdmm_skyline_mig && n_off > 0 { l * n_off } else { n_off };
            if m2.bdmm_re.len() != re_len {
                return f64::NEG_INFINITY;
            }
            if m2.bdmm_migration.len() != mig_len {
                return f64::NEG_INFINITY;
            }
            if m2.bdmm_delta.len() != delta_len || m2.bdmm_s.len() != s_len {
                return f64::NEG_INFINITY;
            }
            // δ prior (Exp per interval) + validity
            let mut delta_prior = 0.0f64;
            for &d in &m2.bdmm_delta {
                if !(d > 0.0) || !d.is_finite() {
                    return f64::NEG_INFINITY;
                }
                delta_prior += m2.bdmm_delta_prior_rate.dln() - m2.bdmm_delta_prior_rate * d;
            }
            for &sv in &m2.bdmm_s {
                if !(sv > 0.0) || !(sv < 1.0) {
                    return f64::NEG_INFINITY;
                }
            }
            let delta_of = |ell: usize| if m2.bdmm_skyline_delta { m2.bdmm_delta[ell] } else { m2.bdmm_delta[0] };
            let s_of = |ell: usize| if m2.bdmm_skyline_s { m2.bdmm_s[ell] } else { m2.bdmm_s[0] };
            // migration prior (Exp iid over ALL entries)
            let mut mig_prior = 0.0f64;
            for &mm in &m2.bdmm_migration {
                if mm < 0.0 || !mm.is_finite() {
                    return f64::NEG_INFINITY;
                }
                mig_prior += m2.bdmm_mig_prior_rate.dln() - m2.bdmm_mig_prior_rate * mm;
            }
            let mig_sky: Option<Vec<Vec<f64>>> = if m2.bdmm_skyline_mig && n_off > 0 { Some((0..l).map(|ell| m2.bdmm_migration[ell * n_off..(ell + 1) * n_off].to_vec()).collect()) } else { None };
            let mig_base: Vec<f64> = if m2.bdmm_skyline_mig && n_off > 0 { m2.bdmm_migration[0..n_off].to_vec() } else { m2.bdmm_migration.clone() };
            // per-(interval,type) (λ,μ,ψ) + rePrior (LogNormal)
            let mut re_prior = 0.0f64;
            let (mut lambda_sky, mut mu_sky, mut psi_sky) = (Vec::with_capacity(l), Vec::with_capacity(l), Vec::with_capacity(l));
            for ell in 0..l {
                let (mut la, mut mm, mut pp) = (Vec::with_capacity(k), Vec::with_capacity(k), Vec::with_capacity(k));
                for i in 0..k {
                    let re = m2.bdmm_re[ell * k + i];
                    if !(re > 0.0) || !re.is_finite() {
                        return f64::NEG_INFINITY;
                    }
                    re_prior += bdsky_log_normal_log_pdf(re, m2.bdmm_re_log_mean, m2.bdmm_re_log_sd);
                    let (l0, m0, p0) = lambda_mu_psi_from_re_delta_s(re, delta_of(ell), s_of(ell));
                    la.push(l0);
                    mm.push(m0);
                    pp.push(p0);
                }
                lambda_sky.push(la);
                mu_sky.push(mm);
                psi_sky.push(pp);
            }
            // optional sampled origin-freq π ~ Dirichlet(α)
            let (origin_pi, origin_prior): (Option<Vec<f64>>, f64) = if !m2.bdmm_origin_freq.is_empty() {
                let pi = m2.bdmm_origin_freq.clone();
                if pi.len() != k {
                    return f64::NEG_INFINITY;
                }
                for &p in &pi {
                    if !(p >= 0.0) || !p.is_finite() {
                        return f64::NEG_INFINITY;
                    }
                }
                let op = crate::block_gibbs::log_dirichlet_density(&pi, &vec![m2.bdmm_origin_freq_alpha; k]);
                if !op.is_finite() {
                    return f64::NEG_INFINITY;
                }
                (Some(pi), op)
            } else {
                (None, 0.0)
            };
            let root_age = bdmm_root_age(tree, &m2.node_times);
            let change_times = if !m2.bdmm_change_times.is_empty() { m2.bdmm_change_times.clone() } else { equidistant_change_times(root_age, l) };
            let sub_steps = None; // nEvents-derived (the wire has no bdmm_sub_steps override in v1)
            let density = bdmm_log_density_skyline(tree, &m2.node_times, &m2.bdmm_leaf_types, k, &change_times, &lambda_sky, &mu_sky, &psi_sky, &mig_base, &m2.bdmm_rho, m2.bdmm_condition_on_sampling, origin_pi.as_deref(), sub_steps, mig_sky.as_deref());
            density + re_prior + delta_prior + mig_prior + origin_prior + root_age_log_prior(root_age, m2.bdmm_root_age_prior_rate)
        }
        TreePriorKind::Masco => {
            // mascotTerm.logProb: neLogPrior(Ne) + migLogPrior(mig) THEN the structured-coalescent density
            // (sum order = prior first, matching mascot.ts:277+281/291).  Ne / migration ALWAYS sampled.
            let k = m2.mascot_k;
            // ne prior: 1/Ne_k ~ Exp(rate), Jacobian 1/Ne_k² (over ALL slot entries — K or L·K).
            let mut ne_prior = 0.0f64;
            for &nev in &m2.mascot_ne {
                if !(nev > 0.0) || !nev.is_finite() {
                    return f64::NEG_INFINITY;
                }
                ne_prior += m2.mascot_ne_hyper_rate.dln() - m2.mascot_ne_hyper_rate / nev - 2.0 * nev.dln();
            }
            // migration prior: M_{kl} ~ Exp(rate) iid.
            let mut mig_prior = 0.0f64;
            for &mv in &m2.mascot_migration {
                if mv < 0.0 || !mv.is_finite() {
                    return f64::NEG_INFINITY;
                }
                mig_prior += m2.mascot_mig_prior_rate.dln() - m2.mascot_mig_prior_rate * mv;
            }
            let prior = ne_prior + mig_prior;
            if prior == f64::NEG_INFINITY {
                return f64::NEG_INFINITY;
            }
            let deme_of = &m2.mascot_leaf_demes;
            let l = if !m2.mascot_change_times.is_empty() {
                m2.mascot_change_times.len() + 1
            } else {
                std::cmp::max(1, m2.mascot_intervals)
            };
            if l == 1 {
                // constant Ne — the pre-skyline path (bit-identical)
                return prior + masco_log_density(tree, &m2.node_times, deme_of, &m2.mascot_ne, &m2.mascot_migration, m2.mascot_nsub, None);
            }
            if m2.mascot_ne.len() != l * k {
                return f64::NEG_INFINITY;
            }
            // Skyline: equidistant change-times over the LIVE root age (recomputed every call — a stale grid
            // would break detailed balance under time moves), or the explicit boundaries.
            let mut root_age = f64::NEG_INFINITY;
            for &t in m2.node_times.values() {
                if t > root_age {
                    root_age = t;
                }
            }
            let change_times: Vec<f64> = if !m2.mascot_change_times.is_empty() {
                m2.mascot_change_times.clone()
            } else {
                equidistant_change_times(root_age, l)
            };
            let mut ne_by_interval: Vec<Vec<f64>> = Vec::with_capacity(l);
            for ll in 0..l {
                ne_by_interval.push(m2.mascot_ne[ll * k..(ll + 1) * k].to_vec());
            }
            let density = masco_log_density(tree, &m2.node_times, deme_of, &ne_by_interval[0], &m2.mascot_migration, m2.mascot_nsub, Some((&change_times, &ne_by_interval)));
            prior + density
        }
    }
}

/// Total selection weight of the active tree prior's param-op(s) (priorTerms[0]'s operators) —
/// dispatched.  MUST equal the sum of the weights `push_tree_prior_ops` pushes (so the `total`
/// used for the selection draw matches the pooled axes).  Coalescent contributes neGibbs.
fn tree_prior_op_weight(m2: &Mode2State) -> f64 {
    match m2.tree_prior_kind {
        TreePriorKind::Coalescent => {
            if m2.sample_ne {
                m2.w_ne_gibbs
            } else {
                0.0
            }
        }
        TreePriorKind::Yule => {
            if m2.sample_yule_lambda {
                m2.w_yule_lambda_gibbs
            } else {
                0.0
            }
        }
        TreePriorKind::GrowthExp => {
            // Two ops (Ne0Gibbs + growthRateSlide); their pooled weight (only when the sampled term).
            if m2.sample_growth {
                m2.w_growth_ne0_gibbs + m2.w_growth_rate_slide
            } else {
                0.0
            }
        }
        TreePriorKind::GrowthLogistic => {
            // Three ops (N0Slide + KSlide + growthRateSlide); their pooled weight (sampled term only).
            if m2.sample_growth {
                m2.w_growth_n0_slide + m2.w_growth_k_slide + m2.w_growth_rate_slide
            } else {
                0.0
            }
        }
        TreePriorKind::BirthDeath => {
            // Two slides (diversification + turnover); pooled weight (sampled term only).
            if m2.sample_bd {
                m2.w_bd_diversification_slide + m2.w_bd_turnover_slide
            } else {
                0.0
            }
        }
        TreePriorKind::Fbd => {
            // Three slides (diversification + turnover + serialRate; sampled term only) + the SA toggle
            // (Inc 18; gated on removalProb<1 && w>0, OUTSIDE sample_fbd — fbdTermFixed keeps the toggle).
            let slides = if m2.sample_fbd {
                m2.w_bd_diversification_slide + m2.w_bd_turnover_slide + m2.w_fbd_serial_rate_slide
            } else {
                0.0
            };
            let toggle = if m2.fbd_removal_prob < 1.0 && m2.w_fbd_sa_toggle > 0.0 { m2.w_fbd_sa_toggle } else { 0.0 };
            slides + toggle
        }
        TreePriorKind::Bdsky => {
            // Three slides (ReSlide + deltaSlide + sSlide); pooled weight (sampled term only).
            if m2.sample_bdsky {
                m2.w_bdsky_re_slide + m2.w_bdsky_delta_slide + m2.w_bdsky_s_slide
            } else {
                0.0
            }
        }
        TreePriorKind::Bdsir => {
            // R0/δ/s slides (+ N slide when sampled); pooled weight (sampled term only).
            if m2.sample_bdsir {
                m2.w_bdsir_r0_slide
                    + m2.w_bdsir_delta_slide
                    + m2.w_bdsir_s_slide
                    + (if m2.sample_bdsir_n { m2.w_bdsir_n_slide } else { 0.0 })
            } else {
                0.0
            }
        }
        TreePriorKind::Phydyn => {
            // R0/γ/origin slides (+ N slide when sampled); pooled weight (sampled term only).
            if m2.sample_phydyn {
                m2.w_phydyn_r0_slide
                    + m2.w_phydyn_gamma_slide
                    + m2.w_phydyn_origin_slide
                    + (if m2.sample_phydyn_n { m2.w_phydyn_n_slide } else { 0.0 })
            } else {
                0.0
            }
        }
        TreePriorKind::Epiinf => {
            if m2.sample_epiinf {
                m2.w_epiinf_re_slide + m2.w_epiinf_delta_slide + m2.w_epiinf_s_slide
            } else {
                0.0
            }
        }
        TreePriorKind::Bdmm => {
            if m2.sample_bdmm {
                let n_off = m2.bdmm_k * (m2.bdmm_k - 1);
                m2.w_bdmm_re_slide
                    + m2.w_bdmm_delta_slide
                    + m2.w_bdmm_s_slide
                    + (if n_off > 0 { m2.w_bdmm_mig_slide } else { 0.0 })
                    + (if m2.sample_bdmm_origin_freq && m2.bdmm_k >= 2 { m2.w_bdmm_origin_freq_slide } else { 0.0 })
            } else {
                0.0
            }
        }
        TreePriorKind::Masco => {
            // NeSlide always present; migSlide only when K≥2 (n_off>0).  No sample gate (Ne/mig always sampled).
            let n_off = m2.mascot_k * (m2.mascot_k - 1);
            m2.w_mascot_ne_slide + (if n_off > 0 { m2.w_mascot_mig_slide } else { 0.0 })
        }
    }
}

/// Push the active tree prior's param-op axes (priorTerms[0]'s operators) into the term-op pool,
/// FIRST (before the shared node-time / clock-rate moves), matching TS's priorTerms[0] position.
fn push_tree_prior_ops(m2: &Mode2State, axes: &mut Vec<(u8, f64)>) {
    match m2.tree_prior_kind {
        TreePriorKind::Coalescent => {
            // coalescent.NeGibbs(18) — only when the sampled-Ne variant AND weight>0.
            if m2.sample_ne && m2.w_ne_gibbs > 0.0 {
                axes.push((18, m2.w_ne_gibbs));
            }
        }
        TreePriorKind::Yule => {
            // yule.lambdaGibbs(25) — only when the sampled-λ variant AND weight>0.
            if m2.sample_yule_lambda && m2.w_yule_lambda_gibbs > 0.0 {
                axes.push((25, m2.w_yule_lambda_gibbs));
            }
        }
        TreePriorKind::GrowthExp => {
            // growthCoalescentExpTerm.operators = [Ne0Gibbs, growthRateSlide] — push in THAT order
            // (operators[0] before operators[1]), only when the sampled variant.
            if m2.sample_growth {
                if m2.w_growth_ne0_gibbs > 0.0 {
                    axes.push((27, m2.w_growth_ne0_gibbs)); // growth.Ne0Gibbs
                }
                if m2.w_growth_rate_slide > 0.0 {
                    axes.push((28, m2.w_growth_rate_slide)); // growth.growthRateSlide
                }
            }
        }
        TreePriorKind::GrowthLogistic => {
            // growthCoalescentLogisticTerm.operators = [N0Slide, KSlide, growthRateSlide] — push in
            // THAT order, only when the sampled variant.
            if m2.sample_growth {
                if m2.w_growth_n0_slide > 0.0 {
                    axes.push((29, m2.w_growth_n0_slide)); // growth.N0Slide
                }
                if m2.w_growth_k_slide > 0.0 {
                    axes.push((30, m2.w_growth_k_slide)); // growth.KSlide
                }
                if m2.w_growth_rate_slide > 0.0 {
                    axes.push((28, m2.w_growth_rate_slide)); // growth.growthRateSlide (shared arm)
                }
            }
        }
        TreePriorKind::BirthDeath => {
            // birthDeathTerm.operators = [diversificationSlide, turnoverSlide] — push in THAT order.
            if m2.sample_bd {
                if m2.w_bd_diversification_slide > 0.0 {
                    axes.push((31, m2.w_bd_diversification_slide)); // bd.diversificationSlide
                }
                if m2.w_bd_turnover_slide > 0.0 {
                    axes.push((32, m2.w_bd_turnover_slide)); // bd.turnoverSlide
                }
            }
        }
        TreePriorKind::Fbd => {
            // fbdTerm.operators = [diversificationSlide, turnoverSlide, serialRateSlide] — push in
            // THAT order (reuses the crBD d/ε arms 31/32, adds ψ arm 33).
            if m2.sample_fbd {
                if m2.w_bd_diversification_slide > 0.0 {
                    axes.push((31, m2.w_bd_diversification_slide)); // bd.diversificationSlide (shared arm)
                }
                if m2.w_bd_turnover_slide > 0.0 {
                    axes.push((32, m2.w_bd_turnover_slide)); // bd.turnoverSlide (shared arm)
                }
                if m2.w_fbd_serial_rate_slide > 0.0 {
                    axes.push((33, m2.w_fbd_serial_rate_slide)); // fbd.serialRateSlide
                }
            }
            // Inc 18 SA toggle (56): AFTER the slides (TS fbdTerm.operators order [Div,Turn,Serial,Toggle]),
            // OUTSIDE the sample_fbd gate (TS `saOn && saWeight>0` — fbdTermFixed keeps the toggle w/o slides).
            if m2.fbd_removal_prob < 1.0 && m2.w_fbd_sa_toggle > 0.0 {
                axes.push((56, m2.w_fbd_sa_toggle)); // fbd.sampledAncestorToggle
            }
        }
        TreePriorKind::Bdsky => {
            // bdskyTerm.operators = [ReSlide, deltaSlide, sSlide] — push in THAT order (arms 35/36/37).
            if m2.sample_bdsky {
                if m2.w_bdsky_re_slide > 0.0 {
                    axes.push((35, m2.w_bdsky_re_slide)); // bdsky.ReSlide (per-interval)
                }
                if m2.w_bdsky_delta_slide > 0.0 {
                    axes.push((36, m2.w_bdsky_delta_slide)); // bdsky.deltaSlide
                }
                if m2.w_bdsky_s_slide > 0.0 {
                    axes.push((37, m2.w_bdsky_s_slide)); // bdsky.sSlide
                }
            }
        }
        TreePriorKind::Bdsir => {
            // bdsirTerm.operators = [R0Slide, deltaSlide, sSlide, (NSlide if sampleN)] — arms 38/39/40/41.
            if m2.sample_bdsir {
                if m2.w_bdsir_r0_slide > 0.0 {
                    axes.push((38, m2.w_bdsir_r0_slide));
                }
                if m2.w_bdsir_delta_slide > 0.0 {
                    axes.push((39, m2.w_bdsir_delta_slide));
                }
                if m2.w_bdsir_s_slide > 0.0 {
                    axes.push((40, m2.w_bdsir_s_slide));
                }
                if m2.sample_bdsir_n && m2.w_bdsir_n_slide > 0.0 {
                    axes.push((41, m2.w_bdsir_n_slide));
                }
            }
        }
        TreePriorKind::Phydyn => {
            // phydynTerm.operators = [R0Slide, gammaSlide, originSlide, (NSlide if sampleN)] — arms 42/43/44/45.
            if m2.sample_phydyn {
                if m2.w_phydyn_r0_slide > 0.0 {
                    axes.push((42, m2.w_phydyn_r0_slide));
                }
                if m2.w_phydyn_gamma_slide > 0.0 {
                    axes.push((43, m2.w_phydyn_gamma_slide));
                }
                if m2.w_phydyn_origin_slide > 0.0 {
                    axes.push((44, m2.w_phydyn_origin_slide));
                }
                if m2.sample_phydyn_n && m2.w_phydyn_n_slide > 0.0 {
                    axes.push((45, m2.w_phydyn_n_slide));
                }
            }
        }
        TreePriorKind::Epiinf => {
            // epiinfTerm.operators = [ReSlide, deltaSlide, sSlide] — arms 46/47/48. R_e is a SCALAR
            // (no skyline, no interval-pick draw). All three always pushed (no N conditional).
            if m2.sample_epiinf {
                if m2.w_epiinf_re_slide > 0.0 {
                    axes.push((46, m2.w_epiinf_re_slide));
                }
                if m2.w_epiinf_delta_slide > 0.0 {
                    axes.push((47, m2.w_epiinf_delta_slide));
                }
                if m2.w_epiinf_s_slide > 0.0 {
                    axes.push((48, m2.w_epiinf_s_slide));
                }
            }
        }
        TreePriorKind::Bdmm => {
            // bdmmTerm.operators = [ReSlide, deltaSlide, sSlide, migSlide, originFreqSlide] — arms 49-53.
            // migSlide only when n_off>0; originFreqSlide only when sample_origin_freq && K>=2.
            if m2.sample_bdmm {
                if m2.w_bdmm_re_slide > 0.0 {
                    axes.push((49, m2.w_bdmm_re_slide));
                }
                if m2.w_bdmm_delta_slide > 0.0 {
                    axes.push((50, m2.w_bdmm_delta_slide));
                }
                if m2.w_bdmm_s_slide > 0.0 {
                    axes.push((51, m2.w_bdmm_s_slide));
                }
                let n_off = m2.bdmm_k * (m2.bdmm_k - 1);
                if n_off > 0 && m2.w_bdmm_mig_slide > 0.0 {
                    axes.push((52, m2.w_bdmm_mig_slide));
                }
                if m2.sample_bdmm_origin_freq && m2.bdmm_k >= 2 && m2.w_bdmm_origin_freq_slide > 0.0 {
                    axes.push((53, m2.w_bdmm_origin_freq_slide));
                }
            }
        }
        TreePriorKind::Masco => {
            // mascotTerm.operators = [NeSlide, migSlide] — arms 57, 58 (57 BEFORE 58, matching TS order).
            // migSlide only present when K≥2 (n_off>0).  No sample gate (Ne/mig always sampled).
            if m2.w_mascot_ne_slide > 0.0 {
                axes.push((57, m2.w_mascot_ne_slide));
            }
            let n_off = m2.mascot_k * (m2.mascot_k - 1);
            if n_off > 0 && m2.w_mascot_mig_slide > 0.0 {
                axes.push((58, m2.w_mascot_mig_slide));
            }
        }
    }
}

/// The active tree prior's resident sampled scalar param(s), for the `final_tree_prior_params`
/// parity read-out — dispatched.  Coalescent = [Ne], Yule = [λ].
fn tree_prior_sampled_params(m2: &Mode2State) -> Vec<f64> {
    match m2.tree_prior_kind {
        TreePriorKind::Coalescent => vec![m2.ne],
        TreePriorKind::Yule => vec![m2.yule_lambda],
        TreePriorKind::GrowthExp => vec![m2.growth_ne0, m2.growth_rate],
        TreePriorKind::GrowthLogistic => vec![m2.growth_n0, m2.growth_k, m2.growth_rate],
        TreePriorKind::BirthDeath => vec![m2.bd_diversification, m2.bd_turnover],
        TreePriorKind::Fbd => vec![m2.bd_diversification, m2.bd_turnover, m2.fbd_serial_rate],
        TreePriorKind::Bdsky => {
            let mut v = m2.bdsky_re.clone(); // Re[0..L]
            v.push(m2.bdsky_delta); // then δ
            v.push(m2.bdsky_s); // then s
            v
        }
        TreePriorKind::Bdsir => {
            let mut v = vec![m2.bdsir_r0, m2.bdsir_delta, m2.bdsir_s];
            if m2.sample_bdsir_n {
                v.push(m2.bdsir_n);
            }
            v
        }
        TreePriorKind::Phydyn => {
            let mut v = vec![m2.phydyn_r0, m2.phydyn_gamma, m2.phydyn_origin];
            if m2.sample_phydyn_n {
                v.push(m2.phydyn_n);
            }
            v
        }
        TreePriorKind::Epiinf => vec![m2.epiinf_re, m2.epiinf_delta, m2.epiinf_s],
        TreePriorKind::Bdmm => {
            // Flatten [Re…, δ…, s…, migration…, origin_freq…] for the parity read-out.
            let mut v = Vec::new();
            v.extend_from_slice(&m2.bdmm_re);
            v.extend_from_slice(&m2.bdmm_delta);
            v.extend_from_slice(&m2.bdmm_s);
            v.extend_from_slice(&m2.bdmm_migration);
            v.extend_from_slice(&m2.bdmm_origin_freq);
            v
        }
        TreePriorKind::Masco => {
            // Flatten [Ne…, migration…] for the parity read-out (matches TS operators [NeSlide, migSlide]).
            let mut v = Vec::new();
            v.extend_from_slice(&m2.mascot_ne);
            v.extend_from_slice(&m2.mascot_migration);
            v
        }
    }
}

fn mode2_log_prior(m2: &Mode2State, tree: &Tree) -> f64 {
    // The from-0 entry point used by every ACCEPT arm (they score cur/new as 0-seeded subtotals and take the
    // DELTA — the seed cancels, so 0 is correct there) and by the §29 series gate (engine_prior == 0 ⇒ acc == 0).
    mode2_log_prior_onto(0.0, m2, tree)
}

/// Mode-2 prior terms FOLDED onto a running accumulator `acc` (the per-iteration full-prior path, §P3 inc2):
/// TS `sumPrior` is a SINGLE flat left-associative accumulation over `priorTerms`, and the CLI
/// (`ts/run-analysis.ts`) registers the substitution/indel param terms (the engine_prior / owner / mixdom
/// families) BEFORE the Mode-2 tree-prior + clock + calibration terms.  So in a combined chain
/// (e.g. `--time-tree --sample-indel`) TS computes `((paramPrior + treePrior) + clock) + …`, which is NOT
/// equal (f64 non-associativity) to `paramPrior + (treePrior + clock + …)`.  `log_prior_full` therefore
/// seeds this accumulation with the running param-prior sum `acc` instead of adding a fresh-from-0 mode2
/// subtotal.  At `acc == 0` this is bit-identical to the standalone mode2 prior (`0.0 + x == x`), so the
/// accept arms and the §29 gate are unchanged.
fn mode2_log_prior_onto(acc: f64, m2: &Mode2State, tree: &Tree) -> f64 {
    // Match TS `sumPrior` EXACTLY (`Σ_t term.logProb`, over priorTerms = [treePrior, clock, moves]): each
    // term's logProb is computed INDEPENDENTLY (0-seeded), then the terms are summed onto the running
    // accumulator — so the float association is `(acc + tree_prior_term) + clock_term`, continuing the flat
    // CLI accumulation (NOT the clock lognormals accumulated into a tree-prior-seeded private running sum).
    let tree_prior = tree_prior_log_density(m2, tree);
    // clock term.logProb: STRICT = one lognormal on the shared rate; UCLN = Σ per-branch lognormal in
    // ascending-BranchKey order (0-seeded, matching TS uclnClockTerm; early −∞ on a non-positive rate).
    let clock = if m2.ucln {
        let mut keys: Vec<BranchKey> = m2.clock_rates.keys().copied().collect();
        keys.sort_unstable();
        let mut c = 0.0f64;
        for bk in keys {
            c += lognormal_log_density(*m2.clock_rates.get(&bk).unwrap(), m2.clock_log_mean, m2.clock_log_sd);
            if !c.is_finite() {
                break;
            }
        }
        c
    } else {
        lognormal_log_density(common_clock_rate(&m2.clock_rates), m2.clock_log_mean, m2.clock_log_sd)
    };
    // ADDITIVE priorTerms after the clock, in run-analysis push order [tipDatePrior, calibration…].
    // Each empty ⇒ inert (its block is skipped) ⇒ byte-identical to the pre-term prior.
    // `acc + tree_prior + clock` is left-associative = `(acc + tree_prior) + clock`; at acc==0 this is
    // `(0 + tree_prior) + clock` == `tree_prior + clock` (adding 0.0 is exact), so the from-0 path is unchanged.
    let mut lp = acc + tree_prior + clock;
    // tipDatePriorTerm.logProb: Σ over uncertain leaves of leafAgeLogDensity (ONE addend), −∞ on the
    // first out-of-support tip (TS returns −∞ then).  Sum order = spec order.
    if !m2.tip_date_specs.is_empty() {
        let mut tip = 0.0f64;
        for spec in &m2.tip_date_specs {
            let age = *m2.node_times.get(&spec.node).expect("tipDatePrior: missing age for uncertain leaf");
            let d = leaf_age_log_density(&spec.family, age);
            if d == f64::NEG_INFINITY {
                tip = f64::NEG_INFINITY;
                break;
            }
            tip += d;
        }
        lp += tip;
    }
    // nodeAgeCalibrationTerm.logProb (NAIVE, no Heled-Drummond correction — Inc 10): each calibration is
    // a SEPARATE priorTerm ⇒ its own addend.  −∞ if the clade is not monophyletic, else score t_MRCA(S)
    // under the offset+family density.  directed_topology built once (only when calibrations present).
    if !m2.calibration_specs.is_empty() {
        let dir = directed_topology(tree, m2.root);
        // Total leaf count N (for the HD marginal); computed once, only when calibrations are present.
        let n_leaves = get_tree_nodes(tree).iter().filter(|&&nd| degree(nd, tree) <= 1).count() as u32;
        for spec in &m2.calibration_specs {
            let c = if !is_monophyletic_clade(&spec.taxa, &dir, tree) {
                f64::NEG_INFINITY
            } else {
                let node_m = mrca_of(&spec.taxa, &dir);
                let age = *m2.node_times.get(&node_m).expect("calibration: missing age for MRCA node");
                let cal_log = calibration_log_density(age, spec.offset, &spec.family);
                // Heled-Drummond: if the correction is on AND calLog is finite, subtract the coalescent's
                // OWN marginal on t_MRCA (else the naive density; matches nodeAgeCalibrationTerm's guards).
                // Ne = m2.ne (the FIXED coalescent Ne — HD is only valid under constantCoalescentTermFixedNe).
                if !spec.hd_correction || !cal_log.is_finite() {
                    cal_log
                } else {
                    let marg = if spec.is_root {
                        coalescent_root_age_marginal_log_density(n_leaves, m2.ne, age)
                    } else {
                        coalescent_monophyletic_clade_age_marginal_log_density(n_leaves, spec.taxa.len() as u32, m2.ne, age)
                    };
                    if !marg.is_finite() {
                        f64::NEG_INFINITY
                    } else {
                        cal_log - marg
                    }
                }
            };
            lp += c;
        }
    }
    // Inc 17 monophylyConstraintTerm.logProb: a SEPARATE priorTerm INDICATOR — 0 if every constrained clade
    // is monophyletic under the DATED root, −∞ otherwise (ts/timetree/monophyly.ts logProb).  A correct-root
    // backstop for the initial state + any path bypassing the candidate filter; with the filter the chain
    // never leaves the constrained space ⇒ only ever 0 during sampling.  Empty ⇒ skipped ⇒ byte-identical.
    if !m2.monophyly_clades.is_empty() {
        let dir = directed_topology(tree, m2.root);
        for c in &m2.monophyly_clades {
            if !is_monophyletic_clade(c, &dir, tree) {
                lp = f64::NEG_INFINITY;
                break;
            }
        }
    }
    lp
}

/// The FULL per-state prior for an accept arm.  TS evaluates EVERY move's accept as `sumPrior(new) −
/// sumPrior(cur)` where `sumPrior` is a SINGLE flat left-associative accumulation over the priorTerms in CLI
/// registration order: `gtr → α → β → indel → [one substitution-OWNER] → bl → [dated terms]`.  So a move in
/// ONE family carries the OTHER families' (unchanged) priors as a constant accumulation SEED whose f64
/// rounding propagates into the running sum — a per-family delta is analytically identical but diverges
/// ~1e-14 in a combined chain.  `pp_no_bl` is the substitution+indel+OWNER subtotal WITHOUT the
/// branch-length prior (`engine_prior(bl=None) + owner` at that state); this helper appends `bl` AFTER the
/// owner (CLI order — the CLI registers `exponentialBranchLength` AFTER every substitution owner) and then
/// folds the Mode-2 dated terms on last.  bl-after-owner is required for an owner-plugin + `--bl-prior-rate`
/// chain (task #83); for the common no-owner / no-bl case it is bit-identical (`engine_prior(bl=None)+bl ==
/// engine_prior(bl)`; `log_bl_prior(None)=0`).  Mode-1 (no mode2) ⇒ the dated fold is inert.
#[inline]
fn full_prior_from_param(pp_no_bl: f64, bl_rate: Option<f64>, h: &History, mode2: Option<&Mode2State>) -> f64 {
    let p = pp_no_bl + log_bl_prior(h, bl_rate);
    match mode2 {
        Some(m2) => mode2_log_prior_onto(p, m2, &h.tree),
        None => p,
    }
}

/// `logSub` on an already-built `History` (the chain reuses this without
/// re-deserializing each iteration).
fn log_sub_history(h: &History, q_row_major: &[f64], pi: &[f64], table: &ObsTable) -> f64 {
    if h.tree.is_empty() {
        return 0.0;
    }
    let a = pi.len();
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let msa = build_msa(&h, root, &dir, &post);
    let (params, branch) = build_felsenstein_params(h, root, q_row_major, pi, table);
    let n_nodes = params.n_nodes;
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, a);
    let mut total = 0.0f64;
    for col in &msa {
        let present: FxHashSet<Node> = col.iter().map(|&(n, _)| n).collect();
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    // matches ts ColumnResidues' `col.get(n) < s.length` guard
                    leaf_residues.push((n, seq[pos] as u8));
                }
            }
        }
        let sroot = subtree_root(&present, root, &dir);
        total += column_log_prob_probspace(&params, &branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
    }
    total
}

// ============================================================================
// MixDom — the generalised Phylo-HMM O(L²) partition Forward (§A0, `\secref{mixdom}`).  Owns BOTH
// likelihood factors.  The pure DP is `crate::mixdom::mixdom_forward_log_z`; this builds the precompute
// (per-domain Felsenstein U + per-branch TKF91 conditional matrices + per-column TKF types), mirroring
// TS `mixdomPrecompute`, from a History, then calls the DP.  SLICE 1 = the fixed-param forward value.
// ============================================================================

/// One MixDom domain (wire).  The RAW reversible generator `Q_d = buildGtrRateMatrix(exch,freq,
/// normalize=false)` (Q[a,b]=S·π, NO unit-rate norm) is rebuilt from `exch`+`freq` here; π = `freq`.
/// `ext` is the F·F row-major fragment-extension matrix, `frag` the length-F initial fragment dist.
pub struct MixDomDomainR {
    pub ins_rate: f64,
    pub del_rate: f64,
    pub exch: Vec<f64>,
    pub freq: Vec<f64>,
    pub ext: Vec<f64>,
    pub frag: Vec<f64>,
}
/// A MixDom model (wire): top-level geometric ratio κ_main, domain-class distribution ν, per-domain
/// models.  `a` = alphabet size, `f` = the (uniform) fragtype count.
pub struct MixDomParamsR {
    pub kappa_main: f64,
    pub dom_dist: Vec<f64>,
    pub domains: Vec<MixDomDomainR>,
    pub a: usize,
    pub f: usize,
}

/// Resident MixDom state (`--sample-mixdom`, slice 2b).  MixDom OWNS both likelihood factors via the
/// `withIndelOrdering` seam: the target is `exp(mixdom_forward_logz_ordered(H, ψ))`, and the within-gap
/// ordering `ψ` is a resident auxiliary (the `indel.ordering` BranchPaths slot) carried + reconciled on
/// align moves + resampled by the `resampleOrdering` term-op.  The resident `q`/`pi` (EngineState) =
/// `baseParams.sub` and `lambda`/`mu`/`r` = `baseParams.indel` — the DECOUPLED base that shapes the realign
/// PROPOSAL densities + the ψ proposal; `params` (the domain mixture) scores the TARGET via the ordered
/// forward.  FIXED-TOPOLOGY v1 (align + branch-length moves only).  `psi` stored canonical lo→hi per branch.
pub struct MixDomResident {
    pub params: MixDomParamsR,
    pub leaf_names: FxHashMap<Node, String>,
    /// ψ = the within-gap ordering, per branch, stored canonical (lo→hi).  Seeded at construction via a
    /// whole-tree `sample_paths` in `d.edges` ARRAY order (= TS `history.tree` Set order).
    pub psi: FxHashMap<BranchKey, Vec<u8>>,
    /// `indel.resampleOrdering` selection weight (TS default 1); 0 ⇒ the op is absent.
    pub w_resample: f64,
    // ── Slice 4 parameter-training (mixdomTrainTarget).  `params.domains[d].{freq,exch,ins_rate,del_rate}`,
    //    `params.dom_dist` (ν) and `params.kappa_main` are MUTATED by the train moves (the mixdom.* slots);
    //    the forward + E-step re-read them.  Move weights (0 ⇒ the move is absent from selectMove).
    pub w_freq: f64,
    pub w_exch: f64,
    pub w_indel_kappa: f64,
    pub w_indel_rate: f64,
    pub w_nu: f64,
    pub w_kappa_main: f64,
    /// Parameter priors (TS `MixDomTrainOpts`): `h`=λ-prior Exp rate; `a_pi` Dirichlet π^(d) pseudocount;
    /// `(a_s,b_s)` Gamma on S^(d); `alpha_nu` Dirichlet ν pseudocount; `(a_kap,b_kap)` Beta on κ_main.
    pub h: f64,
    pub a_pi: f64,
    pub a_s: f64,
    pub b_s: f64,
    pub alpha_nu: f64,
    pub a_kap: f64,
    pub b_kap: f64,
    /// Adaptation state (mutated at iter 99).  freq: block size `freq_k` + concentration `freq_s` + the
    /// K-throughput tuner (`freq_nadapt`/`freq_last_tput`/`freq_kdir`); exch: block size `exch_k`; the two
    /// indel slides: `kappa_sigma` / `rate_sigma`.
    pub freq_k: usize,
    pub freq_s: f64,
    pub freq_nadapt: u32,
    pub freq_last_tput: f64,
    pub freq_kdir: i64,
    pub exch_k: usize,
    pub kappa_sigma: f64,
    pub rate_sigma: f64,
    /// Per-adapting-move acceptance windows `(proposed, accepted)` since the last adapt: indices
    /// [0]=freq, [1]=exch, [2]=indelKappa, [3]=indelRate (the step() finalise reads them at iter 99).
    pub train_window: [(u32, u32); 4],
}

/// The virtual above-root edge singlet (TKF92 at ext=0): only S/I rows reachable (κ=λ/μ).  == TS
/// `rootSingletLog`.
fn mixdom_root_singlet_log(ins: f64, del: f64) -> [[f64; 5]; 5] {
    let kappa = ins / del;
    let mut m = [[f64::NEG_INFINITY; 5]; 5];
    m[0][2] = kappa.dln();
    m[0][4] = (1.0 - kappa).dln();
    m[2][2] = kappa.dln();
    m[2][4] = (1.0 - kappa).dln();
    m
}

/// MixDom partition Forward `log P(MSA|tree,params)` over the engine's BuildMSA column order — the
/// engine port of TS `mixdomForwardLogZ`.  Builds the precompute (mirroring `mixdomPrecompute`) then
/// calls the pure DP `crate::mixdom::mixdom_forward_log_z`.  Owns BOTH factors (the joint on
/// substitution-felsenstein, 0 on indel).  Branch iteration is CANONICAL (ascending BranchKey) — the
/// branch-sum-order landmine; TS `mixdomPrecompute` is canonicalized to match.
fn mixdom_forward_logz(h: &History, p: &MixDomParamsR, table: &ObsTable) -> f64 {
    if h.tree.is_empty() {
        return (1.0 - p.kappa_main).dln();
    }
    let root = canonical_root(&h.tree); // == TS Math.max(...nodes)
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let msa = build_msa(h, root, &dir, &post);
    mixdom_forward_logz_for_columns(h, p, &msa, root, &dir, table)
}

/// The flat MixDom precompute (`MixDomDPInputs`) over an explicit column order — the inputs the pure DP
/// ([`crate::mixdom::mixdom_forward_log_z`] / [`crate::mixdom::mixdom_segment_posteriors`]) consumes.
struct MixDomPrecomp {
    l: usize,
    ndom: usize,
    nb: usize,
    f: usize,
    log_u: Vec<f64>,
    log_breal: Vec<f64>,
    log_broot: Vec<f64>,
    log_ext: Vec<f64>,
    log_notext: Vec<f64>,
    log_frag: Vec<f64>,
    type_real: Vec<i32>,
    type_root: Vec<i32>,
    profile_id: Vec<i32>,
    log_v: Vec<f64>,
    log_kappa: f64,
    log_1m_kappa: f64,
}

/// Build the MixDom flat precompute over an EXPLICIT column order — the engine port of the precompute half
/// of TS `mixdomForwardLogZForColumns` / `mixdomSegmentPosteriors` (they share one `MixDomDPInputs`).
/// `root`/`dir` key the branch orientation + Felsenstein peel.  `l == 0` ⇒ the DP short-circuits on it.
fn mixdom_precompute_for_columns(
    h: &History,
    p: &MixDomParamsR,
    msa: &[Vec<(Node, usize)>],
    root: Node,
    dir: &Directed,
    table: &ObsTable,
) -> MixDomPrecomp {
    let ndom = p.domains.len();
    let a = p.a;
    let f = p.f;
    let log_kappa = p.kappa_main.dln();
    let log_1m_kappa = (1.0 - p.kappa_main).dln();
    let l = msa.len();
    if l == 0 {
        return MixDomPrecomp {
            l: 0, ndom, nb: 0, f, log_u: vec![], log_breal: vec![], log_broot: vec![], log_ext: vec![],
            log_notext: vec![], log_frag: vec![], type_real: vec![], type_root: vec![], profile_id: vec![],
            log_v: p.dom_dist.iter().map(|&x| x.dln()).collect(), log_kappa, log_1m_kappa,
        };
    }
    // Real branches parent→child, CANONICAL (ascending BranchKey) order.
    let mut keys: Vec<BranchKey> = h.tree.iter().copied().collect();
    keys.sort_unstable();
    let nb = keys.len();
    let branches: Vec<(Node, Node)> = keys
        .iter()
        .map(|&k| {
            let (lo, hi) = parse_branch(k);
            if dir.parent.get(&lo) == Some(&hi) { (hi, lo) } else { (lo, hi) }
        })
        .collect();

    // Per-column presence sets (BuildMSA order).
    let present: Vec<FxHashSet<Node>> = msa.iter().map(|col| col.iter().map(|&(n, _)| n).collect()).collect();

    // Dense per-column presence-profile id (first-appearance order over ascending node ids).
    let mut sorted_nodes: Vec<Node> = get_tree_nodes(&h.tree).into_iter().collect();
    sorted_nodes.sort_unstable();
    let mut profile_map: std::collections::HashMap<Vec<bool>, i32> = std::collections::HashMap::new();
    let mut profile_id: Vec<i32> = Vec::with_capacity(l);
    for pres in &present {
        let key: Vec<bool> = sorted_nodes.iter().map(|n| pres.contains(n)).collect();
        let next = profile_map.len() as i32;
        profile_id.push(*profile_map.entry(key).or_insert(next));
    }

    // Per-(branch,column) TKF type (M=1,I=2,D=3,UNTOUCHED=-1) + per-column root-edge type (I where present).
    let mut type_real: Vec<i32> = vec![-1; nb * l];
    for (r, &(parent, child)) in branches.iter().enumerate() {
        for (j, pres) in present.iter().enumerate() {
            let ap = pres.contains(&parent);
            let cp = pres.contains(&child);
            type_real[r * l + j] = if ap && cp { 1 } else if ap { 3 } else if cp { 2 } else { -1 };
        }
    }
    let type_root: Vec<i32> = present.iter().map(|pres| if pres.contains(&root) { 2 } else { -1 }).collect();

    // Per-domain tables.
    let mut log_u = vec![f64::NEG_INFINITY; l * ndom];
    let mut log_breal = vec![f64::NEG_INFINITY; nb * ndom * 25];
    let mut log_broot = vec![f64::NEG_INFINITY; ndom * 25];
    let mut log_ext = vec![f64::NEG_INFINITY; ndom * f * f];
    let mut log_notext = vec![f64::NEG_INFINITY; ndom * f];
    let mut log_frag = vec![f64::NEG_INFINITY; ndom * f];
    let log_v: Vec<f64> = p.dom_dist.iter().map(|&x| x.dln()).collect();
    for d in 0..ndom {
        let dom = &p.domains[d];
        // logU: per-column Felsenstein column log-prob under this domain's RAW Q (root = canonical = TS max).
        let q = crate::block_gibbs::build_gtr_q(&dom.exch, &dom.freq, false);
        let (fparams, branch_mats) = build_felsenstein_params(h, root, &q, &dom.freq, table);
        let mut scratch = FelsensteinProbspaceScratch::new(fparams.n_nodes, a);
        for (j, col) in msa.iter().enumerate() {
            let present_set: FxHashSet<Node> = col.iter().map(|&(n, _)| n).collect();
            let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
            let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
            for &(n, pos) in col {
                if let Some(seq) = h.seqs.get(&n) {
                    if pos < seq.len() {
                        leaf_residues.push((n, seq[pos] as u8));
                    }
                }
            }
            let sroot = subtree_root(&present_set, root, &dir);
            log_u[j * ndom + d] =
                column_log_prob_probspace(&fparams, &branch_mats, &column_nodes, &leaf_residues, sroot, &mut scratch);
        }
        // logBreal (per-branch TKF91 conditional at the branch length, r=0).
        for (r, &k) in keys.iter().enumerate() {
            let t = *h.branch_length.get(&k).unwrap_or(&0.0);
            let cm = crate::tkf92::tkf91_cond_log_transition(dom.ins_rate, dom.del_rate, t);
            for (from, crow) in cm.iter().enumerate() {
                for (to, &v) in crow.iter().enumerate() {
                    log_breal[((r * ndom + d) * 5 + from) * 5 + to] = v;
                }
            }
        }
        // logBroot (virtual root-edge singlet).
        let rb = mixdom_root_singlet_log(dom.ins_rate, dom.del_rate);
        for (from, rrow) in rb.iter().enumerate() {
            for (to, &v) in rrow.iter().enumerate() {
                log_broot[(d * 5 + from) * 5 + to] = v;
            }
        }
        // logExt / logNotext / logFrag (F uniform; Σ_g over g-order, matching TS reduce).
        for ff in 0..f {
            let mut row_sum = 0.0f64;
            for g in 0..f {
                let x = dom.ext[ff * f + g];
                log_ext[(d * f + ff) * f + g] = x.dln();
                row_sum += x;
            }
            log_notext[d * f + ff] = (1.0 - row_sum).dln();
            log_frag[d * f + ff] = dom.frag[ff].dln();
        }
    }

    MixDomPrecomp {
        l, ndom, nb, f, log_u, log_breal, log_broot, log_ext, log_notext, log_frag, type_real, type_root,
        profile_id, log_v, log_kappa, log_1m_kappa,
    }
}

/// MixDom partition Forward over an EXPLICIT column order (precompute + DP) — the engine port of TS
/// `mixdomForwardLogZForColumns`.  Shared by `mixdom_forward_logz` (BuildMSA order) + `mixdom_forward_logz_ordered`.
fn mixdom_forward_logz_for_columns(
    h: &History,
    p: &MixDomParamsR,
    msa: &[Vec<(Node, usize)>],
    root: Node,
    dir: &Directed,
    table: &ObsTable,
) -> f64 {
    let pc = mixdom_precompute_for_columns(h, p, msa, root, dir, table);
    crate::mixdom::mixdom_forward_log_z(
        pc.l, pc.ndom, pc.nb, pc.f, &pc.log_u, &pc.log_breal, &pc.log_broot, &pc.log_ext, &pc.log_notext,
        &pc.log_frag, &pc.type_real, &pc.type_root, &pc.profile_id, &pc.log_v, pc.log_kappa, pc.log_1m_kappa,
    )
}

/// MixDom segmentation forward-backward over an explicit column order (the training E-step's
/// responsibilities γ + E[D] + E[n^dom] + logZ) — precompute + [`crate::mixdom::mixdom_segment_posteriors`].
fn mixdom_segment_posteriors_for_columns(
    h: &History,
    p: &MixDomParamsR,
    msa: &[Vec<(Node, usize)>],
    root: Node,
    dir: &Directed,
    table: &ObsTable,
) -> crate::mixdom::MixDomSegPost {
    let pc = mixdom_precompute_for_columns(h, p, msa, root, dir, table);
    crate::mixdom::mixdom_segment_posteriors(
        pc.l, pc.ndom, pc.nb, pc.f, &pc.log_u, &pc.log_breal, &pc.log_broot, &pc.log_ext, &pc.log_notext,
        &pc.log_frag, &pc.type_real, &pc.type_root, &pc.profile_id, &pc.log_v, pc.log_kappa, pc.log_1m_kappa,
    )
}

/// The MixDom canonical column order (`\secref{mixdom-colorder}`) under the within-gap ordering ψ — the
/// engine port of TS `mixdomColumnOrder`.  BuildMSA's column-emission mechanics with TWO changes vs
/// `build_msa`: (1) each node's state path comes from ψ oriented anc→desc (canonical lo→hi stored, I↔D
/// transposed when the ancestor is `hi`), root row = `[S, I×seqLen, E]`; (2) the leader-selection
/// postorder visits children in LEAF-LABEL canonical order (least descendant-leaf NAME) — invariant under
/// node relabelling / save-reload, unlike build_msa's max-node postorder.  `psi` is keyed by canonical
/// BranchKey; `leaf_names` supplies leaf node→name.
fn mixdom_column_order(
    h: &History,
    root: Node,
    dir: &Directed,
    psi: &FxHashMap<BranchKey, Vec<u8>>,
    leaf_names: &FxHashMap<Node, String>,
) -> Vec<Vec<(Node, usize)>> {
    if h.tree.is_empty() {
        return vec![];
    }
    let nodes = get_tree_nodes(&h.tree);
    // Least descendant-leaf label per node (bottom-up), defining the canonical child order.
    let mut least: FxHashMap<Node, String> = FxHashMap::default();
    fn visit_least(n: Node, dir: &Directed, leaf_names: &FxHashMap<Node, String>, least: &mut FxHashMap<Node, String>) -> String {
        let kids = dir.children.get(&n).map(|v| v.as_slice()).unwrap_or(&[]);
        let label = if kids.is_empty() {
            leaf_names.get(&n).cloned().unwrap_or_else(|| n.to_string())
        } else {
            let mut best: Option<String> = None;
            for &c in kids {
                let cm = visit_least(c, dir, leaf_names, least);
                if best.as_ref().map_or(true, |b| cm < *b) {
                    best = Some(cm);
                }
            }
            best.unwrap()
        };
        least.insert(n, label.clone());
        label
    }
    visit_least(root, dir, leaf_names, &mut least);
    // Leaf-label-ordered postorder (children sorted ascending by least-leaf label).
    let mut post: Vec<Node> = Vec::new();
    fn visit_post(n: Node, dir: &Directed, least: &FxHashMap<Node, String>, out: &mut Vec<Node>) {
        let mut kids: Vec<Node> = dir.children.get(&n).cloned().unwrap_or_default();
        kids.sort_by(|a, b| least[a].cmp(&least[b]));
        for c in kids {
            visit_post(c, dir, least, out);
        }
        out.push(n);
    }
    visit_post(root, dir, &least, &mut post);

    // Per-node state path: root = [S, I×seqLen, E]; each branch's path = ψ oriented anc→desc.
    let mut state_path: FxHashMap<Node, Vec<u8>> = FxHashMap::default();
    let root_len = *h.seq_len.get(&root).unwrap_or(&0);
    let mut rp = Vec::with_capacity(root_len + 2);
    rp.push(ST_S);
    for _ in 0..root_len {
        rp.push(ST_I);
    }
    rp.push(ST_E);
    state_path.insert(root, rp);
    for &bk in h.tree.iter() {
        let (lo, hi) = parse_branch(bk);
        let m = anc(lo, hi, dir);
        let n = desc(lo, hi, dir);
        let stored = psi.get(&bk).map(|v| v.as_slice()).unwrap_or(&[]);
        // ψ stored canonical lo→hi; get(m,n) returns as-is if m<n (m=lo) else transposed (m=hi).
        let path = if m == lo { stored.to_vec() } else { transpose_smide_state_path(stored) };
        state_path.insert(n, path);
    }

    let mut jc: FxHashMap<Node, usize> = FxHashMap::default();
    let mut kc: FxHashMap<Node, usize> = FxHashMap::default();
    for &n in &nodes {
        jc.insert(n, 0);
        kc.insert(n, 0);
    }
    let mut columns: Vec<Vec<(Node, usize)>> = Vec::new();
    loop {
        let rk = *kc.get(&root).unwrap();
        if state_path[&root][rk] == ST_E {
            break;
        }
        // First leaf-label-postorder node whose NEXT state is an insertion (bounds-guarded:
        // an out-of-range index is TS `undefined !== I` ⇒ skip).
        let mut leader = root;
        for &n in &post {
            let kn = *kc.get(&n).unwrap();
            let sp = &state_path[&n];
            if kn + 1 < sp.len() && sp[kn + 1] == ST_I {
                leader = n;
                break;
            }
        }
        let mut column: Vec<(Node, usize)> = Vec::new();
        let mut stack = vec![leader];
        while let Some(cur) = stack.pop() {
            let knew = *kc.get(&cur).unwrap() + 1;
            kc.insert(cur, knew);
            let state = state_path[&cur][knew];
            if state == ST_M || state == ST_I {
                let jj = *jc.get(&cur).unwrap();
                column.push((cur, jj));
                jc.insert(cur, jj + 1);
            }
            if state != ST_D {
                if let Some(kids) = dir.children.get(&cur) {
                    for &c in kids {
                        stack.push(c);
                    }
                }
            }
        }
        if !column.is_empty() {
            columns.push(column);
        }
    }
    columns
}

/// MixDom partition Forward over the ψ-ORDERED columns — the engine port of TS
/// `mixdomForwardLogZForOrdering`.  Orders the columns by `mixdom_column_order(h, ψ)` then runs the
/// partition Forward precompute + DP on them.  The order-sensitive scorer the joint (H,ψ) sampler uses.
fn mixdom_forward_logz_ordered(
    h: &History,
    p: &MixDomParamsR,
    psi: &FxHashMap<BranchKey, Vec<u8>>,
    leaf_names: &FxHashMap<Node, String>,
    table: &ObsTable,
) -> f64 {
    if h.tree.is_empty() {
        return (1.0 - p.kappa_main).dln();
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let cols = mixdom_column_order(h, root, &dir, psi, leaf_names);
    mixdom_forward_logz_for_columns(h, p, &cols, root, &dir, table)
}

/// JSON wire form of a MixDom model at the wasm boundary.  `""` ⇒ `None`.  Per-domain `exch` (upper-tri
/// A(A−1)/2) + `freq` (A) rebuild the RAW `Q_d`; `ext` (F·F row-major) + `frag` (F) the fragment chain.
#[derive(serde::Deserialize)]
pub struct MixDomDomainWire {
    pub ins_rate: f64,
    pub del_rate: f64,
    pub exch: Vec<f64>,
    pub freq: Vec<f64>,
    pub ext: Vec<f64>,
    pub frag: Vec<f64>,
}
#[derive(serde::Deserialize)]
pub struct MixDomWire {
    pub kappa_main: f64,
    pub dom_dist: Vec<f64>,
    pub domains: Vec<MixDomDomainWire>,
}
/// Parse the wasm MixDom JSON (`""`/malformed/empty-domains ⇒ `None`).  `a`/`f` from domain 0 (uniform).
pub fn parse_mixdom_json(s: &str) -> Option<MixDomParamsR> {
    if s.is_empty() {
        return None;
    }
    let w: MixDomWire = serde_json::from_str(s).ok()?;
    if w.domains.is_empty() {
        return None;
    }
    let a = w.domains[0].freq.len();
    let f = w.domains[0].frag.len();
    let domains: Vec<MixDomDomainR> = w
        .domains
        .into_iter()
        .map(|d| MixDomDomainR { ins_rate: d.ins_rate, del_rate: d.del_rate, exch: d.exch, freq: d.freq, ext: d.ext, frag: d.frag })
        .collect();
    Some(MixDomParamsR { kappa_main: w.kappa_main, dom_dist: w.dom_dist, domains, a, f })
}
/// Value-gate entry: the MixDom partition Forward for a serialized HistoryData + a MixDom model — vs TS
/// `mixdomForwardLogZ` (bit-identical f64).
pub fn mixdom_forward_logz_from_data(d: &HistoryData, p: &MixDomParamsR) -> f64 {
    mixdom_forward_logz(&History::from_data(d), p, &ObsTable::default())
}

/// Wire form of a MixDom TERM (slice 2b): the `MixDomParamsR` fields + the leaf NAMES (the base
/// HistoryData wire lacks them, needed by `mixdom_column_order`'s leaf-label postorder) + the
/// `resampleOrdering` selection weight.  `""` / empty-domains ⇒ `None` (⇒ no MixDom chain).
#[derive(serde::Deserialize)]
pub struct MixDomTermWire {
    pub kappa_main: f64,
    pub dom_dist: Vec<f64>,
    pub domains: Vec<MixDomDomainWire>,
    pub leaf_names: Vec<(i64, String)>,
    pub w_resample: f64,
    // Slice 4 train move weights (absent ⇒ 0 ⇒ the move is not in selectMove).
    #[serde(default)]
    pub w_freq: f64,
    #[serde(default)]
    pub w_exch: f64,
    #[serde(default)]
    pub w_indel_kappa: f64,
    #[serde(default)]
    pub w_indel_rate: f64,
    #[serde(default)]
    pub w_nu: f64,
    #[serde(default)]
    pub w_kappa_main: f64,
    // Priors + adapt inits (absent ⇒ the TS defaults).
    #[serde(default)]
    pub h: Option<f64>,
    #[serde(default)]
    pub a_pi: Option<f64>,
    #[serde(default)]
    pub a_s: Option<f64>,
    #[serde(default)]
    pub b_s: Option<f64>,
    #[serde(default)]
    pub alpha_nu: Option<f64>,
    #[serde(default)]
    pub a_kap: Option<f64>,
    #[serde(default)]
    pub b_kap: Option<f64>,
    #[serde(default)]
    pub freq_k0: Option<f64>,
    #[serde(default)]
    pub freq_s0: Option<f64>,
    #[serde(default)]
    pub exch_k0: Option<f64>,
    #[serde(default)]
    pub kappa_sigma0: Option<f64>,
    #[serde(default)]
    pub rate_sigma0: Option<f64>,
}
/// Parse the wasm MixDom-TERM JSON into a `MixDomResident` (ψ left EMPTY — `EngineState::new` seeds it
/// at construction via the whole-tree SamplePaths).  `""`/malformed/empty-domains ⇒ `None`.
pub fn parse_mixdom_resident_json(s: &str) -> Option<MixDomResident> {
    if s.is_empty() {
        return None;
    }
    let w: MixDomTermWire = serde_json::from_str(s).ok()?;
    if w.domains.is_empty() {
        return None;
    }
    let a = w.domains[0].freq.len();
    let f = w.domains[0].frag.len();
    let domains: Vec<MixDomDomainR> = w
        .domains
        .into_iter()
        .map(|d| MixDomDomainR { ins_rate: d.ins_rate, del_rate: d.del_rate, exch: d.exch, freq: d.freq, ext: d.ext, frag: d.frag })
        .collect();
    let params = MixDomParamsR { kappa_main: w.kappa_main, dom_dist: w.dom_dist, domains, a, f };
    let leaf_names: FxHashMap<Node, String> = w.leaf_names.into_iter().map(|(n, nm)| (n as Node, nm)).collect();
    // Adapt inits (TS MixDomFreqOperator/MixDomExchOperator constructors): K clamped, S floored at 2.
    let n_exch = a * (a - 1) / 2;
    let freq_k0 = w.freq_k0.unwrap_or(4.0);
    let freq_s0 = w.freq_s0.unwrap_or(80.0);
    let exch_k0 = w.exch_k0.unwrap_or(8.0);
    let freq_k = (freq_k0.round() as usize).clamp(2, a.max(2));
    let freq_s = freq_s0.max(2.0);
    let exch_k = (exch_k0.round() as usize).clamp(1, n_exch.max(1));
    Some(MixDomResident {
        params,
        leaf_names,
        psi: FxHashMap::default(),
        w_resample: w.w_resample,
        w_freq: w.w_freq,
        w_exch: w.w_exch,
        w_indel_kappa: w.w_indel_kappa,
        w_indel_rate: w.w_indel_rate,
        w_nu: w.w_nu,
        w_kappa_main: w.w_kappa_main,
        h: w.h.unwrap_or(1.0),
        a_pi: w.a_pi.unwrap_or(1.0),
        a_s: w.a_s.unwrap_or(1.0),
        b_s: w.b_s.unwrap_or(1.0),
        alpha_nu: w.alpha_nu.unwrap_or(1.0),
        a_kap: w.a_kap.unwrap_or(2.0),
        b_kap: w.b_kap.unwrap_or(2.0),
        freq_k,
        freq_s,
        freq_nadapt: 0,
        freq_last_tput: -1.0,
        freq_kdir: 1,
        exch_k,
        kappa_sigma: w.kappa_sigma0.unwrap_or(0.3),
        rate_sigma: w.rate_sigma0.unwrap_or(0.3),
        train_window: [(0, 0); 4],
    })
}

/// Value-gate entry for the ψ-ORDERED MixDom forward.  `psi_rows` = `(lo, hi, states)` canonical lo→hi;
/// `leaf_names` = `(node, name)`.  Vs TS `mixdomForwardLogZForOrdering`.
pub fn mixdom_forward_logz_ordered_from_data(
    d: &HistoryData,
    p: &MixDomParamsR,
    psi_rows: &[(Node, Node, Vec<u8>)],
    leaf_names: &[(Node, String)],
) -> f64 {
    let h = History::from_data(d);
    let psi: FxHashMap<BranchKey, Vec<u8>> =
        psi_rows.iter().map(|(lo, hi, s)| (make_branch_key(*lo, *hi), s.clone())).collect();
    let names: FxHashMap<Node, String> = leaf_names.iter().cloned().collect();
    mixdom_forward_logz_ordered(&h, p, &psi, &names, &ObsTable::default())
}

/// Value-gate entry for the MixDom segmentation forward-backward over the ψ-ORDERED columns (the training
/// E-step's γ/E[D]/E[n^dom]/logZ) — vs TS `mixdomSegmentPosteriors(mixdomPrecompute(mixdomColumnOrder(h,ψ)))`.
pub fn mixdom_segment_posteriors_ordered_from_data(
    d: &HistoryData,
    p: &MixDomParamsR,
    psi_rows: &[(Node, Node, Vec<u8>)],
    leaf_names: &[(Node, String)],
) -> crate::mixdom::MixDomSegPost {
    let h = History::from_data(d);
    let psi: FxHashMap<BranchKey, Vec<u8>> =
        psi_rows.iter().map(|(lo, hi, s)| (make_branch_key(*lo, *hi), s.clone())).collect();
    let names: FxHashMap<Node, String> = leaf_names.iter().cloned().collect();
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let cols = mixdom_column_order(&h, root, &dir, &psi, &names);
    mixdom_segment_posteriors_for_columns(&h, p, &cols, root, &dir, &ObsTable::default())
}

/// The MixDom training E-step over the resident (params, ψ) — the shared core of the value gate + the
/// slice-4 train moves.  Returns `(per_domain HR stats, domain_mass, e_d, en_dom)` over the ψ-ORDERED
/// columns weighted by the segmentation-FB γ.  Domain Q = RAW `build_gtr_q(exch,freq,false)`; FB/forward
/// root = canonical_root (max id); HR inside-outside topology root = chooseRoot; the ψ-ordered column node
/// order (NOT build_msa, NOT sorted) matches TS `ColumnNodes`.  = TS `makeTrainEStepCache`'s body.
fn mixdom_estep_core(
    h: &History,
    p: &MixDomParamsR,
    psi: &FxHashMap<BranchKey, Vec<u8>>,
    leaf_names: &FxHashMap<Node, String>,
    table: &ObsTable,
) -> (Vec<crate::holmes_rubin::HrResult>, Vec<f64>, f64, Vec<f64>) {
    let a = p.a;
    let domain_q: Vec<Vec<f64>> = p.domains.iter().map(|dom| crate::block_gibbs::build_gtr_q(&dom.exch, &dom.freq, false)).collect();
    let domain_pi: Vec<Vec<f64>> = p.domains.iter().map(|dom| dom.freq.clone()).collect();
    let root_c = canonical_root(&h.tree);
    let dir_c = directed_topology(&h.tree, root_c);
    let cols = mixdom_column_order(h, root_c, &dir_c, psi, leaf_names);
    let sp = mixdom_segment_posteriors_for_columns(h, p, &cols, root_c, &dir_c, table);
    let nodes = get_tree_nodes(&h.tree);
    let n_nodes = (nodes.iter().copied().max().unwrap_or(0) as usize) + 1;
    let root_hr = choose_root_hr(&h.tree);
    let dir_hr = directed_topology(&h.tree, root_hr);
    let mut parent_of = vec![-1i32; n_nodes];
    for (&c, &pp) in &dir_hr.parent {
        parent_of[c as usize] = pp as i32;
    }
    let mut branch_len = vec![0.0f64; n_nodes];
    for c in 0..n_nodes {
        if parent_of[c] >= 0 {
            let bk = make_branch_key(parent_of[c] as Node, c as Node);
            branch_len[c] = *h.branch_length.get(&bk).unwrap_or(&0.0);
        }
    }
    let mut col_offsets = vec![0u32];
    let mut col_nodes: Vec<u32> = Vec::new();
    let mut res_offsets = vec![0u32];
    let mut res_nodes: Vec<u32> = Vec::new();
    let mut res_obs: Vec<i32> = Vec::new();
    for col in &cols {
        for &(n, _pos) in col {
            col_nodes.push(n as u32);
        }
        col_offsets.push(col_nodes.len() as u32);
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    res_nodes.push(n as u32);
                    res_obs.push(seq[pos] as i32);
                }
            }
        }
        res_offsets.push(res_nodes.len() as u32);
    }
    let (per_domain, domain_mass) = crate::holmes_rubin::holmes_rubin_mixdom_estep(
        a, &domain_q, &domain_pi, &sp.gamma, cols.len(), n_nodes, &parent_of, &branch_len, &col_offsets,
        &col_nodes, &res_offsets, &res_nodes, &res_obs,
    );
    (per_domain, domain_mass, sp.e_d, sp.en_dom)
}

/// The MixDom parameter prior (`\secref{mixdomtrain}`) at the resident `params` — port of TS
/// `mixdomTrainTarget`'s `paramPrior`: per-domain [λ~Exp(h) + κ=λ/μ~U(0,1) stored-coord density
/// `log h − hλ + log λ − 2 log μ`, −∞ unless `0<κ<1 ∧ λ,μ>0`; π^(d)~Dir(a_pi)] + Σ-over-all-domains
/// exch S~Gamma(a_s,b_s) + ν~Dir(alpha_nu) + κ_main~Beta(a_kap,b_kap).  Summation order = TS (domain-major).
fn mixdom_param_prior(md: &MixDomResident) -> f64 {
    let p = &md.params;
    let a = p.a;
    let ndom = p.domains.len();
    let freq_alpha = vec![md.a_pi; a];
    let nu_alpha = vec![md.alpha_nu; ndom];
    let mut lp = 0.0f64;
    for dom in &p.domains {
        let lam = dom.ins_rate;
        let mu = dom.del_rate;
        let kappa = if mu > 0.0 { lam / mu } else { -1.0 };
        if !(lam > 0.0 && mu > 0.0 && kappa > 0.0 && kappa < 1.0) {
            return f64::NEG_INFINITY;
        }
        lp += md.h.dln() - md.h * lam + lam.dln() - 2.0 * mu.dln();
        lp += crate::block_gibbs::log_dirichlet_density(&dom.freq, &freq_alpha);
    }
    for dom in &p.domains {
        for &s in &dom.exch {
            lp += crate::block_gibbs::log_gamma_pdf(s, md.a_s, md.b_s);
        }
    }
    lp += crate::block_gibbs::log_dirichlet_density(&p.dom_dist, &nu_alpha);
    lp += crate::block_gibbs::log_beta_pdf(p.kappa_main, md.a_kap, md.b_kap);
    lp
}

/// Public value-gate wrapper for [`mixdom_param_prior`] (vs TS `mixdomTrainTarget(...).logProb`).
pub fn mixdom_param_prior_pub(md: &MixDomResident) -> f64 {
    mixdom_param_prior(md)
}


/// Value-gate entry for the MixDom training E-step (slice 3 part 2): per-domain Holmes-Rubin sufficient
/// stats `(Nij, Ti, rootOcc)` + `domain_mass` — vs TS `holmesRubinMixDomEStep`.
pub fn mixdom_estep_ordered_from_data(
    d: &HistoryData,
    p: &MixDomParamsR,
    psi_rows: &[(Node, Node, Vec<u8>)],
    leaf_names: &[(Node, String)],
) -> (Vec<crate::holmes_rubin::HrResult>, Vec<f64>) {
    let h = History::from_data(d);
    let psi: FxHashMap<BranchKey, Vec<u8>> =
        psi_rows.iter().map(|(lo, hi, s)| (make_branch_key(*lo, *hi), s.clone())).collect();
    let names: FxHashMap<Node, String> = leaf_names.iter().cloned().collect();
    let (per_domain, domain_mass, _e_d, _en_dom) = mixdom_estep_core(&h, p, &psi, &names, &ObsTable::default());
    (per_domain, domain_mass)
}

/// Port of `ts/felsenstein.ts logHistoryRootPSWM` (via `logRootProfile` /
/// `felsensteinMSALogProfile`): the "profile of a sequence in an MSA" — the un-priored
/// per-symbol log-profile (PSWM) at `root`, one row per position of `root`'s sequence.
/// The emission profile `AlignNodes`/`SplitAndAlign` feed to the SMIDE Forward.
///
/// Two cases, mirroring the TS:
///  - **Single-node** (empty tree, `root` in `seqs`; e.g. a leaf after `DeleteBranch`):
///    a one-hot per residue (single class ⇒ `row[sym]=0`, else `−∞`).
///  - **General**: `build_msa` at the CANONICAL root (= TS `BuildMSA`'s `max` node, so the
///    columns + order match), Felsenstein params ROOTED AT `root`, then for each column
///    where `root` is present (in MSA order ⇒ `root`'s sequence order) the probspace column
///    profile at `root` — the SAME `column_log_profile_probspace_into` the WASM
///    `felsenstein_batch_columns_log_profile` calls, with the SAME per-column inputs
///    (all column nodes, all present residues incl. `root`, subtree_root = `root`).
fn log_history_root_pswm(h: &History, root: Node, q_row_major: &[f64], pi: &[f64], mix: MixtureCfg, table: &ObsTable) -> Vec<Vec<f64>> {
    let a = pi.len();
    // Mixture (+I/+Γ): the profile is over the C·A AUGMENTED alphabet (matching TS `logHistoryRootPSWM`
    // on a BlockyRateMatrix — `ColumnLogProfile` returns the C·A CLV).  Reduces to the single-class path
    // below when trivial (byte-identical — that path is validated by the gap-B gate).
    let (aug, blocks): (usize, Option<Vec<MixtureBlock>>) = if mix.is_trivial() {
        (a, None)
    } else {
        let b = mix.blocks();
        (b.len() * a, Some(b))
    };
    if h.tree.is_empty() {
        // Single-node history: the leaf CLV = one-hot per observed residue, expanded to the augmented
        // states via the CSR observation table (IUPAC/gaps-as-missing) and BROADCAST to every class block
        // (matching TS ColumnLogProfile on a single-node Blocky).  Empty table ⇒ legacy `row[c·A+s]=0`.
        return match h.seqs.get(&root) {
            Some(seq) => seq
                .iter()
                .map(|&s| {
                    let mut row = vec![f64::NEG_INFINITY; aug];
                    light_up(s as u8, aug, a, table, |k| row[k] = 0.0); // log(1)
                    row
                })
                .collect(),
            None => vec![],
        };
    }
    // MSA at the canonical (max-node) root — matches TS BuildMSA columns + order.
    let msa_root = canonical_root(&h.tree);
    let dir_msa = directed_topology(&h.tree, msa_root);
    let post_msa = postorder(&h.tree, msa_root);
    let msa = build_msa(h, msa_root, &dir_msa, &post_msa);
    // Felsenstein params rooted at the PROFILE node `root` — single-class or the C-block augmented peel
    // (the SAME `build_felsenstein_params_mixture` the mixture likelihood uses; the leaf-broadcast kernel
    // handles the observed→augmented mapping).
    let (params, _branch) = match &blocks {
        None => build_felsenstein_params(h, root, q_row_major, pi, table),
        Some(b) => build_felsenstein_params_mixture(h, root, q_row_major, pi, b, table),
    };
    let mut scratch = FelsensteinProbspaceScratch::new(params.n_nodes, aug);
    let mut out: Vec<Vec<f64>> = Vec::new();
    for col in &msa {
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        if !column_nodes.contains(&root) {
            continue; // profile only over columns where `root` is present (its seq order)
        }
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    leaf_residues.push((n, seq[pos] as u8)); // OBSERVED symbol; the kernel broadcasts to all blocks
                }
            }
        }
        let mut row = vec![0.0f64; aug];
        column_log_profile_probspace_into(&params, &_branch, &column_nodes, &leaf_residues, root, &mut scratch, &mut row);
        out.push(row);
    }
    out
}

/// WASM/native entry: the per-position log-profile (PSWM) at `root` for a serialized
/// History, as a `Vec<Vec<f64>>` (row per `root` position, `A` symbols each).
pub fn engine_log_history_root_pswm(d: &HistoryData, root: Node, q_row_major: &[f64], pi: &[f64]) -> Vec<Vec<f64>> {
    log_history_root_pswm(&History::from_data(d), root, q_row_major, pi, MixtureCfg::trivial(), &ObsTable::default())
}

/// WASM/test entry: the C·A AUGMENTED per-position log-profile (PSWM) at `root` under a +Γ/+I mixture —
/// isolates `log_history_root_pswm` at an arbitrary (incl. internal/midpoint) node vs TS
/// `logHistoryRootPSWM(h, node, blockySub)`.
pub fn engine_log_history_root_pswm_mix(d: &HistoryData, root: Node, q_row_major: &[f64], pi: &[f64], alpha: f64, k: usize, p_inv: f64) -> Vec<Vec<f64>> {
    let mix = MixtureCfg { p_inv, gamma_alpha: alpha, gamma_k: k };
    log_history_root_pswm(&History::from_data(d), root, q_row_major, pi, mix, &ObsTable::default())
}

/// The observed-residue content key of a column, over the OBSERVED (`h.seqs`) nodes only — the
/// engine analogue of ts/reattach-marginal.ts `leafKey` (internal/midpoint nodes auto-excluded,
/// since they are not in `seqs`).  Two columns with the same present-leaf residues share the key,
/// so an m-column of `h_m` (m internal ⇒ absent from the key) indexes the SAME edge-peel messages
/// as its mapped contracted column.  Sorted ⇒ canonical / order-independent.
fn column_content_key(col: &[(Node, usize)], h: &History) -> Vec<(Node, u8)> {
    // OBSERVED-LEAF-ONLY key (Class D fix, rust-port-residual-elimination-2026-09-27.md): the edge-peel
    // maps an h_m column to a CONTRACTED column, and h_m ≠ contracted are DIFFERENT trees (m spliced on
    // (l,n)), so their INTERNAL-node sets differ — a key that includes present-no-residue internal nodes
    // cannot map between them (the internal-node annotation is a per-tree build artifact).  The edge-peel
    // MESSAGE is a pure function of the column's OBSERVED-LEAF residues (the tree + branch lengths are
    // fixed; internal nodes are always in the tree and summed out identically), so keying on the observed
    // leaves is the CORRECT, tree-independent grouping — matching the documented TS `leafKey` intent.
    // (The Class-A lossless key is for the felsenstein ColumnLogProb dedup, a DIFFERENT, single-tree use.)
    let mut key: Vec<(Node, u8)> = Vec::new();
    for &(nn, pos) in col {
        if let Some(seq) = h.seqs.get(&nn) {
            if pos < seq.len() {
                key.push((nn, seq[pos] as u8)); // observed leaf residue only; internals / gaps dropped
            }
        }
    }
    key.sort_unstable();
    key
}

/// Port of ts/reattach-marginal.ts `{contentKeyedEdgePeel, midpointColumnPSWMForSplitFromPeel}` —
/// the reattach `usePeel` fast path.  m's per-column PSWM `seqm` computed by PEELING edge `(l,n)` of
/// the CONTRACTED history `contracted` ROOTED AT `l` (l's own observation folded via the outside
/// root mask) — giving per-content `(lSide = restAtP@n, nSide = down@n)` in log space — then, per
/// m-column of `h_m`:
///   `seqm[col][s] = pull_up_log_via_prob(logExp(u·ℓ), lSide)[s] + pull_up_log_via_prob(logExp((1−u)·ℓ), nSide)[s]`
/// WITHOUT the root prior `logπ` (exactly as `log_history_root_pswm`), where `u = l_lm/ℓ_ln`.
///
/// BIT-IDENTICAL to TS's `SplitAndAlign(...,edgePeel,u)` midpoint (the ~1e-12 difference from the
/// exact `log_history_root_pswm(h_m, m)` is the peel-vs-repeel summation-ORDER residual — precisely
/// the residual this closes vs runMCMC).  SINGLE-CLASS ONLY (the `use_fast`/usePeel gate requires
/// `mix.is_trivial()`); a mixture never reaches here.  Returns `None` on a degenerate frame (edge
/// absent) ⇒ the caller falls back to the exact `log_history_root_pswm` (matching TS's re-peel).
fn midpoint_seqm_edge_peel(
    contracted: &History, l: Node, n: Node, m: Node, h_m: &History, u: f64,
    q_row_major: &[f64], pi: &[f64], table: &ObsTable,
) -> Option<Vec<Vec<f64>>> {
    let a = pi.len();
    let ell = *contracted.branch_length.get(&make_branch_key(l, n))?;
    // The two u-dependent half-edge log-transition matrices (l→m over u·ℓ, m→n over (1−u)·ℓ).
    let rev = ReversibleExp::new(&nalgebra::DMatrix::from_row_slice(a, a, q_row_major), pi);
    let half_l = flatten_amat(&rev.log_exp_at(u * ell), a); // l-side propagation
    let half_n = flatten_amat(&rev.log_exp_at((1.0 - u) * ell), a); // n-side propagation

    // Edge peel rooted at `l` (matches TS contentKeyedEdgePeel: precomputeFelsensteinParams(...,l)).
    let (params, branch) = build_felsenstein_params(contracted, l, q_row_major, pi, table);
    let n_nodes = params.n_nodes;
    let mut ud = crate::felsenstein_probspace::FelsensteinUpDownScratch::new(n_nodes, a);
    let mut down_out = vec![0.0f64; n_nodes * a];
    let mut restatp_out = vec![0.0f64; n_nodes * a];
    let l_observed = contracted.seqs.contains_key(&l);
    let nb = (n as usize) * a;

    // Build content → (lSide, nSide) over EVERY contracted column (as TS iterates BuildMSA(contracted)).
    let c_root = canonical_root(&contracted.tree);
    let c_dir = directed_topology(&contracted.tree, c_root);
    let c_post = postorder(&contracted.tree, c_root);
    let c_msa = build_msa(contracted, c_root, &c_dir, &c_post);
    let mut by_content: FxHashMap<Vec<(Node, u8)>, (Vec<f64>, Vec<f64>)> = FxHashMap::default();
    for col in &c_msa {
        let col_nodes: Vec<Node> = col.iter().map(|&(nn, _)| nn).collect();
        let mut leaf_res: Vec<(Node, u8)> = Vec::new();
        let mut l_obs: Option<u8> = None;
        for &(nn, pos) in col {
            if let Some(seq) = contracted.seqs.get(&nn) {
                if pos < seq.len() {
                    let s = seq[pos] as u8;
                    leaf_res.push((nn, s));
                    if nn == l {
                        l_obs = Some(s);
                    }
                }
            }
        }
        // Root mask = l's one-hot observation, ONLY when l is an observed leaf present in this column
        // (ts: `nodes.has(l) && lObs !== undefined`); else all-ones (None).
        let mask_vec: Option<Vec<f64>> = if l_observed && l_obs.is_some() {
            let mut mk = vec![0.0f64; a];
            light_up(l_obs.unwrap(), a, a, table, |k| mk[k] = 1.0); // IUPAC-expand l's observed symbol
            Some(mk)
        } else {
            None
        };
        updown_column_probspace_into(
            &params, &branch, &col_nodes, &leaf_res, l, &mut ud, &mut down_out, &mut restatp_out,
            mask_vec.as_deref(),
        );
        let l_side = restatp_out[nb..nb + a].to_vec(); // l-side message at n (incl. l's obs via mask)
        let n_side = down_out[nb..nb + a].to_vec(); // n-side inside CLV at n
        by_content.insert(column_content_key(col, contracted), (l_side, n_side));
    }

    // Apply per m-column of h_m (m present) — the mapped contracted column shares the content key.
    let m_root = canonical_root(&h_m.tree);
    let m_dir = directed_topology(&h_m.tree, m_root);
    let m_post = postorder(&h_m.tree, m_root);
    let m_msa = build_msa(h_m, m_root, &m_dir, &m_post);
    let zeros = vec![0.0f64; a];
    let mut out: Vec<Vec<f64>> = Vec::new();
    for col in &m_msa {
        if !col.iter().any(|&(nn, _)| nn == m) {
            continue; // logRootProfile skips columns without the root (=m)
        }
        let key = column_content_key(col, h_m);
        let (l_side, n_side) = match by_content.get(&key) {
            Some((ls, ns)) => (ls.as_slice(), ns.as_slice()),
            None => (zeros.as_slice(), zeros.as_slice()), // pure m-insertion (both sides absent) ⇒ zeros
        };
        let l_at_m = pull_up_log_via_prob(&half_l, l_side, a);
        let n_at_m = pull_up_log_via_prob(&half_n, n_side, a);
        let mut prof = vec![0.0f64; a];
        for s in 0..a {
            prof[s] = l_at_m[s] + n_at_m[s]; // WITHOUT the root prior logπ (as log_history_root_pswm)
        }
        out.push(prof);
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// AlignNodes — the SMIDE Forward + stochastic traceback atom of every pairwise
// realign move (ts/mcmc.ts AlignNodes).  Reuses the existing Rust SMIDE Forward
// (`SmideForwardMatrix`) + tkf92 joint transition + the gap-B profile assembler.
// ---------------------------------------------------------------------------

/// Build the SMIDE Forward emission tables for a branch of length `ell`, matching the
/// TKF92 joint pair HMM (`ts/tkf.ts` TKF92JointPairHMM, `T_sub=T_ind=1`):
///  - M-emission `log_sub[i][j] = logπ_i + ln(exp(Q·ell)_ij)` (the ancestor equilibrium
///    times the substitution transition — the odds-emission convention's M block);
///  - `log_ins[i] = log_del[i] = logπ_i` (insert/delete emit the equilibrium).
/// `log_sub` is row-major `A×A` (single class ⇒ one block).
fn build_smide_emission_tables(q_row_major: &[f64], pi: &[f64], ell: f64, mix: MixtureCfg) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let a = pi.len();
    if mix.is_trivial() {
        let rev = ReversibleExp::new(&nalgebra::DMatrix::from_row_slice(a, a, q_row_major), pi);
        let le = rev.log_exp_at(ell); // ln(max(exp(Q·ell), 0)), A×A
        let log_pi: Vec<f64> = pi.iter().map(|&p| if p > 0.0 { p.dln() } else { NEG_INF }).collect();
        let mut log_sub = vec![0.0f64; a * a];
        for i in 0..a {
            for j in 0..a {
                let v = le[(i, j)];
                log_sub[i * a + j] = if log_pi[i] == NEG_INF || v == NEG_INF { NEG_INF } else { log_pi[i] + v };
            }
        }
        return (log_sub, log_pi.clone(), log_pi);
    }
    // Mixture: block-packed `log_sub` (C blocks of A×A ⇒ len = aug·A, the `new_blocky` layout) with the
    // AUGMENTED ancestor eqm `ln(w_c·π_i)`; `log_ins = log_del =` the augmented `log_pi` (len aug).  The
    // per-block exp uses the SAME scaled-generator + ReversibleExp / identity-log-transition construction
    // as `build_felsenstein_params_mixture` (⇒ byte-identical to the validated mixture likelihood's blocks).
    let blocks = mix.blocks();
    let aug = blocks.len() * a;
    let mut log_sub = vec![NEG_INF; aug * a];
    let mut log_ins = vec![NEG_INF; aug];
    for (bi, blk) in blocks.iter().enumerate() {
        let le = block_log_exp_at(blk, q_row_major, pi, a, ell); // a×a row-major
        for i in 0..a {
            let lpi = (blk.weight * pi[i]).dln();
            log_ins[bi * a + i] = lpi;
            for j in 0..a {
                let v = le[i * a + j];
                log_sub[bi * a * a + i * a + j] = if lpi == NEG_INF || v == NEG_INF { NEG_INF } else { lpi + v };
            }
        }
    }
    (log_sub, log_ins.clone(), log_ins)
}

/// The `a×a` row-major log-transition for ONE mixture block at branch length `ell` — the SAME block
/// construction `build_felsenstein_params_mixture` uses (a `Scaled(s)` block builds `ReversibleExp` on
/// the scaled generator `off-diag×s + diag=−Σ`, then `log_exp_at(ell)`; an `Invariant` block is the
/// identity log-transition, 0 on the diagonal / −∞ off) — so the align emission tables are byte-identical
/// to the mixture likelihood's per-branch matrices.
fn block_log_exp_at(blk: &MixtureBlock, q_row_major: &[f64], pi: &[f64], a: usize, ell: f64) -> Vec<f64> {
    match blk.kind {
        RateBlockKind::Invariant => {
            let mut m = vec![NEG_INF; a * a];
            for i in 0..a {
                m[i * a + i] = 0.0;
            }
            m
        }
        RateBlockKind::Scaled(s) => {
            let mut scaled = vec![0.0f64; a * a];
            for i in 0..a {
                let mut diag = 0.0f64;
                for jj in 0..a {
                    if i != jj {
                        let v = q_row_major[i * a + jj] * s;
                        scaled[i * a + jj] = v;
                        diag -= v;
                    }
                }
                scaled[i * a + i] = diag;
            }
            let rev = ReversibleExp::new(&nalgebra::DMatrix::from_row_slice(a, a, &scaled), pi);
            let le = rev.log_exp_at(ell);
            let mut out = vec![0.0f64; a * a];
            for i in 0..a {
                for j in 0..a {
                    out[i * a + j] = le[(i, j)];
                }
            }
            out
        }
    }
}

/// Stochastic Forward traceback over a full SMIDE matrix — the Rust port of
/// `ts/smide.ts smideTraceback` (the walk `SmideForwardMatrix.traceback(rng)` runs at the
/// default `forwardMemoryBudget = Infinity`, i.e. the production CPU/WASM AlignNodes path).
/// Matrix-agnostic via a `get_log_f(i,j,state)` closure: production passes the PROBSPACE
/// matrix's `get_log_f` (matching TS's `smideProbspaceForwardFull` walk to the bit); a
/// log-space `SmideForwardMatrix::get_log_f` closure would sample the same path to ~1e-13.
/// Bit-parity rules reproduced EXACTLY: predecessor order `[M, I, D, S]`; `S` only at the
/// origin `(0,0)`; the feasibility filter drops candidates with `logF = −∞` or `logTrans =
/// −∞` (shifting indices); one `rng()` draw per step; selection `r <= acc` (INCLUSIVE),
/// first match wins, `acc` accumulated via `exp` in candidate order; `chosen` defaults to 0.
/// Returns `(path, logProb)`; an empty candidate set (no traceback path) ⇒ `logProb = −∞`.
fn smide_traceback<R: FnMut() -> f64, F: Fn(usize, usize, u8) -> f64>(
    get_log_f: F, lx: usize, ly: usize, log_trans: &[[f64; 5]; 5], rng: &mut R,
) -> (Vec<u8>, f64) {
    // (prev, di, dj) predecessors of a state, in the canonical order [M, I, D, S].
    let prev_states = |state: u8| -> [(u8, isize, isize); 4] {
        match state {
            s if s == STATE_M => [(STATE_M, -1, -1), (STATE_I, -1, -1), (STATE_D, -1, -1), (STATE_S, -1, -1)],
            s if s == STATE_I => [(STATE_M, 0, -1), (STATE_I, 0, -1), (STATE_D, 0, -1), (STATE_S, 0, -1)],
            s if s == STATE_D => [(STATE_M, -1, 0), (STATE_I, -1, 0), (STATE_D, -1, 0), (STATE_S, -1, 0)],
            s if s == STATE_E => [(STATE_M, 0, 0), (STATE_I, 0, 0), (STATE_D, 0, 0), (STATE_S, 0, 0)],
            _ => [(0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)],
        }
    };
    let mut path: Vec<u8> = vec![STATE_E];
    let mut i = lx as isize;
    let mut j = ly as isize;
    let mut k = STATE_E;
    let mut log_path_prob = 0.0f64;
    while k != STATE_S {
        // (prev, di, dj, logF, logTrans)
        let mut cand: Vec<(u8, isize, isize, f64, f64)> = Vec::with_capacity(4);
        for &(prev, di, dj) in prev_states(k).iter() {
            let ni = i + di;
            let nj = j + dj;
            if ni < 0 || nj < 0 {
                continue;
            }
            let log_f = if prev == STATE_S {
                if ni != 0 || nj != 0 {
                    continue;
                }
                0.0
            } else {
                get_log_f(ni as usize, nj as usize, prev)
            };
            let lt = log_trans[prev as usize][k as usize];
            if log_f > NEG_INF && lt > NEG_INF {
                cand.push((prev, di, dj, log_f, lt));
            }
        }
        if cand.is_empty() {
            return (path, f64::NEG_INFINITY); // NoTracebackPathError ⇒ caller rejects
        }
        let log_probs: Vec<f64> = cand.iter().map(|c| c.3 + c.4).collect();
        let log_sum = log_sum_exp(&log_probs);
        let r = rng();
        let mut acc = 0.0f64;
        let mut chosen = 0usize;
        for (idx, &lp) in log_probs.iter().enumerate() {
            acc += (lp - log_sum).dexp();
            if r <= acc {
                chosen = idx;
                break;
            }
        }
        log_path_prob += log_probs[chosen] - log_sum;
        i += cand[chosen].1;
        j += cand[chosen].2;
        k = cand[chosen].0;
        path.insert(0, k);
    }
    (path, log_path_prob)
}

/// Port of `ts/mcmc.ts AlignNodes` (the forward sampler; CPU/WASM full-matrix tier): given
/// the ancestor sub-history `hm` rooted at `m` and the pendant sub-history `hx` rooted at
/// `x`, a new branch length `ell`, and the model, build the m-side + x-side emission profiles
/// (gap-B `log_history_root_pswm`), the TKF92 joint transition + emission tables at `ell`, run
/// the SMIDE Forward (FULL envelope) and stochastically traceback a new m–x state path.
/// Returns `(state_path, logProb = sampler density, logFwdMarginal = Forward total)`.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
/// §X1 banded envelope: `Some(CoordEnvelope)` when `band_width` is finite (the AlignmentBandedEnvelope
/// centered on the `guide_pairs` m→x alignment), `None` at `Infinity` (⇒ the FULL forward, byte-identical
/// to the pre-§X1 engine).  Mirrors `ts/history.ts MakeEnvelope`'s `K !== Infinity` branch.  The guide
/// pairs are `[mPos, xPos]` with m on the x-axis (Lx = seqm.len) and x on the y-axis (Ly = seqx.len), so
/// `pair_xs = m-positions`, `pair_ys = x-positions` (the axis-orientation landmine).
fn band_env(seqm_len: usize, seqx_len: usize, guide_pairs: Option<&[[usize; 2]]>, band_width: f64, pins: Option<&[[usize; 2]]>, box_coords: Option<[usize; 4]>) -> Option<Box<dyn Envelope>> {
    // §X3 local envelope (the F2.10 --local-envelope 2-anchor box): a LocalAlignmentEnvelope — an INNER
    // AlignmentBandedEnvelope on the sub-box `[x1,x2) × [y1,y2)` + an OUTER StatePathEnvelope over the
    // guide's most-probable state path (ts/history.ts MakeEnvelope's `[c1,c2]` branch → ts/envelope.ts
    // LocalAlignmentEnvelope).  Built EVEN at band_width=Infinity (the default --local-envelope combo: the
    // inner band is then free, confinement is the OUTER MPSP), so this arm PRECEDES the `Infinity ⇒ None`
    // guard.  Box axis = `[x1 = m-cell, y1 = x-cell, x2, y2]` (the §X1 axis orientation, +1-bridged by the
    // caller's per-frame resolution).
    if let Some([x1, y1, x2, y2]) = box_coords {
        let guide = guide_pairs.expect("local-envelope realign forward requires a guide pair (band center)");
        let pair_xs: Vec<u32> = guide.iter().map(|p| p[0] as u32).collect();
        let pair_ys: Vec<u32> = guide.iter().map(|p| p[1] as u32).collect();
        // Inner band on the SUB-dims `(x2−x1, y2−y1)` with the SAME full guide pairs (ts/envelope.ts:223).
        // Infinity ⇒ u32::MAX ⇒ a full inner band (begin=0, end=sub+1), matching TS ceil(−∞)/floor(+∞)→clamp.
        // `saturating_sub` keeps a degenerate box (x1≥x2 / y1≥y2) panic-free — its inner band is then never
        // queried (LocalAlignmentEnvelope.visits delegates everything to the MPSP), exactly as TS.
        let bw_u32 = if band_width.is_finite() { band_width.round() as u32 } else { u32::MAX };
        let inner = make_alignment_banded_envelope(
            x2.saturating_sub(x1) as u32, y2.saturating_sub(y1) as u32, 5, STATE_D, &pair_xs, &pair_ys, bw_u32,
        );
        // Outer MPSP state-path envelope over the FULL (seqm_len, seqx_len) guide (ts/envelope.ts:224).  The
        // SMIDE per-state masks: M = index 1, I = index 2, D = index 3 (ts/smide.ts state ids).
        let sp = most_probable_state_path(guide, seqm_len, seqx_len);
        let outer = StatePathEnvelope::new(
            seqm_len as u32, seqx_len as u32, 5, &sp,
            &[false, true, false, false, false],
            &[false, false, true, false, false],
            &[false, false, false, true, false],
        );
        return Some(Box::new(LocalAlignmentEnvelope::new(
            seqm_len as u32, seqx_len as u32, 5,
            x1 as u32, y1 as u32, x2 as u32, y2 as u32, inner, outer,
        )));
    }
    // §X2 minimal-pins (the F2.10 minimalRealignEnvelope): when present they REPLACE the band — and confine
    // EVEN at band_width=Infinity (the default F2.10 combo).  make_minimal_realign_band falls back to the
    // §X1 banded/full envelope when the pin set is empty/invalid ⇒ byte-identical.
    if let Some(p) = pins {
        if !p.is_empty() {
            let guide_u32: Option<Vec<[u32; 2]>> =
                guide_pairs.map(|g| g.iter().map(|q| [q[0] as u32, q[1] as u32]).collect());
            let pins_u32: Vec<[u32; 2]> = p.iter().map(|q| [q[0] as u32, q[1] as u32]).collect();
            return make_minimal_realign_band(
                seqm_len as u32, seqx_len as u32, 5, STATE_D, guide_u32.as_deref(), band_width, &pins_u32,
            ).map(|c| Box::new(c) as Box<dyn Envelope>);
        }
    }
    // §X1 banded (finite) / full (Infinity ⇒ None).
    if !band_width.is_finite() {
        return None;
    }
    let guide = guide_pairs.expect("banded realign forward requires a guide pair (band center)");
    let pair_xs: Vec<u32> = guide.iter().map(|p| p[0] as u32).collect();
    let pair_ys: Vec<u32> = guide.iter().map(|p| p[1] as u32).collect();
    Some(Box::new(make_alignment_banded_envelope(
        seqm_len as u32, seqx_len as u32, 5, STATE_D, &pair_xs, &pair_ys, band_width.round() as u32,
    )))
}

/// Build the SMIDE probspace Forward matrix, banded when `band_env` is `Some` (§X1) else full.  One place
/// so the `_enveloped` vs full dispatch (and the arg order) can't drift between the sampler and the
/// reverse-density scorer.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::ptr_arg)]
fn build_fwd_matrix(
    log_trans: &[[f64; 5]; 5], log_sub: &[f64], log_ins: &[f64], log_del: &[f64],
    seqm: &Vec<Vec<f64>>, seqx: &Vec<Vec<f64>>, aug: usize, a: usize, env: Option<&dyn Envelope>,
) -> ProbspaceForwardMatrix {
    match env {
        Some(e) => build_probspace_forward_matrix_enveloped(log_trans, log_sub, log_ins, log_del, seqm, seqx, aug, a, e),
        None => build_probspace_forward_matrix(log_trans, log_sub, log_ins, log_del, seqm, seqx, aug, a),
    }
}

/// §X1 reverse-path membership guard (port of `ts/mcmc.ts logAlignNodesProb` L704-714): when a confining
/// band is active, a matched-reverse path `phi_mx` that EXITS the band must score density 0 (`−∞`) or
/// detailed balance breaks.  Walk the path advancing (gx,gy) per state (M⇒both, I⇒gy, D⇒gx; S/E skip) and
/// check `env.visits` AFTER each increment.  Returns `true` iff every visited cell is in-band.  No-op (true)
/// when `env` is `None` (`band_width = Infinity`) — which is why the full-envelope engine needs no guard.
fn reverse_path_in_band(env: Option<&dyn Envelope>, phi_mx: &[u8]) -> bool {
    let e = match env {
        Some(e) => e,
        None => return true,
    };
    let (mut gx, mut gy): (u32, u32) = (0, 0);
    for &st in phi_mx {
        match st {
            ST_M => { gx += 1; gy += 1; }
            ST_I => { gy += 1; }
            ST_D => { gx += 1; }
            _ => continue, // S / E carry no cell
        }
        if !e.visits(gx, gy, st) {
            return false;
        }
    }
    true
}

fn align_nodes<R: FnMut() -> f64>(
    hm: &History, m: Node, hx: &History, x: Node, ell: f64,
    q_row_major: &[f64], pi: &[f64], lambda: f64, mu: f64, r_frag: f64, mix: MixtureCfg,
    // The reattach usePeel fast path: m's precomputed edge-peel `seqm` (SINGLE-CLASS only).  `Some`
    // ⇒ use it instead of the exact `log_history_root_pswm(hm, m)` — bit-identical to TS
    // `AlignNodes(...,edgePeel,u)`.  `None` ⇒ the exact peel (every non-reattach caller ⇒ byte-identical).
    seqm_override: Option<&[Vec<f64>]>,
    table: &ObsTable,
    // §X1: the band center (m→x guide alignment, `[mPos,xPos]`) + `band_width` (Infinity ⇒ full envelope ⇒
    // byte-identical to pre-§X1).  `guide_pairs` must be `Some` whenever `band_width` is finite.
    guide_pairs: Option<&[[usize; 2]]>,
    band_width: f64,
    // §X2: the F2.10 minimal-realign pin cells (`[mPos,xPos]`, already per-frame-resolved); `Some(non-empty)`
    // ⇒ the minimal-pins envelope (confines even at band_width=Infinity).  `None`/empty ⇒ §X1 banded/full.
    pins: Option<&[[usize; 2]]>,
    // §X3: the F2.10 local-envelope 2-anchor box `[x1,y1,x2,y2]` (already per-frame-resolved + 1-bridged);
    // `Some` ⇒ a LocalAlignmentEnvelope (confines even at band_width=Infinity).  `None` ⇒ §X2/§X1.
    box_coords: Option<[usize; 4]>,
    rng: &mut R,
) -> (Vec<u8>, f64, f64) {
    let a = pi.len();
    // Under a +I/+Γ mixture the profiles + emission tables are over the C·A AUGMENTED alphabet, run
    // through the block-diagonal `new_blocky` Forward (block_size=A); trivial ⇒ aug=A ⇒ `new_blocky`
    // == `new` (single block) ⇒ byte-identical to the pre-mixture align path.
    let aug = if mix.is_trivial() { a } else { mix.block_count() * a };
    let seqm = match seqm_override {
        Some(s) => s.to_vec(),
        None => log_history_root_pswm(hm, m, q_row_major, pi, mix, table), // Lm × aug
    };
    let seqx = log_history_root_pswm(hx, x, q_row_major, pi, mix, table); // Lx × aug
    let log_trans = tkf92_joint_log_transition(lambda, mu, r_frag, ell);
    let (log_sub, log_ins, log_del) = build_smide_emission_tables(q_row_major, pi, ell, mix);
    let lm = seqm.len();
    let lxx = seqx.len();
    // PROBSPACE Forward (rescaled, no per-cell logSumExp) — the production TS default
    // (`smideProbspaceForwardFull`).  The traceback walks it via `get_log_f`, so the sampled
    // path AND its conditional density are bit-identical to TS (was the log-space `new_blocky`,
    // ~1.8e-15 off).  FULL envelope (no `env` needed).  bs=A (single) / bs=A per class (mix).
    let env = band_env(lm, lxx, guide_pairs, band_width, pins, box_coords);
    let matrix = build_fwd_matrix(&log_trans, &log_sub, &log_ins, &log_del, &seqm, &seqx, aug, a, env.as_deref());
    let (path, log_prob) = smide_traceback(|i, j, s| matrix.get_log_f(i, j, s), lm, lxx, &log_trans, rng);
    let log_fwd = matrix.get_log_forward();
    (path, log_prob, log_fwd)
}

/// `logPathTransProb` — Σ over path transitions `logT[path[i]][path[i+1]]`, `−∞` if any is
/// `−∞` (early return).  Port of `ts/hmm.ts logPathTransProb`.
fn log_path_trans_prob(log_trans: &[[f64; 5]; 5], path: &[u8]) -> f64 {
    let mut s = 0.0f64;
    for w in path.windows(2) {
        let t = log_trans[w[0] as usize][w[1] as usize];
        if t == NEG_INF {
            return NEG_INF;
        }
        s += t;
    }
    s
}

/// `safeLogSub(a,b)` — `a − b`, but `−∞` when BOTH are `−∞` (avoids `(−∞)−(−∞)=NaN`);
/// a genuine NaN still surfaces.  Port of `ts/mathutil.ts safeLogSub`.
fn safe_log_sub(a: f64, b: f64) -> f64 {
    if a == NEG_INF && b == NEG_INF {
        NEG_INF
    } else {
        a - b
    }
}

/// Port of `ts/mcmc.ts logAlignNodesProb` (the reverse-density scorer for `align_nodes`; the
/// FULL-envelope path ⇒ no membership guard).  Rebuilds the SAME profiles + emission tables +
/// SMIDE Forward as `align_nodes` (the DB firewall: proposal density == sampler density to the
/// last bit), then scores a GIVEN path `phi_mx` as `safeLogSub(logTransProb + logOddsEmit,
/// internalLogForward)`, where `internalLogForward = getLogF(Lm,Lx,E)` (the odds-convention
/// internal cell, NOT `getLogForward`) and `logOddsEmit` is the profile-level odds
/// decomposition per M state (`logSumExp_k(xOdds[ix][k]+seqx[iy][k]) − logExD[ix] − logEyI[iy]`).
#[allow(clippy::too_many_arguments)]
fn log_align_nodes_prob(
    hm: &History, m: Node, hx: &History, x: Node, ell: f64, phi_mx: &[u8],
    q_row_major: &[f64], pi: &[f64], lambda: f64, mu: f64, r_frag: f64, mix: MixtureCfg,
    // The reattach usePeel fast path (reverse direction): m's precomputed edge-peel `seqm`
    // (SINGLE-CLASS only); `Some` ⇒ use it instead of the exact peel (bit-identical to TS
    // `logAlignNodesProb(...,edgePeel,u)`); `None` ⇒ exact peel (byte-identical).
    seqm_override: Option<&[Vec<f64>]>,
    table: &ObsTable,
    // §X1: SAME band center + band_width as the `align_nodes` sampler (the DB firewall) — Infinity ⇒ full.
    guide_pairs: Option<&[[usize; 2]]>,
    band_width: f64,
    // §X2: SAME per-frame-resolved minimal-pins as the sampler (the DB firewall).
    pins: Option<&[[usize; 2]]>,
    // §X3: SAME per-frame-resolved local-envelope box as the sampler (the DB firewall).
    box_coords: Option<[usize; 4]>,
) -> f64 {
    let a = pi.len();
    // Aug alphabet + block size (trivial ⇒ aug=A, bs=A ⇒ the dense single-class path).  The x_odds
    // decomposition below is the BLOCK-CONFINED form of `SmideForwardMatrix::new_blocky` (smide.rs) —
    // the DB firewall: this reverse-density scorer's per-M emission must equal the sampler's to the bit.
    let aug = if mix.is_trivial() { a } else { mix.block_count() * a };
    let bs = a;
    let seqm = match seqm_override {
        Some(s) => s.to_vec(),
        None => log_history_root_pswm(hm, m, q_row_major, pi, mix, table),
    };
    let seqx = log_history_root_pswm(hx, x, q_row_major, pi, mix, table);
    let log_trans = tkf92_joint_log_transition(lambda, mu, r_frag, ell);
    let (log_sub, log_ins, log_del) = build_smide_emission_tables(q_row_major, pi, ell, mix);
    let lm = seqm.len();
    let lxx = seqx.len();
    let env = band_env(lm, lxx, guide_pairs, band_width, pins, box_coords);
    // §X1 reverse membership guard (ts/mcmc.ts logAlignNodesProb L704-714): a matched-reverse path that
    // EXITS a confining band scores density 0 (`−∞`) or DB breaks.  No-op at Infinity (env None).  Also
    // fires for the §X3 local envelope (a path exiting the MPSP outer / banded inner).
    if !reverse_path_in_band(env.as_deref(), phi_mx) {
        return NEG_INF;
    }
    // PROBSPACE internal Forward (`get_log_f(Lm,Lx,E)` = log_forward_internal) — matches TS's
    // probspace `getLogF(Lm,Lx,E)` bit-for-bit, keeping this reverse-density scorer == the
    // `align_nodes` sampler (the DB firewall) now that BOTH read the probspace matrix.
    let matrix = build_fwd_matrix(&log_trans, &log_sub, &log_ins, &log_del, &seqm, &seqx, aug, bs, env.as_deref());
    let internal_log_fwd = matrix.get_log_f(lm, lxx, STATE_E);

    let log_trans_prob = log_path_trans_prob(&log_trans, phi_mx);
    // xOdds[i][j] = log Σ_{κ in j's block} (seqm[i][anc_off+κ] + log_sub[block-packed κ→j]); logExD[i] =
    // logSumExp over aug of (seqm[i][k]+log_del[k]); logEyI[j] = logSumExp over aug of (seqx[j][k]+log_ins[k]).
    // Block-confined (matches new_blocky exactly); at bs==aug this reduces to the dense single-class sum.
    let mut x_odds = vec![vec![NEG_INF; aug]; lm];
    let mut log_exd = vec![0.0f64; lm];
    let mut tmp = vec![0.0f64; aug];
    let mut row = vec![NEG_INF; bs];
    for i in 0..lm {
        for j in 0..aug {
            let c = j / bs;
            let bbase = c * bs * bs + (j - c * bs);
            let anc_off = c * bs;
            for kk in 0..bs {
                row[kk] = seqm[i][anc_off + kk] + log_sub[bbase + kk * bs];
            }
            x_odds[i][j] = log_sum_exp(&row);
        }
        for k in 0..aug {
            tmp[k] = seqm[i][k] + log_del[k];
        }
        log_exd[i] = log_sum_exp(&tmp);
    }
    let mut log_eyi = vec![0.0f64; lxx];
    for (j, le) in log_eyi.iter_mut().enumerate() {
        for k in 0..aug {
            tmp[k] = seqx[j][k] + log_ins[k];
        }
        *le = log_sum_exp(&tmp);
    }
    let mut log_odds_emit = 0.0f64;
    let (mut ix, mut iy) = (0usize, 0usize);
    for &st in phi_mx {
        if st == STATE_M {
            for k in 0..aug {
                tmp[k] = x_odds[ix][k] + seqx[iy][k];
            }
            log_odds_emit += log_sum_exp(&tmp) - log_exd[ix] - log_eyi[iy];
            ix += 1;
            iy += 1;
        } else if st == STATE_I {
            iy += 1;
        } else if st == STATE_D {
            ix += 1;
        }
    }
    safe_log_sub(log_trans_prob + log_odds_emit, internal_log_fwd)
}

// ---------------------------------------------------------------------------
// SamplePaths — the peel-time path sampler (ts/mcmc.ts SamplePaths / hmm.ts
// AlignTraceback / GapTraceback): re-sample the I/D interleaving of each branch's
// FIXED pairwise alignment (the match columns are fixed).  Its OWN rng convention.
// ---------------------------------------------------------------------------

/// Orient the canonical `(lo,hi)` pairwise pairs to `(ancestor → descendant)` for the
/// branch — the same transpose+re-sort `build_msa` inlines (ts PairwiseAlignment.get(anc,desc)).
fn oriented_pairs(h: &History, bk: BranchKey, anc_node: Node) -> Vec<[usize; 2]> {
    let (lo, _hi) = parse_branch(bk);
    let canon: &[[usize; 2]] = h.pairwise.get(&bk).map(|v| v.as_slice()).unwrap_or(&[]);
    if anc_node == lo {
        canon.to_vec()
    } else {
        let mut t: Vec<[usize; 2]> = canon.iter().map(|p| [p[1], p[0]]).collect();
        t.sort_unstable_by_key(|p| p[0]);
        t
    }
}

/// Backward-sample the I/D interleaving of ONE gap block — port of `ts/hmm.ts GapTraceback`
/// + `initGapTracebackState`.  `x_st`/`i_st`/`d_st` are SMIDE state indices; `i` deletes, `j`
/// inserts remain; `current` starts at `y_st`.  ONE `rng()` draw per while-iteration (even on
/// the deterministic `i==0`/`j==0` legs); STRICT `rng() < pDelete ? D : I`.  The transition
/// factor is the exp-THEN-ln round-trip `ln(exp(logT[·][current]))` the TS uses (bit-parity).
#[allow(clippy::too_many_arguments)]
fn gap_traceback<R: FnMut() -> f64>(
    rng: &mut R, logt: &[[f64; 5]; 5], x_st: u8, i_st: u8, d_st: u8, mut i: usize, mut j: usize,
) -> Vec<u8> {
    let mut current = x_st; // y_st == x_st (== M) for every AlignTraceback gap block
    let mut path: Vec<u8> = Vec::new();
    while !(i == 0 && j == 0) {
        let p_delete = if i == 0 {
            0.0
        } else if j == 0 {
            1.0
        } else {
            // Fall back to the log matrix when the linear transition underflowed (issue #48 / PR #61):
            // ln(exp(logT)) round-trips a normal value but gives −∞ if exp(logT) underflowed to 0.
            let ln_or_logt = |st: usize| -> f64 {
                let lin = logt[st][current as usize].dexp();
                if lin > 0.0 { lin.dln() } else { logt[st][current as usize] }
            };
            let lqd = log_gap_prob(logt, x_st as usize, d_st as usize, i_st as usize, d_st as usize, i - 1, j)
                + ln_or_logt(d_st as usize);
            let lqi = log_gap_prob(logt, x_st as usize, i_st as usize, i_st as usize, d_st as usize, i, j - 1)
                + ln_or_logt(i_st as usize);
            (lqd - log_sum_exp(&[lqd, lqi])).dexp()
        };
        let prev = if rng() < p_delete { d_st } else { i_st };
        if prev == d_st {
            i -= 1;
        } else {
            j -= 1;
        }
        current = prev;
        path.insert(0, prev);
    }
    path
}

/// Port of `ts/hmm.ts AlignTraceback`: walk the stored (oriented) pairs, sampling each gap
/// block's I/D interleaving via `gap_traceback` and pushing an M per matched pair, then the
/// trailing gap block + E.  `S M … E`.
fn align_traceback<R: FnMut() -> f64>(
    rng: &mut R, logt: &[[f64; 5]; 5], len_x: usize, len_y: usize, pairs: &[[usize; 2]],
) -> Vec<u8> {
    let mut path: Vec<u8> = vec![ST_S];
    let mut prev_x: isize = -1;
    let mut prev_y: isize = -1;
    for &[x, y] in pairs {
        let gap_x = (x as isize - (prev_x + 1)) as usize;
        let gap_y = (y as isize - (prev_y + 1)) as usize;
        path.extend(gap_traceback(rng, logt, ST_M, ST_I, ST_D, gap_x, gap_y));
        path.push(ST_M);
        prev_x = x as isize;
        prev_y = y as isize;
    }
    let fgx = (len_x as isize - (prev_x + 1)) as usize;
    let fgy = (len_y as isize - (prev_y + 1)) as usize;
    path.extend(gap_traceback(rng, logt, ST_M, ST_I, ST_D, fgx, fgy));
    path.push(ST_E);
    path
}

/// Port of `ts/mcmc.ts SamplePaths`: for each branch in `subtree` (iterated in the given
/// order — CANONICAL sorted for rng-stream parity), orient (anc,desc), sample a state path
/// on the branch's FIXED alignment, and accumulate the density `safeLogSub(logPathTransProb,
/// logPairAlignGapProb)`.  Returns `[(branchKey, path)]` + the total log-density.
#[allow(clippy::too_many_arguments)]
fn sample_paths<R: FnMut() -> f64>(
    rng: &mut R, subtree: &[BranchKey], root: Node, h: &History, lambda: f64, mu: f64, r_frag: f64,
) -> (Vec<(BranchKey, Vec<u8>)>, f64) {
    let dir = directed_topology(&h.tree, root);
    let mut paths = Vec::with_capacity(subtree.len());
    let mut log_prob = 0.0f64;
    for &bk in subtree {
        let (lo, hi) = parse_branch(bk);
        let anc_node = anc(lo, hi, &dir);
        let desc_node = desc(lo, hi, &dir);
        let ell = *h.branch_length.get(&bk).unwrap_or(&0.0);
        let logt = tkf92_joint_log_transition(lambda, mu, r_frag, ell);
        let pairs = oriented_pairs(h, bk, anc_node);
        let len_anc = *h.seq_len.get(&anc_node).unwrap_or(&0);
        let len_desc = *h.seq_len.get(&desc_node).unwrap_or(&0);
        let path = align_traceback(rng, &logt, len_anc, len_desc, &pairs);
        let density = safe_log_sub(
            log_path_trans_prob(&logt, &path),
            log_pair_align_gap_prob(&logt, &pairs, len_anc, len_desc),
        );
        paths.push((bk, path));
        log_prob += density;
    }
    (paths, log_prob)
}

/// Port of `ts/mcmc.ts logSampledPathsProb`: the reverse density of a given path set (no rng).
fn log_sampled_paths_prob(
    subtree: &[BranchKey], root: Node, h: &History, paths: &[(BranchKey, Vec<u8>)],
    lambda: f64, mu: f64, r_frag: f64,
) -> f64 {
    let dir = directed_topology(&h.tree, root);
    // Index the paths by branch ONCE (O(|paths|)) — the old `paths.iter().find` per subtree branch
    // was O(|subtree|²) (asymptotic regression vs TS's `statePaths.get` Map O(1); §18 fix 5).
    let path_map: FxHashMap<BranchKey, &Vec<u8>> = paths.iter().map(|(b, p)| (*b, p)).collect();
    let mut log_prob = 0.0f64;
    for &bk in subtree {
        let (lo, hi) = parse_branch(bk);
        let anc_node = anc(lo, hi, &dir);
        let desc_node = desc(lo, hi, &dir);
        let ell = *h.branch_length.get(&bk).unwrap_or(&0.0);
        let logt = tkf92_joint_log_transition(lambda, mu, r_frag, ell);
        // A missing branch path is a malformed-input invariant violation (TS `logSampledPathsProb`
        // hits `statePaths.get(...)!` and throws → runner catches → reject).  Return NaN gracefully
        // (propagates to the move's logHR ⇒ error-reject; NO wasm abort) rather than panicking.
        let path = match path_map.get(&bk) {
            Some(p) => *p,
            None => return f64::NAN,
        };
        let pairs = oriented_pairs(h, bk, anc_node);
        let len_anc = *h.seq_len.get(&anc_node).unwrap_or(&0);
        let len_desc = *h.seq_len.get(&desc_node).unwrap_or(&0);
        log_prob += safe_log_sub(
            log_path_trans_prob(&logt, path),
            log_pair_align_gap_prob(&logt, &pairs, len_anc, len_desc),
        );
    }
    log_prob
}

/// The tree's branch keys in CANONICAL sorted order (ascending u64 = (lo,hi) lexicographic =
/// TS `[...tree].sort((a,b)=>a-b)`), the rng-stream-stable subtree iteration order.
fn canonical_sorted_branches(h: &History) -> Vec<BranchKey> {
    let mut bks: Vec<BranchKey> = h.tree.iter().copied().collect();
    bks.sort_unstable();
    bks
}

/// Re-orient a SMIDE state path between CANONICAL (lo→hi) storage and the anc→desc orientation a given
/// `anc_node` implies — the engine analogue of TS `BranchPaths.get/set` (transpose when `anc_node != lo`,
/// i.e. the ancestor is `hi`).  `transpose_smide_state_path` is its own inverse, so one fn serves both
/// directions (canonical→anc-desc AND anc-desc→canonical).  `(lo,hi)` = `parse_branch(bk)`, `lo < hi`.
fn orient_psi_path(path: &[u8], lo: Node, anc_node: Node) -> Vec<u8> {
    if anc_node == lo {
        path.to_vec()
    } else {
        transpose_smide_state_path(path)
    }
}

// ── Attachment machinery (\secref{prunegraftalign}) — the uniform prune/graft attachment
//    proposal shared by pruneGraft / pruneGraftAlign / reattachMtm.  Ports of
//    `ts/mcmc-runner.ts` neighboursOf / reachableFromExcludingEdge / orientGibbsTarget /
//    enumerateAttachmentCandidates / proposeAttachmentPoint (the `nniOnly` branch was removed
//    upstream — NNI uses nnAttachmentProposal — so it is absent here too).

/// A candidate target branch, oriented for the graft: `i` = j's neighbour on the target side,
/// `k` = j's other (kept-sibling) neighbour, `(l,n)` = the target edge with `l` on the j-side.
#[derive(Clone, Copy)]
struct OrientedCandidate {
    target_branch: BranchKey,
    i: Node,
    k: Node,
    l: Node,
    n: Node,
}

/// The sampled attachment `(j,x,i,k,l,n,targetBranch)` — port of `ts/mcmc-runner.ts AttachmentPoint`.
#[derive(Clone, Copy, Serialize)]
pub struct AttachmentPoint {
    j: Node,
    x: Node,
    i: Node,
    k: Node,
    l: Node,
    n: Node,
    #[serde(rename = "targetBranch")]
    target_branch: BranchKey,
}

/// Port of `neighboursOf`: nodes sharing an edge with `j` (tree-Set order; callers CANONICAL-sort
/// before any rng-indexed pick).
fn neighbours_of(j: Node, tree: &Tree) -> Vec<Node> {
    let mut out = Vec::new();
    for &bk in tree.iter() {
        let (u, v) = parse_branch(bk);
        if u == j {
            out.push(v);
        } else if v == j {
            out.push(u);
        }
    }
    out
}

/// Port of `reachableFromExcludingEdge`: node set reachable from `start` without crossing
/// `excluded_edge` (BFS; the visited SET is iteration-order-independent).
fn reachable_from_excluding_edge(tree: &Tree, start: Node, excluded_edge: BranchKey) -> FxHashSet<Node> {
    let mut visited = FxHashSet::default();
    visited.insert(start);
    let mut queue = VecDeque::new();
    queue.push_back(start);
    while let Some(u) = queue.pop_front() {
        for &bk in tree.iter() {
            if bk == excluded_edge {
                continue;
            }
            let (a, b) = parse_branch(bk);
            let v = if a == u {
                Some(b)
            } else if b == u {
                Some(a)
            } else {
                None
            };
            if let Some(v) = v {
                if visited.insert(v) {
                    queue.push_back(v);
                }
            }
        }
    }
    visited
}

/// Port of `orientGibbsTarget`: given the pruned node `j`, pruned neighbour `x`, j's (sorted)
/// neighbours, and a target branch, return `(i,k,l,n)` — or None if the branch is not a valid
/// non-x-side candidate.  `i` is unique (the neighbour whose subtree contains the target).
fn orient_gibbs_target(
    tree: &Tree, j: Node, x: Node, neighbours: &[Node], target_branch: BranchKey,
) -> Option<(Node, Node, Node, Node)> {
    let (t_a, t_b) = parse_branch(target_branch);
    let mut i: Option<Node> = None;
    for &nb in neighbours {
        if nb == x {
            continue;
        }
        let reach = reachable_from_excluding_edge(tree, nb, make_branch_key(j, nb));
        if reach.contains(&t_a) || reach.contains(&t_b) {
            i = Some(nb);
            break;
        }
    }
    let i = i?;
    let k = *neighbours.iter().find(|&&nb| nb != i && nb != x)?;
    let reach_from_j = reachable_from_excluding_edge(tree, j, target_branch);
    if reach_from_j.contains(&t_a) {
        return Some((i, k, t_a, t_b));
    }
    if reach_from_j.contains(&t_b) {
        return Some((i, k, t_b, t_a));
    }
    None
}

/// Port of `enumerateAttachmentCandidates`: every branch not incident to `j`, both endpoints
/// reachable from `j` without crossing `(j,x)`, oriented via `orient_gibbs_target`.  Iterated in
/// CANONICAL sorted-BranchKey order (rng-indexed downstream ⇒ content-determined order).
fn enumerate_attachment_candidates(tree: &Tree, j: Node, x: Node, neighbours: &[Node]) -> Vec<OrientedCandidate> {
    let reachable_from_j_sans_x = reachable_from_excluding_edge(tree, j, make_branch_key(j, x));
    let mut ordered: Vec<BranchKey> = tree.iter().copied().collect();
    ordered.sort_unstable();
    let mut out = Vec::new();
    for bk in ordered {
        let (u, v) = parse_branch(bk);
        if u == j || v == j {
            continue;
        }
        if !reachable_from_j_sans_x.contains(&u) || !reachable_from_j_sans_x.contains(&v) {
            continue;
        }
        if let Some((i, k, l, n)) = orient_gibbs_target(tree, j, x, neighbours, bk) {
            out.push(OrientedCandidate { target_branch: bk, i, k, l, n });
        }
    }
    out
}

/// Port of `proposeAttachmentPoint` (uniform policy): draw `j` over internal (degree≥3) nodes,
/// `x` over j's neighbours, and a candidate over the enumerated set — each `floor(rng()*len)`,
/// CANONICAL-sorted before the pick.  Returns None (with the exact partial rng budget: 0 draws if
/// no internal node, 1 if `<3` neighbours, 2 if no candidate) on a degenerate tree.
fn propose_attachment_point<R: FnMut() -> f64>(rng: &mut R, history: &History) -> Option<AttachmentPoint> {
    let nodes = get_tree_nodes(&history.tree);
    let mut internal_nodes: Vec<Node> = nodes
        .iter()
        .copied()
        .filter(|&n| degree(n, &history.tree) >= 3)
        .collect();
    internal_nodes.sort_unstable();
    if internal_nodes.is_empty() {
        return None;
    }
    let j = internal_nodes[(rng() * internal_nodes.len() as f64).floor() as usize];
    let mut neighbours = neighbours_of(j, &history.tree);
    neighbours.sort_unstable();
    if neighbours.len() < 3 {
        return None;
    }
    let x = neighbours[(rng() * neighbours.len() as f64).floor() as usize];
    let candidates = enumerate_attachment_candidates(&history.tree, j, x, &neighbours);
    if candidates.is_empty() {
        return None;
    }
    let chosen = candidates[(rng() * candidates.len() as f64).floor() as usize];
    Some(AttachmentPoint {
        j,
        x,
        i: chosen.i,
        k: chosen.k,
        l: chosen.l,
        n: chosen.n,
        target_branch: chosen.target_branch,
    })
}

/// Validation entry: `proposeAttachmentPoint` with a fresh MT19937 — JSON of the AttachmentPoint,
/// or `"null"` for a degenerate tree.  (`targetBranch` is the packed BranchKey integer.)
pub fn engine_propose_attachment_point(d: &HistoryData, seed: u32) -> String {
    let h = History::from_data(d);
    let mut rng = MersenneTwister::new(seed);
    match propose_attachment_point(&mut || rng.random(), &h) {
        Some(a) => serde_json::to_string(&a).unwrap_or_else(|_| "null".to_string()),
        None => "null".to_string(),
    }
}

// ── D3 likelihood-weighted attachment selection (ts/mcmc-runner.ts:736-854) ──────────
// `pickProportionalLog` / `selectionLogQ` + the likelihood proposer/Hastings.  The
// selection score is `β · CarriedClvScorer::score_edge(l,n)` (empty candidate-scorers,
// as in production).  Consumes exactly ONE rng draw (matching uniform's candidate pick),
// so the forward rng budget is j(1)+x(1)+pick(1)=3 — identical to the uniform policy.

/// Port of `pickProportionalLog` (ts/mcmc-runner.ts:738): cumulative ∝exp(logW) pick.
/// Returns −1 (no draw consumed) if the total weight is non-finite; else consumes ONE draw.
fn pick_proportional_log<R: FnMut() -> f64>(rng: &mut R, log_w: &[f64]) -> i64 {
    let z = log_sum_exp(log_w);
    if !z.is_finite() {
        return -1;
    }
    let target = rng().dln() + z;
    let mut acc = f64::NEG_INFINITY;
    for (t, &w) in log_w.iter().enumerate() {
        acc = log_sum_exp(&[acc, w]);
        if acc >= target {
            return t as i64;
        }
    }
    (log_w.len() - 1) as i64
}

/// Port of `selectionLogQ` (ts/mcmc-runner.ts:747): `logW[idx] − logSumExp(logW)`.
fn selection_log_q(log_w: &[f64], idx: usize) -> f64 {
    let z = log_sum_exp(log_w);
    if log_w[idx].is_finite() && z.is_finite() {
        log_w[idx] - z
    } else {
        f64::NEG_INFINITY
    }
}

/// A candidate's selection logit `β·scoreEdge(l,n)` (empty residual scorers ⇒ exactly `β·s`,
/// −∞ if the score is non-finite; `withResidual` in ts/mcmc-runner.ts:775).  `scorer` is
/// `None` only if `j` is not degree-3 (the batch-path precondition; TS falls back per-edge —
/// UNREACHABLE for binary Mode-1 trees, DEFERRED-BY-NAME in rust-port.md §15 D3).
fn candidate_logit(scorer: &Option<CarriedClvScorer>, c: &OrientedCandidate, beta: f64) -> f64 {
    match scorer {
        Some(s) => {
            let sc = s.score_edge(c.l, c.n);
            if sc.is_finite() {
                beta * sc
            } else {
                f64::NEG_INFINITY
            }
        }
        None => f64::NEG_INFINITY,
    }
}

/// A DEGENERATE attachment host for the carried-CLV up-down peel scorer (ts/mcmc-runner.ts
/// `historyIsAttachDegenerate`): a degree-2 node (a pass-through the contracted-tree peel mis-handles
/// for a mixture's identity/invariant block) OR a zero-length sequence.  On such a host under a MULTI-class
/// `sub`, `score_edge`'s peel diverges from the exact per-edge score, so TS `scoreAll` (and the engine
/// here) fall back to the exact carried logSub.
fn history_is_attach_degenerate(h: &History) -> bool {
    for v in get_tree_nodes(&h.tree) {
        if degree(v, &h.tree) == 2 {
            return true;
        }
    }
    h.seq_len.values().any(|&l| l == 0)
}

/// The per-candidate selection logits for a host, matching TS `scoreAll` (ts/mcmc-runner.ts:802):
/// `β·score_edge` (the carried-CLV peel) UNLESS the sub is multi-class AND the host is degenerate, in which
/// case the EXACT per-edge carried logSub `β·log_sub_history_mix(build_carried_hprime(...,0.5·ℓ,l_jx))`
/// (= TS `scoreCarriedEdgeSub` / `pruneGraftCarriedLogSub`).  Single-class / non-degenerate ⇒ the peel ⇒
/// byte-identical to the pre-fallback path.  Fixes the likelihood-attach +Γ logAttach ~1e-14 (Class F): the
/// peel-vs-exact gap on a degenerate mixture host that only the LIKELIHOOD selection reaches.
fn candidate_logits_for_host(
    host: &History, j: Node, x: Node, cands: &[OrientedCandidate], beta: f64,
    q: &[f64], pi: &[f64], mix: MixtureCfg, table: &ObsTable,
) -> Vec<f64> {
    if !mix.is_trivial() && history_is_attach_degenerate(host) {
        let l_jx = host.branch_length.get(&make_branch_key(j, x)).copied();
        cands
            .iter()
            .map(|c| {
                let l_ln = match host.branch_length.get(&make_branch_key(c.l, c.n)) {
                    Some(&v) => v,
                    None => return f64::NEG_INFINITY,
                };
                let ljx = match l_jx {
                    Some(v) => v,
                    None => return f64::NEG_INFINITY,
                };
                match build_carried_hprime(c.i, j, x, c.l, c.n, host, 0.5 * l_ln, ljx) {
                    Some(hp) => {
                        let s = log_sub_history_mix(&hp, q, pi, mix, table);
                        if s.is_finite() { beta * s } else { f64::NEG_INFINITY }
                    }
                    None => f64::NEG_INFINITY,
                }
            })
            .collect()
    } else {
        let scorer = CarriedClvScorer::new(host, j, x, q, pi, mix, table);
        cands.iter().map(|c| candidate_logit(&scorer, c, beta)).collect()
    }
}

/// Port of `likelihoodWeightedAttachmentProposal.sample` (ts/mcmc-runner.ts:807): SAME canonical
/// `j` (1 draw) + `x` (1 draw) picks as the uniform policy, then select the target edge
/// `∝ exp(β·scoreEdge)` (1 draw).  Returns `None` (with the matching partial rng budget) on a
/// degenerate tree or when no candidate is scorable.
fn propose_attachment_point_likelihood<R: FnMut() -> f64>(
    rng: &mut R, history: &History, beta: f64, q: &[f64], pi: &[f64], mix: MixtureCfg, table: &ObsTable,
) -> Option<AttachmentPoint> {
    let nodes = get_tree_nodes(&history.tree);
    let mut internal_nodes: Vec<Node> =
        nodes.iter().copied().filter(|&n| degree(n, &history.tree) >= 3).collect();
    internal_nodes.sort_unstable();
    if internal_nodes.is_empty() {
        return None;
    }
    let j = internal_nodes[(rng() * internal_nodes.len() as f64).floor() as usize];
    let mut neighbours = neighbours_of(j, &history.tree);
    neighbours.sort_unstable();
    if neighbours.len() < 3 {
        return None;
    }
    let x = neighbours[(rng() * neighbours.len() as f64).floor() as usize];
    let candidates = enumerate_attachment_candidates(&history.tree, j, x, &neighbours);
    if candidates.is_empty() {
        return None;
    }
    let log_ws: Vec<f64> = candidate_logits_for_host(history, j, x, &candidates, beta, q, pi, mix, table);
    let idx = pick_proportional_log(rng, &log_ws);
    if idx < 0 {
        return None; // no scorable candidate
    }
    let c = candidates[idx as usize];
    Some(AttachmentPoint { j, x, i: c.i, k: c.k, l: c.l, n: c.n, target_branch: c.target_branch })
}

/// Port of `likelihoodWeightedAttachmentProposal.logHRContribution` (ts/mcmc-runner.ts:832):
/// `log q(rev) − log q(fwd)` — forward over `history`'s candidates around `(j,x)` at the chosen
/// `(l,n)`, reverse over `h_prime`'s candidates around `(m=j,x)` at the return target `(i,k)`.
/// Returns `−∞` (⇒ reject) when either target is absent from its candidate set (TS throws there)
/// or a selection density is non-finite.  Deterministic (no rng).
#[allow(clippy::too_many_arguments)]
fn attach_log_hr_likelihood(
    history: &History, h_prime: &History, i: Node, j: Node, x: Node, k: Node, l: Node, n: Node,
    beta: f64, q: &[f64], pi: &[f64], mix: MixtureCfg, table: &ObsTable,
) -> f64 {
    let m = j; // the slid node reuses j's index in h'
    // forward q over history's candidate set around (j,x).
    let mut neigh_f = neighbours_of(j, &history.tree);
    neigh_f.sort_unstable();
    let fwd_cands = enumerate_attachment_candidates(&history.tree, j, x, &neigh_f);
    let fwd_ls: Vec<f64> = candidate_logits_for_host(history, j, x, &fwd_cands, beta, q, pi, mix, table);
    let ln_key = make_branch_key(l, n);
    let fwd_idx = match fwd_cands.iter().position(|c| c.target_branch == ln_key) {
        Some(ix) => ix,
        None => return f64::NEG_INFINITY, // TS throws → reject
    };
    let log_q_fwd = selection_log_q(&fwd_ls, fwd_idx);
    // reverse q over h_prime's candidate set around (m,x); return target is the merged (i,k) edge.
    let mut neigh_r = neighbours_of(m, &h_prime.tree);
    neigh_r.sort_unstable();
    let rev_cands = enumerate_attachment_candidates(&h_prime.tree, m, x, &neigh_r);
    let rev_ls: Vec<f64> = candidate_logits_for_host(h_prime, m, x, &rev_cands, beta, q, pi, mix, table);
    let ik_key = make_branch_key(i, k);
    let rev_idx = match rev_cands.iter().position(|c| c.target_branch == ik_key) {
        Some(ix) => ix,
        None => return f64::NEG_INFINITY, // TS throws → reject
    };
    let log_q_rev = selection_log_q(&rev_ls, rev_idx);
    if !log_q_fwd.is_finite() || !log_q_rev.is_finite() {
        return f64::NEG_INFINITY;
    }
    log_q_rev - log_q_fwd
}

/// Port of `ts/smide.ts TransposeSmideStatePath`: swap I↔D (order preserved — a transposed
/// alignment relabels insert↔delete but reads the same columns left→right).
fn transpose_smide_state_path(path: &[u8]) -> Vec<u8> {
    path.iter()
        .map(|&s| match s {
            ST_I => ST_D,
            ST_D => ST_I,
            _ => s, // S, M, E unchanged
        })
        .collect()
}

/// Port of `ts/msa.ts GetPair`: the implied `m→n` pairwise `[[mPos, nPos]]` read off the built
/// MSA (both present in a column).  Sorted by mPos (the natural pairwise order; the built-MSA
/// column SET is homology-determined so this equals TS's column-order list up to the sort, and
/// downstream use — compose / size guards / canonicalized storage — is order-invariant).
fn get_pair(msa: &[Vec<(Node, usize)>], m: Node, n: Node) -> Vec<[usize; 2]> {
    let mut pairs = Vec::new();
    for col in msa {
        let mut pm = None;
        let mut pn = None;
        for &(node, pos) in col {
            if node == m {
                pm = Some(pos);
            } else if node == n {
                pn = Some(pos);
            }
        }
        if let (Some(a), Some(b)) = (pm, pn) {
            pairs.push([a, b]);
        }
    }
    pairs.sort_unstable_by_key(|p| p[0]);
    pairs
}

/// Transpose a pairwise (swap the two coordinates) — `ts/pairalign.ts PairwiseAlignment.transpose`.
fn transpose_pairs(pairs: &[[usize; 2]]) -> Vec<[usize; 2]> {
    pairs.iter().map(|&[a, b]| [b, a]).collect()
}

// ===== §X2 minimalRealignEnvelope (F2.10 pin machinery) =====

/// `true` iff MSA column `col` contains node `node`.
#[inline]
fn col_has(col: &[(Node, usize)], node: Node) -> bool {
    col.iter().any(|&(nn, _)| nn == node)
}
/// Node `node`'s residue position in MSA column `col`, if present.
#[inline]
fn col_get(col: &[(Node, usize)], node: Node) -> Option<usize> {
    col.iter().find(|&&(nn, _)| nn == node).map(|&(_, p)| p)
}

/// Port of `ts/msa.ts AlignedPos` (L87-94): the residue position of node `n` in the MSA column where node
/// `m` sits at position `i_m`; `None` if no column has both with `m` at `i_m`.  The relay proxy used by
/// MakePairGuide's minimal-pins resolution to map a relay endpoint's residue to the fresh midpoint `m`.
fn aligned_pos(msa: &[Vec<(Node, usize)>], m: Node, n: Node, i_m: usize) -> Option<usize> {
    for col in msa {
        if col_get(col, m) == Some(i_m) {
            if let Some(pn) = col_get(col, n) {
                return Some(pn);
            }
        }
    }
    None
}

/// Port of `ts/mcmc-runner.ts crossTopologyPersistentPinColumns` (L213-257): the ORDERED set of invariant
/// anchor MSA columns pinned by the F2.10 minimal-realign envelope, from the base `history` + the invariant
/// attachment `{i,j,k,l,n,x}`.  A column is PINNABLE iff it contains ALL of `{j, x, e, i, k}` (e = the fwd
/// relay = `near_far_endpoints(x,l,n).0`) — conservative so it re-resolves in BOTH the fwd frame (relay e)
/// and the rev frame (relay ∈ {i,k}).  `flank_erode > 0` releases a pinnable column if a non-persistent
/// column lies within ±N (the discriminating-pin erosion).  Returns the kept columns sorted ascending by
/// x's position, or empty (⇒ the caller falls back to full/banded ⇒ byte-identical) when none survive.
#[allow(clippy::too_many_arguments)]
fn cross_topology_persistent_pin_columns(
    history: &History, i: Node, j: Node, k: Node, l: Node, n: Node, x: Node, flank_erode: usize,
) -> Vec<Vec<(Node, usize)>> {
    let e = near_far_endpoints(&history.tree, x, l, n).0;
    let root = canonical_root(&history.tree);
    let dir = directed_topology(&history.tree, root);
    let post = postorder(&history.tree, root);
    let msa = build_msa(history, root, &dir, &post);
    // nonPin[p] = NOT (all five of {j,x,e,i,k} present in column p).
    let non_pin: Vec<bool> = msa
        .iter()
        .map(|col| !(col_has(col, j) && col_has(col, x) && col_has(col, e) && col_has(col, i) && col_has(col, k)))
        .collect();
    if non_pin.iter().all(|&np| np) {
        return Vec::new(); // pinnableCount == 0
    }
    let len = msa.len();
    let mut kept: Vec<Vec<(Node, usize)>> = Vec::new();
    for (p, col) in msa.iter().enumerate() {
        if non_pin[p] {
            continue;
        }
        // Flank erosion: release a pinnable column if a NON-persistent column is within ±N.
        let near_disturbed = if flank_erode > 0 {
            let lo = p.saturating_sub(flank_erode);
            let hi = (p + flank_erode).min(len - 1);
            (lo..=hi).any(|q| non_pin[q])
        } else {
            false
        };
        if !near_disturbed {
            kept.push(col.clone());
        }
    }
    // Sort ascending by x's residue position (ts:255).
    kept.sort_by_key(|col| col_get(col, x).unwrap_or(usize::MAX));
    kept
}

/// The pruneGraft(-align) forward breakdown — the pruneGraft-relevant subset of
/// `ts/mcmc.ts PGAForwardBreakdown` (the w_z realign fields are computed by the reattach-align
/// path, not this non-realigning move).  `srcLiftSum`/`destLiftSum` = the two SamplePaths
/// densities; the two align densities are 0 for non-realigning pruneGraft.
struct PgaBreakdown {
    h_prime: History,
    log_prob_sampled_paths: f64,       // raw forward SamplePaths density (srcLiftSum before L_jx strip)
    log_prob_sampled_paths_prime: f64, // raw reverse SamplePaths density (destLiftSum before L_mx strip)
    log_prob_mid_fwd: f64,             // logProbSplit / logProbMidFwd
    log_prob_mid_rev: f64,             // log_h2 / logProbMidRev
    log_lh_prime: f64,
    log_lh_history: f64,
    valid: bool,
    len_ln: f64,
    len_ik: f64,
    // w_z augmented-target weight fields (ts PGAForwardBreakdown).  For non-realigning pruneGraft the
    // align densities are 0 and the lift sums ARE the raw SamplePaths densities (no pendant lift to
    // strip, since PG's tempTree/tempTreePrime omit (j,x)/(m,x)).  For realigning reattachMtm they
    // carry the pendant AlignNodes densities + the pendant-lift-stripped sums.
    log_prob_align_fwd: f64, // logProbAlignFwd (0 for PG)
    log_prob_align_rev: f64, // logProbAlignRev (0 for PG)
    dest_lift_sum: f64,      // destLiftSum = logProbSampledPathsPrime − L_mx  (= logProbSampledPathsPrime for PG)
    src_lift_sum: f64,       // srcLiftSum  = logProbSampledPaths      − L_jx  (= logProbSampledPaths for PG)
}

/// Port of `ts/mcmc-runner.ts reattachWeight`: the coordinate-blind per-candidate MTM weight (fwd W
/// + home W̃) shared by pruneGraft (PG, align=0) and reattachMtm (PGA, w_z).  `prior_prime`/
/// `prior_hist` are the branch-length/tree prior at h′/h.  Returns `(logW, logWHome)`, `−∞` if invalid.
fn reattach_weight(
    bd: &PgaBreakdown, prior_prime: f64, prior_hist: f64, log_q: f64, log_q_tilde: f64,
) -> (f64, f64) {
    if !bd.valid {
        return (NEG_INF, NEG_INF);
    }
    let w = (bd.log_lh_prime - bd.log_prob_align_fwd) + prior_prime + bd.dest_lift_sum
        - bd.log_prob_mid_fwd - log_q;
    let w_home = (bd.log_lh_history - bd.log_prob_align_rev) + prior_hist + bd.src_lift_sum
        - bd.log_prob_mid_rev - log_q_tilde;
    (
        if w.is_finite() { w } else { NEG_INF },
        if w_home.is_finite() { w_home } else { NEG_INF },
    )
}

/// Port of `ts/mcmc.ts pruneGraftForward` (\algoref{prunegraft}) — the NON-realigning SPR forward
/// construction + the two target likelihoods.  Draws SamplePaths over `{(i,j),(j,k),(l,n)}` (rooted
/// `i`, INSERTION order — rng-budget-critical) then SampleMidpoint on `(l,m=j,n)`; the pendant `x`
/// carries its homology through `j→l→m` (`a_mx = ((a_jl∘a_lm)^T)∘a_jx`).  Reverse density: the
/// merged `(i,k)` path `= compose(i→j, j→k)`, oriented anc→desc per root `l` (transpose when `k`
/// is the ancestor).  `logTarget = logSub + logIndel` (no prior — the runner adds that).
#[allow(clippy::too_many_arguments)]
fn prune_graft_forward(
    rng: &mut MersenneTwister,
    i: Node, j: Node, x: Node, l: Node, n: Node,
    history: &History, l_lm: f64, l_mx: f64,
    q: &[f64], pi: &[f64], lambda: f64, mu: f64, r_frag: f64, mix: MixtureCfg, caps: CapCfg, table: &ObsTable,
    indel_factor: &IndelFactor,
) -> PgaBreakdown {
    let m = j;
    // k = j's neighbour other than i and x (binary tree ⇒ unique; = Children(j,tree,i).find(≠x)).
    // propose_attachment_point guarantees j has 3 neighbours {i,x,k}, so this is unreachable for the
    // ported move; on malformed input (TS `Children(...).find` → undefined → throws → runner rejects)
    // return an invalid breakdown gracefully (move rejects; NO wasm abort) rather than panicking.
    let k = match neighbours_of(j, &history.tree).iter().find(|&&c| c != i && c != x) {
        Some(&k) => k,
        None => {
            return PgaBreakdown {
                h_prime: history.clone(),
                log_prob_sampled_paths: NEG_INF,
                log_prob_sampled_paths_prime: NEG_INF,
                log_prob_mid_fwd: NEG_INF,
                log_prob_mid_rev: NEG_INF,
                log_lh_prime: f64::NAN,
                log_lh_history: f64::NAN,
                valid: false,
                len_ln: f64::NAN,
                len_ik: f64::NAN,
                log_prob_align_fwd: 0.0,
                log_prob_align_rev: 0.0,
                dest_lift_sum: NEG_INF,
                src_lift_sum: NEG_INF,
            };
        }
    };

    // BuildMSA → the transitive j→l homology a_jl.
    let root = canonical_root(&history.tree);
    let dir0 = directed_topology(&history.tree, root);
    let post0 = postorder(&history.tree, root);
    let msa = build_msa(history, root, &dir0, &post0);
    let a_jl = get_pair(&msa, j, l);

    // SamplePaths over {(i,j),(j,k),(l,n)} rooted at i (Set-INSERTION order).
    let temp_tree = [
        make_branch_key(i, j),
        make_branch_key(j, k),
        make_branch_key(l, n),
    ];
    let (sampled_vec, log_prob_sampled_paths) =
        sample_paths(&mut || rng.random(), &temp_tree, i, history, lambda, mu, r_frag);
    let sampled: FxHashMap<BranchKey, Vec<u8>> = sampled_vec.into_iter().collect();

    let len_ln = *history.branch_length.get(&make_branch_key(l, n)).unwrap();
    let len_ik = *history.branch_length.get(&make_branch_key(i, j)).unwrap()
        + *history.branch_length.get(&make_branch_key(j, k)).unwrap();

    let invalid = |lps: f64| PgaBreakdown {
        h_prime: history.clone(),
        log_prob_sampled_paths: lps,
        log_prob_sampled_paths_prime: NEG_INF,
        log_prob_mid_fwd: NEG_INF,
        log_prob_mid_rev: NEG_INF,
        log_lh_prime: f64::NAN,
        log_lh_history: f64::NAN,
        valid: false,
        len_ln: f64::NAN,
        len_ik: f64::NAN,
        log_prob_align_fwd: 0.0,
        log_prob_align_rev: 0.0,
        dest_lift_sum: NEG_INF,
        src_lift_sum: NEG_INF,
    };

    // Forward over-length guard (ts/mcmc.ts:2754): reject BEFORE the surgery + SampleMidpoint.
    if caps.proposal_seq_cap.is_finite()
        && max_proposed_node_len(sampled.values().map(|p| p.as_slice())) as f64 > caps.proposal_seq_cap
    {
        return invalid(log_prob_sampled_paths);
    }
    // a_jx = the (j→x) alignment (= DeleteBranch's returned pendant alignment).
    let a_jx = oriented_pairs(history, make_branch_key(j, x), j);
    if a_jl.len() != a_jx.len() {
        return invalid(log_prob_sampled_paths); // guard 1: j-l matches j-x
    }
    let (history_j, history_x, _l_jx) = delete_branch(history, j, x);
    let history_ik = merge_branches(i, j, k, &history_j);

    // SampleMidpoint(l, m=j, n, history_ik, phi_ln, l_lm).
    let t_ln = *history_ik.branch_length.get(&make_branch_key(l, n)).unwrap();
    let phi_ln = sampled.get(&make_branch_key(l, n)).unwrap();
    let (phi_lm, phi_mn, seq_len_m, log_prob_mid) =
        sample_midpoint_core(lambda, mu, r_frag, t_ln, l_lm, phi_ln, None, &mut || rng.random());
    let a_lm = state_path_to_pair_align(&phi_lm); // l→m
    let a_mn = state_path_to_pair_align(&phi_mn); // m→n
    let t_mn = t_ln - l_lm;
    let h_m = split_branch(l, m, n, &history_ik, l_lm, t_mn, seq_len_m, a_lm.clone(), a_mn);

    // a_mj = (a_jl ∘ a_lm)^T ; guard 2 ; a_mx = a_mj ∘ a_jx ; h' = AddBranch(m,x).
    let a_jm = compose_pairwise(&a_jl, &a_lm); // j→m
    let a_mj = transpose_pairs(&a_jm); // m→j
    if a_mj.len() != a_jx.len() {
        return invalid(log_prob_sampled_paths); // guard 2: m-j matches j-x
    }
    let a_mx = compose_pairwise(&a_mj, &a_jx); // m→x
    let h_prime = add_branch(m, x, &h_m, &history_x, l_mx, a_mx);

    // Reverse: phi_ik = compose(i→j, j→k); log_h2 = midpoint density of the (i,j,k) split.
    let psi_ij = sampled.get(&make_branch_key(i, j)).unwrap(); // i→j
    let psi_jk = sampled.get(&make_branch_key(j, k)).unwrap(); // j→k
    let phi_ik = compose_smide_state_paths(psi_ij, psi_jk); // i→k
    let t_ij = *history.branch_length.get(&make_branch_key(i, j)).unwrap();
    let t_jk = *history.branch_length.get(&make_branch_key(j, k)).unwrap();
    let log_h2 = log_sampled_midpoint_path_prob(lambda, mu, r_frag, t_ij, t_jk, psi_ij, psi_jk);

    // Reverse SamplePaths density over {(l,m),(m,n),(i,k)} rooted at l — each path oriented
    // anc→desc per root l (BranchPaths.get transposes to the query orientation).
    let dir_l = directed_topology(&h_prime.tree, l);
    let orient = |bk: BranchKey, src_anc: Node, path: &[u8]| -> (BranchKey, Vec<u8>) {
        let (lo, hi) = parse_branch(bk);
        if anc(lo, hi, &dir_l) == src_anc {
            (bk, path.to_vec())
        } else {
            (bk, transpose_smide_state_path(path))
        }
    };
    let temp_prime = [
        make_branch_key(l, m),
        make_branch_key(m, n),
        make_branch_key(i, k),
    ];
    let proposed = vec![
        orient(make_branch_key(l, m), l, &phi_lm),
        orient(make_branch_key(m, n), m, &phi_mn),
        orient(make_branch_key(i, k), i, &phi_ik),
    ];
    let log_prob_sampled_paths_prime =
        log_sampled_paths_prob(&temp_prime, l, &h_prime, &proposed, lambda, mu, r_frag);

    // Mixture-aware weight likelihood (see the note in prune_graft_align_forward): the non-realigning
    // SPR / NNI weight must use the SAME +Γ/+I mixture as the accept target.  Trivial mix ⇒ log_sub_history.
    let log_lh_prime =
        log_sub_history_mix(&h_prime, q, pi, mix, table) + indel_factor.log_indel(&h_prime);
    let log_lh_history =
        log_sub_history_mix(history, q, pi, mix, table) + indel_factor.log_indel(history);
    let valid = log_prob_mid.is_finite() && log_prob_sampled_paths.is_finite();

    PgaBreakdown {
        h_prime,
        log_prob_sampled_paths,
        log_prob_sampled_paths_prime,
        log_prob_mid_fwd: log_prob_mid,
        log_prob_mid_rev: log_h2,
        log_lh_prime,
        log_lh_history,
        valid,
        len_ln,
        len_ik,
        // Non-realigning PG: no pendant realign ⇒ align densities 0; PG's tempTree/tempTreePrime omit
        // (j,x)/(m,x) so the lift sums ARE the raw SamplePaths densities (nothing to strip).
        log_prob_align_fwd: 0.0,
        log_prob_align_rev: 0.0,
        dest_lift_sum: log_prob_sampled_paths_prime,
        src_lift_sum: log_prob_sampled_paths,
    }
}

/// `kStar(b)` (ts/mcmc-runner.ts:3057): the K-or-N crossover above which the carried-CLV up-down peel
/// (`useFastLogSub`) beats the full re-peel — `ceil(2b/(b−2))` for `b>4`, `∞` (never) for `b≤4`, where
/// `b` = the CURRENT history's branch count (`history.tree.size`).  `useFastLogSub` fires iff
/// single-class + realign + `K ≥ kStar(b)`; the engine builds the carried scorer + routes `logLHPrime`
/// through it in EXACTLY those cases so the reattach weight matches the runner bit-for-bit.
fn k_star(b: usize) -> usize {
    if b > 4 {
        (3 * b - 3) / (b - 2) // = ceil(2b/(b−2)); child rate < parent ⇒ exact integer ceil
    } else {
        usize::MAX
    }
}

/// Port of `ts/mcmc.ts pruneGraftAlignForward` (the REALIGNING SPR forward + the w_z augmented-target
/// weight) — the realign=true path reattachMtm uses.  Full-envelope, no peels/mode2/fast-path (the
/// base case).  vs `prune_graft_forward`: (1) the tempTree carries (j,x) too ⇒ SamplePaths lifts the
/// pendant (L_jx); (2) SplitAndAlign (not SampleMidpoint) inserts m AND re-samples the pendant (m,x);
/// (3) the reverse uses logSplitAndAlignProbDecomposed; (4) tempTreePrime carries (m,x); (5) the w_z
/// lift sums STRIP the single pendant lift (destLiftSum = logProbSampledPathsPrime − L_mx, srcLiftSum
/// = logProbSampledPaths − L_jx), and the align densities are non-zero.
#[allow(clippy::too_many_arguments)]
fn prune_graft_align_forward(
    rng: &mut MersenneTwister,
    i: Node, j: Node, x: Node, l: Node, n: Node,
    history: &History, l_lm: f64, l_mx: f64,
    // `q`/`pi` = the RESIDENT (current-model) generator — drives the ACCEPT scoring (logLHPrime /
    // logLHHistory = the substitution likelihood; for GY94 this is the override's CURRENT ω).
    // `scorer_q`/`scorer_pi` = the INPUT `params.sub` (base) — drives the realign PROPOSAL EMISSION
    // (split_and_align + its edge peel + log_split_and_align_prob).  TS's `pruneGraftAlignForward` scores
    // the realign proposal under `params.sub` (usePeel gates on subIsSingleClass, NOT factorOverrides —
    // ts/mcmc-runner.ts:3068) but the accept under the override (`reattachTargetConfig`), so for a
    // substitution-OVERRIDE model (GY94) the two Qs DIFFER once ω/κ drift off the base.  For non-override
    // / +I/+Γ chains `scorer_q == q` ⇒ byte-identical.
    q: &[f64], pi: &[f64], scorer_q: &[f64], scorer_pi: &[f64], lambda: f64, mu: f64, r_frag: f64, mix: MixtureCfg, caps: CapCfg,
    // When `Some`, the reattach WEIGHT's substitution term `logLHPrime` is scored via the carried-CLV
    // up-down peel (`score_external_hprime`) — the runner's `useFastLogSub` fast path — instead of the
    // exact full peel; the scorer is built ONCE per (j,x) prune (candidate-invariant) by the caller.
    // `None` ⇒ exact full peel (`log_sub_history_mix`), byte-identical to the pre-fast-path forward.
    scorer: Option<&CarriedClvScorer>,
    // The reattach `usePeel` gate (ts/mcmc-runner.ts:3068): single-class + K≥kStar(b).  When true, the
    // ALIGNMENT-proposal midpoint `seqm` (BOTH forward `split_and_align` and reverse
    // `log_split_and_align_prob`) is read from the edge peel of `(l,n)`/`(i,k)` at the split fraction —
    // matching runMCMC's `peelsFor` seam bit-for-bit.  false ⇒ exact `log_history_root_pswm` ⇒ byte-identical.
    use_edge_peel: bool, table: &ObsTable,
    // DATED (mode-2): `Some((l_mn, l_ik))` — the independently-drawn (m,n) branch length (threaded into
    // `split_and_align`'s midpoint) + the merged (i,k) edge length (replacing `bl(i,j)+bl(j,k)`). `None`
    // ⇒ Mode-1 free-branch-length (byte-identical to every existing caller: reattachMtm/pruneGraft/nni).
    mode2: Option<(f64, f64)>,
    indel_factor: &IndelFactor,
    // §X1 finite band (Infinity ⇒ full ⇒ byte-identical).  The realign guide MSA + relay endpoint are
    // built per direction below (fwd on history_ik, rev on h_prime).
    band_width: f64,
    // §X2 minimalRealignEnvelope: when true, pin the cross-topology-persistent columns (REPLACE the band —
    // confines even at band_width=Infinity).  flank_erode = the discriminating-pin run-edge release.
    minimal_realign_envelope: bool,
    flank_erode: usize,
) -> PgaBreakdown {
    let m = j;
    let k = match neighbours_of(j, &history.tree).iter().find(|&&c| c != i && c != x) {
        Some(&k) => k,
        None => {
            return PgaBreakdown {
                h_prime: history.clone(), log_prob_sampled_paths: NEG_INF,
                log_prob_sampled_paths_prime: NEG_INF, log_prob_mid_fwd: NEG_INF,
                log_prob_mid_rev: NEG_INF, log_lh_prime: f64::NAN, log_lh_history: f64::NAN,
                valid: false, len_ln: f64::NAN, len_ik: f64::NAN, log_prob_align_fwd: 0.0,
                log_prob_align_rev: 0.0, dest_lift_sum: NEG_INF, src_lift_sum: NEG_INF,
            };
        }
    };
    // SamplePaths over {(i,j),(j,k),(j,x),(l,n)} rooted i (Set-INSERTION order — includes the pendant).
    let temp_tree = [
        make_branch_key(i, j),
        make_branch_key(j, k),
        make_branch_key(j, x),
        make_branch_key(l, n),
    ];
    let (sampled_vec, log_prob_sampled_paths) =
        sample_paths(&mut || rng.random(), &temp_tree, i, history, lambda, mu, r_frag);
    let sampled: FxHashMap<BranchKey, Vec<u8>> = sampled_vec.into_iter().collect();

    let len_ln = *history.branch_length.get(&make_branch_key(l, n)).unwrap();
    let len_ik = match mode2 {
        Some((_, l_ik)) => l_ik, // dated: the merged (i,k) edge from the dated wrapper
        None => *history.branch_length.get(&make_branch_key(i, j)).unwrap() + *history.branch_length.get(&make_branch_key(j, k)).unwrap(),
    };
    let invalid = |lps: f64| PgaBreakdown {
        h_prime: history.clone(), log_prob_sampled_paths: lps,
        log_prob_sampled_paths_prime: NEG_INF, log_prob_mid_fwd: NEG_INF, log_prob_mid_rev: NEG_INF,
        log_lh_prime: f64::NAN, log_lh_history: f64::NAN, valid: false, len_ln: f64::NAN,
        len_ik: f64::NAN, log_prob_align_fwd: NEG_INF, log_prob_align_rev: NEG_INF,
        dest_lift_sum: NEG_INF, src_lift_sum: NEG_INF,
    };
    // Forward over-length guard (ts/mcmc.ts:2521): reject BEFORE the O(L²) realign.
    if caps.proposal_seq_cap.is_finite()
        && max_proposed_node_len(sampled.values().map(|p| p.as_slice())) as f64 > caps.proposal_seq_cap
    {
        return invalid(log_prob_sampled_paths);
    }

    let (history_j, history_x, _l_jx) = delete_branch(history, j, x);
    let mut history_ik = merge_branches(i, j, k, &history_j);
    // DATED: the merged (i,k) edge is the wrapper's `l_ik` (ρ_ik·|t_i−t_k|), NOT merge_branches' default
    // `bl(i,j)+bl(j,k)` — so h' scores logLHPrime over the correct dated length (TS mcmc.ts:2598-2599).
    if let Some((_, l_ik)) = mode2 {
        history_ik.branch_length.insert(make_branch_key(i, k), l_ik);
    }
    // `sample_paths` stored the (l,n) path oriented anc→desc per the SAMPLE root `i`; `split_and_align`
    // expects it oriented l→n (TS `BranchPaths.get(l,n)`, which stores canonically + transposes).  When
    // the target edge's ancestor rooted at `i` is `n` (not `l`) — as the DATED move can produce, since
    // `time_valid_edges` orients (l,n) per the DATED root, which may disagree with the prune root `i` —
    // reorient to l→n.  For `reattach_mtm` (candidates oriented per `i`) `anc==l` always ⇒ no-op.
    let phi_ln_stored = sampled.get(&make_branch_key(l, n)).unwrap().clone();
    // Reorient to l→n ONLY in the DATED case (mode2.is_some()): Mode-1 callers (reattach_mtm/nni/align)
    // orient (l,n) per the SAME root `i` sample_paths uses ⇒ anc==l always ⇒ a proven no-op, so skip the
    // O(N) BFS entirely there.  Dated (time_valid_edges orients per the dated root) can disagree ⇒ transpose.
    let phi_ln = if mode2.is_none() || anc(l.min(n), l.max(n), &directed_topology(&history.tree, i)) == l {
        phi_ln_stored
    } else {
        transpose_smide_state_path(&phi_ln_stored)
    };
    // §X2 minimal-pins: the cross-topology-persistent anchor COLUMN set, built ONCE from the base `history`
    // + the invariant attachment {i,j=m,k,l,n,x}, then resolved PER FRAME inside split_and_align (fwd, h_m)
    // and log_split_and_align_prob (rev, history).  Empty ⇒ pins=None ⇒ byte-identical §X1 banded/full.
    let pin_cols: Vec<Vec<(Node, usize)>> = if minimal_realign_envelope {
        cross_topology_persistent_pin_columns(history, i, j, k, l, n, x, flank_erode)
    } else {
        Vec::new()
    };
    // SplitAndAlign: insert m on (l,n) + re-sample the pendant (m,x).  Returns the two midpoint paths,
    // the pendant path, h', and (logProbSplit=mid+align, logProbMidFwd=mid, logProbAlignFwd=align).
    // §X1 FWD band: guide MSA = BuildMSA(history) [the BASE history — TS pruneGraftAlignForward's
    // guideMSA=BuildMSA(history), ts/mcmc.ts:2567; x is present here for GetPair(k,x), unlike history_ik
    // which has x removed], relay = nearFarEndpoints(history, x, l, n).0.  Built when banding OR pinning
    // (the guide MSA + relay are needed for the per-frame pin resolution even at band_width=Infinity).
    let (relay_fwd, guide_msa_fwd): (Option<Node>, Vec<Vec<(Node, usize)>>) = if band_width.is_finite() || minimal_realign_envelope {
        let r = canonical_root(&history.tree);
        let d = directed_topology(&history.tree, r);
        let p = postorder(&history.tree, r);
        (Some(near_far_endpoints(&history.tree, x, l, n).0), build_msa(history, r, &d, &p))
    } else {
        (None, Vec::new())
    };
    let (phi_lm, phi_mn, phi_mx, h_prime, log_prob_split, log_prob_mid_fwd, log_prob_align_fwd) =
        split_and_align(&mut || rng.random(), l, m, n, x, &history_ik, &history_x, &phi_ln, l_lm, l_mx, scorer_q, scorer_pi, lambda, mu, r_frag, mix, use_edge_peel, mode2.map(|(l_mn, _)| l_mn), table, relay_fwd, &guide_msa_fwd, band_width, &pin_cols, None);

    // Reverse: phi_ik = compose(i→j, j→k); logSplitAndAlignProbDecomposed on the base history.
    let psi_ij = sampled.get(&make_branch_key(i, j)).unwrap();
    let psi_jk = sampled.get(&make_branch_key(j, k)).unwrap();
    let psi_jx = sampled.get(&make_branch_key(j, x)).unwrap();
    let phi_ik = compose_smide_state_paths(psi_ij, psi_jk);
    // §X1 REV band: guide MSA = BuildMSA(h_prime), relay = nearFarEndpoints(h_prime, x, i, k).0.  Built
    // when banding OR pinning (the §X2 reverse pin resolution runs on the base `history` frame below).
    let (relay_rev, guide_msa_rev): (Option<Node>, Vec<Vec<(Node, usize)>>) = if band_width.is_finite() || minimal_realign_envelope {
        let r = canonical_root(&h_prime.tree);
        let d = directed_topology(&h_prime.tree, r);
        let p = postorder(&h_prime.tree, r);
        (Some(near_far_endpoints(&h_prime.tree, x, i, k).0), build_msa(&h_prime, r, &d, &p))
    } else {
        (None, Vec::new())
    };
    let (_log_prob_split_prime, log_prob_mid_rev, log_prob_align_rev) =
        log_split_and_align_prob(i, j, k, x, history, psi_ij, psi_jk, psi_jx, scorer_q, scorer_pi, lambda, mu, r_frag, mix, use_edge_peel, table, relay_rev, &guide_msa_rev, band_width, &pin_cols, None);

    // Reverse SamplePaths density over {(l,m),(m,n),(m,x),(i,k)} rooted l, oriented anc→desc.
    let dir_l = directed_topology(&h_prime.tree, l);
    let orient = |bk: BranchKey, src_anc: Node, path: &[u8]| -> (BranchKey, Vec<u8>) {
        let (lo, hi) = parse_branch(bk);
        if anc(lo, hi, &dir_l) == src_anc {
            (bk, path.to_vec())
        } else {
            (bk, transpose_smide_state_path(path))
        }
    };
    let temp_prime = [
        make_branch_key(l, m),
        make_branch_key(m, n),
        make_branch_key(m, x),
        make_branch_key(i, k),
    ];
    let proposed = vec![
        orient(make_branch_key(l, m), l, &phi_lm),
        orient(make_branch_key(m, n), m, &phi_mn),
        orient(make_branch_key(m, x), m, &phi_mx),
        orient(make_branch_key(i, k), i, &phi_ik),
    ];
    let log_prob_sampled_paths_prime =
        log_sampled_paths_prob(&temp_prime, l, &h_prime, &proposed, lambda, mu, r_frag);

    // w_z lift strip: L_mx (root l, on h') and L_jx (root i, on history), each the pendant-only lift.
    let mx_bk = make_branch_key(m, x);
    let mx_oriented = vec![orient(mx_bk, m, &phi_mx)];
    let l_mx_lift = log_sampled_paths_prob(&[mx_bk], l, &h_prime, &mx_oriented, lambda, mu, r_frag);
    let jx_bk = make_branch_key(j, x);
    let jx_oriented = vec![(jx_bk, psi_jx.clone())]; // rooted i, anc(j,x)=j ⇒ psi_jx (j→x) as-is
    let l_jx_lift = log_sampled_paths_prob(&[jx_bk], i, history, &jx_oriented, lambda, mu, r_frag);
    let dest_lift_sum = log_prob_sampled_paths_prime - l_mx_lift;
    let src_lift_sum = log_prob_sampled_paths - l_jx_lift;

    // The MTM reattach weight's target likelihood MUST use the SAME mixture as the accept target
    // (TS `logLHPrime` routes through `computeLogSub` over the +Γ/+I blocky matrix).  Single-class
    // `log_sub_history` here would drop the mixture correction from the weight ⇒ the weight (hence
    // logHR) diverges by exactly the +Γ mixture term (the alignNode/alignSubtree moves score their
    // target via `engine_full_target`, which is already mixture-aware — that is why only reattachMtm
    // showed the divergence).  `log_sub_history_mix` reduces to `log_sub_history` for the trivial mix.
    // logLHPrime: the fast carried-CLV weight (matching the runner's `substLogSubFast`) when a scorer is
    // supplied, else the exact full peel.  logLHistory (the base's weight) is ALWAYS the exact peel —
    // matching TS `logTarget(history)` (ts/mcmc.ts:2643), which does NOT use the fast path.
    let log_lh_prime = match scorer {
        Some(sc) => sc.score_external_hprime(&h_prime, m, l, n) + indel_factor.log_indel(&h_prime),
        None => log_sub_history_mix(&h_prime, q, pi, mix, table) + indel_factor.log_indel(&h_prime),
    };
    let log_lh_history =
        log_sub_history_mix(history, q, pi, mix, table) + indel_factor.log_indel(history);
    let valid = log_prob_split.is_finite() && log_prob_sampled_paths.is_finite();

    PgaBreakdown {
        h_prime,
        log_prob_sampled_paths,
        log_prob_sampled_paths_prime,
        log_prob_mid_fwd,
        log_prob_mid_rev,
        log_lh_prime,
        log_lh_history,
        valid,
        len_ln,
        len_ik,
        log_prob_align_fwd,
        log_prob_align_rev,
        dest_lift_sum,
        src_lift_sum,
    }
}

/// Validation entry: run `prune_graft_forward` for a supplied attachment `(i,j,x,l,n)` +
/// offsets `(l_lm,l_mx)` with a fresh MT19937.  Returns JSON of the breakdown log-fields +
/// h′'s branch-length set + canonical pairwise (for a bit-check vs TS `pruneGraftForward`).
#[allow(clippy::too_many_arguments)]
/// Serialize a `PgaBreakdown` (all log-fields incl. the w_z align/lift fields) + h′'s branch-length
/// set + canonical pairwise, for a bit-check vs TS.  Shared by the PG + PGA validation entries.
fn pga_breakdown_json(bd: &PgaBreakdown) -> String {
    #[derive(Serialize)]
    struct Pw {
        lo: Node,
        hi: Node,
        pairs: Vec<[usize; 2]>,
    }
    #[derive(Serialize)]
    struct Out {
        #[serde(rename = "logProbSampledPaths")]
        log_prob_sampled_paths: f64,
        #[serde(rename = "logProbSampledPathsPrime")]
        log_prob_sampled_paths_prime: f64,
        #[serde(rename = "logProbMidFwd")]
        log_prob_mid_fwd: f64,
        #[serde(rename = "logProbMidRev")]
        log_prob_mid_rev: f64,
        #[serde(rename = "logProbAlignFwd")]
        log_prob_align_fwd: f64,
        #[serde(rename = "logProbAlignRev")]
        log_prob_align_rev: f64,
        #[serde(rename = "destLiftSum")]
        dest_lift_sum: f64,
        #[serde(rename = "srcLiftSum")]
        src_lift_sum: f64,
        #[serde(rename = "logLHPrime")]
        log_lh_prime: f64,
        #[serde(rename = "logLHistory")]
        log_lh_history: f64,
        valid: bool,
        #[serde(rename = "lenLn")]
        len_ln: f64,
        #[serde(rename = "lenIk")]
        len_ik: f64,
        branches: Vec<[f64; 3]>,
        pairwise: Vec<Pw>,
    }
    let mut branches: Vec<[f64; 3]> = bd
        .h_prime
        .tree
        .iter()
        .map(|&bk| {
            let (lo, hi) = parse_branch(bk);
            [lo as f64, hi as f64, *bd.h_prime.branch_length.get(&bk).unwrap_or(&0.0)]
        })
        .collect();
    branches.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap().then(a[1].partial_cmp(&b[1]).unwrap()));
    let mut pairwise: Vec<Pw> = bd
        .h_prime
        .pairwise
        .iter()
        .map(|(&bk, p)| {
            let (lo, hi) = parse_branch(bk);
            Pw { lo, hi, pairs: p.clone() }
        })
        .collect();
    pairwise.sort_by_key(|pw| (pw.lo, pw.hi));
    serde_json::to_string(&Out {
        log_prob_sampled_paths: bd.log_prob_sampled_paths,
        log_prob_sampled_paths_prime: bd.log_prob_sampled_paths_prime,
        log_prob_mid_fwd: bd.log_prob_mid_fwd,
        log_prob_mid_rev: bd.log_prob_mid_rev,
        log_prob_align_fwd: bd.log_prob_align_fwd,
        log_prob_align_rev: bd.log_prob_align_rev,
        dest_lift_sum: bd.dest_lift_sum,
        src_lift_sum: bd.src_lift_sum,
        log_lh_prime: bd.log_lh_prime,
        log_lh_history: bd.log_lh_history,
        valid: bd.valid,
        len_ln: bd.len_ln,
        len_ik: bd.len_ik,
        branches,
        pairwise,
    })
    .unwrap_or_default()
}

pub fn engine_prune_graft_forward(
    d: &HistoryData, i: Node, j: Node, x: Node, l: Node, n: Node, l_lm: f64, l_mx: f64,
    q: &[f64], pi: &[f64], lambda: f64, mu: f64, r_frag: f64, seed: u32,
) -> String {
    let h = History::from_data(d);
    let mut rng = MersenneTwister::new(seed);
    // The isolation entry validates the forward algebra uncapped; the length cap is exercised
    // end-to-end through the full move at the default ratio (engine_move_chain).
    let bd = prune_graft_forward(&mut rng, i, j, x, l, n, &h, l_lm, l_mx, q, pi, lambda, mu, r_frag, MixtureCfg::trivial(), CapCfg::UNCAPPED, &ObsTable::default(), &IndelFactor::Rates { lambda, mu, r: r_frag });
    pga_breakdown_json(&bd)
}

/// Validation entry: `prune_graft_align_forward` (realign) for a supplied attachment + offsets,
/// fresh MT19937 — JSON breakdown (incl. w_z align/lift fields) for a bit-check vs TS.
#[allow(clippy::too_many_arguments)]
pub fn engine_prune_graft_align_forward(
    d: &HistoryData, i: Node, j: Node, x: Node, l: Node, n: Node, l_lm: f64, l_mx: f64,
    q: &[f64], pi: &[f64], lambda: f64, mu: f64, r_frag: f64, seed: u32,
) -> String {
    let h = History::from_data(d);
    let mut rng = MersenneTwister::new(seed);
    let bd = prune_graft_align_forward(&mut rng, i, j, x, l, n, &h, l_lm, l_mx, q, pi, q, pi, lambda, mu, r_frag, MixtureCfg::trivial(), CapCfg::UNCAPPED, None, false, &ObsTable::default(), None, &IndelFactor::Rates { lambda, mu, r: r_frag }, f64::INFINITY, false, 0);
    pga_breakdown_json(&bd)
}


/// WASM/native entry: `SamplePaths` over the WHOLE tree (canonical order), MT19937 seed.
/// Returns JSON `{paths:[{lo,hi,path:[u8]}], logProb}`.
pub fn engine_sample_paths(d: &HistoryData, root: Node, lambda: f64, mu: f64, r_frag: f64, seed: u32) -> String {
    let h = History::from_data(d);
    let subtree = canonical_sorted_branches(&h);
    let mut rng = MersenneTwister::new(seed);
    let (paths, log_prob) = sample_paths(&mut || rng.random(), &subtree, root, &h, lambda, mu, r_frag);
    #[derive(Serialize)]
    struct P {
        lo: Node,
        hi: Node,
        path: Vec<u8>,
    }
    #[derive(Serialize)]
    struct Out {
        paths: Vec<P>,
        #[serde(rename = "logProb")]
        log_prob: f64,
    }
    let ps: Vec<P> = paths
        .into_iter()
        .map(|(bk, path)| {
            let (lo, hi) = parse_branch(bk);
            P { lo, hi, path }
        })
        .collect();
    serde_json::to_string(&Out { paths: ps, log_prob }).unwrap_or_default()
}

/// Port of `ts/hmm.ts StatePathToPairAlign`: a SMIDE state path → the (ancestor→descendant)
/// pairwise pairs `[[ancPos, descPos]]` (M pushes a pair + advances both, I advances descendant,
/// D advances ancestor; S/E skipped).
fn state_path_to_pair_align(path: &[u8]) -> Vec<[usize; 2]> {
    let mut pairs = Vec::new();
    let (mut x, mut y) = (0usize, 0usize);
    for &s in path {
        if s == ST_M {
            pairs.push([x, y]);
            x += 1;
            y += 1;
        } else if s == ST_I {
            y += 1;
        } else if s == ST_D {
            x += 1;
        }
    }
    pairs
}

/// Port of `ts/history.ts DeleteBranch` (the split): remove the `(u,v)` edge and return
/// `(hm, hx, ell)` — the u-side sub-history (containing `u`), the v-side sub-history
/// (containing `v` + its subtree), and the branch length.  Each sub-history keeps only its
/// component's branches / lengths / pairwise / seq_len / seqs.
fn delete_branch(h: &History, u: Node, v: Node) -> (History, History, f64) {
    let bk = make_branch_key(u, v);
    let ell = *h.branch_length.get(&bk).unwrap_or(&0.0);
    // v-side node set = BFS from v over the tree with the (u,v) edge removed.  Build the
    // adjacency ONCE (O(N)) then BFS over it (O(N)) — the old form re-scanned ALL tree edges
    // per popped node, which was O(N²) (asymptotic regression vs TS's cached-adjacency
    // Descendants; §18 fix 3).
    let mut adj: FxHashMap<Node, Vec<Node>> = FxHashMap::default();
    for &b in h.tree.iter() {
        if b == bk {
            continue;
        }
        let (a, c) = parse_branch(b);
        adj.entry(a).or_default().push(c);
        adj.entry(c).or_default().push(a);
    }
    let mut v_side: FxHashSet<Node> = FxHashSet::default();
    v_side.insert(v);
    let mut stack = vec![v];
    while let Some(cur) = stack.pop() {
        if let Some(nbrs) = adj.get(&cur) {
            for &n in nbrs {
                if v_side.insert(n) {
                    stack.push(n);
                }
            }
        }
    }
    let empty = || History {
        tree: Tree::default(),
        branch_length: FxHashMap::default(),
        seq_len: FxHashMap::default(),
        seqs: FxHashMap::default(),
        pairwise: FxHashMap::default(),
    };
    let mut hm = empty();
    let mut hx = empty();
    for &b in h.tree.iter() {
        if b == bk {
            continue;
        }
        let (a, _c) = parse_branch(b);
        let target = if v_side.contains(&a) { &mut hx } else { &mut hm };
        target.tree.insert(b);
        if let Some(&l) = h.branch_length.get(&b) {
            target.branch_length.insert(b, l);
        }
        if let Some(p) = h.pairwise.get(&b) {
            target.pairwise.insert(b, p.clone());
        }
    }
    for (&n, &l) in &h.seq_len {
        let target = if v_side.contains(&n) { &mut hx } else { &mut hm };
        target.seq_len.insert(n, l);
    }
    for (&n, s) in &h.seqs {
        let target = if v_side.contains(&n) { &mut hx } else { &mut hm };
        target.seqs.insert(n, s.clone());
    }
    (hm, hx, ell)
}

// ===========================================================================
// Triad (13-state) kernel — the node-realign core (ts/tkf.ts).  States (indices
// load-bearing): SS=0 sI=1 MM=2 mI=3 MD=4 IM=5 iI=6 ID=7 Ds=8 Dm=9 Di=10 Dd=11
// EE=12.  ID=7 is the sole null state (TriadElim removes it).  SMIDE codes for the
// (Y,Z) projection: S=0 M=1 I=2 D=3 E=4.  The 13×13 transition matrix is built by the
// already-validated `tkf92::tkf92_triad_log_transition`.
// ===========================================================================

const TRIAD_ID: usize = 7;
const TRIAD_EE_S: usize = 12;

/// Triad state → (Y, Z) SMIDE projection (mirrors `tkf92.rs TRIAD_YZ`); used by
/// `triad_index` (the ComposeTriadPath reverse lookup).
const ENGINE_TRIAD_YZ: [(u8, u8); 13] = [
    (0, 0), (0, 2), (1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3), (3, 0), (3, 1), (3, 2), (3, 3), (4, 4),
];
/// f_y projection (Y / joint): SMIDE code, or 255 = None (dropped).  ts/tkf.ts SplitTriadPath f_y.
const TRIAD_FY: [u8; 13] = [0, 255, 1, 255, 1, 2, 255, 2, 3, 3, 3, 3, 4];
/// f_z projection (Z / conditional): SMIDE code, or 255 = None.  ts/tkf.ts SplitTriadPath f_z.
const TRIAD_FZ: [u8; 13] = [0, 2, 1, 2, 3, 1, 2, 3, 255, 255, 255, 255, 4];
/// The 10 emitting states (ascending): MM/sI/mI/MD/IM/iI/Ds/Dm/Di/Dd (SS, ID, EE never emit).
const TRIAD_EMIT_STATES: [usize; 10] = [1, 2, 3, 4, 5, 6, 8, 9, 10, 11];

/// Does triad `state` emit mid-symbol `sym` (SMIDE code M=1/I=2/D=3)?  M←MM(2);
/// I←{sI,mI,IM,iI}; D←{MD,Ds,Dm,Di,Dd}.
fn triad_emits(state: usize, sym: u8) -> bool {
    match sym {
        1 => state == 2,
        2 => matches!(state, 1 | 3 | 5 | 6),
        3 => matches!(state, 4 | 8 | 9 | 10 | 11),
        _ => false,
    }
}

/// The unique triad state with SMIDE projection `(y, z)` (ComposeTriadPath's `triadIndex`).
fn triad_index(y: u8, z: u8) -> u8 {
    for (i, &(yy, zz)) in ENGINE_TRIAD_YZ.iter().enumerate() {
        if yy == y && zz == z {
            return i as u8;
        }
    }
    panic!("triad_index: no state for ({y},{z})");
}

/// `ts/hmm.ts StripPath`: drop the S and E sentinels → the interior states (= mid-symbols).
fn strip_path(path: &[u8]) -> &[u8] {
    // TS StripPath slices gracefully; a too-short path is an unreachable invariant (valid paths carry
    // S+E).  debug_assert (not release assert!) so a malformed path can't ABORT wasm — consistent with
    // the other name-deferred fail-fast invariants (rust-port.md §15).
    debug_assert!(path.len() >= 2, "strip_path: path must have S and E");
    if path.len() < 2 {
        return &[];
    }
    &path[1..path.len() - 1]
}

/// `ts/tkf.ts SplitTriadPath`: a triad path → the two SMIDE paths `(phi_lm=Y, phi_mn=Z)` via
/// the f_y / f_z projection tables (None dropped).  NOT `TRIAD_YZ`.
fn split_triad_path(path: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let mut y = Vec::with_capacity(path.len());
    let mut z = Vec::with_capacity(path.len());
    for &s in path {
        let fy = TRIAD_FY[s as usize];
        if fy != 255 {
            y.push(fy);
        }
        let fz = TRIAD_FZ[s as usize];
        if fz != 255 {
            z.push(fz);
        }
    }
    (y, z)
}

/// `Σ` over path transitions of the 13×13 `logT` (early −∞); the triad analog of
/// `log_path_trans_prob`.
fn log_path_trans_prob_triad(t: &[[f64; 13]; 13], path: &[u8]) -> f64 {
    let mut s = 0.0f64;
    for w in path.windows(2) {
        let v = t[w[0] as usize][w[1] as usize];
        if v == NEG_INF {
            return NEG_INF;
        }
        s += v;
    }
    s
}

/// `ts/tkf.ts TriadElim`: eliminate the null state ID=7 by a scalar Schur complement.
/// `t'[i][j] = logAddExp(t[i][j], t[i][ID] + logQSum + t[ID][j])` for `i,j ≠ ID` (reading the
/// ORIGINAL ID row/col), then void the ID row+col to −∞.  `logQSum = ln(1/(1−q))`,
/// `q = exp(t[ID][ID])`: `−∞ ⇒ 0`, `≥0 ⇒ −∞`, else `−log1mexp(−logQ)`.
fn triad_elim(mut t: [[f64; 13]; 13]) -> [[f64; 13]; 13] {
    let log_q = t[TRIAD_ID][TRIAD_ID];
    let log_qsum = if log_q == NEG_INF {
        0.0
    } else if log_q >= 0.0 {
        NEG_INF
    } else {
        -log_1m_exp(-log_q)
    };
    let orig = t; // read the pre-void ID row/col from this copy
    if log_qsum != NEG_INF {
        for i in 0..13 {
            if i == TRIAD_ID {
                continue;
            }
            let a = orig[i][TRIAD_ID];
            if a == NEG_INF {
                continue;
            }
            for j in 0..13 {
                if j == TRIAD_ID {
                    continue;
                }
                let b = orig[TRIAD_ID][j];
                if b == NEG_INF {
                    continue;
                }
                let log_via = (a + log_qsum) + b;
                t[i][j] = log_add_exp(t[i][j], log_via);
            }
        }
    }
    for i in 0..13 {
        t[i][TRIAD_ID] = NEG_INF;
        t[TRIAD_ID][i] = NEG_INF;
    }
    t
}

/// `ts/tkf.ts TriadForwardMatrix` (constructor): the 1D Forward DP `log_f[pos][state]` over the
/// mid-symbol `output` (= `strip_path(phi_ln)`), on the ELIMINATED transition `t`.  Seed
/// `log_f[0][SS]=0`; per position fill each emitting state `j` (ascending) with `logSumExp_i(t[i][j]
/// + prev[i])` over all 13 `i`; the final `log_f[len][EE] = logSumExp_{i≠EE}(last[i] + t[i][EE])`.
fn triad_forward(t: &[[f64; 13]; 13], output: &[u8]) -> Vec<[f64; 13]> {
    let path_len = output.len();
    let mut log_f = vec![[NEG_INF; 13]; path_len + 1];
    log_f[0][0] = 0.0; // SS
    for pos in 1..=path_len {
        let sym = output[pos - 1];
        for &j in TRIAD_EMIT_STATES.iter() {
            if !triad_emits(j, sym) {
                continue;
            }
            let mut incoming = [NEG_INF; 13];
            for i in 0..13 {
                incoming[i] = t[i][j] + log_f[pos - 1][i];
            }
            log_f[pos][j] = log_sum_exp(&incoming);
        }
    }
    let mut incoming_ee = [NEG_INF; 12];
    for i in 0..12 {
        incoming_ee[i] = log_f[path_len][i] + t[i][TRIAD_EE_S];
    }
    log_f[path_len][TRIAD_EE_S] = log_sum_exp(&incoming_ee);
    log_f
}

/// `ts/tkf.ts TriadForwardMatrix.traceback(rng)`: stochastic backward sampling of the reduced
/// triad path.  Its OWN rng rule (distinct from smide_traceback): all-13 index-order enumeration,
/// max-shift + logSumExp of the SHIFTED array, then the SUBTRACT-FROM-r loop with STRICT `<`
/// (`while prev<13 && p[prev]<r { r−=p[prev]; prev+=1 }`), `logProb += p[prev].dln()` (log of the
/// exp'd probability).  ONE rng draw per step; `path_len + 1` draws total.
fn triad_traceback<R: FnMut() -> f64>(
    log_f: &[[f64; 13]], t: &[[f64; 13]; 13], path_len: usize, rng: &mut R,
) -> (Vec<u8>, f64) {
    let mut path: Vec<u8> = vec![TRIAD_EE_S as u8];
    let mut pos = path_len;
    let mut state = TRIAD_EE_S;
    let mut log_prob = 0.0f64;
    while pos > 0 || state != 0 {
        let prev_pos = if state == TRIAD_EE_S { pos } else { pos - 1 };
        let mut log_incoming = [NEG_INF; 13];
        for i in 0..13 {
            log_incoming[i] = log_f[prev_pos][i] + t[i][state];
        }
        let max = log_incoming.iter().cloned().fold(NEG_INF, f64::max);
        let mut shifted = [0.0f64; 13];
        for i in 0..13 {
            shifted[i] = log_incoming[i] - max;
        }
        let norm = log_sum_exp(&shifted);
        let mut p_incoming = [0.0f64; 13];
        for i in 0..13 {
            p_incoming[i] = (shifted[i] - norm).dexp();
        }
        let mut r = rng();
        let mut prev = 0usize;
        while prev < 13 && p_incoming[prev] < r {
            r -= p_incoming[prev];
            prev += 1;
        }
        log_prob += p_incoming[prev].dln();
        path.insert(0, prev as u8);
        state = prev;
        pos = prev_pos;
    }
    (path, log_prob)
}

/// `ts/tkf.ts TriadRestoreNullState`: stochastically re-insert ID null-state self-loops into a
/// reduced path, on the FULL (un-eliminated) transition `t`.  Binary `rng()<pK0?direct:viaID`,
/// STRICT `<`; `log_qsum = −log1mexp(−logQ)` (`logQ=t[ID][ID]`) computed once; outer p high→low,
/// inner while until the direct step is taken; prepend each chosen predecessor.
fn triad_restore_null_state<R: FnMut() -> f64>(
    t: &[[f64; 13]; 13], path: &[u8], rng: &mut R,
) -> (Vec<u8>, f64) {
    let log_q = t[TRIAD_ID][TRIAD_ID];
    let log_qsum = if log_q == NEG_INF { 0.0 } else { -log_1m_exp(-log_q) };
    let n = path.len();
    assert!(n >= 2, "triad_restore_null_state: path too short");
    let mut restored: Vec<u8> = vec![path[n - 1]];
    let mut log_prob = 0.0f64;
    for p in (1..n).rev() {
        let i = path[p - 1] as usize;
        let mut k = path[p] as usize;
        loop {
            let log_p_direct = t[i][k];
            let log_p_indirect = if t[i][TRIAD_ID] == NEG_INF || t[TRIAD_ID][k] == NEG_INF {
                NEG_INF
            } else {
                t[i][TRIAD_ID] + log_qsum + t[TRIAD_ID][k]
            };
            let log_norm = log_add_exp(log_p_direct, log_p_indirect);
            let log_pk0 = if log_p_direct == NEG_INF { NEG_INF } else { log_p_direct - log_norm };
            let log_pk1 = if log_p_indirect == NEG_INF { NEG_INF } else { log_p_indirect - log_norm };
            let pk0 = log_pk0.dexp();
            let idx = if rng() < pk0 { 0 } else { 1 };
            k = if idx == 0 { i } else { TRIAD_ID };
            log_prob += if idx == 0 { log_pk0 } else { log_pk1 };
            restored.insert(0, k as u8);
            if k == i {
                break;
            }
        }
    }
    (restored, log_prob)
}

/// Validation entry: the ELIMINATED 13×13 triad log-transition (flat row-major, `−∞` intact)
/// at `(ell_y, ell_z)` — vs TS `TriadElim(new TriadHMM(...)).tLog`.
pub fn engine_triad_elim(lambda: f64, mu: f64, r: f64, ell_y: f64, ell_z: f64) -> Vec<f64> {
    let t = tkf92_triad_log_transition(lambda, mu, r, ell_y, ell_z, 1.0);
    let e = triad_elim(t);
    let mut out = vec![0.0f64; 169];
    for i in 0..13 {
        for j in 0..13 {
            out[i * 13 + j] = e[i][j];
        }
    }
    out
}

/// Validation entry: `triad_forward` + `triad_traceback` over a mid-symbol `output` with a fresh
/// MT19937 — vs TS `new TriadForwardMatrix(TriadElim(...), output).traceback(rng)`.  Returns the
/// sampled reduced path + its logProb.
pub fn engine_triad_forward_traceback(
    lambda: f64, mu: f64, r: f64, ell_y: f64, ell_z: f64, output: &[u8], seed: u32,
) -> (Vec<u8>, f64) {
    let e = triad_elim(tkf92_triad_log_transition(lambda, mu, r, ell_y, ell_z, 1.0));
    let fwd = triad_forward(&e, output);
    let mut rng = MersenneTwister::new(seed);
    triad_traceback(&fwd, &e, output.len(), &mut || rng.random())
}

/// Validation entry: `triad_restore_null_state` over a reduced path with a fresh MT19937 (on the
/// FULL, un-eliminated transition) — vs TS `TriadRestoreNullState(new TriadHMM(...), reduced, rng)`.
pub fn engine_triad_restore(
    lambda: f64, mu: f64, r: f64, ell_y: f64, ell_z: f64, reduced: &[u8], seed: u32,
) -> (Vec<u8>, f64) {
    let t = tkf92_triad_log_transition(lambda, mu, r, ell_y, ell_z, 1.0);
    let mut rng = MersenneTwister::new(seed);
    triad_restore_null_state(&t, reduced, &mut || rng.random())
}

/// Port of `ts/mcmc.ts SampleMidpoint` (the stochastic core): insert a midpoint `m` on the `(l,n)`
/// branch — given `phi_ln` (the current `(l,n)` SMIDE path), the branch lengths, and the model,
/// sample the split `(phi_lm, phi_mn)` via the triad HMM so `phi_lm ∘ phi_mn` is σ-consistent with
/// `phi_ln`.  `t_mn = t_ln − t_lm` (Mode-1).  EXACT rng order: ALL `triad_traceback` draws first,
/// THEN all `triad_restore_null_state` draws.  Returns `(phi_lm, phi_mn, seqLen_m, logProb =
/// logReduced + logRestored)`.  (The History `SplitBranch` step is deferred to the rebuild.)
fn sample_midpoint_core<R: FnMut() -> f64>(
    lambda: f64, mu: f64, r_frag: f64, t_ln: f64, t_lm: f64, phi_ln: &[u8],
    // DATED (mode-2): the (m,n) sub-branch length is supplied DIRECTLY (`clockRate_mn·(t_m−t_n)`), NOT
    // derived as `t_ln − t_lm` (port of TS `SampleMidpoint`'s `t_mnOverride`).  Using it directly — rather
    // than reconstructing `(l_lm+l_mn)−l_lm` — is BIT-CRITICAL: the round-trip loses ~1 ULP, and a ULP
    // shift in `t_mn` can flip a triad-traceback decision ⇒ a different sampled path ⇒ rng desync.
    t_mn_override: Option<f64>,
    rng: &mut R,
) -> (Vec<u8>, Vec<u8>, usize, f64) {
    let t_mn = t_mn_override.unwrap_or(t_ln - t_lm);
    let t_full = tkf92_triad_log_transition(lambda, mu, r_frag, t_lm, t_mn, 1.0);
    let t_elim = triad_elim(t_full);
    let stripped = strip_path(phi_ln);
    let fwd = triad_forward(&t_elim, stripped);
    let (reduced, log_reduced) = triad_traceback(&fwd, &t_elim, stripped.len(), rng);
    let (restored, log_restored) = triad_restore_null_state(&t_full, &reduced, rng);
    let (phi_lm, phi_mn) = split_triad_path(&restored);
    let seq_len_m = phi_lm.iter().filter(|&&s| s == ST_M || s == ST_I).count();
    (phi_lm, phi_mn, seq_len_m, log_reduced + log_restored)
}

/// Validation entry: `sample_midpoint_core` with a fresh MT19937 — vs TS `SampleMidpoint`.
pub fn engine_sample_midpoint(
    lambda: f64, mu: f64, r_frag: f64, t_ln: f64, t_lm: f64, phi_ln: &[u8], seed: u32,
) -> (Vec<u8>, Vec<u8>, usize, f64) {
    let mut rng = MersenneTwister::new(seed);
    sample_midpoint_core(lambda, mu, r_frag, t_ln, t_lm, phi_ln, None, &mut || rng.random())
}

/// The mid-symbol a triad `state` emits (SMIDE code M=1/I=2/D=3), or None for SS/EE/ID.
fn triad_mid_symbol(state: u8) -> Option<u8> {
    match state {
        2 => Some(1),                  // MM → M
        1 | 3 | 5 | 6 => Some(2),      // sI/mI/IM/iI → I
        4 | 8 | 9 | 10 | 11 => Some(3), // MD/Ds/Dm/Di/Dd → D
        _ => None,                     // SS, ID, EE
    }
}

/// `ts/tkf.ts ComposeTriadPath`: two SMIDE paths `(phi_lm, phi_mn)` → the composed triad path
/// (via `triad_index`).  Consumes Z-inserts (path2 I) while Y stays put; Y-delete keeps Z; Y M/I
/// advances Z (must be M/D).  Bookends `(S,S)→SS` / `(E,E)→EE`.
fn compose_triad_path(path1: &[u8], path2: &[u8]) -> Vec<u8> {
    let n2 = path2.len();
    let mut result: Vec<u8> = Vec::new();
    result.push(triad_index(path1[0], path2[0]));
    let mut i = 0usize;
    let mut j = 0usize;
    while path1[i] != 4 {
        // 4 = E
        if path1[i] != 3 {
            // 3 = D
            while j + 1 < n2 && path2[j + 1] == 2 {
                // 2 = I
                j += 1;
                result.push(triad_index(path1[i], path2[j]));
            }
        }
        i += 1;
        if path1[i] == 3 {
            result.push(triad_index(path1[i], path2[j]));
        } else if path1[i] == 1 || path1[i] == 2 {
            j += 1;
            if path2[j] == 1 || path2[j] == 3 {
                result.push(triad_index(path1[i], path2[j]));
            } else {
                panic!("compose_triad_path: unaccepted token in path2");
            }
        }
    }
    result.push(triad_index(path1[i], path2[j + 1]));
    result
}

/// `ts/mcmc.ts logSampledMidpointPathProb`: the reverse density of `sample_midpoint` — the log
/// density that the midpoint split produces `(phi_lm, phi_mn)`.  Compose → σ (mid-symbols) →
/// `triad_forward` on the ELIMINATED matrix (`logForward = logF[len][EE]`); `logPath1 =
/// log_path_trans_prob_triad(FULL, phi_1)`; `result = safeLogSub(logPath1, logForward)`.
fn log_sampled_midpoint_path_prob(
    lambda: f64, mu: f64, r_frag: f64, t_lm: f64, t_mn: f64, phi_lm: &[u8], phi_mn: &[u8],
) -> f64 {
    let t_full = tkf92_triad_log_transition(lambda, mu, r_frag, t_lm, t_mn, 1.0);
    let t_elim = triad_elim(t_full);
    let phi_1 = compose_triad_path(phi_lm, phi_mn);
    let mut sigma: Vec<u8> = Vec::with_capacity(phi_1.len());
    for &s in &phi_1 {
        if let Some(sym) = triad_mid_symbol(s) {
            sigma.push(sym);
        }
    }
    let fwd = triad_forward(&t_elim, &sigma);
    let log_forward = fwd[sigma.len()][TRIAD_EE_S];
    let log_path_1 = log_path_trans_prob_triad(&t_full, &phi_1);
    safe_log_sub(log_path_1, log_forward)
}

/// Validation entry for `log_sampled_midpoint_path_prob` (deterministic).
pub fn engine_log_sampled_midpoint_path_prob(
    lambda: f64, mu: f64, r_frag: f64, t_lm: f64, t_mn: f64, phi_lm: &[u8], phi_mn: &[u8],
) -> f64 {
    log_sampled_midpoint_path_prob(lambda, mu, r_frag, t_lm, t_mn, phi_lm, phi_mn)
}

/// Port of `ts/mathutil.ts fisherYatesShuffle`: in-place Fisher-Yates over `arr` — `i` from
/// `len-1` down to 1, `j = floor(rng()*(i+1))`, swap `i`/`j`.  One rng draw per `i`.
fn fisher_yates_shuffle<T: Copy>(rng: &mut MersenneTwister, arr: &mut [T]) {
    let mut i = arr.len();
    while i > 1 {
        i -= 1;
        let j = (rng.random() * (i as f64 + 1.0)).floor() as usize;
        arr.swap(i, j);
    }
}

/// Port of `ts/mcmc.ts SampleSubtree`: grow a random connected subtree — pick a uniform branch
/// (canonical order), then expand each unvisited node's neighbours with prob `p` (canonical order),
/// then Fisher-Yates the peripheral node set for the root + ordered leaves.  Returns
/// `(subtree_branches, root, leaves)`.  rng: 1 (branch) + per growth-iter [1 pick + 1 expand] +
/// the shuffle draws.
fn sample_subtree(rng: &mut MersenneTwister, tree: &Tree, p: f64) -> (Vec<BranchKey>, Node, Vec<Node>) {
    let mut branches: Vec<BranchKey> = tree.iter().copied().collect();
    branches.sort_unstable();
    let rb = branches[((rng.random() * branches.len() as f64).floor() as usize).min(branches.len() - 1)];
    let (i0, j0) = parse_branch(rb);
    let mut sampled: FxHashSet<Node> = FxHashSet::default();
    let mut peripheral: FxHashSet<Node> = FxHashSet::default();
    let mut unvisited: FxHashSet<Node> = FxHashSet::default();
    for &n in &[i0, j0] {
        sampled.insert(n);
        peripheral.insert(n);
        unvisited.insert(n);
    }
    while !unvisited.is_empty() {
        let mut uv: Vec<Node> = unvisited.iter().copied().collect();
        uv.sort_unstable();
        let current = uv[((rng.random() * uv.len() as f64).floor() as usize).min(uv.len() - 1)];
        if rng.random() < p {
            let mut neighbors: Vec<Node> = Vec::new();
            for &bk in tree.iter() {
                let (u, v) = parse_branch(bk);
                if u == current && !sampled.contains(&v) {
                    neighbors.push(v);
                } else if v == current && !sampled.contains(&u) {
                    neighbors.push(u);
                }
            }
            neighbors.sort_unstable();
            for &nb in &neighbors {
                sampled.insert(nb);
                unvisited.insert(nb);
                peripheral.insert(nb);
            }
            if !neighbors.is_empty() {
                peripheral.remove(&current);
            }
        }
        unvisited.remove(&current);
    }
    let mut subtree: Vec<BranchKey> = Vec::new();
    for &bk in tree.iter() {
        let (u, v) = parse_branch(bk);
        if sampled.contains(&u) && sampled.contains(&v) {
            subtree.push(bk);
        }
    }
    let mut periph: Vec<Node> = peripheral.iter().copied().collect();
    periph.sort_unstable();
    fisher_yates_shuffle(rng, &mut periph);
    let root = periph[0];
    let leaves = periph[1..].to_vec();
    (subtree, root, leaves)
}

/// Port of `ts/mcmc.ts SplitAndAlign` (full envelope): insert a midpoint `m` on `(l,n)` via
/// `sample_midpoint_core`, then attach the pendant `x` to `m` via `align_nodes`.  Returns
/// `(phi_lm, phi_mn, phi_mx, h_mx, logProb, logMid, logAlign)`.  rng: SampleMidpoint draws first
/// (triad-then-restore), then AlignNodes (one SMIDE traceback).
#[allow(clippy::too_many_arguments)]
fn split_and_align<R: FnMut() -> f64>(
    rng: &mut R, l: Node, m: Node, n: Node, x: Node, h_ln: &History, h_x: &History, phi_ln: &[u8],
    l_lm: f64, l_mx: f64, q: &[f64], pi: &[f64], lambda: f64, mu: f64, r_frag: f64, mix: MixtureCfg,
    // The reattach usePeel fast path (ts/mcmc-runner.ts `peelsFor` → SplitAndAlign `edgePeel`/`uFwd`):
    // when true (single-class + K≥kStar), m's `seqm` is read from the edge peel of `(l,n)` on `h_ln`
    // (the contracted tree) at split `u = l_lm/ℓ_ln`, instead of the exact `log_history_root_pswm`.
    // false (align_node / align_subtree / small trees) ⇒ exact peel ⇒ byte-identical.
    use_edge_peel: bool,
    // DATED (mode-2) override: when `Some(l_mn)`, the (m,n) branch is the INDEPENDENTLY-drawn `l_mn`
    // (from the dated wrapper's ρ_mn), NOT the Mode-1 `t_ln − l_lm`.  Effected by setting the midpoint
    // total `t_ln = l_lm + l_mn` (⇒ `t_mn = t_ln − l_lm = l_mn`).  `None` ⇒ Mode-1 (byte-identical).
    // Dated always uses `use_edge_peel=false`, so the `l_lm/t_ln` edge-peel branch never reads this t_ln.
    l_mn_override: Option<f64>,
    table: &ObsTable,
    // §X1 band (port of MakePairGuide): relay endpoint `k` (None ⇒ the legacy `bl(l,m)<bl(m,n)?l:n` pick),
    // the guide MSA (BuildMSA of the realign history, for GetPair(k,x)), and band_width (Infinity ⇒ full
    // ⇒ byte-identical; the guide is only built/used when finite, so callers may pass an empty guide_msa).
    relay_k: Option<Node>,
    guide_msa: &[Vec<(Node, usize)>],
    band_width: f64,
    // §X2 minimal-pins (the F2.10 cross-topology-persistent anchor COLUMNS, pre-filtered to {i,j,k,e,x}).
    // Empty ⇒ byte-identical.  Resolved PER FRAME below into (m,x) cells via the relay proxy.
    pin_cols: &[Vec<(Node, usize)>],
    // §X3 local-envelope 2-anchor COLUMNS (the F2.10 --local-envelope draw).  `Some` ⇒ resolved PER FRAME
    // below into a `[x1,y1,x2,y2]` box via the SAME relay proxy as pins (port of ts/history.ts MakePairGuide
    // L1051-1064; the +1 is added HERE, unlike pins).  `None` ⇒ no box (§X2/§X1).
    box_cols: Option<&[Vec<(Node, usize)>; 2]>,
) -> (Vec<u8>, Vec<u8>, Vec<u8>, History, f64, f64, f64) {
    // Mode-1: `t_ln` = the ORIGINAL (l,n) length; `t_mn = t_ln − l_lm`.  DATED (mode-2): `t_mn = l_mn`
    // DIRECTLY (the independently clock-rated (m,n) half) — NOT `(l_lm+l_mn)−l_lm` (a ULP-lossy round-trip
    // that flips triad tracebacks → rng desync).  `t_ln` in the dated case is only the edge-peel fraction's
    // denominator, which is disabled for dated (`use_edge_peel=false`).
    let t_ln = match l_mn_override {
        Some(l_mn) => l_lm + l_mn,
        None => *h_ln.branch_length.get(&make_branch_key(l, n)).unwrap_or(&0.0),
    };
    let t_mn = l_mn_override.unwrap_or(t_ln - l_lm);
    let (phi_lm, phi_mn, seq_len_m, log_mid) = sample_midpoint_core(lambda, mu, r_frag, t_ln, l_lm, phi_ln, l_mn_override, rng);
    let a_lm = state_path_to_pair_align(&phi_lm); // l→m
    let a_mn = state_path_to_pair_align(&phi_mn); // m→n
    let h_m = split_branch(l, m, n, h_ln, l_lm, t_mn, seq_len_m, a_lm, a_mn);
    // usePeel fast path: m's seqm from the edge peel of (l,n) on the contracted `h_ln` at u=l_lm/ℓ_ln.
    // Degenerate frame (edge absent / t_ln=0) ⇒ None ⇒ align_nodes falls back to the exact peel.
    let seqm_fast = if use_edge_peel && mix.is_trivial() && t_ln > 0.0 {
        midpoint_seqm_edge_peel(h_ln, l, n, m, &h_m, l_lm / t_ln, q, pi, table)
    } else {
        None
    };
    // §X1/§X2 relay k = relay_k ?? (bl(l,m)<bl(m,n)?l:n) — shared by the band-centre guide AND the pin
    // resolution (MakePairGuide uses the SAME k for both, ts/history.ts:1025).
    let k_relay = relay_k.unwrap_or(if l_lm < t_mn { l } else { n });
    // §X1 band centre = (m→k pairwise in h_m) ∘ GetPair(guide_msa, k, x).  Built when banding OR when the
    // §X3 local-envelope box is present (its inner AlignmentBandedEnvelope + outer MPSP both need this guide,
    // even at band_width=Infinity ⇒ the default --local-envelope combo).
    let guide = if band_width.is_finite() || box_cols.is_some() {
        Some(compose_pairwise(&oriented_pairs(&h_m, make_branch_key(m, k_relay), m), &get_pair(guide_msa, k_relay, x)))
    } else {
        None
    };
    // §X2 per-frame pin resolution (fwd frame = h_m): each anchor column → (mPos,xPos) via the relay proxy
    // (port of ts/history.ts:1044-1049; RAW cells — make_minimal_realign_band adds the +1).  Drop a column
    // that fails to resolve in THIS frame.
    // §X2/§X3 share the frame MSA (fwd frame = h_m) for the relay-proxy resolution of pins AND the box.
    let frame_msa: Option<Vec<Vec<(Node, usize)>>> = if !pin_cols.is_empty() || box_cols.is_some() {
        let f_root = canonical_root(&h_m.tree);
        Some(build_msa(&h_m, f_root, &directed_topology(&h_m.tree, f_root), &postorder(&h_m.tree, f_root)))
    } else {
        None
    };
    let pins_resolved: Option<Vec<[usize; 2]>> = if pin_cols.is_empty() {
        None
    } else {
        let fm = frame_msa.as_ref().unwrap();
        let mut pins = Vec::new();
        for a in pin_cols {
            let (kp, xp) = (col_get(a, k_relay), col_get(a, x));
            let (kp, xp) = match (kp, xp) {
                (Some(kp), Some(xp)) => (kp, xp),
                _ => continue,
            };
            if let Some(mp) = aligned_pos(fm, k_relay, m, kp) {
                pins.push([mp, xp]);
            }
        }
        Some(pins)
    };
    // §X3 per-frame box resolution (fwd frame = h_m), port of ts/history.ts MakePairGuide L1062-1063: each
    // anchor column → `[AlignedPos(msa,k,m,a.get(k))+1, a.get(x)+1]`; the +1 bridges 0-based seqpos → the
    // 1-based DP MATCH cell (added HERE, unlike pins).  k,x ∈ nodesToRealign ⇒ both col_get resolve (the TS
    // `!`); a failing AlignedPos ⇒ None (fall through to §X2/§X1), matching GetPairwiseEnvelopeCoordinates.
    let box_coords: Option<[usize; 4]> = box_cols.and_then(|[a1, a2]| {
        let fm = frame_msa.as_ref().unwrap();
        let resolve = |a: &Vec<(Node, usize)>| -> Option<[usize; 2]> {
            let kp = col_get(a, k_relay)?;
            let xp = col_get(a, x)?;
            let mp = aligned_pos(fm, k_relay, m, kp)?;
            Some([mp + 1, xp + 1])
        };
        match (resolve(a1), resolve(a2)) {
            (Some(c1), Some(c2)) => Some([c1[0], c1[1], c2[0], c2[1]]),
            _ => None,
        }
    });
    let (phi_mx, log_align, _marg) = align_nodes(&h_m, m, h_x, x, l_mx, q, pi, lambda, mu, r_frag, mix, seqm_fast.as_deref(), table, guide.as_deref(), band_width, pins_resolved.as_deref(), box_coords, rng);
    let a_mx = state_path_to_pair_align(&phi_mx); // m→x
    let h_mx = add_branch(m, x, &h_m, h_x, l_mx, a_mx);
    (phi_lm, phi_mn, phi_mx, h_mx, log_mid + log_align, log_mid, log_align)
}

/// Port of `ts/mcmc.ts logSplitAndAlignProbDecomposed` (full envelope): the reverse density of
/// `split_and_align` — `logMid = log_sampled_midpoint_path_prob` (from `history_0`'s `(l,m)`/`(m,n)`
/// lengths) + `logAlign = log_align_nodes_prob` (DeleteBranch `(m,x)` from `history_0`).  Returns
/// `(total, logMid, logAlign)`.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn log_split_and_align_prob(
    l: Node, m: Node, n: Node, x: Node, history_0: &History, psi_lm: &[u8], psi_mn: &[u8],
    psi_mx: &[u8], q: &[f64], pi: &[f64], lambda: f64, mu: f64, r_frag: f64, mix: MixtureCfg,
    // The reattach usePeel fast path (reverse direction): when true, m's `seqm` for the reverse
    // density is read from the edge peel of the RE-SPLIT edge (l,n) on the contracted tree
    // (m merged out of `history_m`) at `u = t_lm/(t_lm+t_mn)` — matching TS
    // `logSplitAndAlignProbDecomposed(...,revPeel,uRev)`.  false ⇒ exact peel ⇒ byte-identical.
    use_edge_peel: bool,
    table: &ObsTable,
    // §X1 band: SAME MakePairGuide relay recipe as the forward, on this (reverse) frame — see split_and_align.
    relay_k: Option<Node>,
    guide_msa: &[Vec<(Node, usize)>],
    band_width: f64,
    // §X2 minimal-pins (SAME anchor COLUMN set as the forward; resolved per-frame on THIS reverse frame).
    pin_cols: &[Vec<(Node, usize)>],
    // §X3 local-envelope 2-anchor COLUMNS (SAME draw as the forward; resolved per-frame on THIS reverse
    // frame = history_0 — a DIFFERENT box than the forward frame, the per-frame-symmetry DB firewall).
    box_cols: Option<&[Vec<(Node, usize)>; 2]>,
) -> (f64, f64, f64) {
    let t_lm = *history_0.branch_length.get(&make_branch_key(l, m)).unwrap_or(&0.0);
    let t_mn = *history_0.branch_length.get(&make_branch_key(m, n)).unwrap_or(&0.0);
    let log_mid = log_sampled_midpoint_path_prob(lambda, mu, r_frag, t_lm, t_mn, psi_lm, psi_mn);
    let (hm, hx, l_mx) = delete_branch(history_0, m, x);
    // §X1/§X2 reverse relay k (shared by the band-centre guide + the pin resolution).
    let k_relay = relay_k.unwrap_or(if t_lm < t_mn { l } else { n });
    // §X1 reverse band center = (m→k pairwise in history_0) ∘ GetPair(guide_msa, k, x).  Banding OR §X3 box.
    let guide = if band_width.is_finite() || box_cols.is_some() {
        Some(compose_pairwise(&oriented_pairs(history_0, make_branch_key(m, k_relay), m), &get_pair(guide_msa, k_relay, x)))
    } else {
        None
    };
    // §X2 reverse per-frame pin resolution (frame = history_0, where m is present — port of ts/history.ts:
    // 1044-1049 on the reverse frame).  SAME column set as the forward, resolved to DIFFERENT (m,x) cells.
    // §X2/§X3 share the frame MSA (reverse frame = history_0) for the relay-proxy resolution.
    let frame_msa: Option<Vec<Vec<(Node, usize)>>> = if !pin_cols.is_empty() || box_cols.is_some() {
        let f_root = canonical_root(&history_0.tree);
        Some(build_msa(history_0, f_root, &directed_topology(&history_0.tree, f_root), &postorder(&history_0.tree, f_root)))
    } else {
        None
    };
    let pins_resolved: Option<Vec<[usize; 2]>> = if pin_cols.is_empty() {
        None
    } else {
        let fm = frame_msa.as_ref().unwrap();
        let mut pins = Vec::new();
        for a in pin_cols {
            let (kp, xp) = (col_get(a, k_relay), col_get(a, x));
            let (kp, xp) = match (kp, xp) {
                (Some(kp), Some(xp)) => (kp, xp),
                _ => continue,
            };
            if let Some(mp) = aligned_pos(fm, k_relay, m, kp) {
                pins.push([mp, xp]);
            }
        }
        Some(pins)
    };
    // §X3 reverse per-frame box resolution (frame = history_0 — SAME column set, DIFFERENT (m,x) cells).
    let box_coords: Option<[usize; 4]> = box_cols.and_then(|[a1, a2]| {
        let fm = frame_msa.as_ref().unwrap();
        let resolve = |a: &Vec<(Node, usize)>| -> Option<[usize; 2]> {
            let kp = col_get(a, k_relay)?;
            let xp = col_get(a, x)?;
            let mp = aligned_pos(fm, k_relay, m, kp)?;
            Some([mp + 1, xp + 1])
        };
        match (resolve(a1), resolve(a2)) {
            (Some(c1), Some(c2)) => Some([c1[0], c1[1], c2[0], c2[1]]),
            _ => None,
        }
    });
    // usePeel: m's seqm from the edge peel of (l,n) on the contracted tree (m merged out of `hm`), at
    // u = t_lm/(t_lm+t_mn).  Applied to `hm` (the pendant-deleted history) exactly as TS applies
    // midpointColumnPSWMForSplitFromPeel to `history_m` (DeleteBranch(m,x,history)).
    let seqm_fast = if use_edge_peel && mix.is_trivial() {
        let t_ln = t_lm + t_mn;
        if t_ln > 0.0 {
            let contracted = merge_branches(l, m, n, &hm); // merge m out ⇒ edge (l,n), length t_lm+t_mn
            midpoint_seqm_edge_peel(&contracted, l, n, m, &hm, t_lm / t_ln, q, pi, table)
        } else {
            None
        }
    } else {
        None
    };
    let log_align = log_align_nodes_prob(&hm, m, &hx, x, l_mx, psi_mx, q, pi, lambda, mu, r_frag, mix, seqm_fast.as_deref(), table, guide.as_deref(), band_width, pins_resolved.as_deref(), box_coords);
    (log_mid + log_align, log_mid, log_align)
}

/// Validation entry: `sample_subtree` with a fresh MT19937 — vs TS `SampleSubtree`.  Returns
/// `(subtree branch (lo,hi) pairs, root, leaves)`.
pub fn engine_sample_subtree(d: &HistoryData, p: f64, seed: u32) -> (Vec<(Node, Node)>, Node, Vec<Node>) {
    let h = History::from_data(d);
    let mut rng = MersenneTwister::new(seed);
    let (subtree, root, leaves) = sample_subtree(&mut rng, &h.tree, p);
    let mut pairs: Vec<(Node, Node)> = subtree.iter().map(|&bk| parse_branch(bk)).collect();
    pairs.sort_unstable();
    (pairs, root, leaves)
}

/// The proposal-length caps the runner applies to every move (ts/mcmc-runner.ts): the
/// `maxProposedNodeLen` FORWARD guard (`proposal_seq_cap = min(ratio·maxLeafLen, maxSeqLength)`;
/// rejects an over-length realign proposal before the O(L²) DP) and the POST-ACCEPT
/// `respectsLengthCap` (internal-node seqLen ≤ `length_cap = ratio·maxLeafLen`, all seqLen ≤
/// `abs_seq_cap = maxSeqLength`, all branch lengths ≤ `branch_length_cap = maxBranchLength`).
/// Derived ONCE from the INITIAL history's max leaf length (a chain constant), exactly as the
/// runner does.  `UNCAPPED` (all `Inf`) is the inert config for direct callers/tests.
#[derive(Clone, Copy)]
struct CapCfg {
    proposal_seq_cap: f64,
    length_cap: f64,
    abs_seq_cap: f64,
    branch_length_cap: f64,
}

impl CapCfg {
    const UNCAPPED: CapCfg = CapCfg {
        proposal_seq_cap: f64::INFINITY,
        length_cap: f64::INFINITY,
        abs_seq_cap: f64::INFINITY,
        branch_length_cap: f64::INFINITY,
    };
    /// Port of the runner's cap derivation (ts/mcmc-runner.ts): `lengthCap = ratio·maxLeafLen`
    /// over the INITIAL history's degree-1 (leaf) nodes; `proposalSeqCap = min(lengthCap, absSeqCap)`.
    fn from_initial(h: &History, ratio: f64, abs_seq_cap: f64, branch_length_cap: f64) -> CapCfg {
        // Config-validation reject paths (runner throws at setup — ts/mcmc-runner.ts:4241/4253/4258).
        // Setup-time (not hot-path); a bad cap config is a user error ⇒ fail loudly like TS.
        assert!(ratio >= 1.0, "maxInternalSeqLenRatio must be >= 1; got {ratio}");
        assert!(
            !abs_seq_cap.is_finite() || abs_seq_cap >= 1.0,
            "maxSeqLength must be >= 1; got {abs_seq_cap}"
        );
        assert!(branch_length_cap > 0.0, "maxBranchLength must be > 0; got {branch_length_cap}");
        let mut max_leaf = 0usize;
        for (&n, &len) in &h.seq_len {
            if degree(n, &h.tree) == 1 && len > max_leaf {
                max_leaf = len;
            }
        }
        let length_cap = ratio * max_leaf as f64;
        CapCfg {
            proposal_seq_cap: length_cap.min(abs_seq_cap),
            length_cap,
            abs_seq_cap,
            branch_length_cap,
        }
    }
}

/// Port of `ts/mcmc.ts maxProposedNodeLen`: max over the SAMPLED branch paths of the ancestor /
/// descendant lengths (M→both, D→ancestor, I→descendant).  Feeds the forward over-length guard.
fn max_proposed_node_len<'a>(paths: impl Iterator<Item = &'a [u8]>) -> usize {
    let mut max_len = 0usize;
    for path in paths {
        let (mut anc, mut desc) = (0usize, 0usize);
        for &s in path {
            match s {
                ST_M => {
                    anc += 1;
                    desc += 1;
                }
                ST_D => anc += 1,
                ST_I => desc += 1,
                _ => {}
            }
        }
        max_len = max_len.max(anc).max(desc);
    }
    max_len
}

/// Port of the runner's `respectsLengthCap`: `false` if any node's seqLen exceeds `abs_seq_cap`,
/// any branch length exceeds `branch_length_cap`, or any INTERNAL (degree≠1) node's seqLen
/// exceeds `length_cap`.  Applied post-accept to `h_prime` (a violating accept is flipped to
/// reject, the accept-draw already consumed — the runner keeps `outcome.logHR`).
fn respects_length_cap(h: &History, caps: &CapCfg) -> bool {
    if caps.abs_seq_cap.is_finite() {
        for &l in h.seq_len.values() {
            if l as f64 > caps.abs_seq_cap {
                return false;
            }
        }
    }
    if caps.branch_length_cap.is_finite() {
        for &t in h.branch_length.values() {
            if t > caps.branch_length_cap {
                return false;
            }
        }
    }
    if !caps.length_cap.is_finite() {
        return true;
    }
    for (&n, &len) in &h.seq_len {
        if len as f64 > caps.length_cap && degree(n, &h.tree) != 1 {
            return false;
        }
    }
    true
}

/// The alignBranch move (single-branch Holmes-Bruno realign) — port of the runner's
/// `tryAlignBranchProposal` → `AlignSubtree` (region `{u,v}`, root `u`, one DEG rewind iter),
/// the smallest end-to-end realign move.  `child` is the ALREADY-FORKED move rng (the caller
/// consumed the fork seed from the chain rng).  rng flow on `child`: branch pick (1) →
/// SamplePaths gap draws → AlignNodes SMIDE traceback draws → accept (1).  The augmented-MH
/// logHR (AlignSubtree single-DEG case): `(log_h2 − log_h1)` [reverse − forward AlignNodes] +
/// `log_rev − log_fwd` [reverse − forward SamplePaths] + `Δ full-target` (the bl/indel priors
/// cancel — branch lengths + indel params are unchanged).  Mutates `history`/`cur_ll` on accept.
#[allow(clippy::too_many_arguments)]
fn align_branch_move(
    history: &mut History, cur_ll: &mut f64, child: &mut MersenneTwister,
    // `q`/`pi` = the resident generator (current ω/GTR) — scores the TARGET likelihood (`new_ll`),
    // which TS's align move gets from the factor-override (current params).  `scorer_q`/`scorer_pi` =
    // the INPUT `params.sub` (base ω=0.4 / initial GTR) — scores the align PROPOSAL density
    // (`align_nodes` fwd + `log_align_nodes_prob` rev), matching TS `AlignSubtree(..., params)` which
    // reads `params.sub` (NOT the override) for the proposal.  They coincide for non-sampled / +Γ chains
    // (`scorer_q == q` ⇒ byte-identical); they DIVERGE for a sampled substitution model (GY94 ω, GTR):
    // the ω-shift is a COMMON factor of the fwd + rev densities that cancels in `log_h2 − log_h1` to ~0,
    // so it never flips a decision, but scoring the proposal at the current ω instead of the base left a
    // ~1e-14 imperfect-cancellation residual in the logHR (GY94 codon fast-path parity).
    q: &[f64], pi: &[f64], scorer_q: &[f64], scorer_pi: &[f64], lambda: f64, mu: f64, r_frag: f64,
    // An align move changes ONLY one branch's pairwise alignment — no branch length, no indel rate,
    // no substitution param — so every prior term is unchanged ⇒ `newPrior − curPrior = 0` exactly;
    // the prior args are inert (kept for a uniform move-fn signature).  cur_ll is the LIKELIHOOD.
    _bl_prior_rate: Option<f64>, _indel_h: Option<f64>, sub: SubModel, caps: CapCfg, table: &ObsTable,
    indel_factor: &IndelFactor,
    band_width: f64, // §X1 (Infinity ⇒ full ⇒ byte-identical)
) -> (u8, f64, bool) {
    const MT_ALIGN_BRANCH: u8 = 5;
    let branches = canonical_sorted_branches(history);
    if branches.is_empty() {
        return (MT_ALIGN_BRANCH, f64::NEG_INFINITY, false); // empty tree ⇒ no-op (no child draws)
    }
    // Branch pick — 1 child draw, canonical-sorted (rng-stream-stable); u=lo (root/ancestor), v=hi.
    let idx = ((child.random() * branches.len() as f64).floor() as usize).min(branches.len() - 1);
    let (u, v) = parse_branch(branches[idx]);
    let bk = branches[idx];
    // Forward SamplePaths on {(u,v)} rooted at u.
    let (fwd_paths, log_fwd) = sample_paths(&mut || child.random(), &[bk], u, history, lambda, mu, r_frag);
    let psi_uv = fwd_paths[0].1.clone();
    // Forward over-length guard (AlignSubtree, ts/mcmc.ts:2293): reject BEFORE the rewind.
    // RNG-INVARIANT (also holds for align_node/align_subtree/prune_graft guards): early-return here
    // skips the move's remaining CHILD-rng draws that TS would consume post-guard, but (1) `child` is
    // a per-move FORK that is DISCARDED after the move (the chain rng advanced only by selectMove+fork),
    // and (2) guard-fire forces logHR=−∞ ⇒ a GUARANTEED reject ⇒ state unchanged.  So the observable
    // outcome (accepted, h_prime, cur_ll, chain-rng position) is identical to TS's caught reject.  If
    // this move is ever un-forked (drawn from the chain rng directly), this early-return WOULD desync.
    if caps.proposal_seq_cap.is_finite()
        && max_proposed_node_len(fwd_paths.iter().map(|(_, p)| p.as_slice())) as f64 > caps.proposal_seq_cap
    {
        return (MT_ALIGN_BRANCH, f64::NEG_INFINITY, false);
    }
    // Split at the (u,v) edge → u-side profile source (hm) + v-side (hx).
    // §X1 DEG band center: fwd = the pre-delete (u,v) pairwise (u→v); rev = the just-sampled fwd path.
    let guide_fwd = if band_width.is_finite() { Some(oriented_pairs(history, bk, u)) } else { None };
    let (hm, hx, ell) = delete_branch(history, u, v);
    // Forward AlignNodes: sample the new m–x path phi_mx (SMIDE traceback draws).  Proposal density
    // uses the BASE generator (scorer_q) = TS's params.sub (see the fn-doc note).
    let (phi_mx, log_h1, _marg) = align_nodes(&hm, u, &hx, v, ell, scorer_q, scorer_pi, lambda, mu, r_frag, sub.mix, None, table, guide_fwd.as_deref(), band_width, None, None, &mut || child.random());
    // Reverse AlignNodes density of the OLD sampled path psi_uv (no draws).
    let guide_rev = if band_width.is_finite() { Some(state_path_to_pair_align(&phi_mx)) } else { None };
    let log_h2 = log_align_nodes_prob(&hm, u, &hx, v, ell, &psi_uv, scorer_q, scorer_pi, lambda, mu, r_frag, sub.mix, None, table, guide_rev.as_deref(), band_width, None, None);
    // Install: clone + replace the (u,v) pairwise with phi_mx (anc=u=lo → desc=v=hi = canonical).
    let mut h_prime = history.clone();
    h_prime.pairwise.insert(bk, state_path_to_pair_align(&phi_mx));
    // Reverse SamplePaths density of phi_mx on the rebuilt history (no draws).
    let log_rev = log_sampled_paths_prob(&[bk], u, &h_prime, &[(bk, phi_mx)], lambda, mu, r_frag);
    let new_ll = engine_likelihood(&h_prime, &SubFactor::Folded { q, pi, mix: sub.mix }, indel_factor, table);
    // logHR ASSOCIATION matched to TS `ts/mcmc.ts` AlignSubtree (line ~2349): TS does
    // `logHR = logProposalRatio;  logHR += logRev − logFwd + logTargetPrime − logTargetHistory;`
    // i.e. `(log_h2 − log_h1) + (((log_rev − log_fwd) + new_ll) − cur_ll)`.  All summands are already
    // bit-identical to TS (align_nodes / SamplePaths / likelihood); matching the GROUPING removes the
    // last-ULP summation-association floor (Phase-1: no discrepancy too small).
    let mut log_hr = (log_h2 - log_h1) + (((log_rev - log_fwd) + new_ll) - *cur_ll);
    // Forward-density underflow guard (AlignSubtree): reject a degenerate forward proposal.
    if !log_h1.is_finite() || !log_fwd.is_finite() {
        log_hr = f64::NEG_INFINITY;
    }
    let accept_draw = child.random().dln();
    // Post-accept length-cap flip (runner's respectsLengthCap on h_prime); draw consumed regardless.
    let accepted = accept_draw < log_hr && respects_length_cap(&h_prime, &caps);
    if accepted {
        *history = h_prime;
        *cur_ll = new_ll;
    }
    (MT_ALIGN_BRANCH, log_hr, accepted)
}

/// The MixDom alignBranch move (slice 2b): alignBranch under the `withIndelOrdering` seam, co-sampling the
/// within-gap ordering ψ.  MixDom OWNS both likelihood factors, so the TARGET is the ordered forward
/// `mixdom_forward_logz_ordered(H, ψ)` (carried in `cur_ll`) — NOT base TKF92.  The realign PROPOSAL stays
/// DECOUPLED (AlignNodes / SamplePaths over the BASE generator `q`/`pi` + base λ/μ/r), and the base
/// `logSub+logIndel` of that decoupled realign TELESCOPES against the `withIndelOrdering` `−baseOwnedLL`
/// (the #237 subtraction), so the accept is exactly
///   `(log_h2−log_h1) + (log_rev−log_fwd) + psiHR + (mixdom(H',ψ') − mixdom(H,ψ))`
/// (derivation: `doc/findings/rust-port-mixdom-plan-2026-10-01.md` slice-2b).  RNG order matches TS
/// `buildAlignProposal`: align-proposal draws (branch pick, SamplePaths fwd, AlignNodes traceback) →
/// `reconcileOrdering` fresh draws → accept draw.  `md.psi` is read (old ψ) + updated (ψ') on accept.
#[allow(clippy::too_many_arguments)]
fn align_branch_move_mixdom(
    history: &mut History, cur_ll: &mut f64, child: &mut MersenneTwister,
    md: &mut MixDomResident, q: &[f64], pi: &[f64], mix: MixtureCfg, lambda: f64, mu: f64, r_frag: f64,
    caps: CapCfg, table: &ObsTable,
    band_width: f64, // §X1 (Infinity ⇒ full ⇒ byte-identical)
) -> (u8, f64, bool) {
    const MT_ALIGN_BRANCH: u8 = 5;
    let branches = canonical_sorted_branches(history);
    if branches.is_empty() {
        return (MT_ALIGN_BRANCH, f64::NEG_INFINITY, false);
    }
    let idx = ((child.random() * branches.len() as f64).floor() as usize).min(branches.len() - 1);
    let (u, v) = parse_branch(branches[idx]);
    let bk = branches[idx];
    // Forward SamplePaths on {(u,v)} rooted at u — the align PROPOSAL's own path draw (base generator).
    let (fwd_paths, log_fwd) = sample_paths(&mut || child.random(), &[bk], u, history, lambda, mu, r_frag);
    let psi_uv = fwd_paths[0].1.clone();
    if caps.proposal_seq_cap.is_finite()
        && max_proposed_node_len(fwd_paths.iter().map(|(_, p)| p.as_slice())) as f64 > caps.proposal_seq_cap
    {
        return (MT_ALIGN_BRANCH, f64::NEG_INFINITY, false);
    }
    let guide_fwd = if band_width.is_finite() { Some(oriented_pairs(history, bk, u)) } else { None };
    let (hm, hx, ell) = delete_branch(history, u, v);
    // AlignNodes fwd/rev — the DECOUPLED base generator (q/pi, trivial mix); scores the realign proposal.
    let (phi_mx, log_h1, _marg) = align_nodes(&hm, u, &hx, v, ell, q, pi, lambda, mu, r_frag, mix, None, table, guide_fwd.as_deref(), band_width, None, None, &mut || child.random());
    let guide_rev = if band_width.is_finite() { Some(state_path_to_pair_align(&phi_mx)) } else { None };
    let log_h2 = log_align_nodes_prob(&hm, u, &hx, v, ell, &psi_uv, q, pi, lambda, mu, r_frag, mix, None, table, guide_rev.as_deref(), band_width, None, None);
    let new_pairs = state_path_to_pair_align(&phi_mx);
    let mut h_prime = history.clone();
    h_prime.pairwise.insert(bk, new_pairs.clone());
    let log_rev = log_sampled_paths_prob(&[bk], u, &h_prime, &[(bk, phi_mx)], lambda, mu, r_frag);
    // ── reconcile ψ (the withIndelOrdering `onHistoryProposed`): only (u,v) changed its alignment, so it
    //    is the SINGLE non-carried branch (seqLens unchanged by a realign).  `carried` iff the realigned
    //    (u,v) pairs are IDENTICAL to the old (phi_mx reproduced the old alignment) — then copy ψ, no rng
    //    (matching TS `reconcileOrdering`'s carry/resample).  Order: fresh FORWARD sample (consumes rng)
    //    THEN the rng-free REVERSE density, as in TS reconcileOrdering.
    let (lo, hi) = (u.min(v), u.max(v)); // = parse_branch(bk)
    let carried = history.pairwise.get(&bk).map_or(false, |old| old == &new_pairs);
    let (new_psi_uv, psi_hr) = if carried {
        (md.psi.get(&bk).cloned().unwrap_or_default(), 0.0)
    } else {
        let new_root = canonical_root(&h_prime.tree);
        let (drawn_uv, log_q_new) = sample_paths(&mut || child.random(), &[bk], new_root, &h_prime, lambda, mu, r_frag);
        let new_dir = directed_topology(&h_prime.tree, new_root);
        let new_canon = orient_psi_path(&drawn_uv[0].1, lo, anc(lo, hi, &new_dir));
        // Reverse density of the OLD ψ(u,v) on `history` (rng-free), oriented anc→desc per the old root.
        let old_root = canonical_root(&history.tree);
        let old_dir = directed_topology(&history.tree, old_root);
        let old_anc_desc = orient_psi_path(md.psi.get(&bk).map(|v| v.as_slice()).unwrap_or(&[]), lo, anc(lo, hi, &old_dir));
        let log_q_old = log_sampled_paths_prob(&[bk], old_root, history, &[(bk, old_anc_desc)], lambda, mu, r_frag);
        (new_canon, log_q_old - log_q_new)
    };
    let mut new_psi = md.psi.clone();
    new_psi.insert(bk, new_psi_uv);
    // Target: the ordered forward at (h_prime, ψ').  Telescoped logHR (the base logSub+logIndel of the
    // decoupled realign cancels the owned-base subtraction ⇒ never computed here).
    let mixdom_new = mixdom_forward_logz_ordered(&h_prime, &md.params, &new_psi, &md.leaf_names, table);
    let mut log_hr = (log_h2 - log_h1) + (log_rev - log_fwd) + psi_hr + (mixdom_new - *cur_ll);
    if !log_h1.is_finite() || !log_fwd.is_finite() {
        log_hr = f64::NEG_INFINITY;
    }
    let accept_draw = child.random().dln();
    let accepted = accept_draw < log_hr && respects_length_cap(&h_prime, &caps);
    if accepted {
        *history = h_prime;
        *cur_ll = mixdom_new;
        md.psi = new_psi;
    }
    (MT_ALIGN_BRANCH, log_hr, accepted)
}

/// The alignNode move (Redelings-Suchard 3-star realign) — port of the runner's
/// `tryAlignNodeProposal` → `AlignSubtree` on region `{m,a,b,c}` (root `a`, ordered leaves
/// `[b,c]`).  The peel is exactly one STD + one DEG iter, so it is specialised here (vs the
/// general AlignSubtree recursion).  `child` is the ALREADY-FORKED move rng.  Child rng flow:
/// node pick (1) → SamplePaths (3 branches, gap draws) → DEG rewind (AlignNodes SMIDE traceback)
/// → STD rewind (SplitAndAlign = SampleMidpoint triad+restore THEN AlignNodes) → accept (1).
/// logHR = Σ(log_h2−log_h1) [rewind] + log_rev − log_fwd [SamplePaths] + Δ full-target.
#[allow(clippy::too_many_arguments)]
fn align_node_move(
    history: &mut History, cur_ll: &mut f64, child: &mut MersenneTwister,
    // `q`/`pi` score the TARGET (`new_ll`, current params); `scorer_q`/`scorer_pi` (base `params.sub`)
    // score the align PROPOSAL density — see the note on `align_branch_move`.  Equal (byte-identical) for
    // non-sampled / +Γ chains; distinct for a sampled substitution model (GY94 ω / GTR).
    q: &[f64], pi: &[f64], scorer_q: &[f64], scorer_pi: &[f64], lambda: f64, mu: f64, r_frag: f64,
    // Realign preserves the tree topology + all branch lengths + all params ⇒ every prior term is
    // unchanged ⇒ `newPrior − curPrior = 0` exactly; the prior args are inert.  cur_ll = LIKELIHOOD.
    _bl_prior_rate: Option<f64>, _indel_h: Option<f64>, sub: SubModel, caps: CapCfg, table: &ObsTable,
    indel_factor: &IndelFactor,
    band_width: f64, // §X1 (Infinity ⇒ full ⇒ byte-identical)
) -> (u8, f64, bool) {
    const MT_ALIGN_NODE: u8 = 6;
    // §X1 guide-MSA builder (canonical root): BuildMSA(h) for the STD split_and_align relay's GetPair.
    let bmsa = |h: &History| -> Vec<Vec<(Node, usize)>> {
        let r = canonical_root(&h.tree);
        let d = directed_topology(&h.tree, r);
        let p = postorder(&h.tree, r);
        build_msa(h, r, &d, &p)
    };
    // 1. Pick a degree-3 node m (canonical ascending), 1 child draw.
    let mut internal: Vec<Node> =
        get_tree_nodes(&history.tree).into_iter().filter(|&n| degree(n, &history.tree) == 3).collect();
    if internal.is_empty() {
        return (MT_ALIGN_NODE, f64::NEG_INFINITY, false);
    }
    internal.sort_unstable();
    let m = internal[((child.random() * internal.len() as f64).floor() as usize).min(internal.len() - 1)];
    // Neighbours a<b<c.
    let mut nb: Vec<Node> = Vec::new();
    for &bk in history.tree.iter() {
        let (u, v) = parse_branch(bk);
        if u == m {
            nb.push(v);
        } else if v == m {
            nb.push(u);
        }
    }
    if nb.len() != 3 {
        return (MT_ALIGN_NODE, f64::NEG_INFINITY, false);
    }
    nb.sort_unstable();
    let (a, bn, cn) = (nb[0], nb[1], nb[2]);
    // Original sub-branch lengths (captured before any surgery).
    let l_am = *history.branch_length.get(&make_branch_key(a, m)).unwrap_or(&0.0);
    let l_mc = *history.branch_length.get(&make_branch_key(cn, m)).unwrap_or(&0.0);
    // 2. SamplePaths on the 3 region branches (canonical order), root a.
    let mut subtree = vec![make_branch_key(a, m), make_branch_key(bn, m), make_branch_key(cn, m)];
    subtree.sort_unstable();
    let (sampled, log_fwd) = sample_paths(&mut || child.random(), &subtree, a, history, lambda, mu, r_frag);
    // Forward over-length guard (AlignSubtree, ts/mcmc.ts:2293): reject BEFORE the rewind.
    if caps.proposal_seq_cap.is_finite()
        && max_proposed_node_len(sampled.iter().map(|(_, p)| p.as_slice())) as f64 > caps.proposal_seq_cap
    {
        return (MT_ALIGN_NODE, f64::NEG_INFINITY, false);
    }
    let psi: FxHashMap<BranchKey, Vec<u8>> = sampled.into_iter().collect();
    let psi_am = psi.get(&make_branch_key(a, m)).cloned().unwrap_or_default(); // a→m
    let psi_mb = psi.get(&make_branch_key(bn, m)).cloned().unwrap_or_default(); // m→b
    let psi_mc = psi.get(&make_branch_key(cn, m)).cloned().unwrap_or_default(); // m→c
    // 3. Record (peel): STD(l=a,m,n=b,x=c) then DEG(a,x=b).  phi_ab = compose(psi_am, psi_mb).
    let phi_ab = compose_smide_state_paths(&psi_am, &psi_mb);
    let (h_after_del_mc, hx_c, _l_mc2) = delete_branch(history, m, cn); // remove (m,c)
    let history_ln = merge_branches(a, m, bn, &h_after_del_mc); // (a,m)+(m,b) → (a,b)
    let (history_flat, hx_b, l_ab) = delete_branch(&history_ln, a, bn); // a-side + b-side
    // 4a. Rewind DEG (x=b, m'=a): AlignNodes(a, b) on the flat history.
    // §X1 DEG band center: fwd = the OLD (a,b) composed path; rev = the just-sampled fwd path.
    let g_deg_fwd = if band_width.is_finite() { Some(state_path_to_pair_align(&phi_ab)) } else { None };
    let (phi_ab_new, log_h1_deg, _) = align_nodes(&history_flat, a, &hx_b, bn, l_ab, scorer_q, scorer_pi, lambda, mu, r_frag, sub.mix, None, table, g_deg_fwd.as_deref(), band_width, None, None, &mut || child.random());
    let g_deg_rev = if band_width.is_finite() { Some(state_path_to_pair_align(&phi_ab_new)) } else { None };
    let log_h2_deg = log_align_nodes_prob(&history_flat, a, &hx_b, bn, l_ab, &phi_ab, scorer_q, scorer_pi, lambda, mu, r_frag, sub.mix, None, table, g_deg_rev.as_deref(), band_width, None, None);
    let history_prime1 = add_branch(a, bn, &history_flat, &hx_b, l_ab, state_path_to_pair_align(&phi_ab_new));
    // 4b. Rewind STD (x=c, l=a,m,n=b): SplitAndAlign inserts m on (a,b), attaches c.  Proposal density
    // over the BASE generator (scorer_q); target (new_ll) over the current q.
    // §X1 STD band: relay_k None (rewindIterStd's legacy bl pick); fwd guide_msa = BuildMSA(original
    // history), rev guide_msa = BuildMSA(h_mx) [the fwd-realigned history] — TS's per-direction guideMSA.
    let g_std_fwd = if band_width.is_finite() { bmsa(history) } else { Vec::new() };
    let (_phi_am_new, _phi_mb_new, _phi_mc_new, h_mx, log_h1_std, _, _) =
        split_and_align(&mut || child.random(), a, m, bn, cn, &history_prime1, &hx_c, &phi_ab_new, l_am, l_mc, scorer_q, scorer_pi, lambda, mu, r_frag, sub.mix, false, None, table, None, &g_std_fwd, band_width, &[], None);
    let g_std_rev = if band_width.is_finite() { bmsa(&h_mx) } else { Vec::new() };
    let (log_h2_std, _, _) = log_split_and_align_prob(a, m, bn, cn, history, &psi_am, &psi_mb, &psi_mc, scorer_q, scorer_pi, lambda, mu, r_frag, sub.mix, false, table, None, &g_std_rev, band_width, &[], None);
    // 5. Reverse SamplePaths density on the rebuilt history, using the post-rebuild paths.
    let post_rebuild: Vec<(BranchKey, Vec<u8>)> = vec![
        (make_branch_key(a, m), _phi_am_new),
        (make_branch_key(bn, m), _phi_mb_new),
        (make_branch_key(cn, m), _phi_mc_new),
    ];
    let log_rev = log_sampled_paths_prob(&subtree, a, &h_mx, &post_rebuild, lambda, mu, r_frag);
    let new_ll = engine_likelihood(&h_mx, &SubFactor::Folded { q, pi, mix: sub.mix }, indel_factor, table);
    let log_proposal_ratio = (log_h2_deg - log_h1_deg) + (log_h2_std - log_h1_std);
    // logHR ASSOCIATION matched to TS AlignSubtree (see align_branch_move): TS assembles
    // `logProposalRatio + (((logRev − logFwd) + logTargetPrime) − logTargetHistory)`.
    let mut log_hr = log_proposal_ratio + (((log_rev - log_fwd) + new_ll) - *cur_ll);
    // Forward-underflow guard (AlignSubtree): reject if any forward density is non-finite.
    if !log_h1_deg.is_finite() || !log_h1_std.is_finite() || !log_fwd.is_finite() {
        log_hr = f64::NEG_INFINITY;
    }
    let accept_draw = child.random().dln();
    // Post-accept length-cap flip (runner's respectsLengthCap on h_prime); draw consumed regardless.
    let accepted = accept_draw < log_hr && respects_length_cap(&h_mx, &caps);
    if accepted {
        *history = h_mx;
        *cur_ll = new_ll;
    }
    (MT_ALIGN_NODE, log_hr, accepted)
}

/// BOT sentinel for a DEG split entry's `l`/`n` (ts BOT).
const AS_BOT: Node = u32::MAX;

/// One recorded peel split (ts `AlignSubtreeSplitEntry`): STD carries `(l,m,n,x)`, DEG carries
/// `(l=BOT, m, n=BOT, x)`.  `history_0` = the history AT the split; `history_x` = the peeled x-side.
struct AsSplit {
    l: Node,
    m: Node,
    n: Node,
    x: Node,
    history_0: History,
    history_x: History,
    l_lm: f64,
    l_mx: f64,
    // §X1 DEG band center: the (m,x) pairwise captured at delete time (TS DeleteBranch's a_mx), used as the
    // DEG-rewind forward guide.  Unused by STD iters + at Infinity.
    a_mx: Vec<[usize; 2]>,
}

/// Port of `ts/mcmc.ts AlignSubtreeRecordSplits` (general N-iter peel): pop each ordered leaf `x`,
/// find its parent `m` (rooted at `root`) + in-region siblings; |sibs|=1 ⇒ STD (MergeBranches
/// `(l,m)+(m,n)→(l,n)`, compose the two sampled paths into `phi_ln`); |sibs|=0 ⇒ DEG (m dangles).
/// Mutates `sampled` (adds merged `(l,n)` paths).  Returns `(splits, historyFlat)`.
fn align_subtree_record_splits(
    region: &FxHashSet<Node>, mut ordered_leaves: Vec<Node>, root: Node, history: &History,
    sampled: &mut FxHashMap<BranchKey, Vec<u8>>,
) -> (Vec<AsSplit>, History) {
    let mut splits = Vec::new();
    let mut cur = history.clone();
    while let Some(x) = ordered_leaves.pop() {
        let dir = directed_topology(&cur.tree, root);
        let m = match dir.parent.get(&x) {
            Some(&p) => p,
            None => return (splits, cur), // Parent(x) null — malformed; bail
        };
        let sibs: Vec<Node> = dir
            .children
            .get(&m)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|&c| c != x && region.contains(&c))
            .collect();
        let a_mx = oriented_pairs(&cur, make_branch_key(m, x), m); // §X1 DEG band center (pre-delete m→x)
        let (h_post_del, hx, l_mx) = delete_branch(&cur, m, x);
        if sibs.len() == 1 {
            let n = sibs[0];
            let l = match dir.parent.get(&m) {
                Some(&p) => p,
                None => return (splits, cur),
            };
            let llm = *cur.branch_length.get(&make_branch_key(l, m)).unwrap_or(&0.0);
            let history_ln = merge_branches(l, m, n, &h_post_del);
            let phi_lm = sampled.get(&make_branch_key(l, m)).cloned().unwrap_or_default();
            let phi_mn = sampled.get(&make_branch_key(m, n)).cloned().unwrap_or_default();
            let phi_ln = compose_smide_state_paths(&phi_lm, &phi_mn);
            sampled.insert(make_branch_key(l, n), phi_ln);
            splits.push(AsSplit { l, m, n, x, history_0: cur.clone(), history_x: hx, l_lm: llm, l_mx, a_mx });
            cur = history_ln;
        } else if sibs.is_empty() {
            splits.push(AsSplit { l: AS_BOT, m, n: AS_BOT, x, history_0: cur.clone(), history_x: hx, l_lm: 0.0, l_mx, a_mx });
            cur = h_post_del;
        } else {
            return (splits, cur); // non-peripheral root — unsupported (SampleSubtree never does this)
        }
    }
    (splits, cur)
}

/// Port of `ts/mcmc.ts AlignSubtreeRewindSplits` (general): replay `splits` in reverse — STD drives
/// `split_and_align` (fwd) + `log_split_and_align_prob` (rev, from `history_0`); DEG drives
/// `align_nodes` (fwd, on the accumulating `history_prime`) + `log_align_nodes_prob` (rev, from
/// DeleteBranch of `history_0`).  Returns `(history_prime, logProposalRatio, sumLog_h1, postRebuild)`.
#[allow(clippy::too_many_arguments)]
fn align_subtree_rewind_splits(
    splits: &[AsSplit], history_flat: History, sampled: &FxHashMap<BranchKey, Vec<u8>>, _root: Node,
    // `q`/`pi` here score the align PROPOSAL density — so the caller passes the BASE `scorer_q`/`scorer_pi`
    // (= TS `params.sub`), NOT the resident/current generator.  See the note on `align_branch_move`.
    q: &[f64], pi: &[f64], lambda: f64, mu: f64, r_frag: f64, mix: MixtureCfg, child: &mut MersenneTwister, table: &ObsTable,
    // §X1: the SHARED fwd guide MSA = BuildMSA(move-input history) [TS AlignSubtree's guideMSA, used for
    // every STD fwd iter], + band_width (Infinity ⇒ full ⇒ byte-identical; empty guide_msa_shared then).
    guide_msa_shared: &[Vec<(Node, usize)>],
    band_width: f64,
    // §X3: the local-envelope 2-anchor COLUMNS drawn ONCE in align_subtree_move (SAME box across all iters,
    // like TS's single `envcoords`).  `Some` ⇒ per-frame STD box (via split_and_align) + frame-independent DEG
    // box (GetPairwiseEnvelopeCoordinates).  `None` ⇒ §X2/§X1 (byte-identical).
    box_cols: Option<&[Vec<(Node, usize)>; 2]>,
) -> (History, f64, f64, FxHashMap<BranchKey, Vec<u8>>) {
    // §X1 per-iter guide-MSA builder (canonical root): rev STD uses BuildMSA(h_mx) per TS.  Also built when
    // the §X3 box is present (its band-centre guide needs it even at band_width=Infinity).
    let want_guide = band_width.is_finite() || box_cols.is_some();
    let bmsa = |h: &History| -> Vec<Vec<(Node, usize)>> {
        let r = canonical_root(&h.tree);
        let d = directed_topology(&h.tree, r);
        let p = postorder(&h.tree, r);
        build_msa(h, r, &d, &p)
    };
    let mut history_prime = history_flat;
    let mut post_rebuild: FxHashMap<BranchKey, Vec<u8>> = sampled.clone();
    let mut log_hr = 0.0f64;
    let mut sum_log_h1 = 0.0f64;
    for split in splits.iter().rev() {
        if split.n != AS_BOT {
            // STD
            let phi_ln_acc = post_rebuild.get(&make_branch_key(split.l, split.n)).cloned().unwrap_or_default();
            let (phi_lm, phi_mn, phi_mx, h_mx, log_h1, _, _) = split_and_align(
                &mut || child.random(), split.l, split.m, split.n, split.x, &history_prime, &split.history_x,
                &phi_ln_acc, split.l_lm, split.l_mx, q, pi, lambda, mu, r_frag, mix, false, None, table,
                None, guide_msa_shared, band_width, &[], box_cols, // §X1 STD fwd + §X2 no pins + §X3 box (alignSubtree ∉ reattach-family)
            );
            let psi_lm = sampled.get(&make_branch_key(split.l, split.m)).cloned().unwrap_or_default();
            let psi_mn = sampled.get(&make_branch_key(split.m, split.n)).cloned().unwrap_or_default();
            let psi_mx = sampled.get(&make_branch_key(split.m, split.x)).cloned().unwrap_or_default();
            let g_std_rev = if want_guide { bmsa(&h_mx) } else { Vec::new() }; // §X1 rev: BuildMSA(h_mx) (+§X3)
            let (log_h2, _, _) = log_split_and_align_prob(
                split.l, split.m, split.n, split.x, &split.history_0, &psi_lm, &psi_mn, &psi_mx, q, pi, lambda, mu, r_frag, mix, false, table,
                None, &g_std_rev, band_width, &[], box_cols,
            );
            log_hr += log_h2 - log_h1;
            sum_log_h1 += log_h1;
            post_rebuild.insert(make_branch_key(split.l, split.m), phi_lm);
            post_rebuild.insert(make_branch_key(split.m, split.n), phi_mn);
            post_rebuild.insert(make_branch_key(split.m, split.x), phi_mx);
            history_prime = h_mx;
        } else {
            // DEG
            let psi_mx = sampled.get(&make_branch_key(split.m, split.x)).cloned().unwrap_or_default();
            // §X3 DEG box: frame-INDEPENDENT GetPairwiseEnvelopeCoordinates(m, x, box_cols) — reads the anchor
            // columns' m,x positions DIRECTLY (+1 bridges to the DP match cell), the SAME box fwd + rev
            // (ts/mcmc.ts rewindIterDeg L2124 / history.ts GetPairwiseEnvelopeCoordinates L1098-1118).  A
            // column missing m or x ⇒ None (fall through to §X1/full), matching TS's `.get()`→undefined→null.
            let box_deg: Option<[usize; 4]> = box_cols.and_then(|[a1, a2]| {
                let resolve = |a: &Vec<(Node, usize)>| -> Option<[usize; 2]> {
                    Some([col_get(a, split.m)? + 1, col_get(a, split.x)? + 1])
                };
                match (resolve(a1), resolve(a2)) {
                    (Some(c1), Some(c2)) => Some([c1[0], c1[1], c2[0], c2[1]]),
                    _ => None,
                }
            });
            // §X1 DEG band center: fwd = the stored a_mx (pre-delete m→x); rev = the just-sampled fwd path.
            // Built when banding OR when the §X3 box is present (MPSP guide needs it at Infinity).
            let g_deg_fwd = if want_guide { Some(split.a_mx.clone()) } else { None };
            let (phi_mx, log_h1, _) = align_nodes(
                &history_prime, split.m, &split.history_x, split.x, split.l_mx, q, pi, lambda, mu, r_frag, mix,
                None, table, g_deg_fwd.as_deref(), band_width, None, box_deg, &mut || child.random(),
            );
            let (hm0, hx0, _) = delete_branch(&split.history_0, split.m, split.x);
            let g_deg_rev = if want_guide { Some(state_path_to_pair_align(&phi_mx)) } else { None };
            let log_h2 = log_align_nodes_prob(&hm0, split.m, &hx0, split.x, split.l_mx, &psi_mx, q, pi, lambda, mu, r_frag, mix, None, table, g_deg_rev.as_deref(), band_width, None, box_deg);
            log_hr += log_h2 - log_h1;
            sum_log_h1 += log_h1;
            let a_mx = state_path_to_pair_align(&phi_mx);
            post_rebuild.insert(make_branch_key(split.m, split.x), phi_mx);
            history_prime = add_branch(split.m, split.x, &history_prime, &split.history_x, split.l_mx, a_mx);
        }
    }
    (history_prime, log_hr, sum_log_h1, post_rebuild)
}

/// §X3 port of `ts/envelope.ts admissibleColumns`: the MSA columns assigning a coordinate to EVERY node in
/// `nodeset` (the fully-aligned columns), in BuildMSA (canonical, task #12) column order — so the uniform
/// 2-anchor pair draw indexes the SAME columns here as in the TS reference.
fn admissible_columns<'a>(msa: &'a [Vec<(Node, usize)>], nodeset: &FxHashSet<Node>) -> Vec<&'a Vec<(Node, usize)>> {
    msa.iter()
        .filter(|col| nodeset.iter().all(|&n| col_get(col.as_slice(), n).is_some()))
        .collect()
}

/// §X3 port of `ts/envelope.ts uniformAdmissibleLogEnvCoordsProposalProb`: the log density of the uniform
/// env-coord proposal.  `env_coords = None` (ε) ⇒ `0` iff `N<2` (the proposer's forced fallback) else `−∞`;
/// `Some` ⇒ `−∞` iff `N<2` else `−ln(N(N−1)/2)` — the `ln` via det-math (`.dln()` = TS `Util.log`, same libm).
fn uniform_admissible_log_env_coords_prob(msa: &[Vec<(Node, usize)>], nodeset: &FxHashSet<Node>, env_coords: Option<&[Vec<(Node, usize)>; 2]>) -> f64 {
    let n = admissible_columns(msa, nodeset).len();
    match env_coords {
        None => if n < 2 { 0.0 } else { NEG_INF },
        Some(_) => if n < 2 { NEG_INF } else { -(((n * (n - 1) / 2) as f64).dln()) },
    }
}

/// The alignSubtree move (random-subtree realign) — port of the runner's `tryAlignSubtreeProposal`
/// → `AlignSubtree` (general).  SampleSubtree → SamplePaths(region) → the N-iter peel/rewind → the
/// augmented-MH logHR.  `child` = the forked move rng.
#[allow(clippy::too_many_arguments)]
fn align_subtree_move(
    history: &mut History, cur_ll: &mut f64, child: &mut MersenneTwister, expansion_prob: f64,
    // `q`/`pi` score the TARGET (`new_ll`); `scorer_q`/`scorer_pi` (base `params.sub`) score the align
    // PROPOSAL density (the rewind) — see the note on `align_branch_move`.  Equal for non-sampled / +Γ.
    // Realign preserves tree/branch-lengths/params ⇒ `newPrior − curPrior = 0` exactly; prior args inert.
    q: &[f64], pi: &[f64], scorer_q: &[f64], scorer_pi: &[f64], lambda: f64, mu: f64, r_frag: f64, _bl_prior_rate: Option<f64>, _indel_h: Option<f64>, sub: SubModel, caps: CapCfg, table: &ObsTable,
    indel_factor: &IndelFactor,
    band_width: f64, // §X1 (Infinity ⇒ full ⇒ byte-identical)
    local_envelope: bool, // §X3 --local-envelope (false ⇒ no draw, no box ⇒ byte-identical to §X2)
) -> (u8, f64, bool) {
    const MT_ALIGN_SUBTREE: u8 = 7;
    let (subtree, root, leaves) = sample_subtree(child, &history.tree, expansion_prob);
    if leaves.len() < 2 {
        return (MT_ALIGN_SUBTREE, f64::NEG_INFINITY, false);
    }
    let filtered: Vec<Node> = leaves.iter().copied().filter(|&l| l != root).collect();
    if filtered.len() < 2 {
        return (MT_ALIGN_SUBTREE, f64::NEG_INFINITY, false);
    }
    let mut region: FxHashSet<Node> = FxHashSet::default();
    for &bk in &subtree {
        let (u, v) = parse_branch(bk);
        region.insert(u);
        region.insert(v);
    }
    region.insert(root);
    // SamplePaths over the region branches (canonical order), root.
    let mut subtree_sorted = subtree.clone();
    subtree_sorted.sort_unstable();
    let (sampled_vec, log_fwd) = sample_paths(&mut || child.random(), &subtree_sorted, root, history, lambda, mu, r_frag);
    // Forward over-length guard (AlignSubtree, ts/mcmc.ts:2293): reject BEFORE the rewind.
    if caps.proposal_seq_cap.is_finite()
        && max_proposed_node_len(sampled_vec.iter().map(|(_, p)| p.as_slice())) as f64 > caps.proposal_seq_cap
    {
        return (MT_ALIGN_SUBTREE, f64::NEG_INFINITY, false);
    }
    let mut sampled: FxHashMap<BranchKey, Vec<u8>> = sampled_vec.into_iter().collect();
    // §X1/§X3 shared fwd guide MSA = BuildMSA(move-input history) [TS AlignSubtree's guideMSA].  Built when
    // banding OR under --local-envelope (the env-coord draw + the box's band-centre/MPSP guide need it); empty
    // otherwise ⇒ byte-identical.  BEFORE the §X3 draw + RecordSplits, matching ts/mcmc.ts:2358.
    let guide_msa_shared: Vec<Vec<(Node, usize)>> = if band_width.is_finite() || local_envelope {
        let r = canonical_root(&history.tree);
        let d = directed_topology(&history.tree, r);
        let p = postorder(&history.tree, r);
        build_msa(history, r, &d, &p)
    } else {
        Vec::new()
    };
    // §X3 env-coord draw (ts/mcmc.ts:2361 uniformAdmissibleProposeEnvCoords): AFTER SamplePaths + the
    // over-length guard, BEFORE RecordSplits.  CONDITIONAL rng consumption — ONE child.random() iff ≥2
    // admissible columns (every nodesToRealign=`region` node present), else ZERO draws (TS returns null
    // before any rng()).  The admissible list is in BuildMSA (canonical, task #12) column order ⇒ the uniform
    // pair index selects the same columns as TS.  k = ⌊u·N(N−1)/2⌋ → the (i<j) pair via the linear→triangular
    // unrank loop.
    let box_cols: Option<[Vec<(Node, usize)>; 2]> = if local_envelope {
        let adm = admissible_columns(&guide_msa_shared, &region);
        let n = adm.len();
        if n < 2 {
            None
        } else {
            let total = (n * (n - 1) / 2) as f64;
            let k = (child.random() * total).floor() as usize;
            let mut i = 0usize;
            let mut remaining = k;
            while remaining >= n - 1 - i {
                remaining -= n - 1 - i;
                i += 1;
            }
            let j = i + 1 + remaining;
            Some([adm[i].clone(), adm[j].clone()])
        }
    } else {
        None
    };
    let (splits, history_flat) = align_subtree_record_splits(&region, filtered, root, history, &mut sampled);
    let (history_prime, log_proposal_ratio, sum_log_h1, post_rebuild) =
        align_subtree_rewind_splits(&splits, history_flat, &sampled, root, scorer_q, scorer_pi, lambda, mu, r_frag, sub.mix, child, table, &guide_msa_shared, band_width, box_cols.as_ref());
    // Reverse SamplePaths density on the rebuilt history for the region branches.
    let post_vec: Vec<(BranchKey, Vec<u8>)> =
        subtree_sorted.iter().map(|&bk| (bk, post_rebuild.get(&bk).cloned().unwrap_or_default())).collect();
    let log_rev = log_sampled_paths_prob(&subtree_sorted, root, &history_prime, &post_vec, lambda, mu, r_frag);
    let new_ll = engine_likelihood(&history_prime, &SubFactor::Folded { q, pi, mix: sub.mix }, indel_factor, table);
    // logHR ASSOCIATION matched to TS AlignSubtree EXACTLY (the add ORDER is bit-load-bearing — IEEE addition
    // is non-associative).  TS: `logHR = logProposalRatio` (ts/mcmc.ts:2372); then `+= (envRev − envFwd)`
    // (L2377, BEFORE the target); then `+= (rev − fwd) + (targetPrime − target)` (L2398).  So the env-coord
    // Hastings MUST fold into `log_proposal_ratio` BEFORE the SamplePaths+target term, or `E ≠ 0` iters (when
    // the admissible-column count over the region differs between the guide MSA and h') diverge by ~1 ULP.
    let mut log_hr = log_proposal_ratio;
    // §X3 env-coord proposal Hastings: `+ (log q(env|h') − log q(env|h))`.  Reverse density on
    // BuildMSA(history_prime); forward on the move-input guideMSA.  Inert when !local_envelope.
    if local_envelope {
        let log_env_fwd = uniform_admissible_log_env_coords_prob(&guide_msa_shared, &region, box_cols.as_ref());
        let msa_prime = {
            let r = canonical_root(&history_prime.tree);
            let d = directed_topology(&history_prime.tree, r);
            let p = postorder(&history_prime.tree, r);
            build_msa(&history_prime, r, &d, &p)
        };
        let log_env_rev = uniform_admissible_log_env_coords_prob(&msa_prime, &region, box_cols.as_ref());
        log_hr += log_env_rev - log_env_fwd;
    }
    log_hr += ((log_rev - log_fwd) + new_ll) - *cur_ll;
    if !sum_log_h1.is_finite() || !log_fwd.is_finite() {
        log_hr = f64::NEG_INFINITY;
    }
    let accept_draw = child.random().dln();
    // Post-accept length-cap flip (runner's respectsLengthCap on h_prime); draw consumed regardless.
    let accepted = accept_draw < log_hr && respects_length_cap(&history_prime, &caps);
    if accepted {
        *history = history_prime;
        *cur_ll = new_ll;
    }
    (MT_ALIGN_SUBTREE, log_hr, accepted)
}

/// Store an (m→x)-oriented alignment canonically: as-is if `m < x` (m = lo), else transpose.
fn canonicalize_pairs(m: Node, x: Node, oriented: Vec<[usize; 2]>) -> Vec<[usize; 2]> {
    if m < x {
        oriented
    } else {
        let mut t: Vec<[usize; 2]> = oriented.iter().map(|p| [p[1], p[0]]).collect();
        t.sort_unstable_by_key(|p| p[0]);
        t
    }
}

/// Port of `ts/history.ts AddBranch`: merge sub-histories `hm` + `hx` and connect them with the
/// `(m,x)` branch (length `tmx`, alignment `amx_oriented` = m→x, stored canonical).
fn add_branch(m: Node, x: Node, hm: &History, hx: &History, tmx: f64, amx_oriented: Vec<[usize; 2]>) -> History {
    let mut h = hm.clone();
    for &bk in hx.tree.iter() {
        h.tree.insert(bk);
    }
    for (&bk, &l) in &hx.branch_length {
        h.branch_length.insert(bk, l);
    }
    for (&n, &sl) in &hx.seq_len {
        h.seq_len.insert(n, sl);
    }
    for (&n, s) in &hx.seqs {
        h.seqs.insert(n, s.clone());
    }
    for (&bk, p) in &hx.pairwise {
        h.pairwise.insert(bk, p.clone());
    }
    let bmx = make_branch_key(m, x);
    h.tree.insert(bmx);
    h.branch_length.insert(bmx, tmx);
    h.pairwise.insert(bmx, canonicalize_pairs(m, x, amx_oriented));
    h
}

/// Port of `ts/history.ts SplitBranch`: insert a NEW internal node `m` on the `(l,n)` edge —
/// delete `(l,n)`, add `(l,m)` (`tlm`, `alm` = l→m) + `(m,n)` (`tmn`, `amn` = m→n); `seq_len[m]=lm`.
#[allow(clippy::too_many_arguments)]
fn split_branch(
    l: Node, m: Node, n: Node, history: &History, tlm: f64, tmn: f64, lm: usize,
    alm_oriented: Vec<[usize; 2]>, amn_oriented: Vec<[usize; 2]>,
) -> History {
    let (history_l, history_n, _) = delete_branch(history, l, n);
    let mut history_m = History {
        tree: Tree::default(),
        branch_length: FxHashMap::default(),
        seq_len: FxHashMap::default(),
        seqs: FxHashMap::default(),
        pairwise: FxHashMap::default(),
    };
    history_m.seq_len.insert(m, lm);
    let history_lm = add_branch(l, m, &history_l, &history_m, tlm, alm_oriented);
    add_branch(m, n, &history_lm, &history_n, tmn, amn_oriented)
}

/// Port of `ts/pairalign.ts PairwiseAlignment.compose`: `A(l→m) ∘ B(m→n) = (l→n)` — for each
/// `(lPos, mPos)` in A, the `nPos` aligned to `mPos` in B (join on the m position).
fn compose_pairwise(a_lm: &[[usize; 2]], a_mn: &[[usize; 2]]) -> Vec<[usize; 2]> {
    // Map m-position → n-position once (first occurrence, matching the old inner `break`), then O(1)
    // join per a_lm pair — the old nested loop restarted the a_mn scan from 0 for every a_lm pair,
    // O(L²) (asymptotic regression vs TS's `xToY` array index O(1); §18 fix 4).
    let mut m_to_n: FxHashMap<usize, usize> = FxHashMap::default();
    for &[my, nz] in a_mn {
        m_to_n.entry(my).or_insert(nz);
    }
    let mut out = Vec::with_capacity(a_lm.len());
    for &[x, y] in a_lm {
        if let Some(&nz) = m_to_n.get(&y) {
            out.push([x, nz]);
        }
    }
    out
}

/// Port of `ts/history.ts MergeBranches`: drop the degree-2 node `m`, joining `(l,m)` + `(m,n)`
/// into `(l,n)` (summed length, composed alignment `a_lm ∘ a_mn`).  Node ids preserved (only `m`
/// removed).  Returns the merged history.
fn merge_branches(l: Node, m: Node, n: Node, history: &History) -> History {
    let a_lm = oriented_pairs(history, make_branch_key(l, m), l); // l→m
    let a_mn = oriented_pairs(history, make_branch_key(m, n), m); // m→n
    let llm = *history.branch_length.get(&make_branch_key(l, m)).unwrap_or(&0.0);
    let lmn = *history.branch_length.get(&make_branch_key(m, n)).unwrap_or(&0.0);
    let (history_lm, history_n, _) = delete_branch(history, m, n); // m-side (has l,m), n-side
    let (history_l, _history_m, _) = delete_branch(&history_lm, l, m); // l-side, m-side
    let combined_align = compose_pairwise(&a_lm, &a_mn); // l→n
    add_branch(l, n, &history_l, &history_n, llm + lmn, combined_align)
}

/// Port of `ts/smide.ts ComposeSmideStatePaths`: `X→Y ∘ Y→Z` transducer cascade → the `X→Z`
/// SMIDE path.  Consumes Z-inserts while X not deleting; M∘M→M, I∘M→I, M∘D→D, I∘D→(nothing).
fn compose_smide_state_paths(x_path: &[u8], y_path: &[u8]) -> Vec<u8> {
    let mut composed = vec![ST_S];
    let mut i = 0usize;
    let mut j = 0usize;
    while x_path[i] != ST_E {
        if x_path[i] != ST_D {
            while j + 1 < y_path.len() && y_path[j + 1] == ST_I {
                composed.push(ST_I);
                j += 1;
            }
        }
        i += 1;
        if x_path[i] == ST_D {
            composed.push(ST_D);
        } else if x_path[i] == ST_M || x_path[i] == ST_I {
            j += 1;
            if y_path[j] == ST_E {
                panic!("compose_smide_state_paths: premature end of yPath");
            } else if y_path[j] == ST_M {
                composed.push(x_path[i]); // M∘M→M, I∘M→I
            } else if x_path[i] == ST_M {
                composed.push(ST_D); // M∘D→D (yPath[j] is D)
            }
            // else I∘D → inserted-then-deleted, no residue
        }
    }
    composed.push(ST_E);
    composed
}

/// WASM/native entry: `logSampledPathsProb` over the WHOLE tree for a given path set, JSON
/// `[{lo,hi,path:[u8]}]`.  Scores the paths (no rng); returns the total log-density (NaN on a
/// malformed payload).
pub fn engine_log_sampled_paths_prob(d: &HistoryData, root: Node, paths_json: &str, lambda: f64, mu: f64, r_frag: f64) -> f64 {
    #[derive(serde::Deserialize)]
    struct P {
        lo: Node,
        hi: Node,
        path: Vec<u8>,
    }
    let raw: Vec<P> = match serde_json::from_str(paths_json) {
        Ok(v) => v,
        Err(_) => return f64::NAN,
    };
    let h = History::from_data(d);
    let paths: Vec<(BranchKey, Vec<u8>)> = raw.into_iter().map(|p| (make_branch_key(p.lo, p.hi), p.path)).collect();
    let subtree = canonical_sorted_branches(&h);
    log_sampled_paths_prob(&subtree, root, &h, &paths, lambda, mu, r_frag)
}

/// WASM/native entry: score a given m–x path under `log_align_nodes_prob`.
#[allow(clippy::too_many_arguments)]
pub fn engine_log_align_nodes_prob(
    hm_json: &str, m: Node, hx_json: &str, x: Node, ell: f64, phi_mx: &[u8],
    q_row_major: &[f64], pi: &[f64], lambda: f64, mu: f64, r_frag: f64,
) -> f64 {
    let hm = match serde_json::from_str::<HistoryData>(hm_json) {
        Ok(d) => History::from_data(&d),
        Err(_) => return f64::NAN,
    };
    let hx = match serde_json::from_str::<HistoryData>(hx_json) {
        Ok(d) => History::from_data(&d),
        Err(_) => return f64::NAN,
    };
    log_align_nodes_prob(&hm, m, &hx, x, ell, phi_mx, q_row_major, pi, lambda, mu, r_frag, MixtureCfg::trivial(), None, &ObsTable::default(), None, f64::INFINITY, None, None)
}

/// WASM/native entry: run `align_nodes` on two serialized sub-histories with a fresh
/// MT19937 seeded by `seed`.  Returns JSON `{path:[u8], logProb, logFwdMarginal}` (empty
/// string on a malformed payload).
#[allow(clippy::too_many_arguments)]
pub fn engine_align_nodes(
    hm_json: &str, m: Node, hx_json: &str, x: Node, ell: f64,
    q_row_major: &[f64], pi: &[f64], lambda: f64, mu: f64, r_frag: f64, seed: u32,
) -> String {
    let hm = match serde_json::from_str::<HistoryData>(hm_json) {
        Ok(d) => History::from_data(&d),
        Err(_) => return String::new(),
    };
    let hx = match serde_json::from_str::<HistoryData>(hx_json) {
        Ok(d) => History::from_data(&d),
        Err(_) => return String::new(),
    };
    let mut rng = MersenneTwister::new(seed);
    let (path, log_prob, log_fwd) =
        align_nodes(&hm, m, &hx, x, ell, q_row_major, pi, lambda, mu, r_frag, MixtureCfg::trivial(), None, &ObsTable::default(), None, f64::INFINITY, None, None, &mut || rng.random());
    #[derive(Serialize)]
    struct Out {
        path: Vec<u8>,
        #[serde(rename = "logProb")]
        log_prob: f64,
        #[serde(rename = "logFwdMarginal")]
        log_fwd_marginal: f64,
    }
    serde_json::to_string(&Out { path, log_prob, log_fwd_marginal: log_fwd }).unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Indel likelihood — port of ts/hmm.ts logGapProb/logPairAlignGapProb +
// ts/mcmc.ts computeLogIndel (base TKF92, T_indel = 1).
// ---------------------------------------------------------------------------

/// `log` probability of `i` deletions + `j` insertions between pair-HMM states
/// `xs → ys`, summed over indel orderings — port of `ts/hmm.ts logGapProb`.
/// `logt` is the 5×5 SMIDE log-transition; `i_st`/`d_st` the insert/delete states.
fn log_gap_prob(logt: &[[f64; 5]; 5], xs: usize, ys: usize, i_st: usize, d_st: usize, i: usize, j: usize) -> f64 {
    let a = logt[xs][ys].dexp();
    let b = logt[xs][i_st].dexp();
    let c = logt[xs][d_st].dexp();
    let f = logt[i_st][ys].dexp();
    let g = logt[i_st][i_st].dexp();
    let h = logt[i_st][d_st].dexp();
    let p = logt[d_st][ys].dexp();
    let q = logt[d_st][i_st].dexp();
    let r = logt[d_st][d_st].dexp();
    let gr = g * r;
    let z = if gr > 0.0 { h * q / gr } else { 0.0 };
    // Underflow guard (issue #48 / PR #61), ported bit-identically from ts/hmm.ts logGapProb.  The
    // prefactors are products of transition probabilities formed in LINEAR space; at extreme branch
    // lengths a product can underflow to 0 (log → −∞) though every factor's log is finite — then the
    // gap prob reads −∞ while a single path is finite, and the caller's H-R goes finite−(−∞)=+∞→NaN.
    // Each product is logged directly while it is a NORMAL float (bit-identical to the old code on
    // every non-degenerate input); otherwise assembled as the left-to-right sum of its factors' logs,
    // read from the log matrix wherever the linear value underflowed.  f64::MIN_POSITIVE == the TS
    // MIN_NORMAL_DOUBLE 2.2250738585072014e-308 — subnormal products take the log-sum path too.
    let l_t = |u: usize, v: usize, lin: f64| -> f64 { if lin > 0.0 { lin.dln() } else { logt[u][v] } };
    let la = l_t(xs, ys, a);
    let lb = l_t(xs, i_st, b);
    let lc = l_t(xs, d_st, c);
    let lf = l_t(i_st, ys, f);
    let lg = l_t(i_st, i_st, g);
    let lh = l_t(i_st, d_st, h);
    let lp = l_t(d_st, ys, p);
    let lq = l_t(d_st, i_st, q);
    let lr = l_t(d_st, d_st, r);
    // Each product P: ln(P) while P >= MIN_POSITIVE, else the sum of its factor logs (left-to-right).
    let log_prod = |prod: f64, logs: &[f64]| -> f64 {
        if prod >= f64::MIN_POSITIVE { prod.dln() } else { logs.iter().sum() }
    };
    // k·log(x) is exactly 0 when k == 0 — never 0·(−∞) = NaN when x underflowed.
    let pow = |k: i64, logx: f64| -> f64 { if k == 0 { 0.0 } else { k as f64 * logx } };
    if i == 0 {
        return if j == 0 { la } else { log_prod(b * f, &[lb, lf]) + pow(j as i64 - 1, lg) };
    } else if j == 0 {
        return log_prod(c * p, &[lc, lp]) + pow(i as i64 - 1, lr);
    }
    let (ii, jj) = (i as i64, j as i64);
    let log_z = z.dln();
    let cross = b * h * p + c * q * f;
    let log_cross = if cross >= f64::MIN_POSITIVE { cross.dln() } else { log_sum_exp(&[lb + lh + lp, lc + lq + lf]) };
    let t1 = if j > 1 {
        log_hypergeom_2f1(1 - ii, 2 - jj, 2, z)
            + log_prod(z * (j as f64 - 1.0) * b * r * f, &[log_z, (j as f64 - 1.0).dln(), lb, lr, lf])
    } else {
        NEG_INF
    };
    let t2 = log_hypergeom_2f1(1 - ii, 1 - jj, 1, z) + log_cross;
    let t3 = if i > 1 {
        log_hypergeom_2f1(2 - ii, 1 - jj, 2, z)
            + log_prod(z * (i as f64 - 1.0) * c * g * p, &[log_z, (i as f64 - 1.0).dln(), lc, lg, lp])
    } else {
        NEG_INF
    };
    pow(jj - 1, lg) + pow(ii - 1, lr) + log_sum_exp(&[t1, t2, t3])
}

/// Validation entry (issue #48 / PR #61 parity): `log_gap_prob` on a caller-supplied 5×5 log-transition
/// matrix (row-major flat, 25 f64), for a bit-check vs TS `logGapProb` in the underflow regime.
pub fn engine_log_gap_prob(logt_flat: &[f64], xs: usize, ys: usize, i_st: usize, d_st: usize, i: usize, j: usize) -> f64 {
    let mut logt = [[0.0f64; 5]; 5];
    for (u, row) in logt.iter_mut().enumerate() {
        for (v, cell) in row.iter_mut().enumerate() {
            *cell = logt_flat.get(u * 5 + v).copied().unwrap_or(NEG_INF);
        }
    }
    log_gap_prob(&logt, xs, ys, i_st, d_st, i, j)
}

/// `log P(gap pattern of a pairwise alignment)` under the pair-HMM — port of
/// `ts/hmm.ts logPairAlignGapProb`.  `pairs` are `[xPos, yPos]` sorted by xPos
/// (`lenX` = ancestor/x length, `lenY` = descendant/y length).
fn log_pair_align_gap_prob(logt: &[[f64; 5]; 5], pairs: &[[usize; 2]], len_x: usize, len_y: usize) -> f64 {
    const ST_S: usize = 0;
    const ST_M: usize = 1;
    const ST_I: usize = 2;
    const ST_D: usize = 3;
    const ST_E: usize = 4;
    let mut log_prob = 0.0f64;
    let mut prev_x: i64 = -1;
    let mut prev_y: i64 = -1;
    let mut prev_state = ST_S;
    for pr in pairs {
        let (x, y) = (pr[0] as i64, pr[1] as i64);
        let gap_x = (x - (prev_x + 1)) as usize;
        let gap_y = (y - (prev_y + 1)) as usize;
        log_prob += log_gap_prob(logt, prev_state, ST_M, ST_I, ST_D, gap_x, gap_y);
        prev_x = x;
        prev_y = y;
        prev_state = ST_M;
    }
    let fgx = (len_x as i64 - (prev_x + 1)) as usize;
    let fgy = (len_y as i64 - (prev_y + 1)) as usize;
    log_prob += log_gap_prob(logt, prev_state, ST_E, ST_I, ST_D, fgx, fgy);
    log_prob
}

/// The indel half of the target log-likelihood — the Rust port of `ts/mcmc.ts`
/// `computeLogIndel` for base TKF92 (`T_indel = 1`):
///   `Σ_branch logPairAlignGapProb  −  Σ_node (degree(n)−1)·marginalLength(L_n)`.
/// `lambda`/`mu`/`r` are the TKF92 indel parameters.  Matches `computeLogIndel`
/// to ~1e-9 (same joint-transition build, same gap-prob 2F1, same libm).
pub fn engine_log_indel(d: &HistoryData, lambda: f64, mu: f64, r: f64) -> f64 {
    log_indel_history(&History::from_data(d), lambda, mu, r)
}

/// `logIndel` on an already-built `History` (chain reuse).
fn log_indel_history(h: &History, lambda: f64, mu: f64, r: f64) -> f64 {
    if h.tree.is_empty() {
        return 0.0;
    }
    let mut log_indel = 0.0f64;
    // Per-branch alignment gap probability, in CANONICAL branch-key order (content-derived,
    // resume-safe, tier-matched) — NOT `FxHashMap` iteration order, which is arbitrary (and not
    // stable across hashbrown/rustc), so the order-dependent `logIndel` sum would diverge from TS
    // by ~f64 round-off.  TS `computeLogIndel` sorts the same packed BranchKeys.
    let mut branch_keys: Vec<BranchKey> = h.pairwise.keys().copied().collect();
    branch_keys.sort_unstable();
    for bk in branch_keys {
        let canon = &h.pairwise[&bk];
        let (lo, hi) = parse_branch(bk);
        let len = *h.branch_length.get(&bk).unwrap_or(&0.0);
        let logt = tkf92_joint_log_transition(lambda, mu, r, len);
        let lx = *h.seq_len.get(&lo).unwrap_or(&0);
        let ly = *h.seq_len.get(&hi).unwrap_or(&0);
        log_indel += log_pair_align_gap_prob(&logt, canon, lx, ly);
    }
    // Per-node marginal-length correction: −(degree−1)·marginalLength(L_n), in CANONICAL
    // node-id order (same rationale — `FxHashSet` order is arbitrary).
    let mut nodes: Vec<Node> = get_tree_nodes(&h.tree).into_iter().collect();
    nodes.sort_unstable();
    for n in nodes {
        let deg = degree(n, &h.tree);
        if deg <= 1 {
            continue;
        }
        let ln = *h.seq_len.get(&n).unwrap_or(&0);
        log_indel -= (deg as f64 - 1.0) * tkf92_root_length_log_prob(ln, lambda, mu, r);
    }
    log_indel
}

/// §A0 Seam-1b Inc 2 — the MixFrag indel score (`--mixfrag`, the `IndelOverride` numeric core) on an
/// already-built History.  The SAME per-branch-gap − per-node-marginal assembly as `log_indel_history`
/// (identical canonical ascending BranchKey / node-id order — bit-critical), with the MixFrag mixture
/// kernels (`mixfrag_pair_trans_log` + `log_mixfrag_pair_gap_prob` + `mixfrag_marginal_length_log_prob`)
/// swapped in for the base TKF92 ones.  UNTEMPERED — the framework applies `1/T_indel` result-level.
fn mixfrag_indel_score(h: &History, lambda: f64, mu: f64, mix: &crate::mixfrag::MixFragMixture) -> f64 {
    if h.tree.is_empty() {
        return 0.0;
    }
    let mut log_indel = 0.0f64;
    let mut branch_keys: Vec<BranchKey> = h.pairwise.keys().copied().collect();
    branch_keys.sort_unstable();
    for bk in branch_keys {
        let canon = &h.pairwise[&bk];
        let (lo, hi) = parse_branch(bk);
        let len = *h.branch_length.get(&bk).unwrap_or(&0.0);
        let mat = crate::mixfrag::mixfrag_pair_trans_log(lambda, mu, len, mix);
        let lx = *h.seq_len.get(&lo).unwrap_or(&0);
        let ly = *h.seq_len.get(&hi).unwrap_or(&0);
        log_indel += crate::mixfrag::log_mixfrag_pair_gap_prob(&mat, canon, lx, ly);
    }
    let mut nodes: Vec<Node> = get_tree_nodes(&h.tree).into_iter().collect();
    nodes.sort_unstable();
    for n in nodes {
        let deg = degree(n, &h.tree);
        if deg <= 1 {
            continue;
        }
        let ln = *h.seq_len.get(&n).unwrap_or(&0);
        log_indel -= (deg as f64 - 1.0) * crate::mixfrag::mixfrag_marginal_length_log_prob(ln, lambda, mu, mix);
    }
    log_indel
}

/// Value-gate entry (§A0 Inc 2a): the MixFrag indel score from a serialized HistoryData + the mixture
/// (exts/weights), for a direct bit-identity check vs TS `mixfragIndelScore`.
pub fn mixfrag_indel_score_from_data(d: &HistoryData, lambda: f64, mu: f64, exts: &[f64], weights: &[f64]) -> f64 {
    let mix = crate::mixfrag::MixFragMixture { exts: exts.to_vec(), weights: weights.to_vec() };
    mixfrag_indel_score(&History::from_data(d), lambda, mu, &mix)
}

/// Value-gate entry (§A0 Inc 3a): the RASER-global-ν substitution-factor override score = the ordinary
/// per-column Felsenstein over the DENSE m·A compound generator (single-class-over-mA, `trivial` mix +
/// the m·A leaf-broadcast ObsTable), for a bit-identity check vs the TS `raser` `subOverride`.  `ν/α ≤ 0`
/// ⇒ −∞ (the TS guard).  Builds a fresh compound + CSR each call (the value gate; the 3b chain path caches
/// the compound in a resident RaserModel).  `base_q` = base A² generator, `base_pi` = base π (A).
pub fn raser_logsub_from_data(d: &HistoryData, base_q: &[f64], base_pi: &[f64], m: usize, nu: f64, alpha: f64) -> f64 {
    if !(nu > 0.0) || !(alpha > 0.0) {
        return f64::NEG_INFINITY;
    }
    let rates = crate::gamma::yang_gamma_rates(m, alpha);
    let sw = vec![1.0 / m as f64; m];
    let (cq, cpi) = crate::raser::build_raser_compound_q(base_q, base_pi, &rates, nu, &sw);
    let (offsets, flat) = crate::raser::raser_obs_expansion_csr(m, base_pi.len());
    let obs = ObsTable { offsets, flat };
    log_sub_history_mix(&History::from_data(d), &cq, &cpi, MixtureCfg::trivial(), &obs)
}

// ===========================================================================
// codon-site-ω coord-key subsystem (port of ts/cache/canonical-hash.ts) — the per-COLUMN latent key
// the site.omegaClass StringMap (and every future per-column-class plugin) is indexed by.  For a
// FULLY-ALIGNED column (all nodes at the same seqPos) the key is canonicalization-invariant; the leaf
// canonical order (name-primary when names are supplied, else node-id) only affects GAPPED/single-residue
// columns.  So the byte-match value gate MUST include a name-order≠id-order single-residue fixture.
// ===========================================================================

/// Canonical node-id assignment (port of `canonicalizeTree`): leaves (degree 1) sorted by NAME (primary,
/// when `leaf_names` present — matching `buildClusterContext`'s `nodeName?.nodeToName`) else by node id,
/// assigned 1..L; internal nodes post-order from `root` (children in the adjacency-push order, which the
/// tree's canonical BranchKey iteration fixes deterministically — resume-safe).
fn canonicalize_tree(tree: &Tree, root: Node, leaf_names: Option<&FxHashMap<Node, String>>) -> FxHashMap<Node, u32> {
    let mut canonical: FxHashMap<Node, u32> = FxHashMap::default();
    let mut adjacency: FxHashMap<Node, Vec<Node>> = FxHashMap::default();
    // Build adjacency in canonical BranchKey order (sorted) so the post-order child order is deterministic.
    let mut bks: Vec<BranchKey> = tree.iter().copied().collect();
    bks.sort_unstable();
    for bk in bks {
        let (u, v) = parse_branch(bk);
        adjacency.entry(u).or_default().push(v);
        adjacency.entry(v).or_default().push(u);
    }
    if adjacency.is_empty() {
        canonical.insert(root, 1);
        return canonical;
    }
    let mut leaves: Vec<Node> = adjacency.iter().filter(|(_, ne)| ne.len() == 1).map(|(&n, _)| n).collect();
    leaves.sort_by(|&a, &b| match leaf_names {
        Some(names) => {
            let na = names.get(&a).map(|s| s.as_str()).unwrap_or("");
            let nb = names.get(&b).map(|s| s.as_str()).unwrap_or("");
            na.cmp(nb).then(a.cmp(&b)) // name primary, node-id tiebreak (== TS `na<nb?-1:na>nb?1:a-b`)
        }
        None => a.cmp(&b),
    });
    let mut next_id: u32 = 1;
    for &leaf in &leaves {
        canonical.insert(leaf, next_id);
        next_id += 1;
    }
    // Internal nodes: post-order from root, skipping already-labelled leaves (recursive, tree-sized).
    fn visit(n: Node, parent: Option<Node>, adj: &FxHashMap<Node, Vec<Node>>, canon: &mut FxHashMap<Node, u32>, next_id: &mut u32) {
        if let Some(children) = adj.get(&n) {
            for &c in children {
                if Some(c) != parent {
                    visit(c, Some(n), adj, canon, next_id);
                }
            }
        }
        canon.entry(n).or_insert_with(|| {
            let id = *next_id;
            *next_id += 1;
            id
        });
    }
    visit(root, None, &adjacency, &mut canonical, &mut next_id);
    canonical
}

/// A column's coord key (port of `columnCoordsKey`): `'K'+count` then `,<canonId>.<seqPos>` per (node,pos)
/// entry present in the tree, sorted ASCENDING by canonId.  Lossless + injective over one history's columns.
fn column_coords_key(col: &[(Node, usize)], canon: &FxHashMap<Node, u32>) -> String {
    let mut entries: Vec<(u32, usize)> = col.iter().filter_map(|&(n, pos)| canon.get(&n).map(|&cid| (cid, pos))).collect();
    entries.sort_unstable_by_key(|e| e.0);
    let mut s = format!("K{}", entries.len());
    for (id, pos) in entries {
        s.push(',');
        s.push_str(&id.to_string());
        s.push('.');
        s.push_str(&pos.to_string());
    }
    s
}

/// Value-gate entry (codon-site-ω Inc A): the per-column coord keys in `build_msa` order, for a byte-match
/// check vs TS `buildClusterContext` (`columnCoordsKey` over `BuildMSA`).  `leaf_names` (node→name) drives
/// the name-primary leaf canonicalization; `None` ⇒ node-id order.  Also the build_msa-column-ORDER pin.
pub fn column_coords_keys_from_data(d: &HistoryData, leaf_names: Option<&FxHashMap<Node, String>>) -> Vec<String> {
    let h = History::from_data(d);
    if h.tree.is_empty() {
        return vec![];
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let canon = canonicalize_tree(&h.tree, root, leaf_names);
    build_msa(&h, root, &dir, &post).iter().map(|col| column_coords_key(col, &canon)).collect()
}

/// Value-gate entry (codon-site-ω Inc-A step 2): the per-column ω-mixture substitution score = EXPLICIT-z
/// `Σ_col ColumnLogProb(col | Q^(z_col))` over a fixed GY94 ω-grid — the port target of the TS
/// `codonSiteOmegaPrior` subOverride (`Σ_col table[coordKey][z_col]`).  `grid_omegas` = the ω-grid;
/// `z_classes` = the per-column class in build_msa ORDER (defaults absent to 0, clamped in range).  Each
/// grid cell shares κ + codon_freqs (ω/κ don't change π); NaN on a bad GY94 build.
/// The codon-site-ω per-column ω-mixture log-sub over a resident History.  `z` resolves each column's grid
/// cell from EITHER a coord-key→cell MAP (the resident chain path — canonicalized with `leaf_names`) or a
/// per-column ARRAY in build_msa order (the value-gate path); absent ⇒ cell 0.  One `build_msa`; the two z
/// sources are byte-equivalent when they encode the same assignment (the coord-key lookup == the array).
fn site_omega_log_sub_h(
    h: &History, grid_omegas: &[f64], kappa: f64, codon_freqs: &[f64], normalize: bool,
    leaf_names: Option<&FxHashMap<Node, String>>, z_map: Option<&FxHashMap<String, usize>>, z_array: Option<&[usize]>,
    table: &ObsTable,
) -> f64 {
    if h.tree.is_empty() || grid_omegas.is_empty() {
        return 0.0;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let msa = build_msa(h, root, &dir, &post);
    // Resolve the per-column grid cell (build_msa order).
    let z_classes: Vec<usize> = if let Some(zm) = z_map {
        let canon = canonicalize_tree(&h.tree, root, leaf_names);
        msa.iter().map(|col| *zm.get(&column_coords_key(col, &canon)).unwrap_or(&0)).collect()
    } else if let Some(za) = z_array {
        (0..msa.len()).map(|i| za.get(i).copied().unwrap_or(0)).collect()
    } else {
        vec![0usize; msa.len()]
    };
    // One Felsenstein-params set per grid cell (the ColumnLLCache columns; all cells share n_nodes + A).
    let mut grids = Vec::with_capacity(grid_omegas.len());
    let mut a = 0usize;
    for &om in grid_omegas {
        let (q, pi) = match crate::codon::build_gy94_rate_matrix(om, kappa, codon_freqs, normalize) {
            Ok(v) => v,
            Err(_) => return f64::NAN,
        };
        a = pi.len();
        let bt = build_felsenstein_params(h, root, &q, &pi, table);
        grids.push(bt);
    }
    let n_nodes = grids[0].0.n_nodes;
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, a);
    let mut total = 0.0f64;
    for (i, col) in msa.iter().enumerate() {
        let g = z_classes.get(i).copied().unwrap_or(0).min(grids.len() - 1);
        let (params, branch) = &grids[g];
        let present: FxHashSet<Node> = col.iter().map(|&(n, _)| n).collect();
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    leaf_residues.push((n, seq[pos] as u8));
                }
            }
        }
        let sroot = subtree_root(&present, root, &dir);
        total += column_log_prob_probspace(params, branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
    }
    total
}

pub fn site_omega_logsub_from_data(d: &HistoryData, grid_omegas: &[f64], kappa: f64, codon_freqs: &[f64], normalize: bool, z_classes: &[usize]) -> f64 {
    site_omega_log_sub_h(&History::from_data(d), grid_omegas, kappa, codon_freqs, normalize, None, None, Some(z_classes), &ObsTable::default())
}

/// Value-gate entry (codon-site-ω Inc-B): the ω-mixture log-sub reading a coord-key→cell z-MAP (the RESIDENT
/// chain path, canonicalized with `leaf_names`), for a bit-identity check that the map path == the z-array
/// path == TS subOverride.  Absent columns ⇒ cell 0.
pub fn site_omega_logsub_map_from_data(d: &HistoryData, grid_omegas: &[f64], kappa: f64, codon_freqs: &[f64], normalize: bool, z_map: &FxHashMap<String, usize>, leaf_names: Option<&FxHashMap<Node, String>>) -> f64 {
    site_omega_log_sub_h(&History::from_data(d), grid_omegas, kappa, codon_freqs, normalize, leaf_names, Some(z_map), None, &ObsTable::default())
}

/// branch-ω per-branch masked ω-model log-sub — port of `branch-omega.ts computeLogSubBranchwise` (via
/// `branchMaskedPrefels`).  Build one GY94 Felsenstein params set per ω-class, then a MERGED params whose
/// per-branch matrix comes from the branch's assigned class (fg ⇒ 1, else 0) and whose class-independent
/// fields (log_pi/block_size/postorder/children_of/obs) come from class 0 — EXACT because every GY94 `Q`
/// is a single-component dense 61-codon generator reversible w.r.t. the SAME π (ω changes only off-diagonal
/// RATES).  ROOT-INDEPENDENT (pulley principle branch-by-branch under the shared π).  Peel per column in
/// build_msa order.
fn branch_omega_log_sub_h(
    h: &History, grid_omegas: &[f64], kappa: f64, codon_freqs: &[f64], normalize: bool,
    fg_set: &FxHashSet<BranchKey>, table: &ObsTable,
) -> f64 {
    if h.tree.is_empty() || grid_omegas.is_empty() {
        return 0.0;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let msa = build_msa(h, root, &dir, &post);
    // One Felsenstein-params set per ω-class (each its OWN length-keyed exp — no cross-class collision).
    let mut per_class = Vec::with_capacity(grid_omegas.len());
    let mut a = 0usize;
    for &om in grid_omegas {
        let (q, pi) = match crate::codon::build_gy94_rate_matrix(om, kappa, codon_freqs, normalize) {
            Ok(v) => v,
            Err(_) => return f64::NAN,
        };
        a = pi.len();
        per_class.push(build_felsenstein_params(h, root, &q, &pi, table).0);
    }
    // Route-A merge: class 0 for every branch, override each foreground child with its class's matrix.  The
    // merge is order-INDEPENDENT (each child set independently), so iterating `dir.parent` (a map) is fine.
    let mut merged = per_class[0].clone();
    for (&child, &parent) in &dir.parent {
        let cls = if fg_set.contains(&make_branch_key(parent, child)) { 1 } else { 0 };
        if cls != 0 && cls < per_class.len() {
            merged.log_branch_matrix_per_child[child as usize] = per_class[cls].log_branch_matrix_per_child[child as usize].clone();
        }
    }
    let branch = ProbspaceBranchMatrices::from_params(&merged);
    let mut scratch = FelsensteinProbspaceScratch::new(merged.n_nodes, a);
    let mut total = 0.0f64;
    for col in &msa {
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let present: FxHashSet<Node> = column_nodes.iter().copied().collect();
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    leaf_residues.push((n, seq[pos] as u8));
                }
            }
        }
        let sroot = subtree_root(&present, root, &dir);
        total += column_log_prob_probspace(&merged, &branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
    }
    total
}

/// branch-ω prior — port of `branchOmegaPrior` `logProb`: `Σ_c logGammaDensity(ω_c; shape, rate)` (c
/// ASCENDING).  MUST be computed as the FULL sum (not a single-class Δ): the runner's reported logHR is
/// `sumPrior(proposed) − currentPrior` = a difference of two full Σ_c sums, so a single-class `gd(ω'_c)−gd(ω_c)`
/// leaves the other classes' `gd` un-cancelled in FP (a ~2e-16 trace residual) — a full-sum difference cancels
/// it bit-exactly.  `log_gamma_pdf` is the GTR-validated `block_gibbs` routine (== TS `logGammaDensity`).
fn branch_omega_log_prior(rs: &BranchOmegaResident) -> f64 {
    let mut lp = 0.0f64;
    for &w in &rs.grid_omegas {
        lp += crate::block_gibbs::log_gamma_pdf(w, rs.omega_shape, rs.omega_rate);
    }
    lp
}

/// Value-gate entry (branch-ω): the per-branch masked ω-model log-sub for a hand ω vector + foreground
/// branch set (as `[lo,hi]` pairs), for a bit-identity check vs the TS `computeLogSubBranchwise`.  The M0
/// anchor (C=1) + the degenerate 2-class (ω_bg==ω_fg) both reduce to single-Q GY94 `computeLogSub`.
pub fn branch_omega_logsub_from_data(d: &HistoryData, grid_omegas: &[f64], kappa: f64, codon_freqs: &[f64], normalize: bool, fg_pairs: &[(Node, Node)]) -> f64 {
    let fg_set: FxHashSet<BranchKey> = fg_pairs.iter().map(|&(lo, hi)| make_branch_key(lo, hi)).collect();
    branch_omega_log_sub_h(&History::from_data(d), grid_omegas, kappa, codon_freqs, normalize, &fg_set, &ObsTable::default())
}

/// branch-site-ω: build the 4 per-site-class masked Felsenstein params — port of `BranchSiteColumnLLCache`'s
/// `SITE_CLASS_OF.map(build => branchMaskedPrefels(gridQ, …, build(fg)))`.  Build 3 GY94 generator params
/// `[Q(ω0), Q(1), Q(ω2)]`, then for each site-class k splice per-branch matrices: bg default `gridQ[bg_idx]`,
/// override foreground children with `gridQ[fg_idx]` (`site_class_gridq`).  Returns the 4 `(params, branch)`;
/// `None` on a bad GY94 build (matches the TS throw).  Shared by the override (assigned class) + the reassign
/// table (all 4 classes).
#[allow(clippy::type_complexity)]
fn branch_site_build_class_params(
    h: &History, root: Node, dir: &crate::tree::Directed, kappa: f64, codon_freqs: &[f64], normalize: bool,
    fg_set: &FxHashSet<BranchKey>, omega0: f64, omega2: f64, table: &ObsTable,
) -> Option<(Vec<(FelsensteinParams, ProbspaceBranchMatrices)>, usize)> {
    // The 3 distinct generators in [Q(ω0), Q(1), Q(ω2)] order.
    let mut gridq_params: Vec<FelsensteinParams> = Vec::with_capacity(3);
    let mut a = 0usize;
    for &om in &[omega0, 1.0, omega2] {
        let (q, pi) = crate::codon::build_gy94_rate_matrix(om, kappa, codon_freqs, normalize).ok()?;
        a = pi.len();
        gridq_params.push(build_felsenstein_params(h, root, &q, &pi, table).0);
    }
    // One masked params per site-class (0/1/2a/2b).
    let mut class_params: Vec<(FelsensteinParams, ProbspaceBranchMatrices)> = Vec::with_capacity(4);
    for k in 0..4usize {
        let bg_idx = site_class_gridq(k, false);
        let fg_idx = site_class_gridq(k, true);
        let mut merged = gridq_params[bg_idx].clone();
        if fg_idx != bg_idx {
            for (&child, &parent) in &dir.parent {
                if fg_set.contains(&make_branch_key(parent, child)) {
                    merged.log_branch_matrix_per_child[child as usize] = gridq_params[fg_idx].log_branch_matrix_per_child[child as usize].clone();
                }
            }
        }
        let branch = ProbspaceBranchMatrices::from_params(&merged);
        class_params.push((merged, branch));
    }
    Some((class_params, a))
}

/// branch-site-ω per-column masked ω-mixture log-sub — port of the `branchSiteOmegaPrior` subOverride
/// (`Σ_col f_c(z_c)`, the ASSIGNED site-class per column; the mixture is recovered by integrating z out via
/// reassignGibbs).  Resolves z from the coord-key map (resident chain) or a z-array (value gate); absent ⇒ 0.
#[allow(clippy::too_many_arguments)]
fn branch_site_omega_log_sub_h(
    h: &History, kappa: f64, codon_freqs: &[f64], normalize: bool, fg_set: &FxHashSet<BranchKey>,
    omega0: f64, omega2: f64, leaf_names: Option<&FxHashMap<Node, String>>,
    z_map: Option<&FxHashMap<String, usize>>, z_array: Option<&[usize]>, table: &ObsTable,
) -> f64 {
    if h.tree.is_empty() {
        return 0.0;
    }
    if !(omega0 > 0.0) || !(omega2 > 0.0) {
        return f64::NEG_INFINITY; // matches the TS subOverride ω>0 guard
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let msa = build_msa(h, root, &dir, &post);
    let z_classes: Vec<usize> = if let Some(zm) = z_map {
        let canon = canonicalize_tree(&h.tree, root, leaf_names);
        msa.iter().map(|col| *zm.get(&column_coords_key(col, &canon)).unwrap_or(&0)).collect()
    } else if let Some(za) = z_array {
        (0..msa.len()).map(|i| za.get(i).copied().unwrap_or(0)).collect()
    } else {
        vec![0usize; msa.len()]
    };
    let (class_params, a) = match branch_site_build_class_params(h, root, &dir, kappa, codon_freqs, normalize, fg_set, omega0, omega2, table) {
        Some(v) => v,
        None => return f64::NAN,
    };
    let n_nodes = class_params[0].0.n_nodes;
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, a);
    let mut total = 0.0f64;
    for (i, col) in msa.iter().enumerate() {
        let k = z_classes.get(i).copied().unwrap_or(0).min(3);
        let (params, branch) = &class_params[k];
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let present: FxHashSet<Node> = column_nodes.iter().copied().collect();
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    leaf_residues.push((n, seq[pos] as u8));
                }
            }
        }
        let sroot = subtree_root(&present, root, &dir);
        total += column_log_prob_probspace(params, branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
    }
    total
}

/// Value-gate entry (branch-site-ω): the assigned-class masked log-sub for a serialized codon HistoryData +
/// a hand per-column site-class array + fg pairs, vs the TS `branchSiteOmegaPrior` subOverride.  M0-style
/// reductions: all-class-0 == GY94(ω0); all-class-1 == GY94(1).
pub fn branch_site_omega_logsub_from_data(d: &HistoryData, kappa: f64, codon_freqs: &[f64], normalize: bool, fg_pairs: &[(Node, Node)], omega0: f64, omega2: f64, z_classes: &[usize]) -> f64 {
    let fg_set: FxHashSet<BranchKey> = fg_pairs.iter().map(|&(lo, hi)| make_branch_key(lo, hi)).collect();
    branch_site_omega_log_sub_h(&History::from_data(d), kappa, codon_freqs, normalize, &fg_set, omega0, omega2, None, None, Some(z_classes), &ObsTable::default())
}

/// branch-site-ω full-length-4 site-class occupancy counts — port of `siteClassBlockSizes` (build_msa order,
/// coord-key → class, absent ⇒ 0, out-of-range dropped).
fn branch_site_block_sizes(rs: &BranchSiteOmegaResident, h: &History) -> [usize; 4] {
    let mut n = [0usize; 4];
    if h.tree.is_empty() {
        return n;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, rs.leaf_names.as_ref());
    for col in &msa {
        let k = *rs.z_map.get(&column_coords_key(col, &canon)).unwrap_or(&0);
        if k < 4 {
            n[k] += 1;
        }
    }
    n
}

/// branch-site-ω prior — port of `branchSiteOmegaPrior` `logProb`: `logDirichletDensity(w;δ) + Σ_k n_k·ln w_k
/// + logGammaDensity(ω0) + logGammaDensity(ω2)`, with the ω0>0 and ω2≥1 (branch-site test) `−∞` rejects.
/// Order matches TS exactly (Dirichlet, then Σ, then ω0 Gamma, then ω2 Gamma).  `dln`==TS `Util.log`.
fn branch_site_omega_log_prior(rs: &BranchSiteOmegaResident, h: &History) -> f64 {
    if !(rs.omega0 > 0.0) || !rs.omega0.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(rs.omega2 >= 1.0) || !rs.omega2.is_finite() {
        return f64::NEG_INFINITY; // ω2 ≥ 1 (positive-selection semantics of the branch-site test)
    }
    let n = branch_site_block_sizes(rs, h);
    let alpha = vec![rs.delta; 4];
    let mut lp = crate::block_gibbs::log_dirichlet_density(&rs.weights, &alpha);
    for k in 0..4 {
        if n[k] > 0 {
            lp += n[k] as f64 * rs.weights[k].dln();
        }
    }
    lp += crate::block_gibbs::log_gamma_pdf(rs.omega0, rs.omega0_shape, rs.omega0_rate);
    lp += crate::block_gibbs::log_gamma_pdf(rs.omega2, rs.omega2_shape, rs.omega2_rate);
    lp
}

/// branch-site-ω per-site reassignment sweep — port of `BranchSiteReassignGibbsOperator.propose`.  Mutates
/// `rs.z_map`.  TWO-PHASE rng (filter over ALL columns first — no rng at subsample≥1 — then one
/// `draw_categorical_log` per swept col over the 4-class `logW_k = ln w_k + f_c(k)`).  `f_c(k)` = the
/// assigned-class masked column log-prob for site-class k (from `branch_site_build_class_params`).
fn branch_site_reassign_sweep(h: &History, rs: &mut BranchSiteOmegaResident, rng: &mut MersenneTwister, obs_table: &ObsTable) {
    if h.tree.is_empty() {
        return;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, rs.leaf_names.as_ref());
    // PHASE 1 — subsample filter over ALL columns (build_msa order) FIRST (TS `ctx.msa.filter`).
    let swept: Vec<bool> = if rs.subsample >= 1.0 {
        vec![true; msa.len()]
    } else {
        (0..msa.len()).map(|_| rng.random() < rs.subsample).collect()
    };
    let (class_params, a) = match branch_site_build_class_params(h, root, &dir, rs.kappa, &rs.codon_freqs, rs.normalize, &rs.fg_set, rs.omega0, rs.omega2, obs_table) {
        Some(v) => v,
        None => return,
    };
    let n_nodes = class_params[0].0.n_nodes;
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, a);
    let log_w0: Vec<f64> = rs.weights.iter().map(|&w| w.dln()).collect();
    // PHASE 2 — one categorical draw per swept column.
    for (i, col) in msa.iter().enumerate() {
        if !swept[i] {
            continue;
        }
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let present: FxHashSet<Node> = column_nodes.iter().copied().collect();
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    leaf_residues.push((n, seq[pos] as u8));
                }
            }
        }
        let sroot = subtree_root(&present, root, &dir);
        let mut log_w = [0.0f64; 4];
        for (k, kp) in class_params.iter().enumerate() {
            let (params, branch) = kp;
            log_w[k] = log_w0[k] + column_log_prob_probspace(params, branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
        }
        let cell = draw_categorical_log(&log_w, rng);
        rs.z_map.insert(column_coords_key(col, &canon), cell);
    }
}

/// codon-site-ω full-length-G occupancy counts `n_g` — port of `codon-site-omega.ts omegaBlockSizes`.
/// Iterates the columns in build_msa order (== TS `ctx.msa`), resolving each column's grid cell via the
/// resident z-map (coord-key → cell, absent ⇒ 0).  INCLUDES zero-count cells (required for the Dirichlet
/// posterior + the `Σ n_g·ln w_g` prior).  Out-of-range cells (`cell >= G`) are dropped (the TS guard).
fn omega_block_sizes(rs: &SiteOmegaResident, h: &History) -> Vec<usize> {
    let g = rs.grid_omegas.len();
    let mut n = vec![0usize; g];
    if h.tree.is_empty() || g == 0 {
        return n;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, rs.leaf_names.as_ref());
    for col in &msa {
        let cell = *rs.z_map.get(&column_coords_key(col, &canon)).unwrap_or(&0);
        if cell < g {
            n[cell] += 1;
        }
    }
    n
}

/// codon-site-ω prior — port of the `codonSiteOmegaPrior` `logProb`: the Dirichlet(δ) density on the grid
/// weights + the multinomial allocation `Σ_g n_g·ln w_g` (skip `n_g==0`, matching TS).  Uses `dln` (the
/// det-math ln) so it is bit-identical to the TS runner's `Util.log` (det-math-bound).  `log_dirichlet_density`
/// is the GTR-validated `block_gibbs` routine (== TS `logDirichletDensity` bit-for-bit).
fn site_omega_log_prior(rs: &SiteOmegaResident, h: &History) -> f64 {
    let g = rs.grid_omegas.len();
    let n = omega_block_sizes(rs, h);
    let alpha = vec![rs.delta; g];
    let mut lp = crate::block_gibbs::log_dirichlet_density(&rs.weights, &alpha);
    for gi in 0..g {
        if n[gi] > 0 {
            lp += n[gi] as f64 * rs.weights[gi].dln();
        }
    }
    lp
}

/// codon-site-ω per-column reassignment sweep — port of `SiteOmegaReassignGibbsOperator.propose`.  Mutates
/// `rs.z_map` in place (== TS `assign = readOmegaClass(extra)` then `.set` swept columns; unswept columns
/// keep their current cell).  Two-PHASE rng order (bit-critical): PHASE 1 the subsample filter draws over
/// ALL columns in build_msa order FIRST (NO rng at `subsample >= 1` — TS `||` short-circuits), PHASE 2 one
/// categorical `draw_categorical_log` per SWEPT column (`logW_g = ln w_g + f_c(g)`, the exact full conditional
/// `p(z_c=g) ∝ w_g·f_c(g)`).  `f_c(g)` = per-column per-cell Felsenstein log-prob over the GY94 ω-grid.
fn site_omega_reassign_sweep(h: &History, rs: &mut SiteOmegaResident, rng: &mut MersenneTwister, obs_table: &ObsTable) {
    if h.tree.is_empty() || rs.grid_omegas.is_empty() {
        return;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, rs.leaf_names.as_ref());
    // PHASE 1 — subsample filter over ALL columns (build_msa order) FIRST, exactly as TS `ctx.msa.filter`.
    let swept: Vec<bool> = if rs.subsample >= 1.0 {
        vec![true; msa.len()] // subsample≥1 ⇒ TS `||` short-circuits ⇒ NO filter rng, sweep = all columns
    } else {
        (0..msa.len()).map(|_| rng.random() < rs.subsample).collect() // 1 rng/col over ALL columns
    };
    // One Felsenstein-params set per grid cell (== site_omega_log_sub_h / the TS ColumnLLCache).  Threads the
    // RESIDENT obs-table (IUPAC/ambiguity CSR) so the per-cell leaf CLVs match the SubFactor::SiteOmega peel.
    let mut grids = Vec::with_capacity(rs.grid_omegas.len());
    let mut a = 0usize;
    for &om in &rs.grid_omegas {
        let (q, pi) = match crate::codon::build_gy94_rate_matrix(om, rs.kappa, &rs.codon_freqs, rs.normalize) {
            Ok(v) => v,
            Err(_) => return, // matches site_omega_log_sub_h's NaN guard path (unreachable at a valid grid)
        };
        a = pi.len();
        grids.push(build_felsenstein_params(h, root, &q, &pi, obs_table));
    }
    let n_nodes = grids[0].0.n_nodes;
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, a);
    let log_w0: Vec<f64> = rs.weights.iter().map(|&w| w.dln()).collect();
    let g_count = rs.grid_omegas.len();
    // PHASE 2 — one categorical draw per swept column (build_msa order).
    for (i, col) in msa.iter().enumerate() {
        if !swept[i] {
            continue;
        }
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let present: FxHashSet<Node> = column_nodes.iter().copied().collect();
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    leaf_residues.push((n, seq[pos] as u8));
                }
            }
        }
        let sroot = subtree_root(&present, root, &dir);
        let mut log_w = vec![0.0f64; g_count];
        for (g, gp) in grids.iter().enumerate() {
            let (params, branch) = gp;
            log_w[g] = log_w0[g] + column_log_prob_probspace(params, branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
        }
        let cell = draw_categorical_log(&log_w, rng);
        rs.z_map.insert(column_coords_key(col, &canon), cell);
    }
}

/// Categorical draw from LOG-weights — port of `codon-site-omega.ts drawCategoricalLog` (the
/// reassign-Gibbs full-conditional sampler; the #1 rng-desync risk for codon-site-ω).  Normalise via
/// `log_sum_exp`, then subtract each probability from ONE uniform draw, returning the first index whose
/// running remainder is `<= 0` (NON-STRICT — DISTINCT from `triad_traceback`'s subtract-from-`r` STRICT-`<`;
/// do NOT reuse that), last-index fallback.  EXACTLY ONE rng draw (even at G=1: `u=rng(); u-=exp(0)=1<0`
/// ⇒ returns 0, draw still consumed) so the per-column sweep stays in MT19937 lockstep with TS.
fn draw_categorical_log(log_w: &[f64], rng: &mut MersenneTwister) -> usize {
    let z = crate::math::log_sum_exp(log_w);
    let mut u = rng.random();
    for (i, &lw) in log_w.iter().enumerate() {
        u -= (lw - z).dexp();
        if u <= 0.0 {
            return i;
        }
    }
    log_w.len() - 1
}

/// Value-gate entry (MutSel Inc-a): the MutSel substitution-factor override score = the ordinary
/// per-column Felsenstein over the 61-codon MutSel generator (built from the length-20 AA `fitness` +
/// κ + `nuc_freqs`), for a bit-identity check vs the TS `mutSelPrior` `subOverride` (`computeLogSub`).
/// Same 61-codon alphabet as GY94 (no compound alphabet ⇒ the default per-state broadcast obs table).
pub fn mutsel_logsub_from_data(d: &HistoryData, fitness: &[f64], kappa: f64, nuc_freqs: &[f64], normalize: bool, codon_mode: bool) -> f64 {
    let built = if codon_mode {
        crate::codon::build_mutsel_rate_matrix_codon(fitness, kappa, nuc_freqs, normalize)
    } else {
        crate::codon::build_mutsel_rate_matrix(fitness, kappa, nuc_freqs, normalize)
    };
    match built {
        Ok((q, pi)) => log_sub_history_mix(&History::from_data(d), &q, &pi, MixtureCfg::trivial(), &ObsTable::default()),
        Err(_) => f64::NAN,
    }
}

/// MutSel-sites per-column profile-mixture log-sub — the mutation-selection sibling of
/// `site_omega_log_sub_h`: `Σ_col ColumnLogProb(col | Q(F^{(z_col)}))` over the K SAMPLED AA fitness profiles
/// (each `Q(F^{(k)}) = build_mutsel_rate_matrix(profiles[k], κ, φ, normalize)`, one 61-codon generator per
/// class).  z per column resolved via the coord-key z-map (canonicalized with `leaf_names`) or a z-array.
#[allow(clippy::too_many_arguments)]
fn mutsel_sites_log_sub_h(
    h: &History, profiles: &[Vec<f64>], kappa: f64, nuc_freqs: &[f64], normalize: bool,
    leaf_names: Option<&FxHashMap<Node, String>>, z_map: Option<&FxHashMap<String, usize>>, z_array: Option<&[usize]>,
    table: &ObsTable,
) -> f64 {
    if h.tree.is_empty() || profiles.is_empty() {
        return 0.0;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let msa = build_msa(h, root, &dir, &post);
    let z_classes: Vec<usize> = if let Some(zm) = z_map {
        let canon = canonicalize_tree(&h.tree, root, leaf_names);
        msa.iter().map(|col| *zm.get(&column_coords_key(col, &canon)).unwrap_or(&0)).collect()
    } else if let Some(za) = z_array {
        (0..msa.len()).map(|i| za.get(i).copied().unwrap_or(0)).collect()
    } else {
        vec![0usize; msa.len()]
    };
    // One Felsenstein-params set per profile (the TS ColumnLLCache; all classes share n_nodes + A).
    let mut grids = Vec::with_capacity(profiles.len());
    let mut a = 0usize;
    for prof in profiles {
        let (q, pi) = match crate::codon::build_mutsel_rate_matrix(prof, kappa, nuc_freqs, normalize) {
            Ok(v) => v,
            Err(_) => return f64::NAN,
        };
        a = pi.len();
        grids.push(build_felsenstein_params(h, root, &q, &pi, table));
    }
    let n_nodes = grids[0].0.n_nodes;
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, a);
    let mut total = 0.0f64;
    for (i, col) in msa.iter().enumerate() {
        let g = z_classes.get(i).copied().unwrap_or(0).min(grids.len() - 1);
        let (params, branch) = &grids[g];
        let present: FxHashSet<Node> = col.iter().map(|&(n, _)| n).collect();
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    leaf_residues.push((n, seq[pos] as u8));
                }
            }
        }
        let sroot = subtree_root(&present, root, &dir);
        total += column_log_prob_probspace(params, branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
    }
    total
}

/// Value-gate entry (MutSel-sites): the profile-mixture log-sub reading a per-column z-array (the z-array path
/// == the resident z-map path == TS subOverride), for a bit-identity reduction check.  Absent columns ⇒ 0.
pub fn mutsel_sites_logsub_from_data(d: &HistoryData, profiles: &[Vec<f64>], kappa: f64, nuc_freqs: &[f64], normalize: bool, z_classes: &[usize]) -> f64 {
    mutsel_sites_log_sub_h(&History::from_data(d), profiles, kappa, nuc_freqs, normalize, None, None, Some(z_classes), &ObsTable::default())
}

/// FULL-length-K occupancy counts (INCLUDING zero-count classes — for the conjugate Dirichlet posterior + the
/// multinomial allocation prior).  Port of `mutselBlockSizes` (build_msa order, z-map + canon).
fn mutsel_sites_block_sizes(rs: &MutSelSitesResident, h: &History) -> Vec<usize> {
    let k = rs.k();
    let mut n = vec![0usize; k];
    if h.tree.is_empty() || k == 0 {
        return n;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, rs.leaf_names.as_ref());
    for col in &msa {
        let cell = *rs.z_map.get(&column_coords_key(col, &canon)).unwrap_or(&0);
        if cell < k {
            n[cell] += 1;
        }
    }
    n
}

/// MutSel-sites prior — port of `mutSelSitesPrior.logProb`: `logDirichlet(w;δ) + Σ_k n_k·ln w_k (skip 0) +
/// Σ_k Σ_{free a} logN(F_k[a];0,sd)` in EXACTLY that order (Dirichlet, then allocation over k, then fitness
/// over k then free-index order — the FP order is bit-critical).
fn mutsel_sites_log_prior(rs: &MutSelSitesResident, h: &History) -> f64 {
    let k = rs.k();
    let n = mutsel_sites_block_sizes(rs, h);
    let alpha = vec![rs.delta; k];
    let mut lp = crate::block_gibbs::log_dirichlet_density(&rs.weights, &alpha);
    for ki in 0..k {
        if n[ki] > 0 {
            lp += n[ki] as f64 * rs.weights[ki].dln();
        }
    }
    for ki in 0..k {
        for &a in &rs.free_indices {
            lp += mutsel_log_normal_zero_mean(rs.profiles[ki][a], rs.fitness_prior_sd);
        }
    }
    lp
}

/// MutSel-sites per-column reassignment sweep — port of `MutSelSitesReassignGibbsOperator.propose`.  Sweeps
/// EVERY column (NO subsample — unlike codon-site-ω), one `draw_categorical_log` per column in build_msa
/// order (`logW_k = ln w_k + f_c(k)`, the exact full conditional `p(z_c=k) ∝ w_k·f_c(k)`).  `f_c(k)` = the
/// per-column per-class Felsenstein log-prob over the K MutSel generators.  Mutates `rs.z_map` in place.
fn mutsel_sites_reassign_sweep(h: &History, rs: &mut MutSelSitesResident, rng: &mut MersenneTwister, obs_table: &ObsTable) {
    if h.tree.is_empty() || rs.profiles.is_empty() {
        return;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, rs.leaf_names.as_ref());
    let mut grids = Vec::with_capacity(rs.profiles.len());
    let mut a = 0usize;
    for prof in &rs.profiles {
        let (q, pi) = match crate::codon::build_mutsel_rate_matrix(prof, rs.kappa, &rs.nuc_freqs, rs.normalize) {
            Ok(v) => v,
            Err(_) => return,
        };
        a = pi.len();
        grids.push(build_felsenstein_params(h, root, &q, &pi, obs_table));
    }
    let n_nodes = grids[0].0.n_nodes;
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, a);
    let log_w0: Vec<f64> = rs.weights.iter().map(|&w| w.dln()).collect();
    let k_count = rs.profiles.len();
    for col in msa.iter() {
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let present: FxHashSet<Node> = column_nodes.iter().copied().collect();
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    leaf_residues.push((n, seq[pos] as u8));
                }
            }
        }
        let sroot = subtree_root(&present, root, &dir);
        let mut log_w = vec![0.0f64; k_count];
        for (ki, gp) in grids.iter().enumerate() {
            let (params, branch) = gp;
            log_w[ki] = log_w0[ki] + column_log_prob_probspace(params, branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
        }
        let cell = draw_categorical_log(&log_w, rng);
        rs.z_map.insert(column_coords_key(col, &canon), cell);
    }
}

// ============================================================================
// CAT (PhyloBayes DP site-profile mixture) — likelihood + prior + moves.  Port of
// ts/cluster/cat.ts + cat-moves.ts.  The class generator is the F81/Poisson Q (CAT-Poisson)
// or the shared-ρ GTR Q (CAT-GTR), both via block_gibbs::build_gtr_q.
// ============================================================================

/// A CAT class's generator from its profile π^(c) and (optional) shared exchangeabilities ρ — port of
/// `buildCatClassQ`: CAT-Poisson (ρ=None) uses uniform exchangeabilities (all 1) ⇒ F81 `Q_ij=π_j`; CAT-GTR
/// uses `Q_ij=ρ_ij·π_j`.  Both are `block_gibbs::build_gtr_q(exch, π, normalize)` (unit-rate normalised),
/// the SAME call TS makes, so CAT-Poisson is bit-identical to `buildF81PoissonQ`.  Returns the row-major q
/// (the stationary is π itself).
fn build_cat_class_q(pi: &[f64], rho: Option<&[f64]>, normalize: bool) -> Vec<f64> {
    match rho {
        None => {
            let a = pi.len();
            let exch = vec![1.0f64; a * (a - 1) / 2];
            crate::block_gibbs::build_gtr_q(&exch, pi, normalize)
        }
        Some(r) => crate::block_gibbs::build_gtr_q(r, pi, normalize),
    }
}

/// ρ/Σρ — the scale-free normalisation of the shared CAT-GTR exchangeabilities (port of `normaliseSimplex`).
fn cat_normalise_simplex(v: &[f64]) -> Vec<f64> {
    let s: f64 = v.iter().sum();
    v.iter().map(|&x| x / s).collect()
}

/// The Ewens/CRP density over class occupancies — port of `cap2-crp.ts crpLogDensity`:
/// `logΓ(α) + K·ln(α) + Σ_c logΓ(s_c) − logΓ(α+M)`.  `block_sizes` is passed SORTED ascending (the TS
/// canonical f64-summation order); `crate::gamma::log_gamma` is the +Γ-validated Lanczos logΓ (== TS logGamma).
fn crp_log_density(block_sizes: &[usize], alpha: f64) -> f64 {
    let mut m = 0usize;
    let mut block_term = 0.0f64;
    for &s in block_sizes {
        m += s;
        block_term += crate::gamma::log_gamma(s as f64);
    }
    crate::gamma::log_gamma(alpha) + (block_sizes.len() as f64) * alpha.dln() + block_term - crate::gamma::log_gamma(alpha + m as f64)
}

/// Per-column CAT profile-mixture log-sub — the DP sibling of `site_omega_log_sub_h`: `Σ_col
/// ColumnLogProb(col | Q^(z_col))` over the K class profiles (`Q^(c)=build_cat_class_q(profiles[c],ρ)`).
/// An empty profile list (or a z beyond K) falls back to `base_eqm` (class 0 = base π — the sampleInitial
/// no-op state).  z per column resolved via the coord-key z-map (+canon) or a z-array.
#[allow(clippy::too_many_arguments)]
fn cat_log_sub_h(
    h: &History, profiles: &[Vec<f64>], base_eqm: &[f64], rho: Option<&[f64]>, normalize: bool,
    leaf_names: Option<&FxHashMap<Node, String>>, z_map: Option<&FxHashMap<String, usize>>, z_array: Option<&[usize]>,
    table: &ObsTable,
) -> f64 {
    if h.tree.is_empty() {
        return 0.0;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let msa = build_msa(h, root, &dir, &post);
    let z_classes: Vec<usize> = if let Some(zm) = z_map {
        let canon = canonicalize_tree(&h.tree, root, leaf_names);
        msa.iter().map(|col| *zm.get(&column_coords_key(col, &canon)).unwrap_or(&0)).collect()
    } else if let Some(za) = z_array {
        (0..msa.len()).map(|i| za.get(i).copied().unwrap_or(0)).collect()
    } else {
        vec![0usize; msa.len()]
    };
    // One Felsenstein-params set per class in 0..K (stored states have contiguous occupied classes 0..K-1;
    // class 0 falls back to base_eqm when profiles is empty — the sampleInitial no-op).
    let k = profiles.len().max(1);
    let mut grids = Vec::with_capacity(k);
    let mut a = 0usize;
    for c in 0..k {
        let pi: &[f64] = profiles.get(c).map(|p| p.as_slice()).unwrap_or(base_eqm);
        let q = build_cat_class_q(pi, rho, normalize);
        a = pi.len();
        grids.push(build_felsenstein_params(h, root, &q, pi, table));
    }
    let n_nodes = grids[0].0.n_nodes;
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, a);
    let mut total = 0.0f64;
    for (i, col) in msa.iter().enumerate() {
        let g = z_classes.get(i).copied().unwrap_or(0).min(grids.len() - 1);
        let (params, branch) = &grids[g];
        let present: FxHashSet<Node> = col.iter().map(|&(n, _)| n).collect();
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    leaf_residues.push((n, seq[pos] as u8));
                }
            }
        }
        let sroot = subtree_root(&present, root, &dir);
        total += column_log_prob_probspace(params, branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
    }
    total
}

/// Value-gate entry (CAT): the per-column profile-mixture log-sub reading a per-column z-array, for a
/// bit-identity reduction check (K=1 base-π == base computeLogSub; genuine mix).  Absent columns ⇒ 0.
pub fn cat_logsub_from_data(d: &HistoryData, profiles: &[Vec<f64>], base_eqm: &[f64], rho: Option<&[f64]>, normalize: bool, z_classes: &[usize]) -> f64 {
    cat_log_sub_h(&History::from_data(d), profiles, base_eqm, rho, normalize, None, None, Some(z_classes), &ObsTable::default())
}

/// The per-class occupancy over the current MSA columns — the counts of class-ids that APPEAR (TS
/// `catBlockSizes` = the Map value multiset), collected in ascending class-id order.  Returns the raw
/// counts (the caller sorts ascending for the CRP's canonical summation order).
fn cat_block_sizes(rs: &CatResident, h: &History) -> Vec<usize> {
    if h.tree.is_empty() {
        return Vec::new();
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, rs.leaf_names.as_ref());
    let mut counts: std::collections::BTreeMap<usize, usize> = std::collections::BTreeMap::new();
    for col in &msa {
        let cid = *rs.z_map.get(&column_coords_key(col, &canon)).unwrap_or(&0);
        *counts.entry(cid).or_insert(0) += 1;
    }
    counts.into_values().collect()
}

/// The set of occupied class-ids (appearing over the current MSA columns), ascending.
fn cat_occupied_classes(rs: &CatResident, h: &History) -> Vec<usize> {
    if h.tree.is_empty() {
        return Vec::new();
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, rs.leaf_names.as_ref());
    let mut set: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    for col in &msa {
        set.insert(*rs.z_map.get(&column_coords_key(col, &canon)).unwrap_or(&0));
    }
    set.into_iter().collect()
}

/// Occupied class-ids in FIRST-APPEARANCE order over the build_msa columns — the TS `[...new Set(ctx.msa.map(
/// classOf))]` Set-insertion order the profileSlide class-pick `rng`-indexes (NOT ascending; content-derived
/// + deterministic given the state, since build_msa order is canonical).  The pick must match this order
/// bit-for-bit or the Dirichlet-RW lands on a different class.
fn cat_occupied_first_appearance(rs: &CatResident, h: &History) -> Vec<usize> {
    if h.tree.is_empty() {
        return Vec::new();
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, rs.leaf_names.as_ref());
    let mut seen: FxHashSet<usize> = FxHashSet::default();
    let mut out: Vec<usize> = Vec::new();
    for col in &msa {
        let cid = *rs.z_map.get(&column_coords_key(col, &canon)).unwrap_or(&0);
        if seen.insert(cid) {
            out.push(cid);
        }
    }
    out
}

/// The per-class occupancy counts in FIRST-APPEARANCE class-id order over build_msa — the EXACT
/// `catBlockSizes` = `[...counts.values()]` order the α-slice's internal Ewens density sums over (TS does
/// NOT sort here, UNLIKE `cat_log_prior` which sorts).  The order changes the crp's f64 summation ⇒ it must
/// match TS bit-for-bit or the slice-sampler's `g(x) >= logy` comparisons can flip.
fn cat_block_sizes_first_appearance(rs: &CatResident, h: &History) -> Vec<usize> {
    if h.tree.is_empty() {
        return Vec::new();
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, rs.leaf_names.as_ref());
    // Insertion-ordered map: first-appearance class-id → count (TS `new Map()` value order).
    let mut idx: FxHashMap<usize, usize> = FxHashMap::default();
    let mut counts: Vec<usize> = Vec::new();
    for col in &msa {
        let cid = *rs.z_map.get(&column_coords_key(col, &canon)).unwrap_or(&0);
        match idx.get(&cid) {
            Some(&i) => counts[i] += 1,
            None => { idx.insert(cid, counts.len()); counts.push(1); }
        }
    }
    counts
}

/// Exp(1) draw as `−ln(U)` with U pinned off 0 by `Number.MIN_VALUE` (the smallest positive SUBNORMAL,
/// `f64::from_bits(1)` = 5e-324, NOT `f64::MIN_POSITIVE`) — byte-identical to TS `slice.ts exponential1`.
fn slice_exponential1(rng: &mut MersenneTwister) -> f64 {
    let u = rng.random();
    -(if u > 0.0 { u } else { f64::from_bits(1) }).dln()
}

/// Neal stepping-out (port of `slice.ts stepOut`), for the UNBOUNDED CAT α-slice sheet (`lower=-∞`,
/// `upper=+∞`, so the clamps never fire — kept for fidelity).  `m>1` ⇒ the J/K split-budget form; the
/// expansions consume `g` evals but NO rng, so the rng cost is exactly 2 draws (the L offset + the J split).
fn slice_step_out<F: Fn(f64) -> f64>(g: &F, x0: f64, logy: f64, w: f64, m: i64, lower: f64, upper: f64, rng: &mut MersenneTwister) -> (f64, f64) {
    let mut l = x0 - rng.random() * w;
    let mut r = l + w;
    if l < lower { l = lower; }
    if r > upper { r = upper; }
    if m > 1 {
        let mut j = (rng.random() * (m as f64 + 1.0)).floor() as i64; // uniform_int(0, m)
        let mut k = m - j;
        while j > 0 && l > lower && g(l) > logy { l -= w; if l < lower { l = lower; } j -= 1; }
        while k > 0 && r < upper && g(r) > logy { r += w; if r > upper { r = upper; } k -= 1; }
    } else {
        while l > lower && g(l) > logy { l -= w; if l < lower { l = lower; } }
        while r < upper && g(r) > logy { r += w; if r > upper { r = upper; } }
    }
    (l, r)
}

/// Univariate slice sample (port of `slice.ts sliceSample`) on the UNBOUNDED sheet (`-∞,∞`): level
/// `y=g(x0)−Exp(1)`, step out, then sample-and-shrink toward `x0` until inside the slice.  Gibbs (the caller
/// adopts with no Hastings ratio).  rng: 1 (level) + 2 (stepOut) + 1 per shrink iteration (until accept).
fn slice_sample<F: Fn(f64) -> f64>(g: &F, x0: f64, w: f64, m: i64, rng: &mut MersenneTwister) -> f64 {
    let logy = g(x0) - slice_exponential1(rng);
    let (mut l, mut r) = slice_step_out(g, x0, logy, w, m, f64::NEG_INFINITY, f64::INFINITY, rng);
    for _ in 0..200 {
        let x1 = l + rng.random() * (r - l);
        if g(x1) >= logy {
            return x1;
        }
        if x1 < x0 { l = x1; } else { r = x1; }
    }
    x0
}

/// CAT prior — port of `catPoissonPrior.logProb`: `crpLogDensity(sorted block sizes, α) + Σ_{occupied c
/// ascending} logDirichlet(π^(c); a_π·1) + logGamma(α; shape, rate) [+ (CAT-GTR) logDirichlet(ρ/Σρ; a_ρ·1)]`,
/// in EXACTLY that accumulation order (the FP order is bit-critical).
fn cat_log_prior(rs: &CatResident, h: &History) -> f64 {
    let a = rs.base_eqm.len();
    let mut block_sizes = cat_block_sizes(rs, h);
    block_sizes.sort_unstable();
    let mut lp = crp_log_density(&block_sizes, rs.alpha_z);
    let a_vec = vec![rs.a_pi; a];
    for cid in cat_occupied_classes(rs, h) {
        let pi: &[f64] = rs.profiles.get(cid).map(|p| p.as_slice()).unwrap_or(&rs.base_eqm);
        lp += crate::block_gibbs::log_dirichlet_density(pi, &a_vec);
    }
    lp += crate::block_gibbs::log_gamma_pdf(rs.alpha_z, rs.alpha_shape, rs.alpha_rate);
    if let Some(rho) = rs.rho.as_ref() {
        let n_exch = a * (a - 1) / 2;
        lp += crate::block_gibbs::log_dirichlet_density(&cat_normalise_simplex(rho), &vec![rs.a_rho; n_exch]);
    }
    lp
}

/// The CAT site-reassignment Gibbs sweep (Neal Algorithm 8) — port of `CatReassignGibbsOperator.propose`.
/// GROWABLE-K DP reassignment: remove each swept column from its class, weight the occupied classes (n_c·
/// f_c) + `m` auxiliary profiles (`α/m`·f_aux) drawn from `G_0=Dir(a_π)` — a singleton's vacated π is REUSED
/// as auxiliary 1 (the Neal-8 exact-Gibbs trick) — draw a class, then renumber the occupied classes to a
/// contiguous 0..K-1.  Mutates `rs.z_map` + `rs.profiles`.  BIT-CRITICAL rng order per swept column: (m or
/// m-1) `sample_dirichlet` (each A gamma draws; the reused-singleton aux consumes NONE) THEN one
/// `draw_categorical_log`.  Candidate list order = occupied classes ASCENDING class-id then the auxiliaries
/// (reused-singleton first if any, then fresh) — the drawCategoricalLog index maps by that order.  PHASE-1
/// subsample filter (subsample≥1 ⇒ all columns, NO rng; else 1 rng/col over ALL columns) precedes the sweep.
fn cat_reassign_sweep(h: &History, rs: &mut CatResident, rng: &mut MersenneTwister, obs_table: &ObsTable) {
    if h.tree.is_empty() {
        return;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, rs.leaf_names.as_ref());
    let a = rs.base_eqm.len();
    let alpha_z = rs.alpha_z;
    let m = rs.aux_classes;
    let rho = rs.rho.clone();
    // Working assignment (coord-key → class-id, growable) + profiles (class-id → π).
    let mut assign: FxHashMap<String, usize> = rs.z_map.clone();
    let mut profiles: FxHashMap<usize, Vec<f64>> = FxHashMap::default();
    for (c, p) in rs.profiles.iter().enumerate() {
        profiles.insert(c, p.clone());
    }
    if profiles.is_empty() {
        profiles.insert(0, rs.base_eqm.clone());
    }
    // Per-column coord keys + peel data (build_msa order); the columns are static across the sweep.
    let col_keys: Vec<String> = msa.iter().map(|col| column_coords_key(col, &canon)).collect();
    let col_data: Vec<(Vec<Node>, Vec<(Node, u8)>, Node)> = msa
        .iter()
        .map(|col| {
            let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
            let present: FxHashSet<Node> = column_nodes.iter().copied().collect();
            let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
            for &(n, pos) in col {
                if let Some(seq) = h.seqs.get(&n) {
                    if pos < seq.len() {
                        leaf_residues.push((n, seq[pos] as u8));
                    }
                }
            }
            let sroot = subtree_root(&present, root, &dir);
            (column_nodes, leaf_residues, sroot)
        })
        .collect();
    // Occupancy over columns (BTreeMap ⇒ ascending class-id iteration = the canonical candidate order).
    let mut occ: std::collections::BTreeMap<usize, i64> = std::collections::BTreeMap::new();
    for key in &col_keys {
        let c = assign.get(key).copied().unwrap_or(0);
        *occ.entry(c).or_insert(0) += 1;
    }
    // A prefels cache (a class's π is static once created ⇒ built once); scratch sized from any prefels.
    let mut prefels_cache: FxHashMap<usize, (crate::felsenstein::FelsensteinParams, ProbspaceBranchMatrices)> = FxHashMap::default();
    let seed_q = build_cat_class_q(&rs.base_eqm, rho.as_deref(), rs.normalize);
    let seed_pf = build_felsenstein_params(h, root, &seed_q, &rs.base_eqm, obs_table);
    let n_nodes = seed_pf.0.n_nodes;
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, a);
    let mut next_id = profiles.keys().copied().max().unwrap_or(0) + 1;
    // PHASE 1 — the subsample filter over ALL columns FIRST (build_msa order), exactly as TS `ctx.msa.filter`.
    let swept: Vec<bool> = if rs.subsample >= 1.0 {
        vec![true; msa.len()]
    } else {
        (0..msa.len()).map(|_| rng.random() < rs.subsample).collect()
    };
    for i in 0..msa.len() {
        if !swept[i] {
            continue;
        }
        let key = &col_keys[i];
        let ci = assign.get(key).copied().unwrap_or(0);
        let remaining = occ.get(&ci).copied().unwrap_or(1) - 1;
        occ.insert(ci, remaining);
        let was_singleton = remaining == 0;
        let (nodes, residues, sroot) = &col_data[i];
        // Candidate weights: occupied classes (n_c·f_c) in ASCENDING class-id order.
        let mut log_w: Vec<f64> = Vec::new();
        let mut cand_id: Vec<Option<usize>> = Vec::new();
        let mut cand_pi: Vec<Vec<f64>> = Vec::new();
        let occ_asc: Vec<(usize, i64)> = occ.iter().map(|(&c, &n)| (c, n)).collect();
        for (c, n) in occ_asc {
            if n <= 0 {
                continue;
            }
            let pf = prefels_cache.entry(c).or_insert_with(|| {
                let q = build_cat_class_q(&profiles[&c], rho.as_deref(), rs.normalize);
                build_felsenstein_params(h, root, &q, &profiles[&c], obs_table)
            });
            let ll = column_log_prob_probspace(&pf.0, &pf.1, nodes, residues, *sroot, &mut scratch);
            log_w.push((n as f64).dln() + ll);
            cand_id.push(Some(c));
            cand_pi.push(profiles[&c].clone());
        }
        // Auxiliaries: reuse the vacated singleton's π as aux 1 (Neal-8), else all m fresh from G_0.
        let a_vec = vec![rs.a_pi; a];
        let mut aux_pis: Vec<Vec<f64>> = Vec::new();
        if was_singleton {
            aux_pis.push(profiles[&ci].clone());
        }
        while aux_pis.len() < m {
            aux_pis.push(crate::block_gibbs::sample_dirichlet(&a_vec, rng));
        }
        for pi in &aux_pis {
            let q = build_cat_class_q(pi, rho.as_deref(), rs.normalize);
            let pf = build_felsenstein_params(h, root, &q, pi, obs_table);
            let ll = column_log_prob_probspace(&pf.0, &pf.1, nodes, residues, *sroot, &mut scratch);
            log_w.push((alpha_z / m as f64).dln() + ll);
            cand_id.push(None);
            cand_pi.push(pi.clone());
        }
        // Draw + commit.
        let k = draw_categorical_log(&log_w, rng);
        if was_singleton {
            occ.remove(&ci);
            profiles.remove(&ci);
            prefels_cache.remove(&ci);
        }
        match cand_id[k] {
            Some(c) => {
                assign.insert(key.clone(), c);
                *occ.entry(c).or_insert(0) += 1;
            }
            None => {
                let new_id = next_id;
                next_id += 1;
                profiles.insert(new_id, cand_pi[k].clone());
                occ.insert(new_id, 1);
                assign.insert(key.clone(), new_id);
            }
        }
    }
    // Renumber occupied classes to contiguous 0..K-1, ASCENDING old-id (content-derived ⇒ reproducible).
    let occupied: Vec<usize> = occ.iter().filter(|(_, &n)| n > 0).map(|(&c, _)| c).collect(); // BTreeMap ⇒ ascending
    let mut relabel: FxHashMap<usize, usize> = FxHashMap::default();
    for (idx, &c) in occupied.iter().enumerate() {
        relabel.insert(c, idx);
    }
    let mut new_z: FxHashMap<String, usize> = FxHashMap::default();
    for key in &col_keys {
        let c = assign.get(key).copied().unwrap_or(0);
        new_z.insert(key.clone(), *relabel.get(&c).unwrap());
    }
    let new_profiles: Vec<Vec<f64>> = occupied.iter().map(|c| profiles[c].clone()).collect();
    rs.z_map = new_z;
    rs.profiles = new_profiles;
}

// ============================================================================
// Partitions (F2.6 given-label per-column category) — likelihood + prior + moves.  Port of
// ts/substmodels/partition-rate.ts.  Per-column dispatch by a FIXED label to the category's generator
// (base Q [linked-rate] or Q_k=build_gtr_q(ρ_k,π_k) [unlinked-gtr]) with branch lengths SCALED by
// r_k=q_k/p_k (the TS branch-length-scaling choice ⇒ exp(Q·r_k·b), reusing the base eigendecomp).
// ============================================================================

/// Partitioned per-column log-sub — port of `partitionedLogSub` / `partitionedUnlinkedLogSub`.  One prefels
/// per DISTINCT category (built lazily from a branch-length-SCALED History clone; linked ⇒ the base Q,
/// unlinked ⇒ the category's own GTR).  `labels[j]` is the category of the j-th build_msa column (fixed-align
/// ⇒ stable order == TS BuildMSA).
fn partition_log_sub_h(h: &History, rs: &PartitionResident, table: &ObsTable) -> f64 {
    if h.tree.is_empty() || rs.p.is_empty() {
        return 0.0;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let msa = build_msa(h, root, &dir, &post);
    let a = rs.base_pi.len();
    let k_count = rs.k();
    let rates: Vec<f64> = (0..k_count).map(|k| rs.q[k] / rs.p[k]).collect();
    // One prefels per DISTINCT category (built lazily from the r_k-scaled branch lengths).
    let mut prefels_by_cat: FxHashMap<usize, (crate::felsenstein::FelsensteinParams, ProbspaceBranchMatrices)> = FxHashMap::default();
    // scratch sized from the base generator (n_nodes is topology-derived, class-independent).
    let seed = build_felsenstein_params(h, root, &rs.base_q, &rs.base_pi, table);
    let n_nodes = seed.0.n_nodes;
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, a);
    let mut total = 0.0f64;
    for (j, col) in msa.iter().enumerate() {
        let k = rs.labels.get(j).copied().unwrap_or(0);
        if !prefels_by_cat.contains_key(&k) {
            // Scale the branch lengths by r_k (a fresh History clone; reuses the base eigendecomp path).
            let mut hs = h.clone();
            for v in hs.branch_length.values_mut() {
                *v *= rates[k];
            }
            let (q, pi): (Vec<f64>, Vec<f64>) = if rs.unlinked {
                (crate::block_gibbs::build_gtr_q(&rs.exch[k], &rs.freqs[k], rs.normalize), rs.freqs[k].clone())
            } else {
                (rs.base_q.clone(), rs.base_pi.clone())
            };
            prefels_by_cat.insert(k, build_felsenstein_params(&hs, root, &q, &pi, table));
        }
        let (params, branch) = &prefels_by_cat[&k];
        let present: FxHashSet<Node> = col.iter().map(|&(n, _)| n).collect();
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    leaf_residues.push((n, seq[pos] as u8));
                }
            }
        }
        let sroot = subtree_root(&present, root, &dir);
        total += column_log_prob_probspace(params, branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
    }
    total
}

/// Partition prior — port of `partitionRatePrior.logProb`: `logDirichlet(q;δ) [+ (unlinked) Σ_k
/// logDirichlet(π_k;a_freq) + logDirichlet(ρ_k/Σρ_k;a_exch)]`, in exactly that order.  No history dependence
/// (p/labels are fixed) ⇒ takes only the resident.
fn partition_log_prior(rs: &PartitionResident) -> f64 {
    let k = rs.k();
    let mut lp = crate::block_gibbs::log_dirichlet_density(&rs.q, &vec![rs.delta; k]);
    if rs.unlinked {
        let a = rs.base_pi.len();
        let n_exch = a * (a - 1) / 2;
        for ki in 0..k {
            lp += crate::block_gibbs::log_dirichlet_density(&rs.freqs[ki], &vec![rs.a_freq; a]);
            lp += crate::block_gibbs::log_dirichlet_density(&cat_normalise_simplex(&rs.exch[ki]), &vec![rs.a_exch; n_exch]);
        }
    }
    lp
}

/// Value-gate entry (partitions): the partitioned log-sub for a serialized HistoryData + a hand-built
/// PartitionResident, for a bit-identity reduction check (linked q=p ⇒ r=1 ⇒ == base computeLogSub).
pub fn partition_logsub_from_data(d: &HistoryData, rs: &PartitionResident) -> f64 {
    partition_log_sub_h(&History::from_data(d), rs, &ObsTable::default())
}

// ============================================================================
// C-mixture (immutable site-class PROFILE mixture, LG+C) — likelihood + prior + block-Gibbs moves.  Port of
// ts/substmodels/cmixture.ts.  Scored via the profile-mixture augmented peel (per-class Q_c=ρ·π^c, per-class
// π^c root), == TS computeLogSub on the folded BlockyRateMatrix.
// ============================================================================

/// C-mixture profile-mixture log-sub — port of `computeLogSub(BlockyRateMatrix)` for the folded C-mixture
/// `sub`: `Σ_col log Σ_c w_c·f_c(col)` over the C class generators (the C-block augmented peel, marginalised
/// per column).
fn cmixture_log_sub_h(h: &History, rs: &CMixtureResident, table: &ObsTable) -> f64 {
    if h.tree.is_empty() || rs.weights.is_empty() {
        return 0.0;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let msa = build_msa(h, root, &dir, &post);
    let class_q = rs.class_qs();
    let (params, branch) = build_felsenstein_params_profile_mixture(h, root, &class_q, &rs.frequencies, &rs.weights, table);
    let aug = rs.c() * rs.a;
    let n_nodes = params.n_nodes;
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, aug);
    let mut total = 0.0f64;
    for col in &msa {
        let present: FxHashSet<Node> = col.iter().map(|&(n, _)| n).collect();
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    leaf_residues.push((n, seq[pos] as u8));
                }
            }
        }
        let sroot = subtree_root(&present, root, &dir);
        total += column_log_prob_probspace(&params, &branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
    }
    total
}

/// C-mixture prior — port of `cMixtureBlockGibbsPrior.logProb`: `logDir(w;α_w) + Σ_c logDir(π^(c);a_π) + Σ_e
/// logGammaPdf(ρ_e;a_ρ,b_ρ)` in exactly that order (weights, then per-class freq c-ascending, then exch
/// e-ascending).  The exch prior is on the RAW ρ values (Gamma, scale-free) — NOT a normalised simplex.
fn cmixture_log_prior(rs: &CMixtureResident) -> f64 {
    let c = rs.c();
    let mut lp = crate::block_gibbs::log_dirichlet_density(&rs.weights, &vec![rs.alpha_w; c]);
    let a_vec = vec![rs.a_pi; rs.a];
    for ci in 0..c {
        lp += crate::block_gibbs::log_dirichlet_density(&rs.frequencies[ci], &a_vec);
    }
    for &x in &rs.exchangeabilities {
        lp += crate::block_gibbs::log_gamma_pdf(x, rs.a_rho, rs.b_rho);
    }
    lp
}

/// Value-gate entry (C-mixture): the profile-mixture log-sub for a serialized HistoryData + a hand-built
/// CMixtureResident, for a bit-identity check vs TS `computeLogSub(mixtureRateMatrixFromSlots(...))`.
pub fn cmixture_logsub_from_data(d: &HistoryData, rs: &CMixtureResident) -> f64 {
    cmixture_log_sub_h(&History::from_data(d), rs, &ObsTable::default())
}

/// Diagnostic value-export: the C-mixture E-step's per-class `ti` (flattened `C·A`) + `class_mass`,
/// for a bit-identity check of the per-class-π Holmes–Rubin E-step vs TS `holmesRubinMixtureEStep`.
pub fn cmixture_estep_diag_from_data(d: &HistoryData, rs: &CMixtureResident) -> (Vec<f64>, Vec<f64>) {
    let h = History::from_data(d);
    let (_log_l, per_class, class_mass) = cmixture_estep(rs, &h);
    let ti_flat: Vec<f64> = per_class.iter().flat_map(|p| p.ti.iter().copied()).collect();
    (ti_flat, class_mass)
}


/// The C-mixture data-informed block-Gibbs E-step — the per-class-π Holmes–Rubin mixture E-step over the
/// profile mixture (TS `holmesRubinMixtureEStep(h, blocky)`, `blocky` = the folded
/// `mixtureRateMatrixFromSlots`).  Each class `c` contributes `Q_c=build_gtr_q(ρ,π^(c))` + `π^(c)` +
/// `w_c`; the CSR tree/MSA packing is IDENTICAL to `engine_holmes_rubin_estep_gtrmix` (choose_root_hr
/// orientation for parents, canonical_root for BuildMSA) so the responsibility weighting is bit-identical.
/// Returns `(log_l, per_class {ti,nij,root_occ}, class_mass {n_c})`.
fn cmixture_estep(
    rs: &CMixtureResident,
    h: &History,
) -> (f64, Vec<crate::holmes_rubin::HrResult>, Vec<f64>) {
    let a = rs.a;
    let class_q = rs.class_qs();
    let nodes = get_tree_nodes(&h.tree);
    let n_nodes = (nodes.iter().copied().max().unwrap_or(0) as usize) + 1;
    let root_hr = choose_root_hr(&h.tree);
    let dir_hr = directed_topology(&h.tree, root_hr);
    let mut parent_of = vec![-1i32; n_nodes];
    for (&c, &p) in &dir_hr.parent {
        parent_of[c as usize] = p as i32;
    }
    let mut branch_len = vec![0.0f64; n_nodes];
    for c in 0..n_nodes {
        if parent_of[c] >= 0 {
            let bk = make_branch_key(parent_of[c] as Node, c as Node);
            branch_len[c] = *h.branch_length.get(&bk).unwrap_or(&0.0);
        }
    }
    let root_c = canonical_root(&h.tree);
    let dir_c = directed_topology(&h.tree, root_c);
    let post_c = postorder(&h.tree, root_c);
    let msa = build_msa(h, root_c, &dir_c, &post_c);
    let mut col_offsets = vec![0u32];
    let mut col_nodes: Vec<u32> = Vec::new();
    let mut res_offsets = vec![0u32];
    let mut res_nodes: Vec<u32> = Vec::new();
    let mut res_obs: Vec<i32> = Vec::new();
    for col in &msa {
        for &(n, _pos) in col {
            col_nodes.push(n as u32);
        }
        col_offsets.push(col_nodes.len() as u32);
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    res_nodes.push(n as u32);
                    res_obs.push(seq[pos] as i32);
                }
            }
        }
        res_offsets.push(res_nodes.len() as u32);
    }
    let n_columns = msa.len();
    // Class weight = TS `BlockyRateMatrix.getClassWeight(c)` = Σ_i (weights[c]·π^(c)_i) — the block's total
    // weighted-equilibrium mass recomputed from the stored eqmProbs, NOT the raw weights[c].  For π^(c)
    // summing to ~1 these differ by ~1 ULP (the FP sum), which the TS E-step's `prepClass` uses as `logW`;
    // matching it bit-for-bit is what the C-mixture `mixProfileGibbs` logHR needs (the weight shifts
    // `terms`→`logZmix`→`γ_c`; `ti`/`nij` cancel it, which masked it in the GTR/+Γ gates — see
    // doc/findings/rust-port-cmixture-estep-eigensolve-1ulp-2026-09-30.md).  Accumulated in i-order (`0 + …`)
    // to match TS `let w=0; for i: w += eqmProbs[c·A+i]` (eqmProbs[c·A+i] = weights[c]·π^(c)_i, mult-first).
    let class_w: Vec<f64> = (0..rs.c())
        .map(|k| {
            let w = rs.weights[k];
            let mut s = 0.0f64;
            for &p in &rs.frequencies[k] {
                s += w * p;
            }
            s
        })
        .collect();
    crate::holmes_rubin::holmes_rubin_mixture_estep(
        a, &class_q, &class_w, &rs.frequencies, n_nodes, &parent_of, &branch_len, &col_offsets,
        &col_nodes, &res_offsets, &res_nodes, &res_obs, n_columns,
    )
}

// ---------------------------------------------------------------------------
// P2 slice 1b — MT19937-driven branch-length-slide chain, run ENTIRELY in the
// Rust engine (RNG + move + full target logL + accept), so the boundary is
// crossed ONCE for the whole chain.  Port of ts BranchSliding (ts/mcmc.ts) + the
// runner's `branchSlide` accept (ts/moves/core-moves.ts).
// ---------------------------------------------------------------------------

/// One branch-length-slide proposal — port of `ts/mcmc.ts BranchSliding`.  Picks an
/// internal node `j` (uniform over degree≥2 nodes, ASCENDING id order), two
/// distinct neighbours `i,k` (ascending), and redistributes `ℓ_ij + ℓ_jk` by
/// `u ~ U(0,1)` keeping the sum.  Draws EXACTLY 4 rng values (j, idx1, idx2, u), in
/// that order.  Returns `(bk_ij, ℓ_ij', bk_jk, ℓ_jk')`; the Q-ratio is 0 (the total
/// length is preserved).  `None` (no eligible internal node/edge) matches TS's null.
fn branch_slide(h: &History, rng: &mut MersenneTwister) -> Option<(BranchKey, f64, BranchKey, f64)> {
    let mut internal: Vec<Node> = get_tree_nodes(&h.tree)
        .into_iter()
        .filter(|&n| degree(n, &h.tree) >= 2)
        .collect();
    if internal.is_empty() {
        return None;
    }
    internal.sort_unstable();
    let j = internal[(rng.random() * internal.len() as f64) as usize];
    let mut neigh: Vec<Node> = Vec::new();
    for &bk in h.tree.iter() {
        let (u, v) = parse_branch(bk);
        if u == j {
            neigh.push(v);
        } else if v == j {
            neigh.push(u);
        }
    }
    if neigh.len() < 2 {
        return None;
    }
    neigh.sort_unstable();
    let idx1 = (rng.random() * neigh.len() as f64) as usize;
    let mut idx2 = (rng.random() * (neigh.len() - 1) as f64) as usize;
    if idx2 >= idx1 {
        idx2 += 1;
    }
    let i = neigh[idx1];
    let k = neigh[idx2];
    let bk_ij = make_branch_key(i, j);
    let bk_jk = make_branch_key(j, k);
    let l_ij = *h.branch_length.get(&bk_ij)?;
    let l_jk = *h.branch_length.get(&bk_jk)?;
    let total = l_ij + l_jk;
    let u = rng.random();
    Some((bk_ij, u * total, bk_jk, (1.0 - u) * total))
}

#[derive(Serialize)]
pub struct SlideTraceRecord {
    pub log_hr: f64,
    pub accepted: bool,
}

#[derive(Serialize)]
pub struct SlideChainOut {
    pub trace: Vec<SlideTraceRecord>,
    /// Final branch lengths, sorted by branch key: `(lo, hi, length)`.
    pub final_branch_lengths: Vec<(Node, Node, f64)>,
}

/// Run an N-iteration branch-length-slide chain entirely in the Rust engine.  Per
/// iteration: draw the move (4 rng), score the proposal with the FULL target logL
/// (logSub + logIndel), form `logAccept = 0 + (newLL − curLL)` (the prior is held
/// at 0 — the TS reference does the same), draw the accept `ln(rng())`, accept iff
/// `ln(u) < logAccept`.  Returns the per-move `(logHR, accepted)` trace + the final
/// branch lengths — the trajectory a TS harness mirroring the runner's `branchSlide`
/// path must reproduce.  The whole chain is ONE boundary crossing.
#[allow(clippy::too_many_arguments)]
pub fn engine_branch_slide_chain(
    d: &HistoryData,
    q_row_major: &[f64],
    pi: &[f64],
    lambda: f64,
    mu: f64,
    r: f64,
    seed: u32,
    n: usize,
) -> SlideChainOut {
    let mut h = History::from_data(d);
    let mut rng = MersenneTwister::new(seed);
    let mut cur_ll =
        log_sub_history(&h, q_row_major, pi, &ObsTable::default()) + log_indel_history(&h, lambda, mu, r);
    let mut trace = Vec::with_capacity(n);
    for _ in 0..n {
        if let Some((bk_ij, nv_ij, bk_jk, nv_jk)) = branch_slide(&h, &mut rng) {
            let old_ij = *h.branch_length.get(&bk_ij).unwrap();
            let old_jk = *h.branch_length.get(&bk_jk).unwrap();
            h.branch_length.insert(bk_ij, nv_ij);
            h.branch_length.insert(bk_jk, nv_jk);
            let new_ll =
                log_sub_history(&h, q_row_major, pi, &ObsTable::default()) + log_indel_history(&h, lambda, mu, r);
            let log_accept = new_ll - cur_ll; // logHR(0) + (newLL − curLL) + prior(0)
            let accept_draw = rng.random().dln();
            let accepted = accept_draw < log_accept;
            if accepted {
                cur_ll = new_ll;
            } else {
                h.branch_length.insert(bk_ij, old_ij);
                h.branch_length.insert(bk_jk, old_jk);
            }
            trace.push(SlideTraceRecord { log_hr: log_accept, accepted });
        } else {
            trace.push(SlideTraceRecord { log_hr: f64::NEG_INFINITY, accepted: false });
        }
    }
    let mut fbl: Vec<(Node, Node, f64)> = h
        .branch_length
        .iter()
        .map(|(&bk, &l)| {
            let (a, b) = parse_branch(bk);
            (a, b, l)
        })
        .collect();
    fbl.sort_unstable_by_key(|&(a, b, _)| (a, b));
    SlideChainOut { trace, final_branch_lengths: fbl }
}

/// Port of `ts/mcmc.ts TreeScaling`: scale ALL branch lengths by
/// `alpha = exp((rng()*2 − 1)·bound)` (1 rng draw).  Returns the new `(bk, len)`
/// for every branch + the proposal log-Hastings-ratio `nBranches·logAlpha`.
fn tree_scale(h: &History, rng: &mut MersenneTwister, log_scale_bound: f64) -> (Vec<(BranchKey, f64)>, f64) {
    let log_alpha = (rng.random() * 2.0 - 1.0) * log_scale_bound;
    let alpha = log_alpha.dexp();
    let changes: Vec<(BranchKey, f64)> = h.branch_length.iter().map(|(&bk, &l)| (bk, l * alpha)).collect();
    let n_branches = h.tree.len() as f64;
    (changes, n_branches * log_alpha)
}

/// Port of `ts/priors.ts exponentialBranchLengthPrior`: the iid `Exp(rate)` per-branch
/// length prior `Σ_b [ln(rate) − rate·ℓ_b]` (−∞ if any branch length is non-positive or
/// non-finite).  `rate = None` ⇒ the prior is absent (contributes 0), so a run without
/// `--bl-prior-rate` is byte-identical to the no-prior chain.
fn log_bl_prior(h: &History, rate: Option<f64>) -> f64 {
    let rate = match rate {
        Some(x) => x,
        None => return 0.0,
    };
    let log_rate = rate.dln();
    let mut s = 0.0;
    // Sum in CANONICAL sorted-BranchKey order (NOT FxHashMap iteration order) so the sum is
    // content-determined + bit-identical to the TS `exponentialBranchLengthPrior` (canonicalized to
    // match) — the same non-canonical-order fix as `log_indel_history` (a840f559).  Rust `BranchKey`
    // (min<<32|max) and TS (min·2²⁶+max) both sort min-major/max-minor, so the ordering agrees.
    let mut keys: Vec<BranchKey> = h.branch_length.keys().copied().collect();
    keys.sort_unstable();
    for bk in keys {
        let ell = h.branch_length[&bk];
        if !(ell > 0.0) || !ell.is_finite() {
            return f64::NEG_INFINITY;
        }
        s += log_rate - rate * ell;
    }
    s
}

/// Port of `ts/substmodels/indel-rates.ts indelRatesPrior` log-density in stored (λ,μ,r)
/// coords, with the DEFAULT `kappaRange = [0,1]` (⇒ `logKNorm = 0`): `ln(h) − h·λ + ln(λ)
/// − 2·ln(μ)` (the λ/μ² Jacobian from (λ,λ/μ,r)→(λ,μ,r)), `−∞` out of support
/// (λ>0, μ>0, 0<κ=λ/μ<1, 0<r<1).  `h = None` ⇒ the term is absent (contributes 0).
fn log_indel_rates_prior(lam: f64, mu: f64, r: f64, h: Option<f64>) -> f64 {
    let h = match h {
        Some(x) => x,
        None => return 0.0,
    };
    let kappa = if mu > 0.0 { lam / mu } else { -1.0 };
    if !(lam > 0.0 && mu > 0.0 && kappa > 0.0 && kappa < 1.0 && r > 0.0 && r < 1.0) {
        return f64::NEG_INFINITY;
    }
    h.dln() - h * lam + lam.dln() - 2.0 * mu.dln()
}

/// §A0 Seam 1 — the SUBSTITUTION half of the likelihood target.  `Folded` is the ordinary mixture
/// generator (`q/π/mix`), scored by `log_sub_history_mix` (bit-identical to the pre-seam call).  A
/// substitution-override plugin (CAT, RASER, codon-site-ω, branch-ω, MutSel — the TS
/// `factorOverride('substitution-felsenstein')`) adds an `Override(&dyn SubOverride)` arm here; the
/// moves keep their raw `q/π` for the PROPOSAL HMM / carried-CLV scorer (the base/scorer generator,
/// [[align-proposal-base-vs-current-sub]]) while THIS factor scores the TARGET re-score.  Borrows the
/// caller's slices — no clone, no per-eval alloc.
enum SubFactor<'a> {
    Folded { q: &'a [f64], pi: &'a [f64], mix: MixtureCfg },
    /// codon-site-ω (`--sample-site-omega`): the per-COLUMN ω-mixture override — `Σ_col ColumnLogProb(col |
    /// Q^(z_col))` reading the resident's coord-key→cell z-map (the TS `codonSiteOmegaPrior` subOverride).
    /// Distinct from Folded (no single q; per-column grid dispatch); the `table` arg is unused (codon default).
    SiteOmega(&'a SiteOmegaResident),
    /// branch-ω (`--branch-omega`): the per-BRANCH ω-model override — the masked Felsenstein peel where each
    /// branch uses its class's GY94 generator (the TS `branchOmegaPrior` subOverride / `computeLogSubBranchwise`).
    BranchOmega(&'a BranchOmegaResident),
    /// branch-site-ω (`--branch-site-omega`): the per-COLUMN 4-class × per-BRANCH masked override — the assigned
    /// site-class's masked Felsenstein peel per column (the TS `branchSiteOmegaPrior` subOverride).
    BranchSiteOmega(&'a BranchSiteOmegaResident),
    /// MutSel-sites (`--sample-mutsel-sites`): the per-COLUMN K-class profile mixture — `Σ_col ColumnLogProb(col |
    /// Q(F^{(z_col)}))` over the K SAMPLED AA fitness profiles (the TS `mutSelSitesPrior` subOverride).
    MutSelSites(&'a MutSelSitesResident),
    /// CAT (`--sample-cat`): the per-COLUMN growable-K DP profile mixture — `Σ_col ColumnLogProb(col |
    /// Q^(z_col))` over the occupied class profiles (the TS `catPoissonPrior` subOverride).
    Cat(&'a CatResident),
    /// Partitions (`--partition`): the GIVEN-label per-column category selector — each column peeled under its
    /// category's generator (base Q [linked] or Q_k [unlinked]) with r_k-scaled branch lengths (TS `partitionRatePrior`).
    Partition(&'a PartitionResident),
    /// C-mixture (`--sample-cmixture`): the immutable site-class PROFILE mixture (LG+C) — the C-block
    /// augmented peel `Σ_col log Σ_c w_c·f_c` over per-class Q_c=ρ·π^c (the TS folded BlockyRateMatrix).
    CMixture(&'a CMixtureResident),
}
impl SubFactor<'_> {
    #[inline]
    fn log_sub(&self, h: &History, table: &ObsTable) -> f64 {
        match self {
            SubFactor::Folded { q, pi, mix } => log_sub_history_mix(h, q, pi, *mix, table),
            SubFactor::SiteOmega(rs) => rs.log_sub(h, table),
            SubFactor::BranchOmega(rs) => rs.log_sub(h, table),
            SubFactor::BranchSiteOmega(rs) => rs.log_sub(h, table),
            SubFactor::MutSelSites(rs) => rs.log_sub(h, table),
            SubFactor::Cat(rs) => rs.log_sub(h, table),
            SubFactor::Partition(rs) => rs.log_sub(h, table),
            SubFactor::CMixture(rs) => rs.log_sub(h, table),
        }
    }
}

/// Build the core-move substitution factor: one of the per-column/per-branch ω overrides when its resident
/// is active (mutually exclusive — all own the substitution factor), else the ordinary `Folded` generator.
/// Used at the treeScale/branchSlide (+ param) cur_ll sites so those moves re-score through the override.
#[inline]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn sub_factor_core<'a>(so: Option<&'a SiteOmegaResident>, bo: Option<&'a BranchOmegaResident>, bso: Option<&'a BranchSiteOmegaResident>, mss: Option<&'a MutSelSitesResident>, cat: Option<&'a CatResident>, part: Option<&'a PartitionResident>, cmix: Option<&'a CMixtureResident>, q: &'a [f64], pi: &'a [f64], mix: MixtureCfg) -> SubFactor<'a> {
    match (so, bo, bso, mss, cat, part, cmix) {
        (Some(rs), _, _, _, _, _, _) => SubFactor::SiteOmega(rs),
        (_, Some(rs), _, _, _, _, _) => SubFactor::BranchOmega(rs),
        (_, _, Some(rs), _, _, _, _) => SubFactor::BranchSiteOmega(rs),
        (_, _, _, Some(rs), _, _, _) => SubFactor::MutSelSites(rs),
        (_, _, _, _, Some(rs), _, _) => SubFactor::Cat(rs),
        (_, _, _, _, _, Some(rs), _) => SubFactor::Partition(rs),
        (_, _, _, _, _, _, Some(rs)) => SubFactor::CMixture(rs),
        (None, None, None, None, None, None, None) => SubFactor::Folded { q, pi, mix },
    }
}

/// §A0 Seam 1 — the INDEL half of the likelihood target.  `Rates` is the ordinary TKF92 per-branch
/// indel score (bit-identical to the pre-seam call).  An indel-override plugin (Electric Monk ⇒ a
/// `ConstantZero` arm, MixFrag ⇒ a per-branch pair-HMM — the TS `factorOverride('indel-pairhmm')`)
/// adds its arm here.
enum IndelFactor<'a> {
    Rates { lambda: f64, mu: f64, r: f64 },
    /// Electric Monk (`--electric-monk`): the indel model is OFF ⇒ `logIndel ≡ 0` everywhere (the TS
    /// `factorOverride('indel-pairhmm')` returning a constant 0).  Carries no state — a proper variant,
    /// not a flag.  The TKF92 joint pair-HMM + the `(deg−1)` root-length correction never even build.
    ConstantZero,
    /// MixFrag (`--mixfrag`): a finite fragment-type mixture replaces TKF92's single fragment-extension
    /// `r` (the TS `factorOverride('indel-pairhmm')` = `mixfragIndelScore`).  λ/μ are the CURRENT chain
    /// rates; the mixture is resident (borrowed from `EngineState`).  Scored by [`mixfrag_indel_score`].
    Override { lambda: f64, mu: f64, mixture: &'a crate::mixfrag::MixFragMixture },
}
impl IndelFactor<'_> {
    #[inline]
    fn log_indel(&self, h: &History) -> f64 {
        match self {
            IndelFactor::Rates { lambda, mu, r } => log_indel_history(h, *lambda, *mu, *r),
            IndelFactor::ConstantZero => 0.0,
            IndelFactor::Override { lambda, mu, mixture } => mixfrag_indel_score(h, *lambda, *mu, mixture),
        }
    }
    /// True iff this is the ordinary base-TKF92 indel (no `indel-pairhmm` factorOverride).  An override
    /// (Electric Monk / MixFrag) makes TS's `factorOverrides.size > 0`, which DISABLES the reattach-weight
    /// carried-CLV fast path (`useFastLogSub`, mcmc-runner.ts:3141) — so the engine must gate on this too,
    /// else it scores the reattach weight's logSub via the fast peel where TS uses the exact peel (a ~1e-14
    /// fast-vs-exact divergence surfaced by the MixFrag chain).
    #[inline]
    fn is_rates(&self) -> bool {
        matches!(self, IndelFactor::Rates { .. })
    }
}

/// The LIKELIHOOD only (`logSub + logIndel`) — the quantity the runner CARRIES as `currentLL`
/// (`ts/mcmc-runner.ts:3967` `evalLL`), SEPARATE from the prior.  This separation is load-bearing
/// for bit-identity: the runner computes `logHR = op + (newLL − currentLL) + (newPrior − currentPrior)`
/// so the prior terms cancel to EXACTLY 0 when unchanged (align/topology) and the sampled prior enters
/// as its own clean delta (param moves).  Folding the prior into the likelihood target — as the old
/// `engine_full_target` did — loses ~1e-14 in the `(L+P)−(L+P)` catastrophic cancellation.
///
/// §A0 Seam 1: dispatches through [`SubFactor`]/[`IndelFactor`] so a plugin can override either half.
/// The `sub + indel` association (sub first) is the bit-identity contract; preserve it.
fn engine_likelihood(h: &History, sub: &SubFactor, indel: &IndelFactor, table: &ObsTable) -> f64 {
    sub.log_sub(h, table) + indel.log_indel(h)
}

/// GTR prior arguments `(exch, freq, a_rho, b_rho, a_pi)` for [`engine_prior`]; `None` ⇒ no GTR term
/// (contributes +0 exactly).  A borrowed view so a GTR arm can pass the PROPOSED exch/freq for `newPrior`
/// and the resident ones for `curPrior` without a clone of the model.
type GtrPriorArgs<'a> = Option<(&'a [f64], &'a [f64], f64, f64, f64)>;

/// The substitution/indel/branch-length prior subtotal (the runner's `sumPrior` restricted to the
/// engine_prior families) in the EXACT CLI `priorTerms` REGISTRATION order (`ts/run-analysis.ts`):
/// gtr → gamma(α) → invariable(β) → indel-rates → gy94 → branch-length.  f64 addition is non-associative,
/// so a 3+-substitution-family model (notably GTR+I+G) needs THIS grouping — `(gtr+α)+β`, NOT the earlier
/// `(β+α)+gtr` — to be bit-identical to runMCMC's flat `sumPrior` left-fold (task #83).  Each absent term
/// is +0 (exact).  Callers add any active substitution-OWNER term + the MixDom param prior AFTER this, and
/// fold the Mode-2 dated terms on last (CLI order; see `mode2_log_prior_onto` / `param_prior_resident`).
/// Does NOT depend on the generator q/π (the prior is over the raw params), only on the history (bl) + the params.
fn engine_prior(
    h: &History, lambda: f64, mu: f64, r: f64,
    bl_prior_rate: Option<f64>, indel_prior_h: Option<f64>, sub: SubModel, gtr: GtrPriorArgs, gy94: Gy94PriorArgs,
) -> f64 {
    let gtr_prior = match gtr {
        None => 0.0,
        Some((e, f, ar, br, ap)) => gtr_full_prior(e, f, ar, br, ap),
    };
    // The +Γ (gamma shape α) and +I (invariable p_inv β) priors, kept SEPARATE so the full sum below
    // folds them in the exact CLI `priorTerms` registration order.  run-analysis.ts registers the
    // substitution priors as: gtr → gamma(α) → invariable(β) → indel → [one substitution-owner / gy94]
    // → bl.  f64 addition is non-associative, so a model with 3+ simultaneously-active substitution
    // families — notably GTR+I+G, the commonest empirical nucleotide model — needs THIS grouping to be
    // bit-identical to runMCMC's `sumPrior` left-fold.  (An earlier (β+α)+gtr grouping diverged ~1e-15
    // from the CLI's (gtr+α)+β; see task #83.)  Two-family reorderings stay bit-identical by IEEE
    // addition commutativity, so this is byte-neutral for every ≤2-substitution-family config.
    let (alpha_prior, beta_prior) = match sub.moves {
        Some(sm) => (
            if sm.has_gamma { log_alpha_prior_exp(sub.mix.gamma_alpha, sm.alpha_prior_rate) } else { 0.0 },
            if sm.has_invariable { log_beta_density(sub.mix.p_inv, sm.beta_a, sm.beta_b) } else { 0.0 },
        ),
        None => (0.0, 0.0),
    };
    // GY94 sits in the substitution-owner slot (registered AFTER indel in the CLI order); mutually
    // exclusive with GTR (both own the substitution generator) ⇒ at most one of gtr_prior/gy94_prior
    // is non-zero, so GTR's leading position and GY94's post-indel position never both bind at once.
    let gy94_prior = match gy94 {
        None => 0.0,
        Some((om, ka, osh, ort, ksh, krt, sk)) => gy94_full_prior(om, ka, osh, ort, ksh, krt, sk),
    };
    gtr_prior + alpha_prior + beta_prior + log_indel_rates_prior(lambda, mu, r, indel_prior_h) + gy94_prior + log_bl_prior(h, bl_prior_rate)
}

/// Standard-normal variate by Box-Muller, byte-identical to `ts/substmodels/indel-rates.ts
/// sampleNormal`: `u1 = max(1e-300, rng())`, `u2 = rng()`, `√(−2 ln u1)·cos(2π u2)` (the
/// `ln`/`cos` are the same wasm `libm` `detmath` binds to ⇒ bit-identical under WASM).
fn sample_normal(rng: &mut MersenneTwister) -> f64 {
    let u1 = rng.random().max(1e-300);
    let u2 = rng.random();
    (-2.0 * u1.dln()).sqrt() * (2.0 * std::f64::consts::PI * u2).dcos()
}

/// Standard-normal by Box-Muller, byte-identical to `ts/mcmc-runner.ts standardNormal` — the
/// reattachMTM/pendant generator, DISTINCT from `sample_normal` (indel): it RESAMPLES `u` until
/// `u > 0` (a `while` loop consuming extra rng draws on the u=0 case MT19937 can produce, ~1/2³²)
/// rather than clamping to 1e-300, so its rng budget differs from `sample_normal` on that draw.
/// Never conflate the two — the pendant multiplier MUST use this.
fn standard_normal<R: FnMut() -> f64>(rng: &mut R) -> f64 {
    let mut u = rng();
    while u <= 0.0 {
        u = rng();
    }
    (-2.0 * u.dln()).sqrt() * (2.0 * std::f64::consts::PI * rng()).dcos()
}

/// Port of `ts/mcmc-runner.ts logNormalMultiplierSample`: `source·exp(σ·standard_normal())` — the
/// reattachMTM resampled-pendant proposal (`ℓ_mx = ℓ_jx·exp(σ·N)`).  1 pendant draw (via standard_normal).
fn log_normal_multiplier_sample<R: FnMut() -> f64>(rng: &mut R, source: f64, sigma: f64) -> f64 {
    source * (sigma * standard_normal(rng)).dexp()
}

/// Port of `ts/mcmc-runner.ts logNormalMultiplierLogDensity`: `log q(target | source)` for
/// `target = source·exp(σ·N)` (⇒ `log target ∼ N(log source, σ)`, carrying the `−log target`
/// Jacobian).  `−∞` on a non-positive length (out of support).
fn log_normal_multiplier_log_density(target: f64, source: f64, sigma: f64) -> f64 {
    if !(target > 0.0) || !(source > 0.0) {
        return NEG_INF;
    }
    let z = (target.dln() - source.dln()) / sigma;
    -target.dln() - sigma.dln() - 0.5 * (2.0 * std::f64::consts::PI).dln() - 0.5 * z * z
}

/// Validation entry: the logNormal-multiplier pendant sample (fresh MT19937 `seed`) + its reverse
/// log-density, for a bit-check vs TS `logNormalMultiplierSample`/`logNormalMultiplierLogDensity`.
pub fn engine_log_normal_multiplier(source: f64, sigma: f64, target: f64, seed: u32) -> String {
    let mut rng = MersenneTwister::new(seed);
    let sampled = log_normal_multiplier_sample(&mut || rng.random(), source, sigma);
    let density = log_normal_multiplier_log_density(target, source, sigma);
    format!("{{\"sampled\":{sampled:?},\"density\":{density:?}}}")
}

/// The INITIAL log-space slide width for every indel axis (`ts/substmodels/indel-rates.ts`
/// `kappaSigma`/`rateSigma`/`rSigma` default 0.3).  σ is ADAPTED per axis by [`EngineState::step`]
/// (the iter-99 finalise, even at burnIn=0 — see that method); `EngineState.indel_sigma` holds the
/// live per-axis widths.  `burnIn>0`'s multiple adaptations are DEFERRED (no burnIn param).
const SIGMA_INDEL: f64 = 0.3;

/// One decorrelated indel-parameter slide (axis 2 = κ=λ/μ holding μ; 3 = scale λ,μ by
/// `s=e^{σz}`; 4 = r), a port of the three `IndelSlideOperator` `step` strategies.  Returns
/// the proposed `[λ,μ,r]` and the proposal Hastings ratio (the transform Jacobian).
fn indel_axis_step(axis: u8, lam: f64, mu: f64, r: f64, z: f64, sigma: f64) -> ([f64; 3], f64) {
    let lg = |x: f64| (x / (1.0 - x)).dln();
    let expit = |y: f64| 1.0 / (1.0 + (-y).dexp());
    match axis {
        2 => {
            let kappa = lam / mu;
            let kn = expit(lg(kappa) + sigma * z);
            ([kn * mu, mu, r], ((kn * (1.0 - kn)) / (kappa * (1.0 - kappa))).dln())
        }
        3 => {
            let s = (sigma * z).dexp();
            ([lam * s, mu * s, r], 2.0 * s.dln())
        }
        _ => {
            let rn = expit(lg(r) + sigma * z);
            ([lam, mu, rn], ((rn * (1.0 - rn)) / (r * (1.0 - r))).dln())
        }
    }
}

/// Apply a branch-length change set to `h`, score the LIKELIHOOD (+ the prior DELTA), draw the
/// accept `ln(rng())`, accept iff `ln(u) < hr + (newLL − curLL) + (newPrior − curPrior)`, and
/// REVERT on reject.  Returns `(new_curLL [likelihood], logAccept, accepted)`.  `cur_ll` is the
/// CARRIED likelihood.  Mirrors the runner's `execute` accept exactly (the accept draw comes AFTER
/// the move's own proposal draws).  For treeScale/branchSlide only the branch-length prior differs
/// (others cancel), so `newPrior − curPrior = 0` when `--bl-prior-rate` is absent.
#[allow(clippy::too_many_arguments)]
fn apply_score_accept(
    h: &mut History, changes: &[(BranchKey, f64)], hr: f64, cur_ll: f64,
    rng: &mut MersenneTwister, q: &[f64], pi: &[f64], lambda: f64, mu: f64, r: f64,
    bl_prior_rate: Option<f64>, indel_prior_h: Option<f64>, sub: SubModel, gtr: GtrPriorArgs, gy94: Gy94PriorArgs, caps: CapCfg, table: &ObsTable,
    indel_factor: &IndelFactor, site_omega: Option<&SiteOmegaResident>, branch_omega: Option<&BranchOmegaResident>, branch_site_omega: Option<&BranchSiteOmegaResident>, mutsel_sites: Option<&MutSelSitesResident>, cat: Option<&CatResident>, part: Option<&PartitionResident>, cmix: Option<&CMixtureResident>, owner_prior: f64,
) -> (f64, f64, bool) {
    let old: Vec<(BranchKey, f64)> = changes.iter().map(|&(bk, _)| (bk, *h.branch_length.get(&bk).unwrap())).collect();
    // `owner_prior` = the active substitution-OWNER term's prior NOT already inside `engine_prior` (site-ω /
    // branch-ω / mutsel / raser; GY94 & GTR ride in engine_prior via their args; 0 when none active).  A
    // branch-length move leaves it CONSTANT, but it must still be INCLUDED in both cur/new prior so the runner's
    // `sumPrior(proposed) − currentPrior = (E_new + O) − (E_cur + O)` cancels it BIT-EXACTLY — dropping it makes
    // `(E_new+O)−(E_cur+O)` (TS) vs `E_new−E_cur` (engine) diverge by ~1e-15 when a bl/indel prior E is also
    // active (adversarial-review Finding 1).  Zero ⇒ byte-identical to the pre-fix path.
    // curPrior BEFORE applying the change (reads the resident branch lengths).
    let cur_prior = engine_prior(h, lambda, mu, r, None, indel_prior_h, sub, gtr, gy94) + owner_prior + log_bl_prior(h, bl_prior_rate); // bl AFTER owner (CLI order; task #83)
    for &(bk, nl) in changes {
        h.branch_length.insert(bk, nl);
    }
    // codon-site-ω re-scores the per-column ω-mixture (the branch-length change shifts every grid cell's
    // ColumnLLCache); else the ordinary folded generator.
    let new_ll = engine_likelihood(h, &sub_factor_core(site_omega, branch_omega, branch_site_omega, mutsel_sites, cat, part, cmix, q, pi, sub.mix), indel_factor, table);
    let new_prior = engine_prior(h, lambda, mu, r, None, indel_prior_h, sub, gtr, gy94) + owner_prior + log_bl_prior(h, bl_prior_rate); // bl AFTER owner (CLI order; task #83)
    let log_accept = hr + (new_ll - cur_ll) + (new_prior - cur_prior);
    let accept_draw = rng.random().dln();
    // treeScale/branchSlide change only branch lengths ⇒ respectsLengthCap can trip only on the
    // branch-length cap (seqLen unchanged); applied post-accept exactly as the runner does.
    let accepted = accept_draw < log_accept && respects_length_cap(h, &caps);
    let new_cur = if accepted {
        new_ll
    } else {
        for &(bk, ol) in &old {
            h.branch_length.insert(bk, ol);
        }
        cur_ll
    };
    (new_cur, log_accept, accepted)
}

/// The MixDom (slice 2b) branch-length accept for treeScale/branchSlide: identical to
/// [`apply_score_accept`] except the TARGET `new_ll` is the ordered forward
/// `mixdom_forward_logz_ordered(H, ψ)` (ψ unchanged — a branch-length change does not touch homology/
/// ordering), not base TKF92.  `hr` is the proposal Jacobian/Q-ratio; the prior delta is `engine_prior`
/// (bl-prior only — MixDom's sub is trivial, no indel-rate prior) matching the runner's `priorLogProb`.
#[allow(clippy::too_many_arguments)]
fn apply_score_accept_mixdom(
    h: &mut History, changes: &[(BranchKey, f64)], hr: f64, cur_ll: f64,
    rng: &mut MersenneTwister, md: &MixDomResident, sub: SubModel, lambda: f64, mu: f64, r: f64,
    bl_prior_rate: Option<f64>, caps: CapCfg, table: &ObsTable,
) -> (f64, f64, bool) {
    let old: Vec<(BranchKey, f64)> = changes.iter().map(|&(bk, _)| (bk, *h.branch_length.get(&bk).unwrap())).collect();
    // CLI order: mixdomTrain (owns the sub factor, registered ~975) BEFORE exponentialBranchLength (bl, 1159).
    // engine_prior(bl=None) is 0 here (MixDom's sub is trivial — no gtr/α/β/indel/gy94), then the OWNER prior
    // (mixdom_param_prior) seeds the fold, then bl is appended LAST — matching TS's flat sumPrior
    // (0 + paramPrior) + bl.  Omitting paramPrior left the bl delta seeded by 0, diverging ~1e-13 from TS's
    // paramPrior-seeded fold on every accepted bl move (#88 — same prior-sum class as #83).
    let cur_prior = engine_prior(h, lambda, mu, r, None, None, sub, None, None) + mixdom_param_prior(md) + log_bl_prior(h, bl_prior_rate);
    for &(bk, nl) in changes {
        h.branch_length.insert(bk, nl);
    }
    let new_ll = mixdom_forward_logz_ordered(h, &md.params, &md.psi, &md.leaf_names, table);
    let new_prior = engine_prior(h, lambda, mu, r, None, None, sub, None, None) + mixdom_param_prior(md) + log_bl_prior(h, bl_prior_rate);
    let log_accept = hr + (new_ll - cur_ll) + (new_prior - cur_prior);
    let accept_draw = rng.random().dln();
    let accepted = accept_draw < log_accept && respects_length_cap(h, &caps);
    let new_cur = if accepted {
        new_ll
    } else {
        for &(bk, ol) in &old {
            h.branch_length.insert(bk, ol);
        }
        cur_ll
    };
    (new_cur, log_accept, accepted)
}

#[derive(Serialize)]
pub struct MoveTraceRecord {
    /// 0 = treeScale, 1 = branchSlide, 2 = indelKappaSlide, 3 = indelRateScale, 4 = indelRSlide.
    pub move_type: u8,
    pub log_hr: f64,
    pub accepted: bool,
}

/// The indel-rate move config (`ts/substmodels/indel-rates.ts indelRatesPrior`): the λ-prior
/// rate `h` (the term is scored + its 3 slides join the selection pool iff present) + the
/// per-axis selection weights.  Slide widths START at [`SIGMA_INDEL`] and ADAPT per axis (the
/// iter-99 finalise in [`EngineState::step`], even at burnIn=0).  `kappaRange` fixed to the
/// default `[0,1]` in v1.
#[derive(Clone, Copy)]
pub struct IndelMoveCfg {
    pub h: f64,
    pub w_kappa: f64,
    pub w_rate: f64,
    pub w_r: f64,
}

/// pruneGraft (non-realigning SPR) as a resident-state move — the K=1, `realign:false`,
/// `pendant:'inherited'`, uniform-attachment corner of `reattachMTMProposal` (ts/mcmc-runner.ts).
/// Child-rng order (matched exactly): attachment (3) → wrapper `l_lm` (1) → pruneGraftForward
/// (SamplePaths + SampleMidpoint) → MTM select (1) → accept (1).  Reject budget: a `None`
/// attachment consumes only the attachment's partial draws; `logZF`/`logZR` non-finite reject
/// with NO accept draw (select is consumed before the `logZR` check).  On accept, adopts H′ and
/// re-evaluates the full target (= runner's `evalLL + priorLogProb`).
// ============================================================================
// D3 — likelihood-guided attachment: the carried-CLV edge scorer.
// Port of `ts/carried-clv.ts` `makeCarriedCLVScorer(base,j,x,params).scoreEdge(l,n)`
// (the batch path `likelihoodWeightedAttachmentProposal.scoreAll` uses; the per-edge
// `pruneGraftCarriedLogSub` fallback agrees to ~1e-9).  The β-LESS carried-homology
// SUBSTITUTION log-likelihood of the pruneGraft-no-realign regraft of x onto (l,n),
// m at the geometric midpoint of (l,n), x carried through the NEAR endpoint.
//
// MIXED numeric space (each matched to the TS primitive `scoreEdge` calls, so the
// assembly is byte-identical, not merely machine-precision):
//   • x-absent / x-subtree columns → `column_log_prob_probspace` (TS `ColumnLogProb`
//     = `columnLogProbRescaled`, PROBSPACE).
//   • the both-present combine at m → the T′ up-down `updown_column_probspace_into`
//     (TS `insideProbspace`+`outsideProbspaceRestAtP`, PROBSPACE, byte-identical per
//     the P1 up-down parity gate) + `pull_up_log_via_prob` for the two half-edge
//     messages (TS `pullUpLogViaProb`) + the pendant `pull_up_log(peel_x)` (TS
//     `pullUp`∘`computeFelsensteinMatrix`, LOG-space) + a LOG `logSumExp` combine.
//   • the leaf-x pure-insertion column → `combinePi(peel_x)` (LOG).
// `half`/`logP_pendant` = `ReversibleExp::log_exp_at` (= TS `logExpMatrixBlocks`,
// bit-identical exp bytes per P0.3).
//
// RESIDUAL bit-identity risk (rust-port.md §15 D3): TS `computeDirectedTopology`
// orders children in tree-Set-INSERTION order; Rust `directed_topology` uses
// canonical ascending.  For a node with ≤2 children the CLV product is
// IEEE-commutative ⇒ byte-identical (every Mode-1 binary node except a
// self-rooted degree-3 root).  T′ is rooted at `tp_root` (first degree≥2 node ⇒
// 3 children), so the 3-way root product CAN differ by ~1e-15 — measured per the
// parity gate; a 1e-15 score difference could in principle flip `pickProportionalLog`
// (measure-zero on real data).

/// Port of `nearFarEndpoints` (ts/mcmc.ts): DFS from `x` over the tree WITHOUT crossing
/// `(l,n)`; whichever of `{l,n}` is reachable is NEAR.  Deterministic (the (l,n) edge is
/// the unique path between the two sides ⇒ exactly one endpoint is reachable), so the
/// FxHashSet iteration order is irrelevant.
fn near_far_endpoints(tree: &Tree, x: Node, l: Node, n: Node) -> (Node, Node) {
    let blocked = make_branch_key(l, n);
    let mut seen: FxHashSet<Node> = FxHashSet::default();
    seen.insert(x);
    let mut stack = vec![x];
    while let Some(v) = stack.pop() {
        for &bk in tree.iter() {
            if bk == blocked {
                continue;
            }
            let (a, b) = parse_branch(bk);
            let w = if a == v {
                b
            } else if b == v {
                a
            } else {
                continue;
            };
            if w == l {
                return (l, n);
            }
            if w == n {
                return (n, l);
            }
            if seen.insert(w) {
                stack.push(w);
            }
        }
    }
    (l, n)
}

/// Port of `buildCarriedHPrime` (ts/mcmc.ts): the DETERMINISTIC carried regraft of `x`
/// onto edge `(l,n)` — `m=j` re-inserted at the geometric midpoint (offset `l_em` from
/// the near endpoint `e`), x carried through `e`.  No rng.  `None` if `k` (j's non-{i,x}
/// neighbour) or `l_ln` is missing.
fn build_carried_hprime(
    i: Node, j: Node, x: Node, l: Node, n: Node, history: &History, l_em: f64, l_mx: f64,
) -> Option<History> {
    let k = neighbours_of(j, &history.tree).into_iter().find(|&c| c != i && c != x)?;
    let l_ef = *history.branch_length.get(&make_branch_key(l, n))?;
    let m = j;
    let (e, f) = near_far_endpoints(&history.tree, x, l, n);
    let root = canonical_root(&history.tree);
    let dir = directed_topology(&history.tree, root);
    let post = postorder(&history.tree, root);
    let msa = build_msa(history, root, &dir, &post);
    let a_ex = get_pair(&msa, e, x); // m→x (m duplicates e)
    let a_ef = get_pair(&msa, e, f); // m→f (m's positions = e's positions)
    let seq_len_e = *history.seq_len.get(&e).unwrap_or(&0);
    let a_em: Vec<[usize; 2]> = (0..seq_len_e).map(|p| [p, p]).collect(); // e→m all-match
    let (history_j, history_x, _l_jx) = delete_branch(history, j, x);
    let history_ik = merge_branches(i, j, k, &history_j);
    let h_m = split_branch(e, m, f, &history_ik, l_em, l_ef - l_em, seq_len_e, a_em, a_ef);
    Some(add_branch(m, x, &h_m, &history_x, l_mx, a_ex))
}

/// Port of `pullUp` (ts/carried-clv.ts:79): LOG-space child→parent message,
/// `out[s] = logSumExp_t (log_mat[s][t] + vec[t])`.  Single-class (bs=A), `log_mat`
/// flat row-major (`log_mat[s*a+t] = ln P(s→t)`).
fn pull_up_log(log_mat: &[f64], vec: &[f64], a: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; a];
    let mut terms = vec![0.0f64; a];
    for s in 0..a {
        for t in 0..a {
            terms[t] = log_mat[s * a + t] + vec[t];
        }
        out[s] = log_sum_exp(&terms);
    }
    out
}

/// Port of `pullUpLogViaProb` (ts/reattach-peel-probspace.ts:226): propagate a LOG-space
/// message over a branch via the prob-space transition, with a max-shift for range.
/// `vecProb[t]=exp(log_vec[t]−vmax)` (0 at −∞); `msg[s]=Σ_t exp(log_mat[s][t])·vecProb[t]`;
/// `out[s]=ln(msg[s])+vmax` (−∞ if msg≤0).  The exp of `log_mat` matches TS `flatProbExp`.
fn pull_up_log_via_prob(log_mat: &[f64], log_vec: &[f64], a: usize) -> Vec<f64> {
    let mut vmax = f64::NEG_INFINITY;
    for &v in log_vec.iter() {
        if v > vmax {
            vmax = v;
        }
    }
    if vmax == f64::NEG_INFINITY {
        return vec![f64::NEG_INFINITY; a];
    }
    let mut vec_prob = vec![0.0f64; a];
    for t in 0..a {
        vec_prob[t] = if log_vec[t] == f64::NEG_INFINITY {
            0.0
        } else {
            (log_vec[t] - vmax).dexp()
        };
    }
    let mut out = vec![0.0f64; a];
    for s in 0..a {
        let mut msg = 0.0f64;
        for t in 0..a {
            msg += log_mat[s * a + t].dexp() * vec_prob[t];
        }
        out[s] = if msg > 0.0 { msg.dln() + vmax } else { f64::NEG_INFINITY };
    }
    out
}

/// Flatten a `DMatrix` (from `ReversibleExp`) to a row-major `a·a` Vec.
fn flatten_amat(m: &nalgebra::DMatrix<f64>, a: usize) -> Vec<f64> {
    let mut f = vec![0.0f64; a * a];
    for i in 0..a {
        for jj in 0..a {
            f[i * a + jj] = m[(i, jj)];
        }
    }
    f
}

/// `ReversibleExp` on the SCALED generator `s·Q` (off-diagonals ×s, `diag_i = −Σ_{j≠i} s·Q_ij`
/// with j ascending — byte-identical to TS `scaleDenseRateMatrix`/`setNegativeDiagonal`, the P0.3
/// scale-then-exp discipline).  Shared by `build_felsenstein_params_mixture` and the carried-CLV
/// scorer's per-class pendant/half matrices.
fn scaled_rev(q_row_major: &[f64], pi: &[f64], s: f64, a: usize) -> ReversibleExp {
    let mut scaled = vec![0.0f64; a * a];
    for i in 0..a {
        let mut diag = 0.0f64;
        for jj in 0..a {
            if i != jj {
                let v = q_row_major[i * a + jj] * s;
                scaled[i * a + jj] = v;
                diag -= v;
            }
        }
        scaled[i * a + i] = diag;
    }
    ReversibleExp::new(&nalgebra::DMatrix::from_row_slice(a, a, &scaled), pi)
}

/// The per-class pendant/half branch matrix as a BLOCK-DIAGONAL `aug×aug` (row-major) LOG matrix:
/// block `c` = `log exp(scaled_c·Q·len)` on `[c·A, c·A+A)`, off-block = −∞.  The block-diagonal −∞
/// makes the flat `pull_up_log`/`pull_up_log_via_prob` (which logSumExp over the from-index) confine
/// each pull-up WITHIN its rate class — i.e. the mixture never mixes classes across the pendant edge
/// (matching TS `logExpMatrixBlocks` + per-block `pullUp`).  For a single block this is EXACTLY
/// `flatten_amat(rev.log_exp_at(len), A)` (aug=A, no off-block) ⇒ the single-class path is byte-identical.
fn mixture_logexp_blockdiag(revs: &[Option<ReversibleExp>], len: f64, block_a: usize, aug: usize) -> Vec<f64> {
    let mut out = vec![NEG_INF; aug * aug];
    for (bi, rev) in revs.iter().enumerate() {
        let base_r = bi * block_a;
        match rev {
            Some(r) => {
                let le = r.log_exp_at(len);
                for i in 0..block_a {
                    for jj in 0..block_a {
                        out[(base_r + i) * aug + (base_r + jj)] = le[(i, jj)];
                    }
                }
            }
            None => {
                // invariant class: exp(0·t) = I ⇒ 0 on the (block) diagonal, −∞ off (already set).
                for i in 0..block_a {
                    out[(base_r + i) * aug + (base_r + i)] = 0.0;
                }
            }
        }
    }
    out
}

/// Per-class `ReversibleExp` for the carried-CLV pendant/half matrices.  Gated so the SINGLE-CLASS
/// (trivial-mix) path is byte-identical: it uses the RAW `q` (the exact matrix `build_felsenstein_params`
/// / the former `self.rev` used), NOT the `scaled_rev(…, 1.0)` rebuild (whose recomputed diagonal could
/// drift by a ULP).  The mixture path builds one `scaled_rev` per `Scaled` block (Invariant ⇒ None).
fn build_scorer_revs(q_row_major: &[f64], pi: &[f64], mix: MixtureCfg, a: usize) -> Vec<Option<ReversibleExp>> {
    if mix.is_trivial() {
        vec![Some(ReversibleExp::new(&nalgebra::DMatrix::from_row_slice(a, a, q_row_major), pi))]
    } else {
        mix.blocks()
            .iter()
            .map(|b| match b.kind {
                RateBlockKind::Invariant => None,
                RateBlockKind::Scaled(s) => Some(scaled_rev(q_row_major, pi, s, a)),
            })
            .collect()
    }
}

/// The reusable carried-CLV scorer for pruning `x` off `j` in `base` — shared setup
/// (contracted T′ + pendant X + `logP_pendant`) computed once; `score_edge(l,n)` scores
/// each candidate.  Mirrors `makeCarriedCLVScorer` (ts/carried-clv.ts:109).  `None` if `j`
/// is not degree-3 after removing `x` (the batch-path precondition; TS falls back per-edge).
struct CarriedClvScorer {
    base: History,
    j: Node,
    x: Node,
    i_anchor: Node,
    l_jx: f64,
    a: usize,        // CLV dimension = aug = n_blocks·block_a (= block_a for the trivial single class)
    block_a: usize,  // per-class alphabet size (A)
    n_blocks: usize, // rate-mixture class count (C); 1 for single-class
    revs: Vec<Option<ReversibleExp>>, // per-class scaled generators (pendant/half exp); [Some(raw-q)] when trivial
    tp_root: Node,
    tp_params: FelsensteinParams,
    tp_branch: ProbspaceBranchMatrices,
    tp_dir: Directed,
    tp_node_set: FxHashSet<Node>,
    tp_parent: FxHashMap<Node, Node>,
    log_pi: Vec<f64>,
    x_nodes: FxHashSet<Node>,
    x_params: Option<FelsensteinParams>,
    x_branch: Option<ProbspaceBranchMatrices>,
    x_dir: Option<Directed>,
    x_postorder_set: Option<FxHashSet<Node>>,
    logp_pendant: Vec<f64>, // flat a·a = log_exp_at(l_jx)
    obs_table: ObsTable,    // §27 IUPAC: CSR observed→augmented expansion for the x-leaf peel (peel_x)
    // Candidate-invariant CONTENT caches (the amortization TS's makeCarriedCLVScorer has via
    // upDownCache / colProbCache / clvXCache / xColProbCache): T′ is FIXED across candidate edges, so the
    // per-column T′ up-down sweep + x-subtree peel are a pure function of the column's CONTENT — memoise by
    // content ⇒ the per-column O(A²) DP is paid ONCE across all N candidates, not per candidate (was
    // O(N²·C·A²), an asymptotic regression vs TS's O(N·C·A²); §18 fix 2).  Pure memoization ⇒ bit-neutral
    // (a hit returns the value a recompute would); a canonical sorted key hits at least as often as TS's
    // order-dependent string key.  RefCell ⇒ score_edge stays &self.
    up_down_cache: RefCell<FxHashMap<Vec<(Node, i32)>, (Vec<f64>, Vec<f64>)>>,
    col_prob_cache: RefCell<FxHashMap<Vec<(Node, i32)>, f64>>,
    clv_x_cache: RefCell<FxHashMap<Vec<(Node, i32)>, Vec<f64>>>,
    x_col_prob_cache: RefCell<FxHashMap<Vec<(Node, i32)>, f64>>,
}

impl CarriedClvScorer {
    /// Canonical content key for the T′-restricted column: sorted `(node, residue|−1)` over the column's
    /// nodes that are in T′ (−1 = present-without-residue = internal, TS's `'I'`).  Fully determines the
    /// `(nodes, leaf_residues)` the sweep/col-prob depend on, so it is a sound memo key.
    fn tp_content_key(&self, col: &[(Node, usize)], res: &FxHashMap<Node, u32>) -> Vec<(Node, i32)> {
        let mut k: Vec<(Node, i32)> = col
            .iter()
            .filter(|&&(nn, _)| self.tp_node_set.contains(&nn))
            .map(|&(nn, _)| (nn, res.get(&nn).map(|&s| s as i32).unwrap_or(-1)))
            .collect();
        k.sort_unstable();
        k
    }
    /// Canonical content key for the x-subtree-restricted column (same shape, over `x_nodes`).
    fn x_content_key(&self, col: &[(Node, usize)], res: &FxHashMap<Node, u32>) -> Vec<(Node, i32)> {
        let mut k: Vec<(Node, i32)> = col
            .iter()
            .filter(|&&(nn, _)| self.x_nodes.contains(&nn))
            .map(|&(nn, _)| (nn, res.get(&nn).map(|&s| s as i32).unwrap_or(-1)))
            .collect();
        k.sort_unstable();
        k
    }
    fn new(base: &History, j: Node, x: Node, q: &[f64], pi: &[f64], mix: MixtureCfg, table: &ObsTable) -> Option<CarriedClvScorer> {
        let block_a = pi.len();
        let n_blocks = mix.block_count();
        let a = n_blocks * block_a; // CLV dimension (augmented under a mixture)
        let blocks = mix.blocks();
        // Per-class scaled generators for the pendant/half block-diagonal exp matrices (raw-q when trivial).
        let revs = build_scorer_revs(q, pi, mix, block_a);
        let (history_j, history_x, l_jx) = delete_branch(base, j, x);
        let nbrs: Vec<Node> =
            neighbours_of(j, &base.tree).into_iter().filter(|&v| v != x).collect();
        if nbrs.len() != 2 {
            return None; // scorer valid only for degree-3 j (batch-path precondition)
        }
        let (i_anchor, k_anchor) = (nbrs[0], nbrs[1]);
        let contracted = merge_branches(i_anchor, j, k_anchor, &history_j);
        let tp = &contracted.tree;
        let mut tp_nodes: Vec<Node> = get_tree_nodes(tp).into_iter().collect();
        tp_nodes.sort_unstable();
        let tp_node_set: FxHashSet<Node> = tp_nodes.iter().copied().collect();
        // rootTp = first ascending degree≥2 node, else canonical (max) — matches TS :129.
        let tp_root = tp_nodes
            .iter()
            .copied()
            .find(|&v| degree(v, tp) >= 2)
            .unwrap_or_else(|| canonical_root(tp));
        // Params: single-class build for the trivial mix (UNTOUCHED ⇒ byte-identical); the C-block
        // augmented build otherwise (block_size stays A, alphabet C·A, block-diagonal transitions).
        let (tp_params, tp_branch) = if mix.is_trivial() {
            build_felsenstein_params(&contracted, tp_root, q, pi, table)
        } else {
            build_felsenstein_params_mixture(&contracted, tp_root, q, pi, &blocks, table)
        };
        let tp_dir = directed_topology(tp, tp_root);
        let tp_parent = tp_dir.parent.clone();
        let log_pi = tp_params.log_pi.clone();
        let mut x_nodes: FxHashSet<Node> = get_tree_nodes(&history_x.tree);
        if history_x.tree.is_empty() {
            x_nodes.insert(x);
        }
        let (x_params, x_branch, x_dir, x_postorder_set) = if history_x.tree.is_empty() {
            (None, None, None, None)
        } else {
            let (xp, xb) = if mix.is_trivial() {
                build_felsenstein_params(&history_x, x, q, pi, table)
            } else {
                build_felsenstein_params_mixture(&history_x, x, q, pi, &blocks, table)
            };
            let xd = directed_topology(&history_x.tree, x);
            let xset: FxHashSet<Node> = xp.postorder.iter().copied().collect();
            (Some(xp), Some(xb), Some(xd), Some(xset))
        };
        let logp_pendant = mixture_logexp_blockdiag(&revs, l_jx, block_a, a);
        Some(CarriedClvScorer {
            base: base.clone(),
            j,
            x,
            i_anchor,
            l_jx,
            a,
            block_a,
            n_blocks,
            revs,
            tp_root,
            tp_params,
            tp_branch,
            tp_dir,
            tp_node_set,
            tp_parent,
            log_pi,
            x_nodes,
            x_params,
            x_branch,
            x_dir,
            x_postorder_set,
            logp_pendant,
            obs_table: table.clone(),
            up_down_cache: RefCell::new(FxHashMap::default()),
            col_prob_cache: RefCell::new(FxHashMap::default()),
            clv_x_cache: RefCell::new(FxHashMap::default()),
            x_col_prob_cache: RefCell::new(FxHashMap::default()),
        })
    }

    /// LOG-space CLV at x over the pendant X subtree (`peelX`, ts/carried-clv.ts:416).
    /// The leaf case (`x_params == None`) needs no scratch (`log_scratch` may be `None`).
    fn peel_x(&self, res: &FxHashMap<Node, u32>, col: &[(Node, usize)], log_scratch: Option<&mut crate::felsenstein::FelsensteinScratch>) -> Vec<f64> {
        match &self.x_params {
            None => {
                // leaf: one-hot log over the observed symbol, BROADCAST to every rate class (the blocky
                // invMap = {c·A+obs : c} — the leaf residue appears in each class block); gap → all zeros.
                let mut vv = vec![f64::NEG_INFINITY; self.a];
                match res.get(&self.x) {
                    // §27 IUPAC: light_up expands the observed symbol via the CSR table (degenerate →
                    // its constituent bases, broadcast to every class block); empty table ⇒ legacy
                    // `c·block_a + obs`.
                    Some(&obs) => light_up(obs as u8, self.a, self.block_a, &self.obs_table, |k| vv[k] = 0.0),
                    None => vv.iter_mut().for_each(|e| *e = 0.0),
                }
                vv
            }
            Some(xp) => {
                let scratch = log_scratch.expect("subtree peelX requires a log-space scratch");
                let xset = self.x_postorder_set.as_ref().unwrap();
                let mut xnodes = Vec::new();
                for &(nn, _) in col {
                    if xset.contains(&nn) {
                        xnodes.push(nn);
                    }
                }
                let mut xlr = Vec::new();
                for (&nn, &s) in res {
                    if xset.contains(&nn) {
                        xlr.push((nn, s as u8));
                    }
                }
                crate::felsenstein::column_log_profile_into(xp, &xnodes, &xlr, self.x, scratch);
                scratch.node_profile(self.x).to_vec()
            }
        }
    }

    fn score_edge(&self, l: Node, n: Node) -> f64 {
        let a = self.a;
        let l_ln = match self.base.branch_length.get(&make_branch_key(l, n)) {
            Some(&v) => v,
            None => return NEG_INF,
        };
        let hp = match build_carried_hprime(self.i_anchor, self.j, self.x, l, n, &self.base, 0.5 * l_ln, self.l_jx) {
            Some(h) => h,
            None => return NEG_INF,
        };
        let half = mixture_logexp_blockdiag(&self.revs, 0.5 * l_ln, self.block_a, a);
        // v = child (deeper) endpoint of (l,n) in T′ rooting: parentOf[l]==n ? l : n.
        let v = if self.tp_parent.get(&l) == Some(&n) { l } else { n };

        let n_tp = self.tp_params.n_nodes;
        let mut tp_ps = FelsensteinProbspaceScratch::new(n_tp, a);
        let mut ud = crate::felsenstein_probspace::FelsensteinUpDownScratch::new(n_tp, a);
        let mut down_out = vec![0.0f64; n_tp * a];
        let mut restatp_out = vec![0.0f64; n_tp * a];
        let mut x_log = self
            .x_params
            .as_ref()
            .map(|xp| crate::felsenstein::FelsensteinScratch::new(xp.n_nodes, a));
        let mut x_ps = self
            .x_params
            .as_ref()
            .map(|xp| FelsensteinProbspaceScratch::new(xp.n_nodes, a));

        let root = canonical_root(&hp.tree);
        let dir = directed_topology(&hp.tree, root);
        let post = postorder(&hp.tree, root);
        let msa = build_msa(&hp, root, &dir, &post);
        let mut total = 0.0f64;
        for col in &msa {
            let present: FxHashSet<Node> = col.iter().map(|&(nn, _)| nn).collect();
            let mut res: FxHashMap<Node, u32> = FxHashMap::default();
            for &(nn, pos) in col {
                if let Some(seq) = hp.seqs.get(&nn) {
                    if pos < seq.len() {
                        res.insert(nn, seq[pos]);
                    }
                }
            }
            let has_tp = present.iter().any(|nn| self.tp_node_set.contains(nn));
            let has_x = present.iter().any(|nn| self.x_nodes.contains(nn));
            if !has_x {
                // x-absent: T′ column prob (m marginalises exactly by CK).  Cached by T′-content
                // (candidate-invariant): the col-prob is a pure function of the T′-restricted content.
                if has_tp {
                    let key = self.tp_content_key(col, &res);
                    let cached = self.col_prob_cache.borrow().get(&key).copied();
                    let v = cached.unwrap_or_else(|| {
                        let (nodes, lr) = self.tp_restrict(col, &res);
                        let present_tp: FxHashSet<Node> = nodes.iter().copied().collect();
                        let sroot = subtree_root(&present_tp, self.tp_root, &self.tp_dir);
                        let v = column_log_prob_probspace(&self.tp_params, &self.tp_branch, &nodes, &lr, sroot, &mut tp_ps);
                        self.col_prob_cache.borrow_mut().insert(key, v);
                        v
                    });
                    total += v;
                }
            } else if !has_tp {
                // pure x-insertion column.  Cached by x-content (candidate-invariant).
                let key = self.x_content_key(col, &res);
                let cached = self.x_col_prob_cache.borrow().get(&key).copied();
                let v = cached.unwrap_or_else(|| {
                    let v = self.get_x_col_prob(col, &res, x_ps.as_mut(), x_log.as_mut());
                    self.x_col_prob_cache.borrow_mut().insert(key, v);
                    v
                });
                total += v;
            } else {
                // both present: combine at m.  The x-subtree peel (clv_x) is cached by x-content, and the
                // T′ up-down sweep by T′-content — both candidate-invariant, so each is paid ONCE across
                // all N candidate edges instead of per edge (§18 fix 2).  Only the edge-specific v-slice
                // read + the half-exp pull differ per candidate.
                let xkey = self.x_content_key(col, &res);
                let cached_clv = self.clv_x_cache.borrow().get(&xkey).cloned();
                let clv_x = cached_clv.unwrap_or_else(|| {
                    let v = self.peel_x(&res, col, x_log.as_mut());
                    self.clv_x_cache.borrow_mut().insert(xkey, v.clone());
                    v
                });
                let x_msg = pull_up_log(&self.logp_pendant, &clv_x, a);
                let tkey = self.tp_content_key(col, &res);
                if !self.up_down_cache.borrow().contains_key(&tkey) {
                    let (nodes, lr) = self.tp_restrict(col, &res);
                    updown_column_probspace_into(&self.tp_params, &self.tp_branch, &nodes, &lr, self.tp_root, &mut ud, &mut down_out, &mut restatp_out, None);
                    self.up_down_cache.borrow_mut().insert(tkey.clone(), (down_out.clone(), restatp_out.clone()));
                }
                let vb = (v as usize) * a;
                let (down_msg, rest_msg) = {
                    let cache = self.up_down_cache.borrow();
                    let (down_arr, restatp_arr) = cache.get(&tkey).unwrap();
                    (
                        pull_up_log_via_prob(&half, &down_arr[vb..vb + a], a),
                        pull_up_log_via_prob(&half, &restatp_arr[vb..vb + a], a),
                    )
                };
                let mut terms = vec![0.0f64; a];
                for s in 0..a {
                    terms[s] = self.log_pi[s] + down_msg[s] + rest_msg[s] + x_msg[s];
                }
                total += log_sum_exp(&terms);
            }
        }
        if total.is_finite() {
            total
        } else {
            NEG_INF
        }
    }

    /// Port of TS `makeCarriedCLVScorer.scoreExternalHPrime` (ts/carried-clv.ts:232-260): the reattach
    /// WEIGHT substitution term `logSub(hp)` for an EXTERNALLY-supplied realigned history `hp` (x grafted
    /// at split node `m` on edge (l,n)), scored via the SHARED T′ up-down peel at hp's OWN geometry.  This
    /// is the runner's `substLogSubFast` (useFastLogSub) — the engine mirrors it (instead of the exact
    /// full peel `log_sub_history_mix`) so the reattachMtm/pruneGraft weight `logLHPrime` is BIT-IDENTICAL
    /// to runMCMC.  Reuses the same candidate-invariant caches as [`score_edge`]; DIFFERS from it in: the
    /// split lengths are READ FROM `hp` (the (l,m)/(m,n)/(m,x) branches, NOT the midpoint ½ℓ / l_jx), so the
    /// down/rest/pendant pulls use three SEPARATE exp matrices; and — matching TS — ALL THREE pulls use
    /// `pull_up_log_via_prob` (the probspace pull), including x (score_edge used `pull_up_log` + the fixed
    /// `logp_pendant`).
    fn score_external_hprime(&self, hp: &History, m: Node, l: Node, n: Node) -> f64 {
        let a = self.a;
        let l_lm = hp.branch_length.get(&make_branch_key(l, m)).copied();
        let l_mn = hp.branch_length.get(&make_branch_key(m, n)).copied();
        let l_mx = hp.branch_length.get(&make_branch_key(m, self.x)).copied();
        let (l_lm, l_mn, l_mx) = match (l_lm, l_mn, l_mx) {
            (Some(a), Some(b), Some(c)) => (a, b, c),
            _ => return NEG_INF,
        };
        // v = the T′-child (deeper) endpoint of edge (l,n) in T′ rooting: parentOf[l]==n ? l : n.
        let v = if self.tp_parent.get(&l) == Some(&n) { l } else { n };
        let down_len = if v == l { l_lm } else { l_mn }; // m-to-v distance (down.get(v) is v's inside)
        let rest_len = if v == l { l_mn } else { l_lm }; // m-to-other distance (restAtP.get(v))
        let half_down = mixture_logexp_blockdiag(&self.revs, down_len, self.block_a, a);
        let half_rest = mixture_logexp_blockdiag(&self.revs, rest_len, self.block_a, a);
        let x_pend = mixture_logexp_blockdiag(&self.revs, l_mx, self.block_a, a);

        let n_tp = self.tp_params.n_nodes;
        let mut tp_ps = FelsensteinProbspaceScratch::new(n_tp, a);
        let mut ud = crate::felsenstein_probspace::FelsensteinUpDownScratch::new(n_tp, a);
        let mut down_out = vec![0.0f64; n_tp * a];
        let mut restatp_out = vec![0.0f64; n_tp * a];
        let mut x_log = self
            .x_params
            .as_ref()
            .map(|xp| crate::felsenstein::FelsensteinScratch::new(xp.n_nodes, a));
        let mut x_ps = self
            .x_params
            .as_ref()
            .map(|xp| FelsensteinProbspaceScratch::new(xp.n_nodes, a));

        let root = canonical_root(&hp.tree);
        let dir = directed_topology(&hp.tree, root);
        let post = postorder(&hp.tree, root);
        let msa = build_msa(hp, root, &dir, &post);
        let mut total = 0.0f64;
        for col in &msa {
            let present: FxHashSet<Node> = col.iter().map(|&(nn, _)| nn).collect();
            let mut res: FxHashMap<Node, u32> = FxHashMap::default();
            for &(nn, pos) in col {
                if let Some(seq) = hp.seqs.get(&nn) {
                    if pos < seq.len() {
                        res.insert(nn, seq[pos]);
                    }
                }
            }
            let has_tp = present.iter().any(|nn| self.tp_node_set.contains(nn));
            let has_x = present.iter().any(|nn| self.x_nodes.contains(nn));
            if !has_x {
                if has_tp {
                    let key = self.tp_content_key(col, &res);
                    let cached = self.col_prob_cache.borrow().get(&key).copied();
                    let vv = cached.unwrap_or_else(|| {
                        let (nodes, lr) = self.tp_restrict(col, &res);
                        let present_tp: FxHashSet<Node> = nodes.iter().copied().collect();
                        let sroot = subtree_root(&present_tp, self.tp_root, &self.tp_dir);
                        let vv = column_log_prob_probspace(&self.tp_params, &self.tp_branch, &nodes, &lr, sroot, &mut tp_ps);
                        self.col_prob_cache.borrow_mut().insert(key, vv);
                        vv
                    });
                    total += vv;
                }
            } else if !has_tp {
                let key = self.x_content_key(col, &res);
                let cached = self.x_col_prob_cache.borrow().get(&key).copied();
                let vv = cached.unwrap_or_else(|| {
                    let vv = self.get_x_col_prob(col, &res, x_ps.as_mut(), x_log.as_mut());
                    self.x_col_prob_cache.borrow_mut().insert(key, vv);
                    vv
                });
                total += vv;
            } else {
                // both present: combine at m.  x-msg, down-msg, rest-msg ALL via the probspace pull
                // (`pullUpLogViaProb`), matching TS scoreExternalHPrime (NOT score_edge's `pull_up_log` for x).
                let xkey = self.x_content_key(col, &res);
                let cached_clv = self.clv_x_cache.borrow().get(&xkey).cloned();
                let clv_x = cached_clv.unwrap_or_else(|| {
                    let vv = self.peel_x(&res, col, x_log.as_mut());
                    self.clv_x_cache.borrow_mut().insert(xkey, vv.clone());
                    vv
                });
                let x_msg = pull_up_log_via_prob(&x_pend, &clv_x, a);
                let tkey = self.tp_content_key(col, &res);
                if !self.up_down_cache.borrow().contains_key(&tkey) {
                    let (nodes, lr) = self.tp_restrict(col, &res);
                    updown_column_probspace_into(&self.tp_params, &self.tp_branch, &nodes, &lr, self.tp_root, &mut ud, &mut down_out, &mut restatp_out, None);
                    self.up_down_cache.borrow_mut().insert(tkey.clone(), (down_out.clone(), restatp_out.clone()));
                }
                let vb = (v as usize) * a;
                let (down_msg, rest_msg) = {
                    let cache = self.up_down_cache.borrow();
                    let (down_arr, restatp_arr) = cache.get(&tkey).unwrap();
                    (
                        pull_up_log_via_prob(&half_down, &down_arr[vb..vb + a], a),
                        pull_up_log_via_prob(&half_rest, &restatp_arr[vb..vb + a], a),
                    )
                };
                let mut terms = vec![0.0f64; a];
                for s in 0..a {
                    terms[s] = self.log_pi[s] + down_msg[s] + rest_msg[s] + x_msg[s];
                }
                total += log_sum_exp(&terms);
            }
        }
        if total.is_finite() {
            total
        } else {
            NEG_INF
        }
    }

    /// Restrict a column to the T′ node set: `(column_nodes, leaf_residues)`.
    fn tp_restrict(&self, col: &[(Node, usize)], res: &FxHashMap<Node, u32>) -> (Vec<Node>, Vec<(Node, u8)>) {
        let mut nodes = Vec::new();
        for &(nn, _) in col {
            if self.tp_node_set.contains(&nn) {
                nodes.push(nn);
            }
        }
        let mut lr = Vec::new();
        for (&nn, &s) in res {
            if self.tp_node_set.contains(&nn) {
                lr.push((nn, s as u8));
            }
        }
        (nodes, lr)
    }

    fn get_x_col_prob(
        &self, col: &[(Node, usize)], res: &FxHashMap<Node, u32>,
        x_ps: Option<&mut FelsensteinProbspaceScratch>,
        x_log: Option<&mut crate::felsenstein::FelsensteinScratch>,
    ) -> f64 {
        match &self.x_params {
            None => {
                // leaf: combinePi(peelX) = logSumExp_s(logPi[s] + oneHot) = log π(obs).
                let _ = x_ps; // unused on the leaf path
                let clv = self.peel_x(res, col, x_log); // leaf peelX ignores the scratch
                let mut terms = vec![0.0f64; self.a];
                for s in 0..self.a {
                    terms[s] = self.log_pi[s] + clv[s];
                }
                log_sum_exp(&terms)
            }
            Some(xp) => {
                let xb = self.x_branch.as_ref().unwrap();
                let xd = self.x_dir.as_ref().unwrap();
                let xset = self.x_postorder_set.as_ref().unwrap();
                let mut xnodes = Vec::new();
                for &(nn, _) in col {
                    if xset.contains(&nn) {
                        xnodes.push(nn);
                    }
                }
                let mut xlr = Vec::new();
                for (&nn, &s) in res {
                    if xset.contains(&nn) {
                        xlr.push((nn, s as u8));
                    }
                }
                let present_x: FxHashSet<Node> = xnodes.iter().copied().collect();
                let sroot = subtree_root(&present_x, self.x, xd);
                column_log_prob_probspace(xp, xb, &xnodes, &xlr, sroot, x_ps.expect("subtree x needs a probspace scratch"))
            }
        }
    }
}

/// WASM/test entry: build the carried-CLV scorer for pruning `(j,x)` in the serialized
/// history and return `scoreEdge(l,n)` (β-less carried substitution logSub).  Parity
/// target: TS `makeCarriedCLVScorer(base,j,x,params).scoreEdge(l,n)`.
pub fn engine_carried_clv_score_edge(
    d: &HistoryData, j: Node, x: Node, l: Node, n: Node, q: &[f64], pi: &[f64],
) -> f64 {
    let base = History::from_data(d);
    match CarriedClvScorer::new(&base, j, x, q, pi, MixtureCfg::trivial(), &ObsTable::default()) {
        Some(scorer) => scorer.score_edge(l, n),
        None => NEG_INF,
    }
}

/// MIXTURE variant of the carried-CLV score_edge validation entry: score under a +Γ/+I rate mixture
/// (`gamma_alpha`/`gamma_k`/`p_inv`).  Parity target: TS `makeCarriedCLVScorer(base,j,x,params)` with
/// `params.sub` a BlockyRateMatrix (the +Γ/+I fold in `tkf92ParamsFromState`).  `p_inv≤0 ∧ gamma_k≤1`
/// ⇒ trivial mix ⇒ byte-identical to `engine_carried_clv_score_edge`.
#[allow(clippy::too_many_arguments)]
pub fn engine_carried_clv_score_edge_mix(
    d: &HistoryData, j: Node, x: Node, l: Node, n: Node, q: &[f64], pi: &[f64],
    p_inv: f64, gamma_alpha: f64, gamma_k: usize,
) -> f64 {
    let base = History::from_data(d);
    let mix = MixtureCfg { p_inv, gamma_alpha, gamma_k };
    match CarriedClvScorer::new(&base, j, x, q, pi, mix, &ObsTable::default()) {
        Some(scorer) => scorer.score_edge(l, n),
        None => NEG_INF,
    }
}

#[allow(clippy::too_many_arguments)]
fn prune_graft_move(
    history: &mut History, cur_ll: &mut f64, child: &mut MersenneTwister,
    q: &[f64], pi: &[f64], scorer_q: &[f64], scorer_pi: &[f64], lambda: f64, mu: f64, r_frag: f64,
    // The reattach_weight's prior_prime/prior_hist use the FULL `engine_prior` (= TS `priorLogProb`:
    // sub +I/+Γ + indel-rates + bl), NOT bl alone.  These terms are history-independent (a topology move
    // leaves the params fixed) so they CANCEL mathematically in logZF−logZR — but only in exact arithmetic;
    // TS includes them in EACH trial's weight, so `logSumExp(w_k + c) ≠ c + logSumExp(w_k)` in float.  The
    // engine must add the SAME `c` to bit-match TS's recorded logHR (the +Γ reattach 2.84e-14 residual; the
    // earlier "_indel_h inert" claim was wrong — it cancels in value, not in float rounding). The GY94 ω/κ
    // prior is threaded (`gy94`) for the SAME reason (GY94 × topology gate). GTR-prior is still None here (a
    // GTR+reattach chain's gtr-prior would also need threading — deferred, no regression: GTR × topology
    // is not yet gated, unlike GY94 × topology which is).
    bl_prior_rate: Option<f64>, indel_h: Option<f64>, sub: SubModel, gtr: GtrPriorArgs, gy94: Gy94PriorArgs, caps: CapCfg, attach_likelihood: Option<f64>, table: &ObsTable,
    indel_factor: &IndelFactor,
) -> (u8, f64, bool) {
    const MT: u8 = 8; // pruneGraft move-type code
    // 1. attachment — 3 child draws (j, x, candidate) on the reachable path.  Uniform (config default)
    //    or likelihood-weighted ∝exp(β·carried-logSub) (`--reattach-attach likelihood`, CLI default —
    //    D3); likelihood consumes only 2 + rejects when no candidate is scorable (Z non-finite), per TS.
    let att = match match attach_likelihood {
        Some(beta) => propose_attachment_point_likelihood(&mut || child.random(), history, beta, scorer_q, scorer_pi, sub.mix, table),
        None => propose_attachment_point(&mut || child.random(), history),
    } {
        Some(a) => a,
        None => return (MT, NEG_INF, false), // rejectP (no wrapper/forward/select/accept draws)
    };
    let (i, j, x, k, l, n) = (att.i, att.j, att.x, att.k, att.l, att.n);
    // 2. undated wrapper, inherited pendant: l_lm = rng()·lenLn (1 draw), l_mx = lenJx (no draw).
    let len_ln = *history.branch_length.get(&make_branch_key(l, n)).unwrap();
    let len_jx = *history.branch_length.get(&make_branch_key(j, x)).unwrap();
    let len_ik = *history.branch_length.get(&make_branch_key(i, j)).unwrap()
        + *history.branch_length.get(&make_branch_key(j, k)).unwrap();
    let l_lm = child.random() * len_ln;
    let l_mx = len_jx;
    // inherited-pendant scalar densities: logQ = q(l_mx|lPend)/lenLn = −ln(lenLn) (q=0 inherited).
    let log_q = -(len_ln.dln());
    let log_q_tilde = -(len_ik.dln());
    // 3. forward breakdown (SamplePaths + SampleMidpoint draws; includes the over-length guard).
    let bd = prune_graft_forward(child, i, j, x, l, n, history, l_lm, l_mx, q, pi, lambda, mu, r_frag, sub.mix, caps, table, indel_factor);
    // reattachWeight (shared with reattachMtm): W = (logLHPrime − alignFwd) + prior(H') + destLiftSum
    // − midFwd − logQ; W̃ = (logLHistory − alignRev) + prior(H) + srcLiftSum − midRev − logQTilde.
    // For PG alignFwd/Rev=0 and destLift/srcLift = the raw SamplePaths densities.
    let prior_prime = if bd.valid { engine_prior(&bd.h_prime, lambda, mu, r_frag, bl_prior_rate, indel_h, sub, gtr, gy94) } else { 0.0 };
    let prior_hist = engine_prior(history, lambda, mu, r_frag, bl_prior_rate, indel_h, sub, gtr, gy94);
    let (log_w, log_w_home) = reattach_weight(&bd, prior_prime, prior_hist, log_q, log_q_tilde);
    // logZF = logSumExp([logW]) (K=1).  Non-finite ⇒ reject with NO select/accept draw.
    let log_zf = log_w; // single-element logSumExp = the element
    if !log_zf.is_finite() {
        return (MT, NEG_INF, false);
    }
    // 4. select k* ∝ W (K=1 ⇒ always index 0) — 1 draw (consumed even though the pick is forced).
    let _target_sel = child.random().dln() + log_zf;
    // star = the single candidate; bd.valid ⇒ (logZF finite already implies it).
    // reverse reference set (K−1=0 trials): refWs = [logWHome]; uniform ⇒ logAttach = 0.
    let log_zr = log_w_home;
    if !log_zr.is_finite() {
        return (MT, NEG_INF, false); // rejectP (select consumed, no accept draw)
    }
    // logAttach: 0 for uniform; `log q(rev) − log q(fwd)` for likelihood (D3).  No rng; a −∞
    // (fwd/rev target absent — TS throws → reject) rejects before the accept draw.
    let log_attach = match attach_likelihood {
        Some(beta) => attach_log_hr_likelihood(history, &bd.h_prime, i, j, x, k, l, n, beta, scorer_q, scorer_pi, sub.mix, table),
        None => 0.0,
    };
    if log_attach == f64::NEG_INFINITY {
        return (MT, NEG_INF, false);
    }
    let log_a = log_zf - log_zr + log_attach; // + hook(=0)
    // 5. accept — 1 draw (kernelAccept: acceptDraw < logA), then the post-accept length-cap flip
    //    (runner's respectsLengthCap on h_prime; the accept draw is consumed regardless).
    let accept_draw = child.random().dln();
    let accepted = accept_draw < log_a && respects_length_cap(&bd.h_prime, &caps);
    if accepted {
        *history = bd.h_prime;
        // cur_ll carries the LIKELIHOOD only; the topology logHR already scored bl_prior via reattach_weight.
        *cur_ll = engine_likelihood(history, &SubFactor::Folded { q, pi, mix: sub.mix }, indel_factor, table);
    }
    (MT, log_a, accepted)
}

/// reattachMtm — the DEFAULT topology mover (§15 D5): the realign=true, K-try, logNormal-multiplier-
/// pendant, uniform-attachment corner of `reattachMTMProposal` (ts/mcmc-runner.ts).  Child-rng order:
/// attachment (3) → K forward trials [each wrapper `l_lm`(1)+pendant `standard_normal` → the realign
/// forward SamplePaths(4-branch)+SplitAndAlign] → MTM select (1) → K−1 reverse trials [each on H′,
/// same shape] → accept (1).  W̃(home) of the selected trial seeds the reverse reference set.  logA =
/// logZF − logZR (+ logAttach=0 uniform).  Reject budget matches TS: logZF non-finite ⇒ reject with
/// no select/accept draw; select consumed then star-invalid / non-orientable-reverse / logZR
/// non-finite ⇒ reject with no accept draw.
#[allow(clippy::too_many_arguments)]
fn reattach_mtm_move(
    history: &mut History, cur_ll: &mut f64, child: &mut MersenneTwister,
    q: &[f64], pi: &[f64], scorer_q: &[f64], scorer_pi: &[f64], lambda: f64, mu: f64, r_frag: f64,
    bl_prior_rate: Option<f64>, indel_h: Option<f64>, sub: SubModel, gtr: GtrPriorArgs, gy94: Gy94PriorArgs, caps: CapCfg,
    k_tries: usize, pendant_sigma: f64, attach_likelihood: Option<f64>, table: &ObsTable,
    indel_factor: &IndelFactor,
    band_width: f64, // §X1 (Infinity ⇒ full ⇒ byte-identical)
    minimal_realign_envelope: bool, // §X2 (false ⇒ byte-identical)
    // Only the reattachMtm dispatch (MT9) threads the GLOBAL flank_erode here — matching TS reattachMtm
    // (core-moves.ts:260, the ONLY mover that threads minimalEnvFlankErode).  §X5 CAUTION: when SPRA
    // (pruneGraftAlign, K=1) is ported it will ALSO route through this fn, but TS SPRA (core-moves.ts:187)
    // threads minimalRealignEnvelope WITHOUT minimalEnvFlankErode ⇒ the SPRA caller MUST pass 0 here.
    minimal_env_flank_erode: usize,
) -> (u8, f64, bool) {
    const MT: u8 = 9; // reattachMtm move-type code
    // Attachment selection: uniform (config default) or likelihood-weighted ∝exp(β·carried-logSub)
    // (`--reattach-attach likelihood`, the CLI/production default — D3).  On the reachable path both
    // consume 3 child draws (j, x, candidate) ⇒ identical downstream rng; likelihood consumes only 2
    // and rejects when NO candidate is scorable (all-−∞ logits ⇒ Z non-finite ⇒ pick returns −1 with
    // no draw), matching TS `pickProportionalLog` (ts/mcmc-runner.ts:740).
    let att = match match attach_likelihood {
        Some(beta) => propose_attachment_point_likelihood(&mut || child.random(), history, beta, scorer_q, scorer_pi, sub.mix, table),
        None => propose_attachment_point(&mut || child.random(), history),
    } {
        Some(a) => a,
        None => return (MT, NEG_INF, false), // rejectP (no forward/select/accept)
    };
    let (i, j, x, k, l, n) = (att.i, att.j, att.x, att.k, att.l, att.n);
    let prior_hist = engine_prior(history, lambda, mu, r_frag, bl_prior_rate, indel_h, sub, gtr, gy94);

    // useFastLogSub (ts/mcmc-runner.ts): single-class + realign (always here) + K≥kStar(b), b=branch
    // count.  When on, the reattach WEIGHT logLHPrime is scored via the carried-CLV up-down peel — built
    // ONCE for the (j,x) prune (candidate-invariant across the K tries) — matching the runner bit-for-bit.
    // Off (mixture, or K<kStar) ⇒ None ⇒ the exact full peel (byte-identical to before).  A None scorer
    // (j not degree-3 ⇒ new() fails) also falls back to the exact peel, matching TS's null-scorer path.
    // Two DISTINCT gates (ts/mcmc-runner.ts): `use_edge_peel` = the realign-PROPOSAL edge peel (TS
    // `usePeel`, line 3068 — gated on subIsSingleClass ONLY, so ON for a single-class override like GY94);
    // `use_fast_logsub` = the WEIGHT logLHPrime carried-CLV shortcut (TS `useFastLogSub`, line 3141 — ALSO
    // requires `factorOverrides.size == 0` ⇒ OFF for GY94, which then scores logLHPrime via the exact full
    // peel over the CURRENT-ω override `q`).  Conflating them (the pre-GY94 `use_fast`) would peel the
    // emission over the current ω, not the base `scorer_q`.
    // §X2 DECOUPLING: the two fast paths share the base gate `single-class && K≥kStar` but have INDEPENDENT
    // extra conjuncts.  TS forces the realign-PROPOSAL edge peel (`usePeel`) OFF when a minimal-pins envelope
    // is active (buildMinimalEnv !== undefined, mcmc-runner.ts:3068) but KEEPS the WEIGHT carried-CLV shortcut
    // (`useFastLogSub`, :3141) ON — so they must NOT be derived from each other, else the weight logLHPrime
    // wrongly switches to the exact peel under minimal and diverges.
    let single_enough = sub.mix.is_trivial() && k_tries >= k_star(history.tree.len());
    let use_edge_peel = single_enough && !minimal_realign_envelope;
    // TS `useFastLogSub` (mcmc-runner.ts:3141) gates on `factorOverrides.size === 0` — ANY factor override
    // (sub via GY94, OR the indel-pairhmm override of MixFrag/Electric Monk) forces the exact peel.  So
    // disable the carried-CLV weight shortcut whenever the indel factor is an override, matching TS.  NOT
    // gated on minimal_realign_envelope (unlike use_edge_peel).
    let use_fast_logsub = single_enough && gy94.is_none() && indel_factor.is_rates();
    let fwd_scorer: Option<CarriedClvScorer> =
        if use_fast_logsub { CarriedClvScorer::new(history, j, x, q, pi, sub.mix, table) } else { None };

    // ── K forward trials: undated wrapper (l_lm + logNormal-multiplier pendant) → realign forward.
    let mut fwd: Vec<(f64, f64, PgaBreakdown)> = Vec::with_capacity(k_tries);
    for _ in 0..k_tries {
        let len_ln = *history.branch_length.get(&make_branch_key(l, n)).unwrap();
        let len_pend = *history.branch_length.get(&make_branch_key(j, x)).unwrap();
        let len_merge = *history.branch_length.get(&make_branch_key(i, j)).unwrap()
            + *history.branch_length.get(&make_branch_key(j, k)).unwrap();
        let l_lm = child.random() * len_ln;
        let l_mx = log_normal_multiplier_sample(&mut || child.random(), len_pend, pendant_sigma);
        let log_q = log_normal_multiplier_log_density(l_mx, len_pend, pendant_sigma) - len_ln.dln();
        let log_q_tilde = log_normal_multiplier_log_density(len_pend, l_mx, pendant_sigma) - len_merge.dln();
        let bd = prune_graft_align_forward(child, i, j, x, l, n, history, l_lm, l_mx, q, pi, scorer_q, scorer_pi, lambda, mu, r_frag, sub.mix, caps, fwd_scorer.as_ref(), use_edge_peel, table, None, indel_factor, band_width, minimal_realign_envelope, minimal_env_flank_erode);
        let prior_prime = if bd.valid { engine_prior(&bd.h_prime, lambda, mu, r_frag, bl_prior_rate, indel_h, sub, gtr, gy94) } else { 0.0 };
        let (log_w, log_w_home) = reattach_weight(&bd, prior_prime, prior_hist, log_q, log_q_tilde);
        fwd.push((log_w, log_w_home, bd));
    }
    let log_ws: Vec<f64> = fwd.iter().map(|f| f.0).collect();
    let log_zf = log_sum_exp(&log_ws);
    if !log_zf.is_finite() {
        return (MT, NEG_INF, false); // rejectP (no select/accept draw)
    }
    // ── MTM select k* ∝ W (1 draw).
    let target_sel = child.random().dln() + log_zf;
    let mut acc = NEG_INF;
    let mut star_idx = fwd.len() - 1;
    for t in 0..fwd.len() {
        acc = log_sum_exp(&[acc, log_ws[t]]);
        if acc >= target_sel {
            star_idx = t;
            break;
        }
    }
    if !fwd[star_idx].2.valid {
        return (MT, NEG_INF, false); // star invalid: select consumed, no accept draw
    }
    let star_log_w_home = fwd[star_idx].1;
    let h_prime = fwd[star_idx].2.h_prime.clone();

    // ── logAttach (attachment-selection Hastings) — computed HERE, before the reverse trials, to match
    // TS `logHRContribution` (ts/mcmc-runner.ts:3529, before the reverse-trials loop at :3531).  It
    // consumes NO rng.  0 for uniform (config default); `log q(rev) − log q(fwd)` for likelihood (D3,
    // the CLI default).  A −∞ (a fwd/rev target absent from its candidate set — TS THROWS there, and
    // its throw fires before the reverse trials) ⇒ reject with no reverse-trial / accept draws.
    let log_attach = match attach_likelihood {
        Some(beta) => attach_log_hr_likelihood(history, &h_prime, i, j, x, k, l, n, beta, scorer_q, scorer_pi, sub.mix, table),
        None => 0.0,
    };
    if log_attach == f64::NEG_INFINITY {
        return (MT, NEG_INF, false);
    }

    // ── Reverse reference set: home stratum (selected W̃) + K−1 reverse trials grafting x onto (i,k).
    let ik_key = make_branch_key(i, k);
    let mut neigh_r = neighbours_of(j, &h_prime.tree);
    neigh_r.sort_unstable();
    let oriented_r = match orient_gibbs_target(&h_prime.tree, j, x, &neigh_r, ik_key) {
        Some(o) => o,
        None => return (MT, NEG_INF, false), // non-orientable reverse (TS throws→reject): no accept draw
    };
    let (ir, kr, lr, nr) = oriented_r;
    let prior_hist_hp = engine_prior(&h_prime, lambda, mu, r_frag, bl_prior_rate, indel_h, sub, gtr, gy94);
    // Reverse scorer: same gate, but the (j,x) prune is on h_prime (j is now the split node m, degree-3).
    let rev_scorer: Option<CarriedClvScorer> =
        if use_fast_logsub { CarriedClvScorer::new(&h_prime, j, x, q, pi, sub.mix, table) } else { None };
    let mut ref_ws = vec![star_log_w_home];
    for _ in 0..k_tries.saturating_sub(1) {
        let len_ln_r = *h_prime.branch_length.get(&make_branch_key(lr, nr)).unwrap();
        let len_pend_r = *h_prime.branch_length.get(&make_branch_key(j, x)).unwrap();
        let len_merge_r = *h_prime.branch_length.get(&make_branch_key(ir, j)).unwrap()
            + *h_prime.branch_length.get(&make_branch_key(j, kr)).unwrap();
        let l_lm_r = child.random() * len_ln_r;
        let l_mx_r = log_normal_multiplier_sample(&mut || child.random(), len_pend_r, pendant_sigma);
        let log_q_r = log_normal_multiplier_log_density(l_mx_r, len_pend_r, pendant_sigma) - len_ln_r.dln();
        let log_q_tilde_r = log_normal_multiplier_log_density(len_pend_r, l_mx_r, pendant_sigma) - len_merge_r.dln();
        let bd_r = prune_graft_align_forward(child, ir, j, x, lr, nr, &h_prime, l_lm_r, l_mx_r, q, pi, scorer_q, scorer_pi, lambda, mu, r_frag, sub.mix, caps, rev_scorer.as_ref(), use_edge_peel, table, None, indel_factor, band_width, minimal_realign_envelope, minimal_env_flank_erode);
        let prior_prime_r = if bd_r.valid { engine_prior(&bd_r.h_prime, lambda, mu, r_frag, bl_prior_rate, indel_h, sub, gtr, gy94) } else { 0.0 };
        let (log_w_r, _) = reattach_weight(&bd_r, prior_prime_r, prior_hist_hp, log_q_r, log_q_tilde_r);
        ref_ws.push(log_w_r);
    }
    let log_zr = log_sum_exp(&ref_ws);
    if !log_zr.is_finite() {
        return (MT, NEG_INF, false); // select consumed, no accept draw
    }
    let log_a = log_zf - log_zr + log_attach; // + hook(=0)
    let accept_draw = child.random().dln();
    let accepted = accept_draw < log_a && respects_length_cap(&h_prime, &caps);
    if accepted {
        *history = h_prime;
        // cur_ll carries the LIKELIHOOD only; the topology logHR already scored bl_prior via reattach_weight.
        *cur_ll = engine_likelihood(history, &SubFactor::Folded { q, pi, mix: sub.mix }, indel_factor, table);
    }
    (MT, log_a, accepted)
}

/// The dated timing wrapper (port of `ts/mcmc-runner.ts makeDatedWrapper`, ~3248-3283): for a graft of
/// x onto edge (ll,nn) with parent-side (ii,jj), draw the midpoint age t_m + two created-edge clock rates
/// (ρ_mn, ρ_mx), inherit ρ_lm=ρ_ln / ρ_ik=ρ_ij, and return the branch lengths + the log_q/log_q_tilde
/// selection densities + the re-keyed node_times/clock_rates. Draw order (5): t_m(1), ρ_mn(2), ρ_mx(2).
#[allow(clippy::too_many_arguments)]
fn dated_wrapper(times: &FxHashMap<Node, f64>, rates: &FxHashMap<BranchKey, f64>, cm: f64, cs: f64, ii: Node, jj: Node, kk: Node, xx: Node, ll: Node, nn: Node, child: &mut MersenneTwister) -> (f64, f64, f64, f64, f64, f64, FxHashMap<Node, f64>, FxHashMap<BranchKey, f64>) {
    let ld = |r: f64| lognormal_log_density(r, cm, cs);
    let t_x = *times.get(&xx).unwrap();
    let t_top = times.get(&ll).unwrap().max(*times.get(&nn).unwrap());
    let t_bot = times.get(&ll).unwrap().min(*times.get(&nn).unwrap());
    let lo = t_x.max(t_bot);
    let window = t_top - lo;
    let t_m = lo + child.random() * window; // DRAW 1
    // ρ_mn/ρ_mx from the UCLN marginal exp(M+σ·N).  Use `standard_normal` (resample-until-u>0), NOT
    // `sample_normal` (the indel Box-Muller that CLAMPS u1 to 1e-300 with no resample): TS makeDatedWrapper
    // draws via `standardNormal`, and the two diverge on a u==0 first draw (~1/2^32, reachable) — both the
    // VALUE and the rng draw-count differ.  Matches the undated pendant (log_normal_multiplier_sample).
    let rho_mn = (cm + cs * standard_normal(&mut || child.random())).dexp(); // DRAWS 2,3 (resample if u≤0)
    let rho_mx = (cm + cs * standard_normal(&mut || child.random())).dexp(); // DRAWS 4,5
    let rho_lm = *rates.get(&make_branch_key(ll, nn)).unwrap(); // inherit ρ_ln
    let rho_ik = *rates.get(&make_branch_key(ii, jj)).unwrap(); // inherit ρ_ij
    let (t_ii, t_kk) = (*times.get(&ii).unwrap(), *times.get(&kk).unwrap());
    let l_lm = rho_lm * (t_top - t_m);
    let l_mn = rho_mn * (t_m - t_bot);
    let l_mx = rho_mx * (t_m - t_x);
    let l_ik = rho_ik * (t_ii.max(t_kk) - t_ii.min(t_kk));
    let window_home = t_ii.max(t_kk) - t_x.max(t_ii.min(t_kk));
    let rho_jk = *rates.get(&make_branch_key(jj, kk)).unwrap(); // present k-side
    let rho_jx = *rates.get(&make_branch_key(jj, xx)).unwrap(); // present pendant
    let log_q = (ld(rho_mn) + ld(rho_mx)) - window.dln();
    let log_q_tilde = (ld(rho_jk) + ld(rho_jx)) - window_home.dln();
    let mut new_times = times.clone();
    new_times.insert(jj, t_m);
    let mut new_rates = rates.clone();
    new_rates.remove(&make_branch_key(ii, jj));
    new_rates.remove(&make_branch_key(jj, kk));
    new_rates.remove(&make_branch_key(ll, nn));
    new_rates.insert(make_branch_key(ii, kk), rho_ik);
    new_rates.insert(make_branch_key(ll, jj), rho_lm);
    new_rates.insert(make_branch_key(jj, nn), rho_mn);
    new_rates.insert(make_branch_key(jj, xx), rho_mx);
    (l_lm, l_mx, l_mn, l_ik, log_q, log_q_tilde, new_times, new_rates)
}

/// The dated-topology move timeValidSlide (MT=55, K=1) / timeValidSlideMtm (MT=54, K=pendant_tries): the
/// DATED branch of `reattachMTMProposal` (port of `ts/mcmc-runner.ts` dated path). Mirrors
/// `reattach_mtm_move` but with the time-valid candidate enumeration + the dated wrapper + the
/// reverse-reachability guard. Carried-CLV fast paths OFF for dated (scorer=None, use_edge_peel=false);
/// the dated prior is `mode2_log_prior` (tree-prior + UCLN) over the candidate's re-keyed times/rates.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn time_valid_slide_move(history: &mut History, cur_ll: &mut f64, child: &mut MersenneTwister, mode2: &mut Mode2State, q: &[f64], pi: &[f64], scorer_q: &[f64], scorer_pi: &[f64], lambda: f64, mu: f64, r_frag: f64, sub: SubModel, caps: CapCfg, k_tries: usize, reach: f64, attach_likelihood: Option<f64>, table: &ObsTable, mt: u8, indel_factor: &IndelFactor, param_prior_const: f64, bl_rate: Option<f64>, band_width: f64) -> (u8, f64, bool) {
    let base = mode2.clone(); // snapshot for reads (times/rates/root/clock hyper); mutate `mode2` on accept only
    let root = base.root;
    // (1) prune node j — canonical internal non-root degree≥3 — DRAW 1.
    let mut internal: Vec<Node> = get_tree_nodes(&history.tree).into_iter().filter(|&v| v != root && degree(v, &history.tree) >= 3).collect();
    internal.sort_unstable();
    if internal.is_empty() {
        return (mt, NEG_INF, false);
    }
    let j = internal[(child.random() * internal.len() as f64).floor() as usize];
    let dir = directed_topology(&history.tree, root);
    let i = match dir.parent.get(&j) {
        Some(&p) => p,
        None => return (mt, NEG_INF, false),
    };
    let mut kids: Vec<Node> = dir.children.get(&j).cloned().unwrap_or_default();
    kids.sort_unstable();
    if kids.len() != 2 {
        return (mt, NEG_INF, false);
    }
    // (2) pruned child x — DRAW 2.
    let x = kids[(child.random() * 2.0).floor() as usize];
    let k = if kids[0] == x { kids[1] } else { kids[0] };
    let t_x = *base.node_times.get(&x).unwrap(); // ORIGINAL x age (unchanged by the graft)
    let ik_key = make_branch_key(i, k);
    // Inc 17 Extension I: the pruned subtree's leaf set (x's side when (j,x) is cut) for the monophyly
    // candidate filter, computed once + reused for the reverse set (x's subtree is unchanged by the graft).
    // Empty clades ⇒ graft_keeps_clades returns true unconditionally ⇒ the filter is inert (byte-identical).
    let clades = &base.monophyly_clades;
    let x_leaves = if clades.is_empty() { FxHashSet::default() } else { pruned_leaf_set(x, j, &history.tree) };
    // Forward candidate set on the contracted tree T' = merge(i,j,k, delete(j,x)).
    let (hist_j, _hx, _ljx) = delete_branch(history, j, x);
    let tprime = merge_branches(i, j, k, &hist_j);
    let near = |e: &TimeValidEdge, d: &FxHashMap<Node, f64>| d.get(&e.parent).copied().unwrap_or(f64::INFINITY).min(d.get(&e.child).copied().unwrap_or(f64::INFINITY));
    let depths_f = if reach.is_finite() { Some(bfs_node_depths(&history.tree, j)) } else { None };
    let fwd_set: Vec<TimeValidEdge> = time_valid_edges(&tprime.tree, &base.node_times, root, t_x).into_iter().filter(|e| e.edge != ik_key && depths_f.as_ref().is_none_or(|d| near(e, d) <= reach) && graft_keeps_clades(&tprime.tree, root, x, &x_leaves, e.parent, e.child, clades)).collect();
    if fwd_set.is_empty() {
        return (mt, NEG_INF, false);
    }
    // (3) target-edge pick — DRAW 3 (uniform, or ∝ exp(β·carried logSub) via pick_proportional_log).
    let (l, n, fwd_scores, fwd_chosen_idx) = match attach_likelihood {
        Some(beta) => {
            let scores: Vec<f64> = fwd_set.iter().map(|e| score_dated_edge_exact(history, beta, j, x, i, e.parent, e.child, scorer_q, scorer_pi, sub.mix, table)).collect();
            let idx = pick_proportional_log(&mut || child.random(), &scores);
            if idx < 0 {
                return (mt, NEG_INF, false);
            }
            let e = &fwd_set[idx as usize];
            (e.parent, e.child, Some(scores), Some(idx as usize))
        }
        None => {
            let idx = ((child.random() * fwd_set.len() as f64).floor() as usize).min(fwd_set.len() - 1);
            let e = &fwd_set[idx];
            (e.parent, e.child, None, None)
        }
    };
    // (4) K forward trials via the dated wrapper.
    let prior_hist = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, bl_rate), &base, &history.tree);
    let mut fwd: Vec<(f64, f64, PgaBreakdown)> = Vec::with_capacity(k_tries);
    let mut fwd_extras: Vec<(FxHashMap<Node, f64>, FxHashMap<BranchKey, f64>)> = Vec::with_capacity(k_tries);
    for _ in 0..k_tries {
        let (l_lm, l_mx, l_mn, l_ik, log_q, log_q_tilde, nt, nr) = dated_wrapper(&base.node_times, &base.clock_rates, base.clock_log_mean, base.clock_log_sd, i, j, k, x, l, n, child);
        let bd = prune_graft_align_forward(child, i, j, x, l, n, history, l_lm, l_mx, q, pi, scorer_q, scorer_pi, lambda, mu, r_frag, sub.mix, caps, None, false, table, Some((l_mn, l_ik)), indel_factor, band_width, false, 0);
        let prior_prime = if bd.valid {
            let mut cm = base.clone();
            cm.node_times = nt.clone();
            cm.clock_rates = nr.clone();
            mode2_log_prior_onto(param_prior_const + log_bl_prior(&bd.h_prime, bl_rate), &cm, &bd.h_prime.tree)
        } else {
            0.0
        };
        let (log_w, log_w_home) = reattach_weight(&bd, prior_prime, prior_hist, log_q, log_q_tilde);
        fwd.push((log_w, log_w_home, bd));
        fwd_extras.push((nt, nr));
    }
    let log_ws: Vec<f64> = fwd.iter().map(|f| f.0).collect();
    let log_zf = log_sum_exp(&log_ws);
    if !log_zf.is_finite() {
        return (mt, NEG_INF, false);
    }
    // (5) MTM select k* ∝ W — 1 draw (taken even at K=1).
    let target_sel = child.random().dln() + log_zf;
    let mut acc = NEG_INF;
    let mut star_idx = fwd.len() - 1;
    for t in 0..fwd.len() {
        acc = log_sum_exp(&[acc, log_ws[t]]);
        if acc >= target_sel {
            star_idx = t;
            break;
        }
    }
    if !fwd[star_idx].2.valid {
        return (mt, NEG_INF, false);
    }
    let star_log_w_home = fwd[star_idx].1;
    let h_prime = fwd[star_idx].2.h_prime.clone();
    let (new_times, new_rates) = fwd_extras[star_idx].clone();
    // (6) Reverse: orient the return target (i,k) at H'.
    let mut neigh_r = neighbours_of(j, &h_prime.tree);
    neigh_r.sort_unstable();
    let (ir, kr, lr, nr) = match orient_gibbs_target(&h_prime.tree, j, x, &neigh_r, ik_key) {
        Some(o) => o,
        None => return (mt, NEG_INF, false),
    };
    // Reverse candidate set on the reverse-contracted tree T'' = merge(l,j,n, delete(j,x) at H').
    let ln_key = make_branch_key(l, n);
    let (hp_j, _, _) = delete_branch(&h_prime, j, x);
    let t_dprime = merge_branches(l, j, n, &hp_j);
    let depths_r = if reach.is_finite() { Some(bfs_node_depths(&h_prime.tree, j)) } else { None };
    let rev_set: Vec<TimeValidEdge> = time_valid_edges(&t_dprime.tree, &new_times, root, t_x).into_iter().filter(|e| e.edge != ln_key && depths_r.as_ref().is_none_or(|d| near(e, d) <= reach) && graft_keeps_clades(&t_dprime.tree, root, x, &x_leaves, e.parent, e.child, clades)).collect();
    // THE reverse-reachability GUARD: the reverse move must be able to return to (i,k).
    if !rev_set.iter().any(|e| e.edge == ik_key) {
        return (mt, NEG_INF, false);
    }
    // (7) logAttach (no rng): uniform count ratio, or the likelihood importance-selection ratio.
    let log_attach = match attach_likelihood {
        Some(beta) => {
            let rev_scores: Vec<f64> = rev_set.iter().map(|e| score_dated_edge_exact(&h_prime, beta, j, x, ir, e.parent, e.child, scorer_q, scorer_pi, sub.mix, table)).collect();
            let ik_rev_idx = rev_set.iter().position(|e| e.edge == ik_key).unwrap();
            selection_log_q(&rev_scores, ik_rev_idx) - selection_log_q(fwd_scores.as_ref().unwrap(), fwd_chosen_idx.unwrap())
        }
        None => (fwd_set.len() as f64).dln() - (rev_set.len() as f64).dln(),
    };
    if log_attach == f64::NEG_INFINITY {
        return (mt, NEG_INF, false);
    }
    // (8) Reverse reference set: home stratum + (K−1) reverse trials grafting x onto (i,k) at H'.
    let mut prior_hp = base.clone();
    prior_hp.node_times = new_times.clone();
    prior_hp.clock_rates = new_rates.clone();
    let prior_hist_hp = mode2_log_prior_onto(param_prior_const + log_bl_prior(&h_prime, bl_rate), &prior_hp, &h_prime.tree);
    let mut ref_ws = vec![star_log_w_home];
    for _ in 0..k_tries.saturating_sub(1) {
        let (l_lm_r, l_mx_r, l_mn_r, l_ik_r, log_q_r, log_q_tilde_r, ntr, nrr) = dated_wrapper(&new_times, &new_rates, base.clock_log_mean, base.clock_log_sd, ir, j, kr, x, lr, nr, child);
        let bd_r = prune_graft_align_forward(child, ir, j, x, lr, nr, &h_prime, l_lm_r, l_mx_r, q, pi, scorer_q, scorer_pi, lambda, mu, r_frag, sub.mix, caps, None, false, table, Some((l_mn_r, l_ik_r)), indel_factor, band_width, false, 0);
        let prior_prime_r = if bd_r.valid {
            let mut cm = base.clone();
            cm.node_times = ntr;
            cm.clock_rates = nrr;
            mode2_log_prior_onto(param_prior_const + log_bl_prior(&bd_r.h_prime, bl_rate), &cm, &bd_r.h_prime.tree)
        } else {
            0.0
        };
        let (log_w_r, _) = reattach_weight(&bd_r, prior_prime_r, prior_hist_hp, log_q_r, log_q_tilde_r);
        ref_ws.push(log_w_r);
    }
    let log_zr = log_sum_exp(&ref_ws);
    if !log_zr.is_finite() {
        return (mt, NEG_INF, false);
    }
    let log_a = log_zf - log_zr + log_attach; // dated hook logHR = 0 (onHistoryProposed refused)
    let accept_draw = child.random().dln();
    let accepted = accept_draw < log_a && respects_length_cap(&h_prime, &caps);
    if accepted {
        *history = h_prime;
        mode2.node_times = new_times;
        mode2.clock_rates = new_rates;
        derive_branch_lengths_into(&mode2.node_times, &mode2.clock_rates, &history.tree, root, &mut history.branch_length);
        *cur_ll = engine_likelihood(history, &SubFactor::Folded { q, pi, mix: sub.mix }, indel_factor, table);
    }
    (mt, log_a, accepted)
}

/// Port of `scoreDatedEdge` (ts/mcmc-runner.ts:2850): `β·scoreCarriedEdgeSub` — the EXACT per-edge carried
/// logSub `β·log_sub_history_mix(build_carried_hprime(ci,j,x,l,n, host, 0.5·ℓ_ln, ℓ_jx))`.  The DATED
/// attach ALWAYS uses the exact carried logSub (NOT the `score_edge` up-down peel that Mode-1 reattach
/// uses) — matching TS `scoreDatedEdge`; the peel and the exact score differ by ~1e-14, which the exact-0
/// gate on the likelihood-attach variant catches.  `ci` = the candidate's `i` (prune parent forward, the
/// reverse-oriented `ir` for the reverse set).  Non-finite / missing lengths ⇒ −∞ (unscorable edge).
#[allow(clippy::too_many_arguments)]
fn score_dated_edge_exact(host: &History, beta: f64, j: Node, x: Node, ci: Node, cl: Node, cn: Node,
    q: &[f64], pi: &[f64], mix: MixtureCfg, table: &ObsTable) -> f64 {
    let l_ln = match host.branch_length.get(&make_branch_key(cl, cn)) { Some(&v) => v, None => return f64::NEG_INFINITY };
    let l_jx = match host.branch_length.get(&make_branch_key(j, x)) { Some(&v) => v, None => return f64::NEG_INFINITY };
    match build_carried_hprime(ci, j, x, cl, cn, host, 0.5 * l_ln, l_jx) {
        Some(hp) => { let s = log_sub_history_mix(&hp, q, pi, mix, table); if s.is_finite() { beta * s } else { f64::NEG_INFINITY } }
        None => f64::NEG_INFINITY,
    }
}

/// DIAGNOSTIC (task #36): dump build_felsenstein_params for cell-by-cell comparison vs TS
/// precomputeFelsensteinParams — postorder, per-node children, and the log-branch matrix per child.
pub fn engine_felsenstein_params_dbg(d: &HistoryData, root: Node, q_row_major: &[f64], pi: &[f64]) -> String {
    fn jf(x: f64) -> String { if x.is_finite() { format!("{}", x) } else { "null".to_string() } }
    let h = History::from_data(d);
    let (params, _) = build_felsenstein_params(&h, root, q_row_major, pi, &ObsTable::default());
    let post: Vec<String> = params.postorder.iter().map(|n| n.to_string()).collect();
    let children: Vec<String> = params.children_of.iter().enumerate()
        .filter(|(_, kids)| !kids.is_empty())
        .map(|(n, kids)| format!("[{},[{}]]", n, kids.iter().map(|k| k.to_string()).collect::<Vec<_>>().join(",")))
        .collect();
    // log-branch matrix per child node (flat a*a), only for nodes that have one.
    let lbm: Vec<String> = params.log_branch_matrix_per_child.iter().enumerate()
        .filter(|(_, m)| !m.is_empty())
        .map(|(c, m)| format!("[{},[{}]]", c, m.iter().map(|&x| jf(x)).collect::<Vec<_>>().join(",")))
        .collect();
    format!("{{\"postorder\":[{}],\"children\":[{}],\"logbranch\":[{}]}}",
        post.join(","), children.join(","), lbm.join(","))
}

/// DIAGNOSTIC (task #36): node-profile peel `log_history_root_pswm` as JSON `[[row..]..]` with `-inf`→`null`
/// (the pre-existing `engine_log_history_root_pswm` uses serde which can't serialize non-finite floats).
/// Single-class; for cell-by-cell parity vs TS `logHistoryRootPSWM`.
pub fn engine_log_history_root_pswm_dbg(d: &HistoryData, root: Node, q_row_major: &[f64], pi: &[f64]) -> String {
    fn jf(x: f64) -> String { if x.is_finite() { format!("{}", x) } else { "null".to_string() } }
    let prof = log_history_root_pswm(&History::from_data(d), root, q_row_major, pi, MixtureCfg::trivial(), &ObsTable::default());
    let rows: Vec<String> = prof.iter().map(|r| format!("[{}]", r.iter().map(|&x| jf(x)).collect::<Vec<_>>().join(","))).collect();
    format!("[{}]", rows.join(","))
}


// ============================================================================
// NNI / NNIA — nearest-neighbour interchange (the symmetric `attach:'nn'` policy).
// Port of `enumerateNNIMoves` + `nnAttachmentProposal` (ts/mcmc-runner.ts:459-515) driving
// `reattachMTMProposal {K:1, pendant:'inherited', attach:'nn'}` (ts/moves/core-moves.ts:318-342).
// NNI (MT=10) = the non-realigning forward (prune_graft_forward); NNIA (MT=11) = the realigning
// forward (prune_graft_align_forward).  Both are the `prune_graft_move` structure (K=1, inherited
// pendant, logZR = the reattach_weight home stratum) with the 3-draw uniform attachment REPLACED by
// the ONE-draw NNI-index pick, and logAttach = 0 by the 2(n−3) count invariance (reject on a count
// mismatch — TS `nnAttachmentProposal.logHRContribution` THROWS there, unreachable on a valid binary
// tree).  Distinct from SPR: an edge-first enumeration, NOT a distance-1 filter of the SPR candidate
// set (the `nniOnly` path was removed upstream).
//
// SCOPE (rust-port.md §15): NNIA is ported at the FULL-envelope corner
// (realignOnlyWhenNecessary=false, minimalRealignEnvelope=false).  The NNIA CLI defaults
// (`realignOnlyWhenNecessary ?? true`, F2.10) are a SHARED mechanism (also SPRA) — DEFERRED-BY-NAME,
// like reattachMtm's own non-default options.  NNI (non-realigning) has no such flag ⇒ fully
// CLI-default-faithful.

/// Port of `enumerateNNIMoves` (ts/mcmc-runner.ts:459): the 2(n−3) nearest-neighbour interchanges of
/// a binary tree — edge-first, CANONICAL.  For each INTERNAL edge (a,b) (BOTH endpoints degree≥3),
/// prune a's smallest non-b neighbour `x`, and graft onto each of b's non-a neighbours, oriented via
/// the shared `orient_gibbs_target`.  Canonical sorts (branch key; a's + b's neighbour lists) make
/// the output + the `x` pick a pure function of tree CONTENT (resume-safe; [[checkpoint-resume-safety-class]]).
fn enumerate_nni_moves(tree: &Tree) -> Vec<AttachmentPoint> {
    let mut ordered: Vec<BranchKey> = tree.iter().copied().collect();
    ordered.sort_unstable();
    let mut out = Vec::new();
    for bk in ordered {
        let (a, b) = parse_branch(bk);
        if degree(a, tree) < 3 || degree(b, tree) < 3 {
            continue; // internal edge only (both endpoints internal)
        }
        let mut a_nbrs = neighbours_of(a, tree);
        a_nbrs.sort_unstable();
        let x = match a_nbrs.iter().copied().find(|&z| z != b) {
            Some(x) => x, // canonical smallest neighbour of a other than b
            None => continue,
        };
        let mut b_nbrs = neighbours_of(b, tree);
        b_nbrs.sort_unstable();
        for ntar in b_nbrs {
            if ntar == a {
                continue; // b's two non-a neighbours = the two interchanges
            }
            let target = make_branch_key(b, ntar);
            if let Some((i, k, l, n)) = orient_gibbs_target(tree, a, x, &a_nbrs, target) {
                out.push(AttachmentPoint { j: a, x, i, k, l, n, target_branch: target });
            }
        }
    }
    out
}

/// Port of `nnAttachmentProposal.sample` (ts/mcmc-runner.ts:498): draw ONE of the enumerated
/// interchanges uniformly — a SINGLE rng draw (vs uniform SPR's 3).  `None` (no draw) when the tree
/// has no interchange (e.g. a degree-2 root separates the internal nodes ⇒ no both-degree-3 edge).
fn propose_nni_point<R: FnMut() -> f64>(rng: &mut R, history: &History) -> Option<AttachmentPoint> {
    let moves = enumerate_nni_moves(&history.tree);
    if moves.is_empty() {
        return None;
    }
    let idx = (rng() * moves.len() as f64).floor() as usize;
    Some(moves[idx])
}

/// Port of `allMatchesPersistent` (ts/mcmc-runner.ts:152, F2.10 Part 1): is the realign UNNECESSARY?
/// TRUE iff EVERY pendant `j↔x` match has its x-residue ALSO matched to the near endpoint `e` of the
/// target edge (l,n) — i.e. x's homology carries through `e` unchanged, so the non-realigning forward
/// reproduces the same MSA and a realign does no new work.  Vacuously true for an empty pendant.  A pure
/// (no-rng) function of the INVARIANT attachment `{j,x,l,n}` — the direction-symmetry requirement.  A
/// boolean count-equality over `build_msa`+`get_pair` (already validated) ⇒ matches TS regardless of any
/// float ULP.  DB-safe to act on: PG/NNI are DB-validated ⇒ a downgrade adds no acceptance math (an
/// over-eager predicate is at worst a mixing regression, never a correctness bug).
fn all_matches_persistent(history: &History, j: Node, x: Node, l: Node, n: Node) -> bool {
    let (e, _f) = near_far_endpoints(&history.tree, x, l, n);
    let root = canonical_root(&history.tree);
    let dir = directed_topology(&history.tree, root);
    let post = postorder(&history.tree, root);
    let msa = build_msa(history, root, &dir, &post);
    let a_jx = get_pair(&msa, j, x); // pendant matches [p_j, p_x]
    let a_ex = get_pair(&msa, e, x); // x's homology to the near endpoint [p_e, p_x]
    let x_matched_to_e: FxHashSet<usize> = a_ex.iter().map(|p| p[1]).collect();
    let persistent = a_jx.iter().filter(|p| x_matched_to_e.contains(&p[1])).count();
    persistent == a_jx.len()
}

/// NNI (MT=10, realign=false) / NNIA (MT=11, realign=true): `prune_graft_move` with the 1-draw NNI
/// attachment + count-invariant logAttach.  Child-rng order: NNI-index(1) → wrapper l_lm(1) →
/// prune_graft[_align]_forward(internal) → MTM select(1) → accept(1).  Inherited pendant.
/// `realign_only_when_necessary` (F2.10 Part 1, NNIA CLI default TRUE): when set + realigning + the
/// pendant homology is fully cross-topology-persistent, DOWNGRADE this move's forward to the
/// non-realigning `prune_graft_forward` (NNIA→NNI) — DB-safe (PG/NNI validated), rng-relevant (the two
/// forwards consume different draws), decided with NO rng before the wrapper (matching TS :2971).
#[allow(clippy::too_many_arguments)]
fn nni_move_impl(
    history: &mut History, cur_ll: &mut f64, child: &mut MersenneTwister,
    // `q`/`pi` = RESIDENT generator (accept scoring); `prop_q`/`prop_pi` = BASE params.sub (the realign
    // PROPOSAL emission) — for a factor-OVERRIDE owner (GY94/MutSel) these DIFFER once ω/κ/fitness drift
    // off the base (#90A: NNIA was the ONE realign mover #89A left un-threaded; the other six movers +
    // reattach_mtm all already take prop_q/prop_pi and TS pruneGraftAlignForward scores the proposal over
    // params.sub, mcmc-runner.ts:3160).  For non-override / +I/+Γ chains prop_q == q ⇒ byte-identical.
    q: &[f64], pi: &[f64], prop_q: &[f64], prop_pi: &[f64], lambda: f64, mu: f64, r_frag: f64,
    bl_prior_rate: Option<f64>, indel_h: Option<f64>, sub: SubModel, gtr: GtrPriorArgs, gy94: Gy94PriorArgs, caps: CapCfg, realign: bool,
    realign_only_when_necessary: bool, table: &ObsTable,
    indel_factor: &IndelFactor,
    band_width: f64, // §X1 (Infinity ⇒ full ⇒ byte-identical)
    minimal_realign_envelope: bool, // §X2 (false ⇒ byte-identical)
    // §X2 FAITHFULNESS: TS nniAlign (core-moves.ts:329) + SPRA (:187) pass `minimalRealignEnvelope`
    // to reattachMTMProposal but NEVER `minimalEnvFlankErode` ⇒ their realign forward reads
    // `opts.minimalEnvFlankErode ?? 0` = 0 ALWAYS.  Only reattachMtm (:260) threads it.  So this
    // param is ignored here and flank_erode is hardcoded 0 at the forward call (guard-inside so no
    // caller can diverge); reattach_mtm_move keeps the live global.
    _minimal_env_flank_erode: usize,
) -> (u8, f64, bool) {
    let mt: u8 = if realign { 11 } else { 10 }; // move identity (unchanged by any downgrade)
    // 1. NNI attachment — ONE child draw over the 2(n−3) interchanges (nnAttachmentProposal.sample).
    let att = match propose_nni_point(&mut || child.random(), history) {
        Some(a) => a,
        None => return (mt, NEG_INF, false), // no interchange ⇒ rejectP (no wrapper/forward/select/accept)
    };
    let (i, j, x, k, l, n) = (att.i, att.j, att.x, att.k, att.l, att.n);
    // F2.10 Part 1 downgrade (no rng): NNIA→NNI when the realign is unnecessary.  `mt` stays 11.
    let use_realign =
        realign && !(realign_only_when_necessary && all_matches_persistent(history, j, x, l, n));
    // 2. undated wrapper, inherited pendant: l_lm = rng()·lenLn (1 draw), l_mx = lenJx (no draw).
    let len_ln = *history.branch_length.get(&make_branch_key(l, n)).unwrap();
    let len_jx = *history.branch_length.get(&make_branch_key(j, x)).unwrap();
    let len_ik = *history.branch_length.get(&make_branch_key(i, j)).unwrap()
        + *history.branch_length.get(&make_branch_key(j, k)).unwrap();
    let l_lm = child.random() * len_ln;
    let l_mx = len_jx;
    let log_q = -(len_ln.dln()); // inherited pendant ⇒ q(l_mx)=0
    let log_q_tilde = -(len_ik.dln());
    // 3. forward breakdown — realigning (NNIA, not downgraded) vs non-realigning (NNI, or NNIA downgraded).
    let bd = if use_realign {
        // NNIA is K=1 ⇒ never K≥kStar ⇒ the runner's useFastLogSub is off ⇒ exact peel (None).
        prune_graft_align_forward(child, i, j, x, l, n, history, l_lm, l_mx, q, pi, prop_q, prop_pi, lambda, mu, r_frag, sub.mix, caps, None, false, table, None, indel_factor, band_width, minimal_realign_envelope, 0)
    } else {
        prune_graft_forward(child, i, j, x, l, n, history, l_lm, l_mx, q, pi, lambda, mu, r_frag, sub.mix, caps, table, indel_factor)
    };
    let prior_prime = if bd.valid { engine_prior(&bd.h_prime, lambda, mu, r_frag, bl_prior_rate, indel_h, sub, gtr, gy94) } else { 0.0 };
    let prior_hist = engine_prior(history, lambda, mu, r_frag, bl_prior_rate, indel_h, sub, gtr, gy94);
    let (log_w, log_w_home) = reattach_weight(&bd, prior_prime, prior_hist, log_q, log_q_tilde);
    let log_zf = log_w;
    if !log_zf.is_finite() {
        return (mt, NEG_INF, false); // no select/accept draw
    }
    // 4. MTM select k* ∝ W (K=1 ⇒ index 0) — 1 draw (consumed even though forced).
    let _target_sel = child.random().dln() + log_zf;
    let log_zr = log_w_home;
    if !log_zr.is_finite() {
        return (mt, NEG_INF, false); // select consumed, no accept draw
    }
    // 4b. logAttach = 0 by the 2(n−3) count invariance; reject on a count mismatch (no rng) — TS
    //     nnAttachmentProposal.logHRContribution THROWS there (unreachable on a valid binary NNI).
    if enumerate_nni_moves(&history.tree).len() != enumerate_nni_moves(&bd.h_prime.tree).len() {
        return (mt, NEG_INF, false);
    }
    let log_a = log_zf - log_zr; // + logAttach(=0) + hook(=0)
    // 5. accept — 1 draw, then the post-accept length-cap flip.
    let accept_draw = child.random().dln();
    let accepted = accept_draw < log_a && respects_length_cap(&bd.h_prime, &caps);
    if accepted {
        *history = bd.h_prime;
        // cur_ll carries the LIKELIHOOD only; the topology logHR already scored bl_prior via reattach_weight.
        *cur_ll = engine_likelihood(history, &SubFactor::Folded { q, pi, mix: sub.mix }, indel_factor, table);
    }
    (mt, log_a, accepted)
}

#[derive(Serialize)]
pub struct MoveChainOut {
    pub trace: Vec<MoveTraceRecord>,
    /// Native-runner (§P3 inc1) acceptance aggregation over `trace` — TS `result.{iterations,
    /// acceptanceCounts (per builtin), acceptanceCounts.termOperator (lumped)}`.
    pub acceptance: crate::runner::AcceptanceSummary,
    /// Native-runner (§P3 inc2) per-iteration series — TS `result.logLikelihoods[]` (the carried `cur_ll`
    /// post-step) and `result.logPriors[]` (the full absolute prior `log_prior_full`), one entry per iter.
    pub log_likelihoods: Vec<f64>,
    pub log_priors: Vec<f64>,
    pub final_branch_lengths: Vec<(Node, Node, f64)>,
    /// The final resident `[λ, μ, r]` (mutated by the indel-rate slides; unchanged when the
    /// indel move is off).
    pub final_indel_rates: [f64; 3],
    /// The final resident pairwise alignments, sorted by branch key: `(lo, hi, pairs)` — changed
    /// by realign moves (alignBranch); the resulting MSA for parity vs the runner's final history.
    pub final_pairwise: Vec<(Node, Node, Vec<[usize; 2]>)>,
    /// The final resident rate-mixture state `[p_inv, gamma_alpha]` (mutated by pInvSlide/alphaSlide;
    /// unchanged when those moves are off) — for parity vs the runner's `rates.invariantFraction` /
    /// `rates.gammaAlpha` slots.
    pub final_sub_mix: [f64; 2],
    /// The final resident GTR `(exch, freq)` (mutated by freqBlockGibbs/exchBlockGibbs; `None` when the
    /// GTR sampler is off) — for parity vs the runner's `gtr.exchangeabilities` / `gtr.frequencies` slots.
    pub final_gtr: Option<(Vec<f64>, Vec<f64>)>,
    /// The final resident GY94 `(omega, kappa)` (mutated by omegaSlide/kappaSlide; `None` when the GY94
    /// sampler is off) — for parity vs the runner's `codon.omega` / `codon.kappa` slots.
    pub final_gy94: Option<(f64, f64)>,
    /// The final resident RASER `(nu, alpha)` (mutated by nuSlide/alphaSlide; `None` when the RASER
    /// sampler is off) — for parity vs the runner's `raser.nu` / `raser.gammaAlpha` slots.
    pub final_raser: Option<(f64, f64)>,
    /// The final resident MutSel `(fitness vector, kappa)` (mutated by fitnessSlide/kappaSlide; `None`
    /// when the MutSel sampler is off) — for parity vs the runner's `mutsel.fitness` / `mutsel.kappa`.
    pub final_mutsel: Option<(Vec<f64>, f64)>,
    /// The final resident codon-site-ω `(z-map [coord-key → class], class weights)` (mutated by the
    /// reassign/weight Gibbs; `None` when the site-ω sampler is off) — for parity vs the runner's
    /// `site.omegaClass` StringMap + `siteOmega.weights`.
    pub final_site_omega: Option<(Vec<(String, usize)>, Vec<f64>)>,
    /// The final resident branch-ω per-class ω vector (mutated by the ClassOmegaSlide ops; `None` when the
    /// branch-ω sampler is off) — for parity vs the runner's `branchSub.classParams` slot.
    pub final_branch_omega: Option<Vec<f64>>,
    /// The final resident branch-site-ω `(z-map [coord-key→class], site-class weights, [ω0, ω2])` (mutated
    /// by the reassign/weight Gibbs + ω0/ω2 slides; `None` when off) — for parity vs the runner's slots.
    pub final_branch_site_omega: Option<(Vec<(String, usize)>, Vec<f64>, [f64; 2])>,
    /// The final resident MutSel-sites `(z-map [coord-key→class], class weights, flattened K×20 profiles)`
    /// (mutated by the reassign/weight Gibbs + the fitness slide; `None` when off) — for parity vs the
    /// runner's `site.mutselClass` StringMap + `siteMutsel.weights` + `siteMutsel.fitness` slots.
    pub final_mutsel_sites: Option<(Vec<(String, usize)>, Vec<f64>, Vec<f64>)>,
    /// The final resident CAT `(z-map [coord-key→class-id], K, flattened K·A profiles, α_z, ρ-or-empty)`
    /// (mutated by reassignGibbs/alphaZSlice/profileSlide/rhoSlide; `None` when off) — for parity vs the
    /// runner's `column.catClass` / `cat.profiles` / `cat.alphaZ` / `cat.rho` slots.
    pub final_cat: Option<(Vec<(String, usize)>, usize, Vec<f64>, f64, Vec<f64>)>,
    /// The final resident partition `(rate-mass q, flattened K·A freqs-or-empty, flattened K·E exch-or-empty)`
    /// (mutated by rateSlide/freqSlide/exchSlide; `None` when off) — for parity vs the runner's
    /// `partition.rates` / `partition.freqs` / `partition.exch` slots.
    pub final_partition: Option<(Vec<f64>, Vec<f64>, Vec<f64>)>,
    /// The final resident C-mixture `(weights, flattened C·A frequencies, shared exchangeabilities)` (mutated
    /// by weightGibbs/profileGibbs/exchGibbs; `None` when off) — for parity vs the runner's `mix.weights` /
    /// `mix.frequencies` / `mix.exchangeabilities` slots.
    pub final_cmixture: Option<(Vec<f64>, Vec<f64>, Vec<f64>)>,
    /// The final resident sequences (node → residues) and topology edges, both sorted — for
    /// final-state parity vs the runner's history (sequence content + tree structure).
    pub final_seqs: Vec<(Node, Vec<u32>)>,
    pub final_edges: Vec<[Node; 2]>,
    /// Mode-2 final resident state (`None` in Mode-1): node ages `(node, age)` sorted by node,
    /// per-edge clock rates `(lo, hi, rate)` sorted by branch key, and the coalescent Ne — for
    /// parity vs the runner's `tree.nodeTimes` / `tree.clockRates` / `coalescent.Ne` slots.
    pub final_node_times: Option<Vec<(Node, f64)>>,
    pub final_clock_rates: Option<Vec<(Node, Node, f64)>>,
    pub final_ne: Option<f64>,
    /// The active tree prior's sampled scalar param(s) (Mode-2 only; empty in Mode-1) — Coalescent
    /// = [Ne], Yule = [λ], future priors their sampled vector.  Reported for parity vs the runner's
    /// tree-prior slot (e.g. `yule.lambda`).  (final_ne stays for the coalescent-specific gates.)
    pub final_tree_prior_params: Vec<f64>,
    /// Inc 18: the final resident FBD sampled-ancestor node set (ascending; empty in Mode-1 / no-SA runs)
    /// — for parity vs the runner's `fbd.sampledAncestors` slot.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub final_sampled_ancestors: Vec<Node>,
    /// MixDom (slice 2b): the final resident ψ (`indel.ordering`) as `(lo, hi, canonical-path)` sorted by
    /// branch key — for parity vs the runner's `indel.ordering` BranchPaths slot.  `None` off MixDom.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_psi: Option<Vec<(Node, Node, Vec<u8>)>>,
    /// MixDom (slice 4): the final resident parameter slots, flattened `(freq ndom·A, exch ndom·E, indel
    /// ndom·2, nu ndom, kappa_main)` — for parity vs the runner's `mixdom.*` slots.  `None` off MixDom.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_mixdom: Option<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64)>,
}

/// A RESIDENT engine state — `History` + RNG + model params + the current logL — kept
/// in Rust across calls (the P2 "handle").  TS drives it move-by-move via
/// [`EngineState::step`] (one boundary crossing per move) or in batch; the History is
/// never re-serialized.  This is the shared core of [`engine_move_chain`] and the wasm
/// `EngineHandle`, so the two are trajectory-identical by construction.
pub struct EngineState {
    history: History,
    rng: MersenneTwister,
    q: Vec<f64>,
    pi: Vec<f64>,
    /// The carried-CLV ATTACH SCORER's generator = the INPUT `params.sub` (base), NOT the resident
    /// (current-model) `q`.  For a factorOverride model (GY94) `params.sub` is NOT updated by the
    /// override (it stays the base ω/κ codon Q), so TS's `makeCarriedCLVScorer(…, params)` scores the
    /// attach PROPOSAL with the base Q — a DB-safe (MH-corrected) stale heuristic.  The engine must
    /// match it, so the likelihood-weighted attach reads these, while `q`/`pi` (current model) drive
    /// the WEIGHT logLHPrime + logSub.  For non-sampled / +I/+Γ chains `scorer_q == q` (the mixture is
    /// carried in `sub.mix`, so `input q + mix` == the runner's folded `params.sub`) ⇒ no behaviour change.
    scorer_q: Vec<f64>,
    scorer_pi: Vec<f64>,
    lambda: f64,
    mu: f64,
    r: f64,
    cur_ll: f64,
    log_scale_bound: f64,
    w_tree_scale: f64,
    w_branch_slide: f64,
    /// iid Exp(rate) per-branch length prior (`--bl-prior-rate`); `None` ⇒ absent.
    bl_prior_rate: Option<f64>,
    /// TKF92 indel-rate resampling (`--sample-indel`); `None` ⇒ the 3 slides are absent
    /// and no indel-rate prior is scored (⇒ byte-identical to the fixed-param chain).
    indel: Option<IndelMoveCfg>,
    /// alignBranch (single-branch Holmes-Bruno realign) selection weight; 0 ⇒ absent.
    w_align_branch: f64,
    /// alignNode (Redelings-Suchard 3-star realign) selection weight; 0 ⇒ absent.
    w_align_node: f64,
    /// alignSubtree (random-subtree realign) selection weight; 0 ⇒ absent.
    w_align_subtree: f64,
    /// subtree-expansion probability for SampleSubtree (alignSubtree only).
    subtree_expansion_prob: f64,
    /// pruneGraft (non-realigning SPR) selection weight; 0 ⇒ absent.
    w_prune_graft: f64,
    /// reattachMtm (realign K-try MTM, the DEFAULT topology mover) selection weight; 0 ⇒ absent.
    w_reattach_mtm: f64,
    /// reattachMtm K (pendantTries, runner default 4) + the logNormal-multiplier pendant σ (default 1).
    reattach_k: usize,
    pendant_sigma: f64,
    /// Attachment policy for reattachMtm + pruneGraft (D3): `None` ⇒ uniform (config default);
    /// `Some(β)` ⇒ likelihood-weighted ∝exp(β·carried-logSub) (`--reattach-attach likelihood`, β
    /// default 0.1 — the CLI/production default).
    attach_likelihood: Option<f64>,
    /// NNI (non-realigning nearest-neighbour interchange, `attach:'nn'`) selection weight; 0 ⇒ absent.
    w_nni: f64,
    /// NNIA (realigning NNI, `attach:'nn'`) selection weight; 0 ⇒ absent.
    w_nnia: f64,
    /// NNIA F2.10 Part-1 `realignOnlyWhenNecessary` (CLI default TRUE): downgrade NNIA→NNI when the
    /// pendant homology is fully cross-topology-persistent.  (minimalRealignEnvelope Part-2 is still
    /// DEFERRED-BY-NAME — §15 NNI; its CLI default is false ⇒ full envelope, which is what we run.)
    realign_only_when_necessary: bool,
    /// §X1 `bandWidth` (CLI `--band-width`, default Infinity ⇒ full envelope ⇒ byte-identical).  Finite ⇒
    /// the realign/reattach SMIDE Forward runs an AlignmentBandedEnvelope centered on the per-move guide.
    band_width: f64,
    /// §X2 `minimalRealignEnvelope` (CLI `--minimal-realign-envelope`, default false ⇒ byte-identical).
    /// When true, the reattach-family realign pins the cross-topology-persistent columns (F2.10 Part-2).
    minimal_realign_envelope: bool,
    minimal_env_flank_erode: usize,
    /// §X3 `localEnvelope` (CLI `--local-envelope`, default false ⇒ byte-identical).  When true, alignSubtree
    /// draws a uniform 2-anchor env-coord box (F2.10 local realign envelope) + folds its `log q(env)` Hastings.
    local_envelope: bool,
    /// Electric Monk (`--electric-monk`): the indel model is OFF ⇒ the resident `IndelFactor` is
    /// `ConstantZero` (logIndel ≡ 0) instead of `Rates`.  Chain-constant.  false ⇒ ordinary TKF92 indel.
    indel_off: bool,
    /// MixFrag (`--mixfrag`): when `Some`, the resident `IndelFactor` is `Override` (the fragment-type
    /// mixture replaces TKF92's single `r`; λ/μ stay the current chain rates).  Chain-constant (v1 fixed
    /// mixture).  `None` ⇒ base TKF92 / Electric Monk.  Takes precedence over `indel_off` if both set.
    mixfrag: Option<crate::mixfrag::MixFragMixture>,
    /// Proposal-length caps (forward `maxProposedNodeLen` guard + post-accept `respectsLengthCap`),
    /// derived once from the initial history — the runner's `maxInternalSeqLenRatio` / `maxSeqLength`
    /// / `maxBranchLength` machinery, applied to every move.
    caps: CapCfg,
    /// 0-based iteration counter (incremented once per `step`) — drives the indel-slide σ adaptation
    /// schedule (F5.5 extension F, `ts/mcmc-runner.ts:4746`).
    iter: usize,
    /// Per-indel-axis (κ, rate, r) adaptive slide width σ (init 0.3 = the TS `kappaSigma`/`rateSigma`/
    /// `rSigma` default).  Adapted at the hundred-boundaries `(iter+1)%100==0 && iter < burnIn+100`
    /// (`IndelSlideOperator.adapt`); burnIn is 0 for the engine ⇒ ONE adaptation at iter 99.
    indel_sigma: [f64; 3],
    /// Per-axis acceptance window `(proposed, accepted)` since the last adaptation — the `adaptWindow`
    /// (`ts/mcmc-runner.ts:4753`); reset after each adapt.  `acceptanceRate = accepted/proposed`.
    indel_window: [(u32, u32); 3],
    /// Substitution model: the mutable rate-mixture STATE (+I p_inv, +Γ α/K) + the immutable +I/+Γ MOVE
    /// config.  `SubModel::none()` ⇒ single-class Q, no param moves ⇒ byte-identical to the pre-1b engine.
    /// `pInvSlide`/`alphaSlide` mutate `sub.mix`; every move's `logSub`/prior reads the current `sub`.
    sub: SubModel,
    /// GTR block-Gibbs substitution sampler (`--gtr`).  `Some` ⇒ the resident `q`/`pi` are DERIVED from
    /// `gtr.exch`/`gtr.freq` (rebuilt on an accepted freq/exch move); `None` ⇒ `q`/`pi` are the fixed
    /// input generator (byte-identical to the pre-GTR engine).
    gtr: Option<GtrModel>,
    /// GY94 codon substitution sampler (`--sample-gy-omega`).  `Some` ⇒ the resident `q` is DERIVED from
    /// `gy94.omega`/`gy94.kappa` + the FIXED `gy94.codon_freqs` (rebuilt on an accepted ω/κ slide; `pi`
    /// never changes); `None` ⇒ the pre-GY94 behaviour.  Mutually exclusive with `gtr`.
    gy94: Option<Gy94Model>,
    /// RASER-global-ν covarion sampler (`--sample-raser`).  `Some` ⇒ the resident `q` is the DENSE m·A
    /// COMPOUND generator DERIVED from the base + current ν/α (rebuilt on an accepted ν/α slide; `pi` =
    /// the ν/α-independent compound stationary, fixed), and `obs_table` is the m·A leaf-broadcast CSR.
    /// `None` ⇒ pre-RASER.  Mutually exclusive with `gtr`/`gy94`.  RASER × align/topology moves is
    /// DEFERRED-BY-NAME (the A-alphabet proposal vs m·A target dual obs-table) — guarded off in `new`.
    raser: Option<RaserModel>,
    /// MutSel codon sampler (`--sample-mutsel`).  `Some` ⇒ the resident `q`/`pi` are DERIVED from the
    /// fitness vector + κ + fixed `nuc_freqs` (a fitnessSlide rebuilds BOTH q and pi — π depends on the
    /// fitness; a κ-slide rebuilds only q).  Same 61-codon alphabet as GY94 ⇒ composes with align/
    /// topology (NO obs-table change).  `None` ⇒ pre-MutSel.  Mutually exclusive with `gtr`/`gy94`/`raser`.
    mutsel: Option<MutSelModel>,
    /// codon-site-ω (FUBAR) resident (`--sample-site-omega`).  `Some` ⇒ the substitution factor is the
    /// per-column ω-mixture over the resident z-map (`SubFactor::SiteOmega`); reassign/weight Gibbs resample
    /// z / the grid weights.  FIXED-alignment ⇒ align/topology guarded off in `new`.  Mutually exclusive
    /// with `gtr`/`gy94`/`raser`/`mutsel`.  `None` ⇒ pre-codon-site-ω (byte-identical).
    site_omega: Option<SiteOmegaResident>,
    /// branch-ω (`--branch-omega`): the per-BRANCH ω-model override — each branch uses its class's GY94
    /// generator in the masked Felsenstein peel; the per-class ω's slide.  FIXED-topology + (v1) fixed-align
    /// ⇒ align/topology guarded off in `new`.  Mutually exclusive with the other substitution owners.
    /// `None` ⇒ pre-branch-ω (byte-identical).
    branch_omega: Option<BranchOmegaResident>,
    /// branch-site-ω (`--branch-site-omega`): the per-COLUMN 4-class × per-BRANCH masked override; ω0/ω2 slide
    /// + reassign/weight Gibbs.  FIXED alignment + topology.  Mutually exclusive with the other subst owners.
    /// `None` ⇒ pre-branch-site-ω (byte-identical).
    branch_site_omega: Option<BranchSiteOmegaResident>,
    /// MutSel-sites (`--sample-mutsel-sites`): the per-COLUMN K-class SAMPLED-fitness-profile mixture; reassign/
    /// weight Gibbs + the per-class additive fitness slide.  FIXED-alignment ⇒ align/topology guarded off.
    /// Mutually exclusive with the other substitution owners.  `None` ⇒ pre-MutSel-sites (byte-identical).
    mutsel_sites: Option<MutSelSitesResident>,
    /// CAT (`--sample-cat`): the per-COLUMN growable-K DP site-profile mixture; reassignGibbs (Neal Alg-8) +
    /// alphaZSlice + profileSlide (+ CAT-GTR rhoSlide).  FIXED-alignment ⇒ align/topology guarded off.
    /// Mutually exclusive with the other substitution owners.  `None` ⇒ pre-CAT (byte-identical).
    cat: Option<CatResident>,
    /// Partitions (`--partition`): the GIVEN-label per-column category selector (per-category relative rate +
    /// optional per-category GTR); rateSlide + (unlinked) freq/exch slides.  FIXED-alignment ⇒ align/topology
    /// guarded off.  Mutually exclusive with the other substitution owners.  `None` ⇒ pre-partition (byte-identical).
    partition: Option<PartitionResident>,
    /// C-mixture (`--sample-cmixture`): the immutable site-class PROFILE mixture (LG+C); weightGibbs +
    /// profileGibbs + (opt-in) exchGibbs block-Gibbs via the Holmes-Rubin mixture E-step.  FIXED-alignment ⇒
    /// align/topology guarded off.  Mutually exclusive with the other substitution owners.  `None` ⇒ pre-C-mixture.
    cmixture: Option<CMixtureResident>,
    /// IUPAC / gaps-as-missing observation table (CSR): expands a leaf observed symbol to the SET of
    /// augmented states it lights up in the Felsenstein peel.  EMPTY (`ObsTable::default()`) ⇒ the
    /// exact-symbol broadcast (single-state per class) ⇒ byte-identical to the pre-IUPAC engine.  Passed
    /// (immutably) into every move's proposal/likelihood peel via `run_move`.
    obs_table: ObsTable,
    /// Mode-2 (dated time-tree) state: node ages + per-edge clock rates + root + the coalescent/
    /// strict-clock config + the dated-move weights. `Some` ⇒ `history.branch_length` is DERIVED
    /// from it (`derive_branch_lengths_into`) and the dated term-ops (nodeHeightSlide/timesScaling/
    /// rootHeightSlide/upDown/neGibbs) run; `None` ⇒ Mode-1 (byte-identical to the pre-Mode-2 engine).
    mode2: Option<Mode2State>,
    /// MixDom (`--sample-mixdom`): the generalised Phylo-HMM that OWNS both likelihood factors via the
    /// `withIndelOrdering` seam.  `Some` ⇒ `cur_ll` carries `mixdom_forward_logz_ordered(H, ψ)` (NOT base
    /// TKF92), the resident `q`/`pi`/`lambda`/`mu`/`r` are the DECOUPLED base that shapes the realign +
    /// ψ PROPOSALS, the align moves apply the ordering reconcile + the telescoped target, and the
    /// `resampleOrdering` term-op (axis 88) resamples ψ.  FIXED-TOPOLOGY v1 (align + branch-length moves);
    /// topology refused in `new`.  `None` ⇒ pre-MixDom (byte-identical).
    mixdom_term: Option<MixDomResident>,
}

impl EngineState {
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d: &HistoryData, q_row_major: &[f64], pi: &[f64], lambda: f64, mu: f64, r: f64,
        seed: u32, log_scale_bound: f64, w_tree_scale: f64, w_branch_slide: f64,
        bl_prior_rate: Option<f64>, indel: Option<IndelMoveCfg>, w_align_branch: f64, w_align_node: f64,
        w_align_subtree: f64, subtree_expansion_prob: f64, w_prune_graft: f64,
        max_internal_seq_len_ratio: f64, max_seq_length: f64, max_branch_length: f64,
        w_reattach_mtm: f64, reattach_k: usize, pendant_sigma: f64, attach_likelihood: Option<f64>,
        w_nni: f64, w_nnia: f64, realign_only_when_necessary: bool, band_width: f64,
        minimal_realign_envelope: bool, minimal_env_flank_erode: usize, local_envelope: bool, sub: SubModel,
        gtr: Option<GtrModel>, gy94: Option<Gy94Model>, obs_table: ObsTable, mode2: Option<Mode2State>,
        indel_off: bool,
        mixfrag: Option<crate::mixfrag::MixFragMixture>,
        raser: Option<RaserModel>,
        mutsel: Option<MutSelModel>,
        site_omega: Option<SiteOmegaResident>,
        branch_omega: Option<BranchOmegaResident>,
        branch_site_omega: Option<BranchSiteOmegaResident>,
        mutsel_sites: Option<MutSelSitesResident>,
        cat: Option<CatResident>,
        partition: Option<PartitionResident>,
        cmixture: Option<CMixtureResident>,
        mut mixdom_term: Option<MixDomResident>,
    ) -> Self {
        let n_sub_owners = [gtr.is_some(), gy94.is_some(), raser.is_some(), mutsel.is_some(), site_omega.is_some(), branch_omega.is_some(), branch_site_omega.is_some(), mutsel_sites.is_some(), cat.is_some(), partition.is_some(), cmixture.is_some(), mixdom_term.is_some()].iter().filter(|&&b| b).count();
        assert!(n_sub_owners <= 1, "engine: gtr / gy94 / raser / mutsel / site_omega / branch_omega / branch_site_omega / mutsel_sites / cat / partition / cmixture / mixdom are mutually exclusive (all own the substitution generator)");
        if branch_site_omega.is_some() {
            // branch-site-ω is FIXED-alignment (z is column-keyed) AND FIXED-topology (fg_set is topology-keyed)
            // ⇒ align/topology moves (incl. Mode-2 dated-topology) are refused (loud); sub.mix must be trivial
            // (the mixture is the 4 site-classes, not +Γ).  × align/topology deferred-by-name like branch-ω.
            let m2_dated_topo = mode2.as_ref().map_or(false, |m| m.w_time_valid_slide > 0.0 || m.w_time_valid_slide_mtm > 0.0);
            assert!(
                w_align_branch == 0.0 && w_align_node == 0.0 && w_align_subtree == 0.0
                    && w_prune_graft == 0.0 && w_reattach_mtm == 0.0 && w_nni == 0.0 && w_nnia == 0.0
                    && !m2_dated_topo,
                "engine: branch-site-ω × align/topology moves not yet wired (column-keyed z + topology-keyed fg_set + align-proposal emission) — deferred-by-name (rust-port-branch-site-omega.md). Use treeScale/branchSlide + the reassign/weight Gibbs + ω0/ω2 slides."
            );
            assert!(sub.mix.is_trivial(), "engine: branch-site-ω owns the substitution factor — sub.mix must be trivial (the mixture is the 4 site-classes, not +Γ)");
        }
        if branch_omega.is_some() {
            // branch-ω v1 is FIXED-topology (the fg_set is resolved once) AND — DEFERRED-BY-NAME — fixed-
            // alignment: TS allows alignment moves (κ is branch-keyed, not column-keyed), but the align
            // PROPOSAL scores its emission at `params.sub` (the BASE for a factorOverride), while the per-branch
            // TARGET peel dispatches by class — the same align-proposal-emission seam deferred for RASER/MutSel
            // ([[align-proposal-base-vs-current-sub]]).  So v1 guards align OFF too (loud, not silent), pending
            // that seam.  Topology moves re-key the fg_set ⇒ always refused.
            let m2_dated_topo = mode2.as_ref().map_or(false, |m| m.w_time_valid_slide > 0.0 || m.w_time_valid_slide_mtm > 0.0);
            assert!(
                w_align_branch == 0.0 && w_align_node == 0.0 && w_align_subtree == 0.0
                    && w_prune_graft == 0.0 && w_reattach_mtm == 0.0 && w_nni == 0.0 && w_nnia == 0.0
                    && !m2_dated_topo,
                "engine: branch-ω × align/topology moves not yet wired (align-proposal emission scores the per-branch generator; topology re-keys the foreground set) — deferred-by-name (rust-port-branch-omega.md). Use treeScale/branchSlide + the ω-class slides."
            );
            assert!(sub.mix.is_trivial(), "engine: branch-ω owns the substitution factor — sub.mix must be trivial (the classes are per-branch ω's, not +Γ)");
        }
        if site_omega.is_some() {
            // codon-site-ω is FIXED-alignment (the z is column-keyed) ⇒ align/topology moves would break the
            // z-map; guard them off (Mode-1 weights AND Mode-2 dated-topology), like RASER/MutSel.  A folded
            // +Γ/+I mixture would double-count the per-column mixture ⇒ sub.mix must be trivial.
            let m2_dated_topo = mode2.as_ref().map_or(false, |m| m.w_time_valid_slide > 0.0 || m.w_time_valid_slide_mtm > 0.0);
            assert!(
                w_align_branch == 0.0 && w_align_node == 0.0 && w_align_subtree == 0.0
                    && w_prune_graft == 0.0 && w_reattach_mtm == 0.0 && w_nni == 0.0 && w_nnia == 0.0
                    && !m2_dated_topo,
                "engine: codon-site-ω is FIXED-alignment — align/topology moves (incl. Mode-2 dated-topology) are not supported. Use treeScale/branchSlide + siteOmega.reassignGibbs/weightGibbs."
            );
            assert!(sub.mix.is_trivial(), "engine: codon-site-ω owns the substitution factor — sub.mix must be trivial (the mixture is the per-column ω-grid, not +Γ)");
        }
        if raser.is_some() {
            // RASER × align/topology is DEFERRED-BY-NAME: those moves score their PROPOSAL emission at the
            // A-alphabet base (a factorOverride, see [[align-proposal-base-vs-current-sub]]) while the
            // TARGET peel is over the m·A compound — needing a dual obs-table not yet threaded.  A loud
            // guard (footgun-safety) rather than a silent wrong result if a caller sets those weights.
            let m2_dated_topo = mode2.as_ref().map_or(false, |m| m.w_time_valid_slide > 0.0 || m.w_time_valid_slide_mtm > 0.0);
            assert!(
                w_align_branch == 0.0 && w_align_node == 0.0 && w_align_subtree == 0.0
                    && w_prune_graft == 0.0 && w_reattach_mtm == 0.0 && w_nni == 0.0 && w_nnia == 0.0
                    && !m2_dated_topo,
                "engine: RASER × align/topology moves not yet wired (compound-alphabet proposal obs-table) — deferred-by-name (rust-port-raser-port-spec §3b), INCLUDING the Mode-2 dated-topology moves (timeValidSlide/-Mtm). Use treeScale/branchSlide/nuSlide/alphaSlide (+ Mode-2 node-time/rate/clock moves)."
            );
            assert!(sub.mix.is_trivial(), "engine: RASER owns the substitution factor — sub.mix must be trivial (the m rate classes are IN the compound; a +Γ sub-mixture would double-count)");
        }
        if mutsel.is_some() {
            // MutSel × align/topology is DEFERRED-BY-NAME (Inc-c): the reattach/nni WEIGHT fast path
            // (use_fast_logsub over the base scorer_q) must be disabled for a factorOverride, needing a
            // mutsel signal threaded into the move fns (like GY94's gy94 param).  A loud guard until then;
            // the basic chain (treeScale/branchSlide/fitnessSlide/kappaSlide) is bit-identical.
            let m2_dated_topo = mode2.as_ref().map_or(false, |m| m.w_time_valid_slide > 0.0 || m.w_time_valid_slide_mtm > 0.0);
            assert!(
                w_align_branch == 0.0 && w_align_node == 0.0 && w_align_subtree == 0.0
                    && w_prune_graft == 0.0 && w_reattach_mtm == 0.0 && w_nni == 0.0 && w_nnia == 0.0
                    && !m2_dated_topo,
                "engine: MutSel × align/topology moves not yet wired (the factorOverride reattach/nni fast-path gate + proposal base-sub threading) — deferred-by-name (Inc-c), INCLUDING the Mode-2 dated-topology moves (timeValidSlide/-Mtm). Use treeScale/branchSlide/fitnessSlide/kappaSlide (+ Mode-2 node-time/rate/clock moves)."
            );
            assert!(sub.mix.is_trivial(), "engine: MutSel owns the substitution factor — sub.mix must be trivial (a folded +Γ/+I mixture; the MutSel likelihood is single-class — TS mutSelPrior's subOverride discards params.sub, so the engine loudly rejects the incoherent config TS silently single-classes)");
        }
        if mutsel_sites.is_some() {
            // MutSel-sites is FIXED-alignment (the z is column-keyed) ⇒ align/topology moves would break the
            // z-map; guard them off (Mode-1 weights AND Mode-2 dated-topology), like codon-site-ω.  The per-column
            // profile mixture already IS the substitution mixture ⇒ sub.mix must be trivial (a folded +Γ/+I would
            // double-count — TS mutSelSitesPrior's subOverride discards params.sub).
            let m2_dated_topo = mode2.as_ref().map_or(false, |m| m.w_time_valid_slide > 0.0 || m.w_time_valid_slide_mtm > 0.0);
            assert!(
                w_align_branch == 0.0 && w_align_node == 0.0 && w_align_subtree == 0.0
                    && w_prune_graft == 0.0 && w_reattach_mtm == 0.0 && w_nni == 0.0 && w_nnia == 0.0
                    && !m2_dated_topo,
                "engine: MutSel-sites is FIXED-alignment (per-column z-map) — align/topology moves (incl. Mode-2 dated-topology) are not supported. Use treeScale/branchSlide + siteMutsel.reassignGibbs/weightGibbs/fitnessSlide."
            );
            assert!(sub.mix.is_trivial(), "engine: MutSel-sites owns the substitution factor — sub.mix must be trivial (the mixture is the per-column fitness-profile classes, not +Γ)");
        }
        if cat.is_some() {
            // CAT is FIXED-alignment (the z is column-keyed) ⇒ align/topology moves would break the z-map;
            // guard them off (Mode-1 weights AND Mode-2 dated-topology), like codon-site-ω / MutSel-sites.  The
            // per-column DP profile mixture already IS the substitution mixture ⇒ sub.mix must be trivial (a
            // folded +Γ/+I would double-count — TS catPoissonPrior's subOverride discards params.sub).  The
            // moving-alignment column repair (onHistoryProposed) is DEFERRED-BY-NAME.
            let m2_dated_topo = mode2.as_ref().map_or(false, |m| m.w_time_valid_slide > 0.0 || m.w_time_valid_slide_mtm > 0.0);
            assert!(
                w_align_branch == 0.0 && w_align_node == 0.0 && w_align_subtree == 0.0
                    && w_prune_graft == 0.0 && w_reattach_mtm == 0.0 && w_nni == 0.0 && w_nnia == 0.0
                    && !m2_dated_topo,
                "engine: CAT is FIXED-alignment (per-column DP z-map) — align/topology moves (incl. Mode-2 dated-topology) + the moving-alignment column repair are not yet wired (deferred-by-name). Use treeScale/branchSlide + cat.reassignGibbs/alphaZSlice/profileSlide (+ CAT-GTR rhoSlide)."
            );
            assert!(sub.mix.is_trivial(), "engine: CAT owns the substitution factor — sub.mix must be trivial (the mixture is the per-column DP profile classes, not +Γ)");
        }
        if partition.is_some() {
            // Partitions are FIXED-alignment (the labels are column-keyed, build_msa order) ⇒ align/topology
            // moves would re-index the labels; guard them off (Mode-1 + Mode-2 dated-topology), like CAT.  The
            // per-column rate-/generator-dispatch IS the substitution model ⇒ sub.mix must be trivial (a folded
            // +Γ/+I would compose incoherently — TS partitionRatePrior's subOverride discards params.sub).
            let m2_dated_topo = mode2.as_ref().map_or(false, |m| m.w_time_valid_slide > 0.0 || m.w_time_valid_slide_mtm > 0.0);
            assert!(
                w_align_branch == 0.0 && w_align_node == 0.0 && w_align_subtree == 0.0
                    && w_prune_graft == 0.0 && w_reattach_mtm == 0.0 && w_nni == 0.0 && w_nnia == 0.0
                    && !m2_dated_topo,
                "engine: partitions are FIXED-alignment (per-column labels) — align/topology moves (incl. Mode-2 dated-topology) are not supported. Use treeScale/branchSlide + partition.rateSlide (+ unlinked-gtr freq/exch slides)."
            );
            assert!(sub.mix.is_trivial(), "engine: partitions own the substitution factor — sub.mix must be trivial (the per-column dispatch is the model, not a folded +Γ)");
        }
        if cmixture.is_some() {
            // C-mixture is a MARGINALISED profile mixture (no per-column latent z), but its align/topology
            // proposal emission would need to score the PROFILE-mixture blocky (the mixture-aware-proposal
            // seam of task #22 is +Γ RATE-mixture only) — deferred-by-name, so v1 guards align/topology OFF
            // (loud).  sub.mix must be trivial (C-mixture IS the mixture; a folded +Γ would double-count).
            let m2_dated_topo = mode2.as_ref().map_or(false, |m| m.w_time_valid_slide > 0.0 || m.w_time_valid_slide_mtm > 0.0);
            assert!(
                w_align_branch == 0.0 && w_align_node == 0.0 && w_align_subtree == 0.0
                    && w_prune_graft == 0.0 && w_reattach_mtm == 0.0 && w_nni == 0.0 && w_nnia == 0.0
                    && !m2_dated_topo,
                "engine: C-mixture × align/topology moves not yet wired (the profile-mixture proposal-emission seam) — deferred-by-name. Use treeScale/branchSlide + mixWeightGibbs/mixProfileGibbs/mixExchGibbs."
            );
            assert!(sub.mix.is_trivial(), "engine: C-mixture owns the substitution factor — sub.mix must be trivial (the profile mixture IS the model, not a folded +Γ)");
        }
        if mixdom_term.is_some() {
            // MixDom (slice 2b) OWNS BOTH factors via the withIndelOrdering seam and — UNLIKE every other
            // §A0 plugin — ALLOWS alignment moves (that is the point: alignBranch/alignNode/alignSubtree
            // co-sample the MSA + ψ).  It is FIXED-TOPOLOGY v1: a topology change creates/destroys branches,
            // whose ψ needs the full reconcile over the proposed-vs-old branch sets (the align-move reconcile
            // here handles only the one realigned branch); topology MixDom is a later slice.  So topology +
            // Mode-2 dated-topology are refused (loud).  sub.mix trivial (MixDom carries its own domain
            // mixture); it owns the indel factor so indel_off / mixfrag / base-indel-sampling are refused.
            let m2_dated_topo = mode2.as_ref().map_or(false, |m| m.w_time_valid_slide > 0.0 || m.w_time_valid_slide_mtm > 0.0);
            assert!(
                w_prune_graft == 0.0 && w_reattach_mtm == 0.0 && w_nni == 0.0 && w_nnia == 0.0 && !m2_dated_topo,
                "engine: MixDom is FIXED-TOPOLOGY v1 — topology moves (pruneGraft/reattachMtm/nni/nniAlign + Mode-2 dated-topology) are not wired (a topology change needs the full ψ reconcile over created/destroyed branches). Use treeScale/branchSlide + alignBranch + resampleOrdering."
            );
            // Slice 2b wires the MixDom hook (ψ reconcile + telescoped ordered target) for alignBranch ONLY
            // (one realigned branch ⇒ no reconcile Set-order hazard).  alignNode/alignSubtree realign MULTIPLE
            // branches ⇒ their reconcile re-introduces the order hazard — DEFERRED-BY-NAME (a follow-up slice).
            // Refused LOUD (else they'd dispatch the non-MixDom align variant, silently scoring base TKF + not
            // reconciling ψ — a wrong result).
            assert!(
                w_align_node == 0.0 && w_align_subtree == 0.0,
                "engine: MixDom × alignNode/alignSubtree not yet wired (multi-branch ψ reconcile + Set-order hazard) — deferred-by-name (rust-port-mixdom-plan slice 2b). Use alignBranch + treeScale/branchSlide + resampleOrdering."
            );
            assert!(sub.mix.is_trivial(), "engine: MixDom owns both likelihood factors and carries its own per-domain mixture — sub.mix must be trivial (no folded +Γ/+I).");
            assert!(!indel_off && mixfrag.is_none() && indel.is_none(), "engine: MixDom owns the indel factor — indel_off / mixfrag / base-indel-sampling are incompatible (the per-domain TKF91 indel is in the ordered forward).");
            assert!(mode2.is_none(), "engine: MixDom × Mode-2 (dated time-tree) is not wired — deferred-by-name.");
        }
        if gy94.is_some() {
            // #90B — GY94 single-classes a rate mixture (its subOverride ignores params.sub, where +Γ/+I
            // fold as a blocky matrix), so a non-trivial sub.mix would make the engine peel the +Γ
            // block-mixture of the GY94 Q while TS scores single-class ⇒ a nats divergence.  The CLI refuses
            // `--sample-gy-omega --gamma/--invariable` upfront (factor-registry conflictsWith), so this is an
            // unreachable BACKSTOP matching the 10 sibling override-owner guards above (gy94 was the one
            // missing it).  CAT+Γ / GY94+Γ (the proper +Γ-mixture-of-the-override) is a named future item.
            assert!(sub.mix.is_trivial(), "engine: GY94 owns the substitution factor — sub.mix must be trivial (the CLI refuses --sample-gy-omega × +Γ/+I; a folded mixture would double-score the GY94 Q)");
        }
        let mut history = History::from_data(d);
        // Mode-2 (dated): branch lengths are DERIVED from node ages × clock rates (the source of
        // truth), overwriting the (redundant) input branch_length so cur_ll + every move score the
        // derived lengths.  Mode-1 (mode2 = None) leaves the input branch_length untouched.
        if let Some(m2) = &mode2 {
            derive_branch_lengths_into(&m2.node_times, &m2.clock_rates, &history.tree, m2.root, &mut history.branch_length);
        }
        // A RASER chain replaces the observation table with the m·A leaf-broadcast CSR (residue x lights
        // {k·A+x}) so the LIKELIHOOD peel runs over the compound alphabet; non-RASER keeps the input table.
        let obs_table = if let Some(rs) = &raser {
            let (o, f) = crate::raser::raser_obs_expansion_csr(rs.m, rs.base_pi.len());
            ObsTable { offsets: o, flat: f }
        } else {
            obs_table
        };
        // A GTR/GY94/RASER chain OWNS the substitution model: the resident q/pi are DERIVED from the
        // initial params (the fixed input q/pi are ignored), rebuilt on every accepted param move.  GTR
        // rebuilds both q and pi (freq sampled); GY94 rebuilds only q (pi = normalized codon_freqs, fixed);
        // RASER's `q` is the m·A COMPOUND (rebuilt on ν/α slide) and `pi` = the ν/α-INDEPENDENT compound
        // stationary (fixed).
        let (q_res, pi_res): (Vec<f64>, Vec<f64>) = if let Some(rs) = &raser {
            rs.compound()
        } else if let Some(ms) = &mutsel {
            ms.build_q(&ms.fitness, ms.kappa)
        } else {
            match (&gtr, &gy94) {
                (Some(gm), _) => (crate::block_gibbs::build_gtr_q(&gm.exch, &gm.freq, gm.normalize), gm.freq.clone()),
                (_, Some(gy)) => crate::codon::build_gy94_rate_matrix(gy.omega, gy.kappa, &gy.codon_freqs, gy.normalize)
                    .expect("engine: initial GY94 codon matrix build"),
                (None, None) => (q_row_major.to_vec(), pi.to_vec()),
            }
        };
        // rng created HERE (not in the struct literal): a MixDom chain seeds its ψ auxiliary at
        // construction (consuming chain rng), matching TS runMCMC's `sampleInitial` so the engine stays in
        // rng-lockstep for the move loop.  For a non-MixDom chain rng is NOT consumed before `Self` ⇒
        // byte-identical to the prior `rng: MersenneTwister::new(seed)`.
        let mut rng = MersenneTwister::new(seed);
        // MixDom ψ seed — a whole-tree SamplePaths over `d.edges` ARRAY order (= TS `history.tree` Set
        // order, which `serializeHistory` emits + TS `sampleOrdering` iterates).  The per-branch traceback
        // consumes a VARIABLE number of draws, so the branch ORDER — not just the final stream position —
        // must match TS, else the sampled ψ values diverge.  Stored CANONICAL (lo→hi), like TS BranchPaths.
        if let Some(md) = &mut mixdom_term {
            let root = canonical_root(&history.tree);
            let dir = directed_topology(&history.tree, root);
            let order: Vec<BranchKey> = d.edges.iter().map(|e| make_branch_key(e[0], e[1])).collect();
            let (drawn, _lp) = sample_paths(&mut || rng.random(), &order, root, &history, lambda, mu, r);
            let mut psi: FxHashMap<BranchKey, Vec<u8>> = FxHashMap::default();
            for (bk, ad) in drawn {
                let (lo, hi) = parse_branch(bk);
                psi.insert(bk, orient_psi_path(&ad, lo, anc(lo, hi, &dir)));
            }
            md.psi = psi;
        }
        // cur_ll carries the LIKELIHOOD only (the runner's `currentLL`); the prior is recomputed per move.
        // MixDom ⇒ the ORDERED forward `mixdom_forward_logz_ordered(H, ψ)` (owns both factors).  Else the
        // initial cur_ll uses the resident IndelFactor — MixFrag ⇒ Override, Electric Monk ⇒ ConstantZero
        // (logIndel ≡ 0), else base TKF92 Rates.  Scoped so init_indel's borrow of `mixfrag` ends before
        // `mixfrag` is moved into the struct below.
        let cur_ll = if let Some(md) = &mixdom_term {
            mixdom_forward_logz_ordered(&history, &md.params, &md.psi, &md.leaf_names, &obs_table)
        } else {
            let init_indel = if let Some(mf) = &mixfrag {
                IndelFactor::Override { lambda, mu, mixture: mf }
            } else if indel_off {
                IndelFactor::ConstantZero
            } else {
                IndelFactor::Rates { lambda, mu, r }
            };
            let sf = sub_factor_core(site_omega.as_ref(), branch_omega.as_ref(), branch_site_omega.as_ref(), mutsel_sites.as_ref(), cat.as_ref(), partition.as_ref(), cmixture.as_ref(), &q_res, &pi_res, sub.mix);
            engine_likelihood(&history, &sf, &init_indel, &obs_table)
        };
        let caps = CapCfg::from_initial(&history, max_internal_seq_len_ratio, max_seq_length, max_branch_length);
        EngineState {
            history,
            rng,
            q: q_res,
            pi: pi_res,
            // The attach scorer's base generator = the INPUT params.sub (what TS's
            // makeCarriedCLVScorer(…, config.params) uses); the override/GTR do NOT update it.
            scorer_q: q_row_major.to_vec(),
            scorer_pi: pi.to_vec(),
            lambda,
            mu,
            r,
            cur_ll,
            log_scale_bound,
            w_tree_scale,
            w_branch_slide,
            bl_prior_rate,
            indel,
            w_align_branch,
            w_align_node,
            w_align_subtree,
            subtree_expansion_prob,
            w_prune_graft,
            w_reattach_mtm,
            reattach_k,
            pendant_sigma,
            attach_likelihood,
            w_nni,
            w_nnia,
            realign_only_when_necessary,
            band_width,
            minimal_realign_envelope,
            minimal_env_flank_erode,
            local_envelope,
            indel_off,
            mixfrag,
            caps,
            iter: 0,
            indel_sigma: [SIGMA_INDEL; 3],
            indel_window: [(0, 0); 3],
            sub,
            gtr,
            gy94,
            raser,
            mutsel,
            site_omega,
            branch_omega,
            branch_site_omega,
            mutsel_sites,
            cat,
            partition,
            cmixture,
            obs_table,
            mode2,
            mixdom_term,
        }
    }

    /// The current resident state's full target log-density = the carried LIKELIHOOD (`cur_ll`) plus the
    /// full prior recomputed from the resident params (`engine_prior`, incl. the GTR Gamma+Dirichlet term
    /// — the readout is now complete, unlike the pre-restructure value which omitted the GTR constant).
    /// The prior recompute is O(params) (a few scalars + O(A²) GTR terms + O(#branches) bl) — dominated by
    /// the O(data) likelihood, so this is not an asymptotic regression.
    pub fn current_log_target(&self) -> f64 {
        let indel_h = self.indel.map(|c| c.h);
        let gtr_args = self
            .gtr
            .as_ref()
            .map(|gm| (gm.exch.as_slice(), gm.freq.as_slice(), gm.a_rho, gm.b_rho, gm.a_pi));
        let gy94_args = self
            .gy94
            .as_ref()
            .map(|gy| (gy.omega, gy.kappa, gy.omega_shape, gy.omega_rate, gy.kappa_shape, gy.kappa_rate, gy.sample_kappa));
        // MixDom (slice 4): the term's logProb is `base.logProb(0) + paramPrior`, so the full target is
        // `cur_ll (the ordered forward) + the MixDom param prior` (engine_prior is 0 — no bl/indel/sub/gtr).
        let mixdom_prior = self.mixdom_term.as_ref().map_or(0.0, mixdom_param_prior);
        self.cur_ll
            + engine_prior(&self.history, self.lambda, self.mu, self.r, self.bl_prior_rate, indel_h, self.sub, gtr_args, gy94_args)
            + mixdom_prior
    }

    /// The FULL absolute prior of the current resident state = TS `sumPrior`/`currentPrior` (the sum over
    /// every priorTerm's logProb).  Native runner (§P3 inc2) per-iteration `logPriors[]` source.  Assembles
    /// the SAME components the move arms use for their accept, in the CLI `priorTerms` registration order
    /// that matches TS sumPrior (gated): `engine_prior` (gtr + α(+Γ) + β(+I) + indel + gy94 + bl — CLI
    /// fold order, task #83) + the one active substitution-OWNER term's prior
    /// (site-ω/branch-ω/branch-site/mutsel-sites/cat/partition/cmixture/mutsel/raser — mutually exclusive; the
    /// SAME if-else chain as `run_move`'s `owner_prior`, KEEP IN SYNC) + the MixDom param prior, THEN the
    /// Mode-2 terms (tree-prior + clock + calibration + tip-date) FOLDED onto that running sum via
    /// `mode2_log_prior_onto` — NOT added as a fresh subtotal — so the flat accumulation matches TS `sumPrior`'s
    /// CLI registration order (param terms before the dated terms) bit-for-bit in combined chains.
    /// `current_log_target` is cur_ll + a SUBSET of this (it omits owner/mode2/raser/mutsel), so this is the
    /// authoritative full prior.
    pub fn log_prior_full(&self) -> f64 {
        let indel_h = self.indel.map(|c| c.h);
        let gtr_args = self
            .gtr
            .as_ref()
            .map(|gm| (gm.exch.as_slice(), gm.freq.as_slice(), gm.a_rho, gm.b_rho, gm.a_pi));
        let gy94_args = self
            .gy94
            .as_ref()
            .map(|gy| (gy.omega, gy.kappa, gy.omega_shape, gy.omega_rate, gy.kappa_shape, gy.kappa_rate, gy.sample_kappa));
        // The one active substitution-OWNER term's prior (mutually exclusive; same if-else as `run_move`'s
        // `owner_prior`, KEEP IN SYNC) + the MixDom param prior — PRE-COMPUTED scalars for `full_prior_of`,
        // which folds them + bl + the dated terms in the CLI registration order (task #83).
        let owner_prior = if let Some(rs) = self.site_omega.as_ref() {
            site_omega_log_prior(rs, &self.history)
        } else if let Some(rs) = self.branch_omega.as_ref() {
            branch_omega_log_prior(rs)
        } else if let Some(rs) = self.branch_site_omega.as_ref() {
            branch_site_omega_log_prior(rs, &self.history)
        } else if let Some(rs) = self.mutsel_sites.as_ref() {
            mutsel_sites_log_prior(rs, &self.history)
        } else if let Some(rs) = self.cat.as_ref() {
            cat_log_prior(rs, &self.history)
        } else if let Some(rs) = self.partition.as_ref() {
            partition_log_prior(rs)
        } else if let Some(rs) = self.cmixture.as_ref() {
            cmixture_log_prior(rs)
        } else if let Some(ms) = self.mutsel.as_ref() {
            mutsel_scalar_prior(&ms.fitness, &ms.free_indices, ms.fitness_prior_sd, ms.kappa, ms.kappa_shape, ms.kappa_rate, ms.sample_kappa)
        } else if let Some(rs) = self.raser.as_ref() {
            raser_scalar_prior(rs.nu, rs.alpha, rs.nu_shape, rs.nu_rate, rs.alpha_shape, rs.alpha_rate, rs.sample_alpha)
        } else {
            0.0
        };
        let mixdom_prior = self.mixdom_term.as_ref().map_or(0.0, mixdom_param_prior);
        // The resident full prior in EXACT CLI registration order (`ts/run-analysis.ts`): substitution/indel
        // (`engine_prior` with bl_rate=None ⇒ gtr+α+β+indel+gy94) → the one active substitution OWNER → MixDom
        // → branch-length (bl AFTER the owner slot, CLI 1159) → the Mode-2 dated terms (folded on last via
        // `mode2_log_prior_onto`, NOT a fresh subtotal).  Matches the accept arms' `param_prior_resident` +
        // `full_prior_from_param` EXACTLY (both now bl-after-owner), so inc2's logPriors are consistent with the
        // per-move accept trajectory.  f64 addition is non-associative, so this flat left-fold is what makes a
        // combined chain (owner+indel, owner+bl, `--time-tree --sample-indel`/`--gtr`/`--sample-gamma`)
        // bit-identical to TS `sumPrior` — a per-family delta diverges ~1e-15 (task #83).
        let mut p = engine_prior(&self.history, self.lambda, self.mu, self.r, None, indel_h, self.sub, gtr_args, gy94_args);
        p += owner_prior;
        p += mixdom_prior;
        p += log_bl_prior(&self.history, self.bl_prior_rate); // bl AFTER the owner/mixdom slot (CLI order; task #83)
        if let Some(m2) = self.mode2.as_ref() {
            p = mode2_log_prior_onto(p, m2, &self.history.tree);
        }
        p
    }

    /// One MCMC step on the resident state.  Runs the move dispatch ([`Self::run_move`]), then the
    /// per-iteration bookkeeping the runner does at the END of each iteration: accumulate the indel-slide
    /// acceptance window and, at the hundred-boundaries (`(iter+1)%100==0 && iter < burnIn+100`, burnIn=0
    /// for the engine ⇒ ONE adaptation at iter 99), adapt each indel axis's σ
    /// (`sigma = clamp(sigma·exp(accepted/proposed − 0.44), 1e-3, 5)`) and reset its window — the F5.5
    /// extension-F adaptation of `ts/mcmc-runner.ts:4746-4770` + `IndelSlideOperator.adapt`.  Detailed
    /// balance is preserved because adaptation is frozen after this finalise (burn-in-only).
    pub fn step(&mut self) -> (u8, f64, bool) {
        let iter = self.iter;
        let out = self.run_move();
        // Accumulate the per-axis acceptance window (κ=2, rate=3, r=4 ⇒ index 0/1/2).
        if out.0 == 2 || out.0 == 3 || out.0 == 4 {
            let ax = (out.0 - 2) as usize;
            self.indel_window[ax].0 += 1;
            if out.2 {
                self.indel_window[ax].1 += 1;
            }
        }
        // Accumulate the GTR freq(15)/exch(14) acceptance windows.
        if let Some(gm) = self.gtr.as_mut() {
            if out.0 == 15 {
                gm.freq_win.0 += 1;
                if out.2 {
                    gm.freq_win.1 += 1;
                }
            } else if out.0 == 14 {
                gm.exch_win.0 += 1;
                if out.2 {
                    gm.exch_win.1 += 1;
                }
            }
        }
        // Accumulate the BDMM mig-slide (op 52) window — the ONLY adapting BDMM slide (PositiveVectorSlide
        // has no isBurnIn guard; the scalar slides 49/50/51/53 have σ FIXED).
        if out.0 == 52 {
            if let Some(m2) = self.mode2.as_mut() {
                m2.bdmm_mig_win.0 += 1;
                if out.2 {
                    m2.bdmm_mig_win.1 += 1;
                }
            }
        }
        // Accumulate the MASCO NeSlide (op 57) / migSlide (op 58) windows — BOTH are PositiveVectorSlides
        // that adapt at iter 99 (no isBurnIn guard), UNLIKE the coalescent's Ne-Gibbs.
        if out.0 == 57 {
            if let Some(m2) = self.mode2.as_mut() {
                m2.mascot_ne_win.0 += 1;
                if out.2 {
                    m2.mascot_ne_win.1 += 1;
                }
            }
        } else if out.0 == 58 {
            if let Some(m2) = self.mode2.as_mut() {
                m2.mascot_mig_win.0 += 1;
                if out.2 {
                    m2.mascot_mig_win.1 += 1;
                }
            }
        }
        // Accumulate the C-mixture mixProfileGibbs(86) / mixExchGibbs(87) windows — both adapt at iter 99
        // (MixProfileOperator / MixExchOperator have no isBurnIn guard; mixWeightGibbs does NOT adapt).
        if out.0 == 86 {
            if let Some(cm) = self.cmixture.as_mut() {
                cm.profile_win.0 += 1;
                if out.2 {
                    cm.profile_win.1 += 1;
                }
            }
        } else if out.0 == 87 {
            if let Some(cm) = self.cmixture.as_mut() {
                cm.exch_win.0 += 1;
                if out.2 {
                    cm.exch_win.1 += 1;
                }
            }
        }
        // Accumulate the MixDom train-move windows: freq(89)/exch(90)/indelKappa(91)/indelRate(92) ADAPT at
        // iter 99 (indices 0..3); nu(93)/kappaMain(94) do NOT adapt (their ops have no `adapt`).
        if (89..=92).contains(&out.0) {
            if let Some(md) = self.mixdom_term.as_mut() {
                let wi = (out.0 - 89) as usize;
                md.train_window[wi].0 += 1;
                if out.2 {
                    md.train_window[wi].1 += 1;
                }
            }
        }
        // Adapt σ / K / S at the hundred-boundary (burnIn=0 ⇒ the single isFirstPostBurnIn finalise at
        // iter 99).  burnIn>0 (multiple adaptations) is DEFERRED-BY-NAME — the engine has no burnIn param (§15).
        const BURN_IN: usize = 0;
        if (iter + 1) % 100 == 0 && iter < BURN_IN + 100 {
            for ax in 0..3 {
                let (proposed, accepted) = self.indel_window[ax];
                if proposed == 0 {
                    continue; // ts: `if (w.proposed === 0) continue;`
                }
                let rate = accepted as f64 / proposed as f64;
                self.indel_sigma[ax] = (self.indel_sigma[ax] * (rate - 0.44).dexp()).clamp(1e-3, 5.0);
                self.indel_window[ax] = (0, 0);
            }
            // GTR freq/exch adaptation (ports of gtr-blockgibbs.ts FreqBlockOperator.adapt /
            // ExchBlockOperator.adapt).  Independent of the indel adapt (each op adapts its own state).
            if let Some(gm) = self.gtr.as_mut() {
                // freqBlockGibbs: S → target 30% accept EVERY adapt; K → throughput hill-climb every 4th.
                let (fp, fa) = gm.freq_win;
                if fp > 0 {
                    let rate = fa as f64 / fp as f64;
                    gm.freq_s = (gm.freq_s * (0.4 * (0.30 - rate)).dexp()).clamp(2.0, 5000.0);
                    gm.freq_n_adapt += 1;
                    if gm.freq_n_adapt % 4 == 0 {
                        let tput = gm.freq_k as f64 * rate;
                        if tput < gm.freq_last_tput {
                            gm.freq_k_dir = -gm.freq_k_dir;
                        }
                        let a = gm.freq.len() as i64;
                        gm.freq_k = (gm.freq_k as i64 + gm.freq_k_dir).clamp(2, a) as usize;
                        gm.freq_last_tput = tput;
                    }
                    gm.freq_win = (0, 0);
                }
                // exchBlockGibbs: K → target 30% accept EVERY adapt.  `f64::round` here matches JS
                // `Math.round` (the arg `K·exp(·)` is strictly positive, and both round half up for
                // positive values — the only case where they'd diverge, negative halves, never arises).
                let (ep, ea) = gm.exch_win;
                if ep > 0 {
                    let rate = ea as f64 / ep as f64;
                    let a = gm.freq.len();
                    let num_pairs = (a * (a - 1) / 2) as i64;
                    gm.exch_k = ((gm.exch_k as f64 * (0.5 * (rate - 0.30)).dexp()).round() as i64)
                        .clamp(1, num_pairs.max(1)) as usize;
                    gm.exch_win = (0, 0);
                }
            }
            // BDMM mig-slide σ adaptation (mascot.ts PositiveVectorSlide.adapt): sigma = clamp(sigma·
            // exp(rate − 0.44), 1e-3, 10) — NOTE clamp max 10 (not the indel's 5). The scalar BDMM slides
            // do NOT adapt (their `adapt` guards !isBurnIn). Mirrors [[rust-port-adaptation-fires-at-iter99]].
            if let Some(m2) = self.mode2.as_mut() {
                let (p, a) = m2.bdmm_mig_win;
                if p > 0 {
                    let rate = a as f64 / p as f64;
                    m2.bdmm_mig_sigma = (m2.bdmm_mig_sigma * (rate - 0.44).dexp()).clamp(1e-3, 10.0);
                    m2.bdmm_mig_win = (0, 0);
                }
            }
            // MASCO NeSlide/migSlide σ adaptation (mascot.ts PositiveVectorSlide.adapt): both adapt at iter
            // 99 (no isBurnIn guard); clamp max 10 (the PositiveVectorSlide bound, NOT the indel's 5).
            if let Some(m2) = self.mode2.as_mut() {
                let (p, a) = m2.mascot_ne_win;
                if p > 0 {
                    let rate = a as f64 / p as f64;
                    m2.mascot_ne_sigma = (m2.mascot_ne_sigma * (rate - 0.44).dexp()).clamp(1e-3, 10.0);
                    m2.mascot_ne_win = (0, 0);
                }
                let (p, a) = m2.mascot_mig_win;
                if p > 0 {
                    let rate = a as f64 / p as f64;
                    m2.mascot_mig_sigma = (m2.mascot_mig_sigma * (rate - 0.44).dexp()).clamp(1e-3, 10.0);
                    m2.mascot_mig_win = (0, 0);
                }
            }
            // C-mixture profileGibbs K/S + exchGibbs K adaptation (ports of MixProfileOperator.adapt /
            // MixExchOperator.adapt — IDENTICAL arithmetic to the GTR freq/exch adapt above).
            if let Some(cm) = self.cmixture.as_mut() {
                // profileGibbs: S → 30% accept EVERY adapt; K → throughput hill-climb every 4th (clamp 2..A).
                let (pp, pa) = cm.profile_win;
                if pp > 0 {
                    let rate = pa as f64 / pp as f64;
                    cm.profile_s = (cm.profile_s * (0.4 * (0.30 - rate)).dexp()).clamp(2.0, 5000.0);
                    cm.profile_n_adapt += 1;
                    if cm.profile_n_adapt % 4 == 0 {
                        let tput = cm.profile_k as f64 * rate;
                        if tput < cm.profile_last_tput {
                            cm.profile_k_dir = -cm.profile_k_dir;
                        }
                        let a = cm.a as i64;
                        cm.profile_k = (cm.profile_k as i64 + cm.profile_k_dir).clamp(2, a.max(2)) as usize;
                        cm.profile_last_tput = tput;
                    }
                    cm.profile_win = (0, 0);
                }
                // exchGibbs: K → 30% accept EVERY adapt (clamp 1..numPairs; `f64::round` == JS Math.round here).
                let (ep, ea) = cm.exch_win;
                if ep > 0 {
                    let rate = ea as f64 / ep as f64;
                    let num_pairs = (cm.a * (cm.a.saturating_sub(1)) / 2).max(1) as i64;
                    cm.exch_k = ((cm.exch_k as f64 * (0.5 * (rate - 0.30)).dexp()).round() as i64)
                        .clamp(1, num_pairs) as usize;
                    cm.exch_win = (0, 0);
                }
            }
            // MixDom train adapt (ports of MixDomFreqOperator/MixDomExchOperator/MixDomIndelSlide.adapt):
            // freq S+K IDENTICAL to the GTR freq adapt; exch K IDENTICAL to the GTR exch adapt; the two
            // indel slides' σ IDENTICAL to the indel-rate adapt (clamp 1e-3..5).  Each op adapts its own
            // state (order-independent).  nu/kappaMain do NOT adapt.
            if let Some(md) = self.mixdom_term.as_mut() {
                let a = md.params.a;
                let (fp, fa) = md.train_window[0];
                if fp > 0 {
                    let rate = fa as f64 / fp as f64;
                    md.freq_s = (md.freq_s * (0.4 * (0.30 - rate)).dexp()).clamp(2.0, 5000.0);
                    md.freq_nadapt += 1;
                    if md.freq_nadapt % 4 == 0 {
                        let tput = md.freq_k as f64 * rate;
                        if tput < md.freq_last_tput {
                            md.freq_kdir = -md.freq_kdir;
                        }
                        md.freq_k = (md.freq_k as i64 + md.freq_kdir).clamp(2, (a as i64).max(2)) as usize;
                        md.freq_last_tput = tput;
                    }
                    md.train_window[0] = (0, 0);
                }
                let (ep, ea) = md.train_window[1];
                if ep > 0 {
                    let rate = ea as f64 / ep as f64;
                    let n_exch = (a * a.saturating_sub(1) / 2).max(1) as i64;
                    md.exch_k = ((md.exch_k as f64 * (0.5 * (rate - 0.30)).dexp()).round() as i64).clamp(1, n_exch) as usize;
                    md.train_window[1] = (0, 0);
                }
                let (kp, ka) = md.train_window[2];
                if kp > 0 {
                    let rate = ka as f64 / kp as f64;
                    md.kappa_sigma = (md.kappa_sigma * (rate - 0.44).dexp()).clamp(1e-3, 5.0);
                    md.train_window[2] = (0, 0);
                }
                let (rp, ra) = md.train_window[3];
                if rp > 0 {
                    let rate = ra as f64 / rp as f64;
                    md.rate_sigma = (md.rate_sigma * (rate - 0.44).dexp()).clamp(1e-3, 5.0);
                    md.train_window[3] = (0, 0);
                }
            }
        }
        self.iter += 1;
        out
    }

    /// The move dispatch: one move-SELECTION draw `rng()·total` accumulated in `selectMove` order
    /// (core moves — treeScale before branchSlide — THEN term-ops in declaration order: the 3 indel
    /// slides κ, rate, r), the selected move's proposal draws, then the accept draw.  Mutates the
    /// resident state in place (accept) or reverts.  Returns `(move_type, logHR, accepted)`.  The
    /// indel slides read the per-axis adaptive `indel_sigma`; [`Self::step`] does the window/adapt.
    fn run_move(&mut self) -> (u8, f64, bool) {
        let EngineState {
            history, rng, q, pi, scorer_q, scorer_pi, lambda, mu, r, cur_ll, log_scale_bound, w_tree_scale, w_branch_slide, bl_prior_rate, indel, w_align_branch, w_align_node, w_align_subtree, subtree_expansion_prob, w_prune_graft, w_reattach_mtm, reattach_k, pendant_sigma, attach_likelihood, w_nni, w_nnia, realign_only_when_necessary, band_width, minimal_realign_envelope, minimal_env_flank_erode, local_envelope, indel_off, mixfrag, caps, indel_sigma, iter: _, indel_window: _, sub, gtr, gy94, raser, mutsel, site_omega, branch_omega, branch_site_omega, mutsel_sites, cat, partition, cmixture, obs_table, mode2, mixdom_term,
        } = self;
        let caps = *caps;
        let (reattach_k, pendant_sigma) = (*reattach_k, *pendant_sigma);
        let attach_likelihood = *attach_likelihood;
        let (w_nni, w_nnia) = (*w_nni, *w_nnia);
        let realign_only_when_necessary = *realign_only_when_necessary;
        let band_width = *band_width;
        let minimal_realign_envelope = *minimal_realign_envelope;
        let minimal_env_flank_erode = *minimal_env_flank_erode;
        let local_envelope = *local_envelope;
        let indel_h = indel.map(|c| c.h);
        let (w_kappa, w_rate, w_r) = match indel {
            Some(c) => (c.w_kappa, c.w_rate, c.w_r),
            None => (0.0, 0.0, 0.0),
        };
        // Substitution model: `sub_snap` (Copy) is the CURRENT mixture state (read by every move's logSub +
        // the folded +I/+Γ priors); the param arms below mutate the resident `sub` (&mut) on accept.  The
        // +I/+Γ term-ops (pInvSlide/alphaSlide) contribute to the pool by term PRESENCE (like the indel
        // slides), regardless of weight — matching the TS `terms[]`→`termOps` pooling.
        let sub_snap = *sub;
        let (has_pinv, has_alpha, w_pinv, w_alpha) = match sub_snap.moves {
            Some(sm) => (sm.has_invariable, sm.has_gamma, sm.w_pinv, sm.w_alpha),
            None => (false, false, 0.0, 0.0),
        };
        // GTR term-ops: exchBlockGibbs (pool order FIRST — the gtr term's operator[0]) then freqBlockGibbs.
        // Present ⟺ the gtr term is in `terms[]` (both ops pooled regardless of weight).
        let (has_gtr, w_exch, w_freq) = match gtr {
            Some(gm) => (true, gm.w_exch, gm.w_freq),
            None => (false, 0.0, 0.0),
        };
        // GY94 term-ops: omegaSlide (pool order FIRST — the goldman-yang term's operator[0]) then
        // kappaSlide (only when sample_kappa).  Present ⟺ the goldman-yang term is in `terms[]`.
        let (has_gy94, w_omega, w_kappa_gy, sample_kappa_gy) = match gy94 {
            Some(gy) => (true, gy.w_omega, if gy.sample_kappa { gy.w_kappa } else { 0.0 }, gy.sample_kappa),
            None => (false, 0.0, 0.0, false),
        };
        // RASER term-ops (`--sample-raser`, mutually exclusive with GY94): nuSlide (pool order FIRST —
        // the raser term's operator[0]) then alphaSlide (only when sample_alpha).  Present ⟺ the raser
        // term is in `terms[]`.  Codes 59 (nuSlide) / 60 (alphaSlide), above the Mode-2 range (≤58).
        let (has_raser, w_nu_r, w_alpha_r, sample_alpha_r) = match raser {
            Some(rs) => (true, rs.w_nu, if rs.sample_alpha { rs.w_alpha } else { 0.0 }, rs.sample_alpha),
            None => (false, 0.0, 0.0, false),
        };
        // MutSel term-ops (`--sample-mutsel`, mutually exclusive with GY94/GTR/RASER): fitnessSlide (pool
        // order FIRST — the mutsel term's operator[0]) then kappaSlide (only when sample_kappa).  Codes
        // 63 (fitnessSlide) / 64 (kappaSlide).
        let (has_mutsel, w_fit_m, w_kappa_m, sample_kappa_m) = match mutsel {
            Some(ms) => (true, ms.w_fitness, if ms.sample_kappa { ms.w_kappa } else { 0.0 }, ms.sample_kappa),
            None => (false, 0.0, 0.0, false),
        };
        // codon-site-ω term-ops (`--sample-site-omega`, subst owner, mutually exclusive with GY94/GTR/
        // RASER/MutSel): reassignGibbs (pool order FIRST — the term's operator[0]) then weightGibbs.  Both
        // are `kind:'gibbs'`, but the runner reports `logHR = Δll + Δprior` in the trace (mcmc-runner.ts:4503
        // sets `p.logHR = logAccept` before the deterministic-accept kernelAccept).  Codes 65/66.
        let (has_site_omega, w_reassign_so, w_weight_so) = match site_omega {
            Some(rs) => (true, rs.w_reassign, rs.w_weight),
            None => (false, 0.0, 0.0),
        };
        // branch-ω term-ops (`--branch-omega`, subst owner): C `ClassOmegaSlide` ops (omegaSlide0..C-1), each
        // a `kind:'mh'` multiplicative log-space RW with the SAME selection weight `w_omega`.  Codes 67..67+C.
        let (has_branch_omega, w_bo, c_bo) = match branch_omega {
            Some(rs) => (true, rs.w_omega, rs.c()),
            None => (false, 0.0, 0usize),
        };
        // branch-site-ω term-ops (`--branch-site-omega`, subst owner): reassignGibbs(71) + weightGibbs(72) +
        // omega0Slide(73) + omega2Slide(74), in the term's operator[] order.
        let (has_branch_site, w_reassign_bs, w_weight_bs, w_omega0_bs, w_omega2_bs) = match branch_site_omega {
            Some(rs) => (true, rs.w_reassign, rs.w_weight, rs.w_omega0, rs.w_omega2),
            None => (false, 0.0, 0.0, 0.0, 0.0),
        };
        // MutSel-sites term-ops (`--sample-mutsel-sites`, subst owner): reassignGibbs(75) + weightGibbs(76) +
        // fitnessSlide(77), in the mutSelSites term's operator[0..2] order.
        let (has_mutsel_sites, w_reassign_ms, w_weight_ms, w_fitness_ms) = match mutsel_sites {
            Some(rs) => (true, rs.w_reassign, rs.w_weight, rs.w_fitness),
            None => (false, 0.0, 0.0, 0.0),
        };
        // CAT term-ops (`--sample-cat`, subst owner): reassignGibbs(78) + alphaZSlice(79) + profileSlide(80)
        // [+ (CAT-GTR) rhoSlide(81)], in the catPoissonPrior operator[] order.  (profileInformed is default-off
        // ⇒ absent from the pool.)  reassign/alpha arms land in slices 3/4 (unreachable until then — w=0-gated).
        let (has_cat, w_reassign_cat, w_alpha_cat, w_profile_cat, w_rho_cat, cat_is_gtr) = match cat {
            Some(rs) => (true, rs.w_reassign, rs.w_alpha, rs.w_profile, rs.w_rho, rs.rho.is_some()),
            None => (false, 0.0, 0.0, 0.0, 0.0, false),
        };
        // Partition term-ops (`--partition`): rateSlide(82) [+ (unlinked-gtr) freqSlide(83) + exchSlide(84)],
        // in the partitionRatePrior operator[] order.  All Dirichlet-RW MH (the CAT profile/rho-slide pattern).
        let (has_part, w_rate_part, w_freq_part, w_exch_part, part_unlinked) = match partition {
            Some(rs) => (true, rs.w_rate, rs.w_freq, rs.w_exch, rs.unlinked),
            None => (false, 0.0, 0.0, 0.0, false),
        };
        // C-mixture term-ops (`--sample-cmixture`): mixWeightGibbs(85), mixProfileGibbs(86), mixExchGibbs(87),
        // in the cMixtureBlockGibbsPrior operator[] order (weights, profiles, exch; exch default weight 0).
        let (has_cmix, w_weight_cm, w_profile_cm, w_exch_cm) = match cmixture {
            Some(rs) => (true, rs.w_weight, rs.w_profile, rs.w_exch),
            None => (false, 0.0, 0.0, 0.0),
        };
        // MixDom (`--sample-mixdom`) term-ops: resampleOrdering(88) + the slice-4 train moves freq(89)/
        // exch(90)/indelKappa(91)/indelRate(92)/nu(93)/kappaMain(94), in the mixdomTrainTarget operator[]
        // order.  0 ⇒ absent.  The align/branch-length arms are MixDom variants in the core-move dispatch.
        let (w_resample, w_mix_freq, w_mix_exch, w_mix_ik, w_mix_ir, w_mix_nu, w_mix_km) = mixdom_term
            .as_ref()
            .map_or((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), |md| {
                (md.w_resample, md.w_freq, md.w_exch, md.w_indel_kappa, md.w_indel_rate, md.w_nu, md.w_kappa_main)
            });
        // The active substitution-OWNER prior term NOT already in engine_prior (site-ω / branch-ω / mutsel /
        // raser; GY94 & GTR ride in engine_prior).  CONSTANT under a branch-length move ⇒ threaded into
        // apply_score_accept's cur/new prior so it cancels the runner's full-sumPrior diff bit-exactly
        // (Finding 1).  Computed once (current state; term-op arms compute their own cur/new).  0 ⇒ byte-identical.
        let owner_prior: f64 = if let Some(rs) = site_omega.as_ref() {
            site_omega_log_prior(rs, history)
        } else if let Some(rs) = branch_omega.as_ref() {
            branch_omega_log_prior(rs)
        } else if let Some(rs) = branch_site_omega.as_ref() {
            branch_site_omega_log_prior(rs, history)
        } else if let Some(rs) = mutsel_sites.as_ref() {
            mutsel_sites_log_prior(rs, history)
        } else if let Some(rs) = cat.as_ref() {
            cat_log_prior(rs, history)
        } else if let Some(rs) = partition.as_ref() {
            partition_log_prior(rs)
        } else if let Some(rs) = cmixture.as_ref() {
            cmixture_log_prior(rs)
        } else if let Some(ms) = mutsel.as_ref() {
            mutsel_scalar_prior(&ms.fitness, &ms.free_indices, ms.fitness_prior_sd, ms.kappa, ms.kappa_shape, ms.kappa_rate, ms.sample_kappa)
        } else if let Some(rs) = raser.as_ref() {
            raser_scalar_prior(rs.nu, rs.alpha, rs.nu_shape, rs.nu_rate, rs.alpha_shape, rs.alpha_rate, rs.sample_alpha)
        } else {
            0.0
        };
        // The CURRENT GY94 prior args (Copy) — reused by every arm whose ω/κ are unchanged (indel/+I/+Γ/
        // treeScale/branchSlide + the topology weight sites); the ω/κ arms build their own cur/new tuples.
        let gy94_args: Gy94PriorArgs = gy94
            .as_ref()
            .map(|gy| (gy.omega, gy.kappa, gy.omega_shape, gy.omega_rate, gy.kappa_shape, gy.kappa_rate, gy.sample_kappa));
        // The GTR exch/freq prior args — threaded into the topology movers' reattach-WEIGHT priors so each
        // K-trial's prior_prime/prior_hist carries the (constant) GTR prior exactly as TS's flat priorLogProb
        // does.  Dropping it (gtr=None) cancels in the ∝W SELECTION (logSumExp max-subtraction removes the
        // constant) but NOT in the accept log-ratio `(gtr+a)−(gtr+b)` ⇒ a ULP under --gtr (#89B, prior-sum
        // class of #83/#88).  None for a non-GTR chain ⇒ byte-identical.
        let ga: GtrPriorArgs = gtr.as_ref().map(|gm| (gm.exch.as_slice(), gm.freq.as_slice(), gm.a_rho, gm.b_rho, gm.a_pi));
        // The RESIDENT param-family prior subtotal (engine_prior + owner + mixdom) — the accumulation SEED a
        // MODE-2 move folds the dated terms onto (`mode2_log_prior_onto`), so the engine reproduces TS's flat
        // `sumPrior = ((paramPrior + treePrior) + clock + …)` for the dated move's accept (the params are
        // CONSTANT across a dated move ⇒ this resident value seeds BOTH its cur and new prior).  The param
        // ARMS instead fold the (constant) mode2 onto THEIR changing param subtotal via `full_prior_from_param`.
        // Mode-1 (mode2 == None) never reads this.  See `full_prior_from_param` for why the per-family delta
        // diverges ~1e-14 in a combined chain.
        let param_prior_const: f64 = {
            let ga_r = gtr.as_ref().map(|gm| (gm.exch.as_slice(), gm.freq.as_slice(), gm.a_rho, gm.b_rho, gm.a_pi));
            let mixdom_prior_r = mixdom_term.as_ref().map_or(0.0, mixdom_param_prior);
            // CLI order: substitution/indel (NO bl) + owner + mixdom.  The branch-length prior is NOT baked
            // here: in Mode-2 a dated move DERIVES new branch lengths, so a pre-baked bl-prior would be STALE
            // for the proposed state (the dated move's bl-prior delta would read 0, where TS's flat sumPrior
            // sees the fresh derived lengths — a multi-NAT accept error, task #83 stale-bl fix).  Instead the
            // bl-prior is appended FRESH on the CURRENT history at every dated accept-arm fold below, i.e.
            // `mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), …)` — which reads
            // the OLD derived lengths for cur (pre-derive) and the NEW derived lengths for new (post-derive).
            // Bit-identical to the old baked form for Mode-1 and for every non-bl-changing dated move (history
            // unchanged ⇒ fresh == baked ⇒ cancels); fixes the bl-changing dated moves.
            engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, ga_r, gy94_args) + owner_prior + mixdom_prior_r
        };
        // The dated HELPERS (time_valid_slide/fbd_sa, codes 54/55/56) take `param_prior_const` + `bl_rate`
        // directly and fold the bl-prior FRESH on each MTM-candidate history (its own derived lengths), the
        // same stale-bl fix as the common dated slides.
        // The align/reattach/nni PROPOSAL + attach scorer runs over `params.sub` = TS's
        // `tkf92ParamsFromState(currentExtra, config.params).sub`.  A GY94 factor-OVERRIDE (`codon.omega`)
        // touches the TARGET factor ONLY, so `params.sub` stays the BASE input (`scorer_q`); GTR
        // (`gtr.*`) / +Γ (`mix.*`) are FOLDED into `params.sub` by `tkf92ParamsFromState`, so it is the
        // CURRENT resident generator (`q`, rebuilt on accept).  Hence the proposal scorer = base for a
        // GY94 override, else current.  (The TARGET `new_ll` inside each move always uses the current `q`.)
        // For DNA/protein/base and +Γ (base generator not sampled) `scorer_q == q`, so this is a no-op there.
        let (prop_q, prop_pi): (&[f64], &[f64]) = if gy94.is_some() || mutsel.is_some() { (scorer_q, scorer_pi) } else { (q, pi) };
        // §A0 Seam 1b: the resident indel factor threaded into the Electric-Monk move-path (pruneGraft/nni
        // targets + the prune_graft_forward weight + treeScale/branchSlide via apply_score_accept), so Inc 1
        // can flip it to ConstantZero.  Holds COPIES of the resident λ/μ/r (== the `r_frag` threaded verbatim
        // through those fns), so an inline `IndelFactor::Rates{lambda,mu,r:r_frag}` and `&indel_factor` are
        // arithmetically identical ⇒ this threading is bit-neutral.  Owned local (no borrow of λ/μ/r), so the
        // param arms below remain free to mutate them.
        // #90D — capture mixfrag-active as a plain bool NOW (no borrow held) so the r-slide weight override
        // below can read it without clashing with the immutable borrow `indel_factor` holds on *mixfrag.
        let has_mixfrag = mixfrag.is_some();
        let indel_factor = if let Some(mf) = mixfrag {
            IndelFactor::Override { lambda: *lambda, mu: *mu, mixture: mf }
        } else if *indel_off {
            IndelFactor::ConstantZero
        } else {
            IndelFactor::Rates { lambda: *lambda, mu: *mu, r: *r }
        };
        // Mode-2 dated term-ops: present ⟺ the chain is Mode-2 (mode2 = Some).  Pool order (TS
        // priorTerms = [coalescent, strictClock, timeTreeMovesTerm, timeTreeRateMovesTerm]):
        // coalescent.NeGibbs(18, only when sample_ne) FIRST, then nodeHeightSlide(19) / timesScaling(20)
        // / rootHeightSlide(21) (timeTreeMovesTerm), then upDown(22) (timeTreeRateMovesTerm).
        // Tree-prior param-op weight is DISPATCHED (`tree_prior_op_weight`); the node-time / clock-rate
        // move weights are shared across every dated prior.
        #[allow(clippy::type_complexity)]
        let (m2_tree_prior_w, m2_node_height, m2_times_scaling, m2_root_height, m2_up_down, m2_clock_slide, m2_clock_swap, m2_tip_date): (f64, f64, f64, f64, f64, f64, f64, f64) = match mode2.as_ref() {
            Some(m2) => (
                tree_prior_op_weight(m2), m2.w_node_height, m2.w_times_scaling, m2.w_root_height, m2.w_up_down, m2.w_clock_rate_slide, m2.w_clock_rate_swap,
                if m2.tip_date_specs.is_empty() { 0.0 } else { m2.w_tip_date_slide },
            ),
            None => (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        };
        // Dated-topology moves (Mode-2, UCLN only): timeValidSlideMtm (wTVSM) + timeValidSlide (wTVS).
        // Both require the per-branch UCLN rates to resample the created pendant ⇒ guarded on `m2.ucln`
        // (under a strict clock TS refuses these weights upfront; the engine never sets them there).
        let (m2_tvsm, m2_tvs): (f64, f64) = match mode2.as_ref() {
            Some(m2) if m2.ucln => (m2.w_time_valid_slide_mtm, m2.w_time_valid_slide),
            _ => (0.0, 0.0),
        };
        // #89C — build the term-op SELECTION POOL `term_axes` BEFORE `total`, so the normalizer is
        // `builtins + Σ(term_axes)` with the term-op mass summed as ONE separate left-fold from 0.0 —
        // STRUCTURALLY identical to TS `selectMove`'s `totalWeight = <builtins fold> + wTermOps`, where
        // `wTermOps = termOps.reduce((s,{weight}) => s + weight, 0)` (mcmc-runner.ts).  Folding the term-ops
        // INLINE into the builtin fold (`((B + t0) + t1) + …`) is a DIFFERENT f64 sum than `B + (0 + t0 + t1
        // + …)` under FRACTIONAL move weights (`--class-weight-*` / calibrate-weights); integer weights are
        // order/grouping-invariant, so every integer gate passed yet `rng*total` could land in a different
        // selection bin than TS ⇒ selection desync.  Summing the pool via `.sum()` (fold from 0.0, in the
        // SAME push order the walk below consumes) ALSO fixes the latent branch-ω `w_bo * c_bo` multiply
        // (the walk + TS reduce use repeated additions `w_bo + w_bo + …`, which differ for fractional w_bo).
        // The pool push order IS the CLI priorTerms REGISTRATION order (run-analysis.ts) — NOT the historical
        // port order: the CLI registers gtr(589) → gamma/α(595) → invariable/p_inv(600) → indel(624) →
        // owners(~720) → [mode-2 treePrior/clock/tipDate], so the TS `selectMove` pool (a flat `for term in
        // priorTerms: for op in term.operators` sweep) is [gtr.exch(14), gtr.freq(15), alphaSlide(13),
        // pInvSlide(12), indel κ(2)/rate(3)/r(4), owners…, mode-2…].  A reversed pool maps the same RNG draw
        // to a DIFFERENT op ⇒ selection desync whenever ≥2 of {gtr, gamma, invariable, indel} are co-active
        // (#87).  gtr and the OWNERS are mutually exclusive (both own the generator), so gtr-before-owners is
        // harmless.  Pooling by WEIGHT>0 (a weight-0 op is never selected, rng ∈ [0,1) ⇒ measure-zero
        // fall-through) is bit-identical to TS's presence-pooling for the selection SEQUENCE.
        let mut term_axes: Vec<(u8, f64)> = Vec::new();
        if has_gtr {
            // exchBlockGibbs(14) BEFORE freqBlockGibbs(15) — the gtr term's operator[0]/[1] order.
            term_axes.push((14, w_exch));
            term_axes.push((15, w_freq));
        }
        if has_alpha {
            term_axes.push((13, w_alpha));
        }
        if has_pinv {
            term_axes.push((12, w_pinv));
        }
        if indel.is_some() {
            term_axes.push((2, w_kappa));
            term_axes.push((3, w_rate));
            // #90D — MixFrag sets moveWeightOverrides={indelRSlide:0} (ts/substmodels/mixfrag.ts): the base
            // TKF92 fragment-extension `r` is INERT under the fragment-type mixture, so the r-slide's
            // EFFECTIVE weight is 0 (collectMoveWeightOverrides → base=0, mcmc-runner.ts:4174).  TS keeps the
            // op in `termOps` with weight 0 (never selected — rng∈[0,1) ⇒ measure-zero; adds 0 to wTermOps),
            // so push (4, 0.0) when mixfrag owns the indel factor — bit-identical in BOTH the selection walk
            // (acc_w += 0.0 is a no-op) and `total`'s `.sum()`.  κ/rate keep their weights (not overridden).
            // Without this the engine keeps the raw w_r (default 1), so under `--mixfrag --sample-indel` the
            // engine fires the r-slide TS never selects AND `total` carries an extra w_r ⇒ full selection
            // desync from iteration 0.
            let w_r_eff = if has_mixfrag { 0.0 } else { w_r };
            term_axes.push((4, w_r_eff));
        }
        if has_gy94 {
            // omegaSlide(16) BEFORE kappaSlide(17) — the goldman-yang term's operator[0]/[1] order.
            term_axes.push((16, w_omega));
            if sample_kappa_gy {
                term_axes.push((17, w_kappa_gy));
            }
        }
        if has_raser {
            // nuSlide(59) BEFORE alphaSlide(60) — the raser term's operator[0]/[1] order (mutually
            // exclusive with GY94, so pooled after it is harmless — neither co-occurs).
            term_axes.push((59, w_nu_r));
            if sample_alpha_r {
                term_axes.push((60, w_alpha_r));
            }
        }
        if has_mutsel {
            // fitnessSlide(63) BEFORE kappaSlide(64) — the mutsel term's operator[0]/[1] order (mutually
            // exclusive with GY94/GTR/RASER, so pooling after them is harmless — none co-occur).
            term_axes.push((63, w_fit_m));
            if sample_kappa_m {
                term_axes.push((64, w_kappa_m));
            }
        }
        if has_site_omega {
            // reassignGibbs(65) BEFORE weightGibbs(66) — the codonSiteOmega term's operator[0]/[1] order
            // (subst owner, mutually exclusive with GY94/GTR/RASER/MutSel; pooling after them is harmless).
            term_axes.push((65, w_reassign_so));
            term_axes.push((66, w_weight_so));
        }
        if has_branch_omega {
            // ClassOmegaSlide 0..C-1 — the branchOmega term's operator[0..C-1] order (one slide per ω-class,
            // each with the same weight `w_omega`).  Codes 67+c (subst owner; pooling after the others is harmless).
            for c in 0..c_bo {
                term_axes.push((67 + c as u8, w_bo));
            }
        }
        if has_branch_site {
            // reassignGibbs(71) → weightGibbs(72) → omega0Slide(73) → omega2Slide(74) — the branchSiteOmega
            // term's operator[0..3] order (subst owner; pooled after the others is harmless — none co-occur).
            term_axes.push((71, w_reassign_bs));
            term_axes.push((72, w_weight_bs));
            term_axes.push((73, w_omega0_bs));
            term_axes.push((74, w_omega2_bs));
        }
        if has_mutsel_sites {
            // reassignGibbs(75) → weightGibbs(76) → fitnessSlide(77) — the mutSelSites term's operator[0..2]
            // order (subst owner; pooled after the others is harmless — none co-occur).
            term_axes.push((75, w_reassign_ms));
            term_axes.push((76, w_weight_ms));
            term_axes.push((77, w_fitness_ms));
        }
        if has_cat {
            // reassignGibbs(78) → alphaZSlice(79) → profileSlide(80) [→ (CAT-GTR) rhoSlide(81)] — the
            // catPoissonPrior operator[] order (subst owner).  reassign/alpha arms are ported in slices 3/4;
            // until then they are w=0-gated in the gate (never selected) and their dispatch arm panics loudly.
            term_axes.push((78, w_reassign_cat));
            term_axes.push((79, w_alpha_cat));
            term_axes.push((80, w_profile_cat));
            if cat_is_gtr {
                term_axes.push((81, w_rho_cat));
            }
        }
        if has_part {
            // rateSlide(82) [→ (unlinked-gtr) freqSlide(83) → exchSlide(84)] — the partitionRatePrior operator[] order.
            term_axes.push((82, w_rate_part));
            if part_unlinked {
                term_axes.push((83, w_freq_part));
                term_axes.push((84, w_exch_part));
            }
        }
        if has_cmix {
            // mixWeightGibbs(85) → mixProfileGibbs(86) → mixExchGibbs(87) — the cMixtureBlockGibbsPrior
            // operator[] order (exch default weight 0 ⇒ absent from the pool unless opted in).
            term_axes.push((85, w_weight_cm));
            term_axes.push((86, w_profile_cm));
            term_axes.push((87, w_exch_cm));
        }
        if w_resample > 0.0 {
            // MixDom resampleOrdering(88) — the ψ independence sampler.
            term_axes.push((88, w_resample));
        }
        // MixDom slice-4 train moves, in the mixdomTrainTarget operator[] order (freq, exch, indelKappa,
        // indelRate, nu, kappaMain) — AFTER resampleOrdering.
        if w_mix_freq > 0.0 {
            term_axes.push((89, w_mix_freq));
        }
        if w_mix_exch > 0.0 {
            term_axes.push((90, w_mix_exch));
        }
        if w_mix_ik > 0.0 {
            term_axes.push((91, w_mix_ik));
        }
        if w_mix_ir > 0.0 {
            term_axes.push((92, w_mix_ir));
        }
        if w_mix_nu > 0.0 {
            term_axes.push((93, w_mix_nu));
        }
        if w_mix_km > 0.0 {
            term_axes.push((94, w_mix_km));
        }
        if let Some(m2) = mode2.as_ref() {
            // Mode-2 dated term-ops, priorTerms order [treePrior, clock, timeTreeMovesTerm,
            // timeTreeRateMovesTerm]: the TREE-PRIOR param-op(s) FIRST (priorTerms[0] — Coalescent ⇒
            // NeGibbs(18); dispatched by `push_tree_prior_ops`), then the SHARED dated moves
            // nodeHeightSlide(19)/timesScaling(20)/rootHeightSlide(21), then upDown(22).  Pooled by
            // WEIGHT>0 — a weight-0 op is never selected and the fall-through is measure-zero (rng ∈
            // [0,1)), so this is bit-identical to TS's presence-pooling for the selection SEQUENCE, and
            // lets the config include/omit each op (e.g. a moves-term with no rootHeightSlide sets
            // w_root_height=0).
            push_tree_prior_ops(m2, &mut term_axes);
            if m2.w_node_height > 0.0 {
                term_axes.push((19, m2.w_node_height));
            }
            if m2.w_times_scaling > 0.0 {
                term_axes.push((20, m2.w_times_scaling));
            }
            if m2.w_root_height > 0.0 {
                term_axes.push((21, m2.w_root_height));
            }
            if m2.w_up_down > 0.0 {
                term_axes.push((22, m2.w_up_down));
            }
            // UCLN per-branch rate moves (timeTreeRateMovesTerm ops after upDown): clockRateSlide(23),
            // clockRateSwap(24).
            if m2.w_clock_rate_slide > 0.0 {
                term_axes.push((23, m2.w_clock_rate_slide));
            }
            if m2.w_clock_rate_swap > 0.0 {
                term_axes.push((24, m2.w_clock_rate_swap));
            }
            // tipDateSlide(34) — the tipDatePriorTerm's operator, placed AFTER the timeTreeMovesTerm ops
            // (gate priorTerms order [treePrior, clock, moves, tipDatePrior] ⇒ its op comes last).  Only
            // when uncertain tips are declared AND its weight>0.
            if !m2.tip_date_specs.is_empty() && m2.w_tip_date_slide > 0.0 {
                term_axes.push((34, m2.w_tip_date_slide));
            }
        }
        // `total` = TS `totalWeight` EXACTLY: the builtin left-fold (alignSubtree → … → reattachMtm →
        // timeValidSlideMtm/Slide; the engine's unported builtins — alignBranchFull/alignNodeFull/PGA/
        // tkfdpTopo/sliceBranch/slideNode/slideNodeAlign/BMTR — are 0, and a 0.0-add is an exact no-op, so
        // skipping them is bit-identical to TS summing them) PLUS the term-op pool summed as ONE addend via
        // `.sum()` (fold from 0.0, = TS `wTermOps`).
        let total = *w_align_subtree + *w_align_branch + *w_align_node + *w_prune_graft + w_nnia + w_nni + *w_tree_scale + *w_branch_slide + *w_reattach_mtm + m2_tvsm + m2_tvs + term_axes.iter().map(|&(_, w)| w).sum::<f64>();
        let sel = rng.random() * total;
        let mut acc_w = *w_align_subtree;
        if sel < acc_w {
            let seed = (rng.random() * 4294967296.0).floor() as u32;
            let mut child = MersenneTwister::new(seed);
            return align_subtree_move(history, cur_ll, &mut child, *subtree_expansion_prob, q, pi, prop_q, prop_pi, *lambda, *mu, *r, *bl_prior_rate, indel_h, sub_snap, caps, obs_table, &indel_factor, band_width, local_envelope);
        }
        acc_w += *w_align_branch;
        if sel < acc_w {
            // alignBranch: fork the move rng from the chain rng (1 chain draw), then run the move.
            let seed = (rng.random() * 4294967296.0).floor() as u32;
            let mut child = MersenneTwister::new(seed);
            // MixDom (slice 2b): the ordering-coupled alignBranch (ψ reconcile + telescoped ordered target).
            if let Some(md) = mixdom_term.as_mut() {
                return align_branch_move_mixdom(history, cur_ll, &mut child, md, q, pi, sub_snap.mix, *lambda, *mu, *r, caps, obs_table, band_width);
            }
            return align_branch_move(history, cur_ll, &mut child, q, pi, prop_q, prop_pi, *lambda, *mu, *r, *bl_prior_rate, indel_h, sub_snap, caps, obs_table, &indel_factor, band_width);
        }
        acc_w += *w_align_node;
        if sel < acc_w {
            let seed = (rng.random() * 4294967296.0).floor() as u32;
            let mut child = MersenneTwister::new(seed);
            return align_node_move(history, cur_ll, &mut child, q, pi, prop_q, prop_pi, *lambda, *mu, *r, *bl_prior_rate, indel_h, sub_snap, caps, obs_table, &indel_factor, band_width);
        }
        // pruneGraft (wPG) — selectMove order: after the align moves (wABF/wANF/wPGA are 0 here),
        // before treeScale.  Forks a child rng (1 chain draw), then runs the K=1 non-realigning SPR.
        acc_w += *w_prune_graft;
        if sel < acc_w {
            let seed = (rng.random() * 4294967296.0).floor() as u32;
            let mut child = MersenneTwister::new(seed);
            return prune_graft_move(history, cur_ll, &mut child, q, pi, prop_q, prop_pi, *lambda, *mu, *r, *bl_prior_rate, indel_h, sub_snap, ga, gy94_args, caps, attach_likelihood, obs_table, &indel_factor);
        }
        // NNIA (wNNIA) then NNI (wNNI) — selectMove order: after pruneGraft, before treeScale.  Both fork
        // a child rng (1 chain draw) then run the K=1 inherited-pendant nn-attach move (realign=true/false).
        acc_w += w_nnia;
        if sel < acc_w {
            let seed = (rng.random() * 4294967296.0).floor() as u32;
            let mut child = MersenneTwister::new(seed);
            return nni_move_impl(history, cur_ll, &mut child, q, pi, prop_q, prop_pi, *lambda, *mu, *r, *bl_prior_rate, indel_h, sub_snap, ga, gy94_args, caps, true, realign_only_when_necessary, obs_table, &indel_factor, band_width, minimal_realign_envelope, minimal_env_flank_erode);
        }
        acc_w += w_nni;
        if sel < acc_w {
            let seed = (rng.random() * 4294967296.0).floor() as u32;
            let mut child = MersenneTwister::new(seed);
            // NNI is non-realigning ⇒ realign_only_when_necessary is inert (use_realign=false regardless).
            return nni_move_impl(history, cur_ll, &mut child, q, pi, prop_q, prop_pi, *lambda, *mu, *r, *bl_prior_rate, indel_h, sub_snap, ga, gy94_args, caps, false, realign_only_when_necessary, obs_table, &indel_factor, band_width, minimal_realign_envelope, minimal_env_flank_erode);
        }
        acc_w += *w_tree_scale;
        if sel < acc_w {
            let (changes, hr) = tree_scale(history, rng, *log_scale_bound);
            // MixDom (slice 2b): the ordered forward is the target (ψ unchanged by a bl move).
            if let Some(md) = mixdom_term.as_ref() {
                let (nc, la, acc) = apply_score_accept_mixdom(history, &changes, hr, *cur_ll, rng, md, sub_snap, *lambda, *mu, *r, *bl_prior_rate, caps, obs_table);
                *cur_ll = nc;
                return (0, la, acc);
            }
            let ga = gtr.as_ref().map(|gm| (gm.exch.as_slice(), gm.freq.as_slice(), gm.a_rho, gm.b_rho, gm.a_pi));
            let (nc, la, acc) = apply_score_accept(history, &changes, hr, *cur_ll, rng, q, pi, *lambda, *mu, *r, *bl_prior_rate, indel_h, sub_snap, ga, gy94_args, caps, obs_table, &indel_factor, site_omega.as_ref(), branch_omega.as_ref(), branch_site_omega.as_ref(), mutsel_sites.as_ref(), cat.as_ref(), partition.as_ref(), cmixture.as_ref(), owner_prior);
            *cur_ll = nc;
            return (0, la, acc);
        }
        acc_w += *w_branch_slide;
        if sel < acc_w {
            return match branch_slide(history, rng) {
                Some((bk_ij, nv_ij, bk_jk, nv_jk)) => {
                    let changes = [(bk_ij, nv_ij), (bk_jk, nv_jk)];
                    // MixDom (slice 2b): the ordered forward is the target (ψ unchanged by a bl move).
                    if let Some(md) = mixdom_term.as_ref() {
                        let (nc, la, a) = apply_score_accept_mixdom(history, &changes, 0.0, *cur_ll, rng, md, sub_snap, *lambda, *mu, *r, *bl_prior_rate, caps, obs_table);
                        *cur_ll = nc;
                        return (1, la, a);
                    }
                    let ga = gtr.as_ref().map(|gm| (gm.exch.as_slice(), gm.freq.as_slice(), gm.a_rho, gm.b_rho, gm.a_pi));
                    let (nc, la, a) = apply_score_accept(history, &changes, 0.0, *cur_ll, rng, q, pi, *lambda, *mu, *r, *bl_prior_rate, indel_h, sub_snap, ga, gy94_args, caps, obs_table, &indel_factor, site_omega.as_ref(), branch_omega.as_ref(), branch_site_omega.as_ref(), mutsel_sites.as_ref(), cat.as_ref(), partition.as_ref(), cmixture.as_ref(), owner_prior);
                    *cur_ll = nc;
                    (1, la, a)
                }
                // branch_slide returns None ONLY for a degenerate history with no degree-≥2 node (a 2-taxon
                // Mode-1 tree = a bare edge, both nodes degree-1).  TS's coreMove THROWS here
                // ("BranchSliding returned null (kernel/state invariant violation)", core-moves.ts) and the
                // runner dispatch UNCONDITIONALLY re-throws (aborting runMCMC) — so the engine must ABORT too,
                // not silently reject-and-continue (#89D, faithful-port: match TS's crash on the degenerate
                // input).  No rng was consumed before this (the empty-internal check precedes any draw), so a
                // chain that reaches here is pathological either way.
                None => panic!("BranchSliding returned null (kernel/state invariant violation)"),
            };
        }
        // reattachMtm (wSPM) — the DEFAULT topology mover; selectMove order places it AFTER branchSlide
        // (the intervening sliceBranch/slideNode weights are 0 here).  Forks a child rng (1 chain draw).
        acc_w += *w_reattach_mtm;
        if sel < acc_w {
            let seed = (rng.random() * 4294967296.0).floor() as u32;
            let mut child = MersenneTwister::new(seed);
            return reattach_mtm_move(history, cur_ll, &mut child, q, pi, prop_q, prop_pi, *lambda, *mu, *r, *bl_prior_rate, indel_h, sub_snap, ga, gy94_args, caps, reattach_k, pendant_sigma, attach_likelihood, obs_table, &indel_factor, band_width, minimal_realign_envelope, minimal_env_flank_erode);
        }
        // Dated-topology moves (Mode-2, UCLN): timeValidSlideMtm (wTVSM, MT=54, K=pendant_tries, reach=slide_reach)
        // then timeValidSlide (wTVS, MT=55, K=1, reach=∞) — the DATED branch of reattachMTMProposal.  selectMove
        // (TS core-moves.ts) places them AFTER reattachMtm (wSPM) and the unported wBMTR(0).  Each forks a child
        // rng (1 chain draw), like reattachMtm.  Both share `attach_likelihood` (reattachAttach/-Beta config).
        acc_w += m2_tvsm;
        if sel < acc_w {
            let seed = (rng.random() * 4294967296.0).floor() as u32;
            let mut child = MersenneTwister::new(seed);
            let m2 = mode2.as_mut().unwrap();
            let (k_tries, reach) = (m2.pendant_tries, m2.slide_reach);
            return time_valid_slide_move(history, cur_ll, &mut child, m2, q, pi, prop_q, prop_pi, *lambda, *mu, *r, sub_snap, caps, k_tries, reach, attach_likelihood, obs_table, 54, &indel_factor, param_prior_const, *bl_prior_rate, band_width);
        }
        acc_w += m2_tvs;
        if sel < acc_w {
            let seed = (rng.random() * 4294967296.0).floor() as u32;
            let mut child = MersenneTwister::new(seed);
            let m2 = mode2.as_mut().unwrap();
            return time_valid_slide_move(history, cur_ll, &mut child, m2, q, pi, prop_q, prop_pi, *lambda, *mu, *r, sub_snap, caps, 1, f64::INFINITY, attach_likelihood, obs_table, 55, &indel_factor, param_prior_const, *bl_prior_rate, band_width);
        }
        // `term_axes` (the term-op selection pool) was built ABOVE, before `total` (#89C) — mirror TS
        // `selectMove`'s term-op pass EXACTLY: accumulate + first `sel < acc_w` wins, with a right-edge
        // rounding falling into the LAST pooled term-op (`termOps[termOps.length−1]`).  `acc_w` already holds
        // the builtin prefix sum (the builtin walk above accumulated it), so this continues the same fold.
        // Fall-through default = the last pooled term-op (reached only when term-op mass is nonzero, so
        // `term_axes` is non-empty).
        let mut axis = term_axes.last().map(|&(a, _)| a).unwrap();
        for &(a, w) in &term_axes {
            acc_w += w;
            if sel < acc_w {
                axis = a;
                break;
            }
        }
        // The proposal + accept.  Every term-op family draws its proposal then takes the accept draw
        // (ALWAYS drawn — the runner's term-op MH path, even at −∞).  The accept follows the runner's
        // grouping EXACTLY: `logHR = op + (newLL − curLL) + (newPrior − curPrior)`, where `cur_ll` carries
        // the LIKELIHOOD (logSub+logIndel) and the prior is recomputed per move (engine_prior).  This keeps
        // the sampled prior a clean delta instead of folding it into the likelihood target (the old
        // `engine_full_target` (L+P)−(L+P), which lost ~1e-14 to catastrophic cancellation).
        match axis {
            2 | 3 | 4 => {
                // Indel slide: mix UNCHANGED (logSub uses the current `sub_snap`); adaptive per-axis σ.
                let z = sample_normal(rng);
                let sigma_axis = indel_sigma[(axis - 2) as usize];
                let ([nlam, nmu, nr], op_log_hr) = indel_axis_step(axis, *lambda, *mu, *r, z, sigma_axis);
                // logHR = op + (newLL − curLL) + (newPrior − curPrior).  An indel slide changes logIndel
                // (in newLL) + the indel-rates prior (in newPrior); logSub, sub/gtr/bl priors are unchanged
                // ⇒ cancel.  Recomputing the (cheap) prior on the RESIDENT state matches the runner's carried
                // `currentPrior` bit-for-bit.  gtr rides in the prior when a GTR chain co-samples indel.
                let ga = gtr.as_ref().map(|gm| (gm.exch.as_slice(), gm.freq.as_slice(), gm.a_rho, gm.b_rho, gm.a_pi));
                // new_ll's SUBSTITUTION factor must be the ACTIVE owner's (dispatch via sub_factor_core), NOT a
                // hardcoded Folded{base q}: an indel slide does not touch the sub factor, so for an OVERRIDE owner
                // (cat/cmixture/mutsel_sites/site_omega/branch_omega/branch_site_omega/partition) the logSub stays
                // the owner's per-column mixture (cancels in ΔLL ⇒ ΔLL = logIndel delta, matching TS). Folded{base}
                // scored the BASE generator ⇒ a nats divergence + carried-ll corruption (#86). For RESIDENT owners
                // (gtr/gy94/raser/mutsel) sub_factor_core returns Folded ⇒ byte-identical to before.
                // new_ll's INDEL factor must be the ACTIVE one with the PROPOSED rates, NOT hardcoded Rates:
                // for a MixFrag `--mixfrag --sample-indel` chain the resident factor is `IndelFactor::Override`
                // (the fragment mixture scored over λ/μ), so a κ/rate slide that changes λ/μ must re-score the
                // mixfrag OVERRIDE with (nlam,nmu) — hardcoded `Rates{nlam,nmu,nr}` scores the BASE TKF92 indel
                // (which the mixfrag chain never uses) ⇒ new_ll mixes two indel models vs the carried cur_ll
                // ⇒ a NATS ΔLL divergence + flipped accepts (#90D part 2 — the #86 wrong-factor class, for the
                // INDEL factor in the indel-slide arm, exposed by the --mixfrag --sample-indel gate).  Rebuild
                // the current factor with the proposed rates: Override keeps its mixture ref; Rates takes nr too;
                // ConstantZero is unreachable here (electric-monk refuses --sample-indel ⇒ indel = None).
                let new_indel: IndelFactor = match &indel_factor {
                    IndelFactor::Override { mixture, .. } => IndelFactor::Override { lambda: nlam, mu: nmu, mixture },
                    IndelFactor::ConstantZero => IndelFactor::ConstantZero,
                    IndelFactor::Rates { .. } => IndelFactor::Rates { lambda: nlam, mu: nmu, r: nr },
                };
                let new_ll = engine_likelihood(history, &sub_factor_core(site_omega.as_ref(), branch_omega.as_ref(), branch_site_omega.as_ref(), mutsel_sites.as_ref(), cat.as_ref(), partition.as_ref(), cmixture.as_ref(), q, pi, sub_snap.mix), &new_indel, obs_table);
                // Fold the (constant-across-this-move) Mode-2 terms onto the param subtotal so the delta
                // matches TS's full flat `sumPrior(new) − sumPrior(cur)` (combined `--time-tree --sample-indel`).
                // No-op (returns the engine_prior value) in Mode-1 ⇒ §A0/Mode-1 arms bit-identical.
                let cur_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, ga, gy94_args) + owner_prior, *bl_prior_rate, history, mode2.as_ref());
                let new_prior = full_prior_from_param(engine_prior(history, nlam, nmu, nr, None, indel_h, sub_snap, ga, gy94_args) + owner_prior, *bl_prior_rate, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                // Post-accept length-cap flip (runner's respectsLengthCap on the structurally-unchanged
                // history — matters only if the current history already violates a cap).
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if accepted {
                    *lambda = nlam;
                    *mu = nmu;
                    *r = nr;
                    *cur_ll = new_ll;
                }
                (axis, log_accept, accepted)
            }
            12 => {
                // pInvSlide (port of invariable.ts PInvSlideOperator): logit-space symmetric Gaussian RW
                // `logit(p') = logit(p) + σ·z`; Jacobian logHR `ln[p'(1−p')/(p(1−p))]`.  Only logSub +
                // the Beta prior change (both fold into engine_full_target via the proposed mix).
                let sm = sub_snap.moves.unwrap();
                let cur_p = sub_snap.mix.p_inv;
                let z = sample_normal(rng);
                let u = (cur_p / (1.0 - cur_p)).dln() + sm.p_inv_sigma * z;
                let new_p = 1.0 / (1.0 + (-u).dexp());
                let op_log_hr =
                    new_p.dln() + (1.0 - new_p).dln() - cur_p.dln() - (1.0 - cur_p).dln();
                let new_sub = SubModel {
                    mix: MixtureCfg { p_inv: new_p, ..sub_snap.mix },
                    moves: sub_snap.moves,
                };
                // logHR = op + (newLL − curLL) + (newPrior − curPrior): a +I slide changes logSub (via the
                // proposed mix, in newLL) + the Beta prior (in newPrior); gtr/indel/bl cancel.
                let ga = gtr.as_ref().map(|gm| (gm.exch.as_slice(), gm.freq.as_slice(), gm.a_rho, gm.b_rho, gm.a_pi));
                let new_ll = engine_likelihood(history, &SubFactor::Folded { q, pi, mix: new_sub.mix }, &IndelFactor::Rates { lambda: *lambda, mu: *mu, r: *r }, obs_table);
                let cur_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, ga, gy94_args) + owner_prior, *bl_prior_rate, history, mode2.as_ref());
                let new_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, new_sub, ga, gy94_args) + owner_prior, *bl_prior_rate, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if accepted {
                    sub.mix.p_inv = new_p;
                    *cur_ll = new_ll;
                }
                (12, log_accept, accepted)
            }
            13 => {
                // alphaSlide (port of gamma.ts GammaAlphaSlideOperator): log-scale symmetric Gaussian RW
                // `log α' = log α + σ·z`; Jacobian logHR `ln(α'/α)`.  Only logSub + the Exp(α) prior change.
                let sm = sub_snap.moves.unwrap();
                let cur_alpha = sub_snap.mix.gamma_alpha;
                let z = sample_normal(rng);
                let new_alpha = cur_alpha * (sm.alpha_sigma * z).dexp();
                let op_log_hr = (new_alpha / cur_alpha).dln();
                let new_sub = SubModel {
                    mix: MixtureCfg { gamma_alpha: new_alpha, ..sub_snap.mix },
                    moves: sub_snap.moves,
                };
                // logHR = op + (newLL − curLL) + (newPrior − curPrior): a +Γ slide changes logSub (via the
                // proposed mix) + the Exp(α) prior; gtr/indel/bl cancel.
                let ga = gtr.as_ref().map(|gm| (gm.exch.as_slice(), gm.freq.as_slice(), gm.a_rho, gm.b_rho, gm.a_pi));
                let new_ll = engine_likelihood(history, &SubFactor::Folded { q, pi, mix: new_sub.mix }, &IndelFactor::Rates { lambda: *lambda, mu: *mu, r: *r }, obs_table);
                let cur_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, ga, gy94_args) + owner_prior, *bl_prior_rate, history, mode2.as_ref());
                let new_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, new_sub, ga, gy94_args) + owner_prior, *bl_prior_rate, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if accepted {
                    sub.mix.gamma_alpha = new_alpha;
                    *cur_ll = new_ll;
                }
                (13, log_accept, accepted)
            }
            14 => {
                // exchBlockGibbs (port of gtr-blockgibbs.ts ExchBlockOperator): resample a K-block of
                // exchangeabilities from their Gamma conditionals `[a_ρ+N_ij+N_ji, b_ρ+T_i π_j+T_j π_i]`,
                // Hastings = the reverse-E-step firewall `logQ_rev(cur; stats')−logQ_fwd(new; stats)`.
                let gm = gtr.as_mut().unwrap();
                let a = pi.len();
                let (a_rho, b_rho) = (gm.a_rho, gm.b_rho);
                let pairs = crate::block_gibbs::exch_pairs(a);
                let st = hr_estep_gated(history, q, pi, &sub_snap.mix);
                let blk = crate::block_gibbs::pick_block(pairs.len(), gm.exch_k, rng);
                // exch cond given E-step stats + frequencies π (freq unchanged by an exch move ⇒ π'=π).
                let cond = |e: usize, ti: &[f64], nij: &[f64], pv: &[f64]| -> (f64, f64) {
                    let (i, j) = pairs[e];
                    (a_rho + nij[i * a + j] + nij[j * a + i], b_rho + ti[i] * pv[j] + ti[j] * pv[i])
                };
                let mut exch_new = gm.exch.clone();
                crate::block_gibbs::sample_gamma_block_into(&mut exch_new, &blk, |e| cond(e, &st.ti, &st.nij, pi), rng);
                let q_prime = crate::block_gibbs::build_gtr_q(&exch_new, &gm.freq, gm.normalize);
                let st_new = hr_estep_gated(history, &q_prime, pi, &sub_snap.mix);
                let log_q_fwd = crate::block_gibbs::gamma_block_log_q(&blk, &exch_new, |e| cond(e, &st.ti, &st.nij, pi));
                let log_q_rev = crate::block_gibbs::gamma_block_log_q(&blk, &gm.exch, |e| cond(e, &st_new.ti, &st_new.nij, pi));
                let raw_hr = log_q_rev - log_q_fwd;
                let op_log_hr = if raw_hr.is_finite() { raw_hr } else { f64::NEG_INFINITY };
                // logHR = op + (newLL − curLL) + (newPrior − curPrior).  newLL uses Q' (new exch); the GTR
                // Gamma+Dirichlet prior now rides in engine_prior (freq unchanged ⇒ its Dirichlet part
                // cancels, the exch Gamma part is the delta) — the same value the old separate prior_delta
                // gave, now grouped exactly like the runner's sumPrior differencing (+I/+Γ sub-prior, if the
                // GTR chain co-samples a mixture, cancels too — but is summed into both to match TS rounding).
                let new_ll = engine_likelihood(history, &SubFactor::Folded { q: &q_prime, pi, mix: sub_snap.mix }, &IndelFactor::Rates { lambda: *lambda, mu: *mu, r: *r }, obs_table);
                let cur_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, Some((&gm.exch, &gm.freq, a_rho, b_rho, gm.a_pi)), None), *bl_prior_rate, history, mode2.as_ref());
                let new_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, Some((&exch_new, &gm.freq, a_rho, b_rho, gm.a_pi)), None), *bl_prior_rate, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if accepted {
                    gm.exch = exch_new;
                    *q = q_prime; // resident generator := Q' (freq/π unchanged)
                    *cur_ll = new_ll;
                }
                (14, log_accept, accepted)
            }
            15 => {
                // freqBlockGibbs (port of gtr-blockgibbs.ts FreqBlockOperator): resample a K-block of
                // frequencies on their SUB-SIMPLEX from the uniformization-Dirichlet conditional
                // `Dirichlet(S·α̂_B)`; Hastings = the reverse-E-step firewall (α̂ from the proposed stats).
                let gm = gtr.as_mut().unwrap();
                let a = pi.len();
                let a_pi = gm.a_pi;
                let s_conc = gm.freq_s;
                let st = hr_estep_gated(history, q, pi, &sub_snap.mix);
                let blk = crate::block_gibbs::pick_block(a, gm.freq_k, rng);
                let alpha_fwd =
                    crate::block_gibbs::uniformization_alpha(a, a_pi, &st.ti, &st.root_occ, &st.nij, q, pi);
                let (pi_new, q_cur_prop, q_new_prop) =
                    crate::block_gibbs::propose_freq_sub_simplex(pi, &blk, s_conc, &alpha_fwd, rng);
                let q_prime = crate::block_gibbs::build_gtr_q(&gm.exch, &pi_new, gm.normalize);
                let st_new = hr_estep_gated(history, &q_prime, &pi_new, &sub_snap.mix);
                let alpha_rev = crate::block_gibbs::uniformization_alpha(
                    a, a_pi, &st_new.ti, &st_new.root_occ, &st_new.nij, &q_prime, &pi_new,
                );
                let raw_hr = crate::block_gibbs::freq_sub_simplex_log_q(&q_cur_prop, &blk, s_conc, &alpha_rev)
                    - crate::block_gibbs::freq_sub_simplex_log_q(&q_new_prop, &blk, s_conc, &alpha_fwd);
                let op_log_hr = if raw_hr.is_finite() { raw_hr } else { f64::NEG_INFINITY };
                // logHR = op + (newLL − curLL) + (newPrior − curPrior).  newLL uses Q'/π' (new freq); the GTR
                // Gamma+Dirichlet prior rides in engine_prior (exch unchanged ⇒ its Gamma part cancels, the
                // freq Dirichlet part is the delta) — grouped exactly like the runner's sumPrior differencing.
                let new_ll = engine_likelihood(history, &SubFactor::Folded { q: &q_prime, pi: &pi_new, mix: sub_snap.mix }, &IndelFactor::Rates { lambda: *lambda, mu: *mu, r: *r }, obs_table);
                let cur_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, Some((gm.exch.as_slice(), pi.as_slice(), gm.a_rho, gm.b_rho, a_pi)), None), *bl_prior_rate, history, mode2.as_ref());
                let new_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, Some((gm.exch.as_slice(), pi_new.as_slice(), gm.a_rho, gm.b_rho, a_pi)), None), *bl_prior_rate, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if accepted {
                    gm.freq = pi_new.clone();
                    *q = q_prime; // resident generator := Q'
                    *pi = pi_new; // resident eqm := freq'
                    *cur_ll = new_ll;
                }
                (15, log_accept, accepted)
            }
            16 => {
                // omegaSlide (port of goldman-yang ScalarLogSlideOperator on codon.omega): multiplicative
                // log-space RW `ω' = ω·exp(σ·z)`; op logHR = `ln(ω') − ln(ω)` (TS: `log(xNew) − log(x)`, NOT
                // `log(xNew/x)` — the two differ in the last ULP).  σ is FIXED (the adapt is burn-in-only ⇒
                // never fires for the engine's burnIn=0).  Rebuilds the resident codon Q on accept (π fixed).
                let gy = gy94.as_mut().unwrap();
                let cur_omega = gy.omega;
                // TS ScalarLogSlideOperator stores `logSigma = ln(initialSigma)` at construction and
                // computes `sigma = exp(logSigma)` on EVERY propose — a ln→exp round-trip that shifts
                // initialSigma (e.g. 0.3) by up to 1 ULP.  Replicate it (σ is FIXED for GY94: the adapt
                // is burn-in-only ⇒ never fires for the engine's burnIn=0) so ω' is bit-identical — else
                // a 1-ULP σ ⇒ 1-ULP ω' ⇒ a ~1e-13 logSub drift that COMPOUNDS through the carried cur_ll.
                let sigma = gy.sigma.dln().dexp();
                let z = sample_normal(rng);
                let new_omega = cur_omega * (sigma * z).dexp();
                let op_log_hr = new_omega.dln() - cur_omega.dln();
                // Proposed codon Q from the new ω (κ + freqs unchanged); the returned π == the resident pi
                // (both = normalized codon_freqs) ⇒ reuse `pi`.  ω>0 always (product of positives) ⇒ Ok.
                let (q_prime, _pi_prime) =
                    crate::codon::build_gy94_rate_matrix(new_omega, gy.kappa, &gy.codon_freqs, gy.normalize)
                        .expect("gy94 omegaSlide codon matrix build");
                // logHR = op + (newLL − curLL) + (newPrior − curPrior): only logSub (via Q', in newLL) + the
                // ω Gamma prior (in newPrior) change; gtr is None (mutually exclusive), indel/+I/+Γ/bl cancel.
                let gy_cur: Gy94PriorArgs = Some((cur_omega, gy.kappa, gy.omega_shape, gy.omega_rate, gy.kappa_shape, gy.kappa_rate, gy.sample_kappa));
                let gy_new: Gy94PriorArgs = Some((new_omega, gy.kappa, gy.omega_shape, gy.omega_rate, gy.kappa_shape, gy.kappa_rate, gy.sample_kappa));
                let new_ll = engine_likelihood(history, &SubFactor::Folded { q: &q_prime, pi, mix: sub_snap.mix }, &IndelFactor::Rates { lambda: *lambda, mu: *mu, r: *r }, obs_table);
                let cur_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, gy_cur), *bl_prior_rate, history, mode2.as_ref());
                let new_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, gy_new), *bl_prior_rate, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if accepted {
                    gy.omega = new_omega;
                    *q = q_prime; // resident codon generator := Q' (π unchanged)
                    *cur_ll = new_ll;
                }
                (16, log_accept, accepted)
            }
            17 => {
                // kappaSlide (goldman-yang ScalarLogSlideOperator on codon.kappa): same multiplicative
                // log-space RW on κ; op logHR = `ln(κ') − ln(κ)`.  Only pooled when sample_kappa.
                let gy = gy94.as_mut().unwrap();
                let cur_kappa = gy.kappa;
                // Same ln→exp σ round-trip as omegaSlide (see the comment there) — bit-identical to TS.
                let sigma = gy.sigma.dln().dexp();
                let z = sample_normal(rng);
                let new_kappa = cur_kappa * (sigma * z).dexp();
                let op_log_hr = new_kappa.dln() - cur_kappa.dln();
                let (q_prime, _pi_prime) =
                    crate::codon::build_gy94_rate_matrix(gy.omega, new_kappa, &gy.codon_freqs, gy.normalize)
                        .expect("gy94 kappaSlide codon matrix build");
                let gy_cur: Gy94PriorArgs = Some((gy.omega, cur_kappa, gy.omega_shape, gy.omega_rate, gy.kappa_shape, gy.kappa_rate, gy.sample_kappa));
                let gy_new: Gy94PriorArgs = Some((gy.omega, new_kappa, gy.omega_shape, gy.omega_rate, gy.kappa_shape, gy.kappa_rate, gy.sample_kappa));
                let new_ll = engine_likelihood(history, &SubFactor::Folded { q: &q_prime, pi, mix: sub_snap.mix }, &IndelFactor::Rates { lambda: *lambda, mu: *mu, r: *r }, obs_table);
                let cur_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, gy_cur), *bl_prior_rate, history, mode2.as_ref());
                let new_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, gy_new), *bl_prior_rate, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if accepted {
                    gy.kappa = new_kappa;
                    *q = q_prime;
                    *cur_ll = new_ll;
                }
                (17, log_accept, accepted)
            }
            59 => {
                // nuSlide (raser LogSlideOperator on raser.nu): multiplicative log-space RW ν'=ν·exp(σ·z);
                // op logHR = ln(ν')−ln(ν) (TS: log(xNew)−log(x), NOT log(xNew/x)).  σ FIXED (the raser
                // LogSlideOperator.adapt guards `if(!isBurnIn) return` ⇒ never fires at burnIn=0), with the
                // SAME ln→exp round-trip as GY94 (else a 1-ULP σ ⇒ 1-ULP ν' ⇒ ~1e-13 logSub drift).  Rebuilds
                // the m·A COMPOUND Q on accept; the compound stationary π(k,x)=w_k·base_pi is ν-INDEPENDENT ⇒
                // reuse the resident `pi`.  Only logSub (compound at ν') + the ν Gamma prior change.
                let rs = raser.as_mut().unwrap();
                let cur_nu = rs.nu;
                let sigma = rs.sigma.dln().dexp();
                let z = sample_normal(rng);
                let new_nu = cur_nu * (sigma * z).dexp();
                let op_log_hr = new_nu.dln() - cur_nu.dln();
                let rates = crate::gamma::yang_gamma_rates(rs.m, rs.alpha);
                let sw = vec![1.0 / rs.m as f64; rs.m];
                let (q_prime, _pi_prime) = crate::raser::build_raser_compound_q(&rs.base_q, &rs.base_pi, &rates, new_nu, &sw);
                let new_ll = engine_likelihood(history, &SubFactor::Folded { q: &q_prime, pi, mix: sub_snap.mix }, &indel_factor, obs_table);
                // FULL sumPrior (engine_prior[bl/indel] + own ν/α Gamma) so a co-registered const term (bl-prior)
                // cancels bit-exactly with the runner's `sumPrior(proposed)−currentPrior` (Finding 1); engine_prior
                // is ν-independent ⇒ identical cur/new ⇒ byte-identical when bl/indel are off (adds 0.0).
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior = full_prior_from_param(e_prior + raser_scalar_prior(cur_nu, rs.alpha, rs.nu_shape, rs.nu_rate, rs.alpha_shape, rs.alpha_rate, rs.sample_alpha), *bl_prior_rate, history, mode2.as_ref());
                let new_prior = full_prior_from_param(e_prior + raser_scalar_prior(new_nu, rs.alpha, rs.nu_shape, rs.nu_rate, rs.alpha_shape, rs.alpha_rate, rs.sample_alpha), *bl_prior_rate, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if accepted {
                    rs.nu = new_nu;
                    *q = q_prime;
                    *cur_ll = new_ll;
                }
                (59, log_accept, accepted)
            }
            60 => {
                // alphaSlide (raser LogSlideOperator on raser.gammaAlpha, only when sample_alpha): same
                // multiplicative log-space RW on α; op logHR = ln(α')−ln(α).  Rebuilds the compound (the
                // yang Γ rates change with α); the compound stationary is α-INDEPENDENT ⇒ reuse `pi`.
                let rs = raser.as_mut().unwrap();
                let cur_alpha = rs.alpha;
                let sigma = rs.sigma.dln().dexp();
                let z = sample_normal(rng);
                let new_alpha = cur_alpha * (sigma * z).dexp();
                let op_log_hr = new_alpha.dln() - cur_alpha.dln();
                let rates = crate::gamma::yang_gamma_rates(rs.m, new_alpha);
                let sw = vec![1.0 / rs.m as f64; rs.m];
                let (q_prime, _pi_prime) = crate::raser::build_raser_compound_q(&rs.base_q, &rs.base_pi, &rates, rs.nu, &sw);
                let new_ll = engine_likelihood(history, &SubFactor::Folded { q: &q_prime, pi, mix: sub_snap.mix }, &indel_factor, obs_table);
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior = full_prior_from_param(e_prior + raser_scalar_prior(rs.nu, cur_alpha, rs.nu_shape, rs.nu_rate, rs.alpha_shape, rs.alpha_rate, rs.sample_alpha), *bl_prior_rate, history, mode2.as_ref());
                let new_prior = full_prior_from_param(e_prior + raser_scalar_prior(rs.nu, new_alpha, rs.nu_shape, rs.nu_rate, rs.alpha_shape, rs.alpha_rate, rs.sample_alpha), *bl_prior_rate, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if accepted {
                    rs.alpha = new_alpha;
                    *q = q_prime;
                    *cur_ll = new_ll;
                }
                (60, log_accept, accepted)
            }
            63 => {
                // fitnessSlide (mutsel MutSelFitnessSlideOperator): pick a uniformly random FREE index
                // (ONE rng draw: `free[min(len-1, floor(rng·len))]`), then an ADDITIVE Gaussian step
                // `F_k += σ·z` (op logHR=0, symmetric).  The rng ORDER is index-pick THEN Box-Muller
                // (u1 then u2 inside sample_normal) — EXACTLY TS.  σ FIXED (adapt burn-in-only ⇒ never at
                // burnIn=0), ln→exp round-trip.  π ∝ (∏φ)·e^{F} DEPENDS on F ⇒ rebuild BOTH q AND pi.
                let ms = mutsel.as_mut().unwrap();
                let len = ms.free_indices.len();
                let idx_draw = rng.random();
                let sel = ((idx_draw * len as f64).floor() as usize).min(len - 1);
                let k = ms.free_indices[sel];
                let z = sample_normal(rng);
                let sigma = ms.sigma_fitness.dln().dexp();
                let mut new_fitness = ms.fitness.clone();
                new_fitness[k] = ms.fitness[k] + sigma * z;
                let (q_prime, pi_prime) = ms.build_q(&new_fitness, ms.kappa);
                let new_ll = engine_likelihood(history, &SubFactor::Folded { q: &q_prime, pi: &pi_prime, mix: sub_snap.mix }, &indel_factor, obs_table);
                // FULL sumPrior (engine_prior[bl/indel] + own fitness prior) — Finding 1; fitness-independent
                // engine_prior cancels ⇒ byte-identical when bl/indel off.
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior = full_prior_from_param(e_prior + mutsel_scalar_prior(&ms.fitness, &ms.free_indices, ms.fitness_prior_sd, ms.kappa, ms.kappa_shape, ms.kappa_rate, ms.sample_kappa), *bl_prior_rate, history, mode2.as_ref());
                let new_prior = full_prior_from_param(e_prior + mutsel_scalar_prior(&new_fitness, &ms.free_indices, ms.fitness_prior_sd, ms.kappa, ms.kappa_shape, ms.kappa_rate, ms.sample_kappa), *bl_prior_rate, history, mode2.as_ref());
                let log_accept = (new_ll - *cur_ll) + (new_prior - cur_prior); // op logHR 0 (additive symmetric)
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if accepted {
                    ms.fitness = new_fitness;
                    *q = q_prime;
                    *pi = pi_prime; // π changes with the fitness (UNLIKE GY94)
                    *cur_ll = new_ll;
                }
                (63, log_accept, accepted)
            }
            64 => {
                // kappaSlide (mutsel MutSelKappaSlideOperator): multiplicative log-space RW κ'=κ·exp(σ·z);
                // op logHR = ln(κ')−ln(κ).  π ∝ (∏φ)·e^{F} is κ-INDEPENDENT ⇒ reuse the resident `pi`
                // (build recomputes the SAME π); rebuild only `q`.  σ FIXED, ln→exp round-trip.
                let ms = mutsel.as_mut().unwrap();
                let cur_kappa = ms.kappa;
                let sigma = ms.sigma_kappa.dln().dexp();
                let z = sample_normal(rng);
                let new_kappa = cur_kappa * (sigma * z).dexp();
                let op_log_hr = new_kappa.dln() - cur_kappa.dln();
                let (q_prime, _pi_prime) = ms.build_q(&ms.fitness, new_kappa);
                let new_ll = engine_likelihood(history, &SubFactor::Folded { q: &q_prime, pi, mix: sub_snap.mix }, &indel_factor, obs_table);
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior = full_prior_from_param(e_prior + mutsel_scalar_prior(&ms.fitness, &ms.free_indices, ms.fitness_prior_sd, cur_kappa, ms.kappa_shape, ms.kappa_rate, ms.sample_kappa), *bl_prior_rate, history, mode2.as_ref());
                let new_prior = full_prior_from_param(e_prior + mutsel_scalar_prior(&ms.fitness, &ms.free_indices, ms.fitness_prior_sd, new_kappa, ms.kappa_shape, ms.kappa_rate, ms.sample_kappa), *bl_prior_rate, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if accepted {
                    ms.kappa = new_kappa;
                    *q = q_prime;
                    *cur_ll = new_ll;
                }
                (64, log_accept, accepted)
            }
            65 => {
                // reassignGibbs (codonSiteOmega SiteOmegaReassignGibbsOperator): per-column exact
                // full-conditional draw `p(z_c=g) ∝ w_g·f_c(g)` over the fixed ω-grid.  kind:'gibbs' ⇒
                // deterministic accept, but the runner reports `logHR = (newLL−curLL)+(newPrior−curPrior)`
                // (mcmc-runner.ts:4503 sets `p.logHR = logAccept` before kernelAccept).  new_ll = the full
                // override sub (fresh Σ over the new z, matching the runner's newLogLikelihood sum order) +
                // indel; the site-ω prior Δ is `Σ Δn_g·ln w_g` (w unchanged).  No accept draw.
                let rs = site_omega.as_mut().unwrap();
                // FULL sumPrior (engine_prior[bl/indel] + own site-ω prior) — Finding 1; engine_prior is
                // z-INDEPENDENT (bl unchanged by the sweep) ⇒ cancels ⇒ byte-identical when bl/indel off.
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior_so = full_prior_from_param(e_prior + site_omega_log_prior(rs, history), *bl_prior_rate, history, mode2.as_ref());
                site_omega_reassign_sweep(history, rs, rng, obs_table); // mutates rs.z_map (two-phase rng order)
                let new_ll = engine_likelihood(history, &SubFactor::SiteOmega(rs), &indel_factor, obs_table);
                let new_prior_so = full_prior_from_param(e_prior + site_omega_log_prior(rs, history), *bl_prior_rate, history, mode2.as_ref());
                let log_hr = (new_ll - *cur_ll) + (new_prior_so - cur_prior_so);
                *cur_ll = new_ll;
                (65, log_hr, true)
            }
            66 => {
                // weightGibbs (codonSiteOmega SiteOmegaWeightGibbsOperator): conjugate Dirichlet draw
                // `w | z ~ Dir(δ + n)` (n = omega_block_sizes, full-G).  kind:'gibbs' ⇒ deterministic accept;
                // the sub override is w-INDEPENDENT ⇒ ΔLL=0 exactly, so the reported logHR = Δ(site-ω prior).
                // Reuse the GTR-validated `block_gibbs::sample_dirichlet` (== TS `sampleDirichlet` bit-for-bit).
                let rs = site_omega.as_mut().unwrap();
                // FULL sumPrior (engine_prior[bl/indel] + own site-ω prior) — Finding 1; w-independent engine_prior
                // cancels ⇒ byte-identical when bl/indel off.
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior_so = full_prior_from_param(e_prior + site_omega_log_prior(rs, history), *bl_prior_rate, history, mode2.as_ref());
                let n = omega_block_sizes(rs, history);
                let post: Vec<f64> = n.iter().map(|&ng| rs.delta + ng as f64).collect();
                rs.weights = crate::block_gibbs::sample_dirichlet(&post, rng);
                let new_prior_so = full_prior_from_param(e_prior + site_omega_log_prior(rs, history), *bl_prior_rate, history, mode2.as_ref());
                (66, new_prior_so - cur_prior_so, true) // ΔLL=0 (w doesn't enter the sub override); cur_ll unchanged
            }
            bo_code if bo_code >= 67 && has_branch_omega => {
                // branch-ω ClassOmegaSlide (code 67+c): multiplicative log-space RW MH on ω-class `c`:
                // ω' = ω·exp(exp(logSigma)·N(0,1)), op logHR = ln(ω')−ln(ω) (port of ClassOmegaSlideOperator).
                // σ FIXED at burnIn=0 (its adapt guards `if !isBurnIn return` ⇒ NO iter-99 finalise, UNLIKE
                // GY94/indel); ln→exp round-trip on σ matches TS `Util.exp(logSigma)`.  Rebuild the masked peel
                // for new_ll (the changed ω_c reshapes only its class's branches; other ω's cancel in Δprior).
                let c = (bo_code - 67) as usize;
                let rs = branch_omega.as_mut().unwrap();
                let cur_omega = rs.grid_omegas[c];
                let sigma = rs.sigma[c].dln().dexp();
                let z = sample_normal(rng);
                let new_omega = cur_omega * (sigma * z).dexp();
                let op_log_hr = new_omega.dln() - cur_omega.dln();
                // FULL sumPrior differences: engine_prior (bl/indel/+I+Γ — ω-INDEPENDENT ⇒ identical at cur/new)
                // PLUS the full-Σ_c branch-ω Gamma.  This mirrors the runner's `sumPrior(proposed) − currentPrior`
                // (a difference over ALL terms) EXACTLY: the other classes' Gamma cancels within branch_omega_log_prior,
                // and the bl/indel terms cancel because engine_prior(cur)==engine_prior(new) (byte-identical to the old
                // `branch_omega_log_prior`-only form when bl-prior/indel are off, since engine_prior==0 ⇒ (0+a)−(0+b)=a−b;
                // correct when they are on — the shared prior no longer FP-fails to cancel).  branch-ω owns sub ⇒ gtr/gy94 None.
                let cur_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None) + branch_omega_log_prior(rs), *bl_prior_rate, history, mode2.as_ref());
                rs.grid_omegas[c] = new_omega;
                let new_ll = engine_likelihood(history, &SubFactor::BranchOmega(rs), &indel_factor, obs_table);
                let new_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None) + branch_omega_log_prior(rs), *bl_prior_rate, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else {
                    rs.grid_omegas[c] = cur_omega; // revert
                }
                (bo_code, log_accept, accepted)
            }
            71 => {
                // branch-site-ω reassignGibbs: per-column 4-class draw `p(z_c=k) ∝ p_k·f_c(k)` (kind:'gibbs',
                // deterministic accept; the runner reports Δll+Δprior).  Full sumPrior (e_prior[bl/indel] +
                // branch-site prior) — e_prior is z-independent ⇒ cancels; new_ll = full override (new z) + indel.
                let rs = branch_site_omega.as_mut().unwrap();
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior_bs = full_prior_from_param(e_prior + branch_site_omega_log_prior(rs, history), *bl_prior_rate, history, mode2.as_ref());
                branch_site_reassign_sweep(history, rs, rng, obs_table); // mutates rs.z_map (two-phase rng)
                let new_ll = engine_likelihood(history, &SubFactor::BranchSiteOmega(rs), &indel_factor, obs_table);
                let new_prior_bs = full_prior_from_param(e_prior + branch_site_omega_log_prior(rs, history), *bl_prior_rate, history, mode2.as_ref());
                let log_hr = (new_ll - *cur_ll) + (new_prior_bs - cur_prior_bs);
                *cur_ll = new_ll;
                (71, log_hr, true)
            }
            72 => {
                // branch-site-ω weightGibbs: conjugate Dirichlet `p | z ~ Dir(δ + n)` (kind:'gibbs').  ΔLL=0
                // (w doesn't enter the override) ⇒ report Δ(sumPrior) = e_prior cancels + Δ(branch-site prior).
                let rs = branch_site_omega.as_mut().unwrap();
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior_bs = full_prior_from_param(e_prior + branch_site_omega_log_prior(rs, history), *bl_prior_rate, history, mode2.as_ref());
                let n = branch_site_block_sizes(rs, history);
                let post: Vec<f64> = (0..4).map(|k| rs.delta + n[k] as f64).collect();
                rs.weights = crate::block_gibbs::sample_dirichlet(&post, rng);
                let new_prior_bs = full_prior_from_param(e_prior + branch_site_omega_log_prior(rs, history), *bl_prior_rate, history, mode2.as_ref());
                (72, new_prior_bs - cur_prior_bs, true) // ΔLL=0; cur_ll unchanged
            }
            73 | 74 => {
                // branch-site-ω omega0Slide(73) / omega2Slide(74): multiplicative log-space RW MH (port of
                // OmegaSlideOperator).  σ FIXED at burnIn=0 (adapt guards isBurnIn ⇒ no iter-99 finalise).  ω2<1
                // ⇒ the prior's ω2≥1 reject makes new_prior −∞ ⇒ auto-reject (Hastings symmetry intact — the
                // constraint lives in the prior, not the kernel).  Full sumPrior differences.
                let rs = branch_site_omega.as_mut().unwrap();
                let is_omega2 = axis == 74;
                let (cur, sigma) = if is_omega2 { (rs.omega2, rs.sigma2.dln().dexp()) } else { (rs.omega0, rs.sigma0.dln().dexp()) };
                let z = sample_normal(rng);
                let new = cur * (sigma * z).dexp();
                let op_log_hr = new.dln() - cur.dln();
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior_bs = full_prior_from_param(e_prior + branch_site_omega_log_prior(rs, history), *bl_prior_rate, history, mode2.as_ref());
                if is_omega2 { rs.omega2 = new; } else { rs.omega0 = new; }
                let new_ll = engine_likelihood(history, &SubFactor::BranchSiteOmega(rs), &indel_factor, obs_table);
                let new_prior_bs = full_prior_from_param(e_prior + branch_site_omega_log_prior(rs, history), *bl_prior_rate, history, mode2.as_ref()); // −∞ if new ω2<1
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior_bs - cur_prior_bs);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else if is_omega2 {
                    rs.omega2 = cur;
                } else {
                    rs.omega0 = cur;
                }
                (axis, log_accept, accepted)
            }
            75 => {
                // MutSel-sites reassignGibbs: per-column exact full-conditional draw `p(z_c=k) ∝ w_k·f_c(k)`
                // over the K SAMPLED fitness profiles (kind:'gibbs', deterministic accept; the runner reports
                // Δll+Δprior).  Full sumPrior (e_prior[bl/indel] + mutsel-sites prior) — e_prior is z-INDEPENDENT
                // ⇒ cancels; new_ll = full override (new z) + indel.  new_ll matches the runner's newLL sum order.
                let rs = mutsel_sites.as_mut().unwrap();
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior_ms = full_prior_from_param(e_prior + mutsel_sites_log_prior(rs, history), *bl_prior_rate, history, mode2.as_ref());
                mutsel_sites_reassign_sweep(history, rs, rng, obs_table); // mutates rs.z_map (one draw/column, build_msa order)
                let new_ll = engine_likelihood(history, &SubFactor::MutSelSites(rs), &indel_factor, obs_table);
                let new_prior_ms = full_prior_from_param(e_prior + mutsel_sites_log_prior(rs, history), *bl_prior_rate, history, mode2.as_ref());
                let log_hr = (new_ll - *cur_ll) + (new_prior_ms - cur_prior_ms);
                *cur_ll = new_ll;
                (75, log_hr, true)
            }
            76 => {
                // MutSel-sites weightGibbs: conjugate Dirichlet `w | z ~ Dir(δ + n)` (kind:'gibbs').  ΔLL=0
                // (w doesn't enter the override) ⇒ report Δ(sumPrior) = e_prior cancels + Δ(mutsel-sites prior).
                let rs = mutsel_sites.as_mut().unwrap();
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior_ms = full_prior_from_param(e_prior + mutsel_sites_log_prior(rs, history), *bl_prior_rate, history, mode2.as_ref());
                let n = mutsel_sites_block_sizes(rs, history);
                let post: Vec<f64> = (0..rs.k()).map(|k| rs.delta + n[k] as f64).collect();
                rs.weights = crate::block_gibbs::sample_dirichlet(&post, rng);
                let new_prior_ms = full_prior_from_param(e_prior + mutsel_sites_log_prior(rs, history), *bl_prior_rate, history, mode2.as_ref());
                (76, new_prior_ms - cur_prior_ms, true) // ΔLL=0; cur_ll unchanged
            }
            77 => {
                // MutSel-sites fitnessSlide (MutSelSitesFitnessSlideOperator): pick a random CLASS (1 rng), then
                // a random FREE AA (1 rng), then an ADDITIVE Gaussian step `F_k[a] += σ·z` (op logHR=0, symmetric;
                // 2 rng in sample_normal, u1 THEN u2 — EXACTLY TS's kk→a→Box-Muller order).  σ FIXED at burnIn=0
                // (adapt is burn-in-only ⇒ never fires at burnIn=0; NO iter-99 finalise), ln→exp round-trip.  A
                // profile change rebuilds that class's per-column f_c(k) ⇒ new_ll = the full override; revert on reject.
                let rs = mutsel_sites.as_mut().unwrap();
                let k_count = rs.k();
                let kk = ((rng.random() * k_count as f64).floor() as usize).min(k_count - 1);
                let len = rs.free_indices.len();
                let sel = ((rng.random() * len as f64).floor() as usize).min(len - 1);
                let a = rs.free_indices[sel];
                let z = sample_normal(rng);
                let sigma = rs.sigma_fitness.dln().dexp();
                let cur_val = rs.profiles[kk][a];
                // FULL sumPrior (engine_prior[bl/indel] + own mutsel-sites prior) — Finding 1; profile-independent
                // engine_prior cancels ⇒ byte-identical when bl/indel off.
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior_ms = full_prior_from_param(e_prior + mutsel_sites_log_prior(rs, history), *bl_prior_rate, history, mode2.as_ref());
                rs.profiles[kk][a] = cur_val + sigma * z;
                let new_ll = engine_likelihood(history, &SubFactor::MutSelSites(rs), &indel_factor, obs_table);
                let new_prior_ms = full_prior_from_param(e_prior + mutsel_sites_log_prior(rs, history), *bl_prior_rate, history, mode2.as_ref());
                let log_accept = (new_ll - *cur_ll) + (new_prior_ms - cur_prior_ms); // op logHR 0 (additive symmetric)
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else {
                    rs.profiles[kk][a] = cur_val; // revert
                }
                (77, log_accept, accepted)
            }
            78 => {
                // CAT reassignGibbs (CatReassignGibbsOperator, Neal Algorithm 8): the growable-K DP site
                // reassignment sweep.  kind:'gibbs' ⇒ deterministic accept; the runner reports Δll+Δprior.  The
                // sweep mutates z + profiles + K; new_ll = the full CAT override under the new state.  Full
                // sumPrior (e_prior[bl/indel] + cat prior) — e_prior is z/profile-independent ⇒ cancels.
                let rs = cat.as_mut().unwrap();
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior = full_prior_from_param(e_prior + cat_log_prior(rs, history), *bl_prior_rate, history, mode2.as_ref());
                cat_reassign_sweep(history, rs, rng, obs_table); // mutates rs.z_map + rs.profiles (Neal Alg-8 rng order)
                let new_ll = engine_likelihood(history, &SubFactor::Cat(rs), &indel_factor, obs_table);
                let new_prior = full_prior_from_param(e_prior + cat_log_prior(rs, history), *bl_prior_rate, history, mode2.as_ref());
                let log_hr = (new_ll - *cur_ll) + (new_prior - cur_prior);
                *cur_ll = new_ll;
                (78, log_hr, true)
            }
            79 => {
                // CAT alphaZSlice (CatAlphaSliceOperator): a stepping-out slice sampler on t=ln(α_c) against
                // `crpLogDensity(blockSizes, e^t) + (shape-1)·t − rate·e^t + t` (Ewens over the CURRENT
                // occupancies + Gamma prior + the log-α Jacobian).  kind:'gibbs' ⇒ deterministic accept (NO
                // accept draw); the runner reports Δ(sumPrior) (ΔLL=0 — α is a prior-only param, not in the
                // CAT likelihood).  The internal density's blockSizes are FIRST-APPEARANCE order (TS
                // catBlockSizes, unsorted) — DISTINCT from cat_log_prior's sorted crp.
                let rs = cat.as_mut().unwrap();
                let bs_fa = cat_block_sizes_first_appearance(rs, history);
                let shape = rs.alpha_shape;
                let rate = rs.alpha_rate;
                let width = rs.slice_width;
                let g = |t: f64| -> f64 { let al = t.dexp(); crp_log_density(&bs_fa, al) + (shape - 1.0) * t - rate * al + t };
                let t0 = rs.alpha_z.dln();
                let t_new = slice_sample(&g, t0, width, 50, rng);
                let alpha_new = t_new.dexp();
                // Reported logHR = full sumPrior diff (gibbs, ΔLL=0): e_prior cancels + Δ(cat prior over α).
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior = full_prior_from_param(e_prior + cat_log_prior(rs, history), *bl_prior_rate, history, mode2.as_ref());
                rs.alpha_z = alpha_new;
                let new_prior = full_prior_from_param(e_prior + cat_log_prior(rs, history), *bl_prior_rate, history, mode2.as_ref());
                (79, new_prior - cur_prior, true) // gibbs: deterministic accept; cur_ll unchanged (α ∉ likelihood)
            }
            80 => {
                // CAT profileSlide (CatProfileSlideOperator): pick one occupied class in FIRST-APPEARANCE order
                // (`cat_occupied_first_appearance` == TS `[...new Set(msa.map(classOf))]`), then a Dirichlet-RW MH
                // π'~Dir(κ·π) on that class's profile; op logHR = logDir(π|κ·π') − logDir(π'|κ·π).  A non-finite
                // HR (a component underflowing κ·π→0) is a clean self-reject (state unchanged; the accept draw is
                // still taken, matching TS's `logHR=-∞` + the runner's unconditional accept draw).  new_ll = the
                // full CAT override under π'.  rng order: class-pick(1) → sample_dirichlet(A) → accept(1).
                let rs = cat.as_mut().unwrap();
                let occupied = cat_occupied_first_appearance(rs, history);
                let n = occupied.len();
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                if n == 0 || rs.profiles.is_empty() {
                    // TS no-op proposal (logHR 0, state unchanged); the runner still draws the accept.
                    let ad = rng.random().dln();
                    let accepted = ad < 0.0 && respects_length_cap(history, &caps);
                    (80, 0.0, accepted)
                } else {
                    let pick = ((rng.random() * n as f64).floor() as usize).min(n - 1);
                    let c = occupied[pick];
                    let pi_old = rs.profiles[c].clone();
                    let alpha_fwd: Vec<f64> = pi_old.iter().map(|&p| rs.profile_kappa * p).collect();
                    let pi_new = crate::block_gibbs::sample_dirichlet(&alpha_fwd, rng);
                    let alpha_rev: Vec<f64> = pi_new.iter().map(|&p| rs.profile_kappa * p).collect();
                    let op_log_hr = crate::block_gibbs::log_dirichlet_density(&pi_old, &alpha_rev) - crate::block_gibbs::log_dirichlet_density(&pi_new, &alpha_fwd);
                    if !op_log_hr.is_finite() {
                        let _ad = rng.random().dln(); // accept draw still consumed (TS logHR=-∞ ⇒ reject)
                        (80, f64::NEG_INFINITY, false)
                    } else {
                        let cur_prior = full_prior_from_param(e_prior + cat_log_prior(rs, history), *bl_prior_rate, history, mode2.as_ref());
                        rs.profiles[c] = pi_new;
                        let new_ll = engine_likelihood(history, &SubFactor::Cat(rs), &indel_factor, obs_table);
                        let new_prior = full_prior_from_param(e_prior + cat_log_prior(rs, history), *bl_prior_rate, history, mode2.as_ref());
                        let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                        let ad = rng.random().dln();
                        let accepted = ad < log_accept && respects_length_cap(history, &caps);
                        if accepted {
                            *cur_ll = new_ll;
                        } else {
                            rs.profiles[c] = pi_old; // revert
                        }
                        (80, log_accept, accepted)
                    }
                }
            }
            81 => {
                // CAT-GTR rhoSlide (CatRhoSlideOperator): Dirichlet-RW MH on the shared exchangeability SIMPLEX
                // s=ρ/Σρ (`s'~Dir(κ·s)`, store s' directly); op logHR = logDir(s|κ·s') − logDir(s'|κ·s).  Only
                // scheduled under CAT-GTR (rho Some); None ⇒ the TS no-op.  Non-finite HR ⇒ self-reject.  new_ll
                // = the full CAT override under s'.  rng order: sample_dirichlet(nExch) → accept(1).
                let rs = cat.as_mut().unwrap();
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                match rs.rho.clone() {
                    None => {
                        let ad = rng.random().dln();
                        (81, 0.0, ad < 0.0 && respects_length_cap(history, &caps))
                    }
                    Some(rho_old) => {
                        let s = cat_normalise_simplex(&rho_old);
                        let alpha_fwd: Vec<f64> = s.iter().map(|&p| rs.rho_kappa * p).collect();
                        let s_new = crate::block_gibbs::sample_dirichlet(&alpha_fwd, rng);
                        let alpha_rev: Vec<f64> = s_new.iter().map(|&p| rs.rho_kappa * p).collect();
                        let op_log_hr = crate::block_gibbs::log_dirichlet_density(&s, &alpha_rev) - crate::block_gibbs::log_dirichlet_density(&s_new, &alpha_fwd);
                        if !op_log_hr.is_finite() {
                            let _ad = rng.random().dln();
                            (81, f64::NEG_INFINITY, false)
                        } else {
                            let cur_prior = full_prior_from_param(e_prior + cat_log_prior(rs, history), *bl_prior_rate, history, mode2.as_ref());
                            rs.rho = Some(s_new);
                            let new_ll = engine_likelihood(history, &SubFactor::Cat(rs), &indel_factor, obs_table);
                            let new_prior = full_prior_from_param(e_prior + cat_log_prior(rs, history), *bl_prior_rate, history, mode2.as_ref());
                            let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                            let ad = rng.random().dln();
                            let accepted = ad < log_accept && respects_length_cap(history, &caps);
                            if accepted {
                                *cur_ll = new_ll;
                            } else {
                                rs.rho = Some(rho_old); // revert
                            }
                            (81, log_accept, accepted)
                        }
                    }
                }
            }
            82 => {
                // Partition rateSlide (PartitionRateSlideOperator): Dirichlet-RW MH on the rate-mass simplex q
                // (q'~Dir(κ·q)); op logHR = logDir(q|κ·q') − logDir(q'|κ·q).  K<2 ⇒ no-op (TS logHR 0).  Non-finite
                // HR ⇒ self-reject (accept draw still taken).  new_ll = the full partition override under q'.
                let rs = partition.as_mut().unwrap();
                let k = rs.k();
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                if k < 2 {
                    let ad = rng.random().dln();
                    (82, 0.0, ad < 0.0 && respects_length_cap(history, &caps))
                } else {
                    let q_old = rs.q.clone();
                    let alpha_fwd: Vec<f64> = q_old.iter().map(|&x| rs.rate_kappa * x).collect();
                    let q_new = crate::block_gibbs::sample_dirichlet(&alpha_fwd, rng);
                    let alpha_rev: Vec<f64> = q_new.iter().map(|&x| rs.rate_kappa * x).collect();
                    let op_log_hr = crate::block_gibbs::log_dirichlet_density(&q_old, &alpha_rev) - crate::block_gibbs::log_dirichlet_density(&q_new, &alpha_fwd);
                    if !op_log_hr.is_finite() {
                        let _ad = rng.random().dln();
                        (82, f64::NEG_INFINITY, false)
                    } else {
                        let cur_prior = full_prior_from_param(e_prior + partition_log_prior(rs), *bl_prior_rate, history, mode2.as_ref());
                        rs.q = q_new;
                        let new_ll = engine_likelihood(history, &SubFactor::Partition(rs), &indel_factor, obs_table);
                        let new_prior = full_prior_from_param(e_prior + partition_log_prior(rs), *bl_prior_rate, history, mode2.as_ref());
                        let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                        let ad = rng.random().dln();
                        let accepted = ad < log_accept && respects_length_cap(history, &caps);
                        if accepted {
                            *cur_ll = new_ll;
                        } else {
                            rs.q = q_old;
                        }
                        (82, log_accept, accepted)
                    }
                }
            }
            83 | 84 => {
                // Partition unlinked-GTR freqSlide(83) / exchSlide(84) (PerCategorySimplexSlideOperator): pick
                // one category uniformly (1 rng), Dirichlet-RW MH on that category's π_k (83) or ρ_k (84).
                // Empty slot ⇒ no-op (no pick rng); a 1-component vec ⇒ no-op (pick consumed).  Non-finite HR ⇒
                // self-reject.  new_ll = the full unlinked override under the proposed per-category vector.
                let is_exch = axis == 84;
                let rs = partition.as_mut().unwrap();
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let k_count = if is_exch { rs.exch.len() } else { rs.freqs.len() };
                if k_count == 0 {
                    // TS early-return (slot absent/empty): logHR 0, state unchanged, NO pick rng; runner draws accept.
                    let ad = rng.random().dln();
                    (axis, 0.0, ad < 0.0 && respects_length_cap(history, &caps))
                } else {
                    let kk = ((rng.random() * k_count as f64).floor() as usize).min(k_count - 1);
                    let v_old = if is_exch { rs.exch[kk].clone() } else { rs.freqs[kk].clone() };
                    if v_old.len() < 2 {
                        // 1-component simplex ⇒ nothing to move (TS logHR 0; the pick rng was consumed); accept draw.
                        let ad = rng.random().dln();
                        (axis, 0.0, ad < 0.0 && respects_length_cap(history, &caps))
                    } else {
                        let kappa = if is_exch { rs.exch_kappa } else { rs.freq_kappa };
                        let alpha_fwd: Vec<f64> = v_old.iter().map(|&x| kappa * x).collect();
                        let v_new = crate::block_gibbs::sample_dirichlet(&alpha_fwd, rng);
                        let alpha_rev: Vec<f64> = v_new.iter().map(|&x| kappa * x).collect();
                        let op_log_hr = crate::block_gibbs::log_dirichlet_density(&v_old, &alpha_rev) - crate::block_gibbs::log_dirichlet_density(&v_new, &alpha_fwd);
                        if !op_log_hr.is_finite() {
                            let _ad = rng.random().dln();
                            (axis, f64::NEG_INFINITY, false)
                        } else {
                            let cur_prior = full_prior_from_param(e_prior + partition_log_prior(rs), *bl_prior_rate, history, mode2.as_ref());
                            if is_exch { rs.exch[kk] = v_new; } else { rs.freqs[kk] = v_new; }
                            let new_ll = engine_likelihood(history, &SubFactor::Partition(rs), &indel_factor, obs_table);
                            let new_prior = full_prior_from_param(e_prior + partition_log_prior(rs), *bl_prior_rate, history, mode2.as_ref());
                            let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                            let ad = rng.random().dln();
                            let accepted = ad < log_accept && respects_length_cap(history, &caps);
                            if accepted {
                                *cur_ll = new_ll;
                            } else if is_exch {
                                rs.exch[kk] = v_old;
                            } else {
                                rs.freqs[kk] = v_old;
                            }
                            (axis, log_accept, accepted)
                        }
                    }
                }
            }
            85 => {
                // C-mixture mixWeightGibbs (MixWeightOperator): data-informed full-simplex Dirichlet draw
                // w'~Dir(α_w + n_c), the responsibility masses n_c = the mixture-E-step classMass at the
                // CURRENT state; op logHR = logDir(w|α_w+n_c(rev)) − logDir(w'|α_w+n_c(fwd)) with n_c(rev)
                // the E-step classMass at the PROPOSED state (the reverse-E-step firewall ⇒ DB-exact).
                // The E-step consumes NO rng (1 sample_dirichlet then 1 accept draw, matching TS).
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let rs = cmixture.as_mut().unwrap();
                let (_, _pc, mass_cur) = cmixture_estep(rs, history);
                let a_f: Vec<f64> = mass_cur.iter().map(|&n| rs.alpha_w + n).collect();
                let w_new = crate::block_gibbs::sample_dirichlet(&a_f, rng);
                let cur_prior = full_prior_from_param(e_prior + cmixture_log_prior(rs), *bl_prior_rate, history, mode2.as_ref());
                let w_old = rs.weights.clone();
                rs.weights = w_new.clone();
                let (_, _pc2, mass_rev) = cmixture_estep(rs, history);
                let a_r: Vec<f64> = mass_rev.iter().map(|&n| rs.alpha_w + n).collect();
                let op_raw = crate::block_gibbs::log_dirichlet_density(&w_old, &a_r)
                    - crate::block_gibbs::log_dirichlet_density(&w_new, &a_f);
                let op = if op_raw.is_finite() { op_raw } else { f64::NEG_INFINITY };
                let new_ll = engine_likelihood(history, &SubFactor::CMixture(rs), &indel_factor, obs_table);
                let new_prior = full_prior_from_param(e_prior + cmixture_log_prior(rs), *bl_prior_rate, history, mode2.as_ref());
                let log_accept = op + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let ad = rng.random().dln();
                let accepted = ad < log_accept && respects_length_cap(history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else {
                    rs.weights = w_old;
                }
                (85, log_accept, accepted)
            }
            86 => {
                // C-mixture mixProfileGibbs (MixProfileOperator): pick class c uniformly (1 rng), pickBlock
                // (K rng), uniformization-Dirichlet sub-simplex resample of that class's π^(c) from its
                // responsibility-weighted stats; op logHR = freqSubSimplexLogQ(qCur,B,S,αRev) −
                // freqSubSimplexLogQ(qNew,B,S,αFwd), αRev from the E-step at the PROPOSED state (firewall).
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let rs = cmixture.as_mut().unwrap();
                let a = rs.a;
                let (_, pc_cur, _) = cmixture_estep(rs, history);
                let c = ((rng.random() * rs.c() as f64).floor() as usize).min(rs.c() - 1);
                let pi_cur = rs.frequencies[c].clone();
                let blk = crate::block_gibbs::pick_block(a, rs.profile_k, rng);
                let q_class = rs.class_qs(); // Q_c at CURRENT state (== blocky.getClassDense(c))
                let alpha_fwd = crate::block_gibbs::uniformization_alpha(
                    a, rs.a_pi, &pc_cur[c].ti, &pc_cur[c].root_occ, &pc_cur[c].nij, &q_class[c], &pi_cur,
                );
                let s_conc = rs.profile_s;
                let (pi_new, q_cur, q_new) =
                    crate::block_gibbs::propose_freq_sub_simplex(&pi_cur, &blk, s_conc, &alpha_fwd, rng);
                let cur_prior = full_prior_from_param(e_prior + cmixture_log_prior(rs), *bl_prior_rate, history, mode2.as_ref());
                let pi_old = rs.frequencies[c].clone();
                rs.frequencies[c] = pi_new.clone();
                let (_, pc_rev, _) = cmixture_estep(rs, history);
                let q_class_new = rs.class_qs(); // Q_c at the PROPOSED state
                let alpha_rev = crate::block_gibbs::uniformization_alpha(
                    a, rs.a_pi, &pc_rev[c].ti, &pc_rev[c].root_occ, &pc_rev[c].nij, &q_class_new[c], &pi_new,
                );
                let op_raw = crate::block_gibbs::freq_sub_simplex_log_q(&q_cur, &blk, s_conc, &alpha_rev)
                    - crate::block_gibbs::freq_sub_simplex_log_q(&q_new, &blk, s_conc, &alpha_fwd);
                let op = if op_raw.is_finite() { op_raw } else { f64::NEG_INFINITY };
                let new_ll = engine_likelihood(history, &SubFactor::CMixture(rs), &indel_factor, obs_table);
                let new_prior = full_prior_from_param(e_prior + cmixture_log_prior(rs), *bl_prior_rate, history, mode2.as_ref());
                let log_accept = op + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let ad = rng.random().dln();
                let accepted = ad < log_accept && respects_length_cap(history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else {
                    rs.frequencies[c] = pi_old;
                }
                (86, log_accept, accepted)
            }
            87 => {
                // C-mixture mixExchGibbs (MixExchOperator): pickBlock over the A(A−1)/2 exch pairs (K rng),
                // resample a block of the shared ρ from the POOLED Gamma conditional ρ_ij~Gamma(a_ρ +
                // Σ_c(N^c_ij+N^c_ji), b_ρ + Σ_c(T^c_i π^c_j + T^c_j π^c_i)) (each class's flux at its own
                // π^(c)); op logHR = gammaBlockLogQ(e_old; cond_rev) − gammaBlockLogQ(e_new; cond_fwd).
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let rs = cmixture.as_mut().unwrap();
                let a = rs.a;
                let a_rho = rs.a_rho;
                let b_rho = rs.b_rho;
                let pairs = crate::block_gibbs::exch_pairs(a);
                let (_, pc_cur, _) = cmixture_estep(rs, history);
                let pis_cur = rs.frequencies.clone();
                // Pooled fwd Gamma conditional for every pair (c-ascending sum, == TS MixExch.cond).
                let cond_fwd: Vec<(f64, f64)> = (0..pairs.len())
                    .map(|e| {
                        let (i, j) = pairs[e];
                        let mut sh = a_rho;
                        let mut rt = b_rho;
                        for c in 0..pc_cur.len() {
                            sh += pc_cur[c].nij[i * a + j] + pc_cur[c].nij[j * a + i];
                            rt += pc_cur[c].ti[i] * pis_cur[c][j] + pc_cur[c].ti[j] * pis_cur[c][i];
                        }
                        (sh, rt)
                    })
                    .collect();
                let blk = crate::block_gibbs::pick_block(pairs.len(), rs.exch_k, rng);
                let e_old = rs.exchangeabilities.clone();
                let mut e_new = e_old.clone();
                crate::block_gibbs::sample_gamma_block_into(&mut e_new, &blk, |e| cond_fwd[e], rng);
                let cur_prior = full_prior_from_param(e_prior + cmixture_log_prior(rs), *bl_prior_rate, history, mode2.as_ref());
                rs.exchangeabilities = e_new.clone();
                let (_, pc_rev, _) = cmixture_estep(rs, history);
                let pis_rev = rs.frequencies.clone();
                let cond_rev: Vec<(f64, f64)> = (0..pairs.len())
                    .map(|e| {
                        let (i, j) = pairs[e];
                        let mut sh = a_rho;
                        let mut rt = b_rho;
                        for c in 0..pc_rev.len() {
                            sh += pc_rev[c].nij[i * a + j] + pc_rev[c].nij[j * a + i];
                            rt += pc_rev[c].ti[i] * pis_rev[c][j] + pc_rev[c].ti[j] * pis_rev[c][i];
                        }
                        (sh, rt)
                    })
                    .collect();
                let log_q_fwd = crate::block_gibbs::gamma_block_log_q(&blk, &e_new, |e| cond_fwd[e]);
                let log_q_rev = crate::block_gibbs::gamma_block_log_q(&blk, &e_old, |e| cond_rev[e]);
                let op_raw = log_q_rev - log_q_fwd;
                let op = if op_raw.is_finite() { op_raw } else { f64::NEG_INFINITY };
                let new_ll = engine_likelihood(history, &SubFactor::CMixture(rs), &indel_factor, obs_table);
                let new_prior = full_prior_from_param(e_prior + cmixture_log_prior(rs), *bl_prior_rate, history, mode2.as_ref());
                let log_accept = op + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let ad = rng.random().dln();
                let accepted = ad < log_accept && respects_length_cap(history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else {
                    rs.exchangeabilities = e_old;
                }
                (87, log_accept, accepted)
            }
            88 => {
                // MixDom resampleOrdering (indelOrderingTerm's `resampleOrdering`, kind mh): an ψ
                // INDEPENDENCE sampler on ONE branch.  Chain-rng order = TS `proposeResampleBranch`:
                // branch pick (1 rng, canonical-sorted) → `logQold = log_sampled_paths_prob({bk})`
                // (rng-FREE, FIRST) → `SamplePaths({bk})` (rng) → accept draw.  opLogHR = logQold −
                // logQnew; accept = op + (mixdom(H,ψ') − mixdom(H,ψ)) (the indelOrderingTerm prior is 0 ⇒
                // no prior delta — matching the runner's `priorDelta=0`).  ψ stored CANONICAL (lo→hi).
                let md = mixdom_term.as_mut().unwrap();
                let branches = canonical_sorted_branches(history);
                if branches.is_empty() {
                    (88, f64::NEG_INFINITY, false)
                } else {
                    let root = canonical_root(&history.tree);
                    let dir = directed_topology(&history.tree, root);
                    let idx = ((rng.random() * branches.len() as f64).floor() as usize).min(branches.len() - 1);
                    let bk = branches[idx];
                    let (lo, hi) = parse_branch(bk);
                    let anc_node = anc(lo, hi, &dir);
                    // Reverse density of the CURRENT ψ(bk) (rng-free, FIRST), oriented anc→desc per the root.
                    let old_anc_desc = orient_psi_path(md.psi.get(&bk).map(|v| v.as_slice()).unwrap_or(&[]), lo, anc_node);
                    let log_q_old = log_sampled_paths_prob(&[bk], root, history, &[(bk, old_anc_desc)], *lambda, *mu, *r);
                    // Forward: fresh ψ'(bk) draw + its density (consumes rng).
                    let (drawn, log_q_new) = sample_paths(&mut || rng.random(), &[bk], root, history, *lambda, *mu, *r);
                    let new_canon = orient_psi_path(&drawn[0].1, lo, anc_node);
                    let mut new_psi = md.psi.clone();
                    new_psi.insert(bk, new_canon);
                    let new_ll = mixdom_forward_logz_ordered(history, &md.params, &new_psi, &md.leaf_names, obs_table);
                    let log_accept = (log_q_old - log_q_new) + (new_ll - *cur_ll);
                    let ad = rng.random().dln();
                    // History structurally unchanged (ψ only) ⇒ respects_length_cap is the current state's
                    // (always true in a valid chain), kept for parity with the other term-op arms.
                    let accepted = ad < log_accept && respects_length_cap(history, &caps);
                    if accepted {
                        md.psi = new_psi;
                        *cur_ll = new_ll;
                    }
                    (88, log_accept, accepted)
                }
            }
            89 => {
                // MixDom mixdomFreqGibbs (slice 4): per-domain equilibrium π^(d) sub-simplex block move
                // (uniformization-Dirichlet, data-informed MH with the reverse-E-step firewall).  RNG order
                // = TS: eStep(cur) [rng-free] → domain pick (1) → pickBlock(A,K) (K) → proposeFreqSubSimplex
                // (sample_dirichlet) → eStep(new) [rng-free] → accept.
                let md = mixdom_term.as_mut().unwrap();
                let a = md.params.a;
                let ndom = md.params.domains.len();
                let (per_cur, _m, _ed, _en) = mixdom_estep_core(history, &md.params, &md.psi, &md.leaf_names, obs_table);
                let d = ((rng.random() * ndom as f64).floor() as usize).min(ndom - 1);
                let pi_cur = md.params.domains[d].freq.clone();
                let q_cur = crate::block_gibbs::build_gtr_q(&md.params.domains[d].exch, &pi_cur, false);
                let b = crate::block_gibbs::pick_block(a, md.freq_k, rng);
                let alpha_fwd = crate::block_gibbs::uniformization_alpha(a, md.a_pi, &per_cur[d].ti, &per_cur[d].root_occ, &per_cur[d].nij, &q_cur, &pi_cur);
                let (pi_new, q_cur_p, q_new_p) = crate::block_gibbs::propose_freq_sub_simplex(&pi_cur, &b, md.freq_s, &alpha_fwd, rng);
                let cur_prior = full_prior_from_param(mixdom_param_prior(md), *bl_prior_rate, history, mode2.as_ref());
                md.params.domains[d].freq = pi_new;
                let new_prior = full_prior_from_param(mixdom_param_prior(md), *bl_prior_rate, history, mode2.as_ref());
                let (per_new, _m2, _ed2, _en2) = mixdom_estep_core(history, &md.params, &md.psi, &md.leaf_names, obs_table);
                let pi_new2 = md.params.domains[d].freq.clone();
                let q_new = crate::block_gibbs::build_gtr_q(&md.params.domains[d].exch, &pi_new2, false);
                let alpha_rev = crate::block_gibbs::uniformization_alpha(a, md.a_pi, &per_new[d].ti, &per_new[d].root_occ, &per_new[d].nij, &q_new, &pi_new2);
                let op_raw = crate::block_gibbs::freq_sub_simplex_log_q(&q_cur_p, &b, md.freq_s, &alpha_rev) - crate::block_gibbs::freq_sub_simplex_log_q(&q_new_p, &b, md.freq_s, &alpha_fwd);
                let op = if op_raw.is_finite() { op_raw } else { f64::NEG_INFINITY };
                let new_ll = mixdom_forward_logz_ordered(history, &md.params, &md.psi, &md.leaf_names, obs_table);
                let log_accept = op + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let ad = rng.random().dln();
                let accepted = ad < log_accept && respects_length_cap(history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else {
                    md.params.domains[d].freq = pi_cur;
                }
                (89, log_accept, accepted)
            }
            90 => {
                // MixDom mixdomExchGibbs (slice 4): per-domain exchangeabilities S^(d) conjugate-Gamma block
                // move (data-informed MH, reverse-E-step firewall).  RNG: eStep(cur) → domain pick (1) →
                // pickBlock(nExch,K) (K) → sampleGammaBlockInto (K) → eStep(new) → accept.
                let md = mixdom_term.as_mut().unwrap();
                let a = md.params.a;
                let ndom = md.params.domains.len();
                let (a_s, b_s) = (md.a_s, md.b_s);
                let (per_cur, _m, _ed, _en) = mixdom_estep_core(history, &md.params, &md.psi, &md.leaf_names, obs_table);
                let d = ((rng.random() * ndom as f64).floor() as usize).min(ndom - 1);
                let pi_cur = md.params.domains[d].freq.clone();
                let pairs = crate::block_gibbs::exch_pairs(a);
                let n_exch = pairs.len();
                let blk = crate::block_gibbs::pick_block(n_exch, md.exch_k, rng);
                // TS `MixDomExchOperator` reads the "current exchangeabilities" via
                // `mixDomSlotsFromParams(stCur.params)` = `extractExchFlat(Q)` = `Q[i][j]/π[j]` — a 1-ULP
                // round-trip through the built `Q=S·π` (`S·π[j]/π[j] ≈ S`), and writes `exNew` =
                // extractExchFlat over ALL domains with domain `d`'s `blk` resampled.  Match it exactly:
                // round-trip every domain (`dom-rt`), resample `d`'s block into the round-tripped `d`.
                // (`doc/findings/rust-port-mixdom-exch-roundtrip-1ulp-2026-10-01.md`.)
                let orig_exch: Vec<Vec<f64>> = md.params.domains.iter().map(|dm| dm.exch.clone()).collect();
                let rt_all: Vec<Vec<f64>> = (0..ndom)
                    .map(|dd| {
                        let fr = &md.params.domains[dd].freq;
                        let q = crate::block_gibbs::build_gtr_q(&md.params.domains[dd].exch, fr, false);
                        pairs.iter().map(|&(i, j)| q[i * a + j] / fr[j]).collect::<Vec<f64>>()
                    })
                    .collect();
                let dom_exch_cur = rt_all[d].clone();
                let mut dom_exch_new = dom_exch_cur.clone();
                let cond_fwd = |e: usize| -> (f64, f64) {
                    let (i, j) = pairs[e];
                    (a_s + per_cur[d].nij[i * a + j] + per_cur[d].nij[j * a + i], b_s + per_cur[d].ti[i] * pi_cur[j] + per_cur[d].ti[j] * pi_cur[i])
                };
                crate::block_gibbs::sample_gamma_block_into(&mut dom_exch_new, &blk, &cond_fwd, rng);
                let cur_prior = full_prior_from_param(mixdom_param_prior(md), *bl_prior_rate, history, mode2.as_ref());
                // proposed slot = ALL domains round-tripped (`exNew`), domain `d` with its `blk` resampled.
                for dd in 0..ndom {
                    md.params.domains[dd].exch = if dd == d { dom_exch_new.clone() } else { rt_all[dd].clone() };
                }
                let new_prior = full_prior_from_param(mixdom_param_prior(md), *bl_prior_rate, history, mode2.as_ref());
                let (per_new, _m2, _ed2, _en2) = mixdom_estep_core(history, &md.params, &md.psi, &md.leaf_names, obs_table);
                let pi_new = md.params.domains[d].freq.clone(); // freq unchanged ⇒ = pi_cur
                let cond_rev = |e: usize| -> (f64, f64) {
                    let (i, j) = pairs[e];
                    (a_s + per_new[d].nij[i * a + j] + per_new[d].nij[j * a + i], b_s + per_new[d].ti[i] * pi_new[j] + per_new[d].ti[j] * pi_new[i])
                };
                let log_q_fwd = crate::block_gibbs::gamma_block_log_q(&blk, &dom_exch_new, &cond_fwd);
                let log_q_rev = crate::block_gibbs::gamma_block_log_q(&blk, &dom_exch_cur, &cond_rev);
                let op_raw = log_q_rev - log_q_fwd;
                let op = if op_raw.is_finite() { op_raw } else { f64::NEG_INFINITY };
                let new_ll = mixdom_forward_logz_ordered(history, &md.params, &md.psi, &md.leaf_names, obs_table);
                let log_accept = op + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let ad = rng.random().dln();
                let accepted = ad < log_accept && respects_length_cap(history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else {
                    // TS keeps the OLD slot on reject (it only patches `exNew` on accept) ⇒ revert every
                    // domain to the pre-move snapshot, NOT the round-tripped `dom_exch_cur`.
                    for (dd, ex) in orig_exch.into_iter().enumerate() {
                        md.params.domains[dd].exch = ex;
                    }
                }
                (90, log_accept, accepted)
            }
            91 | 92 => {
                // MixDom indel slides (slice 4): pick a domain (1 rng) → sample_normal (box-muller) → step;
                // 91 = mixdomIndelKappaSlide (κ_d=λ/μ logit-RW holding μ; Jacobian log(κ'(1−κ')/(κ(1−κ))));
                // 92 = mixdomIndelRateScale (scale λ,μ by s=e^{σz}; Jacobian 2·log s).  Prior-Metropolis: the
                // op logHR is the Jacobian; the target ratio + the param-prior delta are added here.
                let md = mixdom_term.as_mut().unwrap();
                let ndom = md.params.domains.len();
                let is_kappa = axis == 91;
                let sigma = if is_kappa { md.kappa_sigma } else { md.rate_sigma };
                let d = ((rng.random() * ndom as f64).floor() as usize).min(ndom - 1);
                let z = sample_normal(rng);
                let lam = md.params.domains[d].ins_rate;
                let mu = md.params.domains[d].del_rate;
                let (lam_n, mu_n, op) = if is_kappa {
                    let kappa = lam / mu;
                    let kappa_n = 1.0 / (1.0 + (-((kappa / (1.0 - kappa)).dln() + sigma * z)).dexp()); // expit(logit(κ)+σz)
                    (kappa_n * mu, mu, ((kappa_n * (1.0 - kappa_n)) / (kappa * (1.0 - kappa))).dln())
                } else {
                    let s = (sigma * z).dexp();
                    (lam * s, mu * s, 2.0 * s.dln())
                };
                let cur_prior = full_prior_from_param(mixdom_param_prior(md), *bl_prior_rate, history, mode2.as_ref());
                md.params.domains[d].ins_rate = lam_n;
                md.params.domains[d].del_rate = mu_n;
                let new_prior = full_prior_from_param(mixdom_param_prior(md), *bl_prior_rate, history, mode2.as_ref());
                let new_ll = mixdom_forward_logz_ordered(history, &md.params, &md.psi, &md.leaf_names, obs_table);
                let log_accept = op + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let ad = rng.random().dln();
                let accepted = ad < log_accept && respects_length_cap(history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else {
                    md.params.domains[d].ins_rate = lam;
                    md.params.domains[d].del_rate = mu;
                }
                (axis, log_accept, accepted)
            }
            93 => {
                // MixDom mixdomNuGibbs (slice 4): domain distribution ν ~ Dirichlet(α_ν + E[n^dom])
                // (data-informed MH; sampleDirichlet = the CLAMPED gtr gamma).  ν enters log_v in the forward.
                let md = mixdom_term.as_mut().unwrap();
                let (_p, _m, _ed, en_cur) = mixdom_estep_core(history, &md.params, &md.psi, &md.leaf_names, obs_table);
                let a_f: Vec<f64> = en_cur.iter().map(|&n| md.alpha_nu + n).collect();
                let nu_new = crate::block_gibbs::sample_dirichlet(&a_f, rng);
                let cur_prior = full_prior_from_param(mixdom_param_prior(md), *bl_prior_rate, history, mode2.as_ref());
                let nu_cur = md.params.dom_dist.clone();
                md.params.dom_dist = nu_new.clone();
                let new_prior = full_prior_from_param(mixdom_param_prior(md), *bl_prior_rate, history, mode2.as_ref());
                let (_p2, _m2, _ed2, en_new) = mixdom_estep_core(history, &md.params, &md.psi, &md.leaf_names, obs_table);
                let a_r: Vec<f64> = en_new.iter().map(|&n| md.alpha_nu + n).collect();
                let op_raw = crate::block_gibbs::log_dirichlet_density(&nu_cur, &a_r) - crate::block_gibbs::log_dirichlet_density(&nu_new, &a_f);
                let op = if op_raw.is_finite() { op_raw } else { f64::NEG_INFINITY };
                let new_ll = mixdom_forward_logz_ordered(history, &md.params, &md.psi, &md.leaf_names, obs_table);
                let log_accept = op + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let ad = rng.random().dln();
                let accepted = ad < log_accept && respects_length_cap(history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else {
                    md.params.dom_dist = nu_cur;
                }
                (93, log_accept, accepted)
            }
            94 => {
                // MixDom mixdomKappaMainGibbs (slice 4): κ_main ~ Beta(a_κ + E[D], b_κ + 1) (data-informed MH;
                // sampleBeta = two UNCLAMPED block-gibbs gammas).  κ_main enters log_kappa in the forward.
                let md = mixdom_term.as_mut().unwrap();
                let (_p, _m, ed_cur, _en) = mixdom_estep_core(history, &md.params, &md.psi, &md.leaf_names, obs_table);
                let a_f = md.a_kap + ed_cur;
                let b_f = md.b_kap + 1.0;
                let kap_new = crate::block_gibbs::sample_beta(a_f, b_f, rng);
                let cur_prior = full_prior_from_param(mixdom_param_prior(md), *bl_prior_rate, history, mode2.as_ref());
                let kap_cur = md.params.kappa_main;
                md.params.kappa_main = kap_new;
                let new_prior = full_prior_from_param(mixdom_param_prior(md), *bl_prior_rate, history, mode2.as_ref());
                let (_p2, _m2, ed_new, _en2) = mixdom_estep_core(history, &md.params, &md.psi, &md.leaf_names, obs_table);
                let a_r = md.a_kap + ed_new;
                let op_raw = crate::block_gibbs::log_beta_pdf(kap_cur, a_r, b_f) - crate::block_gibbs::log_beta_pdf(kap_new, a_f, b_f);
                let op = if op_raw.is_finite() { op_raw } else { f64::NEG_INFINITY };
                let new_ll = mixdom_forward_logz_ordered(history, &md.params, &md.psi, &md.leaf_names, obs_table);
                let log_accept = op + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let ad = rng.random().dln();
                let accepted = ad < log_accept && respects_length_cap(history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else {
                    md.params.kappa_main = kap_cur;
                }
                (94, log_accept, accepted)
            }
            18 => {
                // coalescent.NeGibbs (ts/timetree/coalescent.ts NeGibbsOperator): kind:'gibbs' — draws
                // x = 1/Ne ~ Gamma(N, S+neHyperRate) (Erlang) then Ne = 1/x, accepts DETERMINISTICALLY
                // (NO accept draw).  N propose draws (+ rare u≤0 retries), matching TS EXACTLY.  Ne is a
                // prior-only param ⇒ the likelihood is unchanged (cur_ll untouched); only mode2.ne moves.
                // cur_prior (old Ne) before the draw; the likelihood is Ne-INDEPENDENT (Ne is a prior
                // param, the history is unchanged) ⇒ ΔLL = 0 exactly, so the runner's reported logAccept
                // = op(0) + (newLL−curLL=0) + (newPrior−curPrior) = the coalescent+neHyper prior change.
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let (n_leaves, s) = {
                    let m2 = mode2.as_ref().unwrap();
                    coalescent_intervals(&history.tree, &m2.node_times)
                };
                let beta = s + mode2.as_ref().unwrap().ne_hyper_rate;
                let mut logprod = 0.0f64;
                for _ in 0..n_leaves {
                    let mut u = rng.random();
                    while u <= 0.0 {
                        u = rng.random();
                    }
                    logprod += u.dln();
                }
                let x = -logprod / beta;
                mode2.as_mut().unwrap().ne = 1.0 / x;
                let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                (18, new_prior - cur_prior, true) // gibbs: deterministic accept; report the prior-change logHR
            }
            25 => {
                // yule.lambdaGibbs (ts/timetree/yule.ts LambdaGibbsOperator): kind:'gibbs' — draws
                // λ ~ Gamma(max(1, N−1), treeLen + lambdaPriorRate) as an Erlang (NO reciprocal — unlike
                // neGibbs which draws 1/Ne then inverts).  max(1, N−1) propose draws (+ rare u≤0 retries),
                // matching TS `drawErlang(Math.max(1, N−1), treeLen + rate)` EXACTLY.  λ is a prior-only
                // param ⇒ ΔLL = 0 (history unchanged); report the (yule + λ-prior) prior change.
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let (n_leaves, beta) = {
                    let m2 = mode2.as_ref().unwrap();
                    let (n, tl, _) = yule_tree_stats(&history.tree, &m2.node_times);
                    (n, tl + m2.yule_lambda_prior_rate) // Erlang rate = treeLen + lambdaPriorRate
                };
                let k = ((n_leaves as i64) - 1).max(1) as usize;
                let mut logprod = 0.0f64;
                for _ in 0..k {
                    let mut u = rng.random();
                    while u <= 0.0 {
                        u = rng.random();
                    }
                    logprod += u.dln();
                }
                let lambda = -logprod / beta;
                mode2.as_mut().unwrap().yule_lambda = lambda;
                let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                (25, new_prior - cur_prior, true) // gibbs: deterministic accept; prior-change logHR
            }
            27 => {
                // growth.Ne0Gibbs (ts/timetree/growth-coalescent.ts Ne0GibbsOperator): kind:'gibbs' —
                // draws x = 1/Ne0 ~ Gamma(N, B(g)+neHyperRate) (Erlang shape N, WITH reciprocal — like
                // the coalescent neGibbs, but conditioning on the exp-growth kernel B(g) not S).  N
                // propose draws.  Ne0 is prior-only ⇒ ΔLL=0; report the growth-density prior change.
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let (n_leaves, beta) = {
                    let m2 = mode2.as_ref().unwrap();
                    let (n, _internal, intervals) = coalescent_interval_list(&history.tree, &m2.node_times);
                    (n, exp_growth_b(&intervals, m2.growth_rate) + m2.growth_ne_hyper_rate)
                };
                let mut logprod = 0.0f64;
                for _ in 0..n_leaves {
                    let mut u = rng.random();
                    while u <= 0.0 {
                        u = rng.random();
                    }
                    logprod += u.dln();
                }
                let x = -logprod / beta;
                mode2.as_mut().unwrap().growth_ne0 = 1.0 / x;
                let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                (27, new_prior - cur_prior, true)
            }
            28 => {
                // growth.growthRateSlide (ts/timetree/growth-coalescent.ts GrowthRateSlideOperator):
                // kind:'mh', ADDITIVE symmetric RW on the SIGNED g: g' = g + exp(logSigma)·Z (Z =
                // sample_normal, the max-clamp Box-Muller matching TS stdNormal).  σ FIXED at
                // exp(ln(initialSigma)) (the ln→exp round-trip TS does every propose) — the slide's
                // adapt guards `if(!isBurnIn) return`, so it never fires at the engine's burnIn=0.  g
                // is tree-prior-only ⇒ ΔLL=0, op_log_hr=0 (symmetric) ⇒ logAccept = Δ mode2_log_prior.
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let sigma = mode2.as_ref().unwrap().growth_slide_sigma.dln().dexp();
                let g_old = mode2.as_ref().unwrap().growth_rate;
                let z = sample_normal(rng);
                mode2.as_mut().unwrap().growth_rate = g_old + sigma * z;
                let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let log_accept = new_prior - cur_prior; // op(0) + ΔLL(0) + Δprior
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().growth_rate = g_old; // revert
                }
                (28, log_accept, accepted)
            }
            29 | 30 => {
                // growth.N0Slide (29) / growth.KSlide (30) — ts PositiveScalarSlideOperator: kind:'mh',
                // MULTIPLICATIVE log-space RW `x' = x·exp(exp(logSigma)·Z)` (Z = sample_normal), Jacobian
                // op_log_hr = ln(x') − ln(x); σ FIXED at exp(ln(initialSigma)) (adapt guards isBurnIn).
                // N0/K are tree-prior-only ⇒ ΔLL=0 ⇒ logAccept = op_log_hr + Δ mode2_log_prior.
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let sigma = mode2.as_ref().unwrap().growth_slide_sigma.dln().dexp();
                let x_old = if axis == 29 { mode2.as_ref().unwrap().growth_n0 } else { mode2.as_ref().unwrap().growth_k };
                let z = sample_normal(rng);
                let x_new = x_old * (sigma * z).dexp();
                let op_log_hr = x_new.dln() - x_old.dln();
                if axis == 29 {
                    mode2.as_mut().unwrap().growth_n0 = x_new;
                } else {
                    mode2.as_mut().unwrap().growth_k = x_new;
                }
                let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if !accepted {
                    if axis == 29 {
                        mode2.as_mut().unwrap().growth_n0 = x_old;
                    } else {
                        mode2.as_mut().unwrap().growth_k = x_old;
                    }
                }
                (axis, log_accept, accepted)
            }
            31 => {
                // bd.diversificationSlide (ts birth-death.ts DiversificationSlideOperator): kind:'mh',
                // MULTIPLICATIVE log-space RW `d' = d·exp(exp(logSigma)·Z)`, Jacobian op_log_hr =
                // ln(d')−ln(d); σ FIXED (adapt guards isBurnIn).  d is tree-prior-only ⇒ ΔLL=0.
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let sigma = mode2.as_ref().unwrap().bd_slide_sigma.dln().dexp();
                let d_old = mode2.as_ref().unwrap().bd_diversification;
                let z = sample_normal(rng);
                let d_new = d_old * (sigma * z).dexp();
                let op_log_hr = d_new.dln() - d_old.dln();
                mode2.as_mut().unwrap().bd_diversification = d_new;
                let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().bd_diversification = d_old;
                }
                (31, log_accept, accepted)
            }
            32 => {
                // bd.turnoverSlide (ts birth-death.ts TurnoverSlideOperator): kind:'mh', LOGIT-space RW
                // `y=logit(ε); y'=y+exp(logSigma)·Z; ε'=σ(y')`; Jacobian op_log_hr = ln(ε'(1−ε')) −
                // ln(ε(1−ε)).  σ FIXED.  ε tree-prior-only ⇒ ΔLL=0.  Boundary ε∉(0,1): TS returns
                // logHR=−∞ WITHOUT a stdNormal draw ⇒ the accept draw always rejects (state unchanged).
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let eps_old = mode2.as_ref().unwrap().bd_turnover;
                if !(eps_old > 0.0) || !(eps_old < 1.0) {
                    let accept_draw = rng.random().dln();
                    let accepted = accept_draw < f64::NEG_INFINITY; // always false; ε unchanged
                    (32, f64::NEG_INFINITY, accepted)
                } else {
                    let sigma = mode2.as_ref().unwrap().bd_slide_sigma.dln().dexp();
                    let z = sample_normal(rng);
                    let y = (eps_old / (1.0 - eps_old)).dln();
                    let y_new = y + sigma * z;
                    let eps_new = 1.0 / (1.0 + (-y_new).dexp());
                    let op_log_hr = (eps_new * (1.0 - eps_new)).dln() - (eps_old * (1.0 - eps_old)).dln();
                    mode2.as_mut().unwrap().bd_turnover = eps_new;
                    let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                    let log_accept = op_log_hr + (new_prior - cur_prior);
                    let accept_draw = rng.random().dln();
                    let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                    if !accepted {
                        mode2.as_mut().unwrap().bd_turnover = eps_old;
                    }
                    (32, log_accept, accepted)
                }
            }
            33 => {
                // fbd.serialRateSlide (ts fbd.ts SerialRateSlideOperator): kind:'mh', MULTIPLICATIVE
                // ψ'=ψ·exp(exp(ln σ)·sample_normal), Jacobian op_log_hr=ln(ψ')−ln(ψ); σ FIXED (adapt
                // guards isBurnIn); uses bd_slide_sigma (= FBD's initialSigma).  ψ tree-prior-only ⇒ ΔLL=0.
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let sigma = mode2.as_ref().unwrap().bd_slide_sigma.dln().dexp();
                let psi_old = mode2.as_ref().unwrap().fbd_serial_rate;
                let z = sample_normal(rng);
                let psi_new = psi_old * (sigma * z).dexp();
                let op_log_hr = psi_new.dln() - psi_old.dln();
                mode2.as_mut().unwrap().fbd_serial_rate = psi_new;
                let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().fbd_serial_rate = psi_old;
                }
                (33, log_accept, accepted)
            }
            34 => {
                // tipDateSlide (ts tip-dates.ts TipDateSlideMove): pick an uncertain leaf (1 draw),
                // t' = t + Uniform(−W,W) (1 draw, SYMMETRIC ⇒ op_log_hr=0).  Guard t' < t_parent (else a
                // negative pendant) — self-reject WITHOUT changing state, but the pick+slide draws WERE
                // consumed + the accept draw is still consumed.  Valid: set node_times[leaf]=t', re-derive
                // BL, accept via 0 + (newLL−curLL) + (newPrior−curPrior); mode2_log_prior folds in the
                // coalescent serial-timeline shift AND the leaf-age prior.  (Clone pattern, as 19-24.)
                let m2 = mode2.as_ref().unwrap().clone();
                let tree_root = m2.root;
                let idx = (rng.random() * m2.tip_date_specs.len() as f64).floor() as usize;
                let spec = m2.tip_date_specs[idx];
                let node = spec.node;
                let dir = directed_topology(&history.tree, tree_root);
                let parent = *dir.parent.get(&node).expect("tipDateSlide: uncertain leaf has no parent");
                let t_old = *m2.node_times.get(&node).unwrap();
                let t_parent = *m2.node_times.get(&parent).unwrap();
                let w = leaf_age_family_scale(&spec.family) * m2.tip_date_window_scale;
                let t_new = t_old + (rng.random() * 2.0 - 1.0) * w;
                if !t_new.is_finite() || !(t_new < t_parent) {
                    let accept_draw = rng.random().dln();
                    let accepted = accept_draw < f64::NEG_INFINITY; // always false; state unchanged
                    (34, f64::NEG_INFINITY, accepted)
                } else {
                    let mut m2_new = m2.clone();
                    m2_new.node_times.insert(node, t_new);
                    let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), &m2, &history.tree);
                    derive_branch_lengths_into(&m2_new.node_times, &m2_new.clock_rates, &history.tree, tree_root, &mut history.branch_length);
                    let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), &m2_new, &history.tree);
                    let new_ll = engine_likelihood(history, &sub_factor_core(site_omega.as_ref(), branch_omega.as_ref(), branch_site_omega.as_ref(), mutsel_sites.as_ref(), cat.as_ref(), partition.as_ref(), cmixture.as_ref(), q, pi, sub_snap.mix), &indel_factor, obs_table);
                    let log_accept = (new_ll - *cur_ll) + (new_prior - cur_prior); // op_log_hr = 0 (symmetric)
                    let accept_draw = rng.random().dln();
                    let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                    if accepted {
                        *cur_ll = new_ll;
                        *mode2 = Some(m2_new);
                    } else {
                        derive_branch_lengths_into(&m2.node_times, &m2.clock_rates, &history.tree, tree_root, &mut history.branch_length);
                    }
                    (34, log_accept, accepted)
                }
            }
            35 => {
                // bdsky.ReSlide: pick interval i (1 rng draw) THEN multiplicative log-space slide on Re[i]
                // (sample_normal = 2 draws), op_log_hr=ln(Re')−ln(Re); σ FIXED (adapt guards isBurnIn).
                // Re is tree-prior-only ⇒ ΔLL=0.  RNG ORDER: [interval-pick, u1, u2, accept] — the pick
                // draw comes BEFORE sample_normal (the ONLY tree-prior slide with a pre-normal draw).
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let sigma = mode2.as_ref().unwrap().bdsky_slide_sigma.dln().dexp();
                let len = mode2.as_ref().unwrap().bdsky_re.len();
                let i = ((rng.random() * len as f64).floor() as usize).min(len - 1);
                let re_old = mode2.as_ref().unwrap().bdsky_re[i];
                let z = sample_normal(rng);
                let re_new = re_old * (sigma * z).dexp();
                let op_log_hr = re_new.dln() - re_old.dln();
                mode2.as_mut().unwrap().bdsky_re[i] = re_new;
                let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().bdsky_re[i] = re_old;
                }
                (35, log_accept, accepted)
            }
            36 => {
                // bdsky.deltaSlide: multiplicative log-space RW δ'=δ·exp(exp(ln σ)·sample_normal),
                // op_log_hr=ln(δ')−ln(δ); σ FIXED.  δ tree-prior-only ⇒ ΔLL=0.
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let sigma = mode2.as_ref().unwrap().bdsky_slide_sigma.dln().dexp();
                let d_old = mode2.as_ref().unwrap().bdsky_delta;
                let z = sample_normal(rng);
                let d_new = d_old * (sigma * z).dexp();
                let op_log_hr = d_new.dln() - d_old.dln();
                mode2.as_mut().unwrap().bdsky_delta = d_new;
                let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().bdsky_delta = d_old;
                }
                (36, log_accept, accepted)
            }
            37 => {
                // bdsky.sSlide: LOGIT-space RW on s ∈ (0,1) (like bd.turnoverSlide/arm 32): y=logit(s);
                // y'=y+σ·Z; s'=σ(y'); op_log_hr=ln(s'(1−s'))−ln(s(1−s)); σ FIXED.  s tree-prior-only ⇒
                // ΔLL=0.  Boundary s∉(0,1) → logHR=−∞ WITHOUT a stdNormal draw ⇒ the accept-draw rejects.
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let s_old = mode2.as_ref().unwrap().bdsky_s;
                if !(s_old > 0.0) || !(s_old < 1.0) {
                    let accept_draw = rng.random().dln();
                    let accepted = accept_draw < f64::NEG_INFINITY;
                    (37, f64::NEG_INFINITY, accepted)
                } else {
                    let sigma = mode2.as_ref().unwrap().bdsky_slide_sigma.dln().dexp();
                    let z = sample_normal(rng);
                    let y = (s_old / (1.0 - s_old)).dln();
                    let y_new = y + sigma * z;
                    let s_new = 1.0 / (1.0 + (-y_new).dexp());
                    let op_log_hr = (s_new * (1.0 - s_new)).dln() - (s_old * (1.0 - s_old)).dln();
                    mode2.as_mut().unwrap().bdsky_s = s_new;
                    let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                    let log_accept = op_log_hr + (new_prior - cur_prior);
                    let accept_draw = rng.random().dln();
                    let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                    if !accepted {
                        mode2.as_mut().unwrap().bdsky_s = s_old;
                    }
                    (37, log_accept, accepted)
                }
            }
            38 => {
                // bdsir.R0Slide: multiplicative log-space R0'=R0·exp(exp(ln σ)·sample_normal); σ FIXED.
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let sigma = mode2.as_ref().unwrap().bdsir_slide_sigma.dln().dexp();
                let x_old = mode2.as_ref().unwrap().bdsir_r0;
                let z = sample_normal(rng);
                let x_new = x_old * (sigma * z).dexp();
                let op_log_hr = x_new.dln() - x_old.dln();
                mode2.as_mut().unwrap().bdsir_r0 = x_new;
                let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().bdsir_r0 = x_old;
                }
                (38, log_accept, accepted)
            }
            39 => {
                // bdsir.deltaSlide: multiplicative log-space on bdsir_delta.
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let sigma = mode2.as_ref().unwrap().bdsir_slide_sigma.dln().dexp();
                let x_old = mode2.as_ref().unwrap().bdsir_delta;
                let z = sample_normal(rng);
                let x_new = x_old * (sigma * z).dexp();
                let op_log_hr = x_new.dln() - x_old.dln();
                mode2.as_mut().unwrap().bdsir_delta = x_new;
                let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().bdsir_delta = x_old;
                }
                (39, log_accept, accepted)
            }
            40 => {
                // bdsir.sSlide: LOGIT-space (mirrors arm 37); s∉(0,1) → −∞ WITHOUT a sample_normal draw.
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let s_old = mode2.as_ref().unwrap().bdsir_s;
                if !(s_old > 0.0) || !(s_old < 1.0) {
                    let accept_draw = rng.random().dln();
                    let accepted = accept_draw < f64::NEG_INFINITY;
                    (40, f64::NEG_INFINITY, accepted)
                } else {
                    let sigma = mode2.as_ref().unwrap().bdsir_slide_sigma.dln().dexp();
                    let z = sample_normal(rng);
                    let y = (s_old / (1.0 - s_old)).dln();
                    let y_new = y + sigma * z;
                    let s_new = 1.0 / (1.0 + (-y_new).dexp());
                    let op_log_hr = (s_new * (1.0 - s_new)).dln() - (s_old * (1.0 - s_old)).dln();
                    mode2.as_mut().unwrap().bdsir_s = s_new;
                    let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                    let log_accept = op_log_hr + (new_prior - cur_prior);
                    let accept_draw = rng.random().dln();
                    let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                    if !accepted {
                        mode2.as_mut().unwrap().bdsir_s = s_old;
                    }
                    (40, log_accept, accepted)
                }
            }
            41 => {
                // bdsir.NSlide: multiplicative log-space on bdsir_n (only pushed when sample_bdsir_n).
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let sigma = mode2.as_ref().unwrap().bdsir_slide_sigma.dln().dexp();
                let x_old = mode2.as_ref().unwrap().bdsir_n;
                let z = sample_normal(rng);
                let x_new = x_old * (sigma * z).dexp();
                let op_log_hr = x_new.dln() - x_old.dln();
                mode2.as_mut().unwrap().bdsir_n = x_new;
                let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().bdsir_n = x_old;
                }
                (41, log_accept, accepted)
            }
            42 => {
                // phydyn.R0Slide: multiplicative log-space on phydyn_r0; σ FIXED (adapt guards !isBurnIn).
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let sigma = mode2.as_ref().unwrap().phydyn_slide_sigma.dln().dexp();
                let x_old = mode2.as_ref().unwrap().phydyn_r0;
                let z = sample_normal(rng);
                let x_new = x_old * (sigma * z).dexp();
                let op_log_hr = x_new.dln() - x_old.dln();
                mode2.as_mut().unwrap().phydyn_r0 = x_new;
                let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().phydyn_r0 = x_old;
                }
                (42, log_accept, accepted)
            }
            43 => {
                // phydyn.gammaSlide: multiplicative log-space on phydyn_gamma (recovery rate γ≡δ).
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let sigma = mode2.as_ref().unwrap().phydyn_slide_sigma.dln().dexp();
                let x_old = mode2.as_ref().unwrap().phydyn_gamma;
                let z = sample_normal(rng);
                let x_new = x_old * (sigma * z).dexp();
                let op_log_hr = x_new.dln() - x_old.dln();
                mode2.as_mut().unwrap().phydyn_gamma = x_new;
                let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().phydyn_gamma = x_old;
                }
                (43, log_accept, accepted)
            }
            44 => {
                // phydyn.originSlide: multiplicative log-space on phydyn_origin (the origin>rootAge
                // constraint enters ONLY through new_prior=−∞, not the proposal — matching TS).
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let sigma = mode2.as_ref().unwrap().phydyn_slide_sigma.dln().dexp();
                let x_old = mode2.as_ref().unwrap().phydyn_origin;
                let z = sample_normal(rng);
                let x_new = x_old * (sigma * z).dexp();
                let op_log_hr = x_new.dln() - x_old.dln();
                mode2.as_mut().unwrap().phydyn_origin = x_new;
                let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().phydyn_origin = x_old;
                }
                (44, log_accept, accepted)
            }
            45 => {
                // phydyn.NSlide: multiplicative log-space on phydyn_n (only pushed when sample_phydyn_n).
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let sigma = mode2.as_ref().unwrap().phydyn_slide_sigma.dln().dexp();
                let x_old = mode2.as_ref().unwrap().phydyn_n;
                let z = sample_normal(rng);
                let x_new = x_old * (sigma * z).dexp();
                let op_log_hr = x_new.dln() - x_old.dln();
                mode2.as_mut().unwrap().phydyn_n = x_new;
                let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().phydyn_n = x_old;
                }
                (45, log_accept, accepted)
            }
            46 => {
                // epiinf.ReSlide: multiplicative log-space on epiinf_re; σ FIXED (adapt guards !isBurnIn).
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let sigma = mode2.as_ref().unwrap().epiinf_slide_sigma.dln().dexp();
                let x_old = mode2.as_ref().unwrap().epiinf_re;
                let z = sample_normal(rng);
                let x_new = x_old * (sigma * z).dexp();
                let op_log_hr = x_new.dln() - x_old.dln();
                mode2.as_mut().unwrap().epiinf_re = x_new;
                let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().epiinf_re = x_old;
                }
                (46, log_accept, accepted)
            }
            47 => {
                // epiinf.deltaSlide: multiplicative log-space on epiinf_delta (becoming-uninfectious δ).
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let sigma = mode2.as_ref().unwrap().epiinf_slide_sigma.dln().dexp();
                let x_old = mode2.as_ref().unwrap().epiinf_delta;
                let z = sample_normal(rng);
                let x_new = x_old * (sigma * z).dexp();
                let op_log_hr = x_new.dln() - x_old.dln();
                mode2.as_mut().unwrap().epiinf_delta = x_new;
                let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().epiinf_delta = x_old;
                }
                (47, log_accept, accepted)
            }
            48 => {
                // epiinf.sSlide: LOGIT-space (mirrors bdsir arm 40); s∉(0,1) → −∞ WITHOUT a sample_normal draw.
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let s_old = mode2.as_ref().unwrap().epiinf_s;
                if !(s_old > 0.0) || !(s_old < 1.0) {
                    let accept_draw = rng.random().dln();
                    let accepted = accept_draw < f64::NEG_INFINITY;
                    (48, f64::NEG_INFINITY, accepted)
                } else {
                    let sigma = mode2.as_ref().unwrap().epiinf_slide_sigma.dln().dexp();
                    let z = sample_normal(rng);
                    let y = (s_old / (1.0 - s_old)).dln();
                    let y_new = y + sigma * z;
                    let s_new = 1.0 / (1.0 + (-y_new).dexp());
                    let op_log_hr = (s_new * (1.0 - s_new)).dln() - (s_old * (1.0 - s_old)).dln();
                    mode2.as_mut().unwrap().epiinf_s = s_new;
                    let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                    let log_accept = op_log_hr + (new_prior - cur_prior);
                    let accept_draw = rng.random().dln();
                    let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                    if !accepted {
                        mode2.as_mut().unwrap().epiinf_s = s_old;
                    }
                    (48, log_accept, accepted)
                }
            }
            49 => {
                // bdmm.ReSlide: multiplicative log-space over the L·K Re vector — ALWAYS draws the
                // interval-pick (like bdsky arm 35), NO len==1 special-case. σ round-tripped.
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let sigma = mode2.as_ref().unwrap().bdmm_slide_sigma.dln().dexp();
                let len = mode2.as_ref().unwrap().bdmm_re.len();
                let i = ((rng.random() * len as f64).floor() as usize).min(len - 1);
                let old = mode2.as_ref().unwrap().bdmm_re[i];
                let z = sample_normal(rng);
                let new = old * (sigma * z).dexp();
                let op_log_hr = new.dln() - old.dln();
                mode2.as_mut().unwrap().bdmm_re[i] = new;
                let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accepted = rng.random().dln() < log_accept && respects_length_cap(history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().bdmm_re[i] = old;
                }
                (49, log_accept, accepted)
            }
            50 => {
                // bdmm.deltaSlide: multiplicative log-space; len==1 ⇒ i=0 (NO pick draw) else pick.
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let sigma = mode2.as_ref().unwrap().bdmm_slide_sigma.dln().dexp();
                let len = mode2.as_ref().unwrap().bdmm_delta.len();
                let i = if len == 1 { 0 } else { ((rng.random() * len as f64).floor() as usize).min(len - 1) };
                let old = mode2.as_ref().unwrap().bdmm_delta[i];
                let z = sample_normal(rng);
                let new = old * (sigma * z).dexp();
                let op_log_hr = new.dln() - old.dln();
                mode2.as_mut().unwrap().bdmm_delta[i] = new;
                let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accepted = rng.random().dln() < log_accept && respects_length_cap(history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().bdmm_delta[i] = old;
                }
                (50, log_accept, accepted)
            }
            51 => {
                // bdmm.sSlide: LOGIT-space; len==1 ⇒ i=0 else pick; s∉(0,1) ⇒ −∞ WITHOUT a sample_normal.
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let len = mode2.as_ref().unwrap().bdmm_s.len();
                let i = if len == 1 { 0 } else { ((rng.random() * len as f64).floor() as usize).min(len - 1) };
                let s_old = mode2.as_ref().unwrap().bdmm_s[i];
                if !(s_old > 0.0) || !(s_old < 1.0) {
                    let accepted = rng.random().dln() < f64::NEG_INFINITY;
                    (51, f64::NEG_INFINITY, accepted)
                } else {
                    let sigma = mode2.as_ref().unwrap().bdmm_slide_sigma.dln().dexp();
                    let z = sample_normal(rng);
                    let y = (s_old / (1.0 - s_old)).dln();
                    let y_new = y + sigma * z;
                    let s_new = 1.0 / (1.0 + (-y_new).dexp());
                    let op_log_hr = (s_new * (1.0 - s_new)).dln() - (s_old * (1.0 - s_old)).dln();
                    mode2.as_mut().unwrap().bdmm_s[i] = s_new;
                    let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                    let log_accept = op_log_hr + (new_prior - cur_prior);
                    let accepted = rng.random().dln() < log_accept && respects_length_cap(history, &caps);
                    if !accepted {
                        mode2.as_mut().unwrap().bdmm_s[i] = s_old;
                    }
                    (51, log_accept, accepted)
                }
            }
            52 => {
                // bdmm.migSlide (PositiveVectorSlide): σ stored DIRECTLY (NOT log-round-tripped); z=σ·N;
                // new=old·exp(z); op_log_hr=z. Only pushed when n_off>0 (so len>0 here).
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let sigma = mode2.as_ref().unwrap().bdmm_mig_sigma; // NO .dln().dexp()
                let len = mode2.as_ref().unwrap().bdmm_migration.len();
                let i = ((rng.random() * len as f64).floor() as usize).min(len - 1);
                let old = mode2.as_ref().unwrap().bdmm_migration[i];
                let z = sigma * sample_normal(rng);
                let new = old * z.dexp();
                let op_log_hr = z;
                mode2.as_mut().unwrap().bdmm_migration[i] = new;
                let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accepted = rng.random().dln() < log_accept && respects_length_cap(history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().bdmm_migration[i] = old;
                }
                (52, log_accept, accepted)
            }
            53 => {
                // bdmm.originFreqSlide (Dirichlet-RW): reuse block_gibbs::sample_dirichlet + log_dirichlet_density
                // VERBATIM (a hand-rolled Gamma would desync the rng). Non-finite logHR ⇒ self-reject (draws
                // already consumed). op_log_hr = logDir(π_old; α_rev) − logDir(π_new; α_fwd).
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let conc = mode2.as_ref().unwrap().bdmm_origin_freq_conc;
                let pi_old = mode2.as_ref().unwrap().bdmm_origin_freq.clone();
                let alpha_fwd: Vec<f64> = pi_old.iter().map(|p| conc * p).collect();
                let pi_new = crate::block_gibbs::sample_dirichlet(&alpha_fwd, rng);
                let alpha_rev: Vec<f64> = pi_new.iter().map(|p| conc * p).collect();
                let op_log_hr = crate::block_gibbs::log_dirichlet_density(&pi_old, &alpha_rev) - crate::block_gibbs::log_dirichlet_density(&pi_new, &alpha_fwd);
                if !op_log_hr.is_finite() {
                    let accepted = rng.random().dln() < f64::NEG_INFINITY;
                    (53, f64::NEG_INFINITY, accepted)
                } else {
                    mode2.as_mut().unwrap().bdmm_origin_freq = pi_new;
                    let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                    let log_accept = op_log_hr + (new_prior - cur_prior);
                    let accepted = rng.random().dln() < log_accept && respects_length_cap(history, &caps);
                    if !accepted {
                        mode2.as_mut().unwrap().bdmm_origin_freq = pi_old;
                    }
                    (53, log_accept, accepted)
                }
            }
            19 | 20 | 21 | 22 | 23 | 24 => {
                // Mode-2 dated MH structural moves (ts/timetree/moves.ts).  Each: draw the proposal (in
                // the EXACT TS rng order), build proposed node_times (+ rates for upDown), re-derive the
                // branch lengths, then the runner's term-op accept: logHR = op + (newLL − curLL) +
                // (newPrior − curPrior).  newPrior/curPrior = mode2_log_prior (coalescent + strict clock);
                // newLL re-scores the derived lengths (upDown's ×s/÷s cancels only to ULP, so it too is
                // re-derived + re-scored — matching TS which re-derives via deriveBranchLengths).
                let m2 = mode2.as_ref().unwrap().clone();
                let tree_root = m2.root;
                let dir = directed_topology(&history.tree, tree_root);
                let mut m2_new = m2.clone();
                let mut op_log_hr = 0.0f64;
                let mut is_noop = false;
                match axis {
                    19 => {
                        // nodeHeightSlide: candidates = non-root internal nodes (canonical asc). Empty ⇒
                        // no-op (0 propose draws). Else pick m (1 draw), tNew = lo + rng·(hi−lo) (1 draw).
                        let candidates = non_root_internal_nodes(&history.tree, tree_root);
                        if candidates.is_empty() {
                            is_noop = true;
                        } else {
                            let idx = (rng.random() * candidates.len() as f64).floor() as usize;
                            let node_m = candidates[idx];
                            let lo = dir
                                .children
                                .get(&node_m)
                                .unwrap()
                                .iter()
                                .map(|c| *m2.node_times.get(c).unwrap())
                                .fold(f64::NEG_INFINITY, f64::max);
                            let p = *dir.parent.get(&node_m).unwrap();
                            let hi = *m2.node_times.get(&p).unwrap();
                            let t_new = lo + rng.random() * (hi - lo);
                            m2_new.node_times.insert(node_m, t_new);
                            op_log_hr = 0.0;
                        }
                    }
                    20 => {
                        // timesScaling: δ=(rng·2−1)·D (1 draw); scale internal ages ×s; logHR = kUp·δ;
                        // out-of-support (tip-dating) ⇒ −∞.
                        let d = m2.time_log_scale_bound;
                        let delta = (rng.random() * 2.0 - 1.0) * d;
                        let s = delta.dexp();
                        let mut k_up = 0.0f64;
                        for &n in get_tree_nodes(&history.tree).iter() {
                            if degree(n, &history.tree) <= 1 {
                                continue;
                            }
                            let t = *m2.node_times.get(&n).unwrap();
                            m2_new.node_times.insert(n, t * s);
                            k_up += 1.0;
                        }
                        if !time_order_valid(&m2_new.node_times, &dir, tree_root, &history.tree) {
                            op_log_hr = f64::NEG_INFINITY;
                        } else {
                            op_log_hr = k_up * delta;
                        }
                    }
                    21 => {
                        // rootHeightSlide: h = t_root − maxChildAge; if kids empty OR h≤0 ⇒ no-op (NO δ
                        // draw). Else δ=(rng·2−1)·D (1 draw); t_root' = maxChildAge + h·e^δ; logHR = δ.
                        let kids = dir.children.get(&tree_root).cloned().unwrap_or_default();
                        if kids.is_empty() {
                            is_noop = true;
                        } else {
                            let max_child_age = kids
                                .iter()
                                .map(|c| *m2.node_times.get(c).unwrap())
                                .fold(f64::NEG_INFINITY, f64::max);
                            let t_root = *m2.node_times.get(&tree_root).unwrap();
                            let h = t_root - max_child_age;
                            if !(h > 0.0) {
                                is_noop = true;
                            } else {
                                let d = m2.time_log_scale_bound;
                                let delta = (rng.random() * 2.0 - 1.0) * d;
                                m2_new.node_times.insert(tree_root, max_child_age + h * delta.dexp());
                                op_log_hr = delta;
                            }
                        }
                    }
                    22 => {
                        // upDown: δ=(rng·2−1)·D (1 draw); internal ages ×s, ALL rates ÷s;
                        // kDown = 1 (strict) / nRates (UCLN) ⇒ logHR = (kUp − kDown)·δ; out-of-support ⇒ −∞.
                        let d = m2.ud_log_scale_bound;
                        let delta = (rng.random() * 2.0 - 1.0) * d;
                        let s = delta.dexp();
                        let mut k_up = 0.0f64;
                        for &n in get_tree_nodes(&history.tree).iter() {
                            if degree(n, &history.tree) <= 1 {
                                continue;
                            }
                            let t = *m2.node_times.get(&n).unwrap();
                            m2_new.node_times.insert(n, t * s);
                            k_up += 1.0;
                        }
                        if !time_order_valid(&m2_new.node_times, &dir, tree_root, &history.tree) {
                            op_log_hr = f64::NEG_INFINITY;
                        } else {
                            let mut n_rates = 0.0f64;
                            for (_bk, rate) in m2_new.clock_rates.iter_mut() {
                                *rate /= s;
                                n_rates += 1.0;
                            }
                            // κ↓: STRICT clock ⇒ 1 (the shared rate is ONE coordinate); UCLN ⇒ nRates
                            // (each per-branch rate is a free coordinate), so logHR = (kUp − κ↓)·δ.
                            let k_down = if m2.ucln { n_rates } else { 1.0 };
                            op_log_hr = (k_up - k_down) * delta;
                        }
                    }
                    23 => {
                        // clockRateSlide (UCLN): pick a branch (canonical ascending), ρ' = ρ·e^δ,
                        // δ~U(−D,D); Jacobian e^δ ⇒ logHR = δ.  Only that branch length changes.
                        let mut keys: Vec<BranchKey> = m2.clock_rates.keys().copied().collect();
                        keys.sort_unstable();
                        let bk = keys[(rng.random() * keys.len() as f64).floor() as usize];
                        let delta = (rng.random() * 2.0 - 1.0) * m2.clock_rate_log_scale_bound;
                        let cur = *m2.clock_rates.get(&bk).unwrap();
                        m2_new.clock_rates.insert(bk, cur * delta.dexp());
                        op_log_hr = delta;
                    }
                    _ => {
                        // clockRateSwap (UCLN, axis 24): swap two distinct branches' rates (canonical
                        // ascending); symmetric ⇒ logHR = 0 (the exchangeable UCLN rate multiset is
                        // unchanged ⇒ the clock prior cancels; a likelihood-only relocation).  < 2 ⇒ no-op.
                        let mut keys: Vec<BranchKey> = m2.clock_rates.keys().copied().collect();
                        keys.sort_unstable();
                        if keys.len() < 2 {
                            is_noop = true;
                        } else {
                            let i = (rng.random() * keys.len() as f64).floor() as usize;
                            let mut j = (rng.random() * (keys.len() - 1) as f64).floor() as usize;
                            if j >= i {
                                j += 1;
                            }
                            let ri = *m2.clock_rates.get(&keys[i]).unwrap();
                            let rj = *m2.clock_rates.get(&keys[j]).unwrap();
                            m2_new.clock_rates.insert(keys[i], rj);
                            m2_new.clock_rates.insert(keys[j], ri);
                            op_log_hr = 0.0;
                        }
                    }
                }
                if is_noop {
                    // Identity no-op (still an MH op ⇒ still consumes the accept draw): logHR 0, no change.
                    let accept_draw = rng.random().dln();
                    let accepted = accept_draw < 0.0 && respects_length_cap(history, &caps);
                    (axis, 0.0, accepted)
                } else if !op_log_hr.is_finite() {
                    // OUT-OF-SUPPORT (timesScaling axis 20 / upDown axis 22 scaled an internal node BELOW a
                    // fixed dated tip ⇒ time_order_valid failed ⇒ op_log_hr = −∞).  TS short-circuits
                    // (ts/timetree/moves.ts timesScaling:177 / upDown:335) returning the UNCHANGED state with
                    // logHR = −∞, so the runner scores newLL/newPrior on the unchanged history (= current)
                    // ⇒ logAccept = −∞ + 0 + 0 = −∞ and rejects.  The engine must NOT derive the out-of-order
                    // ages here: derive_branch_lengths_into would write a NEGATIVE pendant length (t_child >
                    // t_parent) and engine_likelihood would return NaN (log of a negative TKF92 time), so the
                    // recorded logHR would be NaN — diverging from TS's −∞ (#90C).  State stays unchanged; the
                    // accept draw is still consumed (MH op), and accept_draw < −∞ is always false ⇒ reject.
                    let accept_draw = rng.random().dln();
                    let accepted = accept_draw < op_log_hr && respects_length_cap(history, &caps);
                    (axis, op_log_hr, accepted)
                } else {
                    // cur_prior on the CURRENT state (borrows history.tree immutably) BEFORE the bl write.
                    let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), &m2, &history.tree);
                    // Re-derive the proposed branch lengths into the resident history (disjoint field
                    // borrow: history.tree immut + history.branch_length mut).
                    derive_branch_lengths_into(&m2_new.node_times, &m2_new.clock_rates, &history.tree, tree_root, &mut history.branch_length);
                    let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), &m2_new, &history.tree);
                    let new_ll = engine_likelihood(history, &sub_factor_core(site_omega.as_ref(), branch_omega.as_ref(), branch_site_omega.as_ref(), mutsel_sites.as_ref(), cat.as_ref(), partition.as_ref(), cmixture.as_ref(), q, pi, sub_snap.mix), &indel_factor, obs_table);
                    let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                    let accept_draw = rng.random().dln();
                    let accepted = accept_draw < log_accept && respects_length_cap(history, &caps);
                    if accepted {
                        *cur_ll = new_ll;
                        *mode2 = Some(m2_new);
                    } else {
                        // revert the resident branch lengths to the (unchanged) current state.
                        derive_branch_lengths_into(&m2.node_times, &m2.clock_rates, &history.tree, tree_root, &mut history.branch_length);
                    }
                    (axis, log_accept, accepted)
                }
            }
            56 => {
                // Inc 18 fbd.sampledAncestorToggle: the reversible-jump leaf↔SA flip (topology + ages +
                // observed-internal likelihood).  Its own function (tree/pairwise/seq_len surgery + the full
                // engine_likelihood ΔLL — unlike the tree-prior-only slides).  Consumes the fossil-pick +
                // (sa→leaf) t_p + accept draws internally; returns (56, log_accept, accepted).
                fbd_sa_toggle_move(history, cur_ll, rng, mode2.as_mut().unwrap(), q, pi, *lambda, *mu, *r, sub_snap, site_omega.as_ref(), branch_omega.as_ref(), branch_site_omega.as_ref(), mutsel_sites.as_ref(), cat.as_ref(), partition.as_ref(), cmixture.as_ref(), &indel_factor, caps, obs_table, param_prior_const, *bl_prior_rate)
            }
            57 => {
                // mascot.NeSlide (PositiveVectorSlide): σ stored DIRECTLY (NOT log-round-tripped); z=σ·N;
                // new=old·exp(z); op_log_hr=z.  Tree-prior-only ⇒ ΔLL=0 (mode2_log_prior carries the density).
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let sigma = mode2.as_ref().unwrap().mascot_ne_sigma; // NO .dln().dexp()
                let len = mode2.as_ref().unwrap().mascot_ne.len();
                let i = ((rng.random() * len as f64).floor() as usize).min(len - 1);
                let old = mode2.as_ref().unwrap().mascot_ne[i];
                let z = sigma * sample_normal(rng);
                let new = old * z.dexp();
                let op_log_hr = z;
                mode2.as_mut().unwrap().mascot_ne[i] = new;
                let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accepted = rng.random().dln() < log_accept && respects_length_cap(history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().mascot_ne[i] = old;
                }
                (57, log_accept, accepted)
            }
            58 => {
                // mascot.migSlide (PositiveVectorSlide): identical to arm 57 on the migration vector.  Only
                // pushed when n_off>0 (so len>0 here).
                let cur_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let sigma = mode2.as_ref().unwrap().mascot_mig_sigma; // NO .dln().dexp()
                let len = mode2.as_ref().unwrap().mascot_migration.len();
                let i = ((rng.random() * len as f64).floor() as usize).min(len - 1);
                let old = mode2.as_ref().unwrap().mascot_migration[i];
                let z = sigma * sample_normal(rng);
                let new = old * z.dexp();
                let op_log_hr = z;
                mode2.as_mut().unwrap().mascot_migration[i] = new;
                let new_prior = mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), mode2.as_ref().unwrap(), &history.tree);
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accepted = rng.random().dln() < log_accept && respects_length_cap(history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().mascot_migration[i] = old;
                }
                (58, log_accept, accepted)
            }
            _ => unreachable!("term-op axis must be 2/3/4 (indel), 12/13 (+I/+Γ), 14/15 (GTR exch/freq), 16/17 (GY94 ω/κ), 18-24 (Mode-2 dated coalescent/UCLN), 25 (Yule λ), 27/28 (growth-exp Ne0/g), 29/30 (growth-logistic N0/K), 31/32 (crBD/FBD d/ε), 33 (FBD ψ), 34 (tip-date), 35/36/37 (BDSKY R_e/δ/s), 38/39/40/41 (BDSIR R0/δ/s/N), 42/43/44/45 (PhyDyn R0/γ/origin/N), 46/47/48 (EpiInf R_e/δ/s), 49-53 (BDMM Re/δ/s/mig/originFreq), 56 (FBD SA toggle), 57/58 (MASCO Ne/mig slide), or 88 (MixDom resampleOrdering)"),
        }
    }

    /// The resident branch lengths, sorted by branch key: `(lo, hi, length)`.
    pub fn branch_lengths_sorted(&self) -> Vec<(Node, Node, f64)> {
        let mut fbl: Vec<(Node, Node, f64)> = self
            .history
            .branch_length
            .iter()
            .map(|(&bk, &l)| {
                let (a, b) = parse_branch(bk);
                (a, b, l)
            })
            .collect();
        fbl.sort_unstable_by_key(|&(a, b, _)| (a, b));
        fbl
    }

    /// The current resident TKF92 indel params `[λ, μ, r]` (mutated by the indel-rate slides).
    pub fn current_indel_rates(&self) -> [f64; 3] {
        [self.lambda, self.mu, self.r]
    }
}

/// A REAL multi-move chain (treeScale + branchSlide) run entirely in the Rust engine
/// (one boundary crossing for the whole chain) — a thin `n`-step loop over
/// [`EngineState::step`], so it is trajectory-identical to the resident handle.
/// Returns the per-move `(move_type, logHR, accepted)` trace + final branch lengths.
#[allow(clippy::too_many_arguments)]
pub fn engine_move_chain(
    d: &HistoryData, q_row_major: &[f64], pi: &[f64], lambda: f64, mu: f64, r: f64,
    seed: u32, n: usize, w_tree_scale: f64, w_branch_slide: f64, log_scale_bound: f64,
    bl_prior_rate: Option<f64>, indel: Option<IndelMoveCfg>, w_align_branch: f64, w_align_node: f64,
    w_align_subtree: f64, subtree_expansion_prob: f64, w_prune_graft: f64,
    max_internal_seq_len_ratio: f64, max_seq_length: f64, max_branch_length: f64,
    w_reattach_mtm: f64, reattach_k: usize, pendant_sigma: f64, attach_likelihood: Option<f64>,
    w_nni: f64, w_nnia: f64, realign_only_when_necessary: bool, band_width: f64, minimal_realign_envelope: bool, minimal_env_flank_erode: usize, local_envelope: bool, sub: SubModel, gtr: Option<GtrModel>,
    gy94: Option<Gy94Model>, obs_table: ObsTable, mode2: Option<Mode2State>,
    indel_off: bool,
    mixfrag: Option<crate::mixfrag::MixFragMixture>,
    raser: Option<RaserModel>,
    mutsel: Option<MutSelModel>,
    site_omega: Option<SiteOmegaResident>,
    branch_omega: Option<BranchOmegaResident>,
    branch_site_omega: Option<BranchSiteOmegaResident>,
    mutsel_sites: Option<MutSelSitesResident>,
    cat: Option<CatResident>,
    partition: Option<PartitionResident>,
    cmixture: Option<CMixtureResident>,
    mixdom_term: Option<MixDomResident>,
) -> MoveChainOut {
    let mut s = EngineState::new(d, q_row_major, pi, lambda, mu, r, seed, log_scale_bound, w_tree_scale, w_branch_slide, bl_prior_rate, indel, w_align_branch, w_align_node, w_align_subtree, subtree_expansion_prob, w_prune_graft, max_internal_seq_len_ratio, max_seq_length, max_branch_length, w_reattach_mtm, reattach_k, pendant_sigma, attach_likelihood, w_nni, w_nnia, realign_only_when_necessary, band_width, minimal_realign_envelope, minimal_env_flank_erode, local_envelope, sub, gtr, gy94, obs_table, mode2, indel_off, mixfrag, raser, mutsel, site_omega, branch_omega, branch_site_omega, mutsel_sites, cat, partition, cmixture, mixdom_term);
    let mut trace = Vec::with_capacity(n);
    let mut log_likelihoods = Vec::with_capacity(n);
    let mut log_priors = Vec::with_capacity(n);
    for _ in 0..n {
        let (move_type, log_hr, accepted) = s.step();
        trace.push(MoveTraceRecord { move_type, log_hr, accepted });
        // §P3 inc2 — per-iteration series (TS pushes currentLL/currentPrior EVERY iter, post-move).
        log_likelihoods.push(s.cur_ll);
        log_priors.push(s.log_prior_full());
    }
    let mut final_pairwise: Vec<(Node, Node, Vec<[usize; 2]>)> = s
        .history
        .pairwise
        .iter()
        .map(|(&bk, p)| {
            let (lo, hi) = parse_branch(bk);
            (lo, hi, p.clone())
        })
        .collect();
    final_pairwise.sort_unstable_by_key(|&(a, b, _)| (a, b));
    let final_gtr = s.gtr.as_ref().map(|gm| (gm.exch.clone(), gm.freq.clone()));
    let final_gy94 = s.gy94.as_ref().map(|gy| (gy.omega, gy.kappa));
    let final_raser = s.raser.as_ref().map(|rs| (rs.nu, rs.alpha));
    let final_mutsel = s.mutsel.as_ref().map(|ms| (ms.fitness.clone(), ms.kappa));
    let final_site_omega = s.site_omega.as_ref().map(|so| {
        let mut zm: Vec<(String, usize)> = so.z_map.iter().map(|(k, &v)| (k.clone(), v)).collect();
        zm.sort_unstable();
        (zm, so.weights.clone())
    });
    let final_branch_omega = s.branch_omega.as_ref().map(|bo| bo.grid_omegas.clone());
    let final_branch_site_omega = s.branch_site_omega.as_ref().map(|bs| {
        let mut zm: Vec<(String, usize)> = bs.z_map.iter().map(|(k, &v)| (k.clone(), v)).collect();
        zm.sort_unstable();
        (zm, bs.weights.clone(), [bs.omega0, bs.omega2])
    });
    let final_mutsel_sites = s.mutsel_sites.as_ref().map(|ms| {
        let mut zm: Vec<(String, usize)> = ms.z_map.iter().map(|(k, &v)| (k.clone(), v)).collect();
        zm.sort_unstable();
        let flat: Vec<f64> = ms.profiles.iter().flatten().copied().collect();
        (zm, ms.weights.clone(), flat)
    });
    let final_cat = s.cat.as_ref().map(|cr| {
        let mut zm: Vec<(String, usize)> = cr.z_map.iter().map(|(k, &v)| (k.clone(), v)).collect();
        zm.sort_unstable();
        let flat: Vec<f64> = cr.profiles.iter().flatten().copied().collect();
        (zm, cr.profiles.len(), flat, cr.alpha_z, cr.rho.clone().unwrap_or_default())
    });
    let final_partition = s.partition.as_ref().map(|pr| {
        let freqs_flat: Vec<f64> = pr.freqs.iter().flatten().copied().collect();
        let exch_flat: Vec<f64> = pr.exch.iter().flatten().copied().collect();
        (pr.q.clone(), freqs_flat, exch_flat)
    });
    let final_cmixture = s.cmixture.as_ref().map(|cm| {
        let freqs_flat: Vec<f64> = cm.frequencies.iter().flatten().copied().collect();
        (cm.weights.clone(), freqs_flat, cm.exchangeabilities.clone())
    });
    let mut final_seqs: Vec<(Node, Vec<u32>)> = s.history.seqs.iter().map(|(&n, v)| (n, v.clone())).collect();
    final_seqs.sort_unstable_by_key(|&(n, _)| n);
    let mut final_edges: Vec<[Node; 2]> = s.history.tree.iter().map(|&bk| { let (a, b) = parse_branch(bk); [a, b] }).collect();
    final_edges.sort_unstable();
    let (final_node_times, final_clock_rates, final_ne, final_tree_prior_params) = match &s.mode2 {
        Some(m2) => {
            let mut nt: Vec<(Node, f64)> = m2.node_times.iter().map(|(&n, &t)| (n, t)).collect();
            nt.sort_unstable_by_key(|&(n, _)| n);
            let mut cr: Vec<(Node, Node, f64)> = m2.clock_rates.iter().map(|(&bk, &rate)| { let (lo, hi) = parse_branch(bk); (lo, hi, rate) }).collect();
            cr.sort_unstable_by_key(|&(a, b, _)| (a, b));
            (Some(nt), Some(cr), Some(m2.ne), tree_prior_sampled_params(m2))
        }
        None => (None, None, None, Vec::new()),
    };
    let final_sampled_ancestors = match &s.mode2 {
        Some(m2) => { let mut v: Vec<Node> = m2.sampled_ancestors.iter().copied().collect(); v.sort_unstable(); v }
        None => Vec::new(),
    };
    let final_psi = s.mixdom_term.as_ref().map(|md| {
        let mut rows: Vec<(Node, Node, Vec<u8>)> = md.psi.iter().map(|(&bk, p)| { let (lo, hi) = parse_branch(bk); (lo, hi, p.clone()) }).collect();
        rows.sort_unstable_by_key(|&(a, b, _)| (a, b));
        rows
    });
    let final_mixdom = s.mixdom_term.as_ref().map(|md| {
        let freq: Vec<f64> = md.params.domains.iter().flat_map(|dm| dm.freq.iter().copied()).collect();
        let exch: Vec<f64> = md.params.domains.iter().flat_map(|dm| dm.exch.iter().copied()).collect();
        let indel: Vec<f64> = md.params.domains.iter().flat_map(|dm| [dm.ins_rate, dm.del_rate]).collect();
        (freq, exch, indel, md.params.dom_dist.clone(), md.params.kappa_main)
    });
    let acceptance = crate::runner::summarize_acceptance(&trace);
    MoveChainOut { trace, acceptance, log_likelihoods, log_priors, final_branch_lengths: s.branch_lengths_sorted(), final_indel_rates: [s.lambda, s.mu, s.r], final_pairwise, final_sub_mix: [s.sub.mix.p_inv, s.sub.mix.gamma_alpha], final_gtr, final_gy94, final_raser, final_mutsel, final_site_omega, final_branch_omega, final_branch_site_omega, final_mutsel_sites, final_cat, final_partition, final_cmixture, final_seqs, final_edges, final_node_times, final_clock_rates, final_ne, final_tree_prior_params, final_sampled_ancestors, final_psi, final_mixdom }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draw_categorical_log_convention() {
        // Single cell: always index 0, EXACTLY one rng draw consumed (the G=1 lockstep invariant).
        let mut r = MersenneTwister::new(7);
        assert_eq!(draw_categorical_log(&[0.0], &mut r), 0);
        let mut r2 = MersenneTwister::new(7);
        let _ = r2.random(); // one draw
        // r and r2 must now be at the same stream position (draw_categorical_log consumed exactly one).
        assert_eq!(r.random().to_bits(), r2.random().to_bits());
        // Boundary: subtract-from-u is NON-strict (u<=0). log_w=[ln0.5,ln0.5]; a draw u picks 0 iff u<=0.5.
        // Extreme skew ⇒ (almost) always the heavy cell; check the empirical split matches the weights.
        let lw = [(0.25_f64).ln(), (0.75_f64).ln()];
        let mut rng = MersenneTwister::new(123);
        let mut c0 = 0;
        let n = 20000;
        for _ in 0..n {
            if draw_categorical_log(&lw, &mut rng) == 0 { c0 += 1; }
        }
        let f0 = c0 as f64 / n as f64;
        assert!((f0 - 0.25).abs() < 0.02, "empirical P(cell0)={f0}, expected ~0.25");
    }

    // --- issue #48 / PR #61: logGapProb underflow (port of ts/__tests__/gap-prob-underflow.test.ts) ---

    /// Independent log-space DP over (deletions, insertions, last state) — no 2F1 closed form.
    fn log_gap_dp(logt: &[[f64; 5]; 5], i: usize, j: usize) -> f64 {
        let (x, y, ist, dst) = (ST_M as usize, ST_M as usize, ST_I as usize, ST_D as usize);
        let mut mx = vec![vec![[NEG_INF; 5]; j + 1]; i + 1];
        mx[0][0][x] = 0.0;
        for m in 0..=i {
            for n in 0..=j {
                if m > 0 {
                    mx[m][n][dst] = log_sum_exp(&[x, ist, dst].map(|s| mx[m - 1][n][s] + logt[s][dst]));
                }
                if n > 0 {
                    mx[m][n][ist] = log_sum_exp(&[x, ist, dst].map(|s| mx[m][n - 1][s] + logt[s][ist]));
                }
            }
        }
        log_sum_exp(&[x, ist, dst].map(|s| mx[i][j][s] + logt[s][y]))
    }

    /// Transitions whose linear products underflow: each ~e^-250, so a 3-factor product is ~e^-750 <
    /// f64::MIN_POSITIVE (≈ e^-708), while the gap probability itself is finite.
    fn extreme_logt() -> [[f64; 5]; 5] {
        let mut t = [[NEG_INF; 5]; 5];
        for u in [ST_M as usize, ST_I as usize, ST_D as usize] {
            for v in [ST_M as usize, ST_I as usize, ST_D as usize] {
                t[u][v] = -250.0 - 3.0 * u as f64 - v as f64;
            }
        }
        t[ST_I as usize][ST_I as usize] = -0.01;
        t[ST_D as usize][ST_D as usize] = -0.02;
        t
    }

    fn moderate_logt() -> [[f64; 5]; 5] {
        let lin: [[f64; 5]; 5] = [
            [0.0; 5],
            [0.0, 0.8, 0.1, 0.1, 0.0],
            [0.0, 0.3, 0.5, 0.2, 0.0],
            [0.0, 0.35, 0.15, 0.5, 0.0],
            [0.0; 5],
        ];
        let mut t = [[NEG_INF; 5]; 5];
        for u in [ST_M as usize, ST_I as usize, ST_D as usize] {
            for v in [ST_M as usize, ST_I as usize, ST_D as usize] {
                t[u][v] = lin[u][v].dln();
            }
        }
        t
    }

    #[test]
    fn log_gap_prob_underflow_stays_finite_and_matches_dp() {
        let logt = extreme_logt();
        for (i, j) in [(0usize, 3usize), (3, 0), (1, 1), (2, 5), (5, 2), (4, 4)] {
            let got = log_gap_prob(&logt, ST_M as usize, ST_M as usize, ST_I as usize, ST_D as usize, i, j);
            let want = log_gap_dp(&logt, i, j);
            assert!(want.is_finite(), "DP not finite at ({i},{j})");
            assert!(got.is_finite(), "log_gap_prob not finite at ({i},{j}): {got}");
            assert!((got - want).abs() < 1e-8, "({i},{j}): got {got} want {want}");
        }
    }

    #[test]
    fn log_gap_prob_moderate_matches_dp() {
        let logt = moderate_logt();
        for (i, j) in [(0usize, 0usize), (0, 2), (2, 0), (1, 1), (3, 4)] {
            let got = log_gap_prob(&logt, ST_M as usize, ST_M as usize, ST_I as usize, ST_D as usize, i, j);
            let want = log_gap_dp(&logt, i, j);
            assert!((got - want).abs() < 1e-10, "({i},{j}): got {got} want {want}");
        }
    }

    #[test]
    fn gap_traceback_pdelete_finite_in_underflow() {
        // Mirror initGapTracebackState.pDelete() at (i=3,j=3,current=M) — the underflow regime.
        let logt = extreme_logt();
        let (i, j, current) = (3usize, 3usize, ST_M as usize);
        let ln_or_logt = |st: usize| {
            let lin = logt[st][current].dexp();
            if lin > 0.0 { lin.dln() } else { logt[st][current] }
        };
        let lqd = log_gap_prob(&logt, ST_M as usize, ST_D as usize, ST_I as usize, ST_D as usize, i - 1, j)
            + ln_or_logt(ST_D as usize);
        let lqi = log_gap_prob(&logt, ST_M as usize, ST_I as usize, ST_I as usize, ST_D as usize, i, j - 1)
            + ln_or_logt(ST_I as usize);
        let p = (lqd - log_sum_exp(&[lqd, lqi])).dexp();
        assert!(p.is_finite() && p > 0.0 && p < 1.0, "pDelete not in (0,1): {p}");
    }

    #[test]
    fn most_probable_state_path_ungapped_match() {
        // 3 matched pairs, no gaps: S M M M E.
        let p = most_probable_state_path(&[[0, 0], [1, 1], [2, 2]], 3, 3);
        assert_eq!(p, vec![ST_S, ST_M, ST_M, ST_M, ST_E]);
    }

    #[test]
    fn most_probable_state_path_with_indels() {
        // anc = A - C (len 2 matched at x=0,1 with a descendant insertion between),
        // desc has an insertion (y ahead) then a deletion (x ahead) then a match.
        // pairs [[0,0],[1,2]]: x0<->y0 (M), then y advances to 2 (one I), x to 1 (M).
        // lenX=2, lenY=3.
        let p = most_probable_state_path(&[[0, 0], [1, 2]], 2, 3);
        // S, M(0,0), I(y:1), M(1,2), E
        assert_eq!(p, vec![ST_S, ST_M, ST_I, ST_M, ST_E]);
    }

    #[test]
    fn most_probable_state_path_trailing_del_and_ins() {
        // one match then a trailing deletion (x) and insertion (y).
        let p = most_probable_state_path(&[[0, 0]], 2, 2);
        // S, M, then trailing: y<2 → I, x<2 → D, E
        assert_eq!(p, vec![ST_S, ST_M, ST_I, ST_D, ST_E]);
    }

    /// A tiny two-leaf history under a JC-like reversible Q with identical leaf
    /// residues: logSub must be finite and, at short branch lengths, dominated by
    /// the matched-column mass.  (The bit-parity gate vs TS is the TS test
    /// `engine-logsub-parity`; this is an in-crate smoke.)
    #[test]
    fn engine_log_sub_two_leaf_smoke() {
        // Tree: (A:0.1, B:0.1) R;  nodes A=0, B=1, R=2.  One column, both leaves = 'A' (0).
        let d = HistoryData {
            edges: vec![[0, 2], [1, 2]],
            branch_length: vec![(0, 2, 0.1), (1, 2, 0.1)],
            seq_len: vec![(0, 1), (1, 1), (2, 1)],
            seqs: vec![(0, vec![0]), (1, vec![0])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 2, pairs: vec![[0, 0]] },
                PairwiseData { lo: 1, hi: 2, pairs: vec![[0, 0]] },
            ],
        };
        // JC69 4-state, uniform pi.
        let a = 4usize;
        let mut q = vec![0.0f64; a * a];
        for i in 0..a {
            for j in 0..a {
                q[i * a + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
            }
        }
        let pi = vec![0.25; a];
        let v = engine_log_sub(&d, &q, &pi, &ObsTable::default());
        assert!(v.is_finite(), "logSub not finite: {v}");
        assert!(v < 0.0, "logSub should be negative: {v}");
    }

    /// The whole engine runs a real multi-move MCMC chain NATIVELY — no WASM, no
    /// JS↔WASM boundary at all — the endgame the port is toward.  A 4-leaf ungapped
    /// history under a JC-like Q; `engine_move_chain` (treeScale + branchSlide) for
    /// 200 iterations; assert a genuine trajectory (some accepts AND rejects, both
    /// move types, finite logHR, positive-finite branch lengths).
    #[test]
    fn engine_move_chain_runs_natively() {
        let ung = vec![[0usize, 0], [1, 1], [2, 2]]; // ungapped all-matched, both length 3
        let d = HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![(0, 4, 0.3), (1, 4, 0.4), (2, 5, 0.3), (3, 5, 0.4), (4, 6, 0.2), (5, 6, 0.2)],
            seq_len: vec![(0, 3), (1, 3), (2, 3), (3, 3), (4, 3), (5, 3), (6, 3)],
            seqs: vec![(0, vec![0, 1, 2]), (1, vec![0, 1, 3]), (2, vec![1, 1, 2]), (3, vec![0, 2, 2])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 4, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 4, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 3, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 4, hi: 6, pairs: ung.clone() },
                PairwiseData { lo: 5, hi: 6, pairs: ung },
            ],
        };
        let a = 4usize;
        let mut q = vec![0.0f64; a * a];
        for i in 0..a {
            for j in 0..a {
                q[i * a + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
            }
        }
        let pi = vec![0.25; a];
        let out = engine_move_chain(&d, &q, &pi, 0.05, 0.06, 0.4, 999, 200, 1.0, 1.0, 0.1, None, None, 0.0, 0.0, 0.0, 0.5, 0.0, f64::INFINITY, f64::INFINITY, f64::INFINITY, 0.0, 4, 1.0, None, 0.0, 0.0, true, f64::INFINITY, false, 0, false, SubModel::none(), None, None, ObsTable::default(), None, false, None, None, None, None, None, None, None, None, None, None, None);
        assert_eq!(out.trace.len(), 200);
        let n_acc = out.trace.iter().filter(|t| t.accepted).count();
        assert!(n_acc > 0 && n_acc < 200, "trajectory should accept AND reject (got {n_acc}/200)");
        assert!(out.trace.iter().any(|t| t.move_type == 0), "treeScale never fired");
        assert!(out.trace.iter().any(|t| t.move_type == 1), "branchSlide never fired");
        for &(_, _, l) in &out.final_branch_lengths {
            assert!(l > 0.0 && l.is_finite(), "branch length not positive-finite: {l}");
        }
        println!("native engine chain: 200 moves, {n_acc} accepted");

        // With an Exp(rate) per-branch length prior the chain still runs a valid native
        // trajectory (the prior shortens branches ⇒ a different accept path), and the
        // prior term is exactly `Σ_b [ln(rate) − rate·ℓ_b]`.
        let out_bl = engine_move_chain(&d, &q, &pi, 0.05, 0.06, 0.4, 999, 200, 1.0, 1.0, 0.1, Some(10.0), None, 0.0, 0.0, 0.0, 0.5, 0.0, f64::INFINITY, f64::INFINITY, f64::INFINITY, 0.0, 4, 1.0, None, 0.0, 0.0, true, f64::INFINITY, false, 0, false, SubModel::none(), None, None, ObsTable::default(), None, false, None, None, None, None, None, None, None, None, None, None, None);
        let n_acc_bl = out_bl.trace.iter().filter(|t| t.accepted).count();
        assert!(n_acc_bl > 0 && n_acc_bl < 200, "bl-prior trajectory degenerate ({n_acc_bl}/200)");
        for &(_, _, l) in &out_bl.final_branch_lengths {
            assert!(l > 0.0 && l.is_finite());
        }
        assert!(out_bl.trace.iter().map(|t| t.accepted).ne(out.trace.iter().map(|t| t.accepted)),
            "bl-prior should change the accept trajectory");
    }

    /// The engine also SAMPLES the TKF92 indel parameters natively (`--sample-indel`): three
    /// scalar slides on `[λ,μ,r]` join the selection, `[λ,μ,r]` evolves, and the run stays a
    /// valid trajectory that respects the prior support (λ<μ, r∈(0,1)) at every step.
    #[test]
    fn engine_indel_move_runs_natively() {
        let ung = vec![[0usize, 0], [1, 1], [2, 2]];
        let d = HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![(0, 4, 0.3), (1, 4, 0.4), (2, 5, 0.3), (3, 5, 0.4), (4, 6, 0.2), (5, 6, 0.2)],
            seq_len: vec![(0, 3), (1, 3), (2, 3), (3, 3), (4, 3), (5, 3), (6, 3)],
            seqs: vec![(0, vec![0, 1, 2]), (1, vec![0, 1, 3]), (2, vec![1, 1, 2]), (3, vec![0, 2, 2])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 4, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 4, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 3, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 4, hi: 6, pairs: ung.clone() },
                PairwiseData { lo: 5, hi: 6, pairs: ung },
            ],
        };
        let a = 4usize;
        let mut q = vec![0.0f64; a * a];
        for i in 0..a {
            for j in 0..a {
                q[i * a + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
            }
        }
        let pi = vec![0.25; a];
        let indel = Some(IndelMoveCfg { h: 1.0, w_kappa: 1.0, w_rate: 1.0, w_r: 1.0 });
        // λ<μ start (κ=0.8), so the prior support is satisfied at init.
        let out = engine_move_chain(&d, &q, &pi, 0.08, 0.10, 0.4, 314, 300, 1.0, 1.0, 0.1, None, indel, 0.0, 0.0, 0.0, 0.5, 0.0, f64::INFINITY, f64::INFINITY, f64::INFINITY, 0.0, 4, 1.0, None, 0.0, 0.0, true, f64::INFINITY, false, 0, false, SubModel::none(), None, None, ObsTable::default(), None, false, None, None, None, None, None, None, None, None, None, None, None);
        assert_eq!(out.trace.len(), 300);
        // all five move types are reachable; the three indel axes actually fired.
        for mt in [2u8, 3, 4] {
            assert!(out.trace.iter().any(|t| t.move_type == mt), "indel axis {mt} never fired");
        }
        let n_acc = out.trace.iter().filter(|t| t.accepted).count();
        assert!(n_acc > 0 && n_acc < 300);
        // final [λ,μ,r] respects the prior support (λ<μ i.e. κ∈(0,1); r∈(0,1)); all finite.
        let [lam, mu, r] = out.final_indel_rates;
        assert!(lam > 0.0 && mu > 0.0 && lam < mu, "λ<μ violated: λ={lam} μ={mu}");
        assert!(r > 0.0 && r < 1.0, "r out of (0,1): {r}");
        assert!(log_indel_rates_prior(lam, mu, r, Some(1.0)).is_finite());
        // the params actually moved off the start.
        assert!((lam - 0.08).abs() + (mu - 0.10).abs() + (r - 0.4).abs() > 1e-6, "indel params never moved");
        println!("native indel chain: 300 moves, {n_acc} accepted, final [λ,μ,r]=[{lam:.4},{mu:.4},{r:.4}]");
    }

    /// The alignBranch realign move runs a chain NATIVELY (no WASM): a 4-leaf history,
    /// `w_align_branch=1` only, 150 iterations — all move_type 5, valid trajectory, and each
    /// sampled (u,v) pairwise stays a valid monotone alignment of the fixed sequence lengths.
    #[test]
    fn align_branch_runs_natively() {
        let ung = vec![[0usize, 0], [1, 1], [2, 2]];
        let d = HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![(0, 4, 0.3), (1, 4, 0.4), (2, 5, 0.3), (3, 5, 0.4), (4, 6, 0.2), (5, 6, 0.2)],
            seq_len: vec![(0, 3), (1, 3), (2, 3), (3, 3), (4, 3), (5, 3), (6, 3)],
            seqs: vec![(0, vec![0, 1, 2]), (1, vec![0, 1, 3]), (2, vec![1, 1, 2]), (3, vec![0, 2, 2])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 4, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 4, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 3, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 4, hi: 6, pairs: ung.clone() },
                PairwiseData { lo: 5, hi: 6, pairs: ung },
            ],
        };
        let a = 4usize;
        let mut q = vec![0.0f64; a * a];
        for i in 0..a {
            for j in 0..a {
                q[i * a + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
            }
        }
        let pi = vec![0.25; a];
        // w_align_branch = 1, all other move weights 0 ⇒ every step is alignBranch.
        let out = engine_move_chain(&d, &q, &pi, 0.05, 0.06, 0.4, 424242, 150, 0.0, 0.0, 0.1, None, None, 1.0, 0.0, 0.0, 0.5, 0.0, f64::INFINITY, f64::INFINITY, f64::INFINITY, 0.0, 4, 1.0, None, 0.0, 0.0, true, f64::INFINITY, false, 0, false, SubModel::none(), None, None, ObsTable::default(), None, false, None, None, None, None, None, None, None, None, None, None, None);
        assert_eq!(out.trace.len(), 150);
        assert!(out.trace.iter().all(|t| t.move_type == 5), "not all alignBranch");
        let n_acc = out.trace.iter().filter(|t| t.accepted).count();
        assert!(n_acc > 0, "no alignBranch accepted");
        assert!(out.trace.iter().all(|t| t.log_hr.is_finite() || t.log_hr == f64::NEG_INFINITY));
        println!("native alignBranch chain: 150 moves, {n_acc} accepted");
    }

    /// `state_path_to_pair_align` maps a SMIDE path → (anc,desc) pairs (M pushes + advances
    /// both, I advances desc, D advances anc); the round-trip vs `most_probable_state_path`
    /// recovers the path for a canonical (I-before-D) alignment.
    #[test]
    fn state_path_to_pair_align_roundtrips() {
        // S M I M D M E  (anc: M,_,M,D,M = positions 0,1(desc-only skip),... ) → pairs.
        let path = vec![ST_S, ST_M, ST_I, ST_M, ST_D, ST_M, ST_E];
        let pairs = state_path_to_pair_align(&path);
        // M@(0,0); I@desc1; M@(1,2); D@anc2; M@(3,3): anc positions 0,1,3 ; desc 0,2,3.
        assert_eq!(pairs, vec![[0, 0], [1, 2], [3, 3]]);
    }

    /// `log_history_root_pswm` single-node case (empty tree, root in seqs) is a one-hot
    /// per residue: `row[sym]=0`, else `−∞` — the leaf-after-DeleteBranch profile.
    #[test]
    fn log_history_root_pswm_single_node_one_hot() {
        let d = HistoryData {
            edges: vec![],
            branch_length: vec![],
            seq_len: vec![(5, 3)],
            seqs: vec![(5, vec![2, 0, 3])], // residues D, A, E-ish (indices into A=4)
            pairwise: vec![],
        };
        let pi = vec![0.25; 4];
        let q = vec![0.0; 16];
        let prof = engine_log_history_root_pswm(&d, 5, &q, &pi);
        assert_eq!(prof.len(), 3);
        for (pos, &sym) in [2usize, 0, 3].iter().enumerate() {
            for a in 0..4 {
                if a == sym {
                    assert_eq!(prof[pos][a], 0.0);
                } else {
                    assert_eq!(prof[pos][a], f64::NEG_INFINITY);
                }
            }
        }
        // A node absent from `seqs` in an empty tree ⇒ empty profile.
        assert!(engine_log_history_root_pswm(&d, 9, &q, &pi).is_empty());
    }

    /// `log_indel_rates_prior` matches the closed form `ln(h) − h·λ + ln(λ) − 2·ln(μ)` in
    /// support and is `−∞` outside it (κ=λ/μ ∉ (0,1) or r ∉ (0,1)); `None` ⇒ 0.
    #[test]
    fn log_indel_rates_prior_matches_closed_form() {
        let (lam, mu, r, h): (f64, f64, f64, f64) = (0.08, 0.10, 0.4, 1.5);
        let expect = h.dln() - h * lam + lam.dln() - 2.0 * mu.dln();
        assert!((log_indel_rates_prior(lam, mu, r, Some(h)) - expect).abs() < 1e-13);
        assert_eq!(log_indel_rates_prior(lam, mu, r, None), 0.0);
        assert_eq!(log_indel_rates_prior(0.12, 0.10, r, Some(h)), f64::NEG_INFINITY); // κ>1
        assert_eq!(log_indel_rates_prior(lam, mu, 1.5, Some(h)), f64::NEG_INFINITY);  // r>1
    }

    /// `log_bl_prior` matches the closed form `Σ_b [ln(rate) − rate·ℓ_b]` and rejects
    /// non-positive branch lengths with −∞; `None` contributes exactly 0.
    #[test]
    fn log_bl_prior_matches_closed_form() {
        let d = HistoryData {
            edges: vec![[0, 2], [1, 2]],
            branch_length: vec![(0, 2, 0.3), (1, 2, 0.7)],
            seq_len: vec![(0, 1), (1, 1), (2, 1)],
            seqs: vec![(0, vec![0]), (1, vec![0])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 2, pairs: vec![[0, 0]] },
                PairwiseData { lo: 1, hi: 2, pairs: vec![[0, 0]] },
            ],
        };
        let h = History::from_data(&d);
        let rate: f64 = 2.5;
        let expect = (rate.dln() - rate * 0.3) + (rate.dln() - rate * 0.7);
        assert!((log_bl_prior(&h, Some(rate)) - expect).abs() < 1e-13);
        assert_eq!(log_bl_prior(&h, None), 0.0);
        // A non-positive branch length ⇒ −∞.
        let mut h2 = h;
        let bk = crate::tree::make_branch_key(0, 2);
        h2.branch_length.insert(bk, 0.0);
        assert_eq!(log_bl_prior(&h2, Some(rate)), f64::NEG_INFINITY);
    }

    // ── Heled-Drummond calibration marginals (Inc 10): the coalescent TMRCA/clade-age marginals vs
    //    their analytic closed forms (the comprehension-workflow pins).  These validate the intricate
    //    DP arithmetic against known densities (independent of TS); the chain gate proves bit-identity
    //    to runMCMC. ──
    #[test]
    fn hd_root_marginal_matches_closed_form() {
        // N=2 ⇒ Exp(1/Ne): log(1/Ne) − t/Ne  (d=12).
        let ne: f64 = 1.3;
        for &t in &[0.1f64, 0.7, 2.0, 5.0] {
            let expect = (1.0f64 / ne).ln() - t / ne;
            assert!((coalescent_root_age_marginal_log_density(2, ne, t) - expect).abs() < 0.5e-12, "root N=2 t={t}");
        }
        // N=3 ⇒ log( (3/(2Ne))·(e^{−t/Ne} − e^{−3t/Ne}) )  (d=10).
        let ne3: f64 = 0.8;
        for &t in &[0.05f64, 0.3, 1.0, 2.5, 6.0] {
            let expect = ((3.0 / (2.0 * ne3)) * ((-t / ne3).exp() - (-3.0 * t / ne3).exp())).ln();
            assert!((coalescent_root_age_marginal_log_density(3, ne3, t) - expect).abs() < 0.5e-10, "root N=3 t={t}");
        }
        // N=4: lam=[1,3,6]/Ne, log Σ_k C_k λ_k e^{−λ_k t}  (d=9).
        let ne4: f64 = 1.1;
        for &t in &[0.1f64, 0.5, 1.5, 4.0] {
            let lam = [1.0 / ne4, 3.0 / ne4, 6.0 / ne4];
            let mut s = 0.0;
            for k in 0..3 {
                let mut ck = 1.0;
                for j in 0..3 {
                    if j != k {
                        ck *= lam[j] / (lam[j] - lam[k]);
                    }
                }
                s += ck * lam[k] * (-lam[k] * t).exp();
            }
            let expect = s.ln();
            assert!((coalescent_root_age_marginal_log_density(4, ne4, t) - expect).abs() < 0.5e-9, "root N=4 t={t}");
        }
        // root delegates to the internal core bit-for-bit at cladeSize=N.
        for &n in &[2u32, 3, 4, 6] {
            for &t in &[0.1f64, 0.7, 2.0] {
                assert_eq!(
                    coalescent_root_age_marginal_log_density(n, 0.8, t),
                    coalescent_internal_age_marginal_log_density(n, 0.8, t)
                );
            }
        }
    }

    #[test]
    fn hd_clade_dp_marginal_matches_closed_form() {
        // n=2,m=2 ⇒ Exp(1/Ne).
        let ne: f64 = 1.3;
        for &t in &[0.1f64, 0.7, 2.0, 5.0] {
            let expect = (1.0f64 / ne).ln() - t / ne;
            assert!((coalescent_monophyletic_clade_age_marginal_log_density(2, 2, ne, t) - expect).abs() < 0.5e-12, "dp n=2 m=2 t={t}");
        }
        // n=3,m=2 ⇒ Exp(3/Ne): log(3/Ne) − 3t/Ne  (d=12); genuinely ≠ Exp(1/Ne).
        let ne3: f64 = 0.8;
        for &t in &[0.05f64, 0.3, 1.0, 2.5, 6.0] {
            let expect = (3.0 / ne3).ln() - 3.0 * t / ne3;
            assert!((coalescent_monophyletic_clade_age_marginal_log_density(3, 2, ne3, t) - expect).abs() < 0.5e-12, "dp n=3 m=2 t={t}");
        }
        assert!((coalescent_monophyletic_clade_age_marginal_log_density(3, 2, ne3, 1.0)
            - coalescent_internal_age_marginal_log_density(2, ne3, 1.0)).abs() > 1e-3);
        // n=4,m=2 ⇒ f_t = (3/Ne)e^{−6t/Ne} + (3/(2Ne))e^{−3t/Ne}  (d=11).
        let ne42: f64 = 1.1;
        for &t in &[0.1f64, 0.5, 1.5, 4.0] {
            let expect = ((3.0 / ne42) * (-6.0 * t / ne42).exp() + (3.0 / (2.0 * ne42)) * (-3.0 * t / ne42).exp()).ln();
            assert!((coalescent_monophyletic_clade_age_marginal_log_density(4, 2, ne42, t) - expect).abs() < 0.5e-11, "dp n=4 m=2 t={t}");
        }
        // n=4,m=3 ⇒ f_t = (6/Ne)(e^{−3t/Ne} − e^{−6t/Ne})  (d=11).
        let ne43: f64 = 0.7;
        for &t in &[0.1f64, 0.5, 1.5, 3.0] {
            let expect = ((6.0 / ne43) * ((-3.0 * t / ne43).exp() - (-6.0 * t / ne43).exp())).ln();
            assert!((coalescent_monophyletic_clade_age_marginal_log_density(4, 3, ne43, t) - expect).abs() < 0.5e-11, "dp n=4 m=3 t={t}");
        }
        // m=n ⇒ reduces to the root marginal (different arithmetic ⇒ only ~d=9, NOT bit-identical).
        for &n in &[2u32, 3, 4, 5, 6] {
            for &t in &[0.1f64, 0.6, 1.8, 4.0] {
                assert!((coalescent_monophyletic_clade_age_marginal_log_density(n, n, 0.9, t)
                    - coalescent_root_age_marginal_log_density(n, 0.9, t)).abs() < 0.5e-9, "dp m=n n={n} t={t}");
            }
        }
    }

    /// Integrate-to-1: the marginals are proper densities.  A closed-form-FREE check that also covers
    /// DEEP clades (n=6/m=4, n=7/m=3) the closed-form pins + the cherry chain-gate never reach — the
    /// (a,b) DP recursion + the alternating-sign summation must still yield a density integrating to 1.
    #[test]
    fn hd_marginals_integrate_to_one() {
        let ne: f64 = 0.9;
        let dt: f64 = 0.002;
        let t_max: f64 = 60.0;
        let steps = (t_max / dt) as usize;
        let riemann = |f: &dyn Fn(f64) -> f64| -> f64 {
            let mut s = 0.0;
            for i in 0..steps {
                let t = (i as f64 + 0.5) * dt;
                let lp = f(t);
                if lp.is_finite() {
                    s += lp.exp() * dt;
                }
            }
            s
        };
        for &n in &[2u32, 3, 4, 6] {
            let z = riemann(&|t| coalescent_root_age_marginal_log_density(n, ne, t));
            assert!((z - 1.0).abs() < 0.005, "root integrate N={n}: {z}");
        }
        for &(n, m) in &[(3u32, 2u32), (4, 2), (5, 2), (4, 3), (5, 3), (6, 4), (7, 3)] {
            let z = riemann(&|t| coalescent_monophyletic_clade_age_marginal_log_density(n, m, ne, t));
            assert!((z - 1.0).abs() < 0.005, "dp integrate n={n} m={m}: {z}");
        }
    }

    /// The calibration gamma family uses `calibration_log_gamma` (calibration.ts's `t=x+7.5` Lanczos),
    /// NOT `gamma::log_gamma` (substmodels' `z+g+0.5`).  Validate: (1) correct logΓ at nice shapes;
    /// (2) it GENUINELY diverges from gamma::log_gamma somewhere (else reusing gamma::log_gamma would be
    /// fine and the separate copy is dead) — the adversarial-review canary.
    #[test]
    fn calibration_log_gamma_is_calibration_ts_form() {
        // Analytic logΓ at nice shapes (Lanczos correctness; tolerance absorbs det-vs-native-libm ULP).
        let pins: [(f64, f64); 6] = [
            (1.0, 0.0),
            (2.0, 0.0),
            (3.0, 2.0_f64.ln()),
            (4.0, 6.0_f64.ln()),
            (5.0, 24.0_f64.ln()),
            (0.5, std::f64::consts::PI.sqrt().ln()),
        ];
        for &(x, expect) in &pins {
            assert!((calibration_log_gamma(x) - expect).abs() < 1e-11, "logGamma({x})");
        }
        // The t-grouping (x+7.5 vs z+7.0+0.5) diverges from gamma::log_gamma at full-mantissa shapes
        // (both use the same det-math ln/sin, so any difference is purely the t reassociation).  Scan
        // realistic decimal shapes (step 0.01 = a non-dyadic, full-mantissa increment); this confirms
        // the separate copy is NOT dead — the adversarial-review canary is reachable.
        let mut diverges = false;
        let mut i = 51i64;
        while i < 3000 {
            let x = i as f64 * 0.01;
            if calibration_log_gamma(x) != crate::gamma::log_gamma(x) {
                diverges = true;
                break;
            }
            i += 1;
        }
        assert!(diverges, "calibration_log_gamma must differ from gamma::log_gamma at some shape (the t-grouping canary)");
    }

    /// BDSKY (Inc 11): the L=1 → FBD reduction (10-dp, NOT bit — the interleaved-sum vs product-term
    /// association differs by ~1e-10), interval_of low-closed, and the (Re,δ,s) reparam round-trip.
    #[test]
    fn bdsky_reductions_and_helpers() {
        // C1 — L=1 (empty change-times) reduces to FBD to 10-dp (ρ>0 required — fbd guards ρ>0).
        let internal = [0.5f64, 1.0];
        let serial = [0.3f64];
        let rho = 0.6;
        for &(l, m, p) in &[(1.8f64, 0.6f64, 0.25f64), (1.2, 0.1, 0.5), (2.5, 0.9, 0.4)] {
            for &cond in &[false, true] {
                let bd = bdsky_log_density(&[], &[l], &[m], &[p], rho, &internal, &serial, 2, cond);
                let fb = fbd_log_density(&internal, &serial, 2, l, m, p, rho, cond);
                assert!((bd - fb).abs() < 0.5e-10, "L=1⇒FBD l={l} m={m} p={p} cond={cond}: bd={bd} fb={fb}");
            }
        }
        // C3 — interval_of low-closed (boundary → upper interval), equidistant change-times.
        let ct = equidistant_change_times(2.0, 4);
        assert_eq!(ct, vec![0.5, 1.0, 1.5]);
        assert_eq!(bdsky_interval_of(0.0, &ct), 0);
        assert_eq!(bdsky_interval_of(0.3, &ct), 0);
        assert_eq!(bdsky_interval_of(0.5, &ct), 1); // AT a boundary → upper
        assert_eq!(bdsky_interval_of(1.5, &ct), 3);
        assert_eq!(bdsky_interval_of(2.0, &ct), 3); // rootAge → L−1
        // C4 — reparam round-trip (12-dp): λ/(μ+ψ)=Re, μ+ψ=δ, ψ/(μ+ψ)=s.
        for &(re, delta, s) in &[(2.0f64, 1.0f64, 0.3f64), (0.5, 1.5, 0.1), (1.0, 0.8, 0.5)] {
            let (lam, mm, pp) = lambda_mu_psi_from_re_delta_s(re, delta, s);
            assert!((lam / (mm + pp) - re).abs() < 0.5e-12);
            assert!((mm + pp - delta).abs() < 0.5e-12);
            assert!((pp / (mm + pp) - s).abs() < 0.5e-12);
        }
        // C5 — adversarial guards → −∞ (not NaN): ρ=0 & nExtant>0; ρ=1.5; changeTimes.len≠L−1; ρ=0
        //      pure-serial (nExtant=0) FINITE.
        assert_eq!(bdsky_log_density(&[], &[1.8], &[0.6], &[0.25], 0.0, &internal, &serial, 2, true), f64::NEG_INFINITY);
        assert_eq!(bdsky_log_density(&[], &[1.8], &[0.6], &[0.25], 1.5, &internal, &serial, 2, true), f64::NEG_INFINITY);
        assert_eq!(bdsky_log_density(&[0.5], &[1.8], &[0.6], &[0.25], 0.6, &internal, &serial, 2, true), f64::NEG_INFINITY); // len≠L−1
        // pure-serial ρ=0: 3 serial tips + 2 internal ⇒ N=3, n_internal=2=N−1 (consistent tree shape).
        let pure = bdsky_log_density(&[], &[1.8], &[0.6], &[0.25], 0.0, &internal, &[0.3f64, 0.7, 0.9], 0, true);
        assert!(pure.is_finite(), "ρ=0 pure-serial should be finite: {pure}");
    }

    /// BDSIR (Inc 12): the SIR RK4 solve validated INDEPENDENTLY of the chain gate — I0=0 frozen-S ⇒
    /// constant skyline (== bdsky), an independent from-scratch RK4 collocation cross-check, RK4
    /// self-convergence, λ-monotonicity / R_e cap, and the N≤#tips guard.
    #[test]
    fn bdsir_sir_rk4_reductions() {
        // C1 — I0=0 ⇒ dS≡0 ⇒ S≡N ⇒ λ=β=R0·δ constant ⇒ == the constant-rate skyline (bdsky).  β·N/N is
        //      a ~1e-9 round-trip so this is a TOLERANCE check, NOT 0.00e+0.
        let ct = equidistant_change_times(2.0, 4); // L=4
        let internal = [0.6f64, 1.0];
        let serial = [0.0f64, 0.1, 0.4];
        let (r0, delta, s) = (2.0f64, 1.3f64, 0.3f64);
        let beta = r0 * delta;
        let lam = vec![beta; 4];
        let mu = vec![delta * (1.0 - s); 4];
        let psi = vec![s * delta; 4];
        for &cond in &[false, true] {
            let a = bdsir_log_density(r0, delta, s, 1000.0, 0.0, &ct, &internal, &serial, 0, 0.0, cond, Some(500));
            let b = bdsky_log_density(&ct, &lam, &mu, &psi, 0.0, &internal, &serial, 0, cond);
            assert!((a - b).abs() < 5e-9, "I0=0 ⇒ const skyline cond={cond}: a={a} b={b}");
        }
        // C3 — independent from-scratch RK4 (integrate straight to origin−alpha, 40000 steps, no grid)
        //      vs sir_susceptible_vector (Some(4000)); per-interval |S−ref|/N < 1e-5.
        let n = 200.0f64;
        let origin = 2.0f64;
        let ct5 = equidistant_change_times(origin, 5);
        let s_vec = sir_susceptible_vector(3.0, 1.0, n, 1.0, origin, &ct5, Some(4000)).expect("sir finite");
        let s_forward_at = |t_target: f64| -> f64 {
            let (b, d) = (3.0f64 * 1.0, 1.0f64);
            let steps = 40000usize;
            let h = t_target / steps as f64;
            let (mut s, mut i) = (n - 1.0, 1.0f64);
            let ds = |s: f64, i: f64| -b * s * i / n;
            let di = |s: f64, i: f64| b * s * i / n - d * i;
            for _ in 0..steps {
                let (k1s, k1i) = (ds(s, i), di(s, i));
                let (k2s, k2i) = (ds(s + h / 2.0 * k1s, i + h / 2.0 * k1i), di(s + h / 2.0 * k1s, i + h / 2.0 * k1i));
                let (k3s, k3i) = (ds(s + h / 2.0 * k2s, i + h / 2.0 * k2i), di(s + h / 2.0 * k2s, i + h / 2.0 * k2i));
                let (k4s, k4i) = (ds(s + h * k3s, i + h * k3i), di(s + h * k3s, i + h * k3i));
                s += h / 6.0 * (k1s + 2.0 * k2s + 2.0 * k3s + k4s);
                i += h / 6.0 * (k1i + 2.0 * k2i + 2.0 * k3i + k4i);
            }
            s
        };
        for (idx, &sv) in s_vec.iter().enumerate() {
            let alpha = if idx == 0 { 0.0 } else { ct5[idx - 1] };
            let refv = s_forward_at(origin - alpha);
            assert!(((sv - refv) / n).abs() < 1e-5, "SIR RK4 vs independent ref interval {idx}: {sv} vs {refv}");
        }
        // C4 — RK4 self-convergence (finer vs coarser) < 1e-6/N.
        let a1 = sir_susceptible_vector(3.0, 1.0, n, 1.0, origin, &ct5, Some(1000)).unwrap();
        let a2 = sir_susceptible_vector(3.0, 1.0, n, 1.0, origin, &ct5, Some(4000)).unwrap();
        for k in 0..a1.len() {
            assert!(((a1[k] - a2[k]) / n).abs() < 1e-6, "RK4 self-convergence interval {k}");
        }
        // C5 — λ-monotonicity (one-way S-depletion) + R_e cap (< R0) + λ_i/δ ≈ R0·S_i/N.
        let (lam2, _mu2, _psi2) = bdsir_rates(3.0, 1.0, 0.3, n, 1.0, origin, &ct5, Some(4000)).unwrap();
        for k in 1..lam2.len() {
            assert!(lam2[k] >= lam2[k - 1] - 1e-12, "λ non-decreasing into the past at {k}");
        }
        assert!(lam2[0] < lam2[lam2.len() - 1], "λ[0] < λ[L-1] (R_e declines forward)");
        assert!(lam2[lam2.len() - 1] / 1.0 < 3.0 + 1e-9, "R_e ≤ R0");
        for k in 0..lam2.len() {
            assert!((lam2[k] / 1.0 - 3.0 * s_vec[k] / n).abs() < 1e-9, "λ_i/δ == R0·S_i/N at {k}");
        }
        // C6 — the SIR readout FLOOR fires: a near-complete burnout (high R0 ⇒ final size S_∞≈N·e^{−R0}≪N)
        //      drives the read-out S below 1e-12·N ⇒ sir_susceptible_vector returns None ⇒ bdsir_log_density
        //      −∞ (the forced-reject branch). Exercises engine.rs:2842-2844 (the readout floor Sᵢ>1e-12·N →
        //      None). Fine steps (Some(8000)) avoid a spurious RK4 overshoot so we hit the readout floor, not
        //      the s<0 loop guard.
        let ct_burn = equidistant_change_times(50.0, 3);
        let burn = sir_susceptible_vector(40.0, 1.0, 15.0, 1.0, 50.0, &ct_burn, Some(8000));
        assert!(burn.is_none(), "burnt-out SIR (N=15,R0=40,δ=1,origin=50) must trip the floor → None, got {burn:?}");
        // ...and the density built on it is −∞ (fixed-branch path, non-sampled N; root age 30 = max internal).
        let internal_burn = [10.0f64, 20.0, 30.0];
        let serial_burn = [0.0f64, 5.0, 8.0];
        let dens_burn = bdsir_log_density(40.0, 1.0, 0.3, 15.0, 1.0, &ct_burn, &internal_burn, &serial_burn, 0, 0.0, true, Some(8000));
        assert!(dens_burn == f64::NEG_INFINITY, "burnt-out SIR density must be −∞, got {dens_burn}");
    }

    /// PhyDyn (Inc 13): the SIR-coalescent RK4 + route-A hazard accumulator + density, validated
    /// INDEPENDENTLY of the chain gate — frozen-S analytic (S,I,A), RK4 self-convergence, the density's
    /// frozen-S→exponential-growth-coalescent reduction (R1) + R0=1→constant-Ne (R2), substeps formula,
    /// and the blowup→None floor.
    #[test]
    fn phydyn_sir_coalescent_reductions() {
        // P1 — frozen S (N huge): I(t_fwd)=I0·e^{(β−γ)·t_fwd}, and A(t)=(2β/I0)·(1−e^{−g·t})/g, g=β−γ.
        //      Read via interp_grid on the SAME grids the density uses (RELATIVE error — I spans ~e^{2.6}×).
        let (r0, gamma, i0, origin) = (2.0f64, 1.3f64, 10.0f64, 2.0f64);
        let n = 1e12f64;
        let beta = r0 * gamma;
        let g = beta - gamma; // = γ(R0−1)
        let traj = sir_phydyn_trajectory(r0, gamma, n, i0, origin, 8000).expect("frozen-S traj finite");
        for &tf in &[0.25f64, 0.75, 1.4, 1.95] {
            let i_num = interp_grid(&traj.i_grid, tf, traj.h, traj.m);
            let i_ana = i0 * (g * tf).exp();
            assert!(((i_num - i_ana) / i_ana).abs() < 1e-4, "frozen-S I(t) at {tf}: num={i_num} ana={i_ana}");
            let a_num = interp_grid(&traj.a_grid, tf, traj.h, traj.m);
            let a_ana = (2.0 * beta / i0) * (1.0 - (-g * tf).exp()) / g;
            assert!(((a_num - a_ana) / a_ana).abs() < 1e-4, "frozen-S A(t) at {tf}: num={a_num} ana={a_ana}");
        }
        // P2 — RK4 self-convergence (real N, growing epidemic): 2000 vs 8000 sub-steps agree on (S,I,A).
        let n2 = 500.0f64;
        let t2000 = sir_phydyn_trajectory(3.0, 1.0, n2, 1.0, 2.0, 2000).unwrap();
        let t8000 = sir_phydyn_trajectory(3.0, 1.0, n2, 1.0, 2.0, 8000).unwrap();
        for &tf in &[0.5f64, 1.0, 1.5, 1.9] {
            let s_c = (interp_grid(&t2000.s_grid, tf, t2000.h, t2000.m) - interp_grid(&t8000.s_grid, tf, t8000.h, t8000.m)).abs();
            let i_c = (interp_grid(&t2000.i_grid, tf, t2000.h, t2000.m) - interp_grid(&t8000.i_grid, tf, t8000.h, t8000.m)).abs();
            let a_c = (interp_grid(&t2000.a_grid, tf, t2000.h, t2000.m) - interp_grid(&t8000.a_grid, tf, t8000.h, t8000.m)).abs();
            assert!(s_c / n2 < 1e-6 && i_c / n2 < 1e-6 && a_c < 1e-6, "RK4 self-convergence at {tf}: dS={s_c} dI={i_c} dA={a_c}");
        }
        // Build a 3-leaf ultrametric coalescent tree: leaves {0,1,2} at age 0, node 3 (0,1-coalescence) at
        // 0.5, root 4 at 1.0.  intervals: [0,0.5] k=3, [0.5,1.0] k=2.  origin=2.0 (>rootAge=1.0).
        let mut tree = Tree::default();
        tree.insert(make_branch_key(0, 3));
        tree.insert(make_branch_key(1, 3));
        tree.insert(make_branch_key(2, 4));
        tree.insert(make_branch_key(3, 4));
        let mut node_times = FxHashMap::default();
        node_times.insert(0u32, 0.0f64);
        node_times.insert(1u32, 0.0);
        node_times.insert(2u32, 0.0);
        node_times.insert(3u32, 0.5);
        node_times.insert(4u32, 1.0);
        let (n_leaves, internal_ages, intervals) = coalescent_interval_list(&tree, &node_times);
        assert_eq!(n_leaves, 3);
        // P3 (R1) — frozen S (N→∞) ⇒ the exponential-growth coalescent; Ne0 = I0·e^{g·origin}/(2β)
        //          COMPUTED at t_fwd=origin (the anchoring landmine — NOT I0/(2β)).
        let ne0 = i0 * (g * origin).exp() / (2.0 * beta);
        let ld_growth = growth_coalescent_exp_log_density(&intervals, &internal_ages, n_leaves, ne0, g);
        let ld_phy = phydyn_log_density(r0, gamma, 1e10, i0, origin, &intervals, &internal_ages, n_leaves, 8000);
        assert!((ld_phy - ld_growth).abs() < 1e-6, "R1 frozen-S→growth-exp: phy={ld_phy} growth={ld_growth}");
        // P4 (R2) — R0=1 ⇒ g=0 ⇒ constant Ne = I0/(2β) ⇒ the g=0 growth coalescent (== constant-Ne serial).
        let (r0b, gb) = (1.0f64, 1.5f64);
        let betab = r0b * gb;
        let ne_const = i0 / (2.0 * betab);
        let ld_const = growth_coalescent_exp_log_density(&intervals, &internal_ages, n_leaves, ne_const, 0.0);
        let ld_phy_r2 = phydyn_log_density(r0b, gb, 1e9, i0, origin, &intervals, &internal_ages, n_leaves, 40000);
        assert!((ld_phy_r2 - ld_const).abs() < 1e-5, "R2 R0=1→const-Ne: phy={ld_phy_r2} const={ld_const}");
        // P5 — subStepsFor = max(400, ceil(200·max(1,|g|·origin))): floor 400 for small e-foldings; scales else.
        assert_eq!(phydyn_substeps_for(1.01, 1.0, 0.5), 400); // |g|·origin=0.005 → max(1,·)=1 → 200 → max(400,·)
        assert_eq!(phydyn_substeps_for(3.0, 1.0, 5.0), (200.0f64 * (2.0 * 1.0 * 5.0)).ceil() as usize); // |g|·origin=10 → 2000
        // P6 — the strict I-floor forces None: a burnt-out epidemic (high R0·γ, tiny N, long origin) drives
        //      I below EPS·N mid-integration ⇒ d_a NaN / !finite ⇒ None ⇒ density −∞.
        let burn = sir_phydyn_trajectory(30.0, 2.0, 8.0, 1.0, 40.0, 8000);
        assert!(burn.is_none(), "burnt-out PhyDyn SIR must trip the I-floor → None, got {burn:?}");
        let dburn = phydyn_log_density(30.0, 2.0, 8.0, 1.0, 40.0, &intervals, &internal_ages, n_leaves, 8000);
        assert!(dburn == f64::NEG_INFINITY, "burnt-out PhyDyn density must be −∞, got {dburn}");
    }

    /// EpiInf (Inc 14): the master-equation RK4 (E, logQ) + density, validated INDEPENDENTLY of the chain
    /// gate — the L=1/ρ=0⇒bdsky and ρ=1⇒fbd reductions, RK4 order-4 convergence, the age-0-serial-tip
    /// landmine (finite), and the guards (non-ascending → None; out-of-support → −∞).
    #[test]
    fn epiinf_master_eq_reductions() {
        // A serial dated tree: leaves 0,1,2 at ages 0.1/0.2/0.3, node 3 (0,1-coalescence) at 0.5, root 4 at
        // 0.8. All tips serial (age>0) ⇒ n_extant=0 for any ρ. internal=[0.5,0.8], serial=[0.1,0.2,0.3].
        let mut tree = Tree::default();
        tree.insert(make_branch_key(0, 3));
        tree.insert(make_branch_key(1, 3));
        tree.insert(make_branch_key(2, 4));
        tree.insert(make_branch_key(3, 4));
        let mut nt = FxHashMap::default();
        nt.insert(0u32, 0.1f64);
        nt.insert(1u32, 0.2);
        nt.insert(2u32, 0.3);
        nt.insert(3u32, 0.5);
        nt.insert(4u32, 0.8);
        let (re, delta, s) = (2.0f64, 1.3f64, 0.35f64);
        let (lambda, mu, psi) = lambda_mu_psi_from_re_delta_s(re, delta, s);
        // R1 — L=1, ρ=0 ⇒ the constant-rate BDSKY density (NUMERICAL RK4 vs bdsky's closed form, ~1e-6).
        let (ne0, serial0, internal0) = bdsky_tree_stats(&tree, &nt, 0.0);
        assert_eq!(ne0, 0);
        let epi0 = epiinf_log_density(re, delta, s, 0.0, &internal0, &serial0, ne0, true, Some(300));
        let bd = bdsky_log_density(&[], &[lambda], &[mu], &[psi], 0.0, &internal0, &serial0, ne0, true);
        assert!((epi0 - bd).abs() < 1e-6, "R1 EpiInf(ρ=0) vs bdsky: epi={epi0} bd={bd}");
        // R2 — ρ=1 ⇒ the FBD closed-form density (serial-only, n_extant=0), ~1e-6.
        let (ne1, serial1, internal1) = bdsky_tree_stats(&tree, &nt, 1.0);
        let epi1 = epiinf_log_density(re, delta, s, 1.0, &internal1, &serial1, ne1, true, Some(300));
        let fb = fbd_log_density(&internal1, &serial1, ne1, lambda, mu, psi, 1.0, true);
        assert!((epi1 - fb).abs() < 1e-6, "R2 EpiInf(ρ=1) vs fbd: epi={epi1} fb={fb}");
        // R3 — RK4 order-4 convergence: err(2·sub) ≈ err(sub)/16; check the density stabilises (finer→coarser
        // difference shrinks fast). Use the bdsky closed form as the exact reference.
        let e_coarse = (epiinf_log_density(re, delta, s, 0.0, &internal0, &serial0, ne0, true, Some(25)) - bd).abs();
        let e_fine = (epiinf_log_density(re, delta, s, 0.0, &internal0, &serial0, ne0, true, Some(100)) - bd).abs();
        assert!(e_fine < e_coarse / 100.0 + 1e-12, "RK4 convergence: e_coarse={e_coarse} e_fine={e_fine}");
        // R4 — AGE-0 landmine: the most-recent serial tip at age 0 (ρ=0) ⇒ FINITE (logQ(0)=0, age 0 excluded
        // from the required-age set). If the y>0 guard were y>=0, age 0 would enter the integration.
        let mut nt0 = FxHashMap::default();
        nt0.insert(0u32, 0.0f64);
        nt0.insert(1u32, 0.2);
        nt0.insert(2u32, 0.3);
        nt0.insert(3u32, 0.5);
        nt0.insert(4u32, 0.8);
        let (nea, seriala, internala) = bdsky_tree_stats(&tree, &nt0, 0.0);
        assert_eq!(nea, 0);
        assert!(seriala.iter().any(|&y| y == 0.0), "expected an age-0 serial tip");
        let epia = epiinf_log_density(re, delta, s, 0.0, &internala, &seriala, nea, true, Some(300));
        assert!(epia.is_finite(), "age-0 serial tip must give a FINITE density, got {epia}");
        // R5 — integrate guard: non-ascending required ages ⇒ None.
        assert!(integrate_epiinf_eq(1.0, 1.0, 1.0, 0.5, &[0.5, 0.2], None).is_none(), "non-ascending ages must → None");
        // R6 — out-of-support ⇒ −∞ (Re≤0, s∉(0,1), δ≤0).
        assert_eq!(epiinf_log_density(-1.0, delta, s, 0.0, &internal0, &serial0, ne0, true, Some(100)), f64::NEG_INFINITY);
        assert_eq!(epiinf_log_density(re, delta, 0.0, 0.0, &internal0, &serial0, ne0, true, Some(100)), f64::NEG_INFINITY);
        assert_eq!(epiinf_log_density(re, delta, 1.0, 0.0, &internal0, &serial0, ne0, true, Some(100)), f64::NEG_INFINITY);
        assert_eq!(epiinf_log_density(re, -1.0, s, 0.0, &internal0, &serial0, ne0, true, Some(100)), f64::NEG_INFINITY);
    }

    /// BDMM (Inc 15): the coupled E-system + g-propagator density, validated INDEPENDENTLY of the chain
    /// gate — K=1 ⇒ BDSKY (the load-bearing reduction), the FORWARD/no-transpose migration convention
    /// (asymmetric-migration sensitivity, which K=1 is blind to), and the skyline-mig⇒shared reduction.
    #[test]
    fn bdmm_multitype_reductions() {
        // A serial dated tree: leaves 0,1,2 at ages 0.1/0.2/0.3, node 3 (0,1) at 0.5, root 4 at 0.8.
        let mut tree = Tree::default();
        tree.insert(make_branch_key(0, 3));
        tree.insert(make_branch_key(1, 3));
        tree.insert(make_branch_key(2, 4));
        tree.insert(make_branch_key(3, 4));
        let mut nt = FxHashMap::default();
        nt.insert(0u32, 0.1f64);
        nt.insert(1u32, 0.2);
        nt.insert(2u32, 0.3);
        nt.insert(3u32, 0.5);
        nt.insert(4u32, 0.8);
        // R1 — K=1, empty migration, L=1 ⇒ BDSKY (RK4+Catmull-Rom vs bdsky's closed form, ~1e-8).
        let (re, delta, s) = (2.0f64, 1.3f64, 0.35f64);
        let (lam, mmu, pp) = lambda_mu_psi_from_re_delta_s(re, delta, s);
        let mut ty1: FxHashMap<Node, usize> = FxHashMap::default();
        ty1.insert(0u32, 0);
        ty1.insert(1u32, 0);
        ty1.insert(2u32, 0);
        let bdmm1 = bdmm_log_density_skyline(&tree, &nt, &ty1, 1, &[], &[vec![lam]], &[vec![mmu]], &[vec![pp]], &[], &[0.0], true, None, None, None);
        let (ne0, serial0, internal0) = bdsky_tree_stats(&tree, &nt, 0.0);
        let bd = bdsky_log_density(&[], &[lam], &[mmu], &[pp], 0.0, &internal0, &serial0, ne0, true);
        // ~9e-8 at the default M (RK4 + Catmull-Rom vs bdsky's closed c1/c2 form); it CONVERGES as M grows
        // (numerical, not structural) — the chain gate proves bit-identity vs TS BDMM.
        assert!((bdmm1 - bd).abs() < 1e-6, "R1 BDMM(K=1) vs bdsky: bdmm={bdmm1} bd={bd}");
        let bdmm1_fine = bdmm_log_density_skyline(&tree, &nt, &ty1, 1, &[], &[vec![lam]], &[vec![mmu]], &[vec![pp]], &[], &[0.0], true, None, Some(20000), None);
        assert!((bdmm1_fine - bd).abs() < (bdmm1 - bd).abs(), "R1 must CONVERGE to bdsky as M grows: fine={bdmm1_fine} coarse={bdmm1} bd={bd}");
        // R4 — ASYMMETRIC migration (K=2): density(m01,m10) ≠ density(m10,m01) ⇒ FORWARD/no-transpose.
        // Types split: leaf 0,2 → type 0, leaf 1 → type 1. mig_offdiag = [m01, m10] (row-major skip-diag).
        let mut ty2: FxHashMap<Node, usize> = FxHashMap::default();
        ty2.insert(0u32, 0);
        ty2.insert(1u32, 1);
        ty2.insert(2u32, 0);
        let la2 = vec![vec![lam, lam * 1.3]]; // per-type λ differ so migration matters
        let mu2 = vec![vec![mmu, mmu]];
        let ps2 = vec![vec![pp, pp]];
        let d_fwd = bdmm_log_density_skyline(&tree, &nt, &ty2, 2, &[], &la2, &mu2, &ps2, &[0.3, 0.1], &[0.0, 0.0], true, None, None, None);
        let d_rev = bdmm_log_density_skyline(&tree, &nt, &ty2, 2, &[], &la2, &mu2, &ps2, &[0.1, 0.3], &[0.0, 0.0], true, None, None, None);
        assert!(d_fwd.is_finite() && d_rev.is_finite(), "asymmetric-mig densities must be finite: fwd={d_fwd} rev={d_rev}");
        assert!((d_fwd - d_rev).abs() > 1e-6, "FORWARD migration: density(m01,m10) must differ from its transpose (fwd={d_fwd} rev={d_rev})");
        // R3 — migOffdiagSky = L copies of one G ⇒ byte-identical to the shared-migration path (L=2).
        let ct = equidistant_change_times(0.8, 2); // L=2, one interior change-time
        let la2l = vec![vec![lam, lam * 1.3], vec![lam, lam * 1.3]];
        let mu2l = vec![vec![mmu, mmu], vec![mmu, mmu]];
        let ps2l = vec![vec![pp, pp], vec![pp, pp]];
        let shared = bdmm_log_density_skyline(&tree, &nt, &ty2, 2, &ct, &la2l, &mu2l, &ps2l, &[0.3, 0.1], &[0.0, 0.0], true, None, None, None);
        let sky = bdmm_log_density_skyline(&tree, &nt, &ty2, 2, &ct, &la2l, &mu2l, &ps2l, &[0.3, 0.1], &[0.0, 0.0], true, None, None, Some(&[vec![0.3, 0.1], vec![0.3, 0.1]]));
        assert!(shared == sky, "skyline-mig = L copies of one G must be byte-identical to shared: shared={shared} sky={sky}");
    }

    /// BDMM (Inc 15): a leaf missing from `type_of` PANICS (matches the TS `throw` on a missing annotation —
    /// an invalid history, NOT a −∞ reject). The gate always supplies a TOTAL leaf-type map; this pins the
    /// negative path.
    #[test]
    #[should_panic(expected = "no type")]
    fn bdmm_leaf_missing_type_panics() {
        let mut tree = Tree::default();
        tree.insert(make_branch_key(0, 3));
        tree.insert(make_branch_key(1, 3));
        tree.insert(make_branch_key(2, 4));
        tree.insert(make_branch_key(3, 4));
        let mut nt = FxHashMap::default();
        nt.insert(0u32, 0.1f64);
        nt.insert(1u32, 0.2);
        nt.insert(2u32, 0.3);
        nt.insert(3u32, 0.5);
        nt.insert(4u32, 0.8);
        let mut ty: FxHashMap<Node, usize> = FxHashMap::default();
        ty.insert(0u32, 0);
        ty.insert(1u32, 1);
        // leaf 2 deliberately omitted ⇒ PANIC.
        let (lam, mmu, pp) = lambda_mu_psi_from_re_delta_s(2.0, 1.3, 0.35);
        let la = vec![vec![lam, lam]];
        let mu = vec![vec![mmu, mmu]];
        let ps = vec![vec![pp, pp]];
        let _ = bdmm_log_density_skyline(&tree, &nt, &ty, 2, &[], &la, &mu, &ps, &[0.3, 0.1], &[0.0, 0.0], true, None, None, None);
    }

    /// Inc 16 groundwork: `time_valid_edges` (dated attachment-candidate enumeration + canonical
    /// BranchKey order) + `bfs_node_depths` (the reach filter's hop distances), vs the TS semantics.
    #[test]
    fn time_valid_edges_and_bfs() {
        let mut tree = Tree::default();
        tree.insert(make_branch_key(0, 3));
        tree.insert(make_branch_key(1, 3));
        tree.insert(make_branch_key(2, 4));
        tree.insert(make_branch_key(3, 4));
        let mut nt = FxHashMap::default();
        nt.insert(0u32, 0.1f64);
        nt.insert(1u32, 0.2);
        nt.insert(2u32, 0.3);
        nt.insert(3u32, 0.5);
        nt.insert(4u32, 0.8);
        // x_age = 0.15: every edge's parent age exceeds max(0.15, child age) ⇒ all 4 edges valid.
        let e = time_valid_edges(&tree, &nt, 4, 0.15);
        assert_eq!(e.len(), 4);
        let keys: Vec<BranchKey> = e.iter().map(|te| te.edge).collect();
        let mut sorted = keys.clone();
        sorted.sort_unstable();
        assert_eq!(keys, sorted, "time_valid_edges must be ascending-BranchKey");
        assert_eq!(e[0].edge, make_branch_key(0, 3));
        let e03 = e.iter().find(|te| te.edge == make_branch_key(0, 3)).unwrap();
        assert!((e03.window_lo - 0.15).abs() < 1e-15 && (e03.window_hi - 0.5).abs() < 1e-15);
        let e34 = e.iter().find(|te| te.edge == make_branch_key(3, 4)).unwrap();
        assert!((e34.window_lo - 0.5).abs() < 1e-15 && (e34.window_hi - 0.8).abs() < 1e-15);
        // x_age = 0.6 excludes edges whose parent age ≤ 0.6: only (2,4) and (3,4) survive.
        let e2 = time_valid_edges(&tree, &nt, 4, 0.6);
        assert_eq!(e2.len(), 2);
        assert!(e2.iter().all(|te| te.edge == make_branch_key(2, 4) || te.edge == make_branch_key(3, 4)));
        // BFS hop-depths from node 3: {3:0, 0:1, 1:1, 4:1, 2:2}.
        let d = bfs_node_depths(&tree, 3);
        assert_eq!(d[&3u32], 0.0);
        assert_eq!(d[&0u32], 1.0);
        assert_eq!(d[&1u32], 1.0);
        assert_eq!(d[&4u32], 1.0);
        assert_eq!(d[&2u32], 2.0);
    }
}
