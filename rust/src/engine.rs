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

use crate::felsenstein::FelsensteinParams;
use crate::felsenstein_probspace::{
    column_log_prob_probspace, FelsensteinProbspaceScratch, ProbspaceBranchMatrices,
};
use crate::matexp::ReversibleExp;
use crate::tree::{
    anc, canonical_root, desc, directed_topology, get_tree_nodes, make_branch_key, parse_branch,
    postorder, BranchKey, Directed, Node, Tree,
};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::Deserialize;
use std::collections::VecDeque;

// SMIDE states — match `ts` `SmideStateIndex` / `envelope.rs` `STATE_*`.
const ST_S: u8 = 0;
const ST_M: u8 = 1;
const ST_I: u8 = 2;
const ST_D: u8 = 3;
const ST_E: u8 = 4;

/// Serialized History from the TS loader.  `pairwise` is oriented
/// ancestor→descendant with `pairs[k] = [ancPos, descPos]` sorted by `ancPos` —
/// exactly what `most_probable_state_path` consumes (`history.pairwise.get(Anc,
/// Desc).getPairs()` on the TS side).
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
    /// Per branch: ancestor, descendant, `[[ancPos, descPos]]` sorted by ancPos.
    pub pairwise: Vec<PairwiseData>,
}

#[derive(Deserialize)]
pub struct PairwiseData {
    pub anc: Node,
    pub desc: Node,
    pub pairs: Vec<[usize; 2]>,
}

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
            pairwise.insert(make_branch_key(p.anc, p.desc), p.pairs.clone());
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
        let (i, j) = parse_branch(bk);
        let m = anc(i, j, dir);
        let n = desc(i, j, dir);
        let pairs: &[[usize; 2]] = h.pairwise.get(&bk).map(|v| v.as_slice()).unwrap_or(&[]);
        let lx = *h.seq_len.get(&m).unwrap_or(&0);
        let ly = *h.seq_len.get(&n).unwrap_or(&0);
        state_path.insert(n, most_probable_state_path(pairs, lx, ly));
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
pub fn engine_log_sub(d: &HistoryData, q_row_major: &[f64], pi: &[f64]) -> f64 {
    let h = History::from_data(d);
    if h.tree.is_empty() {
        return 0.0;
    }
    let a = pi.len();
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = postorder(&h.tree, root);
    let msa = build_msa(&h, root, &dir, &post);
    let n_nodes = (get_tree_nodes(&h.tree).into_iter().max().unwrap() as usize) + 1;

    // FelsensteinParams for a single class (block_size = A), no IUPAC table
    // (canonical residues ⇒ legacy obs→{obs} block replication).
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
    let log_pi: Vec<f64> = pi.iter().map(|&p| p.ln()).collect();
    let params = FelsensteinParams {
        alphabet_size: a,
        block_size: a,
        postorder: post,
        children_of,
        log_branch_matrix_per_child: log_branch,
        log_pi,
        n_nodes,
        obs_to_aug_offsets: vec![],
        obs_to_aug_flat: vec![],
    };
    let branch = ProbspaceBranchMatrices::from_params(&params);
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

#[cfg(test)]
mod tests {
    use super::*;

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
                PairwiseData { anc: 2, desc: 0, pairs: vec![[0, 0]] },
                PairwiseData { anc: 2, desc: 1, pairs: vec![[0, 0]] },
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
        let v = engine_log_sub(&d, &q, &pi);
        assert!(v.is_finite(), "logSub not finite: {v}");
        assert!(v < 0.0, "logSub should be negative: {v}");
    }
}
