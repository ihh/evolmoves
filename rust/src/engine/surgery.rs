//! History surgery: delete/add/split/merge branches, pairwise composition, degree-2 suppression, `history_to_data`.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

/// Port of `ts/hmm.ts StatePathToPairAlign`: a SMIDE state path → the (ancestor→descendant)
/// pairwise pairs `[[ancPos, descPos]]` (M pushes a pair + advances both, I advances descendant,
/// D advances ancestor; S/E skipped).
pub(crate) fn state_path_to_pair_align(path: &[u8]) -> Vec<[usize; 2]> {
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
pub(crate) fn delete_branch(h: &History, u: Node, v: Node) -> (History, History, f64) {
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


/// Store an (m→x)-oriented alignment canonically: as-is if `m < x` (m = lo), else transpose.
pub(crate) fn canonicalize_pairs(m: Node, x: Node, oriented: Vec<[usize; 2]>) -> Vec<[usize; 2]> {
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
pub(crate) fn add_branch(m: Node, x: Node, hm: &History, hx: &History, tmx: f64, amx_oriented: Vec<[usize; 2]>) -> History {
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
pub(crate) fn split_branch(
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
pub(crate) fn compose_pairwise(a_lm: &[[usize; 2]], a_mn: &[[usize; 2]]) -> Vec<[usize; 2]> {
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

/// Serialize a bare `History` back to `HistoryData` (the inverse of `History::from_data`), with every
/// vector canonically sorted (edges/branch_length/pairwise by (lo,hi); seq_len/seqs by node id) so the
/// native `-o` Stockholm stays deterministic.  Node ids are preserved by construction (suppression drops
/// only the eliminated node) ⇒ the caller's `node_names` Vec (id-indexed) stays valid untouched.
pub(crate) fn history_to_data(h: &History) -> HistoryData {
    let mut edges: Vec<[Node; 2]> = h.tree.iter().map(|&bk| { let (a, b) = parse_branch(bk); [a, b] }).collect();
    edges.sort_unstable();
    let mut branch_length: Vec<(Node, Node, f64)> = h.branch_length.iter()
        .map(|(&bk, &l)| { let (a, b) = parse_branch(bk); (a, b, l) }).collect();
    branch_length.sort_unstable_by_key(|&(a, b, _)| (a, b));
    let mut seq_len: Vec<(Node, usize)> = h.seq_len.iter().map(|(&n, &l)| (n, l)).collect();
    seq_len.sort_unstable_by_key(|&(n, _)| n);
    let mut seqs: Vec<(Node, Vec<u32>)> = h.seqs.iter().map(|(&n, s)| (n, s.clone())).collect();
    seqs.sort_unstable_by_key(|(n, _)| *n);
    let mut pairwise: Vec<PairwiseData> = h.pairwise.iter()
        .map(|(&bk, p)| { let (lo, hi) = parse_branch(bk); PairwiseData { lo, hi, pairs: p.clone() } }).collect();
    pairwise.sort_unstable_by_key(|p| (p.lo, p.hi));
    HistoryData { edges, branch_length, seq_len, seqs, pairwise }
}

/// Port of `ts/history.ts suppressDegree2Nodes` (called by `assembleInitialHistory` for Mode-1 only,
/// `if (!opts.timeTree)`): collapse every degree-2 node — notably the inserted rooted-binary root —
/// by merging its two incident branches (`merge_branches`), looping to fixpoint, yielding the unrooted
/// (degree-3) topology.  Picks the lowest-id degree-2 node each pass (TS `GetTreeNodes` ascending-id
/// order) so a CHAIN's branch-length float-sum reassociates identically to TS (single-root case is
/// order-free).  Node ids preserved (only the merged-out node's id vanishes).  CALLERS MUST gate this
/// on `!time_tree` — a dated Mode-2 degree-2 root is a meaningful MRCA and must NOT be suppressed.
pub fn suppress_degree2_nodes(d: &HistoryData) -> HistoryData {
    let mut cur = History::from_data(d);
    loop {
        let mut nodes: Vec<Node> = get_tree_nodes(&cur.tree).into_iter().collect();
        nodes.sort_unstable(); // ascending node-id, matches TS GetTreeNodes
        let mut found: Option<(Node, Node, Node)> = None;
        for node in nodes {
            let mut nbrs: Vec<Node> = Vec::new();
            for &bk in cur.tree.iter() {
                let (u, v) = parse_branch(bk);
                if u == node { nbrs.push(v); } else if v == node { nbrs.push(u); }
            }
            if nbrs.len() == 2 {
                // Neighbour order is irrelevant: (a_lm∘a_mn)ᵀ = a_nm∘a_ml and add_branch canonicalizes,
                // so merge_branches(nbrs[0], node, nbrs[1]) lands byte-identical either way.
                found = Some((nbrs[0], node, nbrs[1]));
                break;
            }
        }
        match found {
            None => return history_to_data(&cur),
            Some((l, m, n)) => cur = merge_branches(l, m, n, &cur),
        }
    }
}

/// Port of `ts/history.ts MergeBranches`: drop the degree-2 node `m`, joining `(l,m)` + `(m,n)`
/// into `(l,n)` (summed length, composed alignment `a_lm ∘ a_mn`).  Node ids preserved (only `m`
/// removed).  Returns the merged history.
pub(crate) fn merge_branches(l: Node, m: Node, n: Node, history: &History) -> History {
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
pub(crate) fn compose_smide_state_paths(x_path: &[u8], y_path: &[u8]) -> Vec<u8> {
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
