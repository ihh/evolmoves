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

// ============================================================================
// ★★ W12 port of the surgery half of `ts/__tests__/history.test.ts`
// (`DeleteBranch` / `AddBranch` / `SplitBranch` / `MergeBranches`).
//
// ✔ MEASURED 2026-12-01: `surgery.rs` has **no `#[cfg(test)]` module at all**, and all four
// primitives have **ZERO test callers** — every one of their 20+ callers is production
// (`topology/moves.rs`, `topology/regraft.rs`, `topology/carried_clv.rs`, `align/moves.rs`).
//
// ⛔ These are the lowest-level structural operations in the engine: EVERY topology move and every
// realign move rebuilds its proposed history through them. A corruption here — a dropped pairwise
// alignment, a mis-oriented pair list, a seq_len left behind on the wrong side — does not crash. It
// produces a history that still scores, still writes, and is quietly wrong.
//
// ★ The tests are ROUND-TRIPS rather than value pins, because that is what these functions actually
// promise: `delete`+`add` and `split`+`merge` are inverse pairs, and an inverse pair is checkable
// without a reference implementation. `history_eq_bits` (the carried-CLV overlay guard's own
// comparator) is the equality, so the check is field-for-field and bit-level, not structural-only.
// ============================================================================
#[cfg(test)]
mod surgery_roundtrip_tests {
    use super::*;

    /// Field-for-field, BIT-level `History` equality.
    ///
    /// ⚠ Written here rather than reusing `topology::history_eq_bits`, which is
    /// `#[cfg(debug_assertions)]` and so does not exist in a release test build — the build these
    /// tests run in. ★ An independent comparator is the better choice anyway: reusing the production
    /// one would make a bug in IT invisible to the round trips below.
    fn eq_bits(a: &History, b: &History) -> bool {
        if a.tree != b.tree || a.seq_len != b.seq_len || a.seqs != b.seqs {
            return false;
        }
        if a.branch_length.len() != b.branch_length.len() {
            return false;
        }
        for (k, v) in &a.branch_length {
            // ⛔ `to_bits`, not `==`: ±0.0 compare equal and NaN compares unequal to itself, so a
            //    float map compared with `==` is neither reflexive nor sign-aware.
            match b.branch_length.get(k) {
                Some(w) if w.to_bits() == v.to_bits() => {}
                _ => return false,
            }
        }
        if a.pairwise.len() != b.pairwise.len() {
            return false;
        }
        for (k, v) in &a.pairwise {
            match b.pairwise.get(k) {
                Some(w) if w == v => {}
                _ => return false,
            }
        }
        true
    }

    /// As [`eq_bits`], but branch lengths may differ by a few ULP — for the split/merge round trip,
    /// where the restored length is a SUM of the two halves and so cannot be bit-exact in general.
    /// Everything structural stays bitwise.
    fn eq_bits_lengths_approx(a: &History, b: &History) -> bool {
        if a.tree != b.tree || a.seq_len != b.seq_len || a.seqs != b.seqs {
            return false;
        }
        if a.pairwise.len() != b.pairwise.len() {
            return false;
        }
        for (k, v) in &a.pairwise {
            match b.pairwise.get(k) {
                Some(w) if w == v => {}
                _ => return false,
            }
        }
        if a.branch_length.len() != b.branch_length.len() {
            return false;
        }
        for (k, v) in &a.branch_length {
            match b.branch_length.get(k) {
                // 8 ULP of the larger magnitude — tight enough that a WRONG length (an average, a
                // dropped half) is still caught by orders of magnitude.
                Some(w) if (w - v).abs() <= 8.0 * f64::EPSILON * v.abs().max(w.abs()).max(1e-300) => {}
                _ => return false,
            }
        }
        true
    }

    /// `History` → `HistoryData`, for the entry points that take the serialized form.
    fn to_data(h: &History) -> HistoryData {
        let mut edges: Vec<[Node; 2]> = h.tree.iter().map(|&bk| { let (a, b) = parse_branch(bk); [a, b] }).collect();
        edges.sort_unstable();
        let mut branch_length: Vec<(Node, Node, f64)> =
            h.branch_length.iter().map(|(&bk, &l)| { let (a, b) = parse_branch(bk); (a, b, l) }).collect();
        branch_length.sort_by_key(|&(a, b, _)| (a, b));
        let mut seq_len: Vec<(Node, usize)> = h.seq_len.iter().map(|(&n, &l)| (n, l)).collect();
        seq_len.sort_unstable();
        let mut seqs: Vec<(Node, Vec<u32>)> = h.seqs.iter().map(|(&n, s)| (n, s.clone())).collect();
        seqs.sort_by_key(|p| p.0);
        let mut pairwise: Vec<PairwiseData> = h
            .pairwise
            .iter()
            .map(|(&bk, pairs)| { let (lo, hi) = parse_branch(bk); PairwiseData { lo, hi, pairs: pairs.clone() } })
            .collect();
        pairwise.sort_by_key(|p| (p.lo, p.hi));
        HistoryData { edges, branch_length, seq_len, seqs, pairwise }
    }

    /// A 4-leaf two-cherry history with a REAL gap: leaf 1 is one residue shorter, so the pairwise
    /// alignments are not all the identity and a dropped/mis-oriented pair list is detectable.
    ///
    /// ⛔ Gapped is load-bearing. With every pairwise an identity map, transposing an orientation or
    /// composing in the wrong order is INVISIBLE — the round trips would pass against a broken
    /// `oriented_pairs`.
    fn fixture() -> History {
        let full = vec![[0usize, 0], [1, 1], [2, 2], [3, 3]];
        // ⚠ Canonical storage is "[lo_pos, hi_pos]" with lo = 1 (the leaf, 3 residues) and hi = 4
        //    (4 residues), so the leaf positions must be 0..2 and node 4 position 2 is the unmatched
        //    one (a deletion on that branch). My first version wrote "[3, 2]", putting the leaf at a
        //    position it does not have — and the delete/add round trip PASSED on it, because these
        //    primitives move pair lists without validating their ranges. The split/merge round trip
        //    is what caught it.
        let gapped = vec![[0usize, 0], [1, 1], [2, 3]];
        History::from_data(&HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![
                (0, 4, 0.31), (1, 4, 0.42), (2, 5, 0.27), (3, 5, 0.55), (4, 6, 0.19), (5, 6, 0.23),
            ],
            seq_len: vec![(0, 4), (1, 3), (2, 4), (3, 4), (4, 4), (5, 4), (6, 4)],
            seqs: vec![
                (0, vec![0, 1, 2, 3]), (1, vec![0, 1, 3]), (2, vec![1, 1, 2, 3]), (3, vec![0, 2, 2, 3]),
            ],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 4, pairs: full.clone() },
                PairwiseData { lo: 1, hi: 4, pairs: gapped },
                PairwiseData { lo: 2, hi: 5, pairs: full.clone() },
                PairwiseData { lo: 3, hi: 5, pairs: full.clone() },
                PairwiseData { lo: 4, hi: 6, pairs: full.clone() },
                PairwiseData { lo: 5, hi: 6, pairs: full },
            ],
        })
    }

    /// **TS blocks: `DeleteBranch` + `AddBranch`.**
    ///
    /// ★ `add_branch(delete_branch(h))` must reconstruct `h` BIT-FOR-BIT. That single property
    /// subsumes the TS pair's separate structural checks: it fails if the split puts a node on the
    /// wrong side, if a branch length or seq_len is dropped, if a pairwise alignment is lost, or if
    /// the re-attach stores the pair list in the wrong orientation.
    #[test]
    fn deleting_a_branch_and_adding_it_back_reconstructs_the_history_bit_for_bit() {
        let h = fixture();
        let mut keys: Vec<BranchKey> = h.tree.iter().copied().collect();
        keys.sort_unstable(); // canonical enumeration

        let mut checked = 0usize;
        for bk in keys {
            let (u, v) = parse_branch(bk);
            let (hm, hx, ell) = delete_branch(&h, u, v);

            // The split must PARTITION the nodes — no node in both, none lost.
            let nm: std::collections::BTreeSet<Node> = get_tree_nodes(&hm.tree).into_iter().collect();
            let nx: std::collections::BTreeSet<Node> = get_tree_nodes(&hx.tree).into_iter().collect();
            assert!(nm.is_disjoint(&nx), "edge ({u},{v}): a node is on BOTH sides of the split");
            assert!(nm.contains(&u) || hm.seq_len.contains_key(&u), "edge ({u},{v}): u is not on the u side");
            assert!(nx.contains(&v) || hx.seq_len.contains_key(&v), "edge ({u},{v}): v is not on the v side");
            assert!((ell - h.branch_length[&bk]).abs() < 1e-15, "edge ({u},{v}): wrong length returned");
            // The deleted edge must be gone from BOTH sides.
            assert!(!hm.tree.contains(&bk) && !hx.tree.contains(&bk), "edge ({u},{v}) survived the delete");

            // …and adding it back must restore the original exactly.
            let a_uv = oriented_pairs(&h, bk, u); // u→v, the orientation `add_branch` expects
            let back = add_branch(u, v, &hm, &hx, ell, a_uv);
            assert!(
                eq_bits(&back, &h),
                "edge ({u},{v}): delete-then-add did NOT reconstruct the history — a structural field \
                 was dropped, mis-oriented or left on the wrong side"
            );
            checked += 1;
        }
        // ⛔ NON-VACUITY: all six edges must have been exercised, including the gapped one.
        assert_eq!(checked, 6, "only {checked} edges round-tripped");
    }

    /// **TS blocks: `SplitBranch` + `MergeBranches`.**
    ///
    /// ★ Inserting a degree-2 node on an edge and then merging it away must restore the original —
    /// the property the Mode-2 `insertBinaryRoot` / `suppressDegree2Nodes` pair relies on, and the one
    /// that makes `compose_pairwise` the correct inverse of the two-way split.
    ///
    /// ⚠ The composed length `tlm + tmn` must equal the original, so the split is taken at a
    /// non-midpoint fraction — a 0.5/0.5 split would pass against a `merge` that averaged instead of
    /// summing.
    #[test]
    fn splitting_an_edge_and_merging_the_new_node_away_restores_the_history() {
        let h = fixture();
        let fresh: Node = 99; // a node id not in the fixture
        let mut keys: Vec<BranchKey> = h.tree.iter().copied().collect();
        keys.sort_unstable();

        let mut checked = 0usize;
        for bk in keys {
            let (l, n) = parse_branch(bk);
            let ell = h.branch_length[&bk];
            let a_ln = oriented_pairs(&h, bk, l); // l→n
            // The new node carries the SAME residue set as `l`'s side of the alignment, so `l→m` is
            // the identity on `l`'s positions and `m→n` is the original `l→n` map.
            let lm_len = h.seq_len[&l];
            let a_lm: Vec<[usize; 2]> = (0..lm_len).map(|i| [i, i]).collect();
            // ⚠ A 0.3/0.7 split, NOT 0.5/0.5: an equal split would pass against a merge that averaged.
            //
            // ⛔ **The length half of this round trip CANNOT be bit-exact, and that is arithmetic, not
            //    a defect.** `merge_branches` restores the length as `tlm + tmn`, so bit-equality to
            //    `ell` would require `0.3·ell + 0.7·ell == ell` in f64 — ✔ measured TRUE for five of
            //    the six fixture lengths and FALSE for 0.19. I asserted it bitwise first and it failed
            //    on exactly that edge. ⇒ lengths are compared to within a few ULP, everything else
            //    (tree, seq_len, seqs, every pairwise list) stays BITWISE.
            let (tlm, tmn) = (0.3 * ell, 0.7 * ell);

            let split = split_branch(l, fresh, n, &h, tlm, tmn, lm_len, a_lm, a_ln);
            assert!(split.tree.contains(&make_branch_key(l, fresh)), "edge ({l},{n}): (l,m) missing");
            assert!(split.tree.contains(&make_branch_key(fresh, n)), "edge ({l},{n}): (m,n) missing");
            assert!(!split.tree.contains(&bk), "edge ({l},{n}): the original edge survived the split");
            assert_eq!(degree(fresh, &split.tree), 2, "the inserted node is not degree-2");
            assert_eq!(split.tree.len(), h.tree.len() + 1, "the split changed the edge count by != 1");

            let merged = merge_branches(l, fresh, n, &split);
            assert!(
                eq_bits_lengths_approx(&merged, &h),
                "edge ({l},{n}): split-then-merge did NOT restore the history — either the lengths did \
                 not sum or the alignment composition is not the inverse of the split"
            );
            checked += 1;
        }
        assert_eq!(checked, 6, "only {checked} edges round-tripped");
    }

    /// `suppress_degree2_nodes` must be the BULK form of the merge above, and idempotent.
    ///
    /// ⛔⛔ **A CORRECTION TO MY OWN FIRST VERSION, and it is the interesting part.** I asserted that
    /// the fixture "has no degree-2 node" and so must pass through untouched — ✔ FALSE: the fixture is
    /// two cherries under a ROOT, and that root has exactly two neighbours. **The standard rooted
    /// binary shape has a degree-2 root**, which is precisely why the `insert_binary_root` /
    /// `suppress_degree2_nodes` pair exists at all. The function was right and the claim was wrong.
    ///
    /// ⇒ asserted as what is true: the fixture has exactly ONE degree-2 node, suppression removes it,
    /// and a second pass is a no-op.
    ///
    /// ⚠ Idempotence is load-bearing beyond this test: `suppress_degree2_nodes` runs on every `mcmc`,
    /// `marginal-likelihood` and `consensus-alignment` invocation, so a version that kept perturbing
    /// an already-clean history would move every one of those answers.
    #[test]
    fn suppressing_degree_two_nodes_removes_them_and_is_idempotent() {
        let h = fixture();
        let deg2: Vec<Node> = {
            let mut v: Vec<Node> = get_tree_nodes(&h.tree).into_iter().filter(|&n| degree(n, &h.tree) == 2).collect();
            v.sort_unstable();
            v
        };
        assert_eq!(deg2, vec![6], "the fixture's degree-2 set is {deg2:?}, not the root alone");

        let once = History::from_data(&suppress_degree2_nodes(&to_data(&h)));
        assert!(
            get_tree_nodes(&once.tree).into_iter().all(|n| degree(n, &once.tree) != 2),
            "a degree-2 node survived suppression"
        );
        assert!(!get_tree_nodes(&once.tree).contains(&6), "the degree-2 root was not removed");
        assert_eq!(once.tree.len(), h.tree.len() - 1, "suppression changed the edge count by != 1");
        // The four leaves and their sequences must be untouched — suppression removes INTERNAL
        // structure, never data.
        for leaf in 0u32..4 {
            assert_eq!(once.seqs.get(&leaf), h.seqs.get(&leaf), "leaf {leaf}'s sequence changed");
            assert_eq!(once.seq_len.get(&leaf), h.seq_len.get(&leaf), "leaf {leaf}'s length changed");
        }
        // The merged length is the SUM of the two it replaced.
        let joined = *once.branch_length.get(&make_branch_key(4, 5)).expect("the (4,5) join is missing");
        let want = h.branch_length[&make_branch_key(4, 6)] + h.branch_length[&make_branch_key(5, 6)];
        assert!((joined - want).abs() < 1e-15, "the joined length is {joined}, want {want}");

        // IDEMPOTENT.
        let twice = History::from_data(&suppress_degree2_nodes(&to_data(&once)));
        assert!(eq_bits(&twice, &once), "suppress_degree2_nodes is not idempotent");

        // ★ AND IT AGREES WITH THE EXPLICIT MERGE: inserting a fresh degree-2 node and suppressing
        //   must give the same answer as suppressing without it — the bulk form IS `merge_branches`.
        let bk = {
            let mut k: Vec<BranchKey> = h.tree.iter().copied().collect();
            k.sort_unstable();
            k[0]
        };
        let (l, n) = parse_branch(bk);
        let ell = h.branch_length[&bk];
        let lm_len = h.seq_len[&l];
        let a_lm: Vec<[usize; 2]> = (0..lm_len).map(|i| [i, i]).collect();
        let split = split_branch(l, 99, n, &h, 0.3 * ell, 0.7 * ell, lm_len, a_lm, oriented_pairs(&h, bk, l));
        assert_eq!(degree(99, &split.tree), 2, "the inserted node is not degree-2");

        let via_bulk = History::from_data(&suppress_degree2_nodes(&to_data(&split)));
        assert!(
            eq_bits_lengths_approx(&via_bulk, &once),
            "suppressing a history with an EXTRA degree-2 node did not reproduce the plain suppression \
             — the bulk form is not the same operation as merge_branches"
        );
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/suppress-degree2.test.ts` — the Mode-1 un-rooting primitive.
//
// ⛔ LIVE on the native path (`commands/mcmc.rs`, `commands/marginal_likelihood.rs`): every rooted input
// Newick is un-rooted through this before the chain starts, so a defect here changes the starting state
// of every run.  Its contract is that it is INFORMATION-PRESERVING — lengths add, alignments compose —
// so dropping a degree-2 node must not move the likelihood at all.
// ============================================================================
#[cfg(test)]
mod suppress_degree2_tests {
    use super::*;

    /// A rooted 4-leaf tree `((0,1)4,(2,3)5)6` — node 6 is the degree-2 root.
    fn rooted4() -> HistoryData {
        serde_json::from_str(
            r#"{"edges":[[0,4],[1,4],[2,5],[3,5],[4,6],[5,6]],
                "branch_length":[[0,4,0.3],[1,4,0.4],[2,5,0.5],[3,5,0.6],[4,6,0.25],[5,6,0.2]],
                "seq_len":[[0,3],[1,3],[2,3],[3,3],[4,3],[5,3],[6,3]],
                "seqs":[[0,[0,1,2]],[1,[0,1,2]],[2,[0,1,2]],[3,[0,1,2]]],
                "pairwise":[]}"#,
        )
        .unwrap()
    }

    fn deg(n: Node, t: &Tree) -> usize {
        t.iter().filter(|&&bk| { let (u, v) = parse_branch(bk); u == n || v == n }).count()
    }

    /// **The degree-2 root is gone, the leaves are untouched, and its two lengths ADD.**
    ///
    /// ⛔ The additivity is the information-preservation claim: `ℓ_45 == ℓ_46 + ℓ_56`. If it did not
    /// hold, un-rooting would silently change the tree's total length — and therefore the likelihood of
    /// the very first state of every run — while producing a perfectly well-formed tree.
    #[test]
    fn suppressing_a_degree_two_root_adds_its_two_lengths_and_leaves_the_leaves_alone() {
        let out = suppress_degree2_nodes(&rooted4());
        let tree: Tree = out.edges.iter().map(|e| make_branch_key(e[0], e[1])).collect();

        // No degree-2 node survives anywhere, and every leaf is still degree 1.
        let nodes = get_tree_nodes(&tree);
        assert!(!nodes.iter().any(|&n| deg(n, &tree) == 2), "a degree-2 node survived: {:?}", out.edges);
        for leaf in [0u32, 1, 2, 3] {
            assert_eq!(deg(leaf, &tree), 1, "leaf {leaf} is no longer degree 1");
        }
        // Node 6 is removed; 4 and 5 remain and are now joined directly.
        assert!(!nodes.contains(&6), "the degree-2 root 6 survived");
        assert!(tree.contains(&make_branch_key(4, 5)), "4 and 5 were not joined");

        // ★ The additivity, exact: 0.25 + 0.2.
        let bl: FxHashMap<BranchKey, f64> =
            out.branch_length.iter().map(|&(a, b, l)| (make_branch_key(a, b), l)).collect();
        assert!((bl[&make_branch_key(4, 5)] - 0.45).abs() < 1e-12, "ℓ_45 = {}", bl[&make_branch_key(4, 5)]);
        // Every pendant length is byte-UNCHANGED — only the merged pair may move.
        for (a, b, want) in [(0u32, 4u32, 0.3f64), (1, 4, 0.4), (2, 5, 0.5), (3, 5, 0.6)] {
            assert_eq!(bl[&make_branch_key(a, b)].to_bits(), want.to_bits(), "pendant ({a},{b}) moved");
        }

        // ⛔ NON-VACUITY: the input really did contain a degree-2 node, so this is not a test of a no-op.
        let before: Tree = rooted4().edges.iter().map(|e| make_branch_key(e[0], e[1])).collect();
        assert_eq!(deg(6, &before), 2, "the fixture's root is not degree 2");
        assert_eq!(out.edges.len(), 5, "expected 5 edges after suppression, got {}", out.edges.len());
    }

    /// **IDEMPOTENT, and inert on a tree that has no degree-2 node.**
    ///
    /// ⚠ Inertness is asserted on the BYTES. The function is called unconditionally at the start of a
    /// native run, so an already-unrooted input must come out identical — if it re-serialised the edge
    /// list in a different order, every downstream canonical-order argument (and the ledger
    /// reproducibility it rests on) would depend on whether the user's tree happened to be rooted.
    #[test]
    fn suppression_is_idempotent_and_byte_inert_on_an_already_unrooted_tree() {
        let once = suppress_degree2_nodes(&rooted4());
        let twice = suppress_degree2_nodes(&once);
        assert_eq!(twice.edges, once.edges, "the edge list moved on the second pass");
        assert_eq!(
            twice.branch_length.iter().map(|&(a, b, l)| (a, b, l.to_bits())).collect::<Vec<_>>(),
            once.branch_length.iter().map(|&(a, b, l)| (a, b, l.to_bits())).collect::<Vec<_>>(),
            "a branch length moved on the second pass"
        );
        assert_eq!(twice.seq_len, once.seq_len, "a sequence length moved on the second pass");
    }

    /// **A CHAIN of degree-2 nodes is suppressed all the way, and the lengths accumulate.**
    ///
    /// ⛔ The loop is `find one, merge, repeat`, so a single-pass implementation would leave the second
    /// node in place — and the result would still be a valid tree, just a different one. ⚠ The chain is
    /// also where the repeated `merge_branches` composition is exercised: each merge composes the
    /// alignments it joins, so a composition that was not associative would show up here and nowhere in
    /// the single-node case.
    #[test]
    fn a_chain_of_degree_two_nodes_is_fully_suppressed_and_the_lengths_accumulate() {
        // `0,1` under 4; 4—6—7—5; `2,3` under 5. Nodes 6 AND 7 are both degree 2.
        let d: HistoryData = serde_json::from_str(
            r#"{"edges":[[0,4],[1,4],[2,5],[3,5],[4,6],[6,7],[7,5]],
                "branch_length":[[0,4,0.3],[1,4,0.4],[2,5,0.5],[3,5,0.6],[4,6,0.1],[6,7,0.2],[7,5,0.4]],
                "seq_len":[[0,3],[1,3],[2,3],[3,3],[4,3],[5,3],[6,3],[7,3]],
                "seqs":[[0,[0,1,2]],[1,[0,1,2]],[2,[0,1,2]],[3,[0,1,2]]],
                "pairwise":[]}"#,
        )
        .unwrap();
        let out = suppress_degree2_nodes(&d);
        let tree: Tree = out.edges.iter().map(|e| make_branch_key(e[0], e[1])).collect();
        let nodes = get_tree_nodes(&tree);
        assert!(!nodes.contains(&6) && !nodes.contains(&7), "a chained degree-2 node survived: {:?}", out.edges);
        assert!(!nodes.iter().any(|&n| deg(n, &tree) == 2), "a degree-2 node survived");
        let bl: FxHashMap<BranchKey, f64> =
            out.branch_length.iter().map(|&(a, b, l)| (make_branch_key(a, b), l)).collect();
        // 0.1 + 0.2 + 0.4 across the whole chain.
        assert!((bl[&make_branch_key(4, 5)] - 0.7).abs() < 1e-12, "ℓ_45 = {}", bl[&make_branch_key(4, 5)]);
        // ⛔ TOTAL TREE LENGTH is conserved — the property a chain could break one merge at a time.
        let before: f64 = d.branch_length.iter().map(|&(_, _, l)| l).sum();
        let after: f64 = out.branch_length.iter().map(|&(_, _, l)| l).sum();
        assert!((before - after).abs() < 1e-12, "total length {before} -> {after}");
    }
}
