//! D3 likelihood-guided attachment: the carried-CLV edge scorer.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;
use std::rc::Rc;

/// INC-O2 item 10 (history-overlay) B1: a lightweight per-candidate view of the carried-reattach surgery
/// `History` that `build_carried_hprime` produces — WITHOUT its ~6 O(N·L) deep clones.  It is `base_c` (the
/// contracted T′, which STILL holds the live `(e,f)=(l,n)` edge) with that edge TOMBSTONED and node `m=j`
/// re-inserted via the three add-edges `(e,m)/(m,f)/(m,x)`, unioned with the disjoint `base_x` subtree.
/// Read through `HistoryRead`; `materialize()` + `history_eq_bits` (debug) prove it reconstructs the surgery
/// `History` field-for-field, so a key-set / tombstone / orientation leak fails LOUDLY in debug before it
/// could surface as a release-only ~1e-14 `maxHRΔ` (invisible to the native==wasm trajectory hash).
#[cfg_attr(test, derive(Clone))] // Clone is test-only (the guard-catches-a-leak corruption tests)
pub(crate) struct HistoryOverlay {
    base_c: Rc<History>, // contracted T′ (STILL holds the live (e,f) edge — tombstoned below)
    base_x: Rc<History>, // pruned x-subtree (disjoint node space from base_c)
    m: Node,             // inserted midpoint = j
    seq_len_m: usize,    // seq_len[m] = seq_len[e]
    tree_del: BranchKey, // make_branch_key(e,f) = make_branch_key(l,n) — the split edge (tombstone)
    add_keys: [BranchKey; 3], // canonical (e,m), (m,f), (m,x)
    add_bl: [f64; 3],         // l_em, l_ef - l_em, l_mx
    add_pw: [Vec<[usize; 2]>; 3], // canonicalize_pairs of a_em, a_ef, a_ex (stored pre-canonical ⇒ byte-identical to add_branch)
}

impl HistoryRead for HistoryOverlay {
    fn edges(&self) -> std::borrow::Cow<'_, Tree> {
        // Resolve order is immaterial for a SET union, but the tombstone MUST drop base_c's live (e,f).
        let mut t: Tree = FxHashSet::default();
        for &bk in self.base_c.tree.iter() {
            if bk != self.tree_del {
                t.insert(bk);
            }
        }
        for &bk in self.base_x.tree.iter() {
            t.insert(bk);
        }
        for &bk in &self.add_keys {
            t.insert(bk);
        }
        std::borrow::Cow::Owned(t)
    }
    fn seq_len(&self, node: Node) -> usize {
        if node == self.m {
            return self.seq_len_m; // m ∉ base_c (merge_branches dropped j)
        }
        self.base_c.seq_len.get(&node).or_else(|| self.base_x.seq_len.get(&node)).copied().unwrap_or(0)
    }
    fn pairwise(&self, bk: BranchKey) -> Option<&[[usize; 2]]> {
        if let Some(i) = self.add_keys.iter().position(|&k| k == bk) {
            return Some(&self.add_pw[i]);
        }
        if bk == self.tree_del {
            return None; // tombstone: base_c still physically holds (e,f)'s pairwise — hide it
        }
        self.base_c.pairwise.get(&bk).or_else(|| self.base_x.pairwise.get(&bk)).map(Vec::as_slice)
    }
    fn seq(&self, node: Node) -> Option<&[u32]> {
        // m has NO seqs entry (split_branch's history_m sets only seq_len[m]).
        self.base_c.seqs.get(&node).or_else(|| self.base_x.seqs.get(&node)).map(Vec::as_slice)
    }
    fn branch_length(&self, bk: BranchKey) -> f64 {
        if let Some(i) = self.add_keys.iter().position(|&k| k == bk) {
            return self.add_bl[i];
        }
        if bk == self.tree_del {
            return 0.0;
        }
        self.base_c.branch_length.get(&bk).or_else(|| self.base_x.branch_length.get(&bk)).copied().unwrap_or(0.0)
    }
    fn branch_length_keys(&self) -> Vec<BranchKey> {
        // Every edge carries a length (matches materialize()'s per-edge branch_length insert).
        self.edges().iter().copied().collect()
    }
    fn pairwise_keys(&self) -> Vec<BranchKey> {
        // Exactly the edges whose pairwise resolves to Some (tombstone→None, adds→Some, base→base),
        // matching materialize()'s per-edge `if let Some(p)=pairwise(bk)` insert.  Derived from the SINGLE
        // authoritative edges() ⇒ no second key-set to desync (the R1/R3 leak classes are structurally
        // impossible here), and the materialize guard proves it equals the surgery's pairwise key-set.
        self.edges().iter().copied().filter(|&bk| self.pairwise(bk).is_some()).collect()
    }
    fn to_history(&self) -> History {
        self.materialize()
    }
    fn branch_length_opt(&self, bk: BranchKey) -> Option<f64> {
        if let Some(i) = self.add_keys.iter().position(|&k| k == bk) {
            return Some(self.add_bl[i]);
        }
        if bk == self.tree_del {
            return None;
        }
        self.base_c.branch_length.get(&bk).or_else(|| self.base_x.branch_length.get(&bk)).copied()
    }
}

impl HistoryOverlay {
    /// Reconstruct the concrete surgery `History` THROUGH the accessors (so any resolve-order / tombstone /
    /// orientation bug corrupts it).  B2: also the release-path `to_history()` / winner-materialize; the
    /// `history_eq_bits` debug guard compares it against the from-scratch surgery.
    pub(crate) fn materialize(&self) -> History {
        let tree: Tree = self.edges().into_owned();
        let mut branch_length: FxHashMap<BranchKey, f64> = FxHashMap::default();
        let mut pairwise: FxHashMap<BranchKey, Vec<[usize; 2]>> = FxHashMap::default();
        for &bk in tree.iter() {
            branch_length.insert(bk, self.branch_length(bk));
            if let Some(p) = self.pairwise(bk) {
                pairwise.insert(bk, p.to_vec());
            }
        }
        let mut seq_len = self.base_c.seq_len.clone();
        for (&nn, &ll) in self.base_x.seq_len.iter() {
            seq_len.insert(nn, ll);
        }
        seq_len.insert(self.m, self.seq_len_m);
        let mut seqs = self.base_c.seqs.clone();
        for (&nn, s) in self.base_x.seqs.iter() {
            seqs.insert(nn, s.clone());
        }
        History { tree, branch_length, seq_len, seqs, pairwise }
    }
}

/// Debug-only field-for-field bit equality of two bare `History`s (the B1 overlay guard).  `branch_length`
/// is an f64 map ⇒ compared by key-set + `to_bits` (±0 / NaN safe); the other four are structurally `Eq`.
#[cfg(debug_assertions)]
pub(crate) fn history_eq_bits(a: &History, b: &History) -> bool {
    if a.tree != b.tree || a.seq_len != b.seq_len || a.seqs != b.seqs || a.pairwise != b.pairwise {
        return false;
    }
    if a.branch_length.len() != b.branch_length.len() {
        return false;
    }
    for (&bk, &la) in &a.branch_length {
        match b.branch_length.get(&bk) {
            Some(&lb) if la.to_bits() == lb.to_bits() => {}
            _ => return false,
        }
    }
    true
}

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
pub(crate) fn near_far_endpoints(tree: &Tree, x: Node, l: Node, n: Node) -> (Node, Node) {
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
pub(crate) fn build_carried_hprime(
    i: Node, j: Node, x: Node, l: Node, n: Node, history: &History, l_em: f64, l_mx: f64,
) -> Option<History> {
    let k = neighbours_of(j, &history.tree).into_iter().find(|&c| c != i && c != x)?;
    let l_ef = *history.branch_length.get(&make_branch_key(l, n))?;
    let m = j;
    let (e, f) = near_far_endpoints(&history.tree, x, l, n);
    let root = canonical_root(&history.tree);
    let dir = directed_topology(&history.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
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

/// INC-O2 item 10 B1 — prove the overlay's bit-safety GUARD is not vacuous.  The `score_edge`
/// `debug_assert!(history_eq_bits(overlay.materialize(), build_carried_hprime(...)))` only ever runs on
/// CORRECT overlays (which pass), so nothing otherwise verifies it would CATCH a wrong one.  A vacuous
/// detector (a field-blind `history_eq_bits`, a self-cancelling `materialize`) would silently pass a
/// broken B2/B3 overlay and let the key-set leak sail to the 90-min backstop as a "mysterious ~1e-14".
/// Here we inject each leak class the overlay can produce and assert the detector FLAGS it — so the guard
/// is trustworthy before B2/B3 widen the accessor surface it protects.  (debug-only: `materialize`/
/// `history_eq_bits` exist only under `debug_assertions`, which is exactly when the guard runs.)
#[cfg(all(test, debug_assertions))]
mod overlay_guard_tests {
    use super::*;
    use crate::engine::*;
    use crate::kernels::block_gibbs::build_gtr_q;
    use std::rc::Rc;

    // A 4-leaf gapless DNA history (leaves 0..3, internal 4,5; tree (0,4)(1,4)(4,5)(2,5)(3,5)); every edge
    // identity-aligned ⇒ valid-by-construction.  Prune x=0 off degree-3 j=4, score graft onto (2,5).
    fn scorer_and_candidate() -> (CarriedClvScorer, Node, Node, f64) {
        let pi = vec![0.1_f64, 0.2, 0.3, 0.4];
        let q = build_gtr_q(&[1.0, 2.0, 0.5, 1.5, 0.8, 1.2], &pi, true);
        let big_l = 4usize;
        let ident: Vec<[usize; 2]> = (0..big_l).map(|i| [i, i]).collect();
        let d = HistoryData {
            edges: vec![[0, 4], [1, 4], [4, 5], [2, 5], [3, 5]],
            branch_length: vec![(0, 4, 0.3), (1, 4, 0.4), (4, 5, 0.2), (2, 5, 0.5), (3, 5, 0.6)],
            seq_len: vec![(0, big_l), (1, big_l), (2, big_l), (3, big_l), (4, big_l), (5, big_l)],
            seqs: vec![(0, vec![0, 1, 2, 3]), (1, vec![1, 2, 3, 0]), (2, vec![2, 3, 0, 1]), (3, vec![3, 0, 1, 2])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 4, pairs: ident.clone() },
                PairwiseData { lo: 1, hi: 4, pairs: ident.clone() },
                PairwiseData { lo: 4, hi: 5, pairs: ident.clone() },
                PairwiseData { lo: 2, hi: 5, pairs: ident.clone() },
                PairwiseData { lo: 3, hi: 5, pairs: ident.clone() },
            ],
        };
        let base = Rc::new(History::from_data(&d));
        let scorer = CarriedClvScorer::new(base, 4, 0, SubSpace::new(&q, &pi, MixtureCfg::trivial(), &ObsTable::default()))
            .expect("degree-3 j ⇒ scorer builds");
        (scorer, 2, 5, 0.25) // (l,n)=(2,5), l_em = 0.5·bl(2,5) = 0.25
    }

    #[test]
    fn materialize_guard_detects_every_overlay_leak_class() {
        let (sc, l, n, l_em) = scorer_and_candidate();
        let ov = sc.carried_overlay(l, n, l_em).expect("valid candidate ⇒ overlay");
        let surgery = build_carried_hprime(sc.i_anchor, sc.j, sc.x, l, n, &*sc.base, l_em, sc.l_jx)
            .expect("valid candidate ⇒ surgery");

        // Sanity: the CORRECT overlay reconstructs the surgery exactly (the guard's PASS path).
        assert!(history_eq_bits(&ov.materialize(), &surgery), "valid overlay must match the surgery");

        // Leak 1 — dropped tombstone: point tree_del at a key NOT in base_c, so the live (l,n) split edge is
        // no longer hidden ⇒ it leaks into edges()/pairwise()/branch_length().  (tree + pairwise + bl diverge.)
        let mut leak_tombstone = ov.clone();
        leak_tombstone.tree_del = make_branch_key(100, 101);
        assert!(!history_eq_bits(&leak_tombstone.materialize(), &surgery), "dropped-tombstone leak NOT detected");

        // Leak 2 — wrong add-edge PAIRWISE (the (e,m) alignment): exercises the pairwise VALUE check.
        let mut leak_pw = ov.clone();
        leak_pw.add_pw[0] = vec![[0, 0]];
        assert!(!history_eq_bits(&leak_pw.materialize(), &surgery), "add-pairwise value leak NOT detected");

        // Leak 3 — wrong add-edge BRANCH LENGTH: exercises the f64 `to_bits` branch_length check.
        let mut leak_bl = ov.clone();
        leak_bl.add_bl[0] += 1.0;
        assert!(!history_eq_bits(&leak_bl.materialize(), &surgery), "add-branch-length leak NOT detected");

        // Leak 4 — wrong seq_len[m]: exercises the seq_len check (the inserted-midpoint length).
        let mut leak_sl = ov.clone();
        leak_sl.seq_len_m += 7;
        assert!(!history_eq_bits(&leak_sl.materialize(), &surgery), "seq_len[m] leak NOT detected");
    }
}

/// Port of `pullUp` (ts/carried-clv.ts:79): LOG-space child→parent message,
/// `out[s] = logSumExp_t (log_mat[s][t] + vec[t])`.  Single-class (bs=A), `log_mat`
/// flat row-major (`log_mat[s*a+t] = ln P(s→t)`).
pub(crate) fn pull_up_log(log_mat: &[f64], vec: &[f64], a: usize) -> Vec<f64> {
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
pub(crate) fn pull_up_log_via_prob(log_mat: &[f64], log_vec: &[f64], a: usize) -> Vec<f64> {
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

/// INC-O3b: the probspace-handoff image of [`pull_up_log_via_prob`].  Takes the sweep message as a
/// RESCALED PROB vector `prob_vec` (max entry 1, from `updown_column_probspace_prob_into`) + its scalar
/// `scale`, instead of the log vector `ln(prob)+scale`.  Because the log consumer's `vmax` equals `scale`
/// and its `vec_prob` equals `prob_vec` exactly (the sweep already rescaled max→1), this uses `prob_vec`
/// as `vecProb` and `scale` as `vmax` DIRECTLY — removing the sweep read-out `.dln()` and the consumer
/// re-`.dexp()` round-trip.  The mul-add loop + final `ln(msg)+scale` are byte-for-byte as the log
/// consumer, so the same substitution on the TS side (`pullUpScaledVec`) keeps the two tiers bit-identical.
/// Degenerate cases need no guard: an all-zero `prob_vec` ⇒ `msg=0` ⇒ `−∞`; a `scale=−∞` ⇒ `ln(msg)+(−∞)=−∞`
/// (matching the log consumer's `vmax==−∞` short-circuit).  Numerically equal (not byte-identical) to the
/// log path — the intended O3b ~1-ULP shift that re-baselines the absolute goldens.
pub(crate) fn pull_up_prob(log_mat: &[f64], prob_vec: &[f64], scale: f64, a: usize) -> Vec<f64> {
    pull_up_prob_mat(&exp_mat(log_mat, a), prob_vec, scale, a)
}

/// INC-O2e: exp a LOG transition matrix to PROB space element-wise, ONCE (`prob[k]=exp(log_mat[k])`,
/// via the det-math `.dexp()` so native⇔wasm bit-identical; a block-diagonal `−∞` off-block ⇒ `0.0`).
/// Hoisting this out of the per-column / per-message pull-up (where `pull_up_prob` otherwise re-exponentiates
/// the SAME candidate-invariant `half` matrix 2·C times per candidate) is the profile's #1 CPU lever — the
/// carried-CLV `pull_up_prob` is ~19% of a protein-8 chain, ~77% of it this exp.  Bit-NEUTRAL: the exp values,
/// the downstream products and the sum order are unchanged — the exp is merely computed once instead of many.
pub(crate) fn exp_mat(log_mat: &[f64], a: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; a * a];
    for k in 0..a * a {
        out[k] = log_mat[k].dexp();
    }
    out
}

/// INC-O2e: the mul-add core of [`pull_up_prob`] taking an ALREADY-exp'd PROB matrix (`prob_mat[s*a+t] =
/// exp(log transition)`), so callers that reuse one matrix across many messages/columns exp it ONCE (via
/// [`exp_mat`]).  `msg[s]=Σ_t prob_mat[s][t]·prob_vec[t]`; `out[s]=ln(msg)+scale` (−∞ if msg≤0) — byte-for-byte
/// the `pull_up_prob` arithmetic, only the redundant per-call exp is lifted out.
pub(crate) fn pull_up_prob_mat(prob_mat: &[f64], prob_vec: &[f64], scale: f64, a: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; a];
    for s in 0..a {
        let mut msg = 0.0f64;
        for t in 0..a {
            msg += prob_mat[s * a + t] * prob_vec[t];
        }
        out[s] = if msg > 0.0 { msg.dln() + scale } else { f64::NEG_INFINITY };
    }
    out
}

/// Flatten a `DMatrix` (from `ReversibleExp`) to a row-major `a·a` Vec.
pub(crate) fn flatten_amat(m: &nalgebra::DMatrix<f64>, a: usize) -> Vec<f64> {
    let mut f = vec![0.0f64; a * a];
    for i in 0..a {
        for jj in 0..a {
            f[i * a + jj] = m[(i, jj)];
        }
    }
    f
}

// ★ B3 step 3 — `scaled_rev` is DELETED: it was a third copy of the scaled-generator construction,
// now reached only through `PeelSpec::block_rev(Scaled(s))` (byte-identical — same scaled matrix, same
// `reversible_exp_cached`).

/// The per-class pendant/half branch matrix as a BLOCK-DIAGONAL `aug×aug` (row-major) LOG matrix:
/// block `c` = `log exp(scaled_c·Q·len)` on `[c·A, c·A+A)`, off-block = −∞.  The block-diagonal −∞
/// makes the flat `pull_up_log`/`pull_up_log_via_prob` (which logSumExp over the from-index) confine
/// each pull-up WITHIN its rate class — i.e. the mixture never mixes classes across the pendant edge
/// (matching TS `logExpMatrixBlocks` + per-block `pullUp`).  For a single block this is EXACTLY
/// `flatten_amat(rev.log_exp_at(len), A)` (aug=A, no off-block) ⇒ the single-class path is byte-identical.
pub(crate) fn mixture_logexp_blockdiag(revs: &[Option<ReversibleExp>], len: f64, block_a: usize, aug: usize) -> Vec<f64> {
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

/// Per-class `ReversibleExp` for the carried-CLV pendant/half matrices — one per block of the space's
/// [`PeelSpec`], i.e. the SAME per-block generators `build_felsenstein_params_spec` peels the target with.
///
/// ★ B3 step 3 — keyed by the spec rather than by `(q, pi, mix)`, which makes the carried-CLV attachment
/// scorer expressible under a PROFILE mixture (block `c` = its own `Q_c`, reversible w.r.t. its own
/// `π^(c)`).  Byte-neutral for the two pre-existing cases: the single-class spec is `[(Base, 1.0)]` and
/// `PeelSpec::block_rev(Base)` is literally `reversible_exp_cached(q, a, pi)` on the RAW `q` (NOT a
/// `scaled_rev(…, 1.0)` rebuild, whose recomputed diagonal could drift by a ULP), and
/// `block_rev(Scaled(s))` builds the scaled generator exactly as [`scaled_rev`] does.
pub(crate) fn build_scorer_revs(spec: &PeelSpec, a: usize) -> Vec<Option<ReversibleExp>> {
    spec.blocks.iter().map(|(b, _)| spec.block_rev(b, a)).collect()
}

/// The reusable carried-CLV scorer for pruning `x` off `j` in `base` — shared setup
/// (contracted T′ + pendant X + `logP_pendant`) computed once; `score_edge(l,n)` scores
/// each candidate.  Mirrors `makeCarriedCLVScorer` (ts/carried-clv.ts:109).  `None` if `j`
/// is not degree-3 after removing `x` (the batch-path precondition; TS falls back per-edge).
pub(crate) struct CarriedClvScorer {
    // A1 (history-overlay Stage A): the pruning base is shared by `Rc` so a single move's selection-path
    // (`candidate_logits_for_host`) and weight-path (`prune_graft_align_forward`) scorers — both built on the
    // SAME current/proposed history — share ONE deep copy instead of each `new()` doing its own `base.clone()`.
    // `Rc<History>` derefs to `&History` ⇒ every reader (`peel_x`, `score_edge`, `build_carried_hprime`) is
    // unchanged; bit-safe by shared-identical-bytes.  (obs_table stays owned — its clone is marginal, item-11a.)
    pub(crate) base: Rc<History>,
    // B1b (history-overlay): the two candidate-INVARIANT sub-histories the overlay (score_edge) reads over —
    // base_c = the contracted T′ (i–k joined, m=j & x removed; STILL holds the live (l,n) edge), base_x = the
    // pruned x-subtree (disjoint node space).  Built ONCE in `new` (= the `contracted`/`history_x` locals the
    // scorer already derives its tp_params/x_params from), Rc-shared so each `carried_overlay(l,n)` is a cheap
    // refcount bump instead of a deep clone.  Node spaces are disjoint (delete_branch partitions by v_side).
    pub(crate) base_c: Rc<History>,
    pub(crate) base_x: Rc<History>,
    pub(crate) j: Node,
    pub(crate) x: Node,
    pub(crate) i_anchor: Node,
    pub(crate) l_jx: f64,
    pub(crate) a: usize,        // CLV dimension = aug = n_blocks·block_a (= block_a for the trivial single class)
    pub(crate) block_a: usize,  // per-class alphabet size (A)
    pub(crate) n_blocks: usize, // rate-mixture class count (C); 1 for single-class
    pub(crate) revs: Vec<Option<ReversibleExp>>, // per-class scaled generators (pendant/half exp); [Some(raw-q)] when trivial
    pub(crate) tp_root: Node,
    pub(crate) tp_params: FelsensteinParams,
    pub(crate) tp_branch: ProbspaceBranchMatrices,
    pub(crate) tp_dir: Directed,
    pub(crate) tp_node_set: FxHashSet<Node>,
    pub(crate) tp_parent: FxHashMap<Node, Node>,
    pub(crate) log_pi: Vec<f64>,
    pub(crate) x_nodes: FxHashSet<Node>,
    pub(crate) x_params: Option<FelsensteinParams>,
    pub(crate) x_branch: Option<ProbspaceBranchMatrices>,
    pub(crate) x_dir: Option<Directed>,
    pub(crate) x_postorder_set: Option<FxHashSet<Node>>,
    pub(crate) logp_pendant: Vec<f64>, // flat a·a = log_exp_at(l_jx)
    pub(crate) obs_table: ObsTable,    // §27 IUPAC: CSR observed→augmented expansion for the x-leaf peel (peel_x)
    // Candidate-invariant CONTENT caches (the amortization TS's makeCarriedCLVScorer has via
    // upDownCache / colProbCache / clvXCache / xColProbCache): T′ is FIXED across candidate edges, so the
    // per-column T′ up-down sweep + x-subtree peel are a pure function of the column's CONTENT — memoise by
    // content ⇒ the per-column O(A²) DP is paid ONCE across all N candidates, not per candidate (was
    // O(N²·C·A²), an asymptotic regression vs TS's O(N·C·A²); §18 fix 2).  Pure memoization ⇒ bit-neutral
    // (a hit returns the value a recompute would); a canonical sorted key hits at least as often as TS's
    // order-dependent string key.  RefCell ⇒ score_edge stays &self.
    // INC-O3b: (down_prob, down_scale, restatp_prob, restatp_scale) — rescaled prob (n·a) + per-node scale (n)
    // for both directional messages, so the pull-up consumer takes prob+scale directly (no log round-trip).
    pub(crate) up_down_cache: RefCell<FxHashMap<Vec<(Node, i32)>, (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)>>,
    pub(crate) col_prob_cache: RefCell<FxHashMap<Vec<(Node, i32)>, f64>>,
    pub(crate) clv_x_cache: RefCell<FxHashMap<Vec<(Node, i32)>, Vec<f64>>>,
    pub(crate) x_col_prob_cache: RefCell<FxHashMap<Vec<(Node, i32)>, f64>>,
}

/// INC-O3c: minimum per-column WORK PROXY (`c_msa.len() × a`) before `midpoint_seqm_edge_peel` builds its
/// per-column up-down sweeps in PARALLEL (rayon); below it, sequentially (identical result, no thread-pool
/// overhead).  Measured crossover is ≈500 (protein-6/8 len20–24); set well above it so TOY sizes stay
/// single-threaded (no regression — the win scales with alignment length, e.g. 1.46× on a len-400 protein
/// reattach-only chain vs ≈flat at len24) while real alignments (protein ≳len100, DNA ≳len512) parallelise.
/// Uses `×a` not `×a²` deliberately — a linear proxy that still separates protein (a=20) from DNA (a=4).
/// (Native-only; wasm ignores it.)
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const EDGE_PEEL_PAR_MIN_WORK: usize = 2048;

/// Edge-peel parallel-scheduling override: 0 = auto (threshold on column count), 1 = force parallel (rayon),
/// 2 = force sequential.  Default 0.  The force modes let `edge_peel_parallel_bit_identical_to_sequential`
/// exercise BOTH paths on one fixture regardless of size and assert the trajectory is identical; production
/// stays 0 (one Relaxed load per edge-peel build, negligible beside the sweep).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) static EDGE_PEEL_PAR_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Bench/test knob (native-only): override the edge-peel parallel scheduler — 0 auto, 1 force parallel,
/// 2 force sequential.  Production never calls it (stays 0 ⇒ the threshold decides); used by the bit-identity
/// test and the `reattach_profile` perf example (both paths are bit-identical, only speed differs).
#[cfg(not(target_arch = "wasm32"))]
pub fn set_edge_peel_par_mode(m: u8) {
    EDGE_PEEL_PAR_MODE.store(m, std::sync::atomic::Ordering::Relaxed);
}

/// RAII test guard for the process-global [`EDGE_PEEL_PAR_MODE`] — the sibling of
/// [`crate::numerics::exec_mode::ExecModeGuard`], and it exists because that one's lesson was never
/// generalised (I11).
///
/// ⛔ The test this serves used to `set_edge_peel_par_mode(1)` → run a chain → `(2)` → run a chain →
/// `(0)`, with the restore on a BARE line.  Two defects, both of the recorded class:
/// 1. **A panic in either chain skipped the restore**, leaking a forced scheduling mode into every
///    later test on that thread — exactly the incident that produced `ExecModeGuard`.
/// 2. **It took no lock**, while six tests in the SAME FILE take the process-global lock for
///    `ExecMode`.  `EDGE_PEEL_PAR_MODE` is a `static AtomicU8` (a PROCESS global, not a
///    `thread_local!`), and cargo runs tests on parallel threads, so every concurrently-running
///    reattach test read whichever value this test had last stored.
///
/// ★ Holding [`crate::numerics::exec_mode::PROCESS_GLOBAL_TEST_LOCK`] — the SAME lock, deliberately —
/// is what makes the exclusion real: two different process globals held under two different locks are
/// not serialised against each other at all.
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) struct EdgePeelParGuard(std::sync::MutexGuard<'static, ()>);

#[cfg(all(test, not(target_arch = "wasm32")))]
impl EdgePeelParGuard {
    /// Take the process-global lock and force mode `m` (1 = parallel, 2 = sequential).
    pub(crate) fn new(m: u8) -> Self {
        let g = crate::numerics::exec_mode::process_global_test_lock();
        set_edge_peel_par_mode(m);
        Self(g)
    }
    /// Switch the forced mode WHILE holding the lock (the A/B inside one test).
    pub(crate) fn set(&self, m: u8) {
        set_edge_peel_par_mode(m);
    }
    /// ⛔ NON-VACUITY: read the mode back.  `edge_peel_use_par` maps `1 ⇒ true` / `2 ⇒ false`
    /// UNCONDITIONALLY, so the flag still holding its forced value IS the proof that the leg took the
    /// route it claims.  Without it, a bit-identity test comparing two legs that took the SAME route
    /// passes trivially — the failure mode a forced-route A/B is most exposed to.
    pub(crate) fn mode(&self) -> u8 {
        EDGE_PEEL_PAR_MODE.load(std::sync::atomic::Ordering::Relaxed)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
impl Drop for EdgePeelParGuard {
    fn drop(&mut self) {
        set_edge_peel_par_mode(0); // restore AUTO before releasing the lock
    }
}

impl CarriedClvScorer {
    /// Canonical content key for the T′-restricted column: sorted `(node, residue|−1)` over the column's
    /// nodes that are in T′ (−1 = present-without-residue = internal, TS's `'I'`).  Fully determines the
    /// `(nodes, leaf_residues)` the sweep/col-prob depend on, so it is a sound memo key.
    pub(crate) fn tp_content_key(&self, col: &[(Node, usize)], res: &FxHashMap<Node, u32>) -> Vec<(Node, i32)> {
        let mut k: Vec<(Node, i32)> = col
            .iter()
            .filter(|&&(nn, _)| self.tp_node_set.contains(&nn))
            .map(|&(nn, _)| (nn, res.get(&nn).map(|&s| s as i32).unwrap_or(-1)))
            .collect();
        k.sort_unstable();
        k
    }
    /// Canonical content key for the x-subtree-restricted column (same shape, over `x_nodes`).
    pub(crate) fn x_content_key(&self, col: &[(Node, usize)], res: &FxHashMap<Node, u32>) -> Vec<(Node, i32)> {
        let mut k: Vec<(Node, i32)> = col
            .iter()
            .filter(|&&(nn, _)| self.x_nodes.contains(&nn))
            .map(|&(nn, _)| (nn, res.get(&nn).map(|&s| s as i32).unwrap_or(-1)))
            .collect();
        k.sort_unstable();
        k
    }
    /// ★ B3 step 2 — takes a [`SubSpace`], not a loose `(q, pi, mix, table)`.  This scorer serves BOTH
    /// roles (the SELECTION logits over the proposal space, and the reattach WEIGHT's `logLHPrime` fast
    /// path over the target space), so it is deliberately role-AGNOSTIC: the caller unwraps the role it
    /// means (`spaces.proposal().sub()` / `spaces.target().sub()`) out loud.  What it can no longer be
    /// handed is a generator paired with a table that does not address its augmented space.
    pub(crate) fn new(base_rc: Rc<History>, j: Node, x: Node, space: SubSpace) -> Option<CarriedClvScorer> {
        let table = space.table();
        // A1: the caller hands us an `Rc<History>` it already holds (shared across this move's selection +
        // weight scorers); we store that Rc instead of deep-cloning.  `base` is the `&History` the body reads
        // (unchanged — Rc derefs), so every line below is byte-identical to the pre-A1 code.
        let base: &History = &base_rc;
        // ★ B3 step 3 — ONE peel recipe for this scorer's params AND its pendant/half matrices, derived from
        // the space (so a PROFILE mixture's per-class `(Q_c, π^(c))` flows through both).  Byte-neutral for
        // the pre-existing cases: `block_a == pi.len()`, `peel_blocks() == mix.block_count()` (they coincide
        // — a trivial mix has `block_count() == 1`), and the spec IS what the two former
        // `build_felsenstein_params{,_mixture}` wrappers built.
        let spec = space.peel_spec();
        let block_a = space.block_a();
        let n_blocks = space.peel_blocks();
        let a = n_blocks * block_a; // CLV dimension (augmented under a mixture)
        // Per-class generators for the pendant/half block-diagonal exp matrices (raw-q when single-class).
        let revs = build_scorer_revs(&spec, block_a);
        let (history_j, history_x, l_jx) = delete_branch(base, j, x);
        let mut nbrs: Vec<Node> =
            neighbours_of(j, &base.tree).into_iter().filter(|&v| v != x).collect();
        // ⛔ CANONICAL ORDER.  `neighbours_of` iterates `tree.iter()` — an `FxHashSet`, i.e. an order that
        // is a function of the SET's construction history, not of its content.  This was the ONE
        // `neighbours_of` consumer of fourteen that did not sort; the other thirteen all do, on the next
        // line, because a float that depends on hash order is the [[canonical-enumeration-ledger-reproducibility]]
        // class this repo has fixed repeatedly (checkpoint/resume, replica rungs, the ledger).
        // ⚠ The anchors are very probably INTERCHANGEABLE here — `merge_branches` is l↔n symmetric in the
        // ways that matter (the branch length is `llm + lmn`, and f64 `+` IS commutative ⇒ bit-identical;
        // `make_branch_key` canonicalises the key; `tp_nodes` is sorted immediately below) — but that is an
        // INFERENCE about every downstream reader of `contracted`, and sorting two elements costs nothing.
        // ✔ MEASURED byte-neutral when this sort was added, so it buys consistency, not a behaviour change.
        nbrs.sort_unstable();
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
        // Params from the ONE spec (block_size stays A, alphabet C·A, block-diagonal transitions).
        let (tp_params, tp_branch) = build_felsenstein_params_spec(&contracted, tp_root, &spec, block_a, table);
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
            let (xp, xb) = build_felsenstein_params_spec(&history_x, x, &spec, block_a, table);
            let xd = directed_topology(&history_x.tree, x);
            let xset: FxHashSet<Node> = xp.postorder.iter().copied().collect();
            (Some(xp), Some(xb), Some(xd), Some(xset))
        };
        let logp_pendant = mixture_logexp_blockdiag(&revs, l_jx, block_a, a);
        Some(CarriedClvScorer {
            base: base_rc, // A1: move the shared Rc in (was `base.clone()` — a full O(N·L) deep copy per scorer)
            // B1b: the contracted T′ + pruned x-subtree (the overlay's two bases), Rc-shared.  `contracted`/
            // `history_x` are done being borrowed (tp_params/x_params were built above) ⇒ move them in.
            base_c: Rc::new(contracted),
            base_x: Rc::new(history_x),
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
    pub(crate) fn peel_x(&self, res: &FxHashMap<Node, u32>, col: &[(Node, usize)], log_scratch: Option<&mut crate::kernels::felsenstein::FelsensteinScratch>) -> Vec<f64> {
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
                crate::kernels::felsenstein::column_log_profile_into(xp, &xnodes, &xlr, self.x, scratch);
                scratch.node_profile(self.x).to_vec()
            }
        }
    }

    /// B1: the per-candidate diff of `build_carried_hprime(i_anchor, j, x, l, n, base, l_em, l_jx)` —
    /// WITHOUT its surgery (delete/merge/split/add) History clones.  Reuses the scorer's `Rc` bases
    /// (`base_c` = history_ik, `base_x` = history_x — identical to what build_carried_hprime recomputes,
    /// same i_anchor/k) and computes only the (l,n)-dependent alignment diff (= build_carried_hprime:83-93).
    /// `None` iff `(l,n)` has no branch length (build_carried_hprime's `l_ef` `?`; the `k` `?` is subsumed —
    /// a live scorer ⇒ k existed).
    fn carried_overlay(&self, l: Node, n: Node, l_em: f64) -> Option<HistoryOverlay> {
        let history = &*self.base;
        let l_ef = *history.branch_length.get(&make_branch_key(l, n))?;
        let m = self.j;
        let (e, f) = near_far_endpoints(&history.tree, self.x, l, n);
        let root = canonical_root(&history.tree);
        let dir = directed_topology(&history.tree, root);
        let post = crate::tree::postorder_from_dir(&dir, root);
        let msa = build_msa(history, root, &dir, &post);
        let a_ex = get_pair(&msa, e, self.x); // m→x (m duplicates e)
        let a_ef = get_pair(&msa, e, f); // m→f (m's positions = e's positions)
        let seq_len_e = *history.seq_len.get(&e).unwrap_or(&0);
        let a_em: Vec<[usize; 2]> = (0..seq_len_e).map(|p| [p, p]).collect(); // e→m all-match
        Some(HistoryOverlay {
            base_c: Rc::clone(&self.base_c),
            base_x: Rc::clone(&self.base_x),
            m,
            seq_len_m: seq_len_e,
            tree_del: make_branch_key(e, f),
            add_keys: [make_branch_key(e, m), make_branch_key(m, f), make_branch_key(m, self.x)],
            add_bl: [l_em, l_ef - l_em, self.l_jx],
            add_pw: [
                canonicalize_pairs(e, m, a_em),
                canonicalize_pairs(m, f, a_ef),
                canonicalize_pairs(m, self.x, a_ex),
            ],
        })
    }

    pub(crate) fn score_edge(&self, l: Node, n: Node) -> f64 {
        let a = self.a;
        let l_ln = match self.base.branch_length.get(&make_branch_key(l, n)) {
            Some(&v) => v,
            None => return NEG_INF,
        };
        // B1: the candidate history as a lightweight overlay over the scorer's Rc bases — NO O(N·L) surgery
        // clone.  `None` matches build_carried_hprime's None (absent (l,n) edge) ⇒ same NEG_INF reject.
        let overlay = match self.carried_overlay(l, n, 0.5 * l_ln) {
            Some(o) => o,
            None => return NEG_INF,
        };
        // Bit-safety guard (debug only; compiled out of release): the overlay MUST reconstruct the
        // from-scratch surgery History field-for-field.  A key-set / tombstone / orientation leak fails HERE,
        // loudly, before it could surface as a release-only ~1e-14 maxHRΔ (the native==wasm hash can't see it).
        #[cfg(debug_assertions)]
        {
            let surgery = build_carried_hprime(self.i_anchor, self.j, self.x, l, n, &*self.base, 0.5 * l_ln, self.l_jx)
                .expect("carried_overlay returned Some ⇒ build_carried_hprime must too");
            assert!(
                history_eq_bits(&overlay.materialize(), &surgery),
                "B1 HistoryOverlay.materialize() != build_carried_hprime surgery (l={}, n={})",
                l, n
            );
        }
        let hp = &overlay; // read the candidate history through HistoryRead (no clone)
        let half = mixture_logexp_blockdiag(&self.revs, 0.5 * l_ln, self.block_a, a);
        let half_prob = exp_mat(&half, a); // INC-O2e: candidate-invariant ⇒ exp ONCE (was 2·C exps/candidate)
        // v = child (deeper) endpoint of (l,n) in T′ rooting: parentOf[l]==n ? l : n.
        let v = if self.tp_parent.get(&l) == Some(&n) { l } else { n };

        let n_tp = self.tp_params.n_nodes;
        let mut tp_ps = FelsensteinProbspaceScratch::new(n_tp, a);
        let mut ud = crate::kernels::felsenstein_probspace::FelsensteinUpDownScratch::new(n_tp, a);
        // INC-O3b: rescaled prob (n·a) + per-node scale (n) for both directional messages.
        let mut down_prob = vec![0.0f64; n_tp * a];
        let mut down_scale = vec![0.0f64; n_tp];
        let mut restatp_prob = vec![0.0f64; n_tp * a];
        let mut restatp_scale = vec![0.0f64; n_tp];
        let mut x_log = self
            .x_params
            .as_ref()
            .map(|xp| crate::kernels::felsenstein::FelsensteinScratch::new(xp.n_nodes, a));
        let mut x_ps = self
            .x_params
            .as_ref()
            .map(|xp| FelsensteinProbspaceScratch::new(xp.n_nodes, a));

        let tree_cow = hp.edges();
        let root = canonical_root(&tree_cow);
        let dir = directed_topology(&tree_cow, root);
        let post = crate::tree::postorder_from_dir(&dir, root);
        let msa = build_msa(hp, root, &dir, &post);
        let mut total = 0.0f64;
        for col in &msa {
            let present: FxHashSet<Node> = col.iter().map(|&(nn, _)| nn).collect();
            let mut res: FxHashMap<Node, u32> = FxHashMap::default();
            for &(nn, pos) in col {
                if let Some(seq) = hp.seq(nn) {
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
                    updown_column_probspace_prob_into(&self.tp_params, &self.tp_branch, &nodes, &lr, self.tp_root, &mut ud, &mut down_prob, &mut down_scale, &mut restatp_prob, &mut restatp_scale, None);
                    self.up_down_cache.borrow_mut().insert(tkey.clone(), (down_prob.clone(), down_scale.clone(), restatp_prob.clone(), restatp_scale.clone()));
                }
                let vb = (v as usize) * a;
                let (down_msg, rest_msg) = {
                    let cache = self.up_down_cache.borrow();
                    let (down_arr, down_sc, restatp_arr, restatp_sc) = cache.get(&tkey).unwrap();
                    (
                        pull_up_prob_mat(&half_prob, &down_arr[vb..vb + a], down_sc[v as usize], a),
                        pull_up_prob_mat(&half_prob, &restatp_arr[vb..vb + a], restatp_sc[v as usize], a),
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
    pub(crate) fn score_external_hprime(&self, hp: &(impl HistoryRead + ?Sized), m: Node, l: Node, n: Node) -> f64 {
        let a = self.a;
        let l_lm = hp.branch_length_opt(make_branch_key(l, m));
        let l_mn = hp.branch_length_opt(make_branch_key(m, n));
        let l_mx = hp.branch_length_opt(make_branch_key(m, self.x));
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
        let half_down_prob = exp_mat(&half_down, a); // INC-O2e: loop-invariant ⇒ exp ONCE (was C exps each)
        let half_rest_prob = exp_mat(&half_rest, a);
        let x_pend = mixture_logexp_blockdiag(&self.revs, l_mx, self.block_a, a);

        let n_tp = self.tp_params.n_nodes;
        let mut tp_ps = FelsensteinProbspaceScratch::new(n_tp, a);
        let mut ud = crate::kernels::felsenstein_probspace::FelsensteinUpDownScratch::new(n_tp, a);
        // INC-O3b: rescaled prob (n·a) + per-node scale (n) for both directional messages.
        let mut down_prob = vec![0.0f64; n_tp * a];
        let mut down_scale = vec![0.0f64; n_tp];
        let mut restatp_prob = vec![0.0f64; n_tp * a];
        let mut restatp_scale = vec![0.0f64; n_tp];
        let mut x_log = self
            .x_params
            .as_ref()
            .map(|xp| crate::kernels::felsenstein::FelsensteinScratch::new(xp.n_nodes, a));
        let mut x_ps = self
            .x_params
            .as_ref()
            .map(|xp| FelsensteinProbspaceScratch::new(xp.n_nodes, a));

        let tree = hp.edges();
        let root = canonical_root(&tree);
        let dir = directed_topology(&tree, root);
        let post = crate::tree::postorder_from_dir(&dir, root);
        let msa = build_msa(hp, root, &dir, &post);
        let mut total = 0.0f64;
        for col in &msa {
            let present: FxHashSet<Node> = col.iter().map(|&(nn, _)| nn).collect();
            let mut res: FxHashMap<Node, u32> = FxHashMap::default();
            for &(nn, pos) in col {
                if let Some(seq) = hp.seq(nn) {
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
                    updown_column_probspace_prob_into(&self.tp_params, &self.tp_branch, &nodes, &lr, self.tp_root, &mut ud, &mut down_prob, &mut down_scale, &mut restatp_prob, &mut restatp_scale, None);
                    self.up_down_cache.borrow_mut().insert(tkey.clone(), (down_prob.clone(), down_scale.clone(), restatp_prob.clone(), restatp_scale.clone()));
                }
                let vb = (v as usize) * a;
                let (down_msg, rest_msg) = {
                    let cache = self.up_down_cache.borrow();
                    let (down_arr, down_sc, restatp_arr, restatp_sc) = cache.get(&tkey).unwrap();
                    (
                        pull_up_prob_mat(&half_down_prob, &down_arr[vb..vb + a], down_sc[v as usize], a),
                        pull_up_prob_mat(&half_rest_prob, &restatp_arr[vb..vb + a], restatp_sc[v as usize], a),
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
    pub(crate) fn tp_restrict(&self, col: &[(Node, usize)], res: &FxHashMap<Node, u32>) -> (Vec<Node>, Vec<(Node, u8)>) {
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

    pub(crate) fn get_x_col_prob(
        &self, col: &[(Node, usize)], res: &FxHashMap<Node, u32>,
        x_ps: Option<&mut FelsensteinProbspaceScratch>,
        x_log: Option<&mut crate::kernels::felsenstein::FelsensteinScratch>,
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
    match CarriedClvScorer::new(Rc::new(base), j, x, SubSpace::new(q, pi, MixtureCfg::trivial(), &ObsTable::default())) {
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
    let mix = MixtureCfg { p_inv, gamma_alpha, gamma_k, t_sub: 1.0, t_indel: 1.0 };
    match CarriedClvScorer::new(Rc::new(base), j, x, SubSpace::new(q, pi, mix, &ObsTable::default())) {
        Some(scorer) => scorer.score_edge(l, n),
        None => NEG_INF,
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/carried-clv-parity.test.ts` (issue #127).
//
// ✔ MEASURED 2026-12-01: **no test anywhere compares `score_edge` to the exact peel numerically.**
// Its two existing test callers assert only finiteness (`carried_overlay_matches_surgery_over_candidates`
// in `engine/tests.rs`, whose real purpose is to FIRE the debug-only overlay guard) and the
// `overlay_guard_tests` module here, which is `#[cfg(all(test, debug_assertions))]` — so it does not
// even compile in a release test run — and checks bit-equality of the HISTORY, never the SCORE.
//
// ⇒ the fast carried-CLV scorer, which produces the attachment-selection logits AND the reattach
// weight's `logLHPrime` on the default CLI path, had no numerical agreement test at all.
//
// ⛔ The distinction matters because the two are different failure modes: the overlay guard says the
// candidate HISTORY is reconstructed correctly; this says the LIKELIHOOD computed over it by the fast
// incremental peel equals the from-scratch peel. A scorer could rebuild the right history and still
// combine its CLVs wrongly.
// ============================================================================
#[cfg(test)]
mod carried_clv_parity_tests {
    use super::*;

    /// A JC-like 4-state generator with uniform π.
    fn jc() -> (Vec<f64>, Vec<f64>) {
        let mut q = vec![0.0f64; 16];
        for i in 0..4 {
            for j in 0..4 {
                q[i * 4 + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
            }
        }
        (q, vec![0.25; 4])
    }

    /// A gapped 6-leaf history, generated by the forward TKF92 simulator so the alignment has real
    /// indels — the TS suite's fixture shape (`SimulateHistory` + `suppressDegree2Nodes`).
    ///
    /// ⛔ GAPPED is load-bearing: on an ungapped history every candidate column is present at every
    /// node, so the carried CLV never has to handle a missing node and the hard case is skipped.
    fn simulated(seed: u32) -> HistoryData {
        let edges: Vec<[Node; 2]> =
            vec![[0, 6], [1, 6], [2, 7], [3, 7], [4, 8], [5, 8], [6, 9], [7, 9], [8, 10], [9, 10]];
        let mut bl = FxHashMap::default();
        for (a, b, l) in [
            (0u32, 6u32, 0.25f64), (1, 6, 0.35), (2, 7, 0.3), (3, 7, 0.2),
            (4, 8, 0.4), (5, 8, 0.25), (6, 9, 0.2), (7, 9, 0.3), (8, 10, 0.25), (9, 10, 0.2),
        ] {
            bl.insert(make_branch_key(a, b), l);
        }
        let (q, pi) = jc();
        let mut rng = crate::numerics::rng::MersenneTwister::new(seed);
        let d = crate::analysis::simulator::simulate_history(
            &mut rng, &edges, &bl, 10, 0.05, 0.06, 0.4, &q, &pi,
        );
        crate::engine::surgery::suppress_degree2_nodes(&d)
    }

    /// **TS block (×4 seeds): "exact peel parity on a gapped simulated history".**
    ///
    /// For every prunable `(j, x)` and every candidate edge `(l, n)`, the fast scorer must agree with
    /// the from-scratch peel over the surgically rebuilt candidate history.
    #[test]
    fn the_fast_carried_scorer_matches_the_from_scratch_peel_on_gapped_histories() {
        let (q, pi) = jc();
        let mut worst = 0.0f64;
        let mut n_finite = 0usize;
        let mut n_gapped_cols = 0usize;

        for seed in [7u32, 11, 23, 42] {
            let d = simulated(seed);
            let base = Rc::new(History::from_data(&d));

            // ⛔ NON-VACUITY on the FIXTURE: it must actually be gapped, or the hard case never runs.
            {
                let root = canonical_root(&base.tree);
                let dir = directed_topology(&base.tree, root);
                let post = crate::tree::postorder_from_dir(&dir, root);
                let msa = build_msa(&*base, root, &dir, &post);
                let n_nodes = get_tree_nodes(&base.tree).len();
                n_gapped_cols += msa.iter().filter(|c| c.len() < n_nodes).count();
            }

            let tbl = ObsTable::default();
            let space = SubSpace::new(&q, &pi, MixtureCfg::trivial(), &tbl);
            let nodes: Vec<Node> = {
                let mut v: Vec<Node> = get_tree_nodes(&base.tree).into_iter().collect();
                v.sort_unstable();
                v
            };

            for &j in &nodes {
                if degree(j, &base.tree) != 3 {
                    continue; // a prune needs a degree-3 pivot
                }
                // ⚠ SORTED for the same reason as the inner list below — the census flags BOTH
                //    `neighbours_of` call sites, and it is right to: an unsorted sweep makes which
                //    candidates are visited (and in what order) depend on hash iteration.
                let mut x_nbrs = neighbours_of(j, &base.tree);
                x_nbrs.sort_unstable();
                for &x in &x_nbrs {
                    let scorer = match CarriedClvScorer::new(Rc::clone(&base), j, x, space) {
                        Some(s) => s,
                        None => continue,
                    };
                    // ⛔ The candidate set must come from `enumerate_attachment_candidates`, NOT
                    //    from every edge. ✔ Measured: sweeping all edges panics inside `score_edge`
                    //    ("range start index 24 out of range for slice of length 8") — feeding it an
                    //    edge inside the PRUNED subtree is simply not a defined call, and the panic is
                    //    my misuse rather than a defect. The enumerator applies the two conditions
                    //    that make a candidate well-posed: the edge is not incident to `j`, and both
                    //    endpoints remain reachable from `j` once `(j,x)` is cut.
                    // ⚠ SORTED, like both production call sites (`moves.rs:481`,
                    //    `attach.rs:148`). ★ The W11-1 `neighbours_of` canonicalisation census CAUGHT
                    //    this omission the moment the full cargo tier ran — an unsorted binding here
                    //    is exactly the ledger-reproducibility class it was built to forbid, and it
                    //    does not exempt test code.
                    let mut nbrs = neighbours_of(j, &base.tree);
                    nbrs.sort_unstable();
                    for cand in crate::engine::topology::attach::enumerate_attachment_candidates(
                        &base.tree, j, x, &nbrs,
                    ) {
                        let (l, n, bk) = (cand.l, cand.n, cand.target_branch);
                        let fast = scorer.score_edge(l, n);
                        if !fast.is_finite() {
                            continue;
                        }
                        let l_ln = match base.branch_length.get(&bk) {
                            Some(&v) => v,
                            None => continue,
                        };
                        let hprime = match build_carried_hprime(
                            scorer.i_anchor, scorer.j, scorer.x, l, n, &*base, 0.5 * l_ln, scorer.l_jx,
                        ) {
                            Some(h) => h,
                            None => continue,
                        };
                        let exact = crate::engine::likelihood::log_sub_history_space(&hprime, space);
                        assert!(exact.is_finite(), "the exact peel is {exact} at (j={j}, x={x}, l={l}, n={n})");
                        n_finite += 1;
                        worst = worst.max((fast - exact).abs());
                    }
                }
            }
        }

        // The TS suite's own thresholds.
        assert!(
            // ⛔ The REFERENCE floors this at `nFinite > 20`; the first port relaxed it to 10 with
            //   no reason given (2026-12-06 audit, H-3).  Restored — a non-vacuity floor is the one
            //   assertion in a parity sweep that decides whether the comparison happened at all.
            n_finite > 20,
            "only {n_finite} finite comparisons across four seeds — the sweep is not reaching the scorer"
        );
        assert!(
            worst < 1e-9,
            "the fast carried-CLV scorer and the from-scratch peel disagree by {worst:e} over \
             {n_finite} candidates — the incremental CLV combine is wrong"
        );
        // ⛔ NON-VACUITY on the fixtures: without gapped columns the carried CLV never handles a
        //    missing node, and the agreement above is about the easy case only.
        assert!(
            n_gapped_cols > 0,
            "none of the four simulated histories has a gapped column — the fixtures are degenerate"
        );
    }

    /// **`score_external_hprime` IS the from-scratch peel of the regrafted history — the fast path's
    /// whole claim, and BOTH legs are Rust.**
    ///
    /// ⛔ `regraft.rs` uses it as the `useFastLogSub` shortcut in place of `engine_likelihood`'s
    /// substitution half on `h′`. The two must agree, because the accept ratio differences the fast and
    /// slow halves — and a mismatch there is the #86/#90D WRONG-FACTOR class: `new_ll` from one target,
    /// `cur_ll` from another, with no crash and a plausible chain.
    ///
    /// ★ Fully self-contained: the reference leg is `engine_log_sub` over the history
    /// `build_carried_hprime` actually produces, so the test needs no TypeScript and survives the
    /// retirement unchanged.
    #[test]
    fn the_external_hprime_score_equals_the_from_scratch_peel_of_that_very_history() {
        let (q, pi) = jc();
        let tbl = ObsTable::default();
        let space = SubSpace::new(&q, &pi, MixtureCfg::trivial(), &tbl);
        let mut worst = 0.0f64;
        let mut compared = 0usize;

        for seed in [7u32, 11, 23, 42] {
            let d = simulated(seed);
            let base = Rc::new(History::from_data(&d));
            let mut nodes: Vec<Node> = get_tree_nodes(&base.tree).into_iter().collect();
            nodes.sort_unstable();
            for &j in &nodes {
                if degree(j, &base.tree) != 3 {
                    continue;
                }
                // ⚠ SORTED — the W11-1 `neighbours_of` canonicalisation census does not exempt test code.
                let mut x_nbrs = neighbours_of(j, &base.tree);
                x_nbrs.sort_unstable();
                for &x in &x_nbrs {
                    let scorer = match CarriedClvScorer::new(Rc::clone(&base), j, x, space) {
                        Some(s) => s,
                        None => continue,
                    };
                    let mut nbrs = neighbours_of(j, &base.tree);
                    nbrs.sort_unstable();
                    for c in enumerate_attachment_candidates(&base.tree, j, x, &nbrs) {
                        let (l, n) = (c.l, c.n);
                        let l_ef = match base.branch_length.get(&make_branch_key(l, n)) {
                            Some(&v) => v,
                            None => continue,
                        };
                        // ⚠⚠ ASYMMETRIC split fractions, and that is load-bearing. ✔ MEASURED: at the
                        //   MIDPOINT (`l_em = 0.5·l_ef`) the two half-edges `l_lm` and `l_mn` are EQUAL,
                        //   so swapping the `down_len`/`rest_len` assignment — the directional message
                        //   routing this function exists to get right — is a complete no-op and leaves
                        //   the test green. A midpoint-only sweep cannot see the routing at all.
                        for &u in &[0.2f64, 0.5, 0.75] {
                        let l_em = u * l_ef;
                        let hp = match build_carried_hprime(scorer.i_anchor, j, x, l, n, &*base, l_em, scorer.l_jx) {
                            Some(h) => h,
                            None => continue,
                        };
                        let fast = scorer.score_external_hprime(&hp, j, l, n);
                        if !fast.is_finite() {
                            continue;
                        }
                        let slow = log_sub_history(&hp, &q, &pi, &tbl);
                        assert!(slow.is_finite(), "the from-scratch peel of h′ is not finite");
                        let dd = (fast - slow).abs();
                        assert!(
                            dd <= 1e-9 * slow.abs().max(1.0),
                            "seed {seed} j={j} x={x} (l,n)=({l},{n}) u={u}: fast {fast} vs peel {slow} (Δ {dd:.3e})"
                        );
                        worst = worst.max(dd);
                        compared += 1;
                        }
                    }
                }
            }
        }
        // ⛔ NON-VACUITY: a sweep that compared nothing would pass silently, and the candidate
        //    enumeration is exactly the step that can quietly return empty.
        assert!(compared >= 20, "only {compared} candidates compared — the sweep is near-empty");
        println!("score_external_hprime vs from-scratch peel: {compared} candidates, worst |Δ| = {worst:.3e}");
    }
}
