//! Attachment-point enumeration + the uniform / likelihood / distance attach policies.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;
use std::rc::Rc;

/// A candidate target branch, oriented for the graft: `i` = j's neighbour on the target side,
/// `k` = j's other (kept-sibling) neighbour, `(l,n)` = the target edge with `l` on the j-side.
#[derive(Clone, Copy)]
pub(crate) struct OrientedCandidate {
    pub(crate) target_branch: BranchKey,
    pub(crate) i: Node,
    pub(crate) k: Node,
    pub(crate) l: Node,
    pub(crate) n: Node,
}

/// The sampled attachment `(j,x,i,k,l,n,targetBranch)` — port of `ts/mcmc-runner.ts AttachmentPoint`.
#[derive(Clone, Copy, Serialize)]
pub struct AttachmentPoint {
    pub(crate) j: Node,
    pub(crate) x: Node,
    pub(crate) i: Node,
    pub(crate) k: Node,
    pub(crate) l: Node,
    pub(crate) n: Node,
    #[serde(rename = "targetBranch")]
    pub(crate) target_branch: BranchKey,
}

/// Port of `neighboursOf`: nodes sharing an edge with `j` (tree-Set order; callers CANONICAL-sort
/// before any rng-indexed pick).
pub(crate) fn neighbours_of(j: Node, tree: &Tree) -> Vec<Node> {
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
pub(crate) fn reachable_from_excluding_edge(tree: &Tree, start: Node, excluded_edge: BranchKey) -> FxHashSet<Node> {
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
pub(crate) fn orient_gibbs_target(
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
pub(crate) fn enumerate_attachment_candidates(tree: &Tree, j: Node, x: Node, neighbours: &[Node]) -> Vec<OrientedCandidate> {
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
pub(crate) fn propose_attachment_point<R: FnMut() -> f64>(rng: &mut R, history: &History) -> Option<AttachmentPoint> {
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
pub(crate) fn pick_proportional_log<R: FnMut() -> f64>(rng: &mut R, log_w: &[f64]) -> i64 {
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
pub(crate) fn selection_log_q(log_w: &[f64], idx: usize) -> f64 {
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
pub(crate) fn candidate_logit(scorer: &Option<CarriedClvScorer>, c: &OrientedCandidate, beta: f64) -> f64 {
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

/// The per-candidate selection logits for a host, matching TS `scoreAll` (ts/mcmc-runner.ts):
/// `β·score_edge` (the fast carried-CLV up-down peel) for EVERY host.  O3a-perf removed the old
/// degenerate-mixture exact fallback: it worked around the O3A `||`-falsy-zero bug in TS's log-space
/// `computeFelsensteinMatrix` (the engine never had the bug — `column_log_profile_into` reads the
/// log-transition directly, keeping the +I invariant class's identity-diagonal `log 1 = 0`), which is
/// now fixed (`?? -Infinity`), so `score_edge == exact` to the log-vs-prob floor on degenerate hosts
/// too (guard-audit P3), exactly as on non-degenerate hosts.  Both tiers run the same fast peel ⇒
/// byte-identical.
///
/// ★ B3 step 2 — takes a [`ProposalSpace`], not a loose `(q, pi, mix, table)`.  This is the SELECTION
/// scorer: it peels over the PROPOSAL generator, so handing it the TARGET space (RASER's m·A compound
/// table against the base-A `scorer_q`) is now a compile error.  That mis-wire is BMTR's measured
/// `carried_clv.rs` "len is 20 but the index is 20" panic.
pub(crate) fn candidate_logits_for_host(
    host: &Rc<History>, j: Node, x: Node, cands: &[OrientedCandidate], beta: f64, space: ProposalSpace,
) -> Vec<f64> {
    // A1: hand the scorer a cheap Rc bump of the caller's shared history (no per-call deep clone).
    let scorer = CarriedClvScorer::new(Rc::clone(host), j, x, space.sub());
    cands.iter().map(|c| candidate_logit(&scorer, c, beta)).collect()
}

/// Port of `likelihoodWeightedAttachmentProposal.sample` (ts/mcmc-runner.ts:807): SAME canonical
/// `j` (1 draw) + `x` (1 draw) picks as the uniform policy, then select the target edge
/// `∝ exp(β·scoreEdge)` (1 draw).  Returns `None` (with the matching partial rng budget) on a
/// degenerate tree or when no candidate is scorable.
/// INC-O3b-perf (Lever D): also returns the forward candidate set + its selection logits, so the paired
/// `attach_log_hr_likelihood` can reuse them (the forward log q is over this SAME (history,j,x)) instead of
/// rebuilding a 2nd `CarriedClvScorer` + re-running the ~O(C·N·A²) up-down sweep. Byte-identical reuse.
pub(crate) fn propose_attachment_point_likelihood<R: FnMut() -> f64>(
    rng: &mut R, history: &Rc<History>, beta: f64, space: ProposalSpace,
) -> Option<(AttachmentPoint, Vec<OrientedCandidate>, Vec<f64>)> {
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
    let log_ws: Vec<f64> = candidate_logits_for_host(history, j, x, &candidates, beta, space);
    let idx = pick_proportional_log(rng, &log_ws);
    if idx < 0 {
        return None; // no scorable candidate
    }
    let c = candidates[idx as usize];
    let ap = AttachmentPoint { j, x, i: c.i, k: c.k, l: c.l, n: c.n, target_branch: c.target_branch };
    Some((ap, candidates, log_ws)) // candidates + logits handed to attach_log_hr_likelihood (Lever D reuse)
}

/// Port of `likelihoodWeightedAttachmentProposal.logHRContribution` (ts/mcmc-runner.ts:832):
/// `log q(rev) − log q(fwd)` — forward over `history`'s candidates around `(j,x)` at the chosen
/// `(l,n)`, reverse over `h_prime`'s candidates around `(m=j,x)` at the return target `(i,k)`.
/// Returns `−∞` (⇒ reject) when either target is absent from its candidate set (TS throws there)
/// or a selection density is non-finite.  Deterministic (no rng).
#[allow(clippy::too_many_arguments)]
pub(crate) fn attach_log_hr_likelihood(
    history: &Rc<History>, h_prime: &Rc<History>, i: Node, j: Node, x: Node, k: Node, l: Node, n: Node,
    beta: f64, space: ProposalSpace,
    // INC-O3b-perf (Lever D): the forward (candidate set, logits) the selection already computed on this
    // identical (history,j,x).  `Some` ⇒ reuse (byte-identical to recomputing — the logits are a pure fn of
    // (history,j,x) + the candidate enumeration, which is deterministic); `None` ⇒ recompute (the only
    // caller without a preceding likelihood propose).  Avoids a 2nd ~O(C·N·A²) up-down sweep per move.
    fwd_precomp: Option<(&[OrientedCandidate], &[f64])>,
) -> f64 {
    let m = j; // the slid node reuses j's index in h'
    // forward q over history's candidate set around (j,x).
    let (fc_owned, fl_owned);
    let (fwd_cands, fwd_ls): (&[OrientedCandidate], &[f64]) = match fwd_precomp {
        Some((c, ls)) => (c, ls),
        None => {
            let mut neigh_f = neighbours_of(j, &history.tree);
            neigh_f.sort_unstable();
            fc_owned = enumerate_attachment_candidates(&history.tree, j, x, &neigh_f);
            fl_owned = candidate_logits_for_host(history, j, x, &fc_owned, beta, space);
            (fc_owned.as_slice(), fl_owned.as_slice())
        }
    };
    let ln_key = make_branch_key(l, n);
    let fwd_idx = match fwd_cands.iter().position(|c| c.target_branch == ln_key) {
        Some(ix) => ix,
        None => return f64::NEG_INFINITY, // TS throws → reject
    };
    let log_q_fwd = selection_log_q(fwd_ls, fwd_idx);
    // reverse q over h_prime's candidate set around (m,x); return target is the merged (i,k) edge.
    let mut neigh_r = neighbours_of(m, &h_prime.tree);
    neigh_r.sort_unstable();
    let rev_cands = enumerate_attachment_candidates(&h_prime.tree, m, x, &neigh_r);
    let rev_ls: Vec<f64> = candidate_logits_for_host(h_prime, m, x, &rev_cands, beta, space);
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

// ── §X5a distance-weighted attachment proposal (ts/mcmc-runner.ts:548-666) ──────────────────────────
// The SlideNode family's attach seam: a non-uniform target density over the SAME `(j,x)` prune as the
// uniform policy, so slideNode/slideNodeAlign are literally pruneGraft/pruneGraftAlign under this proposal.

/// `weight(dist)` (ts/mcmc-runner.ts:591): `decay^(d-1)` for `1 ≤ d ≤ reach`, else 0.  det-math `pow`
/// (= TS `Util.pow`) ⇒ native⇔wasm bit-identical (NOT `powi`).
#[inline]
pub(crate) fn slide_weight(d: f64, reach: f64, decay: f64) -> f64 {
    if d >= 1.0 && d <= reach { decay.dpowf(d - 1.0) } else { 0.0 }
}

/// `normalizer` (ts/mcmc-runner.ts:596): Σ over the canonical candidate set of `weight(dist(node, c.l))`,
/// `c.l` the candidate's NEAR endpoint, distances = BFS hop-depths from `node`.
pub(crate) fn slide_normalizer(tree: &Tree, node: Node, x: Node, neighbours: &[Node], reach: f64, decay: f64) -> f64 {
    let cands = enumerate_attachment_candidates(tree, node, x, neighbours);
    let depths = bfs_node_depths(tree, node);
    let mut z = 0.0;
    for c in &cands {
        z += slide_weight(*depths.get(&c.l).unwrap(), reach, decay);
    }
    z
}

/// Port of `distanceWeightedAttachmentProposal.sample` (ts/mcmc-runner.ts:607): j(1 draw) + x(1 draw)
/// uniform over the CANONICAL sorted internal nodes / neighbours (identical to the uniform policy's first
/// two draws), then the target `∝ weight(dist)` (1 draw) via the cumulative pick.  Returns None (with the
/// matching partial rng budget) on a degenerate tree or when no candidate falls within `reach` (Z ≤ 0).
pub(crate) fn propose_attachment_point_distance<R: FnMut() -> f64>(rng: &mut R, history: &History, reach: f64, decay: f64) -> Option<AttachmentPoint> {
    let nodes = get_tree_nodes(&history.tree);
    let mut internal_nodes: Vec<Node> = nodes.iter().copied().filter(|&n| degree(n, &history.tree) >= 3).collect();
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
    let depths = bfs_node_depths(&history.tree, j);
    let weights: Vec<f64> = candidates.iter().map(|c| slide_weight(*depths.get(&c.l).unwrap(), reach, decay)).collect();
    let z: f64 = weights.iter().sum();
    if !(z > 0.0) {
        return None; // no candidate within reach
    }
    // Cumulative ∝-weight pick (ts:633-638): the loop skips zero-weight candidates and always lands on a
    // positive one; the subtraction order IS the TS order (ascending candidate index).
    let mut u = rng() * z;
    let mut idx = 0usize;
    while idx < weights.len() - 1 && u >= weights[idx] {
        u -= weights[idx];
        idx += 1;
    }
    let c = candidates[idx];
    Some(AttachmentPoint { j, x, i: c.i, k: c.k, l: c.l, n: c.n, target_branch: c.target_branch })
}

/// Port of `distanceWeightedAttachmentProposal.logHRContribution` (ts/mcmc-runner.ts:645): `log Z_fwd −
/// log Z_rev` (the chosen-target weights + uniform node/neighbour factors all cancel).  The reverse pendant
/// `(m=j, x)` MUST exist in `h_prime` (TS throws there → reject).  `−∞` if either normaliser is ≤ 0.
/// Deterministic (no rng).
pub(crate) fn distance_attach_log_hr(history: &History, h_prime: &History, j: Node, x: Node, reach: f64, decay: f64) -> f64 {
    let m = j; // the slid node reuses j's index in h'
    if !h_prime.tree.contains(&make_branch_key(m, x)) {
        return f64::NEG_INFINITY; // TS throws → reject
    }
    let mut neigh_f = neighbours_of(j, &history.tree);
    neigh_f.sort_unstable();
    let z_fwd = slide_normalizer(&history.tree, j, x, &neigh_f, reach, decay);
    let mut neigh_r = neighbours_of(m, &h_prime.tree);
    neigh_r.sort_unstable();
    let z_rev = slide_normalizer(&h_prime.tree, m, x, &neigh_r, reach, decay);
    if !(z_fwd > 0.0) || !(z_rev > 0.0) {
        return f64::NEG_INFINITY;
    }
    z_fwd.dln() - z_rev.dln()
}

/// Port of `ts/smide.ts TransposeSmideStatePath`: swap I↔D (order preserved — a transposed
/// alignment relabels insert↔delete but reads the same columns left→right).
pub(crate) fn transpose_smide_state_path(path: &[u8]) -> Vec<u8> {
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
pub(crate) fn get_pair(msa: &[Vec<(Node, usize)>], m: Node, n: Node) -> Vec<[usize; 2]> {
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

// ============================================================================
// ★★ W12 port of `ts/__tests__/slidenode-attachment.test.ts` — the DISTANCE-weighted attachment policy.
//
// ✔ MEASURED: `attach.rs` has **no `#[cfg(test)]` module at all**, and `slide_weight`,
// `slide_normalizer`, `propose_attachment_point_distance` and `distance_attach_log_hr` have ZERO test
// callers.  The Hastings contribution `log Z_fwd − log Z_rev` is DB-load-bearing: it is the only thing
// correcting for the fact that a slide's forward and reverse candidate sets have different sizes.
// ============================================================================
// ⛔⛔ PLACED ABOVE THE FIRST `#[cfg(test)]`, AND THAT IS LOAD-BEARING, NOT TIDINESS.
// Every source census in this crate truncates a file at its first column-0 `#[cfg(test)]`
// (`engine::source_census::production_src`).  This recorder was first APPENDED AT EOF, which put
// it below the test module already at line ~470 — so it compiled and ran correctly (the cfg
// applies to its own item, not to the rest of the file) while being INVISIBLE to every census.
// ✔ `global_state::census` caught it immediately, reporting the freshly-added `ATTACH_REC` row as
// STALE.  ★ Third recorded instance of this trap in this estate (after I7a's five `SampledSlots`
// impls and R-0's own probe); the repair is correct PLACEMENT, never a smarter predicate.

// ─────────────────────────────────────────────────────────────────────────────────────────────
// `--nn-log-trajectories` (EvolBrew 0D) — the attachment-SELECTION trajectory recorder.
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// One recorded forward attachment selection — the port of `ts/mcmc-runner.ts ReattachTrace`
/// joined with the `iter`/`accepted`/`logHR` the reference's `onProposal` supplies.
///
/// ⛔ ONLY THE LIKELIHOOD-WEIGHTED POLICY POPULATES IT, and that is the reference's rule rather
/// than a native convenience: `ts/mcmc-runner.ts:3763` builds the trace from `selectionSink`,
/// which `:3105` fills only `if (opts.logTrajectory)` and only on the likelihood proposer, so the
/// uniform / distance / nn policies leave it undefined and write nothing.
///
/// ⚠ `log_hr` may be non-finite on a structural reject; the reference's row types it
/// `number | null` and the writer emits `null` for a non-finite value, so the two agree.
#[derive(Clone)]
pub(crate) struct AttachSelectionRow {
    /// The MCMC loop index, stamped by `run.rs` (the move does not know it).  The reference's
    /// `onProposal` passes its RAW 0-based index, so this is 0-based too.
    ///
    /// ⛔ The pre-stamp sentinel is `usize::MAX`, NOT 0: iteration 0 is a legitimate value, so a
    /// `0` sentinel would leave the first iteration's rows looking unstamped and the NEXT
    /// iteration would overwrite them.
    pub(crate) iter: usize,
    /// The engine move code — the row's `moveType` is rendered from it by the writer.
    pub(crate) move_type: u8,
    pub(crate) accepted: bool,
    pub(crate) log_hr: f64,
    /// The internal node pruned from.
    pub(crate) j: Node,
    /// The pruned subtree root.
    pub(crate) x: Node,
    /// Forward candidate target branches, in ENUMERATION order (not sorted) — the reference's
    /// `selectionSink.cands.map(c => c.targetBranch)`.
    pub(crate) cand_branches: Vec<BranchKey>,
    /// Per-candidate forward selection logit, index-aligned with `cand_branches`.
    pub(crate) log_ws: Vec<f64>,
    /// Index into `cand_branches` of the selected candidate.
    pub(crate) chosen_idx: usize,
}

thread_local! {
    /// `(armed, rows)` — see [`attach_rec_arm`].
    pub(crate) static ATTACH_REC: std::cell::RefCell<(bool, Vec<AttachSelectionRow>)> =
        const { std::cell::RefCell::new((false, Vec::new())) };
}

/// Arm (or disarm) the recorder and drop anything already held.  Called by `run.rs` at loop start.
pub(crate) fn attach_rec_arm(on: bool) {
    ATTACH_REC.with(|c| {
        let mut r = c.borrow_mut();
        r.0 = on;
        r.1 = Vec::new();
    });
}

/// Take the recorded rows and disarm.  Called by `run.rs` after the loop.
pub(crate) fn attach_rec_take() -> Vec<AttachSelectionRow> {
    ATTACH_REC.with(|c| {
        let mut r = c.borrow_mut();
        r.0 = false;
        std::mem::take(&mut r.1)
    })
}

/// The move codes the recorder is WIRED into — the declared census.
///
/// ⛔ CHECKED, not trusted: `the_attach_recorder_census_is_declared` runs a chain and requires
/// every recorded row's `move_type` to be in this list, so a renumbering fails loudly instead of
/// silently mis-labelling a row the offline replay would then join on the wrong move.
pub(crate) fn attach_rows_move_types() -> &'static [u8] {
    &[9, 116] // reattachMtm, batchReattach
}

/// Record one forward attachment selection.
///
/// ⛔ Inert (one borrow + a bool test) unless armed, so an ordinary run pays nothing and changes
/// nothing — and it consumes NO rng and reads only values the selection already computed, which is
/// what makes the reference's "pure SINK" claim true here too.  ✔ MEASURED on the reference: with
/// and without `--nn-log-trajectories` the full `--trace --thinning 1` AND `-o` are byte-identical.
///
/// `iter` is stamped later by `run.rs`; the move leaves the `usize::MAX` sentinel.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_attach_selection(
    move_type: u8, accepted: bool, log_hr: f64, j: Node, x: Node,
    cands: &[OrientedCandidate], log_ws: &[f64], chosen_idx: usize,
) {
    ATTACH_REC.with(|c| {
        let mut r = c.borrow_mut();
        if !r.0 {
            return;
        }
        r.1.push(AttachSelectionRow {
            iter: usize::MAX,
            move_type,
            accepted,
            log_hr,
            j,
            x,
            cand_branches: cands.iter().map(|c| c.target_branch).collect(),
            log_ws: log_ws.to_vec(),
            chosen_idx,
        });
    });
}

/// Stamp the 1-based iteration onto every row recorded since the last call.  `run.rs` calls this
/// once per iteration, AFTER the move returns.
///
/// ⚠ It stamps only rows still carrying the `usize::MAX` sentinel, so a move that recorded twice in one
/// iteration (the BMTR batched path can) gets the same `iter` on both rows, matching the
/// reference's per-proposal `onProposal(iter, …)`.
pub(crate) fn attach_rec_stamp_iter(iter: usize) {
    ATTACH_REC.with(|c| {
        let mut r = c.borrow_mut();
        if !r.0 {
            return;
        }
        for row in r.1.iter_mut().rev() {
            if row.iter != usize::MAX {
                break;
            }
            row.iter = iter;
        }
    });
}

#[cfg(test)]
mod distance_attach_tests {
    use super::*;

    /// A 6-leaf balanced tree, so a slide has candidates at several hop distances.
    fn tree6() -> History {
        let ung = vec![[0usize, 0]];
        let d = HistoryData {
            edges: vec![[0, 6], [1, 6], [2, 7], [3, 7], [6, 8], [7, 8], [4, 9], [5, 9], [8, 9]],
            branch_length: vec![
                (0, 6, 0.3), (1, 6, 0.3), (2, 7, 0.3), (3, 7, 0.3),
                (6, 8, 0.2), (7, 8, 0.2), (4, 9, 0.3), (5, 9, 0.3), (8, 9, 0.2),
            ],
            seq_len: (0..10).map(|n| (n as Node, 1usize)).collect(),
            seqs: (0..6).map(|n| (n as Node, vec![0u32])).collect(),
            pairwise: vec![
                PairwiseData { lo: 0, hi: 6, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 6, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 7, pairs: ung.clone() },
                PairwiseData { lo: 3, hi: 7, pairs: ung.clone() },
                PairwiseData { lo: 6, hi: 8, pairs: ung.clone() },
                PairwiseData { lo: 7, hi: 8, pairs: ung.clone() },
                PairwiseData { lo: 4, hi: 9, pairs: ung.clone() },
                PairwiseData { lo: 5, hi: 9, pairs: ung.clone() },
                PairwiseData { lo: 8, hi: 9, pairs: ung },
            ],
        };
        History::from_data(&d)
    }

    /// **`slide_weight` is a geometric decay on HOP DISTANCE, zero outside `[1, reach]`.**
    ///
    /// ⛔ The `d >= 1.0` floor is the one that matters: distance 0 is the slid node ITSELF, so admitting
    /// it would let the move "slide" to where it already is and the forward/reverse normalisers would
    /// count a candidate that is not a move. ⚠ And the upper cut is a HARD zero, not a small weight —
    /// the whole point of `reach` is that the candidate set is FINITE, which is what makes `Z` a sum
    /// rather than a series.
    #[test]
    fn the_slide_weight_is_a_geometric_decay_inside_the_reach_and_zero_outside() {
        let (reach, decay) = (3.0f64, 0.5f64);
        assert_eq!(slide_weight(0.0, reach, decay), 0.0, "distance 0 (the node itself) must have no weight");
        for (d, want) in [(1.0f64, 1.0f64), (2.0, 0.5), (3.0, 0.25)] {
            assert!((slide_weight(d, reach, decay) - want).abs() < 1e-12, "d={d}");
        }
        assert_eq!(slide_weight(4.0, reach, decay), 0.0, "beyond the reach must be a HARD zero");
        // ⚠ At decay = 1 the policy is UNIFORM over the reachable set — the configuration that makes
        //   `log Z_fwd − log Z_rev` a pure CANDIDATE-COUNT ratio, which is the next test's anchor.
        for d in [1.0f64, 2.0, 3.0] {
            assert_eq!(slide_weight(d, reach, 1.0), 1.0, "decay=1 must be flat at d={d}");
        }
    }

    /// **At `decay = 1` the Hastings contribution IS the log-ratio of CANDIDATE COUNTS.**
    ///
    /// ⛔ The anchor that makes the general case checkable: with a flat weight, `Z` is just the number
    /// of candidates within reach, so `log Z_fwd − log Z_rev` reduces to a quantity computable
    /// independently of the weighting code. A proposal that forgot the reverse normaliser entirely
    /// would still be finite and would still look like a sensible Hastings term.
    #[test]
    fn at_a_flat_decay_the_hastings_term_is_the_log_ratio_of_candidate_counts() {
        // ⚠ The CATERPILLAR, not the balanced tree: ✔ measured, on a 6-leaf balanced tree EVERY
        //   candidate of every (j,x) sits at hop depth 1, so `reach` cannot shrink the set and `decay`
        //   cannot tilt it — the distance policy degenerates to the uniform one and the fixture proves
        //   nothing about either knob. The caterpillar gives depths 1, 2 and 3.
        let h = cat8();
        let (reach, decay) = (10.0f64, 1.0f64); // reach beyond the tree ⇒ every candidate counts
        let (j, x) = (9u32, 2u32);

        let mut nf = neighbours_of(j, &h.tree);
        nf.sort_unstable();
        let z_fwd = slide_normalizer(&h.tree, j, x, &nf, reach, decay);
        let n_fwd = enumerate_attachment_candidates(&h.tree, j, x, &nf).len();
        assert!(n_fwd > 1, "only {n_fwd} candidates — the fixture cannot exercise a ratio");
        assert!((z_fwd - n_fwd as f64).abs() < 1e-12, "flat Z {z_fwd} != candidate count {n_fwd}");

        // The reverse direction on the SAME tree (a self-move) must give a ratio of exactly 0.
        let hr = distance_attach_log_hr(&h, &h, j, x, reach, decay);
        assert!((hr - 0.0).abs() < 1e-12, "a self-move's Hastings contribution is {hr}, not 0");

        // ★★ THE REVERSE NORMALISER MUST BE READ, and a SELF-MOVE cannot show that — there
        //    `Z_rev == Z_fwd` whatever the code does. ✔ MEASURED: pinning `z_rev = z_fwd` leaves every
        //    other assertion here green. So the test uses an `h_prime` whose neighbourhood around `j`
        //    genuinely differs (a 7th leaf hung off node 9, which both widens its degree and adds
        //    candidates), and requires the contribution to be NON-ZERO.
        let mut h3 = h.clone();
        h3.tree.remove(&make_branch_key(6, 12)); // one fewer candidate edge in the far subtree
        let hr3 = distance_attach_log_hr(&h, &h3, j, x, reach, decay);
        assert!(hr3.is_finite(), "the asymmetric Hastings contribution is {hr3}");
        assert!(hr3.abs() > 1e-9, "Z_fwd and Z_rev agree on an asymmetric pair — the reverse is not read");
        // And it IS the log-ratio of the two counts, computed independently.
        let mut nr = neighbours_of(j, &h3.tree);
        nr.sort_unstable();
        let n_rev = enumerate_attachment_candidates(&h3.tree, j, x, &nr).len();
        assert_ne!(n_rev, n_fwd, "the two candidate sets are the same size — the fixture is symmetric");
        let want = (n_fwd as f64).dln() - (n_rev as f64).dln();
        assert!((hr3 - want).abs() < 1e-12, "Hastings {hr3} != log({n_fwd}/{n_rev}) = {want}");

        // ⛔ NON-VACUITY: with a FINITE reach the two normalisers must be able to DIFFER, or the
        //    identity above holds for an uninteresting reason.
        let tight = slide_normalizer(&h.tree, j, x, &nf, 1.0, decay);
        assert!(tight < z_fwd, "reach = 1 did not shrink the candidate set ({tight} vs {z_fwd})");
        assert!(tight > 0.0, "reach = 1 left NO candidates — the fixture is too small");
        // ⛔ And `decay` must TILT the normaliser: at 0.5 the depth-2 and depth-3 candidates are
        //    down-weighted, so Z falls strictly below the flat count. Without a fixture carrying
        //    several depths this knob is unobservable.
        let tilted = slide_normalizer(&h.tree, j, x, &nf, reach, 0.5);
        assert!(tilted < z_fwd - 1e-9, "decay = 0.5 did not tilt Z ({tilted} vs {z_fwd})");
        assert!(tilted > 0.0, "decay = 0.5 zeroed Z");
    }

    /// **A missing reverse pendant is a REJECTION, not a panic — and a dead normaliser is `−∞`.**
    ///
    /// ⚠ The reference THROWS there and the runner catches it into a reject; the port returns `−∞`
    /// instead, which reaches the same accept decision without an unwind. ⛔ Pinned because the two are
    /// only equivalent as long as `−∞` really does reject: a `NaN` (from, say, `log 0 − log 0`) would
    /// compare false in both directions and the move would be silently ACCEPTED or REJECTED depending
    /// on the comparison's spelling.
    #[test]
    fn a_missing_reverse_pendant_or_a_dead_normaliser_rejects_rather_than_panicking() {
        let h = cat8();
        // `h_prime` without the (j,x) edge: the reverse pendant does not exist.
        let mut h2 = h.clone();
        h2.tree.remove(&make_branch_key(9, 2));
        let hr = distance_attach_log_hr(&h, &h2, 9, 2, 10.0, 1.0);
        assert_eq!(hr, f64::NEG_INFINITY, "a missing reverse pendant scored {hr}");
        assert!(!hr.is_nan(), "the refusal is NaN, which does not reliably reject");

        // A reach below 1 admits NO candidate ⇒ Z = 0 ⇒ −∞ rather than a divide-by-zero.
        let dead = distance_attach_log_hr(&h, &h, 9, 2, 0.5, 1.0);
        assert_eq!(dead, f64::NEG_INFINITY, "a zero normaliser scored {dead}");

        // And the proposal itself declines rather than panicking when nothing is in reach.
        let mut rng = MersenneTwister::new(5);
        assert!(
            propose_attachment_point_distance(&mut || rng.random(), &h, 0.5, 1.0).is_none(),
            "a zero-reach proposal returned a point"
        );
        // ⛔ NON-VACUITY: at a real reach it DOES propose, or "declines" is a statement about a
        //    function that never succeeds.
        let mut rng2 = MersenneTwister::new(5);
        assert!(
            propose_attachment_point_distance(&mut || rng2.random(), &h, 10.0, 0.5).is_some(),
            "the proposal never succeeds even at a full reach"
        );
    }
    fn cat8() -> History {
        // Caterpillar: 0,1 on 8; then 2 on 9, 3 on 10, 4 on 11, 5 on 12, with the spine 8-9-10-11-12.
        let ung = vec![[0usize, 0]];
        let mut edges = vec![[0u32, 8u32], [1, 8], [8, 9], [2, 9], [9, 10], [3, 10], [10, 11], [4, 11], [11, 12], [5, 12], [6, 12]];
        edges.sort();
        let bl: Vec<(u32, u32, f64)> = edges.iter().map(|e| (e[0], e[1], 0.3)).collect();
        let pw: Vec<PairwiseData> = edges.iter().map(|e| PairwiseData { lo: e[0], hi: e[1], pairs: ung.clone() }).collect();
        let d = HistoryData {
            edges,
            branch_length: bl,
            seq_len: (0..13).map(|n| (n as Node, 1usize)).collect(),
            seqs: (0..7).map(|n| (n as Node, vec![0u32])).collect(),
            pairwise: pw,
        };
        History::from_data(&d)
    }

}

#[cfg(test)]
mod attach_rec_tests {
    use super::*;

    fn cand(lo: Node, hi: Node) -> OrientedCandidate {
        OrientedCandidate { target_branch: make_branch_key(lo, hi), i: lo, k: hi, l: lo, n: hi }
    }

    /// ⛔ ITERATION 0 MUST SURVIVE STAMPING — the defect a chain-driven census CANNOT see.
    ///
    /// The recorder stamps `iter` after the move returns, so a row needs a "not yet stamped"
    /// sentinel.  `0` is the obvious choice and is WRONG, because iteration 0 is a legitimate
    /// index: the first iteration's rows would read as unstamped and the SECOND iteration would
    /// overwrite them — every row `>= 1`, nothing else out of place.
    ///
    /// ⚠ And a chain cannot test it: whether iteration 0 records a row at all depends on the
    /// fixture (the reference's own first row reads `"iter":1`).  So it is tested here, directly.
    #[test]
    fn iteration_zero_survives_stamping() {
        attach_rec_arm(true);
        record_attach_selection(9, false, -1.0, 2, 0, &[cand(1, 2), cand(3, 5)], &[-1.0, -2.0], 1);
        attach_rec_stamp_iter(0);
        record_attach_selection(9, true, -0.5, 4, 1, &[cand(2, 6)], &[-0.25], 0);
        attach_rec_stamp_iter(1);
        let rows = attach_rec_take();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].iter, 0, "iteration 0 was overwritten — the sentinel collides with it");
        assert_eq!(rows[1].iter, 1, "the second row took the wrong iteration");
        // The stamp must not reach BACK past an already-stamped row.
        assert_eq!(rows[0].chosen_idx, 1);
        assert_eq!(rows[1].chosen_idx, 0);
    }

    /// Disarmed is the default, and taking disarms — so a second chain on this thread cannot
    /// inherit the first's rows (the property `global_state.rs` declares in place of an RAII guard).
    #[test]
    fn the_recorder_is_inert_until_armed_and_disarms_on_take() {
        attach_rec_arm(false);
        record_attach_selection(9, false, -1.0, 2, 0, &[cand(1, 2)], &[-1.0], 0);
        assert!(attach_rec_take().is_empty(), "recorded while disarmed");

        attach_rec_arm(true);
        record_attach_selection(9, false, -1.0, 2, 0, &[cand(1, 2)], &[-1.0], 0);
        attach_rec_stamp_iter(7);
        assert_eq!(attach_rec_take().len(), 1);
        // `take` disarmed it, so a later record is dropped rather than joining the next run.
        record_attach_selection(9, false, -1.0, 2, 0, &[cand(1, 2)], &[-1.0], 0);
        assert!(attach_rec_take().is_empty(), "take did not disarm — a second run would inherit rows");
    }
}
