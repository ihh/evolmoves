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
