//! Branch-length moves: branchSlide, treeScale.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

/// One branch-length-slide proposal — port of `ts/mcmc.ts BranchSliding`.  Picks an
/// internal node `j` (uniform over degree≥2 nodes, ASCENDING id order), two
/// distinct neighbours `i,k` (ascending), and redistributes `ℓ_ij + ℓ_jk` by
/// `u ~ U(0,1)` keeping the sum.  Draws EXACTLY 4 rng values (j, idx1, idx2, u), in
/// that order.  Returns `(bk_ij, ℓ_ij', bk_jk, ℓ_jk')`; the Q-ratio is 0 (the total
/// length is preserved).  `None` (no eligible internal node/edge) matches TS's null.
pub(crate) fn branch_slide(h: &History, rng: &mut MersenneTwister) -> Option<(BranchKey, f64, BranchKey, f64)> {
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
        log_sub_history(&h, q_row_major, pi, &ObsTable::default()) + log_indel_history(&h, lambda, mu, r, 1.0);
    let mut trace = Vec::with_capacity(n);
    for _ in 0..n {
        if let Some((bk_ij, nv_ij, bk_jk, nv_jk)) = branch_slide(&h, &mut rng) {
            let old_ij = *h.branch_length.get(&bk_ij).unwrap();
            let old_jk = *h.branch_length.get(&bk_jk).unwrap();
            h.branch_length.insert(bk_ij, nv_ij);
            h.branch_length.insert(bk_jk, nv_jk);
            let new_ll =
                log_sub_history(&h, q_row_major, pi, &ObsTable::default()) + log_indel_history(&h, lambda, mu, r, 1.0);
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
pub(crate) fn tree_scale(h: &History, rng: &mut MersenneTwister, log_scale_bound: f64) -> (Vec<(BranchKey, f64)>, f64) {
    let log_alpha = (rng.random() * 2.0 - 1.0) * log_scale_bound;
    let alpha = log_alpha.dexp();
    let changes: Vec<(BranchKey, f64)> = h.branch_length.iter().map(|(&bk, &l)| (bk, l * alpha)).collect();
    let n_branches = h.tree.len() as f64;
    (changes, n_branches * log_alpha)
}
