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
            // ⚠ The ONE accept in the crate that does NOT go through `kernel_accept`, and the reason
            // is structural rather than an oversight: this is a standalone §P2 validation driver with
            // no `CapCfg` at all, so routing it through the shared step would mean inventing a cap it
            // does not have.  It takes the NaN half of the contract directly instead, so the silent
            // `x < NaN` rejection cannot hide here either.
            assert!(!log_accept.is_nan(), "NaN logAccept in engine_branch_slide_chain (kernel bug)");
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

// ============================================================================
// ★★ W12 port of `ts/__tests__/statistical.test.ts`'s branch-length-move blocks.
//
// ⛔ MOST of that suite is ALREADY DISCHARGED and must NOT be re-ported: its forward/reverse
// density agreements (`logAlignNodesProb` recovers `AlignNodes` to 8 dp, `logSplitAndAlignProb`
// recovers `SplitAndAlign` to 10 dp, `logSampledPathsProb == SamplePaths`' own logProb) are
// asserted BIT-EXACTLY — `0.00e+0`, not 8-10 dp — by the existing `engine-logsub-parity` families
// over `align_nodes`/`log_align_nodes_prob`, `split_and_align`/`log_split_and_align_prob` and
// `sample_paths`/`log_sampled_paths_prob`.  Re-porting them would WEAKEN the claim.
//
// What is NOT discharged anywhere, and is the real deliverable, is the pair of CLOSED-FORM
// proposal pins over this file: `tree_scale`'s Jacobian and `branch_slide`'s symmetry.  Neither
// function had a single test caller.
// ============================================================================
#[cfg(test)]
mod branch_length_move_tests {
    use super::*;

    /// A 4-leaf history with a degree-3 internal node and DISTINCT branch lengths (so a move that
    /// scaled, swapped or dropped a branch cannot look right by coincidence).
    fn bl_fixture() -> History {
        History::from_data(&HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 5]],
            branch_length: vec![(0, 4, 0.11), (1, 4, 0.23), (2, 5, 0.37), (3, 5, 0.59), (4, 5, 0.71)],
            seq_len: vec![(0, 2), (1, 2), (2, 2), (3, 2), (4, 2), (5, 2)],
            seqs: vec![(0, vec![0, 1]), (1, vec![1, 0]), (2, vec![0, 0]), (3, vec![1, 1])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 4, pairs: vec![[0, 0], [1, 1]] },
                PairwiseData { lo: 1, hi: 4, pairs: vec![[0, 0], [1, 1]] },
                PairwiseData { lo: 2, hi: 5, pairs: vec![[0, 0], [1, 1]] },
                PairwiseData { lo: 3, hi: 5, pairs: vec![[0, 0], [1, 1]] },
                PairwiseData { lo: 4, hi: 5, pairs: vec![[0, 0], [1, 1]] },
            ],
        })
    }

    /// **`tree_scale`'s Hastings ratio is EXACTLY `n_branches · log α` — the Jacobian of the
    /// multiplicative scaling, closed form.**
    ///
    /// ⛔ The exponent is the DIMENSION, and getting it wrong is a silent wrong stationary law
    /// rather than a crash: an `(n−1)` or `(n+1)` exponent still gives a finite, plausible,
    /// negative-ish log-ratio and a chain that runs to completion with a biased tree-length
    /// marginal.  ⚠ Pinned by RECOVERING α from the ratio rather than by re-spelling the formula,
    /// and cross-checked against the per-branch scale factors — so the test states the PROPERTY
    /// (every branch was multiplied by the α the Jacobian claims) rather than copying the line.
    #[test]
    fn tree_scale_returns_the_dimension_times_log_alpha_jacobian() {
        let h = bl_fixture();
        let n = h.tree.len();
        assert_eq!(n, 5, "the fixture must have 5 branches or the exponent is not pinned at a value ≠ 1");
        let mut rng = MersenneTwister::new(2026);
        let mut saw_pos = false;
        let mut saw_neg = false;
        for _ in 0..200 {
            let (changes, log_hr) = tree_scale(&h, &mut rng, 0.3);
            assert_eq!(changes.len(), n, "tree_scale must rescale EVERY branch");
            // Recover α from the Jacobian, then require every branch to have been scaled by it.
            let alpha = (log_hr / n as f64).exp();
            for (bk, l_new) in &changes {
                let l_old = h.branch_length[bk];
                assert!(
                    (l_new / l_old - alpha).abs() < 1e-12,
                    "branch {bk:?} scaled by {} but the Jacobian implies α={alpha}",
                    l_new / l_old
                );
            }
            // ⛔ The WRONG exponents must disagree — else "n·logα" is unfalsifiable on this fixture.
            if log_hr > 1e-6 { saw_pos = true; }
            if log_hr < -1e-6 { saw_neg = true; }
            let la = log_hr / n as f64;
            if la.abs() > 1e-6 {
                assert!((log_hr - (n - 1) as f64 * la).abs() > 1e-9, "the n−1 exponent is indistinguishable");
                assert!((log_hr - (n + 1) as f64 * la).abs() > 1e-9, "the n+1 exponent is indistinguishable");
            }
        }
        // Non-vacuity: a move that only ever shrank (or only grew) could not detect a sign error.
        assert!(saw_pos && saw_neg, "the scaling never went both ways");
    }

    /// **`log α` is uniform on `[−A, A]` and costs EXACTLY ONE rng draw.**
    ///
    /// ⛔ The draw COUNT is the load-bearing half.  The proposal's statistics would survive a
    /// second draw unnoticed, but the rng stream would desync from the reference — and this
    /// project's whole cross-tier contract is bit-identity of the trajectory, not of the marginal.
    /// ⚠ The variance is checked against the CLOSED FORM `A²/3`, not a recorded number.
    #[test]
    fn the_tree_scale_proposal_is_log_uniform_on_the_bound_and_draws_one_value() {
        let h = bl_fixture();
        let n = h.tree.len() as f64;
        let a = 0.4_f64;

        // (1) draw count — the same seed must advance the stream by exactly one value per call.
        let mut rng_a = MersenneTwister::new(7);
        let (_, hr) = tree_scale(&h, &mut rng_a, a);
        let next_after_move = rng_a.random();
        let mut rng_b = MersenneTwister::new(7);
        let first = rng_b.random();
        let second = rng_b.random();
        assert!(
            ((first * 2.0 - 1.0) * a * n - hr).abs() < 1e-12,
            "the first rng value does not explain the Jacobian — the draw order moved"
        );
        assert_eq!(
            next_after_move.to_bits(),
            second.to_bits(),
            "tree_scale consumed more (or fewer) than exactly one rng value"
        );

        // (2) the law: mean 0, variance A²/3, hard support [−A, A], both ends approached.
        let mut rng = MersenneTwister::new(11);
        let m = 40_000usize;
        let (mut sum, mut sumsq, mut lo, mut hi) = (0.0f64, 0.0f64, f64::INFINITY, f64::NEG_INFINITY);
        for _ in 0..m {
            let (_, hr) = tree_scale(&h, &mut rng, a);
            let la = hr / n;
            assert!(la.abs() <= a + 1e-12, "log α = {la} escaped the bound ±{a}");
            sum += la;
            sumsq += la * la;
            lo = lo.min(la);
            hi = hi.max(la);
        }
        let mean = sum / m as f64;
        let var = sumsq / m as f64 - mean * mean;
        let want_var = a * a / 3.0;
        // ⚠ Tolerances DERIVED from the sampling error of M draws (σ/√M for the mean; the uniform's
        //   own 4th-moment variance for the variance), not chosen to fit.
        let se_mean = (want_var / m as f64).sqrt();
        assert!(mean.abs() < 5.0 * se_mean, "mean {mean} is {} s.e. from 0", mean.abs() / se_mean);
        assert!(
            (var - want_var).abs() < 0.03 * want_var,
            "variance {var} is not A²/3 = {want_var} — the proposal is not log-uniform on the bound"
        );
        assert!(lo < -0.97 * a && hi > 0.97 * a, "the support [{lo}, {hi}] does not reach ±{a}");
    }

    /// **`branch_slide` is length-PRESERVING and symmetric — its Q-ratio is 0 by construction.**
    ///
    /// ⛔⛔ **PLAN CORRECTION, MEASURED: the census row's claim that the two new lengths sum to the
    /// original "exactly" is FALSE in f64.**  `u·T + (1−u)·T` fails bit-exact equality with `T` for
    /// **5.6 %** of `(T, u)` draws (500 000 random pairs; worst relative error **0.98 ULP**), because
    /// `1−u` itself rounds and the two products round again.  ⇒ the honest assertion is preservation
    /// to **≤ 1 ULP**, and the exact-equality claim is pinned as NOT AVAILABLE rather than quietly
    /// weakened — a reader who assumed exactness would be wrong about the move, not about the test.
    /// ★ The symmetry that makes `logHR = 0` correct is a property of the PROPOSAL DENSITY (`u`
    /// uniform, and the reverse move draws `1−u` with the same density), which rounding does not
    /// touch.
    #[test]
    fn branch_slide_preserves_the_pair_sum_to_one_ulp_and_is_symmetric() {
        let h = bl_fixture();
        let mut rng = MersenneTwister::new(99);
        let mut exact = 0usize;
        let mut total = 0usize;
        let mut saw_below_half = false;
        let mut saw_above_half = false;
        for _ in 0..3000 {
            let (bk1, l1, bk2, l2) = branch_slide(&h, &mut rng).expect("the fixture has an internal node");
            assert_ne!(bk1, bk2, "branch_slide picked the same edge twice");
            let t = h.branch_length[&bk1] + h.branch_length[&bk2];
            let s = l1 + l2;
            assert!(l1 > 0.0 && l2 > 0.0, "branch_slide produced a non-positive length ({l1}, {l2})");
            let ulp = t * f64::EPSILON;
            assert!((s - t).abs() <= ulp, "the pair sum moved by {} > 1 ULP ({ulp})", (s - t).abs());
            total += 1;
            if s == t { exact += 1; }
            if l1 < 0.5 * t { saw_below_half = true; } else { saw_above_half = true; }
        }
        // ⚠ The measured fact, asserted so it cannot silently become "exact" (which would mean the
        //   formula changed) nor degrade: strictly between 0 and 100 % of draws are bit-exact.
        assert!(exact > 0, "not one draw preserved the sum exactly — the arithmetic changed");
        assert!(exact < total, "EVERY draw preserved the sum exactly — the row's claim became true, re-derive");
        assert!(saw_below_half && saw_above_half, "the split never explored both sides of the midpoint");
    }

    /// **`branch_slide` costs EXACTLY FOUR rng draws, in the order (node, idx1, idx2, u).**
    ///
    /// ⛔ Same class as the `tree_scale` draw-count pin and the reason it is separate: the returned
    /// VALUES are insensitive to a reordering of the first three draws on a symmetric fixture, while
    /// the rng stream is not — so a gate on the lengths alone cannot see a desync.
    #[test]
    fn branch_slide_draws_exactly_four_rng_values() {
        let h = bl_fixture();
        let mut rng_a = MersenneTwister::new(5);
        let got = branch_slide(&h, &mut rng_a).expect("the fixture has an internal node");
        let after = rng_a.random();
        let mut rng_b = MersenneTwister::new(5);
        let draws: Vec<f64> = (0..5).map(|_| rng_b.random()).collect();
        assert_eq!(after.to_bits(), draws[4].to_bits(), "branch_slide did not consume exactly 4 rng values");
        // The LAST of the four is `u`, and it is what splits the pair.
        let t = h.branch_length[&got.0] + h.branch_length[&got.2];
        assert!(
            (got.1 - draws[3] * t).abs() < 1e-15,
            "the 4th draw is not the split fraction — the draw ORDER moved"
        );
    }

    /// **A tree with no degree-≥2 node yields `None`, matching the reference's null return.**
    ///
    /// ⚠ The guard is a refusal, not a panic: a two-leaf tree is a legitimate state the chain can
    /// visit, and the runner treats `None` as "this move had nothing to do" rather than an error.
    #[test]
    fn branch_slide_returns_none_when_no_internal_node_has_two_neighbours() {
        let h = History::from_data(&HistoryData {
            edges: vec![[0, 1]],
            branch_length: vec![(0, 1, 0.4)],
            seq_len: vec![(0, 2), (1, 2)],
            seqs: vec![(0, vec![0, 1]), (1, vec![1, 0])],
            pairwise: vec![PairwiseData { lo: 0, hi: 1, pairs: vec![[0, 0], [1, 1]] }],
        });
        let mut rng = MersenneTwister::new(1);
        assert!(branch_slide(&h, &mut rng).is_none(), "a single-edge tree has no slide to make");
    }
}
