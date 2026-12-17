//! ★★ **W5-4 — `_stat_ts_prior_marginal.test.ts`: does `treeScale`'s Hastings ratio carry a hidden
//! improper-uniform-prior assumption?**
//!
//! `tree_scale` multiplies EVERY branch by one `α` and returns `n·log α`.  That is the Jacobian of
//! the map, and it is correct ONLY if the accept then folds in the real prior ratio.  ⛔ If the move
//! silently assumed a flat prior on lengths — which is what `n·log α` alone would mean — the chain
//! would sample a DIFFERENT marginal while every output stayed finite, every length stayed positive,
//! and no structural check noticed.
//!
//! The target is made analytic by switching the likelihood off: with the per-branch prior
//! `Exp(rate)` and nothing else, each branch's marginal is exactly `Exp(rate)`.
//!
//! ⚠⚠ **THE FIXTURE IS A CONSTRUCTED `HistoryData` WITH EMPTY SEQUENCES**, which the register flags
//! as the one fixture detail that matters: no `parse_tree_and_msa` path produces length-0 leaves, so
//! they are built here.
//!
//! ⛔⛔ **BUT EMPTY SEQUENCES ARE NOT ENOUGH, and the register's reason for them is incomplete.**  It
//! says they make "the likelihood constant in branch lengths" — true of the SUBSTITUTION half and
//! FALSE of the INDEL half: TKF92 still scores the empty→empty alignment, and that probability
//! depends on `t`.  ✔ MEASURED: with the likelihood live the recovered law has exactly the right
//! SHAPE (method-of-moments 5.87 at n = 6) and a ~9 % compressed SCALE — mean 1.84 against 2.0 — and
//! 5× the chain length does not move it, so it is a different target, not slow mixing.  ⇒ the cases
//! run at `beta_power = 0` (substitution off) AND `indel_off = true` (indel off); with both, mean 2.0098 and
//! `KS = 0.008`.  A reader who kept only the empty sequences would get a stable, plausible, wrong
//! answer.
//!
//! ★★ Two cases, and the FIRST is the subtle one — **subtler than the reference says, and the port
//! asserts the sharper thing.**
//!
//! `tree_scale` ALONE cannot leave the equal-length diagonal: it multiplies every branch by one `α`,
//! so the chain explores a ONE-dimensional family `L·1`.  The register (following the TS suite)
//! records only that the per-branch MEAN is still `1/rate`.  ⛔ MEASURED: the per-branch law there is
//! **NOT** `Exp(rate)` — a KS test against it reads **0.284**.  ✔ Nor is that a defect: the 6-D
//! target at `L·1` is `exp(−n·rate·L)` and the move's `n·log α` is exactly the n-dimensional volume
//! element, so the invariant law of `L` is
//!
//!   `p(L) ∝ L^(n−1) · e^(−n·rate·L)` — i.e. **`Gamma(n, n·rate)`**, mean `1/rate`, sd `1/(rate·√n)`.
//!
//! Mean `1/rate` is what the reference's "Gamma(n,rate)/n argument" is pointing at; the SHAPE is much
//! tighter than an exponential (sd 0.816 against 2.0 at n = 6, rate = 0.5).  ⇒ case 1 is pinned
//! against `Gamma(6, 3)` rather than against a mean alone, which makes it a statement about the
//! EXPONENT and not just the scale: a wrong `n` in `n·log α` moves the Gamma SHAPE, which a mean test
//! largely absorbs.
//!
//! The second case adds `branch_slide`, which breaks the diagonal, so the full iid-`Exp` marginal is
//! reachable and the KS test is against the real thing.

use evolmoves::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};

const RATE: f64 = 0.5;

/// 4 leaves `((0,1)4,(2,3)5)6`, EMPTY sequences on every node.
fn fixture() -> HistoryData {
    HistoryData {
        edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
        branch_length: vec![(0, 4, 2.0), (1, 4, 2.0), (2, 5, 2.0), (3, 5, 2.0), (4, 6, 2.0), (5, 6, 2.0)],
        seq_len: (0..7).map(|k| (k, 0)).collect(),
        // ⛔ Every leaf observed as the EMPTY sequence.  Present-but-empty, not absent: a leaf with no
        //    `seqs` entry is an invalid history (`is_valid_history` refuses it).
        seqs: vec![(0, vec![]), (1, vec![]), (2, vec![]), (3, vec![])],
        pairwise: vec![
            PairwiseData { lo: 0, hi: 4, pairs: vec![] },
            PairwiseData { lo: 1, hi: 4, pairs: vec![] },
            PairwiseData { lo: 2, hi: 5, pairs: vec![] },
            PairwiseData { lo: 3, hi: 5, pairs: vec![] },
            PairwiseData { lo: 4, hi: 6, pairs: vec![] },
            PairwiseData { lo: 5, hi: 6, pairs: vec![] },
        ],
    }
}

fn run(w_tree_scale: f64, w_branch_slide: f64, n: usize, seed: u32, thinning: usize)
    -> evolmoves::engine::MoveChainOut
{
    let pi = vec![0.25; 4];
    let mut q = vec![0.0f64; 16];
    for i in 0..4 {
        for j in 0..4 {
            q[i * 4 + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
        }
    }
    let mut c = NativeRunConfig { ..Default::default() };
    c.lambda = 0.05;
    c.mu = 0.06;
    c.r = 0.4;
    c.seed = seed;
    c.n = n;
    c.scale_bound = 0.3;
    c.max_internal_seq_len_ratio = 2.0;
    c.band_width = f64::INFINITY;
    c.max_seq_length = f64::INFINITY;
    c.max_branch_length = f64::INFINITY;
    c.slide_reach = f64::INFINITY;
    c.bmtr_reach = f64::INFINITY;
    // ⛔⛔ TWO SWITCHES, because β STOPPED BEING ONE (owner decision, 2026-12-16): β is the
    //    SUBSTITUTION temperature now, so `beta_power = 0` zeroes logSub and leaves logIndel LIVE.
    //    This cell needs BOTH factors off — and empty sequences are NOT enough for the indel half,
    //    because TKF92 still scores the empty→empty alignment per branch and that score DEPENDS ON
    //    BRANCH LENGTH, which is the very quantity being recovered.  (The header below records what
    //    happens without it: a stable, plausible, WRONG answer — mean 1.84 against 2.0.)
    //    ⇒ `indel_off` is the honest mechanism (`IndelFactor::ConstantZero`, what --electric-monk
    //    installs); using β for it was a conflation that the sub-only change has now separated.
    c.beta_power = 0.0;
    c.indel_off = true;
    c.temperature_sub = 1.0;
    c.temperature_indel = 1.0;
    c.subtree_expansion_prob = 0.5;
    c.reattach_attach_beta = 0.1;
    c.bl_prior_rate = RATE;
    c.w_tree_scale = w_tree_scale;
    c.w_branch_slide = w_branch_slide;
    c.record_trace = true;
    c.thinning = thinning;
    run_mcmc_native(&fixture(), &q, &pi, c)
}

/// The length of one PROBE branch per thinned sample.
fn probe(out: &evolmoves::engine::MoveChainOut, a: u32, b: u32) -> Vec<f64> {
    out.sampled_histories
        .iter()
        .map(|h| {
            h.branch_length
                .iter()
                .find(|&&(x, y, _)| (x == a && y == b) || (x == b && y == a))
                .map(|&(_, _, l)| l)
                .unwrap_or(f64::NAN)
        })
        .collect()
}

/// `P(k, x)` — the regularised lower incomplete gamma at INTEGER shape `k`, in closed form:
/// `1 − e^(−x)·Σ_{j<k} x^j/j!`.  ⚠ Written out rather than taken from `numerics::gamma` so this test
/// compares against arithmetic that shares nothing with the engine's own special functions.
fn gamma_cdf_integer_shape(k: usize, rate: f64, x: f64) -> f64 {
    let z = rate * x;
    let (mut term, mut sum) = (1.0f64, 1.0f64);
    for j in 1..k {
        term *= z / j as f64;
        sum += term;
    }
    1.0 - (-z).exp() * sum
}

/// Kolmogorov-Smirnov `L∞` distance between the empirical CDF of `v` and an arbitrary CDF.
fn ks(v: &[f64], cdf: impl Fn(f64) -> f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).expect("NaN in the sample"));
    let n = s.len() as f64;
    let mut d: f64 = 0.0;
    for (i, &x) in s.iter().enumerate() {
        let f = cdf(x);
        d = d.max((f - i as f64 / n).abs()).max(((i as f64 + 1.0) / n - f).abs());
    }
    d
}

/// Kolmogorov-Smirnov `L∞` distance between the empirical CDF of `v` and `Exp(rate)`.
fn ks_vs_exponential(v: &[f64], rate: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).expect("NaN in the sample"));
    let n = s.len() as f64;
    let mut d: f64 = 0.0;
    for (i, &x) in s.iter().enumerate() {
        let f = 1.0 - (-rate * x).exp();
        // Both edges of the step, which is what makes this the sup-norm and not an under-estimate.
        d = d.max((f - i as f64 / n).abs()).max(((i as f64 + 1.0) / n - f).abs());
    }
    d
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// ⛔ A SHARED non-vacuity floor.  Every assertion below is about a DISTRIBUTION, so a chain that
/// never moved — or moved and never accepted — would present a degenerate sample that the mean test
/// might still pass by luck of the starting point.
fn assert_live(label: &str, out: &evolmoves::engine::MoveChainOut, v: &[f64]) {
    let accepted = out.trace.iter().filter(|r| r.accepted).count();
    assert!(accepted > 100, "{label}: only {accepted} accepts — the chain barely moved");
    assert!(v.len() >= 2000, "{label}: only {} samples", v.len());
    assert!(v.iter().all(|&x| x > 0.0 && x.is_finite()), "{label}: a non-positive or non-finite length");
    let distinct = {
        let mut s: Vec<u64> = v.iter().map(|x| x.to_bits()).collect();
        s.sort_unstable();
        s.dedup();
        s.len()
    };
    assert!(distinct > v.len() / 10, "{label}: only {distinct} distinct lengths in {} samples", v.len());
}

/// **Case 1 — `tree_scale` ALONE.**  The chain is confined to the equal-length diagonal, so this is a
/// statement about the scale move's Hastings ratio and nothing else.
///
/// ⛔⛔ **PINNED AGAINST `Gamma(n, n·rate)`, NOT `Exp(rate)` — see the module doc.**  My first version
/// copied the reference's `Exp` comparison and failed at KS = 0.284; the confined chain's law is a
/// Gamma, and that is correct.  ★ It is also the STRONGER assertion: a wrong `n` in `n·log α` changes
/// the Gamma SHAPE, which a mean test largely absorbs because the mean `n/(n·rate)` is `1/rate` for
/// ANY `n`.
#[test]
fn tree_scale_alone_recovers_the_exponential_branch_length_prior() {
    let out = run(1.0, 0.0, 600_000, 20261203, 60);
    let v = probe(&out, 0, 4);
    assert_live("tree_scale", &out, &v);

    let m = mean(&v);
    assert!(
        (m - 1.0 / RATE).abs() < 0.2,
        "mean branch length {m:.4}, expected {:.4} — the scale move's n·log α is not composing with \
         the Exp({RATE}) prior (a flat-prior assumption would show up exactly here)",
        1.0 / RATE
    );
    // The six branches move as ONE coordinate ⇒ `L ~ Gamma(6, 6·rate)`.
    const N_BRANCHES: usize = 6;
    let d = ks(&v, |x| gamma_cdf_integer_shape(N_BRANCHES, N_BRANCHES as f64 * RATE, x));
    assert!(
        d < 0.025,
        "KS distance {d:.4} from Gamma({N_BRANCHES}, {}) — the scale move's exponent is not n",
        N_BRANCHES as f64 * RATE
    );
    // ★★ **THE EXPONENT IS PINNED BY A STRICT MINIMUM, which is far sharper than any single bound.**
    //    `Gamma(k, k·rate)` has mean `1/rate` for EVERY k, so a mean test cannot see the exponent at
    //    all; the SHAPE can.  ✔ MEASURED: KS is 0.067 / 0.032 / **0.008** / 0.024 / 0.045 at
    //    k = 4,5,6,7,8 — a clean minimum at the true n.  An off-by-one `n` lands on a neighbour.
    for k in [4usize, 5, 7, 8] {
        let dk = ks(&v, |x| gamma_cdf_integer_shape(k, k as f64 * RATE, x));
        assert!(
            dk > d * 1.5,
            "Gamma({k}) fits as well as Gamma({N_BRANCHES}) (KS {dk:.4} vs {d:.4}) — the sample cannot \
             resolve the exponent, so this cell is not testing it"
        );
    }
    // ⛔ ...and the law is genuinely NOT the exponential a reader might expect, which is the whole
    //    point of the module doc.  Without this the Gamma pin could be satisfied by a sample that
    //    happens to fit both, and the doc's claim would be unchecked prose.
    let d_exp = ks_vs_exponential(&v, RATE);
    assert!(
        d_exp > 0.15,
        "the confined chain's law is indistinguishable from Exp({RATE}) (KS {d_exp:.4}) — re-derive \
         the module doc's Gamma argument before trusting it"
    );
    println!("tree_scale alone: mean {m:.4} KS(Gamma) {d:.4} KS(Exp) {d_exp:.4} n={}", v.len());
}

/// **Case 2 — `tree_scale` + `branch_slide`.**  The slide breaks the diagonal, so the full iid-`Exp`
/// marginal is reachable and the KS test is against the real target.
#[test]
fn tree_scale_with_branch_slide_recovers_the_iid_exponential_marginal() {
    let out = run(1.0, 1.0, 600_000, 7, 60);
    let v = probe(&out, 0, 4);
    assert_live("tree_scale+branch_slide", &out, &v);

    let m = mean(&v);
    assert!((m - 1.0 / RATE).abs() < 0.2, "mean branch length {m:.4}, expected {:.4}", 1.0 / RATE);
    let d = ks_vs_exponential(&v, RATE);
    assert!(d < 0.1, "KS distance {d:.4} from Exp({RATE})");

    // ★ ...and the chain really has LEFT the diagonal, or this cell is case 1 with extra steps.
    let last = out.sampled_histories.last().expect("no samples");
    let lens: Vec<f64> = last.branch_length.iter().map(|&(_, _, l)| l).collect();
    let spread = lens.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - lens.iter().cloned().fold(f64::INFINITY, f64::min);
    assert!(spread > 1e-6, "the branches are still all equal — branch_slide never moved one");
    println!("tree_scale+branch_slide: mean {m:.4} KS {d:.4} spread {spread:.4} n={}", v.len());
}

