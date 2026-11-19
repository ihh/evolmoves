//! Task #189 — the unbounded-above CAT likelihood, proven on the MEASURED profile.
//!
//! `engine_likelihood = log_sub + log_indel` sums per-column PROBABILITIES, so `logL <= 0` is a
//! HARD invariant: no state can score positive.  A `--sample-cat` chain on the globin fixture
//! (seed 1) reports `+2521` at iteration 1275 and climbs to `+4817`.
//!
//! The profile below is lifted VERBATIM from that run's `--checkpoint` JSON at iteration 1275
//! (`cat.profiles[1]`, the class the reassign sweep had just herded 97 of 160 columns into).  It is
//! an ordinary point of the 20-simplex — `sum(pi) = 1 - 1.1e-16`, `meanRate = 0.903`, no zeros —
//! EXCEPT that one component is `3.3e-61`.  `ReversibleExp` symmetrises with `1/sqrt(pi_i)`, which
//! for that component is `1.7e30`, so the symmetric eigensolve's ~1e-16 ABSOLUTE error is amplified
//! into `exp(Q*t)` entries of order 1e14 — transition "probabilities" far above 1.

use evolmoves::engine::{cat_logsub_from_data, HistoryData, PairwiseData};
use evolmoves::kernels::block_gibbs::build_gtr_q;
use evolmoves::numerics::matexp::ReversibleExp;
use nalgebra::DMatrix;

const A: usize = 20; // protein

/// `cat.profiles[1]` from `cp1275.cp.json` of the reported repro (seed 1, globins, LG).
const MEASURED_PROFILE: [f64; A] = [
    0.04699426260246383,
    0.04139244485995699,
    0.009706283815939683,
    0.1631367052508438,
    0.03928654439413995,
    0.03718599102510777,
    0.1457070020274632,
    0.016913185034111242,
    0.08400314204694323,
    0.03859675993148612,
    0.032746289725074686,
    0.02826641402001931,
    0.1499445452396306,
    0.02924027400245492,
    3.304483039134377e-61, // <-- the whole defect
    0.018236538416700376,
    0.08376888999841851,
    0.010327368901667723,
    0.02337101520602363,
    0.0011763435015543465,
];

/// The CAT-Poisson class generator, EXACTLY as `build_cat_class_q(pi, None, true)` builds it:
/// uniform exchangeabilities (all 1) + unit-rate normalisation.
fn cat_poisson_q(pi: &[f64]) -> Vec<f64> {
    build_gtr_q(&vec![1.0f64; A * (A - 1) / 2], pi, true)
}

/// `exp(Q*t)` of ANY rate matrix (non-negative off-diagonals, rows summing to zero — which
/// `build_gtr_q` guarantees for a non-negative `pi`) is a STOCHASTIC matrix: entries in [0,1],
/// rows summing to 1.
fn stochasticity(pi: &[f64], t: f64) -> (f64, f64) {
    let q = cat_poisson_q(pi);
    let p = ReversibleExp::new(&DMatrix::from_row_slice(A, A, &q), pi).exp_at(t);
    let mut max_entry = f64::NEG_INFINITY;
    let mut max_row_dev = 0.0f64;
    for i in 0..A {
        let mut rs = 0.0f64;
        for j in 0..A {
            rs += p[(i, j)];
            if p[(i, j)] > max_entry {
                max_entry = p[(i, j)];
            }
        }
        max_row_dev = max_row_dev.max((rs - 1.0).abs());
    }
    (max_entry, max_row_dev)
}

/// A caterpillar history with `nleaf` leaves and `ncol` columns, all leaves observing residue 3
/// (one of the profile's well-populated states), branch length `bl` everywhere.
fn caterpillar(nleaf: usize, ncol: usize, bl: f64) -> HistoryData {
    // leaves 0..nleaf-1; internal spine nleaf..2*nleaf-3 (a standard binary caterpillar).
    let mut edges: Vec<[u32; 2]> = Vec::new();
    let mut bls: Vec<(u32, u32, f64)> = Vec::new();

    let spine0 = nleaf as u32;
    let nspine = (nleaf - 2) as u32;
    for s in 0..nspine {

        if s + 1 < nspine {
            edges.push([spine0 + s, spine0 + s + 1]);
        }
    }
    // leaves 0,1 on spine 0; leaf i (>=2) on spine i-1, last leaf on the last spine node.
    let mut attach = vec![0u32; nleaf];
    attach[0] = spine0;
    attach[1] = spine0;
    for i in 2..nleaf {
        attach[i] = spine0 + ((i - 1).min(nspine as usize - 1)) as u32;
    }
    for i in 0..nleaf {
        edges.push([i as u32, attach[i]]);
    }
    for e in &edges {
        bls.push((e[0], e[1], bl));
    }
    let pairs: Vec<[usize; 2]> = (0..ncol).map(|i| [i, i]).collect();
    let mut seq_len: Vec<(u32, usize)> = Vec::new();
    let mut seqs: Vec<(u32, Vec<u32>)> = Vec::new();
    for i in 0..nleaf {
        seq_len.push((i as u32, ncol));
        seqs.push((i as u32, vec![3u32; ncol]));
    }
    for s in 0..nspine {
        seq_len.push((spine0 + s, ncol));
    }
    let mut pairwise: Vec<PairwiseData> = Vec::new();
    for e in &edges {
        let (lo, hi) = if e[0] < e[1] { (e[0], e[1]) } else { (e[1], e[0]) };
        pairwise.push(PairwiseData { lo, hi, pairs: pairs.clone() });
    }
    HistoryData { edges, branch_length: bls, seq_len, seqs, pairwise }
}

/// ① The GENERATOR + `exp(Q*t)` invariant, on the MEASURED profile.
#[test]
fn exp_of_the_measured_cat_class_generator_is_stochastic() {
    let pi = MEASURED_PROFILE.to_vec();
    // The profile really is an ordinary simplex point apart from one component.
    let sum: f64 = pi.iter().sum();
    assert!((sum - 1.0).abs() < 1e-12, "fixture drift: sum(pi) = {sum}");
    assert!(pi.iter().all(|&x| x > 0.0), "fixture drift: a zero component");
    let mean_rate: f64 = 1.0 - pi.iter().map(|x| x * x).sum::<f64>();
    assert!(mean_rate > 0.9, "fixture drift: meanRate = {mean_rate} (not a near-point-mass)");

    for t in [0.0135f64, 0.5, 1.621] {
        // the globin fixture's branch-length range
        let (max_entry, max_row_dev) = stochasticity(&pi, t);
        println!("  t={t:<8} max exp(Q*t)_ij = {max_entry:.6e}   max|rowsum-1| = {max_row_dev:.6e}");
        assert!(
            max_entry <= 1.0 + 1e-9,
            "t={t}: exp(Q*t) has an entry {max_entry:.6e} > 1 — not a transition probability"
        );
        assert!(max_row_dev < 1e-9, "t={t}: exp(Q*t) rows deviate from 1 by {max_row_dev:.6e}");
    }
}

/// ② The HEADLINE invariant, end to end through the production CAT log-sub.
#[test]
fn cat_log_sub_is_never_positive() {
    let base_eqm = vec![1.0 / A as f64; A];
    let pi = MEASURED_PROFILE.to_vec();
    for (nleaf, ncol, bl) in [(2usize, 1usize, 0.5f64), (4, 1, 0.3), (10, 1, 0.3), (10, 10, 0.3)] {
        let d = caterpillar(nleaf, ncol, bl);
        let z = vec![0usize; ncol];
        let v = cat_logsub_from_data(&d, &[pi.clone()], &base_eqm, None, true, &z);
        // The SAME history under the base (uniform) profile, for scale.
        let v0 = cat_logsub_from_data(&d, &[base_eqm.clone()], &base_eqm, None, true, &z);
        println!(
            "  nleaf={nleaf} ncol={ncol}: cat log_sub = {v:+.4}  (uniform profile: {v0:+.4})  per-column {:+.4}",
            v / ncol as f64
        );
        assert!(v.is_finite(), "cat log_sub not finite ({v})");
        assert!(
            v <= 0.0,
            "nleaf={nleaf} ncol={ncol}: cat log_sub = {v:+.4} > 0 — a sum of log probabilities cannot be positive"
        );
    }
}

/// ③ The CANDIDATE FIX, measured: the shared scaling-and-squaring Pade-13
/// (`numerics::matexp_pade::expm_pade13`, the TS⇄Rust bit-identical `expm` the MASCO/SEIR densities
/// already use) works DIRECTLY on `Q*t` — no `1/sqrt(pi)` de-symmetrisation — so it is stable for a
/// graded equilibrium.  This records what the eigensolve path destroys and Pade keeps.
#[test]
fn pade_is_stable_where_the_reversible_eigensolve_is_not() {
    let pi = MEASURED_PROFILE.to_vec();
    let q = cat_poisson_q(&pi);
    for t in [0.0135f64, 0.5, 1.621] {
        let qt: Vec<Vec<f64>> = (0..A).map(|i| (0..A).map(|j| q[i * A + j] * t).collect()).collect();
        let p = evolmoves::numerics::matexp_pade::expm_pade13(&qt);
        let mut max_entry = f64::NEG_INFINITY;
        let mut min_entry = f64::INFINITY;
        let mut max_row_dev = 0.0f64;
        for i in 0..A {
            let mut rs = 0.0f64;
            for j in 0..A {
                rs += p[i][j];
                max_entry = max_entry.max(p[i][j]);
                min_entry = min_entry.min(p[i][j]);
            }
            max_row_dev = max_row_dev.max((rs - 1.0).abs());
        }
        let (eig_max, eig_dev) = stochasticity(&pi, t);
        println!(
            "  t={t:<8} PADE: max={max_entry:.6e} min={min_entry:.3e} max|rowsum-1|={max_row_dev:.3e}   \
             EIGEN: max={eig_max:.6e} max|rowsum-1|={eig_dev:.3e}"
        );
        assert!(max_entry <= 1.0 + 1e-12, "pade entry {max_entry} > 1 at t={t}");
        assert!(min_entry >= -1e-12, "pade entry {min_entry} < 0 at t={t}");
        assert!(max_row_dev < 1e-12, "pade rows deviate by {max_row_dev} at t={t}");
    }
}

/// ④ The CHEAPEST tripwire for this whole class: `log_exp_at` is a LOG TRANSITION PROBABILITY
/// matrix, so every entry must be <= 0.  This is the exact array `build_felsenstein_params_spec`
/// copies into `log_branch`, so a positive entry here IS the positive per-column logL downstream.
#[test]
fn log_exp_at_entries_are_non_positive() {
    let pi = MEASURED_PROFILE.to_vec();
    let q = cat_poisson_q(&pi);
    let re = ReversibleExp::new(&DMatrix::from_row_slice(A, A, &q), &pi);
    for t in [0.0135f64, 0.5, 1.621] {
        let le = re.log_exp_at(t);
        let mut worst = f64::NEG_INFINITY;
        let mut at = (0usize, 0usize);
        for i in 0..A {
            for j in 0..A {
                if le[(i, j)] > worst {
                    worst = le[(i, j)];
                    at = (i, j);
                }
            }
        }
        println!("  t={t:<8} max log_exp_at = {worst:+.6} at (i={}, j={})", at.0, at.1);
        assert!(worst <= 1e-12, "t={t}: log_exp_at[{},{}] = {worst:+.6} > 0", at.0, at.1);
    }
}
