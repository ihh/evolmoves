//! ★★ **W5-3 — the dated-tree PRIOR-RECOVERY cluster** (`_stat_timetree_node_age_prior`,
//! `_stat_timetree_root_height_prior`, `_stat_strict_clock_prior`, `_stat_timetree_clock_prior`).
//!
//! Four `_stat_` suites that all ask one question in different move sets: **does the dated chain,
//! run with the likelihood switched OFF, reproduce the Kingman coalescent prior it claims to
//! sample?**  On a 3-leaf contemporaneous tree the closed form is exact and independent:
//!
//! * `t_P ~ Exp(C(3,2)/Ne) = Exp(3/Ne)` — mean `Ne/3`, sd `Ne/3`
//! * `gap = t_R − t_P ~ Exp(C(2,2)/Ne) = Exp(1/Ne)` — mean `Ne`, sd `Ne`
//!
//! ⛔⛔ **WHAT EACH SUITE IS REALLY FOR IS A JACOBIAN EXPONENT, and the move sets are chosen so that
//! exactly one mover can be blamed.**  That is why they are four suites and not one chain with every
//! mover on: with the full set live, a wrong exponent in ONE move is partly absorbed by the others
//! and the recovered means stay plausible.  The contrasts:
//!
//! | suite | movers | the exponent it pins |
//! |---|---|---|
//! | node-age | nodeHeightSlide + timesScaling | times-scaling `s^(N−1)` |
//! | root-height | nodeHeightSlide + rootHeightSlide | rootHeightSlide's `κ↑=1`, `logHR = δ` |
//! | strict-clock | upDown (strict) | `κ↓ = 1` ⇒ `s^(N−2)` |
//! | ucln-clock | upDown (UCLN) + clockRateSlide/Swap | `κ↓ = 2N−2` |
//!
//! ★ The last two are ONE parameterised test with `ucln` flipped, as the register asks, so the κ↓
//! contrast — the thing either one can get wrong — stays visible in one place.  ✔ The reference
//! records the discriminating power: using the UCLN exponent on a strict clock biases `meanLogR` by
//! ~0.75 nat (the MEAN only; the variance is unaffected, so a variance check would not see it).
//!
//! ⛔⛔ **THE ROOT-HEIGHT SUITE MUST NOT GO THROUGH `derive_mode2_wire`.**  That deriver hardcodes
//! `w_node_height = w_times_scaling = w_root_height = w_up_down = 1.0`, so routing this suite through
//! it silently RE-ENABLES times-scaling — rootHeightSlide stops being the sole `t_R` mover, the gate
//! goes vacuous, and it still passes.  Every case here writes `mode2_json` directly.

use evolmoves::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};

/// Three contemporaneous leaves `((0,1)3,2)4`: `t_0 = t_1 = t_2 = 0`, `t_P` and `t_R` free.
/// Clock rate 1 on every edge, so a branch length IS a time difference.
fn fixture(t_p: f64, t_r: f64) -> HistoryData {
    let m: Vec<[usize; 2]> = (0..4).map(|i| [i, i]).collect();
    HistoryData {
        edges: vec![[0, 3], [1, 3], [2, 4], [3, 4]],
        branch_length: vec![(0, 3, t_p), (1, 3, t_p), (2, 4, t_r), (3, 4, t_r - t_p)],
        seq_len: (0..5).map(|k| (k, 4)).collect(),
        seqs: vec![(0, vec![0, 1, 2, 3]), (1, vec![0, 1, 2, 3]), (2, vec![0, 1, 2, 3])],
        pairwise: vec![
            PairwiseData { lo: 0, hi: 3, pairs: m.clone() },
            PairwiseData { lo: 1, hi: 3, pairs: m.clone() },
            PairwiseData { lo: 2, hi: 4, pairs: m.clone() },
            PairwiseData { lo: 3, hi: 4, pairs: m },
        ],
    }
}

/// Which movers are live.  ⚠ Written straight into `mode2_json`, NEVER via `derive_mode2_wire` — see
/// the module doc.
#[derive(Clone, Copy)]
struct Movers {
    node_height: f64,
    times_scaling: f64,
    root_height: f64,
    up_down: f64,
    clock_slide: f64,
    clock_swap: f64,
    ucln: bool,
}

fn mode2_json(t_p: f64, t_r: f64, ne: f64, m: Movers, log_mean: f64, log_sd: f64) -> String {
    format!(
        r#"{{"root":4,
            "node_times":[[0,0.0],[1,0.0],[2,0.0],[3,{t_p}],[4,{t_r}]],
            "clock_rates":[[0,3,1.0],[1,3,1.0],[2,4,1.0],[3,4,1.0]],
            "ne":{ne},"sample_ne":false,"ne_hyper_rate":1.0,
            "clock_log_mean":{log_mean},"clock_log_sd":{log_sd},
            "w_node_height":{nh},"w_times_scaling":{ts},"w_root_height":{rh},
            "w_up_down":{ud},"w_ne_gibbs":0.0,
            "time_log_scale_bound":0.3,"ud_log_scale_bound":0.3,
            "ucln":{ucln},"clock_rate_log_scale_bound":0.3,
            "w_clock_rate_slide":{cs},"w_clock_rate_swap":{cw}}}"#,
        nh = m.node_height, ts = m.times_scaling, rh = m.root_height, ud = m.up_down,
        ucln = m.ucln, cs = m.clock_slide, cw = m.clock_swap,
    )
}

/// ⛔ `beta_power = 0` + `indel_off` switch the LIKELIHOOD off, so the chain samples the PRIOR
/// alone.  That is what makes a closed-form comparison possible at all — with the likelihood live
/// there is no analytic answer to compare against on any tree this small.
/// ⚠ **BOTH are required, and β=0 alone is NOT enough.**  Since 2026-12-16 β IS the substitution
/// temperature, so β=0 removes `logSub` and leaves `logIndel` — and TKF92 scores the empty→empty
/// alignment per branch at a cost that depends on the BRANCH LENGTH, which under a time tree is
/// `ρ·duration`: exactly the ages and rates these cells recover.  This file read β=0 as "likelihood
/// off" and went RED the day that stopped being true.
fn run(t_p: f64, t_r: f64, ne: f64, m: Movers, n: usize, seed: u32, thinning: usize)
    -> evolmoves::engine::MoveChainOut
{
    let d = fixture(t_p, t_r);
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
    c.beta_power = 0.0; // prior-only — with `indel_off` below; β alone leaves logIndel live
    c.indel_off = true;
    c.temperature_sub = 1.0;
    c.temperature_indel = 1.0;
    c.subtree_expansion_prob = 0.5;
    c.reattach_attach_beta = 0.1;
    c.record_trace = true;
    c.thinning = thinning;
    c.mode2_json = mode2_json(t_p, t_r, ne, m, 0.0, 0.5);
    run_mcmc_native(&d, &q, &pi, c)
}

/// `(t_P, gap)` per thinned sample, read off the DERIVED branch lengths — `B(0,3) = t_P` and
/// `B(3,4) = t_R − t_P`, because every clock rate is 1.
fn ages(out: &evolmoves::engine::MoveChainOut) -> (Vec<f64>, Vec<f64>) {
    let (mut tp, mut gap) = (Vec::new(), Vec::new());
    for h in out.sampled_histories.iter() {
        let get = |a: u32, b: u32| -> f64 {
            h.branch_length
                .iter()
                .find(|&&(x, y, _)| (x == a && y == b) || (x == b && y == a))
                .map(|&(_, _, l)| l)
                .unwrap_or(f64::NAN)
        };
        tp.push(get(0, 3));
        gap.push(get(3, 4));
    }
    (tp, gap)
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn sd(v: &[f64]) -> f64 {
    let m = mean(v);
    (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64).sqrt()
}

/// Assert an exponential marginal: mean AND sd within `tol` relative, and every draw positive.
///
/// ⚠ **The SD is checked as well as the mean, and that is not belt-and-braces**: a wrong Jacobian
/// exponent on a SCALE move biases the mean while leaving the shape roughly exponential, whereas a
/// broken WINDOW (a slide that cannot reach far) leaves the mean near-right and collapses the sd.
/// Checking only the mean would miss the second; only the sd would miss the first.
fn assert_exponential(label: &str, v: &[f64], want_mean: f64, tol: f64) {
    assert!(v.len() >= 500, "{label}: only {} samples", v.len());
    assert!(v.iter().all(|&x| x > 0.0 && x.is_finite()), "{label}: a non-positive or non-finite age");
    let (m, s) = (mean(v), sd(v));
    assert!(
        (m - want_mean).abs() / want_mean < tol,
        "{label}: mean {m:.4}, expected {want_mean:.4} (rel {:.3})",
        (m - want_mean).abs() / want_mean
    );
    assert!(
        (s - want_mean).abs() / want_mean < tol,
        "{label}: sd {s:.4}, expected {want_mean:.4} for an exponential (rel {:.3})",
        (s - want_mean).abs() / want_mean
    );
}

const NE: f64 = 1.0;
const N: usize = 400_000;
const THIN: usize = 40;
const TOL: f64 = 0.10;

/// `_stat_timetree_node_age_prior` — pins the TIMES-SCALING `s^(N−1)` Jacobian exponent.
///
/// ✔ The reference names the failure mode: a wrong exponent (BEAST's `−2`, say) biases the means by
/// TENS OF PERCENT, which a 10 % tolerance catches comfortably while leaving room for Monte-Carlo
/// noise at this sample size.  ★ MEASURED: knocking ONE off the times-scaling exponent
/// (`op_log_hr = (k_up − 1)·δ`) moves `t_P` from 0.333 to **0.203 — a 39 % bias** — and fails this
/// cell plus the up-down one, while the root-height cell correctly stays GREEN because it runs with
/// `times_scaling = 0` and the perturbation cannot reach it.  That separation is the whole reason
/// these are four move sets and not one.
#[test]
fn node_height_and_times_scaling_recover_the_kingman_prior() {
    let m = Movers {
        node_height: 1.0, times_scaling: 1.0, root_height: 0.0, up_down: 0.0,
        clock_slide: 0.0, clock_swap: 0.0, ucln: false,
    };
    let out = run(0.3, 1.0, NE, m, N, 20261203, THIN);
    let (tp, gap) = ages(&out);
    assert_exponential("t_P", &tp, NE / 3.0, TOL);
    assert_exponential("gap", &gap, NE, TOL);
    println!("node-age: t_P mean {:.4} (want {:.4}), gap mean {:.4} (want {:.4}), n={}",
             mean(&tp), NE / 3.0, mean(&gap), NE, tp.len());
}

/// `_stat_timetree_root_height_prior` — `rootHeightSlide` as the SOLE `t_R` mover.
///
/// ⛔ `times_scaling` is 0 here BY CONSTRUCTION; see the module doc for why going through
/// `derive_mode2_wire` would silently turn this gate vacuous while it still passed.
#[test]
fn root_height_slide_recovers_the_kingman_prior() {
    let m = Movers {
        node_height: 1.0, times_scaling: 0.0, root_height: 1.0, up_down: 0.0,
        clock_slide: 0.0, clock_swap: 0.0, ucln: false,
    };
    let out = run(0.3, 1.0, NE, m, N, 7, THIN);
    let (tp, gap) = ages(&out);
    assert_exponential("t_P", &tp, NE / 3.0, TOL);
    assert_exponential("gap", &gap, NE, TOL);
    println!("root-height: t_P mean {:.4}, gap mean {:.4}, n={}", mean(&tp), mean(&gap), tp.len());
}

/// ★★ `_stat_strict_clock_prior` + `_stat_timetree_clock_prior` as ONE parameterised cell, so the
/// **κ↓ contrast stays visible in one place** — the register asks for exactly this, because κ↓ is the
/// thing either suite can get wrong and the two differ only in that exponent.
///
/// * strict: one shared rate ⇒ `κ↓ = 1` ⇒ Jacobian `s^(N−2)`.  The all-rates-equal INVARIANT is
///   asserted EXACTLY.
/// * UCLN: `2N−2` per-branch rates ⇒ `κ↓ = 2N−2`, plus the clock-rate slide and swap.
///
/// ✔ The reference records the discriminating power: using the UCLN exponent on a strict clock biases
/// `meanLogR` by ~0.75 nat — the MEAN only, the variance is unaffected — which is why the rate
/// marginal is checked on its mean AND its sd, and why the RATE assertions, not the age ones, are
/// what this cell is really for.  ★★ REPRODUCED HERE: forcing `k_down = n_rates` on the strict arm —
/// the historical bug verbatim — gives **mean log ρ = 0.7733** against 0.  That is what ties this
/// gate to the defect it was written for, rather than to a number someone would re-baseline.
///
/// ⛔⛔ **A MEASURED TRAP, and I walked into it: `{nodeHeightSlide, upDown}` is a REDUCIBLE move set
/// under a strict clock.**  My first version used exactly that pair — up-down as the sole root-height
/// mover, mirroring the UCLN row's "SOLE tree-height mover" wording — and the recovered gap came out
/// at **mean 0.786, sd 0.514** against `Exp(1)`'s mean = sd = 1.
///
/// ✔ It is NOT a Jacobian defect and NOT slow mixing: 5× the chain length reproduces the same wrong
/// numbers (0.7862 → 0.7882), and ADDING up-down to a known-good `{nodeHeight, timesScaling}` set
/// leaves the recovery CORRECT (gap 1.020).  ✔ The cause is structural — `engine/state.rs`'s up-down
/// arm does `node_times *= s` and `clock_rates /= s`, so **ρ·Δt is EXACTLY conserved**; `nodeHeightSlide`
/// moves only `t_P`.  ⇒ `ρ·t_R` is a conserved quantity of the whole move set and the chain never
/// leaves the surface it started on, so `t_R` is a deterministic function of `ρ` and its "marginal" is
/// the lognormal's image rather than the coalescent's.
///
/// ★ Under UCLN the same pair DOES recover (gap 1.077, sd 1.044), because `clockRateSlide` moves one
/// rate at a time and breaks the conservation — which is why the asymmetry looked like a strict-clock
/// defect and is not one.  ⚠ Not reachable from the CLI either: `derive_mode2_wire` hardcodes all four
/// time-mover weights to 1.0, so a real dated run always carries times-scaling.  Recorded because the
/// next person writing a dated statistical gate will reach for the same minimal move set.
#[test]
fn the_up_down_jacobian_recovers_the_prior_under_both_clock_models() {
    const LOG_MEAN: f64 = 0.0;
    const LOG_SD: f64 = 0.5;
    for (label, ucln, seed) in [("strict", false, 99u32), ("ucln", true, 4517u32)] {
        let m = Movers {
            node_height: 1.0,
            // ⛔ times_scaling is 1.0 and NOT 0.0 — see the reducibility note above.  Without a second
            //    time mover, ρ·t_R is conserved and this cell measures the lognormal, not the prior.
            times_scaling: 1.0,
            root_height: 0.0,
            up_down: 1.0,
            clock_slide: if ucln { 1.0 } else { 0.0 },
            clock_swap: if ucln { 1.0 } else { 0.0 },
            ucln,
        };
        let out = run(0.3, 1.0, NE, m, N, seed, THIN);

        // ⛔⛔ The ages MUST come from `node_times`, never from the derived lengths: up-down scales
        //    times by `s` and rates by `1/s`, so every branch length — and `thinned_tree_height`,
        //    which is computed FROM lengths — is INVARIANT under it.  Reading ages off lengths would
        //    make this cell structurally blind to the one mover it exists to test.  ✔ That is what
        //    `sampled_node_times` was added for (W5-3).
        let times: Vec<(f64, f64)> = out
            .sampled_node_times
            .iter()
            .map(|nt| {
                let g = |n: u32| nt.iter().find(|&&(k, _)| k == n).map(|&(_, t)| t).unwrap_or(f64::NAN);
                (g(3), g(4) - g(3))
            })
            .collect();
        assert!(!times.is_empty(), "{label}: sampled_node_times is EMPTY — the dated state was not traced");
        let tps: Vec<f64> = times.iter().map(|x| x.0).collect();
        let gaps: Vec<f64> = times.iter().map(|x| x.1).collect();
        assert_exponential(&format!("{label} t_P"), &tps, NE / 3.0, TOL);
        assert_exponential(&format!("{label} gap"), &gaps, NE, TOL);

        // ★★ THE RATE MARGINAL — what the κ↓ exponent actually biases.  log ρ ~ N(M, σ²).
        let mut log_rhos: Vec<f64> = Vec::new();
        let mut worst_spread = 0.0f64;
        for cr in out.sampled_clock_rates.iter() {
            let rates: Vec<f64> = cr.iter().map(|&(_, _, r)| r).collect();
            assert!(!rates.is_empty(), "{label}: a sample carries no clock rates");
            let (lo, hi) = (
                rates.iter().cloned().fold(f64::INFINITY, f64::min),
                rates.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
            );
            worst_spread = worst_spread.max(hi - lo);
            for r in rates {
                log_rhos.push(r.ln());
            }
        }
        let (lm, ls) = (mean(&log_rhos), sd(&log_rhos));
        assert!(
            (lm - LOG_MEAN).abs() < 0.08,
            "{label}: mean log ρ = {lm:.4}, expected {LOG_MEAN:.4} — this is where a wrong κ↓ bites \
             (the reference measures ~0.75 nat of bias from using the UCLN exponent on a strict clock)"
        );
        assert!((ls - LOG_SD).abs() / LOG_SD < 0.10, "{label}: sd log ρ = {ls:.4}, expected {LOG_SD:.4}");

        if ucln {
            // ⛔ NON-VACUITY for the strict invariant below: under UCLN the rates must genuinely
            //    DIFFER, or `maxRateSpread == 0` would be trivially true on both arms and assert
            //    nothing about the strict clock.
            assert!(worst_spread > 1e-6, "ucln: the per-branch rates never diverged (spread {worst_spread:.3e})");
        } else {
            // ★ The strict invariant, asserted EXACTLY: one shared rate means every branch carries the
            //   SAME f64, not merely similar values.
            assert_eq!(worst_spread, 0.0, "strict: the clock rates diverged by {worst_spread:.3e}");
        }
        println!(
            "{label}: t_P {:.4} gap {:.4} | log ρ mean {lm:.4} sd {ls:.4} | spread {worst_spread:.3e} | n={}",
            mean(&tps), mean(&gaps), tps.len()
        );
    }
}
