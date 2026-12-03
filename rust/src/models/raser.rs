//! RASER-global-ν (covarion / SSRV) compound-generator kernels — the numeric core of the
//! `--sample-raser` substitution factorOverride, mirroring `ts/substmodels/raser.ts`.
//!
//! A hidden rate class switches ALONG branches at rate ν, tensored with the substitution CTMC, so
//! the compound (rate-class × residue) generator over `m·A` states is
//!
//!   Q = Q_switch ⊗ I_A + I_m ⊗ diag(r_1·Q_base, …, r_m·Q_base),
//!
//! `Q_switch = ν(F−I)` with `F[k][l]=w_l`, `r_k` the m Γ-discretised rate multipliers (mean 1). The
//! whole Q is DENSE (the switch couples classes — NOT block-diagonal, so the +Γ block fast path does
//! not apply) and reversible w.r.t. `π(k,x)=w_k·π_base(x)`. The tree likelihood is the ordinary
//! per-column Felsenstein over the m·A compound state, with a leaf residue x BROADCAST to the m copies
//! `{k·A+x}` (the `observedSym=sym%A` mapping). No transcendentals here — the Γ rates come from the
//! shared `crate::numerics::gamma::yang_gamma_rates` (det-math routed), and the exp is the crate's reversible
//! eigensolve at dim m·A. See doc/plans/rust-port-raser-port-spec.md.

/// Build the dense `m·A × m·A` RASER compound generator + its stationary, from a base A×A generator.
/// Port of `ts/substmodels/raser.ts buildRaserCompoundQ` (+ `DenseRateMatrix.setNegativeDiagonal`).
/// `base_q` is row-major A²; `base_pi` length A; `rates` length m (Yang-Γ, mean 1); `switch_weights`
/// length m (uniform 1/m). Returns `(compound_q [m·A² row-major], compound_pi [m·A])`.
///
/// Reversible w.r.t. `compound_pi` (asserted in the tests — a non-reversible Q would be silently
/// force-symmetrised by the release-mode ReversibleExp). At m=1 with switch_weights=[1] the compound
/// is byte-identical to `base_q` (the off-diagonals are `1.0·base_q` = IEEE-identity, the diagonal is
/// recomputed in the SAME ascending-column order `crate::kernels::block_gibbs::build_gtr_q` uses).
pub fn build_raser_compound_q(
    base_q: &[f64],
    base_pi: &[f64],
    rates: &[f64],
    nu: f64,
    switch_weights: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let a = base_pi.len();
    let m = rates.len();
    let ma = m * a;
    let mut q = vec![0.0f64; ma * ma];
    // Within-class substitution: (k·A+x)→(k·A+y) = r_k · base_q[x][y], x≠y (skip zero rate — matches TS).
    for k in 0..m {
        let r = rates[k];
        for x in 0..a {
            for y in 0..a {
                if x == y {
                    continue;
                }
                let rate = r * base_q[x * a + y];
                if rate != 0.0 {
                    q[(k * a + x) * ma + (k * a + y)] = rate;
                }
            }
        }
    }
    // Switch (residue-preserving): (k·A+x)→(l·A+x) = ν·w_l, k≠l (skip zero).
    for k in 0..m {
        for l in 0..m {
            if k == l {
                continue;
            }
            let s = nu * switch_weights[l];
            if s != 0.0 {
                for x in 0..a {
                    q[(k * a + x) * ma + (l * a + x)] = s;
                }
            }
        }
    }
    // setNegativeDiagonal: Q[i][i] = −Σ_{j≠i} Q[i][j] (j ascending — same as build_gtr_q / TS DenseRateMatrix).
    for i in 0..ma {
        let mut diag = 0.0f64;
        for j in 0..ma {
            if j != i {
                diag -= q[i * ma + j];
            }
        }
        q[i * ma + i] = diag;
    }
    // Compound stationary: π(k,x) = w_k · π_base(x).
    let mut pi = vec![0.0f64; ma];
    for k in 0..m {
        for x in 0..a {
            pi[k * a + x] = switch_weights[k] * base_pi[x];
        }
    }
    (q, pi)
}

/// The leaf-broadcast m·A ObsTable CSR (offsets, flat): observed base residue x ∈ 0..A lights the m
/// compound states `{x, A+x, …, (m-1)A+x}` in ASCENDING k order.  Equals `invertObservedSym(sym%A, m·A)`
/// = TS `obsExpansionTableCSR(compoundQ)`.  `offsets` has A+1 entries; `flat` has A·m.
pub fn raser_obs_expansion_csr(m: usize, a: usize) -> (Vec<u32>, Vec<u32>) {
    let mut offsets = vec![0u32; a + 1];
    let mut flat = Vec::with_capacity(a * m);
    for x in 0..a {
        for k in 0..m {
            flat.push((k * a + x) as u32);
        }
        offsets[x + 1] = flat.len() as u32;
    }
    (offsets, flat)
}

#[cfg(test)]
mod raser_tests {
    use super::*;

    // A small reversible DNA GTR base (unit-rate normalised) for the kernel tests.
    fn base_dna() -> (Vec<f64>, Vec<f64>) {
        let exch = [1.0, 2.5, 0.8, 0.9, 3.1, 1.2]; // AC AG AT CG CT GT
        let freq = [0.3, 0.2, 0.25, 0.25];
        (crate::kernels::block_gibbs::build_gtr_q(&exch, &freq, true), freq.to_vec())
    }

    #[test]
    fn m1_reproduces_base_byte_for_byte() {
        // §A0 Inc-3 must-fix #4: build_raser_compound_q(base, [1.0], ν, [1.0]) must reproduce base_q
        // BYTE-for-byte (m=1 anchor), else the m=1 reduction is only machine-precision (a canary).
        let (base_q, base_pi) = base_dna();
        let (cq, cpi) = build_raser_compound_q(&base_q, &base_pi, &[1.0], 1.7, &[1.0]);
        assert_eq!(cq, base_q, "m=1 compound Q must be byte-identical to base_q");
        assert_eq!(cpi, base_pi, "m=1 compound π must be byte-identical to base π");
    }

    #[test]
    fn compound_is_reversible() {
        // π_i Q_ij = π_j Q_ji to 1e-12 over the FULL m·A alphabet (ReversibleExp force-symmetrises in
        // release, so a non-reversible compound would be silently mis-scored — assert it here).
        let (base_q, base_pi) = base_dna();
        let m = 4usize;
        let rates = crate::numerics::gamma::yang_gamma_rates(m, 0.7);
        let sw = vec![1.0 / m as f64; m];
        let (q, pi) = build_raser_compound_q(&base_q, &base_pi, &rates, 1.3, &sw);
        let ma = m * base_pi.len();
        assert_eq!(q.len(), ma * ma);
        assert_eq!(pi.len(), ma);
        let mut max_dev = 0.0f64;
        for i in 0..ma {
            for j in 0..ma {
                let dev = (pi[i] * q[i * ma + j] - pi[j] * q[j * ma + i]).abs();
                if dev > max_dev {
                    max_dev = dev;
                }
            }
        }
        assert!(max_dev < 1e-12, "compound Q not reversible: maxDev={max_dev:e}");
        // rows sum to 0 (generator).
        for i in 0..ma {
            let s: f64 = (0..ma).map(|j| q[i * ma + j]).sum();
            assert!(s.abs() < 1e-10, "row {i} sums to {s:e}, not 0");
        }
    }

    #[test]
    fn obs_csr_is_leaf_broadcast() {
        let (offsets, flat) = raser_obs_expansion_csr(3, 4); // m=3, A=4
        assert_eq!(offsets, vec![0, 3, 6, 9, 12]);
        // observed x=1 lights {1, 5, 9} = {x, A+x, 2A+x}.
        assert_eq!(&flat[3..6], &[1, 5, 9]);
        assert_eq!(&flat[0..3], &[0, 4, 8]); // x=0
    }
}

/// ★★ **W5-6 — `_stat_raser_nu_db.test.ts`: does the ν-slide sample its own posterior?**
///
/// `nuSlide` is the multiplicative log-space walk on the covarion SWITCHING RATE ν — the rate at
/// which a site changes Γ rate-class ALONG a branch.  ⛔ Same detailed-balance risk as the ω-slide
/// (`models/codon.rs omega_recovery_tests`): a multiplicative proposal needs `log(ν′/ν)`, and
/// omitting it samples `p(ν)/ν` while every output stays finite and plausible.
///
/// ★ **ν = 0 is the reduction boundary, which is what makes this parameter worth a recovery gate at
/// all**: at ν = 0 the compound generator is block-diagonal and RASER collapses to the ordinary +Γ
/// across-site mixture.  A ν marginal biased toward 0 would silently turn a heterotachy model back
/// into a static-rate one — a modelling change, not a numerical one.
///
/// The reference and the method follow the ω sibling: a Riemann mesh of the REAL posterior with an
/// asserted-negligible tail, rather than the TS suite's interpolant-as-target trick.  ⚠ Each grid
/// point is a full 16-state (m = 4 Γ classes × A = 4 DNA) compound Felsenstein, so this is cheap
/// where the codon one was not — 8.6 s against 30 s.
///
/// ✔ **PROVEN TO BITE, twice, and the second one checks a CLAIM rather than the code.**  Dropping the
/// multiplicative Jacobian moves the chain's mean 1.464 → **0.978**, a 4× tolerance breach — the
/// `p(ν)/ν` bias.  And substituting the BASE-A obs table for the m·A compound one in the reference
/// moves the GRID's mean to **0.077**, a 167× breach: the comment below claims the compound table is
/// load-bearing, and that is what makes the claim checked rather than asserted.
#[cfg(test)]
mod nu_recovery_tests {
    use crate::engine::{run_mcmc_native, History, HistoryData, NativeRunConfig, ObsTable, PairwiseData};
    use crate::engine::likelihood_log_sub_history_for_tests as log_sub_history;
    use crate::engine::RaserModelWire;

    const M: usize = 4;
    const ALPHA: f64 = 0.8;
    const PRIOR_SHAPE: f64 = 2.0;
    const PRIOR_RATE: f64 = 2.0;
    const LO: f64 = 1e-3;
    const HI: f64 = 12.0;
    const GRID_N: usize = 1200;

    /// 4 taxa × 14 DNA columns, with enough column-to-column contrast that the switching rate is
    /// identifiable at all.
    fn fixture() -> HistoryData {
        let m: Vec<[usize; 2]> = (0..14).map(|i| [i, i]).collect();
        HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![(0, 4, 0.35), (1, 4, 0.41), (2, 5, 0.28), (3, 5, 0.52), (4, 6, 0.33), (5, 6, 0.46)],
            seq_len: (0..7).map(|k| (k, 14)).collect(),
            seqs: vec![
                (0, vec![0, 1, 2, 3, 0, 0, 1, 2, 3, 1, 0, 2, 3, 1]),
                (1, vec![0, 2, 2, 3, 1, 0, 1, 3, 3, 1, 2, 2, 0, 1]),
                (2, vec![1, 1, 2, 0, 0, 3, 1, 2, 2, 1, 0, 3, 3, 0]),
                (3, vec![0, 1, 3, 2, 0, 1, 0, 2, 3, 2, 0, 2, 1, 1]),
            ],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 4, pairs: m.clone() },
                PairwiseData { lo: 1, hi: 4, pairs: m.clone() },
                PairwiseData { lo: 2, hi: 5, pairs: m.clone() },
                PairwiseData { lo: 3, hi: 5, pairs: m.clone() },
                PairwiseData { lo: 4, hi: 6, pairs: m.clone() },
                PairwiseData { lo: 5, hi: 6, pairs: m },
            ],
        }
    }

    fn base() -> (Vec<f64>, Vec<f64>) {
        let pi = vec![0.3, 0.2, 0.25, 0.25];
        (crate::kernels::block_gibbs::build_gtr_q(&[1.0, 2.6, 0.8, 1.3, 0.9, 1.7], &pi, true), pi)
    }

    /// `log Γ(x; shape, rate)` with its own `ln Γ` — independent of `numerics::gamma` so the
    /// reference cannot inherit a defect from the engine's special functions.
    fn log_gamma_density(x: f64, shape: f64, rate: f64) -> f64 {
        if x <= 0.0 {
            return f64::NEG_INFINITY;
        }
        shape * rate.ln() - ln_gamma(shape) + (shape - 1.0) * x.ln() - rate * x
    }

    fn ln_gamma(x: f64) -> f64 {
        const G: [f64; 9] = [
            0.999_999_999_999_809_93, 676.520_368_121_885_1, -1259.139_216_722_402_8,
            771.323_428_777_653_1, -176.615_029_162_140_6, 12.507_343_278_686_905,
            -0.138_571_095_265_720_12, 9.984_369_578_019_572e-6, 1.505_632_735_149_311_6e-7,
        ];
        if x < 0.5 {
            return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - ln_gamma(1.0 - x);
        }
        let x = x - 1.0;
        let mut a = G[0];
        let t = x + 7.5;
        for (i, &g) in G.iter().enumerate().skip(1) {
            a += g / (x + i as f64);
        }
        0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
    }

    fn log_post(h: &History, nu: f64) -> f64 {
        let (bq, bpi) = base();
        let rates = crate::numerics::gamma::yang_gamma_rates(M, ALPHA);
        let sw = vec![1.0 / M as f64; M];
        let (q, pi) = super::build_raser_compound_q(&bq, &bpi, &rates, nu, &sw);
        // ⛔ The m·A COMPOUND obs table: residue `x` lights `{k·A + x}` for every rate class.  With
        //    the base-A table the leaf would light one state of sixteen and the peel would be wrong
        //    — finite and wrong, which is the whole hazard of this family.
        let table = ObsTable::compound(M, bpi.len());
        log_sub_history(h, &q, &pi, &table) + log_gamma_density(nu, PRIOR_SHAPE, PRIOR_RATE)
    }

    struct Ref { mean: f64, sd: f64, q25: f64, q50: f64, q75: f64, tail: f64 }

    fn grid_reference(h: &History) -> Ref {
        let dx = (HI - LO) / GRID_N as f64;
        let xs: Vec<f64> = (0..GRID_N).map(|i| LO + (i as f64 + 0.5) * dx).collect();
        let lp: Vec<f64> = xs.iter().map(|&x| log_post(h, x)).collect();
        let mx = lp.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = lp.iter().map(|l| (l - mx).exp()).collect();
        let z: f64 = w.iter().sum();
        let p: Vec<f64> = w.iter().map(|x| x / z).collect();
        let mean: f64 = xs.iter().zip(&p).map(|(x, q)| x * q).sum();
        let var: f64 = xs.iter().zip(&p).map(|(x, q)| (x - mean) * (x - mean) * q).sum();
        // The CDF is INTERPOLATED across the cell — see `models/codon.rs`'s note: the step form
        // quantises the answer to the cell width and shows up as a systematic offset.
        let quant = |target: f64| -> f64 {
            let mut acc = 0.0f64;
            for (k, q) in p.iter().enumerate() {
                let prev = acc;
                acc += q;
                if acc >= target {
                    if k == 0 || *q <= 0.0 {
                        return xs[k];
                    }
                    return xs[k - 1] + ((target - prev) / q) * (xs[k] - xs[k - 1]);
                }
            }
            *xs.last().unwrap()
        };
        let cut = GRID_N - GRID_N / 100;
        Ref { mean, sd: var.sqrt(), q25: quant(0.25), q50: quant(0.5), q75: quant(0.75),
              tail: p[cut..].iter().sum() }
    }

    fn quantile(sorted: &[f64], t: f64) -> f64 {
        sorted[((t * sorted.len() as f64) as usize).min(sorted.len() - 1)]
    }

    #[test]
    fn the_nu_slide_samples_its_own_posterior() {
        let h = History::from_data(&fixture());
        let r = grid_reference(&h);
        assert!(r.tail < 1e-6, "the grid's top 1% carries {:.3e} of the mass — [{LO}, {HI}] is too narrow", r.tail);
        assert!(r.sd > 0.05, "the reference posterior is a spike (sd {:.4})", r.sd);

        let (bq, bpi) = base();
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.05; c.mu = 0.06; c.r = 0.4;
        c.seed = 20261203; c.n = 60_000; c.scale_bound = 0.3;
        c.max_internal_seq_len_ratio = 2.0;
        c.band_width = f64::INFINITY; c.max_seq_length = f64::INFINITY; c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY; c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0; c.temperature_sub = 1.0; c.temperature_indel = 1.0;
        c.subtree_expansion_prob = 0.5; c.reattach_attach_beta = 0.1;
        c.record_trace = true; c.thinning = 6;
        // ⛔ Only the ν slide is live: any mover that changed the history would change the very
        //    posterior the grid is a reference for.
        c.raser = Some(RaserModelWire {
            base_q: bq.clone(), base_pi: bpi.clone(), m: M, nu: 1.0, alpha: ALPHA,
            sample_alpha: false,
            // σ = 1.2 rather than the production 0.3 — see the ω sibling: σ is a mixing knob, DB must
            // hold at any width, and a wider jump makes a missing Jacobian louder.
            sigma: 1.2,
            w_nu: 1.0, w_alpha: 0.0,
            nu_shape: PRIOR_SHAPE, nu_rate: PRIOR_RATE, alpha_shape: 1.0, alpha_rate: 1.0,
        });
        let out = run_mcmc_native(&fixture(), &bq, &bpi, c);

        let i = out.scalar_param_names.iter().position(|n| n == "raser.nu").expect("no raser.nu in the schema");
        let mut v: Vec<f64> = out.sampled_scalar_params.iter().map(|row| row[i]).collect();
        assert!(v.len() >= 6_000, "only {} samples", v.len());
        let accepted = out.trace.iter().filter(|r| r.accepted).count();
        assert!(accepted > 100, "only {accepted} accepts");
        let distinct = { let mut b: Vec<u64> = v.iter().map(|x| x.to_bits()).collect(); b.sort_unstable(); b.dedup(); b.len() };
        assert!(distinct > v.len() / 10, "only {distinct} distinct ν in {} samples", v.len());

        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let sd = (v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / v.len() as f64).sqrt();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for (label, got, want, tol) in [
            ("mean", mean, r.mean, 0.15f64),
            ("sd", sd, r.sd, 0.20),
            ("q25", quantile(&v, 0.25), r.q25, 0.20),
            ("q50", quantile(&v, 0.50), r.q50, 0.20),
            ("q75", quantile(&v, 0.75), r.q75, 0.20),
        ] {
            assert!(
                (got - want).abs() < tol * r.sd,
                "{label}: chain {got:.4}, grid {want:.4} (Δ {:.4} vs {tol}·sd = {:.4})",
                (got - want).abs(), tol * r.sd
            );
        }
        println!("ν: chain mean {mean:.4} sd {sd:.4} | grid {:.4}/{:.4} q25/50/75 {:.3}/{:.3}/{:.3} | tail {:.2e} n={}",
                 r.mean, r.sd, r.q25, r.q50, r.q75, r.tail, v.len());
    }
}
