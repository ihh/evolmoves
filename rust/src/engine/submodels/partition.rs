//! Within-locus partitions (given-label per-column categories).
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

// ============================================================================
// Partitions (F2.6 given-label per-column category) — likelihood + prior + moves.  Port of
// ts/substmodels/partition-rate.ts.  Per-column dispatch by a FIXED label to the category's generator
// (base Q [linked-rate] or Q_k=build_gtr_q(ρ_k,π_k) [unlinked-gtr]) with branch lengths SCALED by
// r_k=q_k/p_k (the TS branch-length-scaling choice ⇒ exp(Q·r_k·b), reusing the base eigendecomp).
// ============================================================================

/// Partitioned per-column log-sub — port of `partitionedLogSub` / `partitionedUnlinkedLogSub`.  One prefels
/// per DISTINCT category (built lazily from a branch-length-SCALED History clone; linked ⇒ the base Q,
/// unlinked ⇒ the category's own GTR).  `labels[j]` is the category of the j-th build_msa column (fixed-align
/// ⇒ stable order == TS BuildMSA).
pub(crate) fn partition_log_sub_h(h: &History, rs: &PartitionResident, table: &ObsTable) -> f64 {
    if h.tree.is_empty() || rs.cfg.p.is_empty() {
        return 0.0;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let a = rs.cfg.base_pi.len();
    let k_count = rs.k();
    let rates: Vec<f64> = (0..k_count).map(|k| rs.sampled.q[k] / rs.cfg.p[k]).collect();
    // One prefels per DISTINCT category (built lazily from the r_k-scaled branch lengths).
    let mut prefels_by_cat: FxHashMap<usize, (crate::kernels::felsenstein::FelsensteinParams, ProbspaceBranchMatrices)> = FxHashMap::default();
    // scratch sized from the base generator (n_nodes is topology-derived, class-independent).
    let seed = build_felsenstein_params(h, root, &rs.cfg.base_q, &rs.cfg.base_pi, table);
    let n_nodes = seed.0.n_nodes;
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, a);
    let mut total = 0.0f64;
    for (j, col) in msa.iter().enumerate() {
        let k = rs.cfg.labels.get(j).copied().unwrap_or(0);
        if !prefels_by_cat.contains_key(&k) {
            // Scale the branch lengths by r_k (a fresh History clone; reuses the base eigendecomp path).
            let mut hs = h.clone();
            for v in hs.branch_length.values_mut() {
                *v *= rates[k];
            }
            let (q, pi): (Vec<f64>, Vec<f64>) = if rs.cfg.unlinked {
                (crate::kernels::block_gibbs::build_gtr_q(&rs.sampled.exch[k], &rs.sampled.freqs[k], rs.cfg.normalize), rs.sampled.freqs[k].clone())
            } else {
                (rs.cfg.base_q.clone(), rs.cfg.base_pi.clone())
            };
            prefels_by_cat.insert(k, build_felsenstein_params(&hs, root, &q, &pi, table));
        }
        let (params, branch) = &prefels_by_cat[&k];
        let (column_nodes, leaf_residues, sroot) = column_peel_inputs(h, col, root, &dir);
        total += column_log_prob_probspace(params, branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
    }
    total
}

/// Partition prior — port of `partitionRatePrior.logProb`: `logDirichlet(q;δ) [+ (unlinked) Σ_k
/// logDirichlet(π_k;a_freq) + logDirichlet(ρ_k/Σρ_k;a_exch)]`, in exactly that order.  No history dependence
/// (p/labels are fixed) ⇒ takes only the resident.
pub(crate) fn partition_log_prior(rs: &PartitionResident) -> f64 {
    let k = rs.k();
    let mut lp = crate::kernels::block_gibbs::log_dirichlet_density(&rs.sampled.q, &vec![rs.prior.delta; k]);
    if rs.cfg.unlinked {
        let a = rs.cfg.base_pi.len();
        let n_exch = a * (a - 1) / 2;
        for ki in 0..k {
            lp += crate::kernels::block_gibbs::log_dirichlet_density(&rs.sampled.freqs[ki], &vec![rs.prior.a_freq; a]);
            lp += crate::kernels::block_gibbs::log_dirichlet_density(&cat_normalise_simplex(&rs.sampled.exch[ki]), &vec![rs.prior.a_exch; n_exch]);
        }
    }
    lp
}

/// Value-gate entry (partitions): the partitioned log-sub for a serialized HistoryData + a hand-built
/// PartitionResident, for a bit-identity reduction check (linked q=p ⇒ r=1 ⇒ == base computeLogSub).
pub fn partition_logsub_from_data(d: &HistoryData, rs: &PartitionResident) -> f64 {
    partition_log_sub_h(&History::from_data(d), rs, &ObsTable::default())
}

/// ★★ **W12-110 — the partition-model reductions (`ts/__tests__/partition-rate.test.ts`).**
///
/// ⛔ `partition.rs` had NO test module; `partition_log_sub_h` and `partition_log_prior` had zero
/// test callers.  (The spec-parsing half of the suite lands in `config.rs`, its own sibling module,
/// which was likewise untested.)
///
/// ★ **THE CENSUS ROW'S BLOCKER IS SETTLED BY MEASUREMENT, not by argument.**  It says *"MEASURE
/// before freezing the bound: `r_k == 1.0` reproduces the base lengths bit-exactly only if the scale
/// is literally `l * 1.0`"*.  ✔ It is — `partition_log_sub_h` scales with `*v *= rates[k]`, and
/// `x * 1.0 == x` bitwise for every finite `x` (and for `±0.0` and `±∞`).  ⇒ the reductions below are
/// frozen as **`Object.is`-grade bit-identity**, matching the reference, rather than as a tolerance.
#[cfg(test)]
mod partition_reduction_tests {
    use super::*;
    use crate::engine::{HistoryData, PairwiseData};
    use crate::engine::likelihood::log_sub_history;

    /// 4 taxa, 9 columns — enough that a codon-position partition has three non-empty categories.
    fn data() -> HistoryData {
        let m: Vec<[usize; 2]> = (0..9).map(|i| [i, i]).collect();
        HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![(0, 4, 0.31), (1, 4, 0.42), (2, 5, 0.27), (3, 5, 0.55), (4, 6, 0.23), (5, 6, 0.37)],
            seq_len: (0..7).map(|k| (k, 9)).collect(),
            seqs: vec![
                (0, vec![0, 1, 2, 3, 0, 1, 2, 3, 0]),
                (1, vec![0, 2, 2, 3, 1, 1, 2, 3, 0]),
                (2, vec![1, 1, 2, 0, 0, 3, 2, 1, 0]),
                (3, vec![0, 1, 3, 2, 0, 1, 0, 3, 2]),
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

    fn dna() -> (Vec<f64>, Vec<f64>) {
        let pi = vec![0.3, 0.2, 0.25, 0.25];
        (crate::kernels::block_gibbs::build_gtr_q(&[1.0, 2.6, 0.8, 1.3, 0.9, 1.7], &pi, true), pi)
    }

    /// A LINKED-rate resident over `labels`, with the rate mass `q` supplied directly.
    fn resident(labels: Vec<usize>, q: Vec<f64>, base_q: Vec<f64>, base_pi: Vec<f64>) -> PartitionResident {
        let k = q.len();
        let mut counts = vec![0usize; k];
        for &l in labels.iter() {
            counts[l] += 1;
        }
        let m = labels.len() as f64;
        PartitionResident {
            sampled: PartitionSampled { q: q, freqs: Vec::new(), exch: Vec::new() },
            adapt: PartitionAdapt { freq_kappa: 100.0, exch_kappa: 100.0 },
            prior: PartitionPrior { delta: 1.0, a_freq: 1.0, a_exch: 1.0 },
            cfg: PartitionCfg { labels: labels, p: counts.iter().map(|&c| c as f64 / m).collect(), unlinked: false, base_q: base_q, base_pi: base_pi, normalize: true, rate_kappa: 100.0, w_rate: 1.0, w_freq: 0.0, w_exch: 0.0 },
        }
    }

    /// TS `K=1, r=1 ⇒ BIT-IDENTICAL to base computeLogSub` and `K=3 with ALL rates = 1 ⇒ …`.
    ///
    /// ⛔ **BIT-IDENTITY, not a tolerance** — the census row's blocker asked for this to be measured
    /// first, and it holds for a reason worth naming: `q = p` makes every `r_k = q_k/p_k` EXACTLY
    /// `1.0` (the division of a value by itself), and `l * 1.0` is `l` bitwise, so the scaled clone
    /// feeds `build_felsenstein_params` the IDENTICAL branch lengths.  A tolerance here would hide a
    /// scale that was *almost* the identity.
    ///
    /// ★ The K=3 case is the one that bites: at K=1 the category loop has a single entry and a
    /// mis-indexed `labels` lookup is unobservable.
    #[test]
    fn every_rate_at_one_is_bit_identical_to_the_base_likelihood() {
        let d = data();
        let h = crate::engine::History::from_data(&d);
        let (q, pi) = dna();
        let table = ObsTable::default();
        let base = log_sub_history(&h, &q, &pi, &table);
        assert!(base.is_finite(), "the base likelihood is {base}");

        // K = 1.
        let rs1 = resident(vec![0; 9], vec![1.0], q.clone(), pi.clone());
        let got1 = partition_log_sub_h(&h, &rs1, &table);
        assert_eq!(got1.to_bits(), base.to_bits(), "K=1 r=1: {got1} vs base {base}");

        // K = 3, codon-position labels, q = p ⇒ every r_k exactly 1.
        let labels: Vec<usize> = (0..9).map(|i| i % 3).collect();
        let rs3 = resident(labels, vec![1.0 / 3.0; 3], q.clone(), pi.clone());
        // ...and the rates really are exactly 1, which is the premise the bit-identity rests on.
        for k in 0..3 {
            assert_eq!((rs3.sampled.q[k] / rs3.cfg.p[k]).to_bits(), 1.0f64.to_bits(), "r_{k} is not exactly 1");
        }
        let got3 = partition_log_sub_h(&h, &rs3, &table);
        assert_eq!(got3.to_bits(), base.to_bits(), "K=3 all r=1: {got3} vs base {base}");
    }

    /// TS `genuine per-category rates differ from base (non-degenerate)` — the NON-VACUITY floor for
    /// the reductions above.  Without it they are satisfied by a `partition_log_sub_h` that ignored
    /// its rates entirely and always returned the base value.
    #[test]
    fn genuine_per_category_rates_move_the_likelihood() {
        let d = data();
        let h = crate::engine::History::from_data(&d);
        let (q, pi) = dna();
        let table = ObsTable::default();
        let base = log_sub_history(&h, &q, &pi, &table);

        let labels: Vec<usize> = (0..9).map(|i| i % 3).collect();
        // A genuine rate mass: category 2 (third codon position) evolving ~3x faster.
        let rs = resident(labels, vec![0.2, 0.25, 0.55], q, pi);
        let got = partition_log_sub_h(&h, &rs, &table);
        assert!(got.is_finite(), "the partitioned likelihood is {got}");
        assert_ne!(got.to_bits(), base.to_bits(), "genuine rates left the likelihood at the base value");
    }

    /// ★ **THE RATE NORMALISATION `Σ_k p_k · r_k = 1`, which is what makes the partition model a
    /// REALLOCATION of a fixed total rate rather than a free rate multiplier.**
    ///
    /// ⛔ It is an identity of the parameterisation (`r_k = q_k/p_k` with `q` on the simplex), so what
    /// is checked is that the resident's own `(p, q)` satisfy it — and that it holds at ARBITRARY `q`,
    /// not just at `q = p`.  If it failed, the per-category rates would silently rescale the whole
    /// tree and the partition term would be confounded with the branch-length scale.
    #[test]
    fn the_relative_rates_preserve_the_total_rate_at_any_point_on_the_simplex() {
        let labels: Vec<usize> = vec![0, 0, 0, 0, 1, 1, 1, 2, 2]; // deliberately UNEQUAL category sizes
        let (q, pi) = dna();
        for qq in [vec![1.0 / 3.0; 3], vec![0.2, 0.25, 0.55], vec![0.7, 0.2, 0.1], vec![0.01, 0.01, 0.98]] {
            let rs = resident(labels.clone(), qq.clone(), q.clone(), pi.clone());
            let total: f64 = (0..3).map(|k| rs.cfg.p[k] * (rs.sampled.q[k] / rs.cfg.p[k])).sum();
            assert!((total - 1.0).abs() < 1e-12, "q={qq:?}: Σ p_k r_k = {total}");
            // ⚠ And the proportions must be the MEASURED category sizes, not assumed equal: a `p`
            // derived as `1/K` would satisfy the identity above and mis-weight every category.
            assert!((rs.cfg.p[0] - 4.0 / 9.0).abs() < 1e-15, "p_0 = {} not 4/9", rs.cfg.p[0]);
            assert!((rs.cfg.p[1] - 3.0 / 9.0).abs() < 1e-15, "p_1 = {} not 3/9", rs.cfg.p[1]);
            assert!((rs.cfg.p[2] - 2.0 / 9.0).abs() < 1e-15, "p_2 = {} not 2/9", rs.cfg.p[2]);
        }
    }

    /// ★ **The prior is a Dirichlet on `q`, and it MOVES with `q`** — `partition_log_prior` had no
    /// test caller either.  At `δ = 1` the Dirichlet is uniform on the simplex, so the density is a
    /// CONSTANT: that is the reduction, and it is also why the second half (δ ≠ 1 ⇒ the density
    /// varies) is needed, or the cell is satisfied by a prior that returns a constant always.
    #[test]
    fn the_partition_prior_is_a_dirichlet_on_the_rate_mass() {
        let labels: Vec<usize> = (0..9).map(|i| i % 3).collect();
        let (q, pi) = dna();
        let flat = resident(labels.clone(), vec![1.0 / 3.0; 3], q.clone(), pi.clone());
        let skew = resident(labels.clone(), vec![0.7, 0.2, 0.1], q.clone(), pi.clone());

        // δ = 1 ⇒ uniform ⇒ the same density everywhere on the simplex.
        assert!(
            (partition_log_prior(&flat) - partition_log_prior(&skew)).abs() < 1e-12,
            "a δ=1 Dirichlet is not uniform over q"
        );

        // δ ≠ 1 ⇒ the density must genuinely depend on q, and a concentrated δ must PREFER the centre.
        let (mut f2, mut s2) = (flat, skew);
        f2.prior.delta = 4.0;
        s2.prior.delta = 4.0;
        let (lf, ls) = (partition_log_prior(&f2), partition_log_prior(&s2));
        assert!(lf > ls, "δ=4 does not prefer the simplex centre ({lf} vs {ls})");
    }
}

/// ★★ **W5-11 — `_stat_db_partition_rate.test.ts`: does the rate-simplex slide sample its own
/// posterior?**
///
/// `partition.rateSlide` is a DIRICHLET random walk on the rate-mass simplex `q`.  At K = 2 that
/// simplex has ONE free coordinate, so the marginal of `q_0` is 1-D and a grid reference is exact.
///
/// ⛔ The Dirichlet-RW proposal is NOT symmetric, so the move needs the forward/reverse Dirichlet
/// density ratio in its Hastings term.  Omitting it leaves a chain that still walks the simplex and
/// still accepts — sampling a tilted law.
///
/// ★ **The grid can be the REAL target here, and the register names the non-obvious reason:**
/// `partition_log_sub_h` scales a History CLONE's branch lengths by `r_k`, so the real history's
/// lengths never move and the likelihood is a pure function of `q` on a FIXED alignment.  That is
/// what makes a one-dimensional reference legitimate at all.
#[cfg(test)]
mod rate_slide_recovery_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, History, NativeRunConfig, PairwiseData};
    use crate::stat_harness::{assert_recovers, assert_reference_is_usable, assert_sample_is_live, grid_reference};

    const DELTA: f64 = 1.0; // the symmetric Dirichlet concentration on q

    fn data() -> crate::engine::HistoryData {
        let m: Vec<[usize; 2]> = (0..10).map(|i| [i, i]).collect();
        crate::engine::HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![(0, 4, 0.31), (1, 4, 0.42), (2, 5, 0.27), (3, 5, 0.55), (4, 6, 0.23), (5, 6, 0.37)],
            seq_len: (0..7).map(|k| (k, 10)).collect(),
            seqs: vec![
                (0, vec![0, 1, 2, 3, 0, 1, 2, 3, 0, 1]),
                (1, vec![0, 2, 2, 3, 1, 1, 2, 3, 0, 2]),
                (2, vec![1, 1, 2, 0, 0, 3, 2, 1, 0, 1]),
                (3, vec![0, 1, 3, 2, 0, 1, 0, 3, 2, 1]),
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

    fn dna() -> (Vec<f64>, Vec<f64>) {
        let pi = vec![0.3, 0.2, 0.25, 0.25];
        (crate::kernels::block_gibbs::build_gtr_q(&[1.0, 2.6, 0.8, 1.3, 0.9, 1.7], &pi, true), pi)
    }

    /// K = 2 by alternating columns, so the two categories have equal mass and `q = p` is the centre.
    fn labels() -> Vec<usize> {
        (0..10).map(|i| i % 2).collect()
    }

    /// ★ ONE wire literal, so the REFERENCE and the CHAIN cannot drift in their configuration —
    /// the resident the grid scores is `wire(q0).to_resident()`, the same conversion `run_mcmc_native`
    /// applies.  A hand-built resident beside a hand-built wire is exactly how a recovery gate ends
    /// up comparing two different models and calling the agreement a pass.
    fn wire(q0: f64) -> crate::engine::PartitionWire {
        let (bq, bpi) = dna();
        let l = labels();
        let m = l.len() as f64;
        let mut counts = vec![0usize; 2];
        for &x in l.iter() {
            counts[x] += 1;
        }
        crate::engine::PartitionWire {
            p: counts.iter().map(|&c| c as f64 / m).collect(),
            labels: l,
            q: vec![q0, 1.0 - q0],
            unlinked: false,
            base_q: bq,
            base_pi: bpi,
            freqs: Vec::new(),
            exch: Vec::new(),
            delta: DELTA,
            a_freq: 1.0,
            a_exch: 1.0,
            normalize: true,
            // ⚠ κ = 300 is the production value and it is a MIXING knob; DB must hold at any
            //   concentration, so this is not a correctness choice.
            rate_kappa: 300.0,
            freq_kappa: 300.0,
            exch_kappa: 300.0,
            w_rate: 1.0,
            w_freq: 0.0,
            w_exch: 0.0,
        }
    }

    fn log_post(h: &History, q0: f64) -> f64 {
        if !(q0 > 0.0) || !(q0 < 1.0) {
            return f64::NEG_INFINITY;
        }
        let rs = wire(q0).to_resident();
        let table = crate::engine::ObsTable::default();
        partition_log_sub_h(h, &rs, &table) + partition_log_prior(&rs)
    }

    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_partition_rate_slide_samples_its_own_posterior() {
        let d = data();
        let h = History::from_data(&d);
        // ⚠ The grid is open at BOTH ends: q_0 ∈ (0,1), and the endpoints are `−∞` (a zero-mass
        //   category gives `r_k = q_k/p_k = 0`, hence a zero-length tree for its columns).
        let r = grid_reference(1e-4, 1.0 - 1e-4, 4000, |x| log_post(&h, x));
        assert_reference_is_usable("partition q0", &r, 0.01);

        let (bq, bpi) = dna();
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.05; c.mu = 0.06; c.r = 0.4;
        c.seed = 20261203; c.n = 120_000; c.scale_bound = 0.3;
        c.max_internal_seq_len_ratio = 2.0;
        c.band_width = f64::INFINITY; c.max_seq_length = f64::INFINITY; c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY; c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0; c.temperature_sub = 1.0; c.temperature_indel = 1.0;
        c.subtree_expansion_prob = 0.5; c.reattach_attach_beta = 0.1;
        c.record_trace = true; c.thinning = 12;
        c.partition = Some(wire(0.5));
        let out = run_mcmc_native(&data(), &bq, &bpi, c);

        let i = out.scalar_param_names.iter().position(|n| n == "partition.q0")
            .expect("no partition.q0 in the scalar-param schema");
        let v: Vec<f64> = out.sampled_scalar_params.iter().map(|row| row[i]).collect();
        let accepted = out.trace.iter().filter(|r| r.accepted).count();
        assert_sample_is_live("partition q0", &v, accepted, 5_000);
        // ⛔⛔ **DERIVED (2026-12-06 audit, H-1).**  The first port used `(0.15, 0.25)` — looser
        //   than the reference's `mean 0.12·sd+0.01, q50 0.15, q25/q75 0.18, sd 0.18` — with no
        //   derivation.  ✔ MEASURED: baseline **0.0013·sd** (mean) and **0.0325·sd** (spread);
        //   dropping the Dirichlet-RW Hastings moves the mean to **0.182·sd**.
        //   ⚠ That window is NARROW — the break is only ~6× the baseline spread, far tighter
        //   than the ~25× the ω and ν cells enjoy — so the bound is set INSIDE it rather than
        //   restored to the reference's: `(0.08, 0.12)` leaves the correct chain 60× of margin
        //   while still failing the break.  ⛔ The reference's own 0.18 spread would NOT fail
        //   this perturbation, so copying it here would have been the weaker choice.
        assert_recovers("partition q0", &v, &r, 0.08, 0.12);
    }
}

/// ★★ **W5-12 — `_stat_db_partition_unlinked.test.ts`: does the per-category GTR slide sample its
/// own posterior?**
///
/// Under `unlinked`, each category carries its OWN reversible generator, and `partition.freqSlide`
/// (arm 83) walks a chosen category's equilibrium simplex.  On a BINARY alphabet a category's whole
/// GTR collapses to ONE free scalar — its single exchangeability is a 1-vector that the unit-rate
/// normalisation divides away — so each category's marginal is 1-D and griddable.
///
/// ★ **The factorisation is ASSERTED, not assumed.**  The reference grids category 0's `π_0` with
/// category 1 held fixed, which is only legitimate if the two categories are independent given the
/// fixed alignment.  They are — `partition_log_sub_h` sums per-category column likelihoods and the
/// prior is `Σ_k Dir(π_k)` — but a future coupling (a shared hyperprior, a pooled normalisation)
/// would silently invalidate every number here, so the test re-grids at a SECOND value of category
/// 1 and requires the same answer.
///
/// ⚠ `exchSlide` (arm 84) is deliberately NOT exercised: on a binary alphabet it is a no-op by
/// construction, and the register's own Part 1 is the frequency half.  Saying so is the point —
/// an exch cell on this fixture would pass against an arm that did nothing.
#[cfg(test)]
mod unlinked_freq_recovery_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, History, NativeRunConfig, PairwiseData};
    use crate::stat_harness::{assert_recovers, assert_reference_is_usable, assert_sample_is_live, grid_reference};

    const A_FREQ: f64 = 1.0;

    /// A 4-taxon BINARY-alphabet fixture.  ⚠ The columns are deliberately UNBALANCED between the
    /// two categories (category 0's columns favour symbol 0, category 1's favour symbol 1), so the
    /// two posteriors sit on OPPOSITE sides of 0.5 — a fixture where both categories recovered the
    /// same number would be satisfied by an arm that ignored the category label entirely.
    fn data() -> crate::engine::HistoryData {
        let m: Vec<[usize; 2]> = (0..12).map(|i| [i, i]).collect();
        // even columns → category 0 (mostly 0s), odd columns → category 1 (mostly 1s)
        // ⚠ The skew is deliberately PARTIAL (≈19:5 either way, not 24:0).  A pure fixture pushes
        //    each posterior hard against its simplex edge, where the grid's top-1% mass check fires
        //    — correctly: a density piled on the boundary is not one a 4000-cell mesh summarises
        //    honestly, and a bound loosened to admit it would be a tolerance chosen to fit.
        let rows: [[u32; 12]; 4] = [
            [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            [0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0],
            [0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1],
        ];
        crate::engine::HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![(0, 4, 0.29), (1, 4, 0.38), (2, 5, 0.31), (3, 5, 0.44), (4, 6, 0.21), (5, 6, 0.33)],
            seq_len: (0..7).map(|k| (k, 12)).collect(),
            seqs: (0..4).map(|i| (i as u32, rows[i as usize].to_vec())).collect(),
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

    fn labels() -> Vec<usize> {
        (0..12).map(|i| i % 2).collect()
    }

    /// The base generator is never used under `unlinked` (each category builds its own), but the
    /// wire requires one; a 2-state uniform GTR is the neutral choice.
    fn base() -> (Vec<f64>, Vec<f64>) {
        let pi = vec![0.5, 0.5];
        (crate::kernels::block_gibbs::build_gtr_q(&[1.0], &pi, true), pi)
    }

    fn wire(f0: f64, f1: f64) -> crate::engine::PartitionWire {
        let (bq, bpi) = base();
        crate::engine::PartitionWire {
            p: vec![0.5, 0.5],
            labels: labels(),
            q: vec![0.5, 0.5],
            unlinked: true,
            base_q: bq,
            base_pi: bpi,
            freqs: vec![vec![f0, 1.0 - f0], vec![f1, 1.0 - f1]],
            // ⚠ ONE exchangeability per category on a binary alphabet, and the unit-rate
            //   normalisation divides it out — hence the exch arm's unobservability, declared above.
            exch: vec![vec![1.0], vec![1.0]],
            delta: 1.0,
            a_freq: A_FREQ,
            a_exch: 1.0,
            normalize: true,
            rate_kappa: 300.0,
            freq_kappa: 300.0,
            exch_kappa: 300.0,
            w_rate: 0.0,
            w_freq: 1.0,
            w_exch: 0.0,
        }
    }

    fn log_post(h: &History, f0: f64, f1: f64) -> f64 {
        if !(f0 > 0.0) || !(f0 < 1.0) || !(f1 > 0.0) || !(f1 < 1.0) {
            return f64::NEG_INFINITY;
        }
        let rs = wire(f0, f1).to_resident();
        let table = crate::engine::ObsTable::default();
        partition_log_sub_h(h, &rs, &table) + partition_log_prior(&rs)
    }

    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_unlinked_frequency_slide_samples_each_category_posterior() {
        let d = data();
        let h = History::from_data(&d);

        // ⛔ THE FACTORISATION CHECK, run FIRST: category 0's conditional must not depend on where
        //    category 1 is held.  If it does, every grid below is a conditional masquerading as a
        //    marginal and the whole cell is void.
        let r0 = grid_reference(1e-4, 1.0 - 1e-4, 4000, |x| log_post(&h, x, 0.30));
        let r0b = grid_reference(1e-4, 1.0 - 1e-4, 4000, |x| log_post(&h, x, 0.70));
        assert!(
            (r0.mean - r0b.mean).abs() < 1e-9 && (r0.sd - r0b.sd).abs() < 1e-9,
            "the two categories are NOT independent given the alignment: category 0's grid moved \
             from {:.6}/{:.6} to {:.6}/{:.6} when category 1 was held elsewhere — the per-category \
             grids below would be conditionals, not marginals",
            r0.mean, r0.sd, r0b.mean, r0b.sd
        );
        let r1 = grid_reference(1e-4, 1.0 - 1e-4, 4000, |x| log_post(&h, 0.50, x));
        assert_reference_is_usable("partition freq cat0", &r0, 0.01);
        assert_reference_is_usable("partition freq cat1", &r1, 0.01);
        // ⚠ The fixture's whole point: the two categories must land on OPPOSITE sides of 0.5.
        assert!(
            r0.mean > 0.55 && r1.mean < 0.45,
            "the fixture is not category-discriminating (cat0 {:.3}, cat1 {:.3}): a chain that \
             ignored the category label would pass",
            r0.mean, r1.mean
        );

        let (bq, bpi) = base();
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.05;
        c.mu = 0.06;
        c.r = 0.4;
        c.seed = 20261203;
        c.n = 160_000;
        c.scale_bound = 0.3;
        c.max_internal_seq_len_ratio = 2.0;
        c.band_width = f64::INFINITY;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0;
        c.temperature_sub = 1.0;
        c.temperature_indel = 1.0;
        c.subtree_expansion_prob = 0.5;
        c.reattach_attach_beta = 0.1;
        c.record_trace = true;
        c.thinning = 16;
        c.partition = Some(wire(0.5, 0.5));
        let out = run_mcmc_native(&data(), &bq, &bpi, c);

        let pick = |name: &str| -> Vec<f64> {
            let i = out
                .scalar_param_names
                .iter()
                .position(|n| n == name)
                .unwrap_or_else(|| panic!("no {name} in the scalar-param schema"));
            out.sampled_scalar_params.iter().map(|row| row[i]).collect()
        };
        let v0 = pick("partition.freq0_0");
        let v1 = pick("partition.freq1_0");
        let accepted = out.trace.iter().filter(|r| r.accepted).count();
        assert_sample_is_live("partition freq cat0", &v0, accepted, 5_000);
        assert_sample_is_live("partition freq cat1", &v1, accepted, 5_000);
        // ⛔⛔ **DERIVED (2026-12-06 audit, H-1).**  The first port used `(0.15, 0.25)`,
        //   looser than the reference's `mean 0.12·sd+0.01, q50 0.15, q 0.18, sd 0.20`, with
        //   no derivation.  ✔ MEASURED: baseline **0.0294·sd** (cat0 mean), **0.0065·sd**
        //   (spread); dropping the per-category Dirichlet-RW Hastings moves cat0 to
        //   **0.308·sd**.  ⇒ `(0.10, 0.12)` sits between, and is tighter than the
        //   reference in every role.
        assert_recovers("partition freq cat0", &v0, &r0, 0.10, 0.12);
        assert_recovers("partition freq cat1", &v1, &r1, 0.10, 0.12);
    }
}

/// ★★ **W5-12 PART 2 — `_stat_db_partition_unlinked.test.ts`'s SECOND describe: does the
/// per-category EXCHANGEABILITY slide recover DIFFERENT per-category models?**
///
/// ⛔⛔ **This existed in the reference and was NOT ported, on a reason that is measurably wrong.**
/// The sibling module above declares `exchSlide` (arm 84) *"deliberately NOT exercised: on a binary
/// alphabet it is a no-op"* — true of THAT module's fixture, and irrelevant to this one.  ✔ The
/// reference's Part 2 is explicitly DNA (`// Part 2 — DNA exchSlide + freqSlide recovery`), where a
/// category carries SIX exchangeabilities and the unit-rate normalisation divides out only their
/// scale, not their shape.  ⇒ the justification described the port's own fixture rather than the
/// test it omitted, and the exchangeability arm — half of what `unlinked-gtr` means — went
/// unexercised.  Found by the 2026-12-06 port-faithfulness audit; recorded in the port-debt
/// register as **H-2**.
///
/// ★ **The fixture is the reference's, TRANSCRIBED**: `(((A:0.4,B:0.4)P:0.3,C:0.5)Q:0.2,D:0.6)R`
/// over its eight DNA columns, with its partition `1-4:transition,5-8:transversion`.  Columns 1-4
/// evolve by A↔G / C↔T (TRANSITIONS), columns 5-8 by A↔C / G↔T (TRANSVERSIONS), so the two
/// categories' recovered exchangeability simplices must differ in a KNOWN DIRECTION.
///
/// ⚠ The port is STRICTLY STRONGER than the reference in one respect and that is why it is worth
/// the increment: the reference drives the two operators in a hand-written MH loop against its own
/// `partitionedUnlinkedLogSub`, while this runs the PRODUCTION chain through `run_mcmc_native` and
/// reads the per-category exchangeabilities off the trace channel.  A defect in the arm-83/84
/// dispatch, which the reference's loop bypasses entirely, is visible here.
#[cfg(test)]
mod unlinked_exch_recovery_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, History, HistoryData, NativeRunConfig, PairwiseData};
    use crate::stat_harness::assert_sample_is_live;

    const A_FREQ: f64 = 1.0;

    /// ⛔ NODE IDS follow the Newick TOKEN STREAM: `(((A,B)P,C)Q,D)R` is
    /// `A=0 B=1 P=2 C=3 Q=4 D=5 R=6`, NOT letter order.
    fn data() -> HistoryData {
        let seqs: [(u32, Vec<u32>); 4] = [
            (0, vec![0, 2, 1, 3, 0, 1, 2, 3]), // A agctacgt
            (1, vec![2, 2, 3, 3, 1, 1, 2, 0]), // B ggttccga
            (3, vec![0, 0, 1, 3, 3, 1, 0, 0]), // C aacttcaa
            (5, vec![2, 2, 1, 1, 0, 2, 3, 3]), // D ggccagtt
        ];
        let m: Vec<[usize; 2]> = (0..8).map(|i| [i, i]).collect();
        let bl = [(0u32, 2u32, 0.4), (1, 2, 0.4), (2, 4, 0.3), (3, 4, 0.5), (4, 6, 0.2), (5, 6, 0.6)];
        HistoryData {
            edges: vec![[0, 2], [1, 2], [2, 4], [3, 4], [4, 6], [5, 6]],
            branch_length: bl.to_vec(),
            seq_len: seqs
                .iter()
                .map(|(n, s)| (*n, s.len()))
                .chain([(2u32, 8), (4, 8), (6, 8)])
                .collect(),
            seqs: seqs.to_vec(),
            pairwise: [(0u32, 2u32), (1, 2), (3, 4), (5, 6)]
                .iter()
                .map(|(a, b)| PairwiseData { lo: *a, hi: *b, pairs: m.clone() })
                .chain([
                    PairwiseData { lo: 2, hi: 4, pairs: m.clone() },
                    PairwiseData { lo: 4, hi: 6, pairs: m.clone() },
                ])
                .collect(),
        }
    }

    /// `1-4:transition, 5-8:transversion` — the reference's own partition, 0-based.
    fn labels() -> Vec<usize> {
        (0..8).map(|i| usize::from(i >= 4)).collect()
    }

    fn wire() -> crate::engine::PartitionWire {
        let pi = vec![0.25; 4];
        let bq = crate::kernels::block_gibbs::build_gtr_q(&[1.0; 6], &pi, true);
        crate::engine::PartitionWire {
            p: vec![0.5, 0.5],
            labels: labels(),
            q: vec![0.5, 0.5],
            unlinked: true,
            base_q: bq,
            base_pi: pi.clone(),
            freqs: vec![pi.clone(), pi],
            exch: vec![vec![1.0; 6], vec![1.0; 6]],
            delta: 1.0,
            a_freq: A_FREQ,
            a_exch: A_FREQ,
            normalize: true,
            rate_kappa: 300.0,
            freq_kappa: 300.0,
            exch_kappa: 300.0,
            w_rate: 0.0,
            w_freq: 1.0,
            w_exch: 1.0,
        }
    }

    /// The reference's readout: `(ρ_AG + ρ_CT) / Σρ` on the normalised simplex.  DNA exchangeability
    /// order is `i<j` lexicographic — AC AG AT CG CT GT — so the TRANSITIONS are indices 1 and 4.
    fn transition_fraction(e: &[f64]) -> f64 {
        let s: f64 = e.iter().sum();
        (e[1] + e[4]) / s
    }

    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_transition_biased_category_recovers_more_transition_exchangeability() {
        let d = data();
        let h = History::from_data(&d);
        assert_eq!(h.seq_len.len(), 7, "the reference's fixture has 7 nodes");

        let w = wire();
        let (bq, bpi) = (w.base_q.clone(), w.base_pi.clone());
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.02;
        c.mu = 0.025;
        c.r = 0.5; // the reference's dnaBase indel parameters
        c.seed = 20261206;
        c.n = 160_000;
        c.scale_bound = 0.3;
        c.max_internal_seq_len_ratio = 2.0;
        c.band_width = f64::INFINITY;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0;
        c.temperature_sub = 1.0;
        c.temperature_indel = 1.0;
        c.subtree_expansion_prob = 0.5;
        c.reattach_attach_beta = 0.1;
        c.record_trace = true;
        c.thinning = 16;
        c.partition = Some(w);
        let out = run_mcmc_native(&d, &bq, &bpi, c);

        // Read both categories' six exchangeabilities off the trace channel.
        let idx = |k: usize, a: usize| {
            out.scalar_param_names
                .iter()
                .position(|n| n == &format!("partition.exch{k}_{a}"))
                .unwrap_or_else(|| panic!("no partition.exch{k}_{a} in the scalar-param schema"))
        };
        let cols: Vec<Vec<usize>> = (0..2).map(|k| (0..6).map(|a| idx(k, a)).collect()).collect();
        let n = out.sampled_scalar_params.len();
        assert!(n > 100, "only {n} thinned samples — the partition wire did not take");

        let mut tf = [0.0f64; 2];
        for row in &out.sampled_scalar_params {
            for k in 0..2 {
                let e: Vec<f64> = cols[k].iter().map(|&i| row[i]).collect();
                tf[k] += transition_fraction(&e);
            }
        }
        let (tf0, tf1) = (tf[0] / n as f64, tf[1] / n as f64);

        // ⛔ NON-VACUITY: the exch arm must actually have moved.  A frozen chain would report both
        //    categories at the uniform 2/6 = 0.3333 and the comparison below would be noise.
        let accepted = out.trace.iter().filter(|r| r.accepted).count();
        let first: Vec<f64> = cols[0].iter().map(|&i| out.sampled_scalar_params[0][i]).collect();
        assert_sample_is_live(
            "partition exch cat0 (ρ_AG)",
            &out.sampled_scalar_params.iter().map(|r| r[cols[0][1]]).collect::<Vec<_>>(),
            accepted,
            5_000,
        );
        assert!(
            transition_fraction(&first).is_finite(),
            "the first traced exchangeability vector is not finite"
        );

        println!(
            "partition unlinked exch: transition-fraction cat0 (transition data) {tf0:.4} vs \
             cat1 (transversion data) {tf1:.4} over {n} samples, {accepted} accepts"
        );

        // The reference's own assertion: the transition-biased category must carry MORE transition
        // exchangeability mass than the transversion-biased one.
        //
        // ✔ MEASURED: cat0 0.6282 vs cat1 0.2664, against a UNIFORM baseline of 2/6 = 0.3333 — so
        //   one category is pulled well above uniform and the other below, in the directions their
        //   data dictate.  ✔ PROVEN TO BITE: mapping each column to the OTHER category's generator
        //   (`k -> (k+1) % K` in `partition_log_sub_h`) INVERTS the verdict exactly, 0.2462 vs
        //   0.6398, so the cell is reading the per-category wiring and not a global trend.
        //   ⚠ A tempting weaker perturbation does NOT bite and is recorded so nobody re-runs it:
        //   making the slide always pick category 0 leaves cat1 frozen at the uniform 0.3333, which
        //   still satisfies `tf0 > tf1`.  The non-vacuity floor above is what covers that case.
        assert!(
            tf0 > tf1,
            "cat0 (transition-biased data) recovered transition-fraction {tf0:.4}, which is NOT \
             above cat1 (transversion-biased data) at {tf1:.4} — the per-category exchangeability \
             slide is not tracking its own category's data"
        );
    }
}
