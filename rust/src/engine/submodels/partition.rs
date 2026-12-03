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
    if h.tree.is_empty() || rs.p.is_empty() {
        return 0.0;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let a = rs.base_pi.len();
    let k_count = rs.k();
    let rates: Vec<f64> = (0..k_count).map(|k| rs.q[k] / rs.p[k]).collect();
    // One prefels per DISTINCT category (built lazily from the r_k-scaled branch lengths).
    let mut prefels_by_cat: FxHashMap<usize, (crate::kernels::felsenstein::FelsensteinParams, ProbspaceBranchMatrices)> = FxHashMap::default();
    // scratch sized from the base generator (n_nodes is topology-derived, class-independent).
    let seed = build_felsenstein_params(h, root, &rs.base_q, &rs.base_pi, table);
    let n_nodes = seed.0.n_nodes;
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, a);
    let mut total = 0.0f64;
    for (j, col) in msa.iter().enumerate() {
        let k = rs.labels.get(j).copied().unwrap_or(0);
        if !prefels_by_cat.contains_key(&k) {
            // Scale the branch lengths by r_k (a fresh History clone; reuses the base eigendecomp path).
            let mut hs = h.clone();
            for v in hs.branch_length.values_mut() {
                *v *= rates[k];
            }
            let (q, pi): (Vec<f64>, Vec<f64>) = if rs.unlinked {
                (crate::kernels::block_gibbs::build_gtr_q(&rs.exch[k], &rs.freqs[k], rs.normalize), rs.freqs[k].clone())
            } else {
                (rs.base_q.clone(), rs.base_pi.clone())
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
    let mut lp = crate::kernels::block_gibbs::log_dirichlet_density(&rs.q, &vec![rs.delta; k]);
    if rs.unlinked {
        let a = rs.base_pi.len();
        let n_exch = a * (a - 1) / 2;
        for ki in 0..k {
            lp += crate::kernels::block_gibbs::log_dirichlet_density(&rs.freqs[ki], &vec![rs.a_freq; a]);
            lp += crate::kernels::block_gibbs::log_dirichlet_density(&cat_normalise_simplex(&rs.exch[ki]), &vec![rs.a_exch; n_exch]);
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
    use crate::engine::submodels::PartitionResident;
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
            p: counts.iter().map(|&c| c as f64 / m).collect(),
            labels,
            q,
            unlinked: false,
            base_q,
            base_pi,
            freqs: Vec::new(),
            exch: Vec::new(),
            delta: 1.0,
            a_freq: 1.0,
            a_exch: 1.0,
            normalize: true,
            rate_kappa: 100.0,
            freq_kappa: 100.0,
            exch_kappa: 100.0,
            w_rate: 1.0,
            w_freq: 0.0,
            w_exch: 0.0,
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
            assert_eq!((rs3.q[k] / rs3.p[k]).to_bits(), 1.0f64.to_bits(), "r_{k} is not exactly 1");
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
            let total: f64 = (0..3).map(|k| rs.p[k] * (rs.q[k] / rs.p[k])).sum();
            assert!((total - 1.0).abs() < 1e-12, "q={qq:?}: Σ p_k r_k = {total}");
            // ⚠ And the proportions must be the MEASURED category sizes, not assumed equal: a `p`
            // derived as `1/K` would satisfy the identity above and mis-weight every category.
            assert!((rs.p[0] - 4.0 / 9.0).abs() < 1e-15, "p_0 = {} not 4/9", rs.p[0]);
            assert!((rs.p[1] - 3.0 / 9.0).abs() < 1e-15, "p_1 = {} not 3/9", rs.p[1]);
            assert!((rs.p[2] - 2.0 / 9.0).abs() < 1e-15, "p_2 = {} not 2/9", rs.p[2]);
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
        f2.delta = 4.0;
        s2.delta = 4.0;
        let (lf, ls) = (partition_log_prior(&f2), partition_log_prior(&s2));
        assert!(lf > ls, "δ=4 does not prefer the simplex centre ({lf} vs {ls})");
    }
}
