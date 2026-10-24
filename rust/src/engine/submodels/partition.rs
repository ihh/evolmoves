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
        let present: FxHashSet<Node> = col.iter().map(|&(n, _)| n).collect();
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    leaf_residues.push((n, seq[pos] as u8));
                }
            }
        }
        let sroot = subtree_root(&present, root, &dir);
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
