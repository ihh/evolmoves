//! Per-column / per-branch class-mixture likelihoods + Gibbs sweeps: RASER, site-ω, branch-ω, branch-site-ω, site-ν, MutSel(-sites).
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

/// Value-gate entry (§A0 Inc 3a): the RASER-global-ν substitution-factor override score = the ordinary
/// per-column Felsenstein over the DENSE m·A compound generator (single-class-over-mA, `trivial` mix +
/// the m·A leaf-broadcast ObsTable), for a bit-identity check vs the TS `raser` `subOverride`.  `ν/α ≤ 0`
/// ⇒ −∞ (the TS guard).  Builds a fresh compound + CSR each call (the value gate; the 3b chain path caches
/// the compound in a resident RaserModel).  `base_q` = base A² generator, `base_pi` = base π (A).
pub fn raser_logsub_from_data(d: &HistoryData, base_q: &[f64], base_pi: &[f64], m: usize, nu: f64, alpha: f64) -> f64 {
    if !(nu > 0.0) || !(alpha > 0.0) {
        return f64::NEG_INFINITY;
    }
    let rates = crate::numerics::gamma::yang_gamma_rates(m, alpha);
    let sw = vec![1.0 / m as f64; m];
    let (cq, cpi) = crate::models::raser::build_raser_compound_q(base_q, base_pi, &rates, nu, &sw);
    let obs = ObsTable::compound(m, base_pi.len());
    log_sub_history_mix(&History::from_data(d), &cq, &cpi, MixtureCfg::trivial(), &obs)
}


/// Value-gate entry (codon-site-ω Inc-A step 2): the per-column ω-mixture substitution score = EXPLICIT-z
/// `Σ_col ColumnLogProb(col | Q^(z_col))` over a fixed GY94 ω-grid — the port target of the TS
/// `codonSiteOmegaPrior` subOverride (`Σ_col table[coordKey][z_col]`).  `grid_omegas` = the ω-grid;
/// `z_classes` = the per-column class in build_msa ORDER (defaults absent to 0, clamped in range).  Each
/// grid cell shares κ + codon_freqs (ω/κ don't change π); NaN on a bad GY94 build.
/// The codon-site-ω per-column ω-mixture log-sub over a resident History.  `z` resolves each column's grid
/// cell from EITHER a coord-key→cell MAP (the resident chain path — canonicalized with `leaf_names`) or a
/// per-column ARRAY in build_msa order (the value-gate path); absent ⇒ cell 0.  One `build_msa`; the two z
/// sources are byte-equivalent when they encode the same assignment (the coord-key lookup == the array).
pub(crate) fn site_omega_log_sub_h(
    h: &History, grid_omegas: &[f64], kappa: f64, codon_freqs: &[f64], normalize: bool,
    leaf_names: Option<&FxHashMap<Node, String>>, z_map: Option<&FxHashMap<String, usize>>, z_array: Option<&[usize]>,
    table: &ObsTable,
) -> f64 {
    if h.tree.is_empty() || grid_omegas.is_empty() {
        return 0.0;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    // Resolve the per-column grid cell (build_msa order).
    let z_classes: Vec<usize> = if let Some(zm) = z_map {
        let canon = canonicalize_tree(&h.tree, root, leaf_names);
        msa.iter().map(|col| *zm.get(&column_coords_key(col, &canon)).unwrap_or(&0)).collect()
    } else if let Some(za) = z_array {
        (0..msa.len()).map(|i| za.get(i).copied().unwrap_or(0)).collect()
    } else {
        vec![0usize; msa.len()]
    };
    // One Felsenstein-params set per grid cell (the ColumnLLCache columns; all cells share n_nodes + A).
    let mut grids = Vec::with_capacity(grid_omegas.len());
    let mut a = 0usize;
    for &om in grid_omegas {
        let (q, pi) = match crate::models::codon::build_gy94_rate_matrix(om, kappa, codon_freqs, normalize) {
            Ok(v) => v,
            Err(_) => return f64::NAN,
        };
        a = pi.len();
        let bt = build_felsenstein_params(h, root, &q, &pi, table);
        grids.push(bt);
    }
    let n_nodes = grids[0].0.n_nodes;
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, a);
    let mut total = 0.0f64;
    for (i, col) in msa.iter().enumerate() {
        let g = z_classes.get(i).copied().unwrap_or(0).min(grids.len() - 1);
        let (params, branch) = &grids[g];
        let (column_nodes, leaf_residues, sroot) = column_peel_inputs(h, col, root, &dir);
        total += column_log_prob_probspace(params, branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
    }
    total
}

pub fn site_omega_logsub_from_data(d: &HistoryData, grid_omegas: &[f64], kappa: f64, codon_freqs: &[f64], normalize: bool, z_classes: &[usize]) -> f64 {
    site_omega_log_sub_h(&History::from_data(d), grid_omegas, kappa, codon_freqs, normalize, None, None, Some(z_classes), &ObsTable::default())
}

/// Value-gate entry (codon-site-ω Inc-B): the ω-mixture log-sub reading a coord-key→cell z-MAP (the RESIDENT
/// chain path, canonicalized with `leaf_names`), for a bit-identity check that the map path == the z-array
/// path == TS subOverride.  Absent columns ⇒ cell 0.
pub fn site_omega_logsub_map_from_data(d: &HistoryData, grid_omegas: &[f64], kappa: f64, codon_freqs: &[f64], normalize: bool, z_map: &FxHashMap<String, usize>, leaf_names: Option<&FxHashMap<Node, String>>) -> f64 {
    site_omega_log_sub_h(&History::from_data(d), grid_omegas, kappa, codon_freqs, normalize, leaf_names, Some(z_map), None, &ObsTable::default())
}

/// branch-ω per-branch masked ω-model log-sub — port of `branch-omega.ts computeLogSubBranchwise` (via
/// `branchMaskedPrefels`).  Build one GY94 Felsenstein params set per ω-class, then a MERGED params whose
/// per-branch matrix comes from the branch's assigned class (fg ⇒ 1, else 0) and whose class-independent
/// fields (log_pi/block_size/postorder/children_of/obs) come from class 0 — EXACT because every GY94 `Q`
/// is a single-component dense 61-codon generator reversible w.r.t. the SAME π (ω changes only off-diagonal
/// RATES).  ROOT-INDEPENDENT (pulley principle branch-by-branch under the shared π).  Peel per column in
/// build_msa order.
pub(crate) fn branch_omega_log_sub_h(
    h: &History, grid_omegas: &[f64], kappa: f64, codon_freqs: &[f64], normalize: bool,
    fg_set: &FxHashSet<BranchKey>, table: &ObsTable,
) -> f64 {
    if h.tree.is_empty() || grid_omegas.is_empty() {
        return 0.0;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    // One Felsenstein-params set per ω-class (each its OWN length-keyed exp — no cross-class collision).
    let mut per_class = Vec::with_capacity(grid_omegas.len());
    let mut a = 0usize;
    for &om in grid_omegas {
        let (q, pi) = match crate::models::codon::build_gy94_rate_matrix(om, kappa, codon_freqs, normalize) {
            Ok(v) => v,
            Err(_) => return f64::NAN,
        };
        a = pi.len();
        per_class.push(build_felsenstein_params(h, root, &q, &pi, table).0);
    }
    // Route-A merge: class 0 for every branch, override each foreground child with its class's matrix.  The
    // merge is order-INDEPENDENT (each child set independently), so iterating `dir.parent` (a map) is fine.
    let mut merged = per_class[0].clone();
    for (&child, &parent) in &dir.parent {
        let cls = if fg_set.contains(&make_branch_key(parent, child)) { 1 } else { 0 };
        if cls != 0 && cls < per_class.len() {
            merged.log_branch_matrix_per_child[child as usize] = per_class[cls].log_branch_matrix_per_child[child as usize].clone();
        }
    }
    let branch = ProbspaceBranchMatrices::from_params(&merged);
    let mut scratch = FelsensteinProbspaceScratch::new(merged.n_nodes, a);
    let mut total = 0.0f64;
    for col in &msa {
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let present: FxHashSet<Node> = column_nodes.iter().copied().collect();
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    leaf_residues.push((n, seq[pos] as u8));
                }
            }
        }
        let sroot = subtree_root(&present, root, &dir);
        total += column_log_prob_probspace(&merged, &branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
    }
    total
}

/// branch-ω prior — port of `branchOmegaPrior` `logProb`: `Σ_c logGammaDensity(ω_c; shape, rate)` (c
/// ASCENDING).  MUST be computed as the FULL sum (not a single-class Δ): the runner's reported logHR is
/// `sumPrior(proposed) − currentPrior` = a difference of two full Σ_c sums, so a single-class `gd(ω'_c)−gd(ω_c)`
/// leaves the other classes' `gd` un-cancelled in FP (a ~2e-16 trace residual) — a full-sum difference cancels
/// it bit-exactly.
///
/// ⚠ **CORRECTED 2026-11-30:** this line used to read *"`log_gamma_pdf` is the GTR-validated
/// `block_gibbs` routine (== TS `logGammaDensity`)"* — ✔ measured FALSE, and the claim is what hid the
/// divergence. `logGammaDensity` carries an `x <= 0` guard that `log_gamma_pdf` does not; the reference
/// has two copies of the density and this site's counterpart (`branch-omega.ts:221`) takes the GUARDED
/// one. Now routed to [`crate::kernels::block_gibbs::log_gamma_density`], whose doc carries the census.
pub(crate) fn branch_omega_log_prior(rs: &BranchOmegaResident) -> f64 {
    let mut lp = 0.0f64;
    for &w in &rs.sampled.grid_omegas {
        lp += crate::kernels::block_gibbs::log_gamma_density(w, rs.prior.omega_shape, rs.prior.omega_rate);
    }
    lp
}

/// Value-gate entry (branch-ω): the per-branch masked ω-model log-sub for a hand ω vector + foreground
/// branch set (as `[lo,hi]` pairs), for a bit-identity check vs the TS `computeLogSubBranchwise`.  The M0
/// anchor (C=1) + the degenerate 2-class (ω_bg==ω_fg) both reduce to single-Q GY94 `computeLogSub`.
pub fn branch_omega_logsub_from_data(d: &HistoryData, grid_omegas: &[f64], kappa: f64, codon_freqs: &[f64], normalize: bool, fg_pairs: &[(Node, Node)]) -> f64 {
    let fg_set: FxHashSet<BranchKey> = fg_pairs.iter().map(|&(lo, hi)| make_branch_key(lo, hi)).collect();
    branch_omega_log_sub_h(&History::from_data(d), grid_omegas, kappa, codon_freqs, normalize, &fg_set, &ObsTable::default())
}

/// branch-site-ω: build the 4 per-site-class masked Felsenstein params — port of `BranchSiteColumnLLCache`'s
/// `SITE_CLASS_OF.map(build => branchMaskedPrefels(gridQ, …, build(fg)))`.  Build 3 GY94 generator params
/// `[Q(ω0), Q(1), Q(ω2)]`, then for each site-class k splice per-branch matrices: bg default `gridQ[bg_idx]`,
/// override foreground children with `gridQ[fg_idx]` (`site_class_gridq`).  Returns the 4 `(params, branch)`;
/// `None` on a bad GY94 build (matches the TS throw).  Shared by the override (assigned class) + the reassign
/// table (all 4 classes).
#[allow(clippy::type_complexity)]
pub(crate) fn branch_site_build_class_params(
    h: &History, root: Node, dir: &crate::tree::Directed, kappa: f64, codon_freqs: &[f64], normalize: bool,
    fg_set: &FxHashSet<BranchKey>, omega0: f64, omega2: f64, table: &ObsTable,
) -> Option<(Vec<(FelsensteinParams, ProbspaceBranchMatrices)>, usize)> {
    // The 3 distinct generators in [Q(ω0), Q(1), Q(ω2)] order.
    let mut gridq_params: Vec<FelsensteinParams> = Vec::with_capacity(3);
    let mut a = 0usize;
    for &om in &[omega0, 1.0, omega2] {
        let (q, pi) = crate::models::codon::build_gy94_rate_matrix(om, kappa, codon_freqs, normalize).ok()?;
        a = pi.len();
        gridq_params.push(build_felsenstein_params(h, root, &q, &pi, table).0);
    }
    // One masked params per site-class (0/1/2a/2b).
    let mut class_params: Vec<(FelsensteinParams, ProbspaceBranchMatrices)> = Vec::with_capacity(4);
    for k in 0..4usize {
        let bg_idx = site_class_gridq(k, false);
        let fg_idx = site_class_gridq(k, true);
        let mut merged = gridq_params[bg_idx].clone();
        if fg_idx != bg_idx {
            for (&child, &parent) in &dir.parent {
                if fg_set.contains(&make_branch_key(parent, child)) {
                    merged.log_branch_matrix_per_child[child as usize] = gridq_params[fg_idx].log_branch_matrix_per_child[child as usize].clone();
                }
            }
        }
        let branch = ProbspaceBranchMatrices::from_params(&merged);
        class_params.push((merged, branch));
    }
    Some((class_params, a))
}

/// branch-site-ω per-column masked ω-mixture log-sub — port of the `branchSiteOmegaPrior` subOverride
/// (`Σ_col f_c(z_c)`, the ASSIGNED site-class per column; the mixture is recovered by integrating z out via
/// reassignGibbs).  Resolves z from the coord-key map (resident chain) or a z-array (value gate); absent ⇒ 0.
#[allow(clippy::too_many_arguments)]
pub(crate) fn branch_site_omega_log_sub_h(
    h: &History, kappa: f64, codon_freqs: &[f64], normalize: bool, fg_set: &FxHashSet<BranchKey>,
    omega0: f64, omega2: f64, leaf_names: Option<&FxHashMap<Node, String>>,
    z_map: Option<&FxHashMap<String, usize>>, z_array: Option<&[usize]>, table: &ObsTable,
) -> f64 {
    if h.tree.is_empty() {
        return 0.0;
    }
    if !(omega0 > 0.0) || !(omega2 > 0.0) {
        return f64::NEG_INFINITY; // matches the TS subOverride ω>0 guard
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let z_classes: Vec<usize> = if let Some(zm) = z_map {
        let canon = canonicalize_tree(&h.tree, root, leaf_names);
        msa.iter().map(|col| *zm.get(&column_coords_key(col, &canon)).unwrap_or(&0)).collect()
    } else if let Some(za) = z_array {
        (0..msa.len()).map(|i| za.get(i).copied().unwrap_or(0)).collect()
    } else {
        vec![0usize; msa.len()]
    };
    let (class_params, a) = match branch_site_build_class_params(h, root, &dir, kappa, codon_freqs, normalize, fg_set, omega0, omega2, table) {
        Some(v) => v,
        None => return f64::NAN,
    };
    let n_nodes = class_params[0].0.n_nodes;
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, a);
    let mut total = 0.0f64;
    for (i, col) in msa.iter().enumerate() {
        let k = z_classes.get(i).copied().unwrap_or(0).min(3);
        let (params, branch) = &class_params[k];
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let present: FxHashSet<Node> = column_nodes.iter().copied().collect();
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

/// Value-gate entry (branch-site-ω): the assigned-class masked log-sub for a serialized codon HistoryData +
/// a hand per-column site-class array + fg pairs, vs the TS `branchSiteOmegaPrior` subOverride.  M0-style
/// reductions: all-class-0 == GY94(ω0); all-class-1 == GY94(1).
pub fn branch_site_omega_logsub_from_data(d: &HistoryData, kappa: f64, codon_freqs: &[f64], normalize: bool, fg_pairs: &[(Node, Node)], omega0: f64, omega2: f64, z_classes: &[usize]) -> f64 {
    let fg_set: FxHashSet<BranchKey> = fg_pairs.iter().map(|&(lo, hi)| make_branch_key(lo, hi)).collect();
    branch_site_omega_log_sub_h(&History::from_data(d), kappa, codon_freqs, normalize, &fg_set, omega0, omega2, None, None, Some(z_classes), &ObsTable::default())
}

/// branch-site-ω full-length-4 site-class occupancy counts — port of `siteClassBlockSizes` (build_msa order,
/// coord-key → class, absent ⇒ 0, out-of-range dropped).
pub(crate) fn branch_site_block_sizes(rs: &BranchSiteOmegaResident, h: &History) -> [usize; 4] {
    let mut n = [0usize; 4];
    if h.tree.is_empty() {
        return n;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, rs.cfg.leaf_names.as_ref());
    for col in &msa {
        let k = *rs.sampled.z_map.get(&column_coords_key(col, &canon)).unwrap_or(&0);
        if k < 4 {
            n[k] += 1;
        }
    }
    n
}

/// branch-site-ω prior — port of `branchSiteOmegaPrior` `logProb`: `logDirichletDensity(w;δ) + Σ_k n_k·ln w_k
/// + logGammaDensity(ω0) + logGammaDensity(ω2)`, with the ω0>0 and ω2≥1 (branch-site test) `−∞` rejects.
/// Order matches TS exactly (Dirichlet, then Σ, then ω0 Gamma, then ω2 Gamma).  `dln`==TS `Util.log`.
pub(crate) fn branch_site_omega_log_prior(rs: &BranchSiteOmegaResident, h: &History) -> f64 {
    if !(rs.sampled.omega0 > 0.0) || !rs.sampled.omega0.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(rs.sampled.omega2 >= 1.0) || !rs.sampled.omega2.is_finite() {
        return f64::NEG_INFINITY; // ω2 ≥ 1 (positive-selection semantics of the branch-site test)
    }
    let n = branch_site_block_sizes(rs, h);
    let alpha = vec![rs.prior.delta; 4];
    let mut lp = crate::kernels::block_gibbs::log_dirichlet_density(&rs.sampled.weights, &alpha);
    for k in 0..4 {
        if n[k] > 0 {
            lp += n[k] as f64 * rs.sampled.weights[k].dln();
        }
    }
    lp += crate::kernels::block_gibbs::log_gamma_density(rs.sampled.omega0, rs.prior.omega0_shape, rs.prior.omega0_rate);
    lp += crate::kernels::block_gibbs::log_gamma_density(rs.sampled.omega2, rs.prior.omega2_shape, rs.prior.omega2_rate);
    lp
}

/// branch-site-ω per-site reassignment sweep — port of `BranchSiteReassignGibbsOperator.propose`.  Mutates
/// `rs.z_map`.  TWO-PHASE rng (filter over ALL columns first — no rng at subsample≥1 — then one
/// `draw_categorical_log` per swept col over the 4-class `logW_k = ln w_k + f_c(k)`).  `f_c(k)` = the
/// assigned-class masked column log-prob for site-class k (from `branch_site_build_class_params`).
pub(crate) fn branch_site_reassign_sweep(h: &History, rs: &mut BranchSiteOmegaResident, rng: &mut MersenneTwister, obs_table: &ObsTable) {
    if h.tree.is_empty() {
        return;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, rs.cfg.leaf_names.as_ref());
    // PHASE 1 — subsample filter over ALL columns (build_msa order) FIRST (TS `ctx.msa.filter`).
    let swept: Vec<bool> = if rs.cfg.subsample >= 1.0 {
        vec![true; msa.len()]
    } else {
        (0..msa.len()).map(|_| rng.random() < rs.cfg.subsample).collect()
    };
    let (class_params, a) = match branch_site_build_class_params(h, root, &dir, rs.cfg.kappa, &rs.cfg.codon_freqs, rs.cfg.normalize, &rs.cfg.fg_set, rs.sampled.omega0, rs.sampled.omega2, obs_table) {
        Some(v) => v,
        None => return,
    };
    let n_nodes = class_params[0].0.n_nodes;
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, a);
    let log_w0: Vec<f64> = rs.sampled.weights.iter().map(|&w| w.dln()).collect();
    // PHASE 2 — one categorical draw per swept column.
    for (i, col) in msa.iter().enumerate() {
        if !swept[i] {
            continue;
        }
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let present: FxHashSet<Node> = column_nodes.iter().copied().collect();
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    leaf_residues.push((n, seq[pos] as u8));
                }
            }
        }
        let sroot = subtree_root(&present, root, &dir);
        let mut log_w = [0.0f64; 4];
        for (k, kp) in class_params.iter().enumerate() {
            let (params, branch) = kp;
            log_w[k] = log_w0[k] + column_log_prob_probspace(params, branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
        }
        let cell = draw_categorical_log(&log_w, rng);
        rs.sampled.z_map.insert(column_coords_key(col, &canon), cell);
    }
}

/// codon-site-ω full-length-G occupancy counts `n_g` — port of `codon-site-omega.ts omegaBlockSizes`.
/// Iterates the columns in build_msa order (== TS `ctx.msa`), resolving each column's grid cell via the
/// resident z-map (coord-key → cell, absent ⇒ 0).  INCLUDES zero-count cells (required for the Dirichlet
/// posterior + the `Σ n_g·ln w_g` prior).  Out-of-range cells (`cell >= G`) are dropped (the TS guard).
pub(crate) fn omega_block_sizes(rs: &SiteOmegaResident, h: &History) -> Vec<usize> {
    let g = rs.cfg.grid_omegas.len();
    let mut n = vec![0usize; g];
    if h.tree.is_empty() || g == 0 {
        return n;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, rs.cfg.leaf_names.as_ref());
    for col in &msa {
        let cell = *rs.sampled.z_map.get(&column_coords_key(col, &canon)).unwrap_or(&0);
        if cell < g {
            n[cell] += 1;
        }
    }
    n
}

/// codon-site-ω prior — port of the `codonSiteOmegaPrior` `logProb`: the Dirichlet(δ) density on the grid
/// weights + the multinomial allocation `Σ_g n_g·ln w_g` (skip `n_g==0`, matching TS).  Uses `dln` (the
/// det-math ln) so it is bit-identical to the TS runner's `Util.log` (det-math-bound).  `log_dirichlet_density`
/// is the GTR-validated `block_gibbs` routine (== TS `logDirichletDensity` bit-for-bit).
pub(crate) fn site_omega_log_prior(rs: &SiteOmegaResident, h: &History) -> f64 {
    let g = rs.cfg.grid_omegas.len();
    let n = omega_block_sizes(rs, h);
    let alpha = vec![rs.prior.delta; g];
    let mut lp = crate::kernels::block_gibbs::log_dirichlet_density(&rs.sampled.weights, &alpha);
    for gi in 0..g {
        if n[gi] > 0 {
            lp += n[gi] as f64 * rs.sampled.weights[gi].dln();
        }
    }
    lp
}

/// codon-site-ω per-column reassignment sweep — port of `SiteOmegaReassignGibbsOperator.propose`.  Mutates
/// `rs.z_map` in place (== TS `assign = readOmegaClass(extra)` then `.set` swept columns; unswept columns
/// keep their current cell).  Two-PHASE rng order (bit-critical): PHASE 1 the subsample filter draws over
/// ALL columns in build_msa order FIRST (NO rng at `subsample >= 1` — TS `||` short-circuits), PHASE 2 one
/// categorical `draw_categorical_log` per SWEPT column (`logW_g = ln w_g + f_c(g)`, the exact full conditional
/// `p(z_c=g) ∝ w_g·f_c(g)`).  `f_c(g)` = per-column per-cell Felsenstein log-prob over the GY94 ω-grid.
pub(crate) fn site_omega_reassign_sweep(h: &History, rs: &mut SiteOmegaResident, rng: &mut MersenneTwister, obs_table: &ObsTable) {
    if h.tree.is_empty() || rs.cfg.grid_omegas.is_empty() {
        return;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, rs.cfg.leaf_names.as_ref());
    // PHASE 1 — subsample filter over ALL columns (build_msa order) FIRST, exactly as TS `ctx.msa.filter`.
    let swept: Vec<bool> = if rs.cfg.subsample >= 1.0 {
        vec![true; msa.len()] // subsample≥1 ⇒ TS `||` short-circuits ⇒ NO filter rng, sweep = all columns
    } else {
        (0..msa.len()).map(|_| rng.random() < rs.cfg.subsample).collect() // 1 rng/col over ALL columns
    };
    // One Felsenstein-params set per grid cell (== site_omega_log_sub_h / the TS ColumnLLCache).  Threads the
    // RESIDENT obs-table (IUPAC/ambiguity CSR) so the per-cell leaf CLVs match the SubFactor::SiteOmega peel.
    let mut grids = Vec::with_capacity(rs.cfg.grid_omegas.len());
    let mut a = 0usize;
    for &om in &rs.cfg.grid_omegas {
        let (q, pi) = match crate::models::codon::build_gy94_rate_matrix(om, rs.cfg.kappa, &rs.cfg.codon_freqs, rs.cfg.normalize) {
            Ok(v) => v,
            Err(_) => return, // matches site_omega_log_sub_h's NaN guard path (unreachable at a valid grid)
        };
        a = pi.len();
        grids.push(build_felsenstein_params(h, root, &q, &pi, obs_table));
    }
    let n_nodes = grids[0].0.n_nodes;
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, a);
    let log_w0: Vec<f64> = rs.sampled.weights.iter().map(|&w| w.dln()).collect();
    let g_count = rs.cfg.grid_omegas.len();
    // PHASE 2 — one categorical draw per swept column (build_msa order).
    for (i, col) in msa.iter().enumerate() {
        if !swept[i] {
            continue;
        }
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let present: FxHashSet<Node> = column_nodes.iter().copied().collect();
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    leaf_residues.push((n, seq[pos] as u8));
                }
            }
        }
        let sroot = subtree_root(&present, root, &dir);
        let mut log_w = vec![0.0f64; g_count];
        for (g, gp) in grids.iter().enumerate() {
            let (params, branch) = gp;
            log_w[g] = log_w0[g] + column_log_prob_probspace(params, branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
        }
        let cell = draw_categorical_log(&log_w, rng);
        rs.sampled.z_map.insert(column_coords_key(col, &canon), cell);
    }
}

// ============================ RASER per-site ν (`--sample-raser-persite`) ============================
// Structural TWIN of codon-site-ω: the per-column ν-grid mixture + reassign/weight Gibbs, overriding the
// substitution factor.  ONLY difference vs SiteOmega: the per-cell generator is the m·A COMPOUND
// (rate-class × residue) `build_raser_compound_q(...)` (precomputed in the resident) instead of a GY94 Q,
// and the peel uses the m·A leaf-broadcast obs-table.  ν/α are FIXED ⇒ only the two Gibbs ops.

/// Per-column ν-mixture log-sub — the SiteNu analogue of `site_omega_log_sub_h`.  Reads the precomputed
/// COMPOUND `grid_q` (`(q [m·A² row-major], pi [m·A])` per ν-cell); the `table` MUST be the m·A
/// leaf-broadcast CSR so each leaf residue x lights `{k·A+x}` for all m rate classes (the compound peel).
pub(crate) fn site_nu_log_sub_h(
    h: &History, grid_q: &[(Vec<f64>, Vec<f64>)],
    leaf_names: Option<&FxHashMap<Node, String>>, z_map: Option<&FxHashMap<String, usize>>, z_array: Option<&[usize]>,
    table: &ObsTable,
) -> f64 {
    if h.tree.is_empty() || grid_q.is_empty() {
        return 0.0;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    // Resolve the per-column grid cell (build_msa order).
    let z_classes: Vec<usize> = if let Some(zm) = z_map {
        let canon = canonicalize_tree(&h.tree, root, leaf_names);
        msa.iter().map(|col| *zm.get(&column_coords_key(col, &canon)).unwrap_or(&0)).collect()
    } else if let Some(za) = z_array {
        (0..msa.len()).map(|i| za.get(i).copied().unwrap_or(0)).collect()
    } else {
        vec![0usize; msa.len()]
    };
    // One Felsenstein-params set per grid cell from the precomputed COMPOUND (q, pi); all cells share
    // n_nodes + the m·A compound size.
    let mut grids = Vec::with_capacity(grid_q.len());
    let mut a = 0usize;
    for (q, pi) in grid_q {
        a = pi.len(); // compound size m·A
        grids.push(build_felsenstein_params(h, root, q, pi, table));
    }
    let n_nodes = grids[0].0.n_nodes;
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, a);
    let mut total = 0.0f64;
    for (i, col) in msa.iter().enumerate() {
        let g = z_classes.get(i).copied().unwrap_or(0).min(grids.len() - 1);
        let (params, branch) = &grids[g];
        let (column_nodes, leaf_residues, sroot) = column_peel_inputs(h, col, root, &dir);
        total += column_log_prob_probspace(params, branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
    }
    total
}

/// Value-gate entry (RASER-per-site): build the G compound generators from the BASE `base_q`/`base_pi` +
/// `m`/`alpha`/`nu_grid`, peel over the m·A leaf-broadcast CSR with a z-ARRAY (build_msa order) — for a
/// bit-identity check vs the TS `raserPerSitePrior` `subOverride`.
pub fn site_nu_logsub_from_data(d: &HistoryData, base_q: &[f64], base_pi: &[f64], m: usize, alpha: f64, nu_grid: &[f64], z_classes: &[usize]) -> f64 {
    let rates = crate::numerics::gamma::yang_gamma_rates(m, alpha);
    let sw = vec![1.0 / m as f64; m];
    let grid_q: Vec<(Vec<f64>, Vec<f64>)> = nu_grid.iter().map(|&nu| crate::models::raser::build_raser_compound_q(base_q, base_pi, &rates, nu, &sw)).collect();
    let obs = ObsTable::compound(m, base_pi.len());
    site_nu_log_sub_h(&History::from_data(d), &grid_q, None, None, Some(z_classes), &obs)
}

/// RASER-per-site full-length-G occupancy counts `n_g` — port of `raser-persite.ts nuBlockSizes` (== the
/// `omega_block_sizes` shape: build_msa order, coord-key → cell absent⇒0, INCLUDES zero-count cells for the
/// Dirichlet posterior + the `Σ n_g·ln w_g` prior, drops `cell >= G`).
pub(crate) fn nu_block_sizes(rs: &SiteNuResident, h: &History) -> Vec<usize> {
    let g = rs.cfg.grid_q.len();
    let mut n = vec![0usize; g];
    if h.tree.is_empty() || g == 0 {
        return n;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, rs.cfg.leaf_names.as_ref());
    for col in &msa {
        let cell = *rs.sampled.z_map.get(&column_coords_key(col, &canon)).unwrap_or(&0);
        if cell < g {
            n[cell] += 1;
        }
    }
    n
}

/// RASER-per-site prior — port of `raserPerSitePrior` `logProb`: the Dirichlet(δ) density on the grid
/// weights + the multinomial allocation `Σ_g n_g·ln w_g` (skip `n_g==0`).  Identical to `site_omega_log_prior`.
/// Computed as the FULL sum (the #74 full-sumPrior rule) so a co-registered constant term cancels bit-exactly.
pub(crate) fn site_nu_log_prior(rs: &SiteNuResident, h: &History) -> f64 {
    let g = rs.cfg.grid_q.len();
    let n = nu_block_sizes(rs, h);
    let alpha = vec![rs.prior.delta; g];
    let mut lp = crate::kernels::block_gibbs::log_dirichlet_density(&rs.sampled.weights, &alpha);
    for gi in 0..g {
        if n[gi] > 0 {
            lp += n[gi] as f64 * rs.sampled.weights[gi].dln();
        }
    }
    lp
}

/// RASER-per-site per-column reassignment sweep — port of `SiteNuReassignGibbsOperator.propose` (== the
/// `site_omega_reassign_sweep` two-PHASE rng structure).  PHASE 1 subsample filter over ALL columns
/// (build_msa order) FIRST (NO rng at `subsample >= 1`), PHASE 2 one `draw_categorical_log` per swept column
/// (`logW_g = ln w_g + f_c(g)`); `f_c(g)` is the per-column per-cell Felsenstein log-prob over the COMPOUND
/// ν-grid (precomputed grid_q + the m·A leaf-broadcast obs_table — MUST match the SubFactor::SiteNu peel).
pub(crate) fn site_nu_reassign_sweep(h: &History, rs: &mut SiteNuResident, rng: &mut MersenneTwister, obs_table: &ObsTable) {
    if h.tree.is_empty() || rs.cfg.grid_q.is_empty() {
        return;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, rs.cfg.leaf_names.as_ref());
    // PHASE 1 — subsample filter over ALL columns (build_msa order) FIRST, exactly as TS `ctx.msa.filter`.
    let swept: Vec<bool> = if rs.cfg.subsample >= 1.0 {
        vec![true; msa.len()] // subsample≥1 ⇒ TS `||` short-circuits ⇒ NO filter rng, sweep = all columns
    } else {
        (0..msa.len()).map(|_| rng.random() < rs.cfg.subsample).collect() // 1 rng/col over ALL columns
    };
    // One Felsenstein-params set per grid cell from the precomputed COMPOUND pairs + the m·A obs_table.
    let mut grids = Vec::with_capacity(rs.cfg.grid_q.len());
    let mut a = 0usize;
    for (q, pi) in &rs.cfg.grid_q {
        a = pi.len();
        grids.push(build_felsenstein_params(h, root, q, pi, obs_table));
    }
    let n_nodes = grids[0].0.n_nodes;
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, a);
    let log_w0: Vec<f64> = rs.sampled.weights.iter().map(|&w| w.dln()).collect();
    let g_count = rs.cfg.grid_q.len();
    // PHASE 2 — one categorical draw per swept column (build_msa order).
    for (i, col) in msa.iter().enumerate() {
        if !swept[i] {
            continue;
        }
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let present: FxHashSet<Node> = column_nodes.iter().copied().collect();
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    leaf_residues.push((n, seq[pos] as u8));
                }
            }
        }
        let sroot = subtree_root(&present, root, &dir);
        let mut log_w = vec![0.0f64; g_count];
        for (g, gp) in grids.iter().enumerate() {
            let (params, branch) = gp;
            log_w[g] = log_w0[g] + column_log_prob_probspace(params, branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
        }
        let cell = draw_categorical_log(&log_w, rng);
        rs.sampled.z_map.insert(column_coords_key(col, &canon), cell);
    }
}

/// Categorical draw from LOG-weights — port of `codon-site-omega.ts drawCategoricalLog` (the
/// reassign-Gibbs full-conditional sampler; the #1 rng-desync risk for codon-site-ω).  Normalise via
/// `log_sum_exp`, then subtract each probability from ONE uniform draw, returning the first index whose
/// running remainder is `<= 0` (NON-STRICT — DISTINCT from `triad_traceback`'s subtract-from-`r` STRICT-`<`;
/// do NOT reuse that), last-index fallback.  EXACTLY ONE rng draw (even at G=1: `u=rng(); u-=exp(0)=1<0`
/// ⇒ returns 0, draw still consumed) so the per-column sweep stays in MT19937 lockstep with TS.
pub(crate) fn draw_categorical_log(log_w: &[f64], rng: &mut MersenneTwister) -> usize {
    let z = crate::numerics::math::log_sum_exp(log_w);
    let mut u = rng.random();
    for (i, &lw) in log_w.iter().enumerate() {
        u -= (lw - z).dexp();
        if u <= 0.0 {
            return i;
        }
    }
    log_w.len() - 1
}

/// Value-gate entry (MutSel Inc-a): the MutSel substitution-factor override score = the ordinary
/// per-column Felsenstein over the 61-codon MutSel generator (built from the length-20 AA `fitness` +
/// κ + `nuc_freqs`), for a bit-identity check vs the TS `mutSelPrior` `subOverride` (`computeLogSub`).
/// Same 61-codon alphabet as GY94 (no compound alphabet ⇒ the default per-state broadcast obs table).
pub fn mutsel_logsub_from_data(d: &HistoryData, fitness: &[f64], kappa: f64, nuc_freqs: &[f64], normalize: bool, codon_mode: bool) -> f64 {
    let built = if codon_mode {
        crate::models::codon::build_mutsel_rate_matrix_codon(fitness, kappa, nuc_freqs, normalize)
    } else {
        crate::models::codon::build_mutsel_rate_matrix(fitness, kappa, nuc_freqs, normalize)
    };
    match built {
        Ok((q, pi)) => log_sub_history_mix(&History::from_data(d), &q, &pi, MixtureCfg::trivial(), &ObsTable::default()),
        Err(_) => f64::NAN,
    }
}

/// MutSel-sites per-column profile-mixture log-sub — the mutation-selection sibling of
/// `site_omega_log_sub_h`: `Σ_col ColumnLogProb(col | Q(F^{(z_col)}))` over the K SAMPLED AA fitness profiles
/// (each `Q(F^{(k)}) = build_mutsel_rate_matrix(profiles[k], κ, φ, normalize)`, one 61-codon generator per
/// class).  z per column resolved via the coord-key z-map (canonicalized with `leaf_names`) or a z-array.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mutsel_sites_log_sub_h(
    h: &History, profiles: &[Vec<f64>], kappa: f64, nuc_freqs: &[f64], normalize: bool,
    leaf_names: Option<&FxHashMap<Node, String>>, z_map: Option<&FxHashMap<String, usize>>, z_array: Option<&[usize]>,
    table: &ObsTable,
) -> f64 {
    if h.tree.is_empty() || profiles.is_empty() {
        return 0.0;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let z_classes: Vec<usize> = if let Some(zm) = z_map {
        let canon = canonicalize_tree(&h.tree, root, leaf_names);
        msa.iter().map(|col| *zm.get(&column_coords_key(col, &canon)).unwrap_or(&0)).collect()
    } else if let Some(za) = z_array {
        (0..msa.len()).map(|i| za.get(i).copied().unwrap_or(0)).collect()
    } else {
        vec![0usize; msa.len()]
    };
    // One Felsenstein-params set per profile (the TS ColumnLLCache; all classes share n_nodes + A).
    let mut grids = Vec::with_capacity(profiles.len());
    let mut a = 0usize;
    for prof in profiles {
        let (q, pi) = match crate::models::codon::build_mutsel_rate_matrix(prof, kappa, nuc_freqs, normalize) {
            Ok(v) => v,
            Err(_) => return f64::NAN,
        };
        a = pi.len();
        grids.push(build_felsenstein_params(h, root, &q, &pi, table));
    }
    let n_nodes = grids[0].0.n_nodes;
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, a);
    let mut total = 0.0f64;
    for (i, col) in msa.iter().enumerate() {
        let g = z_classes.get(i).copied().unwrap_or(0).min(grids.len() - 1);
        let (params, branch) = &grids[g];
        let (column_nodes, leaf_residues, sroot) = column_peel_inputs(h, col, root, &dir);
        total += column_log_prob_probspace(params, branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
    }
    total
}

/// Value-gate entry (MutSel-sites): the profile-mixture log-sub reading a per-column z-array (the z-array path
/// == the resident z-map path == TS subOverride), for a bit-identity reduction check.  Absent columns ⇒ 0.
pub fn mutsel_sites_logsub_from_data(d: &HistoryData, profiles: &[Vec<f64>], kappa: f64, nuc_freqs: &[f64], normalize: bool, z_classes: &[usize]) -> f64 {
    mutsel_sites_log_sub_h(&History::from_data(d), profiles, kappa, nuc_freqs, normalize, None, None, Some(z_classes), &ObsTable::default())
}

/// FULL-length-K occupancy counts (INCLUDING zero-count classes — for the conjugate Dirichlet posterior + the
/// multinomial allocation prior).  Port of `mutselBlockSizes` (build_msa order, z-map + canon).
pub(crate) fn mutsel_sites_block_sizes(rs: &MutSelSitesResident, h: &History) -> Vec<usize> {
    let k = rs.k();
    let mut n = vec![0usize; k];
    if h.tree.is_empty() || k == 0 {
        return n;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, rs.cfg.leaf_names.as_ref());
    for col in &msa {
        let cell = *rs.sampled.z_map.get(&column_coords_key(col, &canon)).unwrap_or(&0);
        if cell < k {
            n[cell] += 1;
        }
    }
    n
}

/// MutSel-sites prior — port of `mutSelSitesPrior.logProb`: `logDirichlet(w;δ) + Σ_k n_k·ln w_k (skip 0) +
/// Σ_k Σ_{free a} logN(F_k[a];0,sd)` in EXACTLY that order (Dirichlet, then allocation over k, then fitness
/// over k then free-index order — the FP order is bit-critical).
pub(crate) fn mutsel_sites_log_prior(rs: &MutSelSitesResident, h: &History) -> f64 {
    let k = rs.k();
    let n = mutsel_sites_block_sizes(rs, h);
    let alpha = vec![rs.prior.delta; k];
    let mut lp = crate::kernels::block_gibbs::log_dirichlet_density(&rs.sampled.weights, &alpha);
    for ki in 0..k {
        if n[ki] > 0 {
            lp += n[ki] as f64 * rs.sampled.weights[ki].dln();
        }
    }
    for ki in 0..k {
        for &a in &rs.cfg.free_indices {
            lp += mutsel_log_normal_zero_mean(rs.sampled.profiles[ki][a], rs.prior.fitness_prior_sd);
        }
    }
    lp
}

/// MutSel-sites per-column reassignment sweep — port of `MutSelSitesReassignGibbsOperator.propose`.  Sweeps
/// EVERY column (NO subsample — unlike codon-site-ω), one `draw_categorical_log` per column in build_msa
/// order (`logW_k = ln w_k + f_c(k)`, the exact full conditional `p(z_c=k) ∝ w_k·f_c(k)`).  `f_c(k)` = the
/// per-column per-class Felsenstein log-prob over the K MutSel generators.  Mutates `rs.z_map` in place.
pub(crate) fn mutsel_sites_reassign_sweep(h: &History, rs: &mut MutSelSitesResident, rng: &mut MersenneTwister, obs_table: &ObsTable) {
    if h.tree.is_empty() || rs.sampled.profiles.is_empty() {
        return;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, rs.cfg.leaf_names.as_ref());
    let mut grids = Vec::with_capacity(rs.sampled.profiles.len());
    let mut a = 0usize;
    for prof in &rs.sampled.profiles {
        let (q, pi) = match crate::models::codon::build_mutsel_rate_matrix(prof, rs.cfg.kappa, &rs.cfg.nuc_freqs, rs.cfg.normalize) {
            Ok(v) => v,
            Err(_) => return,
        };
        a = pi.len();
        grids.push(build_felsenstein_params(h, root, &q, &pi, obs_table));
    }
    let n_nodes = grids[0].0.n_nodes;
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, a);
    let log_w0: Vec<f64> = rs.sampled.weights.iter().map(|&w| w.dln()).collect();
    let k_count = rs.sampled.profiles.len();
    for col in msa.iter() {
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let present: FxHashSet<Node> = column_nodes.iter().copied().collect();
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    leaf_residues.push((n, seq[pos] as u8));
                }
            }
        }
        let sroot = subtree_root(&present, root, &dir);
        let mut log_w = vec![0.0f64; k_count];
        for (ki, gp) in grids.iter().enumerate() {
            let (params, branch) = gp;
            log_w[ki] = log_w0[ki] + column_log_prob_probspace(params, branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
        }
        let cell = draw_categorical_log(&log_w, rng);
        rs.sampled.z_map.insert(column_coords_key(col, &canon), cell);
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/codon-site-omega.test.ts` (5 blocks).
//
// ✔ MEASURED before writing: `site_classes.rs` had NO `#[cfg(test)]` module at all, so the whole
// codon-site-ω / branch-site-ω surface — `site_omega_log_sub_h`, `omega_block_sizes`,
// `branch_omega_log_sub_h` — was reachable only through the wasm value-gate entries and a live chain.
//
// ⚠ The two TS blocks about SLOT OWNERSHIP and `sampleInitial` do not port as written: Rust has no slot
// registry, the equivalent being `SiteOmegaResident`'s fields, which the type system already makes
// non-optional. What ports is the behaviour they guard, and that is what is below.
// ============================================================================
#[cfg(test)]
mod site_omega_tests {
    use super::*;
    use crate::engine::{HistoryData, PairwiseData};

    /// Uniform 61-codon frequencies.
    fn freqs() -> Vec<f64> {
        vec![1.0f64 / 61.0; 61]
    }

    /// A 3-leaf codon history, 4 columns, residues are indices into `STANDARD_CODON_ORDER`.
    fn codon_history() -> HistoryData {
        let ung: Vec<[usize; 2]> = (0..4).map(|i| [i, i]).collect();
        HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 3]],
            branch_length: vec![(0, 3, 0.3), (1, 3, 0.55), (2, 3, 0.8)],
            seq_len: vec![(0, 4), (1, 4), (2, 4), (3, 4)],
            seqs: vec![
                (0, vec![0, 5, 17, 40]),
                (1, vec![0, 6, 17, 41]),
                (2, vec![1, 5, 19, 40]),
            ],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 3, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 3, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 3, pairs: ung },
            ],
        }
    }

    /// **TS block: "single-cell grid + all-class-0 ⇒ override == computeLogSub(GY94 Q)".**
    ///
    /// ★ The REDUCTION ANCHOR of the whole mixture: with one grid cell the per-column dispatch has
    /// nothing to dispatch on, so the mixture must collapse EXACTLY onto the ordinary single-matrix
    /// peel. Asserted BITWISE — it is the same arithmetic in the same order, not an approximation, and
    /// a tolerance here would hide a per-column cell-lookup that quietly picked a different generator.
    #[test]
    fn a_single_cell_grid_reduces_bitwise_to_the_plain_gy94_peel() {
        let d = codon_history();
        let (om, ka) = (0.37f64, 2.5f64);
        let mix = site_omega_logsub_from_data(&d, &[om], ka, &freqs(), true, &[0, 0, 0, 0]);
        let (q, pi) = crate::models::codon::build_gy94_rate_matrix(om, ka, &freqs(), true).unwrap();
        let plain = crate::engine::likelihood::log_sub_history(
            &History::from_data(&d),
            &q,
            &pi,
            &ObsTable::default(),
        );
        assert_eq!(
            mix.to_bits(),
            plain.to_bits(),
            "single-cell ω-mixture = {mix}, plain GY94 peel = {plain}"
        );
        // ⛔ NON-VACUITY: a function returning 0.0 (the empty-tree early return) satisfies the equality.
        assert!(mix.is_finite() && mix < -1.0, "the fixture scored {mix} — not a real likelihood");
    }

    /// **TS block: "a two-cell grid with a column assigned to cell 1 differs from all-cell-0".**
    ///
    /// ⚠ Without this, the test above is satisfied by an implementation that IGNORES `z` entirely and
    /// always peels cell 0 — which is precisely the failure the per-column dispatch exists to avoid.
    #[test]
    fn a_column_assigned_to_a_second_cell_changes_the_likelihood() {
        let d = codon_history();
        let grid = [0.2f64, 2.0];
        let all0 = site_omega_logsub_from_data(&d, &grid, 2.5, &freqs(), true, &[0, 0, 0, 0]);
        let one1 = site_omega_logsub_from_data(&d, &grid, 2.5, &freqs(), true, &[0, 1, 0, 0]);
        assert!(all0.is_finite() && one1.is_finite());
        assert_ne!(all0.to_bits(), one1.to_bits(), "z is not reaching the peel: both scored {all0}");
        // And an all-cell-1 assignment must differ from both — otherwise only one cell is ever read.
        let all1 = site_omega_logsub_from_data(&d, &grid, 2.5, &freqs(), true, &[1, 1, 1, 1]);
        assert_ne!(all1.to_bits(), all0.to_bits());
        assert_ne!(all1.to_bits(), one1.to_bits());
        // ⛔ And the degenerate grid must behave: two IDENTICAL cells cannot change anything.
        let flat0 = site_omega_logsub_from_data(&d, &[0.2, 0.2], 2.5, &freqs(), true, &[0, 0, 0, 0]);
        let flat1 = site_omega_logsub_from_data(&d, &[0.2, 0.2], 2.5, &freqs(), true, &[0, 1, 1, 0]);
        assert_eq!(flat0.to_bits(), flat1.to_bits(), "identical grid cells scored differently");
    }

    /// **TS block: "omegaBlockSizes is FULL length-G (including zero-count cells) and sums to #columns".**
    ///
    /// ⛔ The full length is LOAD-BEARING and is the whole reason this block exists: the counts feed
    /// `w | z ~ Dir(δ + n)`, so a vector that silently dropped its zero-count cells would hand the
    /// Dirichlet a SHORTER concentration vector and re-index every weight — a wrong posterior, not a
    /// crash.
    #[test]
    fn omega_block_sizes_is_full_length_g_and_sums_to_the_column_count() {
        let d = codon_history();
        let h = History::from_data(&d);
        let grid = vec![0.1f64, 0.4, 0.8, 2.0];
        let mut rs = crate::engine::submodels::config::SiteOmegaResident {
                                                           sampled: SiteOmegaSampled { z_map: FxHashMap::default(), weights: vec![0.25; 4] },
                                                           prior: SiteOmegaPrior { delta: 1.0 },
                                                           cfg: SiteOmegaCfg { grid_omegas: grid.clone(), kappa: 2.0, codon_freqs: freqs(), normalize: true, leaf_names: None, w_reassign: 1.0, w_weight: 1.0, subsample: 1.0 },
                                                       };

        // Empty z-map ⇒ every column falls to cell 0.
        let n = omega_block_sizes(&rs, &h);
        assert_eq!(n.len(), grid.len(), "block sizes must be FULL length-G, got {}", n.len());
        assert_eq!(n.iter().sum::<usize>(), 4, "counts must sum to the column count");
        assert_eq!(n, vec![4, 0, 0, 0]);

        // Move one column to the last cell: the interior zeros must SURVIVE.
        let root = canonical_root(&h.tree);
        let dir = directed_topology(&h.tree, root);
        let post = crate::tree::postorder_from_dir(&dir, root);
        let msa = build_msa(&h, root, &dir, &post);
        let canon = canonicalize_tree(&h.tree, root, None);
        let key = column_coords_key(&msa[1], &canon);
        rs.sampled.z_map.insert(key, 3);
        let n2 = omega_block_sizes(&rs, &h);
        assert_eq!(n2, vec![3, 0, 0, 1], "a zero-count interior cell was dropped: {n2:?}");
        assert_eq!(n2.iter().sum::<usize>(), 4);

        // ⛔ The out-of-range guard: a stale cell index must be DROPPED, not panic and not wrap.
        let key2 = column_coords_key(&msa[2], &canon);
        rs.sampled.z_map.insert(key2, 99);
        let n3 = omega_block_sizes(&rs, &h);
        assert_eq!(n3.iter().sum::<usize>(), 3, "an out-of-range cell was counted somewhere: {n3:?}");
        assert_eq!(n3.len(), grid.len());
    }
}

// ============================================================================
// ★★ W12 port of the LIKELIHOOD blocks of `ts/__tests__/raser.test.ts`.
//
// ✔ MEASURED 2026-12-01: `models/raser.rs`'s existing tests cover the compound GENERATOR (m=1
// byte-identity, reversibility, the leaf-broadcast CSR) but **nothing reaches the PEEL**. The three
// likelihood-level blocks — m=1 reduces to the base `computeLogSub`, ν=0 reduces to the ordinary +Γ
// mixture, and ν>0 genuinely differs — have no Rust counterpart.
//
// ⛔ The ν=0 block is the one with real content, and it is a THEOREM rather than a fixture: at ν=0 the
// switch generator `ν(F−I)⊗I` vanishes, so the compound m·A matrix is BLOCK-DIAGONAL with block `k`
// equal to `r_k·Q_base` — which is exactly what the +Γ across-site mixture peels. A compound builder
// that leaked ANY cross-class rate at ν=0, or that scaled the blocks wrongly, would still produce a
// reversible generator and a plausible likelihood.
// ============================================================================
#[cfg(test)]
mod raser_peel_tests {
    use super::*;
    use crate::engine::{HistoryData, PairwiseData};
    use crate::models::raser::build_raser_compound_q;

    fn jc() -> (Vec<f64>, Vec<f64>) {
        let mut q = vec![0.0f64; 16];
        for i in 0..4 {
            for j in 0..4 {
                q[i * 4 + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
            }
        }
        (q, vec![0.25; 4])
    }

    /// A 3-leaf history, 5 ungapped columns.
    fn fixture() -> HistoryData {
        let ung: Vec<[usize; 2]> = (0..5).map(|i| [i, i]).collect();
        HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 3]],
            branch_length: vec![(0, 3, 0.3), (1, 3, 0.55), (2, 3, 0.8)],
            seq_len: vec![(0, 5), (1, 5), (2, 5), (3, 5)],
            seqs: vec![
                (0, vec![0, 1, 2, 3, 0]),
                (1, vec![0, 1, 3, 3, 1]),
                (2, vec![1, 2, 2, 3, 0]),
            ],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 3, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 3, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 3, pairs: ung },
            ],
        }
    }

    /// The compound peel at an arbitrary ν — including ν = 0, which the public
    /// `raser_logsub_from_data` refuses by its `nu > 0` guard.
    fn compound_log_sub(d: &HistoryData, q: &[f64], pi: &[f64], m: usize, nu: f64, alpha: f64) -> f64 {
        let rates = crate::numerics::gamma::yang_gamma_rates(m, alpha);
        let sw = vec![1.0 / m as f64; m];
        let (cq, cpi) = build_raser_compound_q(q, pi, &rates, nu, &sw);
        let obs = ObsTable::compound(m, pi.len());
        crate::engine::likelihood::log_sub_history_mix(
            &History::from_data(d),
            &cq,
            &cpi,
            MixtureCfg::trivial(),
            &obs,
        )
    }

    /// **TS block: "m=1 REDUCTION: compound Q IS the base generator (ColumnLogProb == computeLogSub)".**
    ///
    /// ⚠ The generator-level half of this is already pinned in `models/raser.rs`
    /// (`m1_reproduces_base_byte_for_byte`); what is NEW here is that the reduction survives the PEEL —
    /// i.e. the m·A leaf-broadcast obs table degenerates correctly at m=1 too. A compound table that
    /// mis-indexed at m=1 would leave the matrix byte-identical and the likelihood wrong.
    #[test]
    fn at_m_equals_one_the_compound_peel_is_the_plain_substitution_likelihood() {
        let (q, pi) = jc();
        let d = fixture();
        let plain = crate::engine::engine_log_sub(&d, &q, &pi, &ObsTable::default());
        for &nu in &[0.0f64, 0.7, 3.0] {
            let compound = compound_log_sub(&d, &q, &pi, 1, nu, 0.5);
            assert_eq!(
                compound.to_bits(),
                plain.to_bits(),
                "m=1 at ν={nu}: compound peel {compound} != plain {plain}"
            );
        }
        // ⛔ NON-VACUITY: the fixture must score a real likelihood, not the empty-tree 0.0.
        assert!(plain.is_finite() && plain < -1.0, "the fixture scored {plain}");
    }

    /// **TS block: "ν=0 REDUCTION: block-diagonal ⇒ +Γ mixture (per-column logSumExp over rate
    /// classes)".**
    ///
    /// ★ The theorem: at ν=0 the compound generator is block-diagonal with block `k` = `r_k·Q_base`,
    /// so the m·A peel IS the ordinary discretised-Γ across-site mixture over the SAME rates.
    #[test]
    fn at_zero_switching_rate_the_compound_peel_is_the_ordinary_gamma_mixture() {
        let (q, pi) = jc();
        let d = fixture();
        for &(m, alpha) in &[(2usize, 0.5f64), (4, 0.5), (4, 1.3), (6, 2.0)] {
            let compound = compound_log_sub(&d, &q, &pi, m, 0.0, alpha);
            let gamma = crate::engine::likelihood::log_sub_history_mix(
                &History::from_data(&d),
                &q,
                &pi,
                MixtureCfg { p_inv: 0.0, gamma_alpha: alpha, gamma_k: m, t_sub: 1.0, t_indel: 1.0 },
                &ObsTable::default(),
            );
            assert!(compound.is_finite() && gamma.is_finite(), "m={m} α={alpha}: non-finite");
            assert!(
                (compound - gamma).abs() < 1e-9,
                "m={m} α={alpha}: ν=0 compound peel {compound} != +Γ mixture {gamma} (Δ {:e}) — the \
                 compound generator is not block-diagonal at ν=0, or its blocks are not r_k·Q_base",
                compound - gamma
            );
        }
        // ⛔ NON-VACUITY: the +Γ mixture must DIFFER from the single-class peel, or the equality above
        //    is being satisfied by a mixture that collapsed to one class.
        let plain = crate::engine::engine_log_sub(&d, &q, &pi, &ObsTable::default());
        let gamma4 = crate::engine::likelihood::log_sub_history_mix(
            &History::from_data(&d),
            &q,
            &pi,
            MixtureCfg { p_inv: 0.0, gamma_alpha: 0.5, gamma_k: 4, t_sub: 1.0, t_indel: 1.0 },
            &ObsTable::default(),
        );
        assert!((plain - gamma4).abs() > 1e-3, "the +Γ4 mixture equals the single-class peel");
    }

    /// **TS block: "ν>0 genuinely differs from ν=0 (the switch couples rate classes → heterotachy)".**
    ///
    /// ⛔ Without this the ν=0 reduction above is satisfied by a builder that IGNORES ν — which would
    /// make RASER a very slow way to compute +Γ.
    #[test]
    fn a_positive_switching_rate_genuinely_changes_the_likelihood() {
        let (q, pi) = jc();
        let d = fixture();
        let m = 4usize;
        let base = compound_log_sub(&d, &q, &pi, m, 0.0, 0.5);
        for &nu in &[0.1f64, 0.5, 2.0, 8.0] {
            let v = compound_log_sub(&d, &q, &pi, m, nu, 0.5);
            assert!(v.is_finite(), "ν={nu} scored {v}");
            assert!(
                (v - base).abs() > 1e-6,
                "ν={nu} scores the same as ν=0 ({v} vs {base}) — the switch rate is not reaching the \
                 generator, and RASER degenerates to +Γ"
            );
        }
        // ⛔ And the LIMIT has content: as ν → ∞ the classes mix so fast that every site sees the MEAN
        //    rate, so the likelihood must approach the single-class peel at rate 1.
        let plain = crate::engine::engine_log_sub(&d, &q, &pi, &ObsTable::default());
        let fast = compound_log_sub(&d, &q, &pi, m, 5000.0, 0.5);
        assert!(
            (fast - plain).abs() < 1e-3,
            "at ν=5000 the compound peel is {fast}, not approaching the single-class {plain} — the \
             fast-switching limit of a covarion model is the rate-averaged process"
        );
        // …and that limit must be APPROACHED, not already true at ν=0.
        assert!((base - plain).abs() > 1e-3, "ν=0 already equals the single-class peel");
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/mutsel-sites.test.ts` — MutSel-CAT (`\secref{mutselsites}`).
//
// ✔ MEASURED: `grep -rn 'fn mutsel' rust/src` returns five tests, ALL in `models/codon.rs` and all
// about the GLOBAL MutSel generator — none touches the per-site mixture.  `mutsel_sites_log_sub_h`,
// `mutsel_sites_block_sizes` and `mutsel_sites_log_prior` had no test callers at all.
// ============================================================================
#[cfg(test)]
mod mutsel_sites_tests {
    use super::*;
    use crate::engine::{HistoryData, PairwiseData};

    /// A 3-leaf codon history over 4 columns (codon indices into the 61 sense codons).
    fn fixture() -> HistoryData {
        let ung: Vec<[usize; 2]> = (0..4).map(|i| [i, i]).collect();
        HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 3]],
            branch_length: vec![(0, 3, 0.3), (1, 3, 0.5), (2, 3, 0.7)],
            seq_len: vec![(0, 4), (1, 4), (2, 4), (3, 4)],
            seqs: vec![(0, vec![0, 5, 11, 20]), (1, vec![0, 6, 11, 21]), (2, vec![1, 5, 12, 20])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 3, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 3, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 3, pairs: ung },
            ],
        }
    }

    /// A length-20 amino-acid scaled-fitness profile with the reference AA pinned at 0.
    fn profile(seed: f64) -> Vec<f64> {
        (0..20).map(|i| if i == 0 { 0.0 } else { ((i as f64) * seed).sin() }).collect()
    }

    const NUC: [f64; 4] = [0.3, 0.2, 0.25, 0.25];

    /// **K = 1 COLLAPSES to the global MutSel generator, BIT-IDENTICALLY.**
    ///
    /// ⛔ The reduction is the whole correctness argument for the mixture: with one class there is no
    /// per-column allocation left to make, so the per-site machinery must be a no-op on the likelihood.
    /// ⚠ Asserted on the BITS rather than to 9 dp — both paths peel the SAME 61-codon generator in the
    /// same column order, so any difference at all means they are not peeling the same thing, and a
    /// tolerance would absorb exactly the ULP-level divergence that signals it (the repo's own
    /// machine-precision-residual-is-a-canary rule).
    #[test]
    fn a_single_class_mutsel_mixture_is_bit_identical_to_the_global_generator() {
        let d = fixture();
        let h = History::from_data(&d);
        let p0 = profile(0.7);
        let (q, pi) = crate::models::codon::build_mutsel_rate_matrix(&p0, 2.0, &NUC, true)
            .expect("the global MutSel generator must build");
        let want = crate::engine::engine_log_sub(&d, &q, &pi, &ObsTable::default());
        assert!(want.is_finite(), "the ORACLE is not finite — the fixture is degenerate");

        let got = mutsel_sites_log_sub_h(&h, &[p0], 2.0, &NUC, true, None, None, None, &ObsTable::default());
        assert_eq!(got.to_bits(), want.to_bits(), "K=1 mixture {got} != global MutSel {want}");
    }

    /// **The per-column allocation BITES: two distinct profiles give different answers per assignment.**
    ///
    /// ⛔ The reduction above is satisfied perfectly by an implementation that IGNORES `z_map` and
    /// always peels class 0 — so this is the test that says the allocation is read at all. Two
    /// assignments differing in ONE column must differ, and both must differ from the all-class-0 one.
    #[test]
    fn the_per_column_class_assignment_changes_the_likelihood() {
        let d = fixture();
        let h = History::from_data(&d);
        let profs = vec![profile(0.7), profile(1.9)];
        let keys = crate::engine::coord_keys::column_coords_keys_from_data(&d, None);
        assert_eq!(keys.len(), 4, "the fixture must have 4 columns");

        let all0 = mutsel_sites_log_sub_h(&h, &profs, 2.0, &NUC, true, None, None, None, &ObsTable::default());
        let mut z: FxHashMap<String, usize> = FxHashMap::default();
        z.insert(keys[0].clone(), 1);
        let one_moved = mutsel_sites_log_sub_h(&h, &profs, 2.0, &NUC, true, None, Some(&z), None, &ObsTable::default());
        z.insert(keys[1].clone(), 1);
        let two_moved = mutsel_sites_log_sub_h(&h, &profs, 2.0, &NUC, true, None, Some(&z), None, &ObsTable::default());

        assert!(all0.is_finite() && one_moved.is_finite() && two_moved.is_finite());
        assert!((all0 - one_moved).abs() > 1e-6, "moving column 0 to class 1 changed nothing");
        assert!((one_moved - two_moved).abs() > 1e-6, "moving column 1 to class 1 changed nothing");

        // ⛔ NON-VACUITY on the FIXTURE: the two profiles must genuinely differ, or every assignment
        //    trivially agrees and the test above would pass against an allocation that is never read.
        let (q0, pi0) = crate::models::codon::build_mutsel_rate_matrix(&profs[0], 2.0, &NUC, true).unwrap();
        let (q1, _) = crate::models::codon::build_mutsel_rate_matrix(&profs[1], 2.0, &NUC, true).unwrap();
        let spread: f64 = q0.iter().zip(q1.iter()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(spread > 1e-3, "the two profiles give near-identical generators (max|ΔQ| = {spread})");
        assert_eq!(pi0.len(), 61, "the codon generator is not 61-state");
    }

    /// **`mutsel_sites_block_sizes` counts EVERY column into exactly one class.**
    ///
    /// ⛔ The counts are the Dirichlet-multinomial sufficient statistic the weight Gibbs draws from, so
    /// a column lost or double-counted is a wrong conditional — and an unassigned column must land in
    /// class 0 (the `absent ⇒ 0` convention), not be dropped.
    #[test]
    fn the_block_sizes_assign_every_column_to_exactly_one_class() {
        let d = fixture();
        let h = History::from_data(&d);
        let keys = crate::engine::coord_keys::column_coords_keys_from_data(&d, None);
        let mut rs = resident(vec![profile(0.7), profile(1.9)]);

        // Nothing assigned ⇒ everything in class 0.
        assert_eq!(mutsel_sites_block_sizes(&rs, &h), vec![4, 0]);
        rs.sampled.z_map.insert(keys[0].clone(), 1);
        rs.sampled.z_map.insert(keys[3].clone(), 1);
        let n = mutsel_sites_block_sizes(&rs, &h);
        assert_eq!(n, vec![2, 2], "block sizes {n:?}");
        assert_eq!(n.iter().sum::<usize>(), 4, "the counts do not cover all 4 columns");
    }

    /// **The prior is the Dirichlet on the weights PLUS a Gaussian on every free fitness.**
    ///
    /// ⚠ The Gaussian half is what keeps the fitness slide from running away — the profiles are only
    /// identified up to a shift (the reference AA is pinned at 0), so an unprioritised free coordinate
    /// has a flat direction. Pinned by requiring the prior to DROP when a profile is pushed far from
    /// zero, while the weights are held fixed.
    #[test]
    fn the_prior_penalises_large_fitnesses_and_reads_the_weight_dirichlet() {
        let d = fixture();
        let h = History::from_data(&d);
        let near = resident(vec![profile(0.7), profile(1.9)]);
        let lp_near = mutsel_sites_log_prior(&near, &h);
        assert!(lp_near.is_finite(), "the prior is not finite: {lp_near}");

        let mut far = resident(vec![profile(0.7), profile(1.9)]);
        for v in far.sampled.profiles[1].iter_mut().skip(1) {
            *v *= 20.0;
        }
        let lp_far = mutsel_sites_log_prior(&far, &h);
        assert!(lp_far < lp_near, "a 20x-inflated profile did not lower the prior: {lp_far} vs {lp_near}");

        // ⛔ The WEIGHT half: a lopsided weight vector must score differently from the uniform one under
        //    a symmetric Dirichlet, or the Dirichlet term is not being read.
        let mut skew = resident(vec![profile(0.7), profile(1.9)]);
        skew.sampled.weights = vec![0.9, 0.1];
        assert!(
            (mutsel_sites_log_prior(&skew, &h) - lp_near).abs() > 1e-6,
            "the weight Dirichlet term is inert"
        );
    }

    fn resident(profiles: Vec<Vec<f64>>) -> MutSelSitesResident {
        let k = profiles.len();
        MutSelSitesResident {
            sampled: MutSelSitesSampled { profiles: profiles, z_map: FxHashMap::default(), weights: vec![1.0 / k as f64; k] },
            adapt: MutSelSitesAdapt { sigma_fitness: 0.3 },
            prior: MutSelSitesPrior { delta: 1.0, fitness_prior_sd: 1.0 },
            cfg: MutSelSitesCfg { free_indices: (1..20).collect(), kappa: 2.0, nuc_freqs: NUC.to_vec(), normalize: true, leaf_names: None, w_reassign: 0.0, w_weight: 0.0, w_fitness: 0.0 },
        }
    }

    // ========================================================================
    // ★★ W12 port of `ts/__tests__/branch-omega.test.ts` — the two-ratio BRANCH model
    // (`\secref{branchmodel}`).
    // ========================================================================

    /// A 4-taxon codon history `((0,1)4,(2,3)5)6`, 4 columns.
    fn codon4() -> HistoryData {
        let ung: Vec<[usize; 2]> = (0..4).map(|i| [i, i]).collect();
        HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![(0, 4, 0.3), (1, 4, 0.4), (2, 5, 0.5), (3, 5, 0.25), (4, 6, 0.2), (5, 6, 0.35)],
            seq_len: vec![(0, 4), (1, 4), (2, 4), (3, 4), (4, 4), (5, 4), (6, 4)],
            seqs: vec![
                (0, vec![0, 5, 11, 20]), (1, vec![0, 6, 11, 21]),
                (2, vec![1, 5, 12, 20]), (3, vec![1, 6, 12, 21]),
            ],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 4, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 4, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 3, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 4, hi: 6, pairs: ung.clone() },
                PairwiseData { lo: 5, hi: 6, pairs: ung },
            ],
        }
    }

    const CODON_FREQS_UNIFORM: f64 = 1.0 / 61.0;

    /// **A DEGENERATE two-class model — both ω equal — must equal the single-class M0 exactly.**
    ///
    /// ⛔ This is the SPLICE-ROUTING guard, and it is the load-bearing one. The branch model builds one
    /// prefels per ω class and then takes each branch's log-matrix from its assigned class; if the
    /// routing were wrong — a branch reading the other class's matrix, or the merge taking a
    /// class-DEPENDENT field from class 0 — the answer would still be finite and plausible. With both
    /// ω equal the two classes are the same matrix, so ANY routing gives the same number only if the
    /// splice is otherwise sound.
    ///
    /// ⚠ The foreground set is deliberately NON-EMPTY here: an empty one would exercise the
    /// no-foreground short-circuit instead of the splice.
    #[test]
    fn a_degenerate_two_class_branch_model_equals_the_single_class_one() {
        let d = codon4();
        let h = History::from_data(&d);
        let freqs = vec![CODON_FREQS_UNIFORM; 61];
        let table = ObsTable::default();
        let fg: FxHashSet<BranchKey> = [make_branch_key(0, 4), make_branch_key(4, 6)].into_iter().collect();
        assert!(!fg.is_empty(), "the foreground must be non-empty or the splice is bypassed");

        for &om in &[0.3f64, 1.0, 2.5] {
            let one = branch_omega_log_sub_h(&h, &[om], 2.0, &freqs, true, &FxHashSet::default(), &table);
            let two = branch_omega_log_sub_h(&h, &[om, om], 2.0, &freqs, true, &fg, &table);
            assert!(one.is_finite(), "the single-class reference is not finite at ω={om}");
            assert!(
                (one - two).abs() <= 1e-9 * one.abs().max(1.0),
                "ω={om}: degenerate two-class {two} != single-class {one}"
            );
        }

        // ⛔ NON-VACUITY: a GENUINE two-class model must differ, or the degeneracy test is about an
        //    ignored argument.
        let genuine = branch_omega_log_sub_h(&h, &[0.3, 2.5], 2.0, &freqs, true, &fg, &table);
        let base = branch_omega_log_sub_h(&h, &[0.3], 2.0, &freqs, true, &FxHashSet::default(), &table);
        assert!(genuine.is_finite() && (genuine - base).abs() > 1e-6, "a genuine two-class model scored as M0");
    }

    /// **ROOT-INDEPENDENCE: the likelihood does not depend on which node the peel is rooted at.**
    ///
    /// ⛔ The only NEW correctness claim the branch model makes beyond M0. It follows from every class
    /// sharing the SAME π (the pulley principle applied branch by branch), and it is what licenses the
    /// Route-A splice to take `logPi` and the tree maps from class 0. ⚠ If a class ever carried its own
    /// π the claim would fail — so this is the assertion that would catch that change rather than
    /// letting it ship as "a more general model".
    ///
    /// ⚠ Exercised by RE-LABELLING the tree so `canonical_root` lands on a different node, since the
    /// peel chooses its own root and takes no root argument.
    #[test]
    fn the_branch_omega_likelihood_is_independent_of_the_peel_root() {
        let freqs = vec![CODON_FREQS_UNIFORM; 61];
        let table = ObsTable::default();
        let d = codon4();
        let h = History::from_data(&d);
        let fg: FxHashSet<BranchKey> = [make_branch_key(0, 4)].into_iter().collect();
        let a = branch_omega_log_sub_h(&h, &[0.3, 2.5], 2.0, &freqs, true, &fg, &table);

        // The SAME tree with internal ids permuted (4↔6), so `canonical_root` picks a different node.
        let d2 = HistoryData {
            edges: vec![[0, 6], [1, 6], [2, 5], [3, 5], [6, 4], [5, 4]],
            branch_length: vec![(0, 6, 0.3), (1, 6, 0.4), (2, 5, 0.5), (3, 5, 0.25), (6, 4, 0.2), (5, 4, 0.35)],
            seq_len: d.seq_len.clone(),
            seqs: d.seqs.clone(),
            pairwise: vec![
                PairwiseData { lo: 0, hi: 6, pairs: (0..4).map(|i| [i, i]).collect() },
                PairwiseData { lo: 1, hi: 6, pairs: (0..4).map(|i| [i, i]).collect() },
                PairwiseData { lo: 2, hi: 5, pairs: (0..4).map(|i| [i, i]).collect() },
                PairwiseData { lo: 3, hi: 5, pairs: (0..4).map(|i| [i, i]).collect() },
                PairwiseData { lo: 4, hi: 6, pairs: (0..4).map(|i| [i, i]).collect() },
                PairwiseData { lo: 4, hi: 5, pairs: (0..4).map(|i| [i, i]).collect() },
            ],
        };
        let h2 = History::from_data(&d2);
        let fg2: FxHashSet<BranchKey> = [make_branch_key(0, 6)].into_iter().collect();
        let b = branch_omega_log_sub_h(&h2, &[0.3, 2.5], 2.0, &freqs, true, &fg2, &table);
        assert!(a.is_finite() && b.is_finite(), "a={a} b={b}");
        assert!((a - b).abs() < 1e-10, "root-dependence: {a} vs {b}");

        // ⛔ NON-VACUITY: the peel must really be rooted DIFFERENTLY. ⚠ Comparing root IDs is not
        //    enough — `canonical_root` returns the max node id, which is 6 in both, but in the first
        //    tree node 6 is the degree-2 root and in the second it is a cherry. So the check is on the
        //    root's NEIGHBOURHOOD, which is what actually determines the peel order.
        let nbrs = |h: &History, n: Node| -> FxHashSet<Node> {
            h.tree.iter().filter_map(|&bk| {
                let (u, v) = parse_branch(bk);
                if u == n { Some(v) } else if v == n { Some(u) } else { None }
            }).collect()
        };
        let (r1, r2) = (canonical_root(&h.tree), canonical_root(&h2.tree));
        assert_ne!(nbrs(&h, r1), nbrs(&h2, r2), "the relabelling did not change the peel root's neighbourhood");
    }

    /// **The foreground SELECTOR: stem is one edge, clade is stem ∪ subtree, and the whole tree is
    /// refused.**
    ///
    /// ⛔ A whole-tree foreground has no stem edge, so there is no background left — the model would
    /// degenerate to M0 while claiming to be a two-ratio test. That is a refusal, not a corner case.
    #[test]
    fn the_foreground_selector_distinguishes_stem_from_clade_and_refuses_the_whole_tree() {
        let d = codon4();
        // Clade {0,1}: stem is the single edge (4,6); clade adds the two pendant edges.
        let stem = branch_omega_foreground_set(&d, &[0, 1], false).expect("stem selection failed");
        assert_eq!(stem.len(), 1, "stem should be ONE edge, got {stem:?}");
        let clade = branch_omega_foreground_set(&d, &[0, 1], true).expect("clade selection failed");
        assert_eq!(clade.len(), 3, "clade should be stem + 2 pendants, got {clade:?}");
        // The clade is a strict SUPERSET of the stem.
        let s: FxHashSet<(Node, Node)> = stem.iter().copied().collect();
        let c: FxHashSet<(Node, Node)> = clade.iter().copied().collect();
        assert!(s.is_subset(&c), "the clade does not contain the stem");

        // A SINGLETON foreground is legal — a terminal-branch test.
        let single = branch_omega_foreground_set(&d, &[0], false).expect("a singleton foreground was refused");
        assert_eq!(single.len(), 1, "a singleton stem should be one edge, got {single:?}");

        // ⛔ The whole tree has no stem ⇒ refused.
        assert!(branch_omega_foreground_set(&d, &[0, 1, 2, 3], false).is_err(), "a whole-tree stem was accepted");
        // And an empty set.
        assert!(branch_omega_foreground_set(&d, &[], false).is_err(), "an empty foreground was accepted");
    }
}

// ============================================================================
// ★★ W12 re-expression of `ts/__tests__/branch-site-omega-column-cache.test.ts`.
//
// ⛔ NOT A PORT, and that is the measurement.  The TS suite's whole content is a WARM per-column
// likelihood cache primed on one alignment and then read after a column-changing realign — issue
// #43's shape.  ✔ MEASURED: BOTH Rust consumers recompute from scratch on every call —
// `branch_site_omega_log_sub_h` rebuilds the MSA, re-derives the four class generators and peels
// every column, and `branch_site_reassign_sweep` does the same plus four peels per swept column.
// There is NO cache, so the suite's fixtures have no subject.
//
// ⇒ what is ported is the DEFECT CLASS's absence: the answer must track the ALIGNMENT, so a cache
// added later that is keyed without it fails here.  A structural source scan alone would be weaker
// (it would pass a cache spelled some way the scan does not recognise); this is behavioural.
// ============================================================================
#[cfg(test)]
mod branch_site_no_column_cache_tests {
    use super::*;

    const CODON_FREQS: [f64; 61] = [1.0 / 61.0; 61];

    fn codon_history(n_cols: usize, shift: usize) -> HistoryData {
        let ung: Vec<[usize; 2]> = (0..n_cols).map(|i| [i, i]).collect();
        HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![(0, 4, 0.3), (1, 4, 0.4), (2, 5, 0.5), (3, 5, 0.25), (4, 6, 0.2), (5, 6, 0.35)],
            seq_len: (0..7).map(|k| (k as Node, n_cols)).collect(),
            seqs: (0..4)
                .map(|k| (k as Node, (0..n_cols).map(|c| ((c * 3 + k as usize + shift) % 61) as u32).collect()))
                .collect(),
            pairwise: vec![
                PairwiseData { lo: 0, hi: 4, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 4, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 3, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 4, hi: 6, pairs: ung.clone() },
                PairwiseData { lo: 5, hi: 6, pairs: ung },
            ],
        }
    }

    fn score(d: &HistoryData, z: &[usize]) -> f64 {
        branch_site_omega_logsub_from_data(d, 2.0, &CODON_FREQS, true, &[(0, 4)], 0.3, 2.5, z)
    }

    /// **The branch-site likelihood TRACKS THE ALIGNMENT, so a column-blind memo would be caught.**
    ///
    /// ⛔ This is issue #43's signature in the one shape a differential gate cannot see: an
    /// alignment-blind cache returns a STALE but perfectly plausible number, both tiers exit 0, and
    /// only a test that CHANGES the columns while holding every other input fixed notices.  ⚠ The
    /// residues are changed (not just permuted), because a permutation of the SAME column multiset
    /// leaves the summed likelihood invariant and would be invisible here.
    #[test]
    fn the_likelihood_tracks_the_alignment_so_a_column_blind_memo_would_be_caught() {
        let z = vec![0usize, 1, 2, 3, 0, 1];
        let a = codon_history(6, 0);
        let b = codon_history(6, 1);
        let sa = score(&a, &z);
        let sb = score(&b, &z);
        assert!(sa.is_finite() && sb.is_finite(), "the fixture scores {sa} / {sb}");
        assert!(
            (sa - sb).abs() > 1e-6,
            "changing every column's residues left the likelihood at {sa} — the answer does not \
             track the alignment, which is exactly the stale-cache signature"
        );
        // Determinism: the SAME input must give the bitwise-same answer, or the comparison above
        // could be reporting noise rather than a dependency.
        assert_eq!(score(&a, &z).to_bits(), sa.to_bits(), "the score is not deterministic");
        // And the COLUMN COUNT must matter too — a memo keyed on the node set alone survives both
        // checks above if it is rebuilt per call but sized from a stale column list.
        let shorter = score(&codon_history(4, 0), &z[..4]);
        assert!((shorter - sa).abs() > 1e-6, "dropping two columns left the likelihood unmoved");
    }

    /// **And the per-column CLASS allocation is read on every call — the second half of the key.**
    ///
    /// ⚠ The alignment test above is satisfied by an implementation that caches on the class vector
    /// and recomputes on the alignment; this one closes the other direction.  ⛔ Together they say
    /// the answer is a function of BOTH, which is what makes any future cache's key checkable.
    #[test]
    fn the_class_allocation_is_read_on_every_call() {
        let d = codon_history(6, 0);
        let base = vec![0usize; 6];
        let s0 = score(&d, &base);
        let mut moved = base.clone();
        moved[2] = 2; // class 2a: background ω0, foreground ω2
        let s1 = score(&d, &moved);
        assert!(s0.is_finite() && s1.is_finite());
        assert!(
            (s0 - s1).abs() > 1e-6,
            "moving ONE column to class 2a left the likelihood at {s0} — the allocation is not read"
        );
        // ⛔ NON-VACUITY on the fixture: ω0 and ω2 must genuinely differ, or every class agrees.
        let differently = branch_site_omega_logsub_from_data(&d, 2.0, &CODON_FREQS, true, &[(0, 4)], 0.3, 0.3, &moved);
        assert!(
            (differently - s1).abs() > 1e-6,
            "collapsing ω2 onto ω0 changed nothing — the four classes are indistinguishable here"
        );
    }
}

/// ★★ **W5-14 — `_stat_raser_persite_db.test.ts`: do the per-site RASER Gibbs kernels sample the
/// closed-form class-pair posterior?**
///
/// Per-site RASER is the FUBAR pattern applied to the covarion switching rate ν: a per-column
/// latent `z_c` allocates each column to one cell of a FIXED ν-grid, with conjugate Dirichlet
/// weights.  On a TWO-column fixture the joint over `(z_0, z_1)` after integrating `w` out is
/// closed form with no Monte-Carlo anywhere — the strongest reference shape available.
///
/// ⛔ Both kernels must be live for the cell to mean anything: `reassignGibbs` alone leaves `w` at
/// its seed, and `weightGibbs` alone never moves `z`.  Their INTERACTION is what the `1[a=b]`
/// coupling term tests.
#[cfg(test)]
mod raser_persite_class_pair_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};
    use crate::stat_harness::{assert_recovers_class_pair, class_pair_reference};

    const G: usize = 3;
    const NU_GRID: [f64; G] = [0.0, 0.5, 3.0];
    const M: usize = 2;
    /// ⚠ α = 0.1 and LONG branches are not decoration — they are what makes the cell able to
    /// see anything.  ✔ MEASURED over a 4×4 (α, branch-scale) scan: at the natural α = 1 with the
    /// original branches the two columns' per-cell likelihood spreads are **1.30 and 1.08**, i.e.
    /// the posterior is nearly the prior, and the cell PASSED a perturbation that made the weight
    /// Gibbs ignore its occupancy counts entirely.  At α = 0.1 with 4× branches the spreads are
    /// **5.16 and 1.80** and the same perturbation fails it.  ν is a SWITCHING rate between rate
    /// classes, so it can only be identified when the classes differ (small α) and branches are
    /// long enough for a switch to happen.
    const ALPHA: f64 = 0.1;
    const DELTA: f64 = 1.0;

    /// A 3-taxon, 2-column DNA fixture.  ⚠ The two columns are deliberately DIFFERENT (one
    /// conserved, one fully divergent) so `f_0` and `f_1` differ: with identical columns the
    /// reference is symmetric and a sampler that confused the two would still pass.
    fn data() -> HistoryData {
        let m: Vec<[usize; 2]> = vec![[0, 0], [1, 1]];
        HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 4], [3, 4]],
            branch_length: vec![(0, 3, 1.6), (1, 3, 1.6), (2, 4, 3.6), (3, 4, 2.0)],
            seq_len: (0..5).map(|k| (k, 2)).collect(),
            seqs: vec![(0, vec![0, 0]), (1, vec![0, 1]), (2, vec![0, 2])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 3, pairs: m.clone() },
                PairwiseData { lo: 1, hi: 3, pairs: m.clone() },
                PairwiseData { lo: 2, hi: 4, pairs: m.clone() },
                PairwiseData { lo: 3, hi: 4, pairs: m },
            ],
        }
    }

    fn base() -> (Vec<f64>, Vec<f64>) {
        let pi = vec![0.3, 0.2, 0.25, 0.25];
        (crate::kernels::block_gibbs::build_gtr_q(&[1.0, 2.6, 0.8, 1.3, 0.9, 1.7], &pi, true), pi)
    }

    /// `L(a, b)` — the two-column log-likelihood with column 0 pinned to cell `a` and column 1 to
    /// `b`, in BUILD_MSA order (which is what `z_array` indexes).
    fn l(a: usize, b: usize) -> f64 {
        let (q, pi) = base();
        site_nu_logsub_from_data(&data(), &q, &pi, M, ALPHA, &NU_GRID, &[a, b])
    }

    /// The sorted-coord-key position of each build_msa column.
    ///
    /// ⚠ The trace channel flattens the `z_map` by SORTED COORD KEY (an `FxHashMap` has no order of
    /// its own), while the model indexes columns in build_msa order.  Those are two different
    /// orders and the permutation between them is a property of the fixture's key STRINGS, so it is
    /// computed here rather than assumed to be the identity.
    fn key_positions() -> [usize; 2] {
        let d = data();
        let h = History::from_data(&d);
        let root = canonical_root(&h.tree);
        let dir = directed_topology(&h.tree, root);
        let post = crate::tree::postorder_from_dir(&dir, root);
        let msa = build_msa(&h, root, &dir, &post);
        assert_eq!(msa.len(), 2, "the class-pair reference needs exactly two columns");
        let canon = canonicalize_tree(&h.tree, root, None);
        let keys: Vec<String> = msa.iter().map(|c| column_coords_key(c, &canon)).collect();
        let mut sorted = keys.clone();
        sorted.sort();
        assert_ne!(sorted[0], sorted[1], "the two columns must have distinct coord keys");
        [
            sorted.iter().position(|k| *k == keys[0]).unwrap(),
            sorted.iter().position(|k| *k == keys[1]).unwrap(),
        ]
    }


    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_raser_persite_gibbs_kernels_sample_the_class_pair_posterior() {
        // ⛔ THE FACTORISATION the closed form rests on, CHECKED: the two columns' contributions
        //    must be ADDITIVE in log space.  They are (the likelihood is a product over columns),
        //    but if a future per-column owner introduced a cross-column term the reference would be
        //    silently wrong rather than loudly so.
        let l00 = l(0, 0);
        for a in 0..G {
            for b in 0..G {
                let predicted = l(a, 0) + l(0, b) - l00;
                assert!(
                    (l(a, b) - predicted).abs() < 1e-9,
                    "the two columns are NOT additive in log space at ({a},{b}): {} vs {predicted} \
                     — the class-pair closed form does not apply",
                    l(a, b)
                );
            }
        }
        let f0: Vec<f64> = (0..G).map(|a| (l(a, 0) - l00).exp()).collect();
        let f1: Vec<f64> = (0..G).map(|b| (l(0, b) - l00).exp()).collect();
        // ⛔ The fixture must DISCRIMINATE: if either column's per-cell likelihoods were flat the
        //    posterior would be the prior and the cell would test nothing about the data term.
        let spread = |f: &[f64]| f.iter().cloned().fold(f64::MIN, f64::max) / f.iter().cloned().fold(f64::MAX, f64::min);
        // ⛔ Floors set from the MEASURED spreads (5.16 / 1.80), not from a round number: this is
        //    the assertion that would have caught the original near-flat fixture.
        assert!(spread(&f0) > 4.0 && spread(&f1) > 1.6,
                "the ν-grid does not separate on this fixture (spreads {:.4}, {:.4}) — a near-flat \
                 reference is the prior, and the cell cannot see a wrong weight conditional",
                spread(&f0), spread(&f1));
        let reference = class_pair_reference(G, DELTA, &f0, &f1);

        let (bq, bpi) = base();
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.05; c.mu = 0.06; c.r = 0.4;
        c.seed = 20261207; c.n = 60_000; c.scale_bound = 0.3;
        c.max_internal_seq_len_ratio = 2.0;
        c.band_width = f64::INFINITY; c.max_seq_length = f64::INFINITY; c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY; c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0; c.temperature_sub = 1.0; c.temperature_indel = 1.0;
        c.subtree_expansion_prob = 0.5; c.reattach_attach_beta = 0.1;
        c.record_trace = true; c.thinning = 6;
        c.site_nu = Some(crate::engine::SiteNuWire {
            base_q: bq.clone(), base_pi: bpi.clone(),
            m: M, alpha: ALPHA,
            nu_grid: NU_GRID.to_vec(),
            z_map: Vec::new(),
            weights: vec![1.0 / G as f64; G],
            delta: DELTA,
            leaf_names: Vec::new(),
            w_reassign: 1.0,
            w_weight: 1.0,
            subsample: 1.0,
        });
        let out = run_mcmc_native(&data(), &bq, &bpi, c);

        let pos = key_positions();
        let draws: Vec<(usize, usize)> = out
            .sampled_site_classes
            .iter()
            .filter(|r| r.len() == 2)
            .map(|r| (r[pos[0]] as usize, r[pos[1]] as usize))
            .collect();
        assert!(
            draws.len() * 10 >= out.sampled_site_classes.len() * 9,
            "only {} of {} traced rows carried both columns — the z-map is not being filled",
            draws.len(), out.sampled_site_classes.len()
        );
        assert_recovers_class_pair("RASER per-site", &draws, &reference, G, 0.02, 0.97);
    }
}

/// ★★ **W5-15 — `_stat_codon_site_omega_db.test.ts`: the FUBAR ω-grid sibling of the cell above.**
///
/// Same closed form, different model: a per-column ω-class over a FIXED grid of GY94 generators
/// (Murrell et al. 2013 FUBAR), with the same conjugate Dirichlet weights.  Porting both is what
/// makes the shared `class_pair_reference` a reference rather than a one-off — it is the same
/// algebra applied to two unrelated substitution models, and a bug in it would have to be wrong
/// twice in the same direction to go unnoticed.
///
/// ⚠ **COST: ~155 s**, because every reassign step peels a 61-state codon column once per grid
/// cell.  It is in the **stat tier** (`#[ignore = "stat-tier: …"]`, `npm run test:rust-stat`).
///
/// ⛔ An earlier version of this note said the cell was "deliberately NOT `#[ignore]`d — an ignored
/// gate is one that never runs".  The objection was right and the conclusion was wrong: the answer
/// to a slow gate is not to choose between running it always and never, it is to TIER it so both
/// lanes run — which is what the jest estate had done all along and the cargo estate had not.
/// Shortening it is still refused: at TV 0.0089 against a 0.02 bound the Monte-Carlo headroom is
/// the binding constraint, so cutting the chain and raising the bound would be a tolerance chosen
/// to fit.
#[cfg(test)]
mod codon_site_omega_class_pair_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};
    use crate::stat_harness::{assert_recovers_class_pair, class_pair_reference};

    const G: usize = 3;
    const OMEGA_GRID: [f64; G] = [0.2, 1.0, 3.0];
    const KAPPA: f64 = 2.0;
    const DELTA: f64 = 1.0;

    /// 3 taxa × 2 CODON columns.  Codon indices are positions in `STANDARD_CODON_ORDER`; the two
    /// columns differ (one conserved, one with a non-synonymous spread) so `f_0 ≠ f_1`.
    fn data() -> HistoryData {
        let m: Vec<[usize; 2]> = vec![[0, 0], [1, 1]];
        HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 4], [3, 4]],
            branch_length: vec![(0, 3, 0.35), (1, 3, 0.35), (2, 4, 0.8), (3, 4, 0.45)],
            seq_len: (0..5).map(|k| (k, 2)).collect(),
            seqs: vec![(0, vec![0, 5]), (1, vec![0, 17]), (2, vec![0, 40])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 3, pairs: m.clone() },
                PairwiseData { lo: 1, hi: 3, pairs: m.clone() },
                PairwiseData { lo: 2, hi: 4, pairs: m.clone() },
                PairwiseData { lo: 3, hi: 4, pairs: m },
            ],
        }
    }

    /// Uniform 61-codon equilibrium — the model content under test is the ω-grid, not the
    /// frequencies, and a uniform π keeps the reference's `f` values readable.
    fn codon_freqs() -> Vec<f64> {
        vec![1.0 / 61.0; 61]
    }

    fn l(a: usize, b: usize) -> f64 {
        site_omega_logsub_from_data(&data(), &OMEGA_GRID, KAPPA, &codon_freqs(), true, &[a, b])
    }

    fn key_positions() -> [usize; 2] {
        let d = data();
        let h = History::from_data(&d);
        let root = canonical_root(&h.tree);
        let dir = directed_topology(&h.tree, root);
        let post = crate::tree::postorder_from_dir(&dir, root);
        let msa = build_msa(&h, root, &dir, &post);
        assert_eq!(msa.len(), 2, "the class-pair reference needs exactly two columns");
        let canon = canonicalize_tree(&h.tree, root, None);
        let keys: Vec<String> = msa.iter().map(|c| column_coords_key(c, &canon)).collect();
        let mut sorted = keys.clone();
        sorted.sort();
        assert_ne!(sorted[0], sorted[1], "the two columns must have distinct coord keys");
        [
            sorted.iter().position(|k| *k == keys[0]).unwrap(),
            sorted.iter().position(|k| *k == keys[1]).unwrap(),
        ]
    }

    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_codon_site_omega_gibbs_kernels_sample_the_class_pair_posterior() {
        let l00 = l(0, 0);
        for a in 0..G {
            for b in 0..G {
                let predicted = l(a, 0) + l(0, b) - l00;
                assert!(
                    (l(a, b) - predicted).abs() < 1e-9,
                    "the two codon columns are NOT additive in log space at ({a},{b})"
                );
            }
        }
        let f0: Vec<f64> = (0..G).map(|a| (l(a, 0) - l00).exp()).collect();
        let f1: Vec<f64> = (0..G).map(|b| (l(0, b) - l00).exp()).collect();
        let spread = |f: &[f64]| f.iter().cloned().fold(f64::MIN, f64::max) / f.iter().cloned().fold(f64::MAX, f64::min);
        // ⛔ Floors from the MEASURED spreads (1.86 / 2.58).  Its RASER sibling PASSED a real
        //    perturbation on a near-flat fixture, which is why both cells now assert this.
        assert!(spread(&f0) > 1.6 && spread(&f1) > 2.0,
                "the ω-grid does not separate on this fixture (spreads {:.4}, {:.4}) — a near-flat \
                 reference is the prior, and the cell cannot see a wrong weight conditional",
                spread(&f0), spread(&f1));
        let reference = class_pair_reference(G, DELTA, &f0, &f1);

        // The engine's base generator is irrelevant under a substitution OWNER, but a well-formed
        // one must still be supplied; the owner's own GY94 grid is what scores every column.
        let (bq, bpi) = {
            let pi = codon_freqs();
            let q = crate::models::codon::build_gy94_rate_matrix(1.0, KAPPA, &pi, true)
                .expect("the base GY94 generator must build")
                .0;
            (q, pi)
        };
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.05; c.mu = 0.06; c.r = 0.4;
        c.seed = 20261208; c.n = 60_000; c.scale_bound = 0.3;
        c.max_internal_seq_len_ratio = 2.0;
        c.band_width = f64::INFINITY; c.max_seq_length = f64::INFINITY; c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY; c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0; c.temperature_sub = 1.0; c.temperature_indel = 1.0;
        c.subtree_expansion_prob = 0.5; c.reattach_attach_beta = 0.1;
        c.record_trace = true; c.thinning = 6;
        c.site_omega = Some(crate::engine::SiteOmegaWire {
            grid_omegas: OMEGA_GRID.to_vec(),
            kappa: KAPPA,
            codon_freqs: codon_freqs(),
            normalize: true,
            z_map: Vec::new(),
            weights: vec![1.0 / G as f64; G],
            delta: DELTA,
            leaf_names: Vec::new(),
            w_reassign: 1.0,
            w_weight: 1.0,
            subsample: 1.0,
        });
        let out = run_mcmc_native(&data(), &bq, &bpi, c);

        let pos = key_positions();
        let draws: Vec<(usize, usize)> = out
            .sampled_site_classes
            .iter()
            .filter(|r| r.len() == 2)
            .map(|r| (r[pos[0]] as usize, r[pos[1]] as usize))
            .collect();
        assert!(
            draws.len() * 10 >= out.sampled_site_classes.len() * 9,
            "only {} of {} traced rows carried both columns — the z-map is not being filled",
            draws.len(), out.sampled_site_classes.len()
        );
        assert_recovers_class_pair("codon site-ω", &draws, &reference, G, 0.02, 0.97);
    }
}

/// ★★ **W5-16 — `_stat_db_mutsel` and `_stat_db_mutsel_codon`: does the MutSel fitness slide sample
/// its own posterior?**
///
/// ★ **ROUTE (b), as both registers recommend and for the reason they give.**  The TypeScript
/// suites build a 9×9 grid, BILINEARLY INTERPOLATE it, and then make that interpolant the MCMC
/// target — which makes the comparison exact at any mesh, but tests the interpolant rather than the
/// shipped target.  Here the reference is a QUADRATURE of the EXACT posterior and the chain is the
/// PRODUCTION arm, which is strictly stronger and needs no propose-only seam.
///
/// ⛔ That is sound only because every other term in the engine's target is CONSTANT in the sampled
/// coordinate: the indel factor, the branch-length prior and the 18 pinned fitnesses do not depend
/// on `F_K`/`F_N`, so they cancel out of the fitness marginal exactly.  The suites' own headers make
/// the same argument; it is restated here because it is the premise the whole route rests on.
#[cfg(test)]
mod mutsel_fitness_recovery_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};
    use crate::stat_harness::{assert_recovers, assert_reference_is_usable, assert_sample_is_live,
                              grid_reference_2d, sample_correlation};

    const KAPPA: f64 = 2.0;
    const PRIOR_SD: f64 = 2.0;
    const LO: f64 = -4.0;
    const HI: f64 = 4.0;
    /// ⚠ 41 × 41 = 1681 cells, each a fresh 61-state MutSel eigendecomposition.  Chosen for the
    /// fixture: the mesh has to resolve the posterior, not impress.
    const MESH: usize = 41;

    /// Lys and Asn — the two coordinates the TypeScript suite frees, by their index in `AA_ORDER`
    /// ("ACDEFGHIKLMNPQRSTVWY").
    const F_K: usize = 8;
    const F_N: usize = 11;
    /// AAA and AAG in `STANDARD_CODON_ORDER` — SYNONYMOUS (both Lys), which is the whole point of
    /// the codon-level cell: at the amino-acid level those two codons share one fitness, so a
    /// difference between them is reachable only in codon mode.
    const C_AAA: usize = 39;
    const C_AAG: usize = 40;

    /// 4 taxa × 8 codon columns spanning EIGHT amino acids, of which Lys and Asn are one column
    /// each.
    ///
    /// ⛔ The balance is load-bearing and was a MEASURED correction.  My first fixture was six
    /// columns of mostly Lys/Asn codons; the resulting posterior mean for `F_K` was **3.60** against
    /// a mesh that stops at 4.0, so the reference was TRUNCATED and the chain — which has no mesh —
    /// sat outside it.  ★ The fix is a fixture whose fitnesses are mildly informed, NOT a wider
    /// mesh: pushing the window out far enough to contain a runaway posterior spends resolution
    /// exactly where the density is.
    fn data() -> HistoryData {
        let m: Vec<[usize; 2]> = (0..8).map(|i| [i, i]).collect();
        // columns:  Phe  Ser  Leu  Ile  Lys  Asn  Val  Ala
        let rows: [[u32; 8]; 4] = [
            [0, 4, 13, 29, 39, 37, 45, 49],
            [1, 4, 13, 30, 40, 38, 45, 50],
            [0, 5, 14, 29, 39, 37, 46, 49],
            [0, 4, 13, 29, 40, 37, 45, 49],
        ];
        HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![(0, 4, 0.30), (1, 4, 0.42), (2, 5, 0.26), (3, 5, 0.51), (4, 6, 0.22), (5, 6, 0.35)],
            seq_len: (0..7).map(|k| (k, 8)).collect(),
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

    fn nuc_freqs() -> Vec<f64> {
        vec![0.28, 0.24, 0.22, 0.26]
    }

    fn log_normal_prior(x: f64) -> f64 {
        -0.5 * (2.0 * std::f64::consts::PI * PRIOR_SD * PRIOR_SD).ln() - x * x / (2.0 * PRIOR_SD * PRIOR_SD)
    }

    fn fitness_with(codon_mode: bool, ia: usize, va: f64, ib: usize, vb: f64) -> Vec<f64> {
        let mut f = vec![0.0f64; if codon_mode { 61 } else { 20 }];
        f[ia] = va;
        f[ib] = vb;
        f
    }

    fn log_post(codon_mode: bool, ia: usize, ib: usize, a: f64, b: f64) -> f64 {
        let f = fitness_with(codon_mode, ia, va_or(a), ib, va_or(b));
        mutsel_logsub_from_data(&data(), &f, KAPPA, &nuc_freqs(), true, codon_mode)
            + log_normal_prior(a)
            + log_normal_prior(b)
    }

    /// Identity — present so `log_post` reads the same for both coordinates and a future transform
    /// has exactly one place to go.
    fn va_or(x: f64) -> f64 {
        x
    }

    fn base_cfg(seed: u32, n: usize, thinning: usize) -> NativeRunConfig {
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
        c.beta_power = 1.0;
        c.temperature_sub = 1.0;
        c.temperature_indel = 1.0;
        c.subtree_expansion_prob = 0.5;
        c.reattach_attach_beta = 0.1;
        c.record_trace = true;
        c.thinning = thinning;
        c
    }

    fn wire(codon_mode: bool, ia: usize, ib: usize) -> crate::engine::MutSelModelWire {
        crate::engine::MutSelModelWire {
            fitness: vec![0.0f64; if codon_mode { 61 } else { 20 }],
            free_indices: vec![ia, ib],
            kappa: KAPPA,
            nuc_freqs: nuc_freqs(),
            codon_mode,
            sample_kappa: false,
            normalize: true,
            sigma_fitness: 0.8,
            sigma_kappa: 0.3,
            w_fitness: 1.0,
            w_kappa: 0.0,
            fitness_prior_sd: PRIOR_SD,
            kappa_shape: 2.0,
            kappa_rate: 2.0,
        }
    }

    fn run_cell(label: &str, codon_mode: bool, ia: usize, ib: usize, seed: u32) {
        let (rx, ry, corr) =
            grid_reference_2d(LO, HI, MESH, LO, HI, MESH, |a, b| log_post(codon_mode, ia, ib, a, b));
        assert_reference_is_usable(&format!("{label} A"), &rx, 0.01);
        assert_reference_is_usable(&format!("{label} B"), &ry, 0.01);
        // ⛔ NON-DEGENERACY: a flat posterior here is just the prior (mean 0, sd 2), and a chain
        //    that ignored the data entirely would match it.  The data must move at least one
        //    coordinate off the prior.
        let moved = (rx.mean.abs() > 0.15 || ry.mean.abs() > 0.15) && (rx.sd < 1.9 || ry.sd < 1.9);
        assert!(
            moved,
            "{label}: the fixture does not inform the fitnesses (means {:.3}/{:.3}, sds {:.3}/{:.3} \
             against a prior of 0 / {PRIOR_SD}) — this cell would pass on a chain that read no data",
            rx.mean, ry.mean, rx.sd, ry.sd
        );

        let pi = nuc_freqs();
        let (bq, bpi) = {
            let built = crate::models::codon::build_mutsel_rate_matrix(&vec![0.0f64; 20], KAPPA, &pi, true)
                .expect("the base MutSel generator must build");
            (built.0, built.1)
        };
        let mut c = base_cfg(seed, 200_000, 20);
        c.mutsel = Some(wire(codon_mode, ia, ib));
        let out = run_mcmc_native(&data(), &bq, &bpi, c);

        let pick = |name: &str| -> Vec<f64> {
            let i = out
                .scalar_param_names
                .iter()
                .position(|n| n == name)
                .unwrap_or_else(|| panic!("no {name} in the scalar-param schema"));
            out.sampled_scalar_params.iter().map(|row| row[i]).collect()
        };
        let va = pick(&format!("mutsel.f{ia}"));
        let vb = pick(&format!("mutsel.f{ib}"));
        let accepted = out.trace.iter().filter(|r| r.accepted).count();
        assert_sample_is_live(&format!("{label} A"), &va, accepted, 5_000);
        // ⛔⛔ **DERIVED, AND THE MEASUREMENT CHANGED THE ANSWER (2026-12-06 audit, H-1).**
        //   The first port used `(0.15, 0.25)` — looser than the reference's `mean 0.15·sd+0.05,
        //   spread 0.2·sd+0.05` once the additive slack is accounted for — with no derivation.
        //   ✔ MEASURED on the AA fixture: the correct chain sits at **0.0128 / 0.0115·sd** on the
        //   two means and **0.0045 / 0.0100·sd** on the spreads.
        //   ⛔⛔ The decisive number is the PERTURBATION: biasing the additive fitness proposal by
        //   `0.05σ` — which breaks the symmetry that makes this slide's `logHR = 0` correct, so
        //   the chain no longer targets its own posterior — moves the means only to **0.102 /
        //   0.0954·sd**, i.e. BELOW the old 0.15 bound.  **The cell could not fail against it.**
        //   ⇒ `(0.08, 0.12)`: ~6× above a measured baseline and below a measured break.
        //   ⚠ Note this is the opposite finding to the other H-1 cells, where the loose bound was
        //   merely undeclared.  Here it was genuinely unfalsifiable for a real defect class.
        assert_recovers(&format!("{label} A"), &va, &rx, 0.08, 0.12);
        assert_recovers(&format!("{label} B"), &vb, &ry, 0.08, 0.12);
        // ★ The CORRELATION is checked because two marginal comparisons cannot see a ridge: a chain
        //   that moved the two coordinates independently could match both marginals exactly.
        let cs = sample_correlation(&va, &vb);
        println!("{label}: corr chain {cs:.4} ref {corr:.4}");
        assert!(
            (cs - corr).abs() < 0.12,
            "{label}: correlation chain {cs:.4} vs reference {corr:.4} — the joint is wrong even \
             where the two marginals agree"
        );
    }

    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_mutsel_amino_acid_fitness_slide_samples_its_own_posterior() {
        run_cell("MutSel AA", false, F_K, F_N, 20261209);
    }

    /// ⛔ The CODON-level cell is not a duplicate: its two free coordinates are SYNONYMOUS codons,
    /// a direction the amino-acid parameterisation cannot represent at all.  A port that silently
    /// routed codon mode through the 20-dimensional builder would be invisible to the AA cell.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_mutsel_codon_fitness_slide_samples_its_own_posterior() {
        run_cell("MutSel codon", true, C_AAA, C_AAG, 20261210);
    }
}

/// ★★ **W5-24 — `_stat_goldman_yang_branch_omega_db`: the PAML two-ratio branch model.**
///
/// A FOREGROUND clade evolves under its own dN/dS while the background uses another — so unlike the
/// per-column mixtures, the class is a property of the BRANCH, and the two ω's are coupled through
/// a single tree-wide likelihood rather than factorising over columns.
///
/// ★ **ROUTE (b) again: the reference is a QUADRATURE of the EXACT posterior and the chain is the
/// PRODUCTION arm.**  The TypeScript suite builds a 23×23 grid, bilinearly interpolates it, and
/// makes that interpolant the MCMC target — exact at any mesh, but it tests the interpolant.  Sound
/// here because every other term in the engine's target (indel, branch-length prior) is CONSTANT in
/// ω and cancels out of the ω marginal exactly.
///
/// ⚠⚠ **A DECLARED NON-ASSERTION: the correlation check has NO POWER on this fixture.**  I added it
/// expecting the two ω's to be coupled through a single tree-wide likelihood — ✔ MEASURED, the
/// reference correlation is **0.0037** and the chain's is **−0.0063**, i.e. they are essentially
/// INDEPENDENT here.  That is a property of the fixture, by construction: the background columns
/// carry only synonymous change and the foreground only non-synonymous, so each class's evidence is
/// disjoint.  ⇒ the check survives as a guard against a SPURIOUS coupling, and is NOT the test of a
/// real one that its presence would otherwise suggest.
#[cfg(test)]
mod branch_omega_recovery_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};
    use crate::stat_harness::{assert_recovers, assert_reference_is_usable, assert_sample_is_live,
                              grid_reference_2d, sample_correlation};

    const KAPPA: f64 = 2.0;
    const SHAPE: f64 = 2.0;
    const RATE: f64 = 2.0;
    /// ⛔⛔ **THE GRID IS IN LOG ω, and that is forced by the fixture rather than chosen.**  The two
    /// marginals differ 16× in scale — ω_bg ≈ 0.10 (sd 0.09) against ω_fg ≈ 1.8 — so a UNIFORM grid
    /// cannot resolve both: ✔ MEASURED on [0.02, 3] × 41 cells, the background was fine while the
    /// foreground's upper tail was TRUNCATED, and the chain (which has no upper bound) returned
    /// 1.7806 against the grid's 1.6322 — a truncation signature, not a sampler defect.
    ///
    /// ★ Widening the window would coarsen the background past usability, so the fix is the
    /// COORDINATE, not the range: `ln ω` is monotone (quantiles map exactly), it is the scale the
    /// prior and the multiplicative slide already live on, and it gives both marginals comparable
    /// resolution.  ⚠ The density picks up the Jacobian `+ ln ω` per coordinate.
    const LOG_LO: f64 = -4.6; // ω ≈ 0.010
    const LOG_HI: f64 = 2.3;  // ω ≈ 9.97
    const MESH: usize = 61;

    /// 4 taxa × 8 codon columns, `((0,1)4,(2,3)5)6`, with `(2,3)5` plus its stem as FOREGROUND.
    ///
    /// ⛔⛔ **THE CODON CHOICES ARE THE FIXTURE, and my first attempt failed its own discriminator.**
    /// Picking codons that merely "differ" gave ω_bg 0.651 against ω_fg 0.625 — indistinguishable,
    /// so the cell would have passed against an engine that ignored `fg_set` entirely, which is the
    /// one thing a two-ratio model must get right.  ✔ Caught by the separation assertion below.
    ///
    /// ⇒ the classes are separated by the TYPE of change, not its amount: the background pair
    /// (leaves 0,1) differs only SYNONYMOUSLY (TTT/TTC = Phe, TCT/TCC = Ser, AAA/AAG = Lys,
    /// GTT/GTC = Val), which drives ω_bg DOWN, while the foreground pair (2,3) differs only
    /// NON-SYNONYMOUSLY (Phe↔Ser, Lys↔Asn, Val↔Ala, Phe↔Leu, Ser↔Ile, Lys↔Ala, Val↔Thr), which
    /// drives ω_fg UP.  dN/dS is a RATIO, so a fixture that does not control the synonymous and
    /// non-synonymous counts separately cannot move it in a known direction.
    fn data() -> HistoryData {
        let m: Vec<[usize; 2]> = (0..8).map(|i| [i, i]).collect();
        //          c0  c1  c2  c3  c4  c5  c6  c7
        let rows: [[u32; 8]; 4] = [
            [ 0,  4, 39, 45,  0,  4, 39, 45], // background, reference
            [ 1,  5, 40, 46,  1,  5, 40, 46], // background: SYNONYMOUS partner of every column
            [ 0,  4, 39, 45,  0,  4, 39, 45], // foreground, reference
            [ 4,  0, 37, 49, 13, 29, 50, 33], // foreground: NON-SYNONYMOUS in every column
        ];
        HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![(0, 4, 0.30), (1, 4, 0.30), (2, 5, 0.45), (3, 5, 0.45), (4, 6, 0.25), (5, 6, 0.40)],
            seq_len: (0..7).map(|k| (k, 8)).collect(),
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

    /// The foreground: the clade `(2,3)5` and its stem `5-6`.
    fn fg() -> Vec<(Node, Node)> {
        vec![(2, 5), (3, 5), (5, 6)]
    }

    fn codon_freqs() -> Vec<f64> {
        vec![1.0 / 61.0; 61]
    }

    fn log_gamma_prior(x: f64) -> f64 {
        crate::kernels::block_gibbs::log_gamma_pdf(x, SHAPE, RATE)
    }

    /// The posterior in LOG coordinates, Jacobian included.
    fn log_post(l_bg: f64, l_fg: f64) -> f64 {
        let (bg, fgw) = (l_bg.exp(), l_fg.exp());
        if !(bg > 0.0) || !(fgw > 0.0) {
            return f64::NEG_INFINITY;
        }
        branch_omega_logsub_from_data(&data(), &[bg, fgw], KAPPA, &codon_freqs(), true, &fg())
            + log_gamma_prior(bg)
            + log_gamma_prior(fgw)
            + l_bg  // d ω / d(ln ω) = ω
            + l_fg
    }

    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_branch_omega_slides_sample_their_own_posterior() {
        let (rbg, rfg, corr) =
            grid_reference_2d(LOG_LO, LOG_HI, MESH, LOG_LO, LOG_HI, MESH, log_post);
        assert_reference_is_usable("branch-ω ln bg", &rbg, 0.02);
        assert_reference_is_usable("branch-ω ln fg", &rfg, 0.02);
        // ⛔ The fixture must SEPARATE the two classes.  If background and foreground recovered the
        //    same ω the cell would pass against an engine that ignored `fg_set` entirely — which is
        //    the one thing a two-ratio model must get right.
        assert!(
            (rbg.mean - rfg.mean).abs() > 1.0,
            "the two classes recover the SAME ln ω ({:.3} vs {:.3}) — this fixture cannot tell a \
             two-ratio model from a one-ratio one",
            rbg.mean, rfg.mean
        );

        let (bq, bpi) = {
            let pi = codon_freqs();
            let q = crate::models::codon::build_gy94_rate_matrix(1.0, KAPPA, &pi, true)
                .expect("the base GY94 generator must build")
                .0;
            (q, pi)
        };
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.05; c.mu = 0.06; c.r = 0.4;
        c.seed = 20270120; c.n = 40_000; c.scale_bound = 0.3;
        c.max_internal_seq_len_ratio = 2.0;
        c.band_width = f64::INFINITY; c.max_seq_length = f64::INFINITY; c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY; c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0; c.temperature_sub = 1.0; c.temperature_indel = 1.0;
        c.subtree_expansion_prob = 0.5; c.reattach_attach_beta = 0.1;
        c.record_trace = true; c.thinning = 4;
        c.branch_omega = Some(crate::engine::BranchOmegaWire {
            grid_omegas: vec![1.0, 1.0],
            kappa: KAPPA,
            codon_freqs: codon_freqs(),
            normalize: true,
            fg_set: fg(),
            omega_shape: SHAPE,
            omega_rate: RATE,
            sigma: vec![0.6, 0.6],
            w_omega: 1.0,
        });
        let out = run_mcmc_native(&data(), &bq, &bpi, c);

        let pick = |name: &str| -> Vec<f64> {
            let i = out.scalar_param_names.iter().position(|n| n == name)
                .unwrap_or_else(|| panic!("no {name} in the scalar-param schema"));
            out.sampled_scalar_params.iter().map(|row| row[i]).collect()
        };
        // Compared in LOG coordinates, to match the reference above.
        let vbg: Vec<f64> = pick("branchOmega.w0").iter().map(|x| x.ln()).collect();
        let vfg: Vec<f64> = pick("branchOmega.w1").iter().map(|x| x.ln()).collect();
        let accepted = out.trace.iter().filter(|r| r.accepted).count();
        assert_sample_is_live("branch-ω ln bg", &vbg, accepted, 2_000);
        // ⛔⛔ **DERIVED AND KEPT — the one H-1 cell whose loose bound turned out to be
        //   NECESSARY, and whose POWER is therefore worse than its siblings (2026-12-06 audit).**
        //   ✔ MEASURED across two seeds, the BACKGROUND class — the wide one — sits at
        //   **0.103 / 0.111·sd** on the mean and **0.120 / 0.139·sd** on the spread, where the
        //   ω and ν cells sit at 0.02 and 0.0009.  Dropping this slide's multiplicative
        //   Jacobian (chain-only; the grid untouched) moves it to **1.511·sd**.
        //   ⇒ the bound stays `(0.18, 0.30)`: it is between a measured baseline and a measured
        //   break, but with only ~1.7× margin on the mean, where the siblings have ~25×.
        //   ⛔ Tightening to the reference's 0.12 would put the bound BELOW a measured clean
        //   baseline and make the cell flaky — the opposite error to the one the audit found,
        //   and the reason "restore the reference's number" is not a rule either.
        //   ⚠ The thin margin is a FIXTURE/chain-length property, not a tuning choice: the
        //   background ω is weakly identified at 40 000 iterations because its posterior is
        //   wide.  Closing the gap needs a longer chain, not a smaller number.
        assert_recovers("branch-ω ln bg", &vbg, &rbg, 0.18, 0.30);
        assert_recovers("branch-ω ln fg", &vfg, &rfg, 0.18, 0.30);
        let cs = sample_correlation(&vbg, &vfg);
        println!("branch-ω: corr chain {cs:.4} ref {corr:.4}");
        assert!(
            (cs - corr).abs() < 0.15,
            "correlation chain {cs:.4} vs reference {corr:.4} — the two ω's are coupled through one \
             likelihood, so a chain moving them independently would still match both marginals"
        );
    }
}

/// ★★ **W5-36 — `_stat_db_mutsel_sites`: the two MutSel-sites Gibbs kernels.**
///
/// # Part 1 — the class-pair posterior, in CLOSED FORM
///
/// With the K profiles held FIXED and two columns, the augmented `(z, w)` Gibbs has an exact
/// z-marginal and no Monte-Carlo reference is needed at all:
///
/// ```text
///   P(z₀ = a, z₁ = b) ∝ E_w[w_a w_b] · f₀(a) · f₁(b),
///   E_w[w_a w_b] = (δ + 1[a=b])·δ / (Kδ(Kδ + 1))   for  w ~ Dir(δ·1_K)
/// ```
///
/// ⛔ The `1[a=b]` term is the whole content: it is why a sampler that drew the weights
/// independently per column — rather than ONCE from the shared Dirichlet — would get the diagonal
/// wrong while every marginal stayed right.
///
/// # Part 2 — K = 1 is BIT-IDENTICAL to global MutSel
///
/// The register routes Part 2 as a re-run of the `_stat_db_mutsel` interpolant grid.  ⚠ **PLAN
/// CORRECTION: that is the weaker test and it is not needed.**  At K = 1 the mixture has one
/// component, so the sites factor is not merely *close* to the global MutSel factor — it is the
/// SAME arithmetic, and an exact bit-equality says so with no threshold, no mesh and no sampling.
/// The recovery behaviour it would otherwise re-measure is already carried by
/// `mutsel_fitness_recovery_tests` (W5-16); re-running a grid here would duplicate that cell while
/// proving strictly less about the reduction.
#[cfg(test)]
mod mutsel_sites_db_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, HistoryData, MutSelSitesWire, NativeRunConfig, PairwiseData};
    use crate::stat_harness::{assert_recovers_class_pair, class_pair_reference};

    const K: usize = 3;
    const DELTA: f64 = 1.0;
    const KAPPA: f64 = 2.0;
    const NAA: usize = 20;

    fn nuc_freqs() -> Vec<f64> {
        vec![0.28, 0.24, 0.22, 0.26]
    }

    /// 4 taxa × 2 codon columns, deliberately carrying DIFFERENT amino acids so the two columns
    /// prefer different profiles and the class pair is informative.
    ///
    /// ⚠ Column 0 is Lys/Asn-flavoured, column 1 Val/Ala — the same two groups the three profiles
    /// below are built to separate.  A fixture whose columns preferred the SAME profile would make
    /// the reference nearly diagonal and the comparison uninformative, which is what the harness's
    /// `max_cell` floor exists to catch.
    fn data() -> HistoryData {
        let m: Vec<[usize; 2]> = (0..2).map(|i| [i, i]).collect();
        let rows: [[u32; 2]; 4] = [[39, 45], [40, 45], [39, 46], [37, 45]];
        HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![
                (0, 4, 0.30), (1, 4, 0.42), (2, 5, 0.26), (3, 5, 0.51), (4, 6, 0.22), (5, 6, 0.35),
            ],
            seq_len: (0..7).map(|k| (k, 2)).collect(),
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

    /// Three amino-acid fitness profiles: flat, Lys/Asn-favouring, Val/Ala-favouring.
    fn profiles() -> Vec<Vec<f64>> {
        // `AA_ORDER` is the project's canonical amino-acid order; the indices are looked up rather
        // than hardcoded so a reordering cannot silently point the fixture at other residues.
        // ⚠ `AA_ORDER` is a byte string, so the lookup compares BYTES — not `char`s.
        let idx = |c: u8| {
            crate::models::codon::AA_ORDER
                .iter()
                .position(|&x| x == c)
                .unwrap_or_else(|| panic!("amino acid {} is not in AA_ORDER", c as char))
        };
        let mut p0 = vec![0.0f64; NAA];
        let mut p1 = vec![0.0f64; NAA];
        let mut p2 = vec![0.0f64; NAA];
        for (c, v) in [(b'K', 1.6), (b'N', 1.4)] {
            p1[idx(c)] = v;
        }
        for (c, v) in [(b'V', 1.6), (b'A', 1.4)] {
            p2[idx(c)] = v;
        }
        p0[0] = 0.0;
        vec![p0, p1, p2]
    }

    /// `f_h(k)` — column `h`'s likelihood under profile `k`, via a one-column history.
    fn column_f(col: usize, profile: &[f64]) -> f64 {
        let (q, pi) = crate::models::codon::build_mutsel_rate_matrix(profile, KAPPA, &nuc_freqs(), true)
            .expect("the MutSel generator must build");
        let full = data();
        let m: Vec<[usize; 2]> = vec![[0, 0]];
        let d = HistoryData {
            edges: full.edges.clone(),
            branch_length: full.branch_length.clone(),
            seq_len: (0..7).map(|k| (k, 1)).collect(),
            seqs: (0..4)
                .map(|i| {
                    let row = &full.seqs.iter().find(|(n, _)| *n == i).unwrap().1;
                    (i, vec![row[col]])
                })
                .collect(),
            pairwise: full
                .edges
                .iter()
                .map(|e| PairwiseData { lo: e[0], hi: e[1], pairs: m.clone() })
                .collect(),
        };
        let h = crate::engine::History::from_data(&d);
        crate::engine::log_sub_history_mix(
            &h,
            &q,
            &pi,
            crate::engine::MixtureCfg::trivial(),
            &crate::engine::ObsTable::default(),
        )
        .exp()
    }

    fn wire(k_profiles: Vec<Vec<f64>>, w_reassign: f64, w_weight: f64, w_fitness: f64) -> MutSelSitesWire {
        let k = k_profiles.len();
        MutSelSitesWire {
            profiles: k_profiles,
            free_indices: Vec::new(),
            kappa: KAPPA,
            nuc_freqs: nuc_freqs(),
            normalize: true,
            z_map: Vec::new(),
            weights: vec![1.0 / k as f64; k],
            delta: DELTA,
            fitness_prior_sd: 2.0,
            leaf_names: Vec::new(),
            sigma_fitness: 0.3,
            w_reassign,
            w_weight,
            w_fitness,
        }
    }

    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_class_and_weight_gibbs_reproduce_the_closed_form_class_pair_posterior() {
        let profs = profiles();
        let f0: Vec<f64> = profs.iter().map(|p| column_f(0, p)).collect();
        let f1: Vec<f64> = profs.iter().map(|p| column_f(1, p)).collect();
        println!("mutsel-sites: f0 {f0:?}\n              f1 {f1:?}");
        // ⛔ NON-DEGENERACY of the FIXTURE: the two columns must actually prefer different
        //    profiles, or the reference collapses onto the diagonal and TV stops being evidence.
        let best = |f: &[f64]| f.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        assert_ne!(
            best(&f0),
            best(&f1),
            "both columns prefer profile {} — the fixture cannot test an off-diagonal class pair",
            best(&f0)
        );
        let reference = class_pair_reference(K, DELTA, &f0, &f1);

        let (lambda, mu, r_frag) = (0.05f64, 0.06f64, 0.4f64);
        // The BASE generator is irrelevant to the sites factor (it overrides substitution), but a
        // well-formed one is still required at the config boundary.
        let (q, pi) = crate::models::codon::build_mutsel_rate_matrix(&profs[0], KAPPA, &nuc_freqs(), true)
            .expect("base generator");
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = lambda;
        c.mu = mu;
        c.r = r_frag;
        c.seed = 20_270_901;
        c.n = 60_000;
        c.thinning = 3;
        c.burn_in = 2_000;
        c.scale_bound = 0.1;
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
        // ⛔ `w_fitness = 0`: the profiles are FIXED, which is what makes the closed form exact.
        c.mutsel_sites = Some(wire(profs.clone(), 1.0, 1.0, 0.0));

        let out = run_mcmc_native(&data(), &q, &pi, c);
        let draws: Vec<(usize, usize)> = out
            .sampled_site_classes
            .iter()
            .filter(|r| r.len() == 2)
            .map(|r| (r[0] as usize, r[1] as usize))
            .collect();
        assert!(
            draws.len() * 10 >= out.sampled_site_classes.len() * 9 && !draws.is_empty(),
            "only {} of {} traced rows carried both columns",
            draws.len(),
            out.sampled_site_classes.len()
        );
        let distinct: std::collections::BTreeSet<(usize, usize)> = draws.iter().cloned().collect();
        assert!(
            distinct.len() >= 4,
            "the chain visited only {} of the {} class pairs — it is not mixing over z",
            distinct.len(),
            K * K
        );
        assert_recovers_class_pair("mutsel-sites", &draws, &reference, K, 0.03, 0.97);
    }

}

/// ★ **W5-36 Part 2 — the K = 1 REDUCTION.**
///
/// ⚠ In its OWN module, and that was the TIER CENSUS's call: `no_stat_tier_module_is_only_half_ignored`
/// refuses a declared stat module that holds a non-ignored test, because a cell added later to such a
/// module would land in the FAST lane with nobody deciding.  This one is 0.02 s and belongs there; its
/// sibling is 253 s and does not.  ⇒ two modules, not a loosened guard.
#[cfg(test)]
mod mutsel_sites_reduction_tests {
    use super::*;
    use crate::engine::{HistoryData, PairwiseData};

    const KAPPA: f64 = 2.0;
    const NAA: usize = 20;

    fn nuc_freqs() -> Vec<f64> {
        vec![0.28, 0.24, 0.22, 0.26]
    }

    fn profiles() -> Vec<Vec<f64>> {
        let idx = |c: u8| {
            crate::models::codon::AA_ORDER
                .iter()
                .position(|&x| x == c)
                .unwrap_or_else(|| panic!("amino acid {} is not in AA_ORDER", c as char))
        };
        let (mut p0, mut p1, mut p2) = (vec![0.0f64; NAA], vec![0.0f64; NAA], vec![0.0f64; NAA]);
        for (c, v) in [(b'K', 1.6), (b'N', 1.4)] {
            p1[idx(c)] = v;
        }
        for (c, v) in [(b'V', 1.6), (b'A', 1.4)] {
            p2[idx(c)] = v;
        }
        p0[0] = 0.0;
        vec![p0, p1, p2]
    }

    fn data() -> HistoryData {
        let m: Vec<[usize; 2]> = (0..2).map(|i| [i, i]).collect();
        let rows: [[u32; 2]; 4] = [[39, 45], [40, 45], [39, 46], [37, 45]];
        HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![
                (0, 4, 0.30), (1, 4, 0.42), (2, 5, 0.26), (3, 5, 0.51), (4, 6, 0.22), (5, 6, 0.35),
            ],
            seq_len: (0..7).map(|k| (k, 2)).collect(),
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

    /// Part 2 — the K = 1 REDUCTION, as an exact bit-equality.
    #[test]
    fn at_k_equals_one_the_sites_factor_is_bitwise_the_global_mutsel_factor() {
        let profs = profiles();
        let d = data();
        let h = crate::engine::History::from_data(&d);
        let table = crate::engine::ObsTable::default();
        for (i, p) in profs.iter().enumerate() {
            let sites = mutsel_sites_log_sub_h(
                &h,
                std::slice::from_ref(p),
                KAPPA,
                &nuc_freqs(),
                true,
                None,
                None,
                None,
                &table,
            );
            let (q, pi) = crate::models::codon::build_mutsel_rate_matrix(p, KAPPA, &nuc_freqs(), true)
                .expect("generator");
            let global = crate::engine::log_sub_history_mix(
                &h,
                &q,
                &pi,
                crate::engine::MixtureCfg::trivial(),
                &table,
            );
            assert!(sites.is_finite(), "profile {i}: the sites factor is not finite");
            // ⛔ BITWISE, not within a tolerance: at K = 1 these are the SAME arithmetic, and a
            //    tolerance here would hide exactly the kind of drift (a re-spelled generator, a
            //    different normalisation) that the reduction exists to forbid.
            assert_eq!(
                sites.to_bits(),
                global.to_bits(),
                "profile {i}: the K=1 sites factor {sites} differs from global MutSel {global}"
            );
        }
    }
}
