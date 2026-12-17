//! CAT (PhyloBayes DP site-profile mixture): likelihood, prior, reassignment, moving-alignment repair.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

// ============================================================================
// CAT (PhyloBayes DP site-profile mixture) — likelihood + prior + moves.  Port of
// ts/cluster/cat.ts + cat-moves.ts.  The class generator is the F81/Poisson Q (CAT-Poisson)
// or the shared-ρ GTR Q (CAT-GTR), both via block_gibbs::build_gtr_q.
// ============================================================================

/// A CAT class's generator from its profile π^(c) and (optional) shared exchangeabilities ρ — port of
/// `buildCatClassQ`: CAT-Poisson (ρ=None) uses uniform exchangeabilities (all 1) ⇒ F81 `Q_ij=π_j`; CAT-GTR
/// uses `Q_ij=ρ_ij·π_j`.  Both are `block_gibbs::build_gtr_q(exch, π, normalize)` (unit-rate normalised),
/// the SAME call TS makes, so CAT-Poisson is bit-identical to `buildF81PoissonQ`.  Returns the row-major q
/// (the stationary is π itself).
pub(crate) fn build_cat_class_q(pi: &[f64], rho: Option<&[f64]>, normalize: bool) -> Vec<f64> {
    match rho {
        None => {
            let a = pi.len();
            let exch = vec![1.0f64; a * (a - 1) / 2];
            crate::kernels::block_gibbs::build_gtr_q(&exch, pi, normalize)
        }
        Some(r) => crate::kernels::block_gibbs::build_gtr_q(r, pi, normalize),
    }
}

/// ρ/Σρ — the scale-free normalisation of the shared CAT-GTR exchangeabilities (port of `normaliseSimplex`).
pub(crate) fn cat_normalise_simplex(v: &[f64]) -> Vec<f64> {
    let s: f64 = v.iter().sum();
    v.iter().map(|&x| x / s).collect()
}

/// The Ewens/CRP density over class occupancies — port of `cap2-crp.ts crpLogDensity`:
/// `logΓ(α) + K·ln(α) + Σ_c logΓ(s_c) − logΓ(α+M)`.  `block_sizes` is passed SORTED ascending (the TS
/// canonical f64-summation order); `crate::numerics::gamma::log_gamma` is the +Γ-validated Lanczos logΓ (== TS logGamma).
pub(crate) fn crp_log_density(block_sizes: &[usize], alpha: f64) -> f64 {
    let mut m = 0usize;
    let mut block_term = 0.0f64;
    for &s in block_sizes {
        m += s;
        block_term += crate::numerics::gamma::log_gamma(s as f64);
    }
    crate::numerics::gamma::log_gamma(alpha) + (block_sizes.len() as f64) * alpha.dln() + block_term - crate::numerics::gamma::log_gamma(alpha + m as f64)
}

/// Per-column CAT profile-mixture log-sub — the DP sibling of `site_omega_log_sub_h`: `Σ_col
/// ColumnLogProb(col | Q^(z_col))` over the K class profiles (`Q^(c)=build_cat_class_q(profiles[c],ρ)`).
/// An empty profile list (or a z beyond K) falls back to `base_eqm` (class 0 = base π — the sampleInitial
/// no-op state).  z per column resolved via the coord-key z-map (+canon) or a z-array.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cat_log_sub_h(
    h: &History, profiles: &[Vec<f64>], base_eqm: &[f64], rho: Option<&[f64]>, normalize: bool,
    leaf_names: Option<&FxHashMap<Node, String>>, z_map: Option<&FxHashMap<String, usize>>, z_array: Option<&[usize]>,
    table: &ObsTable,
) -> f64 {
    if h.tree.is_empty() {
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
    // One Felsenstein-params set per class in 0..K (stored states have contiguous occupied classes 0..K-1;
    // class 0 falls back to base_eqm when profiles is empty — the sampleInitial no-op).
    let k = profiles.len().max(1);
    let mut grids = Vec::with_capacity(k);
    let mut a = 0usize;
    for c in 0..k {
        let pi: &[f64] = profiles.get(c).map(|p| p.as_slice()).unwrap_or(base_eqm);
        let q = build_cat_class_q(pi, rho, normalize);
        a = pi.len();
        grids.push(build_felsenstein_params(h, root, &q, pi, table));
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

/// T2.3 (data-informed profile move) — the deterministic expected-occupancy pseudo-count vector
/// `n(π) = δ·1 + Σ_col[leaf-obs votes + root-marginal(π)]` over the columns assigned to ONE class, port of
/// `CatProfileInformedOperator.occupancy` (ts/cluster/cat-moves.ts:371-394).  Evaluated at BOTH the current
/// and the proposed profile (the reverse-E-step firewall ⇒ DB-exact for ANY occupancy statistic).  NO rng.
/// `msa` + `col_idx` are built ONCE by the caller (the class's build_msa column indices); `pi`/`rho`/
/// `normalize` build the class generator Q^(π) (via `build_cat_class_q`).  Float order per column: ALL
/// leaf-obs votes (1/|augs| per observed residue via the FelsensteinParams inverted-obs CSR) FIRST, THEN the
/// π-dependent root posterior marginal `exp(logPi[s]+clv_root[s] − logSumExp)` — matching TS exactly.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cat_profile_informed_occupancy(
    h: &History, root: Node, msa: &[Vec<(Node, usize)>], col_idx: &[usize],
    pi: &[f64], rho: Option<&[f64]>, normalize: bool, delta: f64, table: &ObsTable,
) -> Vec<f64> {
    let a = pi.len();
    let mut occ = vec![delta; a];
    let dir = directed_topology(&h.tree, root);
    let q = build_cat_class_q(pi, rho, normalize);
    let (params, branch) = build_felsenstein_params(h, root, &q, pi, table);
    let bs = params.block_size.max(1);
    let n_blocks = a / bs;
    let csr = !params.obs_to_aug_offsets.is_empty();
    let mut scratch = FelsensteinProbspaceScratch::new(params.n_nodes, a);
    let mut prof = vec![0.0f64; a];
    for &i in col_idx {
        let col = &msa[i];
        let present: FxHashSet<Node> = col.iter().map(|&(n, _)| n).collect();
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    let obs = seq[pos] as u8;
                    leaf_residues.push((n, obs));
                    // Leaf-obs vote (π-INDEPENDENT): split 1/|augs| over the augmented states the observed
                    // symbol lights up — the FelsensteinParams inverted-obs CSR (IUPAC) or the legacy block
                    // fallback `{obs + k·block_size}` (for CAT single-block ⇒ just {obs}).  == TS
                    // `pf.invertedObservationMap.get(obsSym)`.
                    let o = obs as usize;
                    if csr {
                        let lo = params.obs_to_aug_offsets[o] as usize;
                        let hi = params.obs_to_aug_offsets[o + 1] as usize;
                        let augs = &params.obs_to_aug_flat[lo..hi];
                        if !augs.is_empty() {
                            let w = 1.0 / augs.len() as f64;
                            for &ag in augs {
                                occ[ag as usize] += w;
                            }
                        }
                    } else {
                        let w = 1.0 / n_blocks as f64;
                        for k in 0..n_blocks {
                            occ[o + k * bs] += w;
                        }
                    }
                }
            }
        }
        // Root posterior marginal (π-DEPENDENT E-step): logPost[s] = logPi[s] + clv_root[s]; occ += softmax.
        let sroot = subtree_root(&present, root, &dir);
        column_log_profile_probspace_into(&params, &branch, &column_nodes, &leaf_residues, sroot, &mut scratch, &mut prof);
        let log_post: Vec<f64> = (0..a).map(|s| params.log_pi[s] + prof[s]).collect();
        let z = log_sum_exp(&log_post);
        for s in 0..a {
            occ[s] += (log_post[s] - z).dexp();
        }
    }
    occ
}

/// Value-gate entry (CAT): the per-column profile-mixture log-sub reading a per-column z-array, for a
/// bit-identity reduction check (K=1 base-π == base computeLogSub; genuine mix).  Absent columns ⇒ 0.
pub fn cat_logsub_from_data(d: &HistoryData, profiles: &[Vec<f64>], base_eqm: &[f64], rho: Option<&[f64]>, normalize: bool, z_classes: &[usize]) -> f64 {
    cat_log_sub_h(&History::from_data(d), profiles, base_eqm, rho, normalize, None, None, Some(z_classes), &ObsTable::default())
}

/// The per-class occupancy over the current MSA columns — the counts of class-ids that APPEAR (TS
/// `catBlockSizes` = the Map value multiset), collected in ascending class-id order.  Returns the raw
/// counts (the caller sorts ascending for the CRP's canonical summation order).
pub(crate) fn cat_block_sizes(rs: &CatResident, h: &History) -> Vec<usize> {
    if h.tree.is_empty() {
        return Vec::new();
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, rs.cfg.leaf_names.as_ref());
    let mut counts: std::collections::BTreeMap<usize, usize> = std::collections::BTreeMap::new();
    for col in &msa {
        let cid = *rs.sampled.z_map.get(&column_coords_key(col, &canon)).unwrap_or(&0);
        *counts.entry(cid).or_insert(0) += 1;
    }
    counts.into_values().collect()
}

/// The set of occupied class-ids (appearing over the current MSA columns), ascending.
pub(crate) fn cat_occupied_classes(rs: &CatResident, h: &History) -> Vec<usize> {
    if h.tree.is_empty() {
        return Vec::new();
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, rs.cfg.leaf_names.as_ref());
    let mut set: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    for col in &msa {
        set.insert(*rs.sampled.z_map.get(&column_coords_key(col, &canon)).unwrap_or(&0));
    }
    set.into_iter().collect()
}

/// Occupied class-ids in FIRST-APPEARANCE order over the build_msa columns — the TS `[...new Set(ctx.msa.map(
/// classOf))]` Set-insertion order the profileSlide class-pick `rng`-indexes (NOT ascending; content-derived
/// + deterministic given the state, since build_msa order is canonical).  The pick must match this order
/// bit-for-bit or the Dirichlet-RW lands on a different class.
pub(crate) fn cat_occupied_first_appearance(rs: &CatResident, h: &History) -> Vec<usize> {
    if h.tree.is_empty() {
        return Vec::new();
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, rs.cfg.leaf_names.as_ref());
    let mut seen: FxHashSet<usize> = FxHashSet::default();
    let mut out: Vec<usize> = Vec::new();
    for col in &msa {
        let cid = *rs.sampled.z_map.get(&column_coords_key(col, &canon)).unwrap_or(&0);
        if seen.insert(cid) {
            out.push(cid);
        }
    }
    out
}

/// The per-class occupancy counts in FIRST-APPEARANCE class-id order over build_msa — the EXACT
/// `catBlockSizes` = `[...counts.values()]` order the α-slice's internal Ewens density sums over (TS does
/// NOT sort here, UNLIKE `cat_log_prior` which sorts).  The order changes the crp's f64 summation ⇒ it must
/// match TS bit-for-bit or the slice-sampler's `g(x) >= logy` comparisons can flip.
pub(crate) fn cat_block_sizes_first_appearance(rs: &CatResident, h: &History) -> Vec<usize> {
    if h.tree.is_empty() {
        return Vec::new();
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, rs.cfg.leaf_names.as_ref());
    // Insertion-ordered map: first-appearance class-id → count (TS `new Map()` value order).
    let mut idx: FxHashMap<usize, usize> = FxHashMap::default();
    let mut counts: Vec<usize> = Vec::new();
    for col in &msa {
        let cid = *rs.sampled.z_map.get(&column_coords_key(col, &canon)).unwrap_or(&0);
        match idx.get(&cid) {
            Some(&i) => counts[i] += 1,
            None => { idx.insert(cid, counts.len()); counts.push(1); }
        }
    }
    counts
}

/// Exp(1) draw as `−ln(U)` with U pinned off 0 by `Number.MIN_VALUE` (the smallest positive SUBNORMAL,
/// `f64::from_bits(1)` = 5e-324, NOT `f64::MIN_POSITIVE`) — byte-identical to TS `slice.ts exponential1`.
pub(crate) fn slice_exponential1(rng: &mut MersenneTwister) -> f64 {
    let u = rng.random();
    -(if u > 0.0 { u } else { f64::from_bits(1) }).dln()
}

/// Neal stepping-out (port of `slice.ts stepOut`), for the UNBOUNDED CAT α-slice sheet (`lower=-∞`,
/// `upper=+∞`, so the clamps never fire — kept for fidelity).  `m>1` ⇒ the J/K split-budget form; the
/// expansions consume `g` evals but NO rng, so the rng cost is exactly 2 draws (the L offset + the J split).
pub(crate) fn slice_step_out<F: Fn(f64) -> f64>(g: &F, x0: f64, logy: f64, w: f64, m: i64, lower: f64, upper: f64, rng: &mut MersenneTwister) -> (f64, f64) {
    let mut l = x0 - rng.random() * w;
    let mut r = l + w;
    if l < lower { l = lower; }
    if r > upper { r = upper; }
    if m > 1 {
        let mut j = (rng.random() * (m as f64 + 1.0)).floor() as i64; // uniform_int(0, m)
        let mut k = m - j;
        while j > 0 && l > lower && g(l) > logy { l -= w; if l < lower { l = lower; } j -= 1; }
        while k > 0 && r < upper && g(r) > logy { r += w; if r > upper { r = upper; } k -= 1; }
    } else {
        while l > lower && g(l) > logy { l -= w; if l < lower { l = lower; } }
        while r < upper && g(r) > logy { r += w; if r > upper { r = upper; } }
    }
    (l, r)
}

/// Univariate slice sample (port of `slice.ts sliceSample`) on the UNBOUNDED sheet (`-∞,∞`): level
/// `y=g(x0)−Exp(1)`, step out, then sample-and-shrink toward `x0` until inside the slice.  Gibbs (the caller
/// adopts with no Hastings ratio).  rng: 1 (level) + 2 (stepOut) + 1 per shrink iteration (until accept).
pub(crate) fn slice_sample<F: Fn(f64) -> f64>(g: &F, x0: f64, w: f64, m: i64, rng: &mut MersenneTwister) -> f64 {
    let logy = g(x0) - slice_exponential1(rng);
    let (mut l, mut r) = slice_step_out(g, x0, logy, w, m, f64::NEG_INFINITY, f64::INFINITY, rng);
    for _ in 0..200 {
        let x1 = l + rng.random() * (r - l);
        if g(x1) >= logy {
            return x1;
        }
        if x1 < x0 { l = x1; } else { r = x1; }
    }
    x0
}

/// CAT prior — port of `catPoissonPrior.logProb`: `crpLogDensity(sorted block sizes, α) + Σ_{occupied c
/// ascending} logDirichlet(π^(c); a_π·1) + logGamma(α; shape, rate) [+ (CAT-GTR) logDirichlet(ρ/Σρ; a_ρ·1)]`,
/// in EXACTLY that accumulation order (the FP order is bit-critical).
pub(crate) fn cat_log_prior(rs: &CatResident, h: &History) -> f64 {
    let a = rs.cfg.base_eqm.len();
    let mut block_sizes = cat_block_sizes(rs, h);
    block_sizes.sort_unstable();
    let mut lp = crp_log_density(&block_sizes, rs.sampled.alpha_z);
    let a_vec = vec![rs.prior.a_pi; a];
    for cid in cat_occupied_classes(rs, h) {
        let pi: &[f64] = rs.sampled.profiles.get(cid).map(|p| p.as_slice()).unwrap_or(&rs.cfg.base_eqm);
        lp += crate::kernels::block_gibbs::log_dirichlet_density(pi, &a_vec);
    }
    lp += crate::kernels::block_gibbs::log_gamma_density(rs.sampled.alpha_z, rs.prior.alpha_shape, rs.prior.alpha_rate);
    if let Some(rho) = rs.sampled.rho.as_ref() {
        let n_exch = a * (a - 1) / 2;
        lp += crate::kernels::block_gibbs::log_dirichlet_density(&cat_normalise_simplex(rho), &vec![rs.prior.a_rho; n_exch]);
    }
    lp
}

/// Draw an index `i ∝ (linear) weight w[i]` by subtractive cumulation — port of cat-repair.ts:86
/// `drawByWeights` (DISTINCT from `draw_categorical_log`: this is LINEAR, not log-space): `Z=Σw`,
/// `u=rng()*Z`, subtract each `w[i]`, return the FIRST `i` with `u<=0` (INCLUSIVE), fallback the last.
pub(crate) fn draw_by_weights(w: &[f64], rng: &mut MersenneTwister) -> usize {
    let mut z = 0.0;
    for &x in w {
        z += x;
    }
    let mut u = rng.random() * z;
    for (i, &wi) in w.iter().enumerate() {
        u -= wi;
        if u <= 0.0 {
            return i;
        }
    }
    w.len() - 1
}

/// The coord-keys of every build_msa column of `h`, in build_msa column order — the lossless/injective
/// born/destroyed identity (`column_coords_key`), used by [`cat_column_changing_repair`] to diff the
/// old/new histories' columns.  (Mirrors TS `buildClusterContext(h)`'s `ctx.msa.map(colHash)`.)
pub(crate) fn cat_coord_keys(h: &History, leaf_names: Option<&FxHashMap<Node, String>>) -> Vec<String> {
    if h.tree.is_empty() {
        return Vec::new();
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, leaf_names);
    msa.iter().map(|col| column_coords_key(col, &canon)).collect()
}

pub(crate) struct CatRepairOut {
    pub(crate) new_z_map: FxHashMap<String, usize>, // coord-key → RELABELLED class-id (contiguous 0..K'-1)
    pub(crate) new_profiles: Vec<Vec<f64>>,         // class c = new_profiles[c], in occ-insertion (= relabel) order
    pub(crate) l_cat_new: f64,                      // CAT substitution logL of h' under z' (working ids; label-invariant)
    pub(crate) l_cat_old: f64,                      // CAT substitution logL of the OLD history under z
    pub(crate) repair_ratio: f64,                   // crp(z over old) − crp(z' over new) (cancels the Ewens priorDelta)
    pub(crate) fwd_draws: f64,                      // Σ born-open G₀ Dirichlet densities (forward profile draws)
    pub(crate) rev_draws: f64,                      // Σ closed-class G₀ densities (reverse un-birth profile draws)
}

/// CAT (F2.5) moving-alignment born-only column repair — the engine port of `catColumnChangingRepair`
/// (cat-repair.ts:110, `\secref{cat-moving-align}`), fired mid-move on the forked `child` rng AFTER the
/// decoupled realign draws + BEFORE the accept draw (the `onHistoryProposed` slot).  Diffs the old/new
/// histories by lossless coord key, carries persisting columns' classes, seats BORN columns from the CRP
/// PRIOR predictive (`∝ n_c` join / `∝ α_z` open — NOT the Neal-Alg-8 likelihood-informed conditional, so
/// the sequential density telescopes to the closed-form Ewens ratio), draws an open class's profile from
/// `G₀=Dir(a_π·1)`, and returns the relabelled z'/profiles patch + the pieces of the Hastings correction
/// `\eqref{eq:catrepairhr}`.  BIT-CRITICAL rng order per born key (ASCENDING string): one `draw_by_weights`
/// THEN (if opening) one `sample_dirichlet`; join/closed/reverse draw NO rng.  The caller assembles
/// `hook_log_hr = (lCatNew−lBaseNew) − (lCatOld−lBaseOld) + repairRatio + (rev−fwd)` and the full fold.
pub(crate) fn cat_column_changing_repair(
    history: &History, rs: &CatResident, h_prime: &History, child: &mut MersenneTwister, table: &ObsTable,
) -> CatRepairOut {
    fn occ_bump(occ: &mut Vec<(usize, usize)>, c: usize) {
        if let Some(e) = occ.iter_mut().find(|(k, _)| *k == c) {
            e.1 += 1;
        } else {
            occ.push((c, 1));
        }
    }
    fn occ_get(occ: &[(usize, usize)], c: usize) -> usize {
        occ.iter().find(|(k, _)| *k == c).map(|(_, n)| *n).unwrap_or(0)
    }
    let a = rs.cfg.base_eqm.len();
    let a_vec = vec![rs.prior.a_pi; a];
    let alpha_z = rs.sampled.alpha_z;
    let z = &rs.sampled.z_map;

    let old_keys_vec = cat_coord_keys(history, rs.cfg.leaf_names.as_ref());
    let new_keys_vec = cat_coord_keys(h_prime, rs.cfg.leaf_names.as_ref());
    let old_set: FxHashSet<&String> = old_keys_vec.iter().collect();

    // Column diff by the injective coord key, in build_msa order of h' (= TS newKeys insertion order).
    let mut persisting: Vec<&String> = Vec::new();
    let mut born: Vec<String> = Vec::new();
    for h in &new_keys_vec {
        if old_set.contains(h) {
            persisting.push(h);
        } else {
            born.push(h.clone());
        }
    }
    born.sort(); // String lexicographic (= JS born.sort() byte order for the ASCII coord keys)

    // Working assignment over the NEW columns; occ is INSERTION-ordered (TS `occ` Map value order — fixes
    // both the serialized profiles order AND the ascending-relabelled cat_log_prior summation order).
    let mut z_prime: FxHashMap<String, usize> = FxHashMap::default();
    let mut work_profiles: Vec<Vec<f64>> = rs.sampled.profiles.clone();
    if work_profiles.is_empty() {
        work_profiles.push(rs.cfg.base_eqm.clone());
    }
    let mut occ: Vec<(usize, usize)> = Vec::new();
    for h in &persisting {
        let c = *z.get(*h).unwrap_or(&0);
        z_prime.insert((*h).clone(), c);
        occ_bump(&mut occ, c);
    }
    let mut next_id = work_profiles.len(); // dense ids 0..len-1 ⇒ max+1 = len (= TS Math.max(keys)+1)
    let mut fwd_draws = 0.0f64;
    for b in &born {
        // CRP prior predictive: occupied classes (n>0) ASCENDING class-id, then null (open) @ α_z LAST.
        let mut occ_sorted: Vec<(usize, usize)> = occ.iter().filter(|(_, n)| *n > 0).cloned().collect();
        occ_sorted.sort_by_key(|(c, _)| *c);
        let mut cand: Vec<Option<usize>> = Vec::new();
        let mut w: Vec<f64> = Vec::new();
        for (c, n) in &occ_sorted {
            cand.push(Some(*c));
            w.push(*n as f64);
        }
        cand.push(None);
        w.push(alpha_z);
        match cand[draw_by_weights(&w, child)] {
            Some(c) => {
                z_prime.insert(b.clone(), c);
                occ_bump(&mut occ, c);
            }
            None => {
                let id = next_id;
                next_id += 1;
                let pi_new = crate::kernels::block_gibbs::sample_dirichlet(&a_vec, child);
                fwd_draws += crate::kernels::block_gibbs::log_dirichlet_density(&pi_new, &a_vec);
                work_profiles.push(pi_new); // id == work_profiles.len()−1 (dense)
                z_prime.insert(b.clone(), id);
                occ_bump(&mut occ, id);
            }
        }
    }

    // occOld: counts over the OLD columns, in FIRST-APPEARANCE order (TS occOld Map insertion order).
    let mut occ_old: Vec<(usize, usize)> = Vec::new();
    for h in &old_keys_vec {
        occ_bump(&mut occ_old, *z.get(h).unwrap_or(&0));
    }
    // Closed classes (occupied over old, not over new): reverse born-seat re-opens them with their
    // ORIGINAL profile ⇒ its G₀ density (summed in occOld first-appearance order).
    let mut rev_draws = 0.0f64;
    for (c, n) in &occ_old {
        if *n > 0 && occ_get(&occ, *c) == 0 {
            let pi_old: &[f64] = rs.sampled.profiles.get(*c).map(|p| p.as_slice()).unwrap_or(&rs.cfg.base_eqm);
            rev_draws += crate::kernels::block_gibbs::log_dirichlet_density(pi_old, &a_vec);
        }
    }

    // Class-aware CAT substitution logL (working ids; label-invariant in value) — new under z'/work_profiles,
    // old = the resident's own log_sub.
    let l_cat_new = cat_log_sub_h(h_prime, &work_profiles, &rs.cfg.base_eqm, rs.sampled.rho.as_deref(), rs.cfg.normalize, rs.cfg.leaf_names.as_ref(), Some(&z_prime), None, table);
    let l_cat_old = cat_log_sub_h(history, &rs.sampled.profiles, &rs.cfg.base_eqm, rs.sampled.rho.as_deref(), rs.cfg.normalize, rs.cfg.leaf_names.as_ref(), Some(&rs.sampled.z_map), None, table);

    // CRP projectivity ratio: crp(z over old) − crp(z' over new), each over ASCENDING-sorted counts >0.
    let mut co: Vec<usize> = occ_old.iter().filter(|(_, n)| *n > 0).map(|(_, n)| *n).collect();
    co.sort_unstable();
    let mut cn: Vec<usize> = occ.iter().filter(|(_, n)| *n > 0).map(|(_, n)| *n).collect();
    cn.sort_unstable();
    let repair_ratio = crp_log_density(&co, alpha_z) - crp_log_density(&cn, alpha_z);

    // Relabel occupied classes to contiguous 0..K'−1 in occ-INSERTION order (label-invariant).
    let occupied: Vec<usize> = occ.iter().filter(|(_, n)| *n > 0).map(|(c, _)| *c).collect();
    let mut relabel: FxHashMap<usize, usize> = FxHashMap::default();
    for (i, c) in occupied.iter().enumerate() {
        relabel.insert(*c, i);
    }
    let mut new_z_map: FxHashMap<String, usize> = FxHashMap::default();
    for h in &new_keys_vec {
        let c = *z_prime.get(h).unwrap_or(&0);
        new_z_map.insert(h.clone(), *relabel.get(&c).unwrap_or(&0));
    }
    let new_profiles: Vec<Vec<f64>> = occupied.iter().map(|c| work_profiles[*c].clone()).collect();

    CatRepairOut { new_z_map, new_profiles, l_cat_new, l_cat_old, repair_ratio, fwd_draws, rev_draws }
}

/// The CAT site-reassignment Gibbs sweep (Neal Algorithm 8) — port of `CatReassignGibbsOperator.propose`.
/// GROWABLE-K DP reassignment: remove each swept column from its class, weight the occupied classes (n_c·
/// f_c) + `m` auxiliary profiles (`α/m`·f_aux) drawn from `G_0=Dir(a_π)` — a singleton's vacated π is REUSED
/// as auxiliary 1 (the Neal-8 exact-Gibbs trick) — draw a class, then renumber the occupied classes to a
/// contiguous 0..K-1.  Mutates `rs.z_map` + `rs.profiles`.  BIT-CRITICAL rng order per swept column: (m or
/// m-1) `sample_dirichlet` (each A gamma draws; the reused-singleton aux consumes NONE) THEN one
/// `draw_categorical_log`.  Candidate list order = occupied classes ASCENDING class-id then the auxiliaries
/// (reused-singleton first if any, then fresh) — the drawCategoricalLog index maps by that order.  PHASE-1
/// subsample filter (subsample≥1 ⇒ all columns, NO rng; else 1 rng/col over ALL columns) precedes the sweep.
pub(crate) fn cat_reassign_sweep(h: &History, rs: &mut CatResident, rng: &mut MersenneTwister, obs_table: &ObsTable) {
    if h.tree.is_empty() {
        return;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, rs.cfg.leaf_names.as_ref());
    let a = rs.cfg.base_eqm.len();
    let alpha_z = rs.sampled.alpha_z;
    let m = rs.cfg.aux_classes;
    let rho = rs.sampled.rho.clone();
    // Working assignment (coord-key → class-id, growable) + profiles (class-id → π).
    let mut assign: FxHashMap<String, usize> = rs.sampled.z_map.clone();
    let mut profiles: FxHashMap<usize, Vec<f64>> = FxHashMap::default();
    for (c, p) in rs.sampled.profiles.iter().enumerate() {
        profiles.insert(c, p.clone());
    }
    if profiles.is_empty() {
        profiles.insert(0, rs.cfg.base_eqm.clone());
    }
    // Per-column coord keys + peel data (build_msa order); the columns are static across the sweep.
    let col_keys: Vec<String> = msa.iter().map(|col| column_coords_key(col, &canon)).collect();
    let col_data: Vec<(Vec<Node>, Vec<(Node, u8)>, Node)> = msa
        .iter()
        .map(|col| {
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
            (column_nodes, leaf_residues, sroot)
        })
        .collect();
    // Occupancy over columns (BTreeMap ⇒ ascending class-id iteration = the canonical candidate order).
    let mut occ: std::collections::BTreeMap<usize, i64> = std::collections::BTreeMap::new();
    for key in &col_keys {
        let c = assign.get(key).copied().unwrap_or(0);
        *occ.entry(c).or_insert(0) += 1;
    }
    // A prefels cache (a class's π is static once created ⇒ built once); scratch sized from any prefels.
    let mut prefels_cache: FxHashMap<usize, (crate::kernels::felsenstein::FelsensteinParams, ProbspaceBranchMatrices)> = FxHashMap::default();
    let seed_q = build_cat_class_q(&rs.cfg.base_eqm, rho.as_deref(), rs.cfg.normalize);
    let seed_pf = build_felsenstein_params(h, root, &seed_q, &rs.cfg.base_eqm, obs_table);
    let n_nodes = seed_pf.0.n_nodes;
    let mut scratch = FelsensteinProbspaceScratch::new(n_nodes, a);
    let mut next_id = profiles.keys().copied().max().unwrap_or(0) + 1;
    // PHASE 1 — the subsample filter over ALL columns FIRST (build_msa order), exactly as TS `ctx.msa.filter`.
    let swept: Vec<bool> = if rs.cfg.subsample >= 1.0 {
        vec![true; msa.len()]
    } else {
        (0..msa.len()).map(|_| rng.random() < rs.cfg.subsample).collect()
    };
    for i in 0..msa.len() {
        if !swept[i] {
            continue;
        }
        let key = &col_keys[i];
        let ci = assign.get(key).copied().unwrap_or(0);
        let remaining = occ.get(&ci).copied().unwrap_or(1) - 1;
        occ.insert(ci, remaining);
        let was_singleton = remaining == 0;
        let (nodes, residues, sroot) = &col_data[i];
        // Candidate weights: occupied classes (n_c·f_c) in ASCENDING class-id order.
        let mut log_w: Vec<f64> = Vec::new();
        let mut cand_id: Vec<Option<usize>> = Vec::new();
        let mut cand_pi: Vec<Vec<f64>> = Vec::new();
        let occ_asc: Vec<(usize, i64)> = occ.iter().map(|(&c, &n)| (c, n)).collect();
        for (c, n) in occ_asc {
            if n <= 0 {
                continue;
            }
            let pf = prefels_cache.entry(c).or_insert_with(|| {
                let q = build_cat_class_q(&profiles[&c], rho.as_deref(), rs.cfg.normalize);
                build_felsenstein_params(h, root, &q, &profiles[&c], obs_table)
            });
            let ll = column_log_prob_probspace(&pf.0, &pf.1, nodes, residues, *sroot, &mut scratch);
            log_w.push((n as f64).dln() + ll);
            cand_id.push(Some(c));
            cand_pi.push(profiles[&c].clone());
        }
        // Auxiliaries: reuse the vacated singleton's π as aux 1 (Neal-8), else all m fresh from G_0.
        let a_vec = vec![rs.prior.a_pi; a];
        let mut aux_pis: Vec<Vec<f64>> = Vec::new();
        if was_singleton {
            aux_pis.push(profiles[&ci].clone());
        }
        while aux_pis.len() < m {
            aux_pis.push(crate::kernels::block_gibbs::sample_dirichlet(&a_vec, rng));
        }
        for pi in &aux_pis {
            let q = build_cat_class_q(pi, rho.as_deref(), rs.cfg.normalize);
            let pf = build_felsenstein_params(h, root, &q, pi, obs_table);
            let ll = column_log_prob_probspace(&pf.0, &pf.1, nodes, residues, *sroot, &mut scratch);
            log_w.push((alpha_z / m as f64).dln() + ll);
            cand_id.push(None);
            cand_pi.push(pi.clone());
        }
        // Draw + commit.
        let k = draw_categorical_log(&log_w, rng);
        if was_singleton {
            occ.remove(&ci);
            profiles.remove(&ci);
            prefels_cache.remove(&ci);
        }
        match cand_id[k] {
            Some(c) => {
                assign.insert(key.clone(), c);
                *occ.entry(c).or_insert(0) += 1;
            }
            None => {
                let new_id = next_id;
                next_id += 1;
                profiles.insert(new_id, cand_pi[k].clone());
                occ.insert(new_id, 1);
                assign.insert(key.clone(), new_id);
            }
        }
    }
    // Renumber occupied classes to contiguous 0..K-1, ASCENDING old-id (content-derived ⇒ reproducible).
    let occupied: Vec<usize> = occ.iter().filter(|(_, &n)| n > 0).map(|(&c, _)| c).collect(); // BTreeMap ⇒ ascending
    let mut relabel: FxHashMap<usize, usize> = FxHashMap::default();
    for (idx, &c) in occupied.iter().enumerate() {
        relabel.insert(c, idx);
    }
    let mut new_z: FxHashMap<String, usize> = FxHashMap::default();
    for key in &col_keys {
        let c = assign.get(key).copied().unwrap_or(0);
        new_z.insert(key.clone(), *relabel.get(&c).unwrap());
    }
    let new_profiles: Vec<Vec<f64>> = occupied.iter().map(|c| profiles[c].clone()).collect();
    rs.sampled.z_map = new_z;
    rs.sampled.profiles = new_profiles;
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/cat-informed-profile.test.ts`.
//
// ✔ MEASURED 2026-12-01: `cat_profile_informed_occupancy` has **ZERO test callers** — its only two
// callers are the forward and reverse halves of move arm 117 in `state.rs`.  No test anywhere
// references that move code.
//
// ⚠ CORRECTED 2026-12-02: this comment used to open "`submodels/cat.rs` has no `#[cfg(test)]`
// module at all" — a claim it made from INSIDE one.  It was true when the module was the first in
// the file and went stale the moment it landed.  ⇒ a measurement about a FILE does not belong in a
// comment that is itself part of that file; the per-FUNCTION caller count above is the durable
// half and is what is kept.  (Debt register row F-5.)
//
// ⛔ **THE PROPERTY THAT MAKES THE MOVE DB-EXACT IS DETERMINISM, and it is the one with no obvious
// symptom.** The data-informed profile move proposes `π' ~ Dir(n(π))` and corrects with
// `logDir(π; n(π')) − logDir(π'; n(π))` — the REVERSE E-step. That correction is only a valid Hastings
// ratio if `n(·)` is a deterministic function of its arguments. If it drifted (an rng draw, a
// hash-order-dependent sum, a cached value from a previous call), the move would still produce
// plausible profiles and a plausible acceptance rate, while sampling the wrong stationary law.
//
// ⚠ SCOPE: the move ARM itself (arm 117, its rng budget and accept bookkeeping) is an inline `match`
// arm reachable only by driving a chain, and is NOT covered here. What is covered is the occupancy
// kernel the arm calls twice — forward and reverse — which is where the firewall lives.
// ============================================================================
#[cfg(test)]
mod cat_informed_occupancy_tests {
    use super::*;
    use crate::engine::{HistoryData, PairwiseData};

    /// A 3-leaf, 4-column DNA history. Column 0 is all-`A`, column 3 is all-`T` — two columns whose
    /// occupancy must be visibly different, so "responds to the data" is checkable.
    fn fixture() -> HistoryData {
        let ung: Vec<[usize; 2]> = (0..4).map(|i| [i, i]).collect();
        HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 3]],
            branch_length: vec![(0, 3, 0.2), (1, 3, 0.3), (2, 3, 0.25)],
            seq_len: vec![(0, 4), (1, 4), (2, 4), (3, 4)],
            seqs: vec![
                (0, vec![0, 1, 2, 3]),
                (1, vec![0, 2, 1, 3]),
                (2, vec![0, 1, 2, 3]),
            ],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 3, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 3, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 3, pairs: ung },
            ],
        }
    }

    fn occupancy(pi: &[f64], cols: &[usize], delta: f64) -> Vec<f64> {
        let d = fixture();
        let h = History::from_data(&d);
        let root = canonical_root(&h.tree);
        let dir = directed_topology(&h.tree, root);
        let post = crate::tree::postorder_from_dir(&dir, root);
        let msa = build_msa(&h, root, &dir, &post);
        cat_profile_informed_occupancy(&h, root, &msa, cols, pi, None, true, delta, &ObsTable::default())
    }

    /// **The firewall's premise: the occupancy is a DETERMINISTIC function of its arguments.**
    ///
    /// ⛔ Asserted BITWISE and across repeated calls. The Hastings correction recomputes the SAME
    /// E-step at the proposed profile, so a single differing bit between two evaluations at the same π
    /// would make the ratio wrong — silently, and in a way no acceptance-rate check would reveal.
    #[test]
    fn the_occupancy_is_bitwise_deterministic_which_is_what_makes_the_move_db_exact() {
        let pi = vec![0.3f64, 0.2, 0.25, 0.25];
        let cols = vec![0usize, 1, 2, 3];
        let first = occupancy(&pi, &cols, 1.0);
        for _ in 0..5 {
            let again = occupancy(&pi, &cols, 1.0);
            assert_eq!(first.len(), again.len());
            for (i, (a, b)) in first.iter().zip(again.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "occupancy[{i}] drifted between calls: {a} vs {b}");
            }
        }
        // ⛔ NON-VACUITY: the occupancy must be a REAL statistic, not a constant vector — otherwise
        //    "deterministic" is a statement about `vec![delta; a]`.
        assert_eq!(first.len(), 4);
        assert!(first.iter().all(|v| v.is_finite() && *v >= 1.0), "an entry is below the δ floor: {first:?}");
        // ⚠ The spread is measured on a SINGLE informative column, not on all four. ✔ Measured: over
        //    the fixture's four columns (A / C-G-C / G-C-G / T) the occupancy averages out to a spread
        //    of 0.031 — correctly, since those columns support different states. I asserted the
        //    pooled spread first and it failed against correct code. A non-vacuity check has to be
        //    taken where the quantity is actually informative.
        let one_col = occupancy(&pi, &[0], 1.0); // column 0 is all-A
        let spread = one_col.iter().cloned().fold(f64::MIN, f64::max)
            - one_col.iter().cloned().fold(f64::MAX, f64::min);
        assert!(spread > 0.1, "a single all-A column's occupancy is nearly flat ({spread}) — the data is not read");
    }

    /// **The MASS DECOMPOSITION — the assertion that separates the occupancy's two contributions.**
    ///
    /// ⛔⛔ Added because a perturbation did NOT bite: dropping the LEAF-OBSERVATION VOTES left both
    /// other tests green. The occupancy is a SUM of two additive terms — one vote per observed leaf
    /// residue (`1/|augs|` each, so exactly 1 for a non-degenerate residue) plus the π-weighted root
    /// posterior marginal, which is normalised and so contributes exactly 1 per column. Dropping
    /// either leaves the argmax and the π-response intact.
    ///
    /// ✔ MEASURED: one column of a 3-leaf history gives total mass **4.0** (= 3 + 1), two columns
    /// **8.0**. That total is what pins BOTH terms at once: drop the votes and it falls to 1 per
    /// column, drop the posterior and it falls to 3.
    #[test]
    fn the_occupancy_mass_is_exactly_one_vote_per_observed_leaf_plus_one_root_posterior() {
        let pi = vec![0.25f64; 4];
        let n_leaves = 3.0f64;
        for (cols, label) in [(vec![0usize], "one"), (vec![0, 1], "two"), (vec![0, 1, 2, 3], "four")] {
            let occ = occupancy(&pi, &cols, 0.0);
            let mass: f64 = occ.iter().sum();
            let want = cols.len() as f64 * (n_leaves + 1.0);
            assert!(
                (mass - want).abs() < 1e-12,
                "{label} column(s): occupancy mass {mass}, want {want} = n_cols·(leaf votes + root \
                 posterior) — one of the two additive contributions is missing or doubled"
            );
        }
        // ⛔ NON-VACUITY: the δ floor must be ADDITIVE on top of that, not folded into it.
        let with_delta: f64 = occupancy(&pi, &[0], 2.0).iter().sum();
        assert!(
            (with_delta - (n_leaves + 1.0) - 4.0 * 2.0).abs() < 1e-12,
            "δ is not added on top of the mass: {with_delta}"
        );
    }

    /// The occupancy must RESPOND to the data and to π — the two inputs the E-step is a function of.
    ///
    /// ⛔ A kernel that ignored the columns would make the "informed" move identical to the blind
    /// random walk it exists to replace: still DB-exact (the firewall guarantees that for ANY
    /// statistic) but with none of the mixing benefit that justifies its cost.
    #[test]
    fn the_occupancy_reads_both_the_columns_and_the_equilibrium() {
        let pi = vec![0.25f64; 4];
        // Column 0 is all-A (state 0); column 3 is all-T (state 3).
        let only_a = occupancy(&pi, &[0], 1.0);
        let only_t = occupancy(&pi, &[3], 1.0);
        assert_ne!(
            only_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            only_t.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "an all-A column and an all-T column give the SAME occupancy — the columns are not read"
        );
        // …and in the right direction: the all-A column must put its largest mass on A.
        let argmax = |v: &[f64]| (0..v.len()).max_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap()).unwrap();
        assert_eq!(argmax(&only_a), 0, "an all-A column's occupancy peaks at {:?}, not A", only_a);
        assert_eq!(argmax(&only_t), 3, "an all-T column's occupancy peaks at {:?}, not T", only_t);

        // RESPONDS TO π: the root posterior marginal is π-weighted, so a skewed equilibrium must move
        // the occupancy even on the same columns.
        let skewed = vec![0.7f64, 0.1, 0.1, 0.1];
        let at_skewed = occupancy(&skewed, &[1, 2], 1.0);
        let at_flat = occupancy(&pi, &[1, 2], 1.0);
        let moved = (0..4).map(|i| (at_skewed[i] - at_flat[i]).abs()).fold(0.0f64, f64::max);
        assert!(moved > 1e-6, "π does not reach the occupancy (worst Δ {moved}) — the E-step is not at π");

        // The δ pseudocount is a FLOOR on every entry, including states no column supports.
        for &delta in &[0.5f64, 2.0] {
            let occ = occupancy(&pi, &[0], delta);
            assert!(occ.iter().all(|v| *v >= delta - 1e-12), "δ={delta}: an entry fell below the floor: {occ:?}");
            // …and raising δ must raise every entry by exactly that amount.
            let base = occupancy(&pi, &[0], 0.0);
            for i in 0..4 {
                assert!(
                    (occ[i] - base[i] - delta).abs() < 1e-12,
                    "δ={delta}: entry {i} moved by {} , not by δ",
                    occ[i] - base[i]
                );
            }
        }

        // ⛔ NON-VACUITY: more columns must give more total mass — the occupancy ACCUMULATES.
        let one: f64 = occupancy(&pi, &[0], 0.0).iter().sum();
        let four: f64 = occupancy(&pi, &[0, 1, 2, 3], 0.0).iter().sum();
        assert!(four > one * 2.0, "four columns ({four}) did not accumulate over one ({one})");
    }

    // ========================================================================
    // ★★ W12 port of `ts/__tests__/cat-repair.test.ts` — the moving-alignment BORN-COLUMN repair
    // (`\secref{cat-moving-align}`).
    // ========================================================================

    fn cat_fixture(n_cols: usize) -> HistoryData {
        let ung: Vec<[usize; 2]> = (0..n_cols).map(|i| [i, i]).collect();
        HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 3]],
            branch_length: vec![(0, 3, 0.3), (1, 3, 0.5), (2, 3, 0.7)],
            seq_len: (0..4).map(|k| (k as Node, n_cols)).collect(),
            seqs: (0..3).map(|k| (k as Node, (0..n_cols).map(|c| ((c + k as usize) % 4) as u32).collect())).collect(),
            pairwise: vec![
                PairwiseData { lo: 0, hi: 3, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 3, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 3, pairs: ung },
            ],
        }
    }

    fn cat_resident(h: &History, classes: &[usize]) -> CatResident {
        let keys = cat_coord_keys(h, None);
        assert_eq!(keys.len(), classes.len(), "one class per column");
        let z_map: FxHashMap<String, usize> = keys.into_iter().zip(classes.iter().copied()).collect();
        let k = classes.iter().copied().max().unwrap() + 1;
        let profiles: Vec<Vec<f64>> = (0..k)
            .map(|c| {
                let mut v: Vec<f64> = (0..4).map(|i| 1.0 + ((i + c) % 4) as f64).collect();
                let s: f64 = v.iter().sum();
                for x in v.iter_mut() { *x /= s; }
                v
            })
            .collect();
        CatResident {
            sampled: CatSampled { z_map: z_map, profiles: profiles, alpha_z: 1.0, rho: None },
            prior: CatPrior { a_pi: 1.0, alpha_shape: 1.0, alpha_rate: 1.0, a_rho: 1.0 },
            cfg: CatCfg { base_eqm: vec![0.25; 4], normalize: true, leaf_names: None, aux_classes: 3, subsample: 1.0, profile_kappa: 50.0, rho_kappa: 50.0, slice_width: 1.0, w_reassign: 0.0, w_alpha: 0.0, w_profile: 0.0, w_rho: 0.0, w_profile_informed: 0.0, profile_informed_conc: 1.0 },
        }
    }

    /// **AN UNCHANGED HISTORY IS A NO-OP: nothing is born, nothing dies, and the Hastings correction
    /// is exactly zero.**
    ///
    /// ⛔ This is the identity the whole repair rests on. The move fires `onHistoryProposed` on EVERY
    /// realign, including the many that do not change the column set — and in that case the repair
    /// must contribute nothing at all to the acceptance ratio, or every ordinary realign would be
    /// mis-weighted. ⚠ Asserted on the BITS for the two likelihoods, because `l_cat_new − l_cat_old`
    /// enters the accept directly.
    #[test]
    fn an_unchanged_history_makes_the_cat_repair_a_no_op() {
        let d = cat_fixture(4);
        let h = History::from_data(&d);
        let rs = cat_resident(&h, &[0, 1, 0, 1]);
        let mut rng = MersenneTwister::new(7);
        let out = cat_column_changing_repair(&h, &rs, &h, &mut rng, &ObsTable::default());

        assert_eq!(out.l_cat_new.to_bits(), out.l_cat_old.to_bits(), "an unchanged history moved the CAT logL");
        assert_eq!(out.repair_ratio.to_bits(), 0.0f64.to_bits(), "repair_ratio = {} on an unchanged history", out.repair_ratio);
        assert_eq!(out.fwd_draws.to_bits(), 0.0f64.to_bits(), "a column was born on an unchanged history");
        assert_eq!(out.rev_draws.to_bits(), 0.0f64.to_bits(), "a column died on an unchanged history");

        // Every column keeps its class, up to the contiguous relabelling.
        assert_eq!(out.new_z_map.len(), rs.sampled.z_map.len(), "the z-map changed size");
        let mut relabel: FxHashMap<usize, usize> = FxHashMap::default();
        for (key, &old_c) in rs.sampled.z_map.iter() {
            let new_c = *out.new_z_map.get(key).expect("a column lost its entry");
            match relabel.get(&old_c) {
                Some(&m) => assert_eq!(m, new_c, "class {old_c} mapped to two different new ids"),
                None => { relabel.insert(old_c, new_c); }
            }
        }
        assert_eq!(relabel.len(), 2, "the two classes collapsed to {}", relabel.len());
        // ⛔ NON-VACUITY: the likelihood must be a REAL number that depends on the classes, or the
        //    bitwise equality is about two copies of a constant.
        assert!(out.l_cat_new.is_finite() && out.l_cat_new < 0.0, "l_cat = {}", out.l_cat_new);
        let single = cat_column_changing_repair(&h, &cat_resident(&h, &[0, 0, 0, 0]), &h, &mut MersenneTwister::new(7), &ObsTable::default());
        assert!((single.l_cat_new - out.l_cat_new).abs() > 1e-6, "the CAT logL does not depend on the class assignment");
    }

    /// **A BORN column is seated and PAYS a forward draw; a DESTROYED one is refunded.**
    ///
    /// ⛔ The asymmetry is the Hastings correction: a born column draws its class from the CRP prior
    /// predictive (and, if it opens a NEW class, a profile from `G₀`), and the reverse move would have
    /// to un-draw it. `fwd_draws`/`rev_draws` are those two densities, and if either were dropped the
    /// move would be biased toward (or against) column-creating realigns — silently, since both
    /// histories remain perfectly valid.
    ///
    /// ⚠ `repair_ratio` must then be NON-zero: it is what cancels the runner's own Ewens prior delta,
    /// so a zero there means the CRP term is being counted twice.
    #[test]
    fn a_changed_column_set_pays_a_forward_draw_and_moves_the_repair_ratio() {
        let h = History::from_data(&cat_fixture(4));
        let h_prime = History::from_data(&cat_fixture(5)); // one more column ⇒ new coord keys
        let rs = cat_resident(&h, &[0, 1, 0, 1]);

        let old_keys: FxHashSet<String> = cat_coord_keys(&h, None).into_iter().collect();
        let new_keys: FxHashSet<String> = cat_coord_keys(&h_prime, None).into_iter().collect();
        // ⛔ NON-VACUITY on the FIXTURE: a column must genuinely be BORN, or the test is the no-op case
        //    under another name.
        // ⚠ ONE DIRECTION ONLY, measured: appending a column leaves every existing coord key intact,
        //   so this fixture has BIRTHS and no deaths. The reverse direction (below) is what exercises
        //   the refund, and the two are asserted separately rather than pretending one fixture does
        //   both.
        assert!(new_keys.difference(&old_keys).count() > 0, "no column was born");
        assert_eq!(old_keys.difference(&new_keys).count(), 0, "this fixture was expected to be births-only");

        let mut rng = MersenneTwister::new(21);
        let out = cat_column_changing_repair(&h, &rs, &h_prime, &mut rng, &ObsTable::default());
        assert_eq!(out.new_z_map.len(), new_keys.len(), "the new z-map does not cover the new columns");
        for key in &new_keys {
            assert!(out.new_z_map.contains_key(key), "a born column was not seated");
        }
        assert!(out.l_cat_new.is_finite() && out.l_cat_old.is_finite(), "{} {}", out.l_cat_new, out.l_cat_old);
        assert!(out.repair_ratio.is_finite(), "repair_ratio = {}", out.repair_ratio);
        assert!(
            out.repair_ratio != 0.0,
            "a changed column set left repair_ratio at 0 — the CRP term is not cancelling the Ewens delta"
        );
        // ⚠ These are log-densities of CONTINUOUS Dirichlet draws, so they are NOT bounded above by 0
        //   — ✔ measured, a closing class's reverse draw is +1.79 here. Asserting `<= 0` (my first
        //   version) confuses a density with a probability.
        assert!(out.fwd_draws.is_finite() && out.rev_draws.is_finite(), "{} {}", out.fwd_draws, out.rev_draws);

        // ★ DETERMINISM at a fixed seed — the repair runs on the forked CHILD rng mid-move, so a
        //   non-reproducible seating would desynchronise the accept draw that follows it.
        let again = cat_column_changing_repair(&h, &rs, &h_prime, &mut MersenneTwister::new(21), &ObsTable::default());
        assert_eq!(again.l_cat_new.to_bits(), out.l_cat_new.to_bits(), "the repair is not reproducible at a fixed seed");
        assert_eq!(again.repair_ratio.to_bits(), out.repair_ratio.to_bits(), "repair_ratio is not reproducible");

        // ★ THE REVERSE DIRECTION — columns DESTROYED, which is where the refund lives.
        let rs5 = cat_resident(&h_prime, &[0, 1, 0, 1, 2]);
        let back = cat_column_changing_repair(&h_prime, &rs5, &h, &mut MersenneTwister::new(21), &ObsTable::default());
        assert_eq!(back.new_z_map.len(), old_keys.len(), "the shrunken z-map does not cover the surviving columns");
        assert!(back.l_cat_new.is_finite() && back.repair_ratio.is_finite());
        assert!(back.repair_ratio != 0.0, "a destroyed column left repair_ratio at 0");
        // ⛔ Class 2 was carried by the dying column ALONE, so it CLOSES — and a closing class owes a
        //    reverse profile draw. That is the term a dropped refund would zero.
        assert!(back.rev_draws != 0.0, "a closing class paid no reverse draw");
        assert!(back.rev_draws.is_finite(), "rev_draws = {}", back.rev_draws);
        assert!(back.new_profiles.len() < rs5.sampled.profiles.len(), "the closed class was not removed");
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/cat.test.ts` — the CAT class GENERATOR, the prior's ASSEMBLY, and
// the slice sampler.
//
// ✔ MEASURED by grepping for test callers of each subject, not read off the census row:
//   · `build_cat_class_q` (:19) — ZERO direct test callers.  It is reached indirectly by
//     `cat_informed_occupancy_tests` below, but nothing there asserts a property OF THE GENERATOR:
//     a transposed, un-normalised, or wrong-exchangeability Q is still deterministic, still responds
//     to π, and still gives a finite logL.
//   · `cat_log_prior` (:305) — ZERO test callers (only `state.rs` arms 78/79).
//   · `slice_sample` (:289) — ZERO test callers (three inline `match` arms, no test).
//   · `crp_log_density` — DELIBERATELY NOT re-tested here; it already has a caller-side assertion in
//     `submodels/tkfdp.rs mod cluster_codec_tests`.  What is tested is how `cat_log_prior` USES it.
// ============================================================================
#[cfg(test)]
mod cat_generator_and_prior_tests {
    use super::*;

    /// A NON-UNIFORM 4-state equilibrium.
    ///
    /// ⛔ Every entry distinct.  A uniform π makes the F81 generator SYMMETRIC (`Q_ij = Q_ji`),
    /// which hides a transposed index in BOTH the `Q_ij ∝ π_j` pin and the reversibility pin — the
    /// two assertions this module exists for.
    fn pi4() -> Vec<f64> {
        vec![0.4, 0.3, 0.2, 0.1]
    }

    /// **The F81/Poisson class generator satisfies `Q_ij = c·π_j` for every `i ≠ j` with ONE shared
    /// constant — the signature that distinguishes F81 from a general GTR.**
    ///
    /// ★ Entrywise, so it catches a TRANSPOSE: with a non-uniform π, `Q_ji = c·π_i ≠ c·π_j`.  ⛔ And
    /// `c` is recovered from the matrix and required to be the SAME for all 12 off-diagonals rather
    /// than compared to a recomputed value — so the test states the STRUCTURE, not the formula.
    #[test]
    fn the_f81_class_generator_is_proportional_to_the_target_frequency() {
        let pi = pi4();
        let a = pi.len();
        let q = build_cat_class_q(&pi, None, true);
        let c0 = q[1] / pi[1];
        assert!(c0 > 0.0, "the recovered F81 constant is {c0}");
        for i in 0..a {
            for j in 0..a {
                if i == j {
                    continue;
                }
                let c = q[i * a + j] / pi[j];
                assert!(
                    (c - c0).abs() < 1e-12 * c0,
                    "Q[{i}][{j}]/π_{j} = {c} against the shared constant {c0} — not an F81 generator"
                );
            }
            let row: f64 = (0..a).map(|j| q[i * a + j]).sum();
            assert!(row.abs() < 1e-12, "row {i} sums to {row}, not 0");
        }
        // Reversibility and the UNIT EXPECTED RATE, the latter assembled from the OFF-DIAGONALS.
        // ⛔ Reading `−Q_ii` instead would make rows-sum-zero and unit-rate the same identity twice,
        //    since production DEFINES the diagonal as the negated off-diagonal row sum.
        for i in 0..a {
            for j in 0..a {
                if i != j {
                    let (l, r) = (pi[i] * q[i * a + j], pi[j] * q[j * a + i]);
                    assert!((l - r).abs() < 1e-12 * l.max(1e-300), "detailed balance fails at ({i},{j})");
                }
            }
        }
        let rate: f64 = (0..a).map(|i| pi[i] * (0..a).filter(|&j| j != i).map(|j| q[i * a + j]).sum::<f64>()).sum();
        assert!((rate - 1.0).abs() < 1e-12, "the expected rate is {rate}, not 1");
    }

    /// **CAT-GTR with a NON-UNIFORM ρ is a genuinely different generator from CAT-Poisson.**
    ///
    /// ⛔⛔ The obvious reduction — "a uniform shared ρ collapses CAT-GTR onto CAT-Poisson" — is
    /// VACUOUS BY CONSTRUCTION and is deliberately NOT asserted: `build_cat_class_q`'s `None` arm
    /// literally builds `exch = vec![1.0; a(a−1)/2]` and calls the SAME `build_gtr_q`, so the two
    /// paths are the same code with the same input.  (Found by the adversarial critique of a
    /// parallel draft that had shipped exactly that test.)  ⇒ what IS informative is the opposite:
    /// a non-uniform ρ must BREAK the F81 proportionality.
    #[test]
    fn a_non_uniform_shared_rho_breaks_the_f81_proportionality() {
        let pi = pi4();
        let a = pi.len();
        let rho = vec![0.11, 0.29, 0.53, 0.71, 1.13, 1.97];
        let q = build_cat_class_q(&pi, Some(&rho), true);
        let poisson = build_cat_class_q(&pi, None, true);

        let mut ratios: Vec<f64> = Vec::new();
        for i in 0..a {
            for j in 0..a {
                if i != j {
                    ratios.push(q[i * a + j] / pi[j]);
                }
            }
        }
        let (lo, hi) = (
            ratios.iter().cloned().fold(f64::INFINITY, f64::min),
            ratios.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        );
        assert!(hi / lo > 2.0, "the CAT-GTR ratios span only {}× — ρ is barely read", hi / lo);
        // ...while it REMAINS reversible and unit-rate.
        for i in 0..a {
            for j in 0..a {
                if i != j {
                    let (l, r) = (pi[i] * q[i * a + j], pi[j] * q[j * a + i]);
                    assert!((l - r).abs() < 1e-12 * l.max(1e-300), "CAT-GTR detailed balance fails at ({i},{j})");
                }
            }
        }
        let rate: f64 = (0..a).map(|i| pi[i] * (0..a).filter(|&j| j != i).map(|j| q[i * a + j]).sum::<f64>()).sum();
        assert!((rate - 1.0).abs() < 1e-12, "the CAT-GTR expected rate is {rate}");
        // ⛔ NON-VACUITY: it must actually DIFFER from the Poisson generator.
        let moved = (0..a * a).filter(|&k| (q[k] - poisson[k]).abs() > 1e-9).count();
        assert!(moved >= 8, "only {moved} entries differ from CAT-Poisson");
    }

    /// **`slice_sample` returns a point INSIDE the slice, and it MOVES.**
    ///
    /// ★ The defining property of a slice sampler, checkable without a target: the returned `x₁`
    /// must satisfy `g(x₁) ≥ g(x₀) − Exp(1)` for the SAME exponential draw — which the harness
    /// cannot observe, so the weaker checkable form is `g(x₁) > −∞` and `x₁` within the stepped-out
    /// bracket.  ⚠ What IS strong is the acceptance region: on a UNIMODAL `g`, every returned point
    /// must have `g(x₁) ≥ g` evaluated at the worse of the two bracket ends.
    ///
    /// ⛔ And it must MOVE: a sampler that always returned `x₀` would satisfy every slice condition
    /// perfectly (the `for _ in 0..200` fallback does exactly that on failure), so the floor is on
    /// the number of DISTINCT returns.
    #[test]
    fn the_slice_sampler_stays_in_support_and_moves() {
        // A smooth unimodal log-density: standard normal, log-scale.
        let g = |x: f64| -0.5 * x * x;
        let mut rng = MersenneTwister::new(2026);
        let mut seen: Vec<u64> = Vec::new();
        let mut sum = 0.0f64;
        let n = 4000usize;
        let mut x = 0.0f64;
        for _ in 0..n {
            x = slice_sample(&g, x, 1.0, 50, &mut rng);
            assert!(x.is_finite(), "the slice sampler returned {x}");
            assert!(x.abs() < 12.0, "the slice sampler escaped to {x} on a standard normal");
            seen.push(x.to_bits());
            sum += x;
        }
        seen.sort_unstable();
        seen.dedup();
        assert!(seen.len() > n / 2, "only {} distinct draws in {n} — the sampler is sticking", seen.len());
        // ⚠ A WEAK distributional check with a DERIVED tolerance: the sample mean of n standard
        //   normals has s.e. 1/√n, and slice sampling is autocorrelated, so the floor is 10 s.e.
        //   It would not detect a subtly wrong kernel; it WOULD detect one centred somewhere else.
        let se = 1.0 / (n as f64).sqrt();
        assert!((sum / n as f64).abs() < 10.0 * se, "the slice-sampled mean is {}", sum / n as f64);
    }
}

/// ★★ **W5-25 — `_stat_db_cat_informed_profile`: the DATA-INFORMED CAT profile move.**
///
/// ⛔⛔ **This is the DB-critical cell of the CAT family.**  The move proposes a class equilibrium
/// FROM THE DATA — `π' ~ Dir(n(π))`, where `n(π)` is an expected-occupancy pseudo-count computed by
/// an E-step at the CURRENT π — and its correctness rests entirely on the REVERSE-E-STEP FIREWALL:
/// the occupancy is a DETERMINISTIC function of π, so the Hastings ratio recomputes the same E-step
/// at the PROPOSED π'.  That makes detailed balance hold for ANY occupancy statistic; a bad one
/// only mixes badly.  ⇒ what must be tested is that the firewall is actually WIRED, and a recovery
/// gate against an exact posterior is what shows it.
///
/// ★ The reference is a DETERMINISTIC, NOISE-FREE quadrature over a uniform simplex LATTICE: every
/// interior point `π = (i,j,k,l)/G` weighted by `Dir(π; a_π)·Π_c ColumnLogProb(col | F81(π))`.  No
/// Monte Carlo on the reference side at all, which is the strongest shape available.
#[cfg(test)]
mod informed_profile_recovery_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};

    const A: usize = 4;
    const A_PI: f64 = 1.0;
    /// Lattice resolution: `C(G+3, 3)` points, each a 4-state generator build plus a per-column
    /// peel — cheap because the alphabet is DNA.
    ///
    /// ⛔⛔ **G MUST BE A MULTIPLE OF THE MARGINAL'S BIN COUNT, and that is a REFERENCE artifact I
    /// walked into.**  At G = 48 with 10 bins the lattice spacing (1/48) does not divide the bin
    /// width (1/10), so successive bins contain 4 or 5 admissible values of `i` — a SAWTOOTH in the
    /// reference histogram that the continuous chain cannot reproduce.  ✔ MEASURED: the per-
    /// component means agreed to 0.0065 (tolerance 0.02) while the binned TV read **0.0539** against
    /// a 0.05 bound — a failure produced by the reference's discretisation, not by the sampler.
    /// ⇒ the mesh must put a WHOLE number of lattice rows in each bin.
    ///
    /// ⛔⛔ **The quantity that must divide is `G + A/2`, NOT `G`** — and that is a correction made
    /// when W5-27 measured this lattice's accuracy.  The rule below is the MIDPOINT-CELL rule, whose
    /// points are `(i_k + ½)/(G + A/2)`, so the effective denominator is `G + 2` here.  ⇒ `G = 48`
    /// gives a denominator of 50 and exactly 5 rows per bin, which is the property `G = 50` used to
    /// supply under the old interior lattice.
    const G: usize = 48;
    const BINS: usize = 10;

    /// 4 taxa × 10 DNA columns, strongly SKEWED toward A and G so the posterior profile is far from
    /// uniform.  ⛔ A near-uniform posterior would be indistinguishable from the Dir(1) BASE
    /// MEASURE, and the cell would pass against a move that ignored the data entirely — which is
    /// precisely the failure its firewall is supposed to make impossible.
    fn data() -> HistoryData {
        let m: Vec<[usize; 2]> = (0..10).map(|i| [i, i]).collect();
        let rows: [[u32; 10]; 4] = [
            [0, 0, 2, 0, 2, 0, 0, 2, 0, 2],
            [0, 2, 2, 0, 2, 0, 1, 2, 0, 2],
            [0, 0, 2, 3, 2, 0, 0, 2, 0, 0],
            [2, 0, 2, 0, 2, 0, 0, 2, 2, 2],
        ];
        HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![(0, 4, 0.25), (1, 4, 0.30), (2, 5, 0.22), (3, 5, 0.35), (4, 6, 0.18), (5, 6, 0.28)],
            seq_len: (0..7).map(|k| (k, 10)).collect(),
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

    /// `log Dir(π; a_π·1) + Σ_c ColumnLogProb(col | F81(π))` — the exact log posterior up to a
    /// constant, using the SAME class-generator builder the move does.
    fn log_post(pi: &[f64]) -> f64 {
        if pi.iter().any(|&x| !(x > 0.0)) {
            return f64::NEG_INFINITY;
        }
        let q = build_cat_class_q(pi, None, true);
        let d = data();
        let h = crate::engine::History::from_data(&d);
        let lp = crate::engine::log_sub_history_mix(
            &h, &q, pi, crate::engine::MixtureCfg::trivial(), &crate::engine::ObsTable::default(),
        );
        lp + crate::kernels::block_gibbs::log_dirichlet_density(pi, &vec![A_PI; A])
    }

    /// The MIDPOINT-CELL simplex lattice — each cell `{i_k ≥ 0, Σ i_k = G}` contributes its
    /// centroid `(i_k + ½)/(G + A/2)` — with its posterior weights normalised.
    ///
    /// ⛔⛔ **This was an INTERIOR lattice (`i_k ≥ 1`, points `i_k/G`) until W5-27 measured its
    /// accuracy, and the interior rule is FIRST-ORDER.**  Dropping every point with a zero
    /// component omits a boundary shell of measure `O(1/G)`, and this fixture's posterior sits
    /// NEAR that boundary (two of the four components are small), so the omission biases the
    /// answer.  ✔ MEASURED on this very fixture: interior `G = 50` gives per-component means
    /// `[0.45353, 0.07449, 0.39749, 0.07449]` against the converged `[0.45526, 0.07285, 0.39904,
    /// 0.07285]` — a bias of `~0.0017` per component.  That is an order of magnitude inside this
    /// cell's `0.02` tolerance, so it never showed up as a failure; it is fixed because a reference
    /// whose error is first-order and unmeasured cannot be relied on by the NEXT cell that copies
    /// it.  ⇒ the midpoint rule covers the whole simplex, keeps every point strictly interior (so
    /// the degenerate-generator concern that motivated the exclusion still cannot arise), and is
    /// second-order.
    fn lattice() -> (Vec<[f64; A]>, Vec<f64>) {
        let mut pts: Vec<[f64; A]> = Vec::new();
        let mut lw: Vec<f64> = Vec::new();
        let g = G as f64 + A as f64 * 0.5;
        for i in 0..=G {
            for j in 0..=(G - i) {
                for k in 0..=(G - i - j) {
                    let l = G - i - j - k;
                    let p = [
                        (i as f64 + 0.5) / g,
                        (j as f64 + 0.5) / g,
                        (k as f64 + 0.5) / g,
                        (l as f64 + 0.5) / g,
                    ];
                    lw.push(log_post(&p));
                    pts.push(p);
                }
            }
        }
        assert!(!pts.is_empty(), "the lattice is empty");
        let mx = lw.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        assert!(mx.is_finite(), "every lattice weight is non-finite");
        let w: Vec<f64> = lw.iter().map(|x| (x - mx).exp()).collect();
        let z: f64 = w.iter().sum();
        (pts, w.into_iter().map(|x| x / z).collect())
    }

    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_informed_profile_move_samples_its_own_posterior() {
        let (pts, w) = lattice();
        let mut want = [0.0f64; A];
        for (p, &wt) in pts.iter().zip(&w) {
            for a in 0..A {
                want[a] += p[a] * wt;
            }
        }
        // ⛔ NON-DEGENERACY: the posterior must be far from the uniform 1/A, or a move that ignored
        //    the data would match it.
        let skew = want.iter().map(|x| (x - 0.25).abs()).fold(0.0f64, f64::max);
        assert!(
            skew > 0.10,
            "the reference profile is nearly UNIFORM ({want:?}) — a move that ignored the data \
             entirely would reproduce it, so this fixture cannot test the E-step at all"
        );

        let base_eqm = vec![0.25; A];
        let mut q = vec![0.0f64; A * A];
        for i in 0..A { for j in 0..A { q[i * A + j] = if i == j { -1.0 } else { 1.0 / 3.0 }; } }
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.05; c.mu = 0.06; c.r = 0.4;
        c.seed = 20270130; c.n = 200_000; c.scale_bound = 0.3;
        c.max_internal_seq_len_ratio = 2.0;
        c.band_width = f64::INFINITY; c.max_seq_length = f64::INFINITY; c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY; c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0; c.temperature_sub = 1.0; c.temperature_indel = 1.0;
        c.subtree_expansion_prob = 0.5; c.reattach_attach_beta = 0.1;
        c.record_trace = true; c.thinning = 10;
        c.cat = Some(crate::engine::CatWire {
            z_map: Vec::new(),
            // ⛔ ONE class, and every column in it: the DP must NOT move, or the posterior being
            //    compared is a mixture over partitions rather than the single-class profile law.
            //
            // ⛔⛔ **SEEDED NEAR THE POSTERIOR, and that is REQUIRED rather than convenient.**  This
            //     move is an INDEPENDENCE sampler: it proposes `π' ~ Dir(n(π))` centred on the data,
            //     so from a far-away current point the REVERSE density `q(π|π')` is minuscule and the
            //     Hastings ratio kills every proposal.  ✔ MEASURED from a UNIFORM start: the
            //     occupancy is correct ([26.6, 2.2, 23.0, 2.2] — the E-step plainly sees the data),
            //     yet all 150 000 proposals have `logHR ∈ [−17.0, −7.6]`, median **−15.6**, and
            //     ZERO are accepted.  That is arithmetically consistent, not a defect: `e^−15.6 ×
            //     150 000 ≈ 0.03` expected accepts.
            //     ⚠ It IS a real mixing property of the shipped move — it cannot FIND the mode from
            //     a cold start, only sample well once near it — recorded here rather than hidden by
            //     the seed that works around it.
            //     ★ The seed is a MIXING choice with no effect on the stationary law, which is what
            //     this cell measures; the `assert_recovers`-style comparison below would fail if the
            //     seed biased the answer.
            profiles: vec![vec![0.45, 0.05, 0.45, 0.05]],
            alpha_z: 1.0,
            rho: Vec::new(),
            base_eqm,
            a_pi: A_PI,
            alpha_shape: 2.0,
            alpha_rate: 2.0,
            a_rho: 1.0,
            normalize: true,
            leaf_names: Vec::new(),
            aux_classes: 1,
            subsample: 1.0,
            profile_kappa: 100.0,
            rho_kappa: 100.0,
            slice_width: 1.0,
            w_reassign: 0.0,
            w_alpha: 0.0,
            w_profile: 0.0,
            w_rho: 0.0,
            // ★ The informed move ALONE — the whole point is that it samples the right law on its own.
            w_profile_informed: 1.0,
            profile_informed_conc: None,
        });
        let out = run_mcmc_native(&data(), &q, &vec![0.25; A], c);

        let pick = |name: &str| -> Vec<f64> {
            let i = out.scalar_param_names.iter().position(|n| n == name)
                .unwrap_or_else(|| panic!("no {name} in the scalar-param schema"));
            out.sampled_scalar_params.iter().map(|row| row[i]).collect()
        };
        let cols: Vec<Vec<f64>> = (0..A).map(|a| pick(&format!("cat.p0_{a}"))).collect();
        let accepted = out.trace.iter().filter(|r| r.accepted).count();
        assert!(
            accepted > 2_000,
            "only {accepted} accepted moves — the informed proposal is not firing"
        );
        let n = cols[0].len() as f64;
        let got: Vec<f64> = cols.iter().map(|v| v.iter().sum::<f64>() / n).collect();
        println!(
            "CAT informed profile: chain {:?} | lattice {:?} ({} points)",
            got.iter().map(|x| (x * 1e4).round() / 1e4).collect::<Vec<_>>(),
            want.iter().map(|x| (x * 1e4).round() / 1e4).collect::<Vec<_>>(),
            pts.len()
        );
        for a in 0..A {
            assert!(
                (got[a] - want[a]).abs() < 0.02,
                "component {a}: chain {:.4}, lattice {:.4} — the informed move is not sampling the \
                 exact profile posterior, which is what the reverse-E-step firewall guarantees",
                got[a], want[a]
            );
        }

        // A 10-bin marginal on π[0], so the cell checks the SHAPE and not only the mean.
        let bins = BINS;
        // ⛔ The quantity that must divide is the midpoint rule's DENOMINATOR `G + A/2`, not `G` —
        //    see the note on `G`.  ✔ This guard fired on its own when the lattice moved from the
        //    interior rule to the midpoint rule, which is exactly what it exists for.
        assert_eq!(
            (G + A / 2) % bins,
            0,
            "the lattice must align to the bins — see the note on G"
        );
        let mut href = vec![0.0f64; bins];
        for (p, &wt) in pts.iter().zip(&w) {
            href[((p[0] * bins as f64) as usize).min(bins - 1)] += wt;
        }
        let mut hch = vec![0.0f64; bins];
        for &x in &cols[0] {
            hch[((x * bins as f64) as usize).min(bins - 1)] += 1.0 / n;
        }
        let tv: f64 = 0.5 * href.iter().zip(&hch).map(|(a, b)| (a - b).abs()).sum::<f64>();
        println!("CAT informed profile: π[0] marginal TV {tv:.4}");
        assert!(tv < 0.05, "π[0] marginal TV {tv:.4} ≥ 0.05 — the mean can agree while the shape does not");
    }
}

/// ★★ **W5-27 — `_stat_cat_db`: the CAT DP sampler against a CLOSED-FORM partition posterior.**
///
/// With exactly TWO columns the Ewens prefactor cancels between the two partitions, so the CRP
/// contributes only its `1 : α` ratio and the posterior is a closed form in three integrals against
/// the base measure `G₀ = Dir(a_π·1)`:
///
/// ```text
///   P(same) = E[f₀f₁] / ( E[f₀f₁] + α·E[f₀]·E[f₁] )
/// ```
///
/// ⛔ The three integrals are taken by the SAME deterministic simplex lattice as W5-25, **not by
/// Monte Carlo as the reference suite does**: `Dir(1,…,1)` IS the uniform measure on the simplex,
/// so a lattice average is the integral and the reference carries NO sampling noise of its own.  A
/// Monte-Carlo reference would put error on both sides of the comparison and the cell could not
/// attribute a gap.
///
/// ⚠ The lattice's own DISCRETISATION error is the remaining candidate explanation for a gap, and
/// it is ruled out IN THE CELL by re-deriving at a coarser mesh rather than asserted in prose.
#[cfg(test)]
mod dp_partition_recovery_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};

    const A: usize = 4;
    const A_PI: f64 = 1.0;
    /// Lattice resolution for the three base-measure integrals.
    const G: usize = 40;
    /// ⚠ α is a CONSTANT of the cell, not a sampled quantity: the closed form above CONDITIONS on
    /// it, so the chain must hold it fixed (`w_alpha = 0`) or it would be compared against the
    /// wrong reference.
    const ALPHA_Z: f64 = 2.0;

    /// 3 taxa × 2 deliberately DISSIMILAR DNA columns on a star tree.
    ///
    /// ⛔ The dissimilarity is what makes the cell informative: column 0 is CONSERVED (all A) and
    /// column 1 is fully DIVERGENT (C/G/T), so the two prefer different equilibrium profiles and
    /// the data pushes P(same) well below the prior's.  With two similar columns the posterior
    /// would sit at the CRP prior and the cell would test nothing but the Ewens ratio.
    const ROWS: [[u32; 2]; 3] = [[0, 1], [0, 2], [0, 3]];
    const EDGES: [[u32; 2]; 3] = [[0, 3], [1, 3], [2, 3]];
    const BL: [(u32, u32, f64); 3] = [(0, 3, 0.35), (1, 3, 0.35), (2, 3, 0.35)];

    fn data() -> HistoryData {
        let m: Vec<[usize; 2]> = vec![[0, 0], [1, 1]];
        HistoryData {
            edges: EDGES.iter().map(|e| *e).collect(),
            branch_length: BL.to_vec(),
            seq_len: (0..4).map(|k| (k, 2)).collect(),
            seqs: (0..3).map(|i| (i as u32, ROWS[i as usize].to_vec())).collect(),
            pairwise: (0..3)
                .map(|i| PairwiseData { lo: i as u32, hi: 3, pairs: m.clone() })
                .collect(),
        }
    }

    /// The same fixture restricted to ONE column, so a per-column likelihood is an ordinary peel.
    fn one_col(col: usize) -> HistoryData {
        let m: Vec<[usize; 2]> = vec![[0, 0]];
        HistoryData {
            edges: EDGES.iter().map(|e| *e).collect(),
            branch_length: BL.to_vec(),
            seq_len: (0..4).map(|k| (k, 1)).collect(),
            seqs: (0..3).map(|i| (i as u32, vec![ROWS[i as usize][col]])).collect(),
            pairwise: (0..3)
                .map(|i| PairwiseData { lo: i as u32, hi: 3, pairs: m.clone() })
                .collect(),
        }
    }

    /// `(log f₀(π), log f₁(π))` — each column's likelihood under the F81 generator built from `π`
    /// by the SAME builder the move uses, so the reference cannot drift from the model.
    fn per_column_lik(pi: &[f64]) -> (f64, f64) {
        let q = build_cat_class_q(pi, None, true);
        let table = crate::engine::ObsTable::default();
        let mut out = [0.0f64; 2];
        for (i, slot) in out.iter_mut().enumerate() {
            let d = one_col(i);
            let hh = crate::engine::History::from_data(&d);
            *slot = crate::engine::log_sub_history_mix(
                &hh, &q, pi, crate::engine::MixtureCfg::trivial(), &table,
            );
        }
        (out[0], out[1])
    }

    /// `(E[f₀f₁], E[f₀], E[f₁])` by uniform simplex lattice.
    ///
    /// ⚠ The mesh is a PARAMETER rather than `G` inline, because the lattice's discretisation error
    /// is a candidate explanation for any gap against the chain and the only way to rule it out is
    /// to re-derive at a different mesh.
    ///
    /// ⛔⛔ **MIDPOINT CELLS, not the interior lattice — and the difference is FIRST vs SECOND
    /// ORDER.**  W5-25's lattice drops every point with a zero component, which omits a boundary
    /// shell of measure `O(1/G)`.  That is harmless there (its integrand carries a `Dir` weight
    /// that vanishes on the boundary) and NOT harmless here: column 0 is CONSERVED, so `f₀` is
    /// LARGEST exactly where the dropped shell is, and the omission biases the integral.  ✔
    /// MEASURED on the interior lattice — `0.200354 / 0.193811 / 0.189470 / 0.186225 / 0.184067 /
    /// 0.182451` at `G = 28/40/56/80/112/160`, i.e. successive gaps falling like `1/G` with no sign
    /// of settling; Richardson-extrapolating that first-order sequence gives ≈ `0.1787`.
    /// ⇒ each lattice CELL contributes its centroid `(i_k + ½)/(G + A/2)` and every `i_k ≥ 0` is
    /// admissible, so the whole simplex is covered, the points stay strictly interior, and the rule
    /// is second-order.
    fn integrals_at(gn: usize) -> (f64, f64, f64) {
        let g = gn as f64 + A as f64 * 0.5;
        let (mut both, mut e0, mut e1, mut n) = (0.0f64, 0.0f64, 0.0f64, 0usize);
        for i in 0..=gn {
            for j in 0..=(gn - i) {
                for k in 0..=(gn - i - j) {
                    let l = gn - i - j - k;
                    let p = [
                        (i as f64 + 0.5) / g,
                        (j as f64 + 0.5) / g,
                        (k as f64 + 0.5) / g,
                        (l as f64 + 0.5) / g,
                    ];
                    let (l0, l1) = per_column_lik(&p);
                    both += (l0 + l1).exp();
                    e0 += l0.exp();
                    e1 += l1.exp();
                    n += 1;
                }
            }
        }
        assert!(n > 0, "the lattice is empty");
        let n = n as f64;
        (both / n, e0 / n, e1 / n)
    }

    fn reference_p_same(gn: usize) -> (f64, f64, f64, f64) {
        let (both, e0, e1) = integrals_at(gn);
        (both / (both + ALPHA_Z * e0 * e1), both, e0, e1)
    }

    /// One chain at `seed`, returning its empirical `P(same partition)`.
    ///
    /// ⚠ The SEED is a parameter because a single chain's estimate carries Monte-Carlo error of the
    /// same order as the tolerance; the cell sweeps three rather than resting on one draw.
    fn chain_p_same(seed: u32) -> f64 {
        let base_eqm = vec![0.25; A];
        let mut q = vec![0.0f64; A * A];
        for i in 0..A {
            for j in 0..A {
                q[i * A + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
            }
        }
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.05;
        c.mu = 0.06;
        c.r = 0.4;
        c.seed = seed;
        c.n = 120_000;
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
        c.thinning = 12;
        c.cat = Some(crate::engine::CatWire {
            z_map: Vec::new(),
            profiles: vec![base_eqm.clone()],
            alpha_z: ALPHA_Z,
            rho: Vec::new(),
            base_eqm,
            a_pi: A_PI,
            alpha_shape: 2.0,
            alpha_rate: 2.0,
            a_rho: 1.0,
            normalize: true,
            leaf_names: Vec::new(),
            aux_classes: 3,
            subsample: 1.0,
            profile_kappa: 60.0,
            rho_kappa: 100.0,
            slice_width: 1.0,
            w_reassign: 1.0,
            // ⛔ α HELD FIXED — see `ALPHA_Z`.
            w_alpha: 0.0,
            w_profile: 1.0,
            w_rho: 0.0,
            w_profile_informed: 0.0,
            profile_informed_conc: None,
        });
        let out = run_mcmc_native(&data(), &q, &vec![0.25; A], c);

        let rows: Vec<&Vec<u32>> =
            out.sampled_site_classes.iter().filter(|r| r.len() == 2).collect();
        assert!(
            rows.len() * 10 >= out.sampled_site_classes.len() * 9 && !rows.is_empty(),
            "only {} of {} traced rows carried both columns",
            rows.len(),
            out.sampled_site_classes.len()
        );
        let accepted = out.trace.iter().filter(|r| r.accepted).count();
        assert!(accepted > 2_000, "only {accepted} accepted moves — the DP sampler is not moving");
        // ⚠ CLASS EQUALITY, never the id: the DP's class ids are not drawn from a fixed set and are
        //   reused as classes die, so only "are these two columns together" is meaningful.
        let same = rows.iter().filter(|r| r[0] == r[1]).count() as f64 / rows.len() as f64;
        // ⛔ NON-VACUITY on the TRACE: a chain that never separated the columns reports 1.0 by
        //    construction and agrees with nothing.
        assert!(
            same > 0.01 && same < 0.99,
            "the chain reports P(same) = {same:.4} at seed {seed} — it never visited both partitions"
        );
        same
    }


    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_dp_sampler_reproduces_the_closed_form_partition_posterior() {
        let (p_same, both, e0, e1) = reference_p_same(G);
        println!("CAT DP: E[f0f1]={both:.6e} E[f0]={e0:.6e} E[f1]={e1:.6e} → P(same)={p_same:.4}");
        // ⛔ INTERIOR: at P(same) near 0 or 1 the comparison is satisfied by any sampler that finds
        //    the obvious answer, and the CRP factor — the part this cell exists to check — stops
        //    mattering.
        assert!(
            (0.05..0.95).contains(&p_same),
            "the reference P(same) = {p_same:.4} is not interior; the fixture or α cannot test the \
             CRP factor"
        );

        // ⚠ LATTICE CONVERGENCE, asserted rather than assumed.
        let (coarse, ..) = reference_p_same(28);
        println!("CAT DP: lattice G=28 → {coarse:.4}, G={G} → {p_same:.4}");
        assert!(
            (coarse - p_same).abs() < 0.005,
            "the lattice reference moved {:.4} between G=28 and G={G} — it has not converged, so a \
             chain-vs-reference gap could not be attributed",
            (coarse - p_same).abs()
        );

        // ⛔ THREE SEEDS, not one.  The assertion is on the POOLED mean; the per-seed values are
        //    printed so a future reader can see the spread rather than re-measure it.
        let est: Vec<f64> = [20_270_150u32, 7, 99].iter().map(|&s| chain_p_same(s)).collect();
        let same = est.iter().sum::<f64>() / est.len() as f64;
        let spread = est.iter().cloned().fold(f64::MIN, f64::max)
            - est.iter().cloned().fold(f64::MAX, f64::min);
        println!(
            "CAT DP: pooled P(same)={same:.4} vs closed form {p_same:.4} (per-seed {est:?}, spread {spread:.4})"
        );
        // ⚠ 0.035 is the REFERENCE SUITE's own tolerance, kept rather than loosened: its reference
        //   is a 120k-draw Monte-Carlo average of the three integrals and so carries error on BOTH
        //   sides of the comparison, whereas this one is a converged quadrature with none.  A port
        //   whose reference is strictly better has no business being the looser cell.
        assert!(
            (same - p_same).abs() < 0.035,
            "pooled chain P(same) {same:.4} vs closed form {p_same:.4} — the DP sampler is not \
             reproducing the exact partition posterior"
        );
    }
}

/// ★★★ **W5-37 — `_stat_db_cat_moving_align`: the CAT column-changing repair under a MOVING
/// alignment, against a PROFILE-MARGINALISED oracle.**
///
/// The chain samples `(alignment, partition, profiles)`; the reference integrates the continuous
/// profiles OUT and compares occupancy on `(alignment ⊕ partition)`:
///
/// ```text
///   log π(H, z) = log P_indel(H) + log CRP(block sizes; α) + Σ_block log M_block
///   M_block     = ∫ Dir(π | a_π) · Π_{col ∈ block} ColumnProb(col | Q_F81(π)) dπ
/// ```
///
/// # ⛔⛔ The ORACLE is the hard part, and this repo has already been burned by it
///
/// `doc/findings/cat-moving-align-oracle-blocksum-is-2026-07-10.md` records a systematic **TV ≈
/// 0.63** on this gate that was NOT a kernel defect: a plain `π ~ Dir(a_π)` Monte-Carlo average for
/// `M_block` is severely downward-biased IN LOG SPACE for peaked (conserved) blocks, and the bias
/// varies with the alignment — so it looked exactly like a sampler that mis-weighted alignments.
/// ⇒ `M_block` here is a **DEFENSIVE-MIXTURE** self-normalised importance sampler with proposal
/// `q = ½·Dir(a_π) + ½·Dir(a_π + κ·n_block)` and weight `Dir(π|a_π)/q(π)`, which covers the peaked
/// and the diffuse case at once.  ⛔ Do NOT "simplify" it back to a prior average.
///
/// ⚠ The estimate is CACHED by the block's residue signature: the tree and branch lengths are fixed
/// across states, so a block's marginal depends only on its columns' content.  Without the cache
/// this cell is quadratic in the number of visited states and does not finish.
///
/// # ⚠⚠ WHAT THIS CELL MEASURABLY DOES *NOT* DETECT — read before trusting a green run
///
/// Baseline **TV 0.0224** against a 0.05 bound.  ✔ FOUR perturbations were run and NONE separated:
///
/// ```text
///   the born-seat CRP weights made UNIFORM          0.0185   (not caught)
///   the repair's (rev_draws − fwd_draws) dropped    0.0285   (not caught)
///   the repair_ratio dropped                        0.0241   (not caught)
///   the defensive mixture → a plain prior average   0.0267   (not caught)
/// ```
///
/// The FIRST is correct behaviour, not a gap: the born seat is a PROPOSAL inside an MH accept, so
/// changing its weights moves mixing and not the stationary law.  The next two are real defects
/// this cell simply cannot resolve at this fixture size — the residual oracle noise (~0.02, which
/// ✔ falls to 0.0224 from 0.0303 when the IS draws go 4 000 → 16 000) sits well above their
/// signal.  ⇒ they are pinned instead by the SOURCE guard
/// [`repair_hastings_consumed_tests`], which is exact, instant, and was written precisely because
/// this cell could not see them.
///
/// ⚠ The LAST one is a scope note, not a licence: the defensive mixture is retained because the
/// recorded finding measured a TV ≈ 0.63 bias from the plain estimator on a fixture with PEAKED
/// (conserved) blocks.  This fixture's DNA blocks at `a_π = 1` are not peaked enough for it to
/// matter, which is a property of the fixture — NOT evidence that the plain form is adequate.
///
/// ★ What the cell DID catch, and the reason to keep it: keying states on the DP's raw class ids
/// gave **TV 0.3334**, because the same partition under different ids splits across keys.  It is a
/// strong check on the oracle's own bookkeeping and on the composition as a whole.
#[cfg(test)]
mod moving_align_db_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};
    use crate::numerics::rng::MersenneTwister;
    use std::collections::HashMap;

    const A: usize = 4;
    const A_PI: f64 = 1.0;
    const ALPHA_Z: f64 = 1.0;
    /// The informed proposal's sharpening, and the IS sample count — the finding's `STAT_KAPPA` /
    /// `STAT_MC` defaults.
    const KAPPA: f64 = 4.0;
    const N_IS: usize = 16_000;

    /// `((A,B)P,C)R` with RAGGED leaves, so the alignment genuinely moves.
    fn data() -> HistoryData {
        // A = 4 residues, B = 2, C = 3.
        let a = vec![0u32, 1, 2, 3];
        let b = vec![0u32, 1];
        let c = vec![0u32, 1, 2];
        HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 4], [3, 4]],
            branch_length: vec![(0, 3, 0.25), (1, 3, 0.30), (2, 4, 0.35), (3, 4, 0.20)],
            seq_len: vec![(0, 4), (1, 2), (2, 3), (3, 4), (4, 4)],
            seqs: vec![(0, a), (1, b), (2, c)],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 3, pairs: (0..4).map(|i| [i, i]).collect() },
                PairwiseData { lo: 1, hi: 3, pairs: vec![[0, 0], [1, 1]] },
                PairwiseData { lo: 2, hi: 4, pairs: vec![[0, 0], [1, 1], [2, 2]] },
                PairwiseData { lo: 3, hi: 4, pairs: (0..4).map(|i| [i, i]).collect() },
            ],
        }
    }

    fn rec_to_data(r: &crate::engine::HistoryRecord) -> HistoryData {
        HistoryData {
            edges: r.edges.clone(),
            branch_length: r.branch_length.clone(),
            seq_len: r.seq_len.clone(),
            seqs: r.seqs.clone(),
            pairwise: r
                .pairwise
                .iter()
                .map(|(lo, hi, pairs)| PairwiseData { lo: *lo, hi: *hi, pairs: pairs.clone() })
                .collect(),
        }
    }

    /// One column's content, as the oracle sees it: the present nodes and the observed residues.
    struct Col {
        nodes: Vec<Node>,
        residues: Vec<(Node, u8)>,
        sroot: Node,
        sig: String,
    }

    /// The current MSA's columns, in build order, each with its coord key.
    fn columns(h: &crate::engine::History) -> (Vec<Col>, Vec<String>) {
        let root = canonical_root(&h.tree);
        let dir = directed_topology(&h.tree, root);
        let post = crate::tree::postorder_from_dir(&dir, root);
        let msa = build_msa(h, root, &dir, &post);
        let canon = canonicalize_tree(&h.tree, root, None);
        let mut cols = Vec::with_capacity(msa.len());
        let mut keys = Vec::with_capacity(msa.len());
        for col in &msa {
            let (nodes, residues, sroot) = column_peel_inputs(h, col, root, &dir);
            let mut rs: Vec<String> = residues.iter().map(|(n, r)| format!("{n}:{r}")).collect();
            rs.sort();
            let mut ns: Vec<String> = nodes.iter().map(|n| n.to_string()).collect();
            ns.sort();
            let sig = format!("N{}|R{}", ns.join(","), rs.join(","));
            cols.push(Col { nodes, residues, sroot, sig });
            keys.push(column_coords_key(col, &canon));
        }
        (cols, keys)
    }

    /// `Σ_col log ColumnProb(col | Q_F81(π))` for one block.
    fn block_log_lik(h: &crate::engine::History, cols: &[&Col], pi: &[f64]) -> f64 {
        let root = canonical_root(&h.tree);
        let q = build_cat_class_q(pi, None, true);
        let (params, branch) = build_felsenstein_params(h, root, &q, pi, &ObsTable::default());
        let mut scratch = FelsensteinProbspaceScratch::new(params.n_nodes, pi.len());
        cols.iter()
            .map(|c| {
                column_log_prob_probspace(&params, &branch, &c.nodes, &c.residues, c.sroot, &mut scratch)
            })
            .sum()
    }

    /// Relabel a partition by FIRST OCCURRENCE in column order, so that two samples carrying the
    /// same grouping under different DP ids collapse to one state.
    fn canonical_partition(z: &[u32]) -> Vec<u32> {
        let mut map: HashMap<u32, u32> = HashMap::new();
        let mut next = 0u32;
        z.iter()
            .map(|c| {
                *map.entry(*c).or_insert_with(|| {
                    let v = next;
                    next += 1;
                    v
                })
            })
            .collect()
    }

    fn sample_dir(alpha: &[f64], rng: &mut MersenneTwister) -> Vec<f64> {
        let g: Vec<f64> = alpha
            .iter()
            .map(|&a| crate::kernels::block_gibbs::sample_gamma_block(a, 1.0, rng).max(1e-300))
            .collect();
        let s: f64 = g.iter().sum();
        g.into_iter().map(|x| x / s).collect()
    }

    /// `log M_block` by DEFENSIVE-MIXTURE importance sampling — see the module header for why a
    /// plain prior average is not acceptable here.
    fn log_block_marginal(h: &crate::engine::History, cols: &[&Col], rng: &mut MersenneTwister) -> f64 {
        let prior = vec![A_PI; A];
        // `n_block` — the block's pooled observed-residue counts, which sharpen the informed arm.
        let mut n = vec![0.0f64; A];
        for c in cols {
            for (_, r) in &c.residues {
                if (*r as usize) < A {
                    n[*r as usize] += 1.0;
                }
            }
        }
        let informed: Vec<f64> = prior.iter().zip(&n).map(|(a, c)| a + KAPPA * c).collect();
        let mut lw: Vec<f64> = Vec::with_capacity(N_IS);
        for i in 0..N_IS {
            // Alternate the two arms deterministically — an exact ½/½ mixture with no extra draws.
            let pi = if i % 2 == 0 { sample_dir(&prior, rng) } else { sample_dir(&informed, rng) };
            let lp = crate::kernels::block_gibbs::log_dirichlet_density(&pi, &prior);
            let li = crate::kernels::block_gibbs::log_dirichlet_density(&pi, &informed);
            // log q(π) = log[ ½ e^{lp} + ½ e^{li} ]
            let lq = crate::numerics::math::log_sum_exp(&[lp, li]) - std::f64::consts::LN_2;
            lw.push(block_log_lik(h, cols, &pi) + lp - lq);
        }
        crate::numerics::math::log_sum_exp(&lw) - (N_IS as f64).ln()
    }

    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_cat_repair_samples_the_profile_marginalised_joint() {
        let base_eqm = vec![0.25; A];
        let mut q = vec![0.0f64; A * A];
        for i in 0..A {
            for j in 0..A {
                q[i * A + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
            }
        }
        let (lambda, mu, r_frag) = (0.05f64, 0.06f64, 0.4f64);
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = lambda;
        c.mu = mu;
        c.r = r_frag;
        c.seed = 20_271_001;
        c.n = 240_000;
        c.thinning = 20;
        c.burn_in = 5_000;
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
        c.w_align_branch = 1.0;
        c.record_trace = true;
        c.cat = Some(crate::engine::CatWire {
            z_map: Vec::new(),
            profiles: vec![base_eqm.clone()],
            alpha_z: ALPHA_Z,
            rho: Vec::new(),
            base_eqm,
            a_pi: A_PI,
            alpha_shape: 2.0,
            alpha_rate: 2.0,
            a_rho: 1.0,
            normalize: true,
            leaf_names: Vec::new(),
            aux_classes: 3,
            subsample: 1.0,
            profile_kappa: 60.0,
            rho_kappa: 100.0,
            slice_width: 1.0,
            w_reassign: 1.0,
            // ⛔ α FIXED — the Ewens factor in the oracle is exact only if α does not move.
            w_alpha: 0.0,
            w_profile: 1.0,
            w_rho: 0.0,
            w_profile_informed: 0.0,
            profile_informed_conc: None,
        });

        let out = run_mcmc_native(&data(), &q, &vec![0.25; A], c);
        assert_eq!(
            out.sampled_histories.len(),
            out.sampled_site_classes.len(),
            "the class channel is not parallel to the history channel"
        );
        assert!(!out.sampled_histories.is_empty(), "the chain traced nothing");

        let mut rng = MersenneTwister::new(777_777);
        let mut counts: HashMap<String, f64> = HashMap::new();
        let mut logpi: HashMap<String, f64> = HashMap::new();
        let mut block_cache: HashMap<String, f64> = HashMap::new();
        let mut moved = 0usize;
        let first_key = {
            let h0 = crate::engine::History::from_data(&data());
            columns(&h0).1.join("|")
        };

        for (rec, zrow) in out.sampled_histories.iter().zip(&out.sampled_site_classes) {
            let hd = rec_to_data(rec);
            let h = crate::engine::History::from_data(&hd);
            let (cols, keys) = columns(&h);
            // ⛔ CHECKED, not assumed: the traced row is the z_map flattened by SORTED coord key,
            //    so re-associating it with THIS sample's columns is only valid if the z_map's key
            //    set IS the current MSA's column set.  `cat_column_changing_repair` rebuilds
            //    `z_prime` from persisting ∪ born, which prunes dead keys — this asserts it.
            assert_eq!(
                zrow.len(),
                keys.len(),
                "the traced class row has {} entries for an MSA of {} columns — the z_map is \
                 carrying keys the alignment no longer has, so the re-association is invalid",
                zrow.len(),
                keys.len()
            );
            let mut order: Vec<usize> = (0..keys.len()).collect();
            order.sort_by(|&a, &b| keys[a].cmp(&keys[b]));
            let mut z = vec![0u32; keys.len()];
            for (slot, &ci) in order.iter().enumerate() {
                z[ci] = zrow[slot];
            }

            let akey = keys.join("|");
            if akey != first_key {
                moved += 1;
            }
            // ⛔⛔ CANONICAL relabelling, and it is NOT cosmetic.  CAT's class ids are a DP
            //    bookkeeping artifact — the same PARTITION can carry different ids after classes
            //    die and are reused — so keying on raw ids splits one state's visits across
            //    several keys while `log π` is identical for all of them.  ✔ MEASURED: keying on
            //    raw ids gave **TV 0.3334**; relabelling by first occurrence in column order is
            //    the whole difference.  (W5-27's channel note says exactly this — "compare class
            //    EQUALITY, never read an id as a label" — and I keyed on the id anyway.)
            let zc = canonical_partition(&z);
            let state = format!("{akey}||Z={}", zc.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
            *counts.entry(state.clone()).or_insert(0.0) += 1.0;
            if logpi.contains_key(&state) {
                continue;
            }

            // Blocks, in ascending class id.
            let mut by_class: HashMap<u32, Vec<&Col>> = HashMap::new();
            for (i, cl) in zc.iter().enumerate() {
                by_class.entry(*cl).or_default().push(&cols[i]);
            }
            let mut classes: Vec<&u32> = by_class.keys().collect();
            classes.sort();
            let mut block_sum = 0.0f64;
            let mut sizes: Vec<usize> = Vec::new();
            for cl in classes {
                let blk = &by_class[cl];
                sizes.push(blk.len());
                let mut sig: Vec<&str> = blk.iter().map(|c| c.sig.as_str()).collect();
                sig.sort();
                let bsig = sig.join("#");
                let m = match block_cache.get(&bsig) {
                    Some(v) => *v,
                    None => {
                        let v = log_block_marginal(&h, blk, &mut rng);
                        block_cache.insert(bsig, v);
                        v
                    }
                };
                block_sum += m;
            }
            let lp = crate::engine::engine_log_indel(&hd, lambda, mu, r_frag)
                + crp_log_density(&sizes, ALPHA_Z)
                + block_sum;
            logpi.insert(state, lp);
        }

        // ⛔ NON-VACUITY: the alignment must MOVE.  A chain pinned at its start would reduce this
        //    to the fixed-alignment cell `_stat_cat_db` already covers.
        assert!(
            moved * 5 > out.sampled_histories.len(),
            "only {moved} of {} samples left the starting alignment — this is not a MOVING-alignment \
             gate",
            out.sampled_histories.len()
        );

        let mut keys: Vec<&String> = counts.keys().filter(|k| counts[*k] >= 30.0).collect();
        keys.sort();
        assert!(
            keys.len() >= 6,
            "only {} well-visited (alignment ⊕ partition) states — too few to compare",
            keys.len()
        );
        let cv: Vec<f64> = keys.iter().map(|k| counts[*k]).collect();
        let lv: Vec<f64> = keys.iter().map(|k| logpi[*k]).collect();
        let n: f64 = cv.iter().sum();
        let mx = lv.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = lv.iter().map(|l| (l - mx).exp()).collect();
        let z: f64 = w.iter().sum();
        let tv = 0.5 * cv.iter().zip(&w).map(|(c, wi)| (c / n - wi / z).abs()).sum::<f64>();
        println!(
            "cat-moving: {} states (of {} visited), {} distinct blocks cached, {moved} moved, TV {tv:.4}",
            keys.len(),
            counts.len(),
            block_cache.len()
        );
        assert!(
            tv < 0.05,
            "the chain is {tv:.4} from the profile-marginalised joint target — ⚠ before blaming the \
             kernel, re-read the module header: a biased `M_block` estimator produced a systematic \
             TV ≈ 0.63 here once already"
        );
    }
}

/// ★★ **W5-37b — the CAT repair's Hastings terms must be CONSUMED, not merely returned.**
///
/// ⛔⛔ This exists because W5-37's statistical cell MEASURABLY CANNOT see these defects.  Dropping
/// `(rev_draws − fwd_draws)` from the fold gives TV `0.0285` and dropping `repair_ratio` gives
/// `0.0241`, against a baseline of `0.0224` and a bound of `0.05` — no separation at all.  And the
/// existing unit test `a_changed_column_set_pays_a_forward_draw_and_moves_the_repair_ratio` asserts
/// only that `cat_column_changing_repair` RETURNS non-zero terms; it never looks at whether the
/// caller adds them.  ⇒ a term could be computed, returned, documented, and silently discarded.
///
/// ⚠ A SOURCE-TEXT guard, the `factor_source_guards` idiom this crate already uses for the
/// likelihood-factor seam: it is the only form that catches a future fold written without the
/// terms, since any value-level assertion would have to re-derive the very sum it is checking.
#[cfg(test)]
mod repair_hastings_consumed_tests {
    /// The one line in `align/moves.rs` that assembles the CAT repair hook's Hastings.
    const FOLD: &str = "let hook_log_hr = ";

    #[test]
    fn the_cat_realign_fold_consumes_both_repair_hastings_terms() {
        let src = include_str!("../align/moves.rs");
        let line = src
            .lines()
            .map(str::trim)
            .find(|l| l.starts_with(FOLD) && l.contains("rep.l_cat_new"))
            .expect(
                "no CAT repair hook fold found in align/moves.rs — if it was renamed, RE-POINT this \
                 guard rather than deleting it: it is the only thing asserting the terms are used",
            );
        for needle in ["rep.repair_ratio", "rep.rev_draws", "rep.fwd_draws"] {
            assert!(
                line.contains(needle),
                "the CAT repair hook's Hastings does not read `{needle}`:\n  {line}\n\
                 ⛔ Dropping it biases column-creating realigns SILENTLY — both histories stay \
                 valid, and W5-37's statistical cell was MEASURED unable to see it (TV 0.0285 / \
                 0.0241 against a 0.05 bound)."
            );
        }
        // ⚠ And the SIGN matters: the reverse draw is credited, the forward charged.  A fold that
        //   wrote `fwd − rev` would contain every needle above and be exactly backwards.
        assert!(
            line.contains("rep.rev_draws - rep.fwd_draws"),
            "the CAT repair hook must credit the REVERSE draw and charge the FORWARD one \
             (`rev_draws - fwd_draws`); found:\n  {line}"
        );
    }
}
