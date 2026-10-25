//! Discrete-trait CTMC (Lemey phylogeography) likelihood + prior.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

/// The trait-CTMC resident state (ts `traitCTMCTerm` slots + opts).  `indicators=None` ⇒ BSSVS off (all-on).
#[allow(dead_code)]
#[derive(Clone)]
pub(crate) struct TraitModel {
    pub(crate) d: usize,
    pub(crate) exch: Vec<f64>,              // D(D−1)/2 upper-tri (i<j lex) symmetric exchangeabilities (simplex)
    pub(crate) freq: Vec<f64>,              // D stationary (simplex) = trait pi
    pub(crate) rate: f64,                   // CTMC clock rate (scales branch lengths)
    pub(crate) indicators: Option<Vec<u8>>, // BSSVS δ∈{0,1}, D(D−1)/2; None ⇒ all routes on
    pub(crate) leaf_trait: FxHashMap<Node, usize>, // observed node → trait-state index (from leafAnnotations)
    pub(crate) exch_conc: f64, pub(crate) freq_conc: f64, pub(crate) rate_shape: f64, pub(crate) rate_rate: f64, // priors (Dir/Dir/Gamma)
    pub(crate) poisson_mean: f64,           // BSSVS truncated-Poisson mean
    pub(crate) exch_kappa: f64, pub(crate) freq_kappa: f64, pub(crate) rate_sigma: f64, // move step sizes (adapted at iter 99)
    pub(crate) w_exch: f64, pub(crate) w_freq: f64, pub(crate) w_rate: f64, pub(crate) w_bssvs: f64, // move weights (0 ⇒ absent)
    pub(crate) exch_win: (usize, usize), pub(crate) freq_win: (usize, usize), pub(crate) rate_win: (usize, usize), // (proposed, accepted) adapt windows
}

/// upper-tri (i<j lexicographic) pairs (ts `exchPairs`).
#[allow(dead_code)]
pub(crate) fn trait_exch_pairs(d: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for i in 0..d {
        for j in (i + 1)..d {
            out.push((i, j));
        }
    }
    out
}

/// Is the trait graph {(i,j): δ=1} connected (⇒ Λ irreducible)?  Union-find (ts `indicatorsConnected`).
#[allow(dead_code)]
pub(crate) fn trait_indicators_connected(indicators: &[u8], d: usize) -> bool {
    let mut parent: Vec<usize> = (0..d).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for (e, &(a, b)) in trait_exch_pairs(d).iter().enumerate() {
        if indicators[e] > 0 {
            let ra = find(&mut parent, a);
            let rb = find(&mut parent, b);
            parent[ra] = rb;
        }
    }
    let r0 = find(&mut parent, 0);
    (1..d).all(|i| find(&mut parent, i) == r0)
}

/// BSSVS log-prior: truncated Poisson on K=Σδ (mean) − log C(maxK,K), −∞ if disconnected
/// (ts `bssvsLogPrior`; `log_gamma` = ts `lgamma`, byte-identical).
#[allow(dead_code)]
pub(crate) fn trait_bssvs_log_prior(indicators: &[u8], d: usize, poisson_mean: f64) -> f64 {
    if !trait_indicators_connected(indicators, d) {
        return f64::NEG_INFINITY;
    }
    let k = indicators.iter().filter(|&&x| x > 0).count() as f64;
    let max_k = (d * (d - 1) / 2) as f64;
    let log_poisson = k * poisson_mean.dln() - poisson_mean - crate::numerics::gamma::log_gamma(k + 1.0);
    let log_choose = crate::numerics::gamma::log_gamma(max_k + 1.0) - crate::numerics::gamma::log_gamma(k + 1.0) - crate::numerics::gamma::log_gamma(max_k - k + 1.0);
    log_poisson - log_choose
}

/// Build the reversible trait Λ row-major (D×D): Λ_ij = δ_ij·S_ij·π_j·scale, unit-rate-normalised AFTER
/// masking (`Σ_i π_i(−Λ_ii)=1`), negative diagonal (ts `buildTraitRateMatrix`).  Returns q_row_major; pi=freq.
#[allow(dead_code)]
pub(crate) fn build_trait_rate_matrix(d: usize, exch: &[f64], freq: &[f64], indicators: Option<&[u8]>) -> Vec<f64> {
    let mut s = vec![0.0f64; d * d];
    for (k, &(i, j)) in trait_exch_pairs(d).iter().enumerate() {
        let delta = match indicators {
            Some(ind) => if ind[k] > 0 { 1.0 } else { 0.0 },
            None => 1.0,
        };
        let v = delta * exch[k];
        s[i * d + j] = v;
        s[j * d + i] = v;
    }
    // expected rate AFTER masking: Σ_i π_i · Σ_{j≠i} S_ij·π_j (ts L98-99 order).
    let mut rate = 0.0;
    for i in 0..d {
        let mut row = 0.0;
        for j in 0..d {
            if j != i {
                row += s[i * d + j] * freq[j];
            }
        }
        rate += freq[i] * row;
    }
    let scale = if rate > 0.0 { 1.0 / rate } else { 1.0 };
    let mut q = vec![0.0f64; d * d];
    for i in 0..d {
        let mut diag = 0.0;
        for j in 0..d {
            if i != j {
                let r = s[i * d + j] * freq[j] * scale;
                q[i * d + j] = r;
                diag += r;
            }
        }
        q[i * d + i] = -diag; // setNegativeDiagonal
    }
    q
}

/// The trait Felsenstein column log-likelihood (ts `traitLogLikelihood`): reversible Λ on the D-state trait
/// column (all tree nodes present, leaves observed) with branch lengths scaled by `rate`, rooted at
/// `canonical_root`.  `−∞` on rate≤0.  Reuses the engine's probspace column peel (ReversibleExp inside
/// `build_felsenstein_params`, which asserts reversibility — Λ=S·π IS reversible).
#[allow(dead_code)]
pub(crate) fn trait_log_likelihood(h: &(impl HistoryRead + ?Sized), tm: &TraitModel) -> f64 {
    if !(tm.rate > 0.0) {
        return f64::NEG_INFINITY;
    }
    let q = build_trait_rate_matrix(tm.d, &tm.exch, &tm.freq, tm.indicators.as_deref());
    // B2: materialise once for the rate-scale (concrete `&History` ⇒ clone, bit-identical to today;
    // an overlay ⇒ one `materialize()`, forgoing the per-candidate overlay win for trait chains — a
    // documented, bounded limitation since trait is a niche factor).
    let mut scaled = h.to_history();
    for v in scaled.branch_length.values_mut() {
        *v *= tm.rate;
    }
    let root = canonical_root(&h.edges());
    let (params, branch) = build_felsenstein_params(&scaled, root, &q, &tm.freq, &ObsTable::default());
    let mut nodes: Vec<Node> = get_tree_nodes(&h.edges()).into_iter().collect();
    nodes.sort_unstable(); // column_log_prob_probspace uses `column_nodes` as a membership set (order-invariant); sorted = deterministic
    let mut residues: Vec<(Node, u8)> = tm.leaf_trait.iter().map(|(&n, &idx)| (n, idx as u8)).collect();
    residues.sort_unstable_by_key(|&(n, _)| n); // deterministic (membership-set use ⇒ order-invariant)
    let mut scratch = FelsensteinProbspaceScratch::new(params.n_nodes, tm.d);
    column_log_prob_probspace(&params, &branch, &nodes, &residues, root, &mut scratch)
}

/// The trait param-prior (ts `traitCTMCTerm.logProb`): Dir(exch) + Dir(freq) + Gamma(rate) [+ BSSVS], in
/// that fold order.  `−∞` on rate≤0 or a disconnected BSSVS graph.
#[allow(dead_code)]
pub(crate) fn trait_prior(tm: &TraitModel) -> f64 {
    if !(tm.rate > 0.0) {
        return f64::NEG_INFINITY;
    }
    let exch_alpha = vec![tm.exch_conc; tm.exch.len()];
    let freq_alpha = vec![tm.freq_conc; tm.d];
    let mut prior = crate::kernels::block_gibbs::log_dirichlet_density(&tm.exch, &exch_alpha)
        + crate::kernels::block_gibbs::log_dirichlet_density(&tm.freq, &freq_alpha)
        + crate::kernels::block_gibbs::log_gamma_pdf(tm.rate, tm.rate_shape, tm.rate_rate);
    if let Some(ind) = &tm.indicators {
        let bp = trait_bssvs_log_prior(ind, tm.d, tm.poisson_mean);
        if bp == f64::NEG_INFINITY {
            return f64::NEG_INFINITY;
        }
        prior += bp;
    }
    prior
}

// ── §A5 trait-CTMC config (`trait_json` wasm arg → resident [`TraitModel`]) ───────────────────────
// The gate builds this object (defaults match ts `traitCTMCTerm`'s `opts.*` defaults); empty JSON ⇒
// no trait model ⇒ byte-identical.  `leaf_trait` carries (node_id, trait_index) pairs — the gate derives
// them from the serialized history's leaf nodes (ts reads them from `history.leafAnnotations`).
pub(crate) fn trait_default_conc() -> f64 { 1.0 }
pub(crate) fn trait_default_kappa() -> f64 { 100.0 }
pub(crate) fn trait_default_rate_sigma() -> f64 { 0.3 }
pub(crate) fn trait_default_weight() -> f64 { 1.0 }
#[derive(serde::Deserialize)]
pub(crate) struct TraitCfg {
    pub(crate) d: usize,
    // exch/freq/rate/poisson_mean default to the ts `traitCTMCTerm` opt defaults (flat simplices, rate 1,
    // poissonMean = D−1) when absent, so a future CLI/builder emitter need not re-supply them (faithful-port).
    #[serde(default)] pub(crate) exch: Option<Vec<f64>>,
    #[serde(default)] pub(crate) freq: Option<Vec<f64>>,
    #[serde(default)] pub(crate) rate: Option<f64>,
    #[serde(default)]
    pub(crate) indicators: Option<Vec<u8>>, // BSSVS; None ⇒ all routes on (no bit-flip move)
    pub(crate) leaf_trait: Vec<(u32, usize)>, // (node_id, trait-state index)
    #[serde(default = "trait_default_conc")] pub(crate) exch_conc: f64,
    #[serde(default = "trait_default_conc")] pub(crate) freq_conc: f64,
    #[serde(default = "trait_default_conc")] pub(crate) rate_shape: f64,
    #[serde(default = "trait_default_conc")] pub(crate) rate_rate: f64,
    #[serde(default)] pub(crate) poisson_mean: Option<f64>, // ts default = D−1
    #[serde(default = "trait_default_kappa")] pub(crate) exch_kappa: f64,
    #[serde(default = "trait_default_kappa")] pub(crate) freq_kappa: f64,
    #[serde(default = "trait_default_rate_sigma")] pub(crate) rate_sigma: f64,
    #[serde(default = "trait_default_weight")] pub(crate) w_exch: f64,
    #[serde(default = "trait_default_weight")] pub(crate) w_freq: f64,
    #[serde(default = "trait_default_weight")] pub(crate) w_rate: f64,
    #[serde(default = "trait_default_weight")] pub(crate) w_bssvs: f64,
}
pub(crate) fn parse_trait(trait_json: &str) -> Option<TraitModel> {
    if trait_json.is_empty() {
        return None;
    }
    let c: TraitCfg = serde_json::from_str(trait_json).expect("invalid trait_json");
    // ts `traitCTMCTerm` throws for D<2 ("need ≥2 trait states"); match it with a loud engine panic.
    assert!(c.d >= 2, "traitCTMCTerm: need ≥2 trait states, got {}", c.d);
    let n_exch = c.d * (c.d - 1) / 2;
    let exch = c.exch.unwrap_or_else(|| vec![1.0 / n_exch as f64; n_exch]);
    let freq = c.freq.unwrap_or_else(|| vec![1.0 / c.d as f64; c.d]);
    let rate = c.rate.unwrap_or(1.0);
    let poisson_mean = c.poisson_mean.unwrap_or((c.d - 1) as f64);
    let mut leaf_trait: FxHashMap<Node, usize> = FxHashMap::default();
    for (n, idx) in c.leaf_trait {
        leaf_trait.insert(n, idx);
    }
    Some(TraitModel {
        d: c.d,
        exch,
        freq,
        rate,
        indicators: c.indicators,
        leaf_trait,
        exch_conc: c.exch_conc,
        freq_conc: c.freq_conc,
        rate_shape: c.rate_shape,
        rate_rate: c.rate_rate,
        poisson_mean,
        exch_kappa: c.exch_kappa,
        freq_kappa: c.freq_kappa,
        rate_sigma: c.rate_sigma,
        w_exch: c.w_exch,
        w_freq: c.w_freq,
        w_rate: c.w_rate,
        w_bssvs: c.w_bssvs,
        exch_win: (0, 0),
        freq_win: (0, 0),
        rate_win: (0, 0),
    })
}
