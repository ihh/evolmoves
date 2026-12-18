//! Discrete-trait CTMC (Lemey phylogeography) likelihood + prior.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

/// The trait-CTMC resident state (ts `traitCTMCTerm` slots + opts).  `indicators=None` ⇒ BSSVS off (all-on).
#[allow(dead_code)]
#[derive(Clone)]
pub(crate) struct TraitModel {
    /// This term's sampler state — the chain's POSITION.
    pub(crate) sampled: TraitModelSampled,
    /// This term's adaptation state — kernel tuning, outside π, correct by *diminishing adaptation* (`doc/tex/main.tex:3923` et seq).  ⛔ NOT an auxiliary variable: an auxiliary is drawn per-proposal and marginalized out, these persist across iterations and enter no Hastings ratio.
    pub(crate) adapt: TraitModelAdapt,
    /// This term's prior hyperparameters — fixed for a run.
    pub(crate) prior: TraitModelPrior,
    /// This term's fixed configuration, including move WEIGHTS (a weight is in no density).
    pub(crate) cfg: TraitModelCfg,
}

/// `TraitModel`'s sampler state — the chain's POSITION.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct TraitModelSampled {
    pub(crate) exch: Vec<f64>,
    pub(crate) freq: Vec<f64>,
    pub(crate) rate: f64,
    pub(crate) indicators: Option<Vec<u8>>,
}

/// `TraitModel`'s adaptation state — kernel tuning, outside π, correct by *diminishing adaptation* (`doc/tex/main.tex:3923` et seq).  ⛔ NOT an auxiliary variable: an auxiliary is drawn per-proposal and marginalized out, these persist across iterations and enter no Hastings ratio.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct TraitModelAdapt {
    pub(crate) exch_kappa: f64,
    pub(crate) freq_kappa: f64,
    pub(crate) rate_sigma: f64,
    pub(crate) exch_win: (usize, usize),
    pub(crate) freq_win: (usize, usize),
    pub(crate) rate_win: (usize, usize),
}

/// `TraitModel`'s prior hyperparameters — fixed for a run.
#[derive(Clone)]
pub(crate) struct TraitModelPrior {
    pub(crate) exch_conc: f64,
    pub(crate) freq_conc: f64,
    pub(crate) rate_shape: f64,
    pub(crate) rate_rate: f64,
    pub(crate) poisson_mean: f64,
}

/// `TraitModel`'s fixed configuration, including move WEIGHTS (a weight is in no density).
#[derive(Clone)]
pub(crate) struct TraitModelCfg {
    pub(crate) d: usize,
    pub(crate) leaf_trait: FxHashMap<Node, usize>,
    pub(crate) w_exch: f64,
    pub(crate) w_freq: f64,
    pub(crate) w_rate: f64,
    pub(crate) w_bssvs: f64,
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
    if !(tm.sampled.rate > 0.0) {
        return f64::NEG_INFINITY;
    }
    let q = build_trait_rate_matrix(tm.cfg.d, &tm.sampled.exch, &tm.sampled.freq, tm.sampled.indicators.as_deref());
    // B2: materialise once for the rate-scale (concrete `&History` ⇒ clone, bit-identical to today;
    // an overlay ⇒ one `materialize()`, forgoing the per-candidate overlay win for trait chains — a
    // documented, bounded limitation since trait is a niche factor).
    let mut scaled = h.to_history();
    for v in scaled.branch_length.values_mut() {
        *v *= tm.sampled.rate;
    }
    let root = canonical_root(&h.edges());
    let (params, branch) = build_felsenstein_params(&scaled, root, &q, &tm.sampled.freq, &ObsTable::default());
    let mut nodes: Vec<Node> = get_tree_nodes(&h.edges()).into_iter().collect();
    nodes.sort_unstable(); // column_log_prob_probspace uses `column_nodes` as a membership set (order-invariant); sorted = deterministic
    let mut residues: Vec<(Node, u8)> = tm.cfg.leaf_trait.iter().map(|(&n, &idx)| (n, idx as u8)).collect();
    residues.sort_unstable_by_key(|&(n, _)| n); // deterministic (membership-set use ⇒ order-invariant)
    let mut scratch = FelsensteinProbspaceScratch::new(params.n_nodes, tm.cfg.d);
    column_log_prob_probspace(&params, &branch, &nodes, &residues, root, &mut scratch)
}

/// The trait param-prior (ts `traitCTMCTerm.logProb`): Dir(exch) + Dir(freq) + Gamma(rate) [+ BSSVS], in
/// that fold order.  `−∞` on rate≤0 or a disconnected BSSVS graph.
#[allow(dead_code)]
pub(crate) fn trait_prior(tm: &TraitModel) -> f64 {
    if !(tm.sampled.rate > 0.0) {
        return f64::NEG_INFINITY;
    }
    let exch_alpha = vec![tm.prior.exch_conc; tm.sampled.exch.len()];
    let freq_alpha = vec![tm.prior.freq_conc; tm.cfg.d];
    let mut prior = crate::kernels::block_gibbs::log_dirichlet_density(&tm.sampled.exch, &exch_alpha)
        + crate::kernels::block_gibbs::log_dirichlet_density(&tm.sampled.freq, &freq_alpha)
        + crate::kernels::block_gibbs::log_gamma_pdf(tm.sampled.rate, tm.prior.rate_shape, tm.prior.rate_rate);
    if let Some(ind) = &tm.sampled.indicators {
        let bp = trait_bssvs_log_prior(ind, tm.cfg.d, tm.prior.poisson_mean);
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
             sampled: TraitModelSampled { exch: exch, freq: freq, rate: rate, indicators: c.indicators },
             adapt: TraitModelAdapt { exch_kappa: c.exch_kappa, freq_kappa: c.freq_kappa, rate_sigma: c.rate_sigma, exch_win: (0, 0), freq_win: (0, 0), rate_win: (0, 0) },
             prior: TraitModelPrior { exch_conc: c.exch_conc, freq_conc: c.freq_conc, rate_shape: c.rate_shape, rate_rate: c.rate_rate, poisson_mean: poisson_mean },
             cfg: TraitModelCfg { d: c.d, leaf_trait: leaf_trait, w_exch: c.w_exch, w_freq: c.w_freq, w_rate: c.w_rate, w_bssvs: c.w_bssvs },
         })
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/leaf-annotations-persistence.test.ts` (§A5 trait-CTMC).
//
// ⛔⛔ THE SUITE'S FIRST BLOCK IS UNREPRESENTABLE HERE, and that is recorded rather than ported.  Its
// subject is TS `History.leafAnnotations` — a Map carried ON the history, which a surgery op can DROP
// — and the suite exists because dropping it silently loses a leaf's deme/trait.  ✔ Rust's `History`
// (`engine/history.rs`) has NO annotation field at all: the leaf→trait map is a RESIDENT
// (`TraitModel.leaf_trait`, keyed by `Node` id), so no surgery op can touch it and the drift the TS
// test guards CANNOT OCCUR BY CONSTRUCTION.
//
// ⇒ what IS ported is the second block's claim: after history SURGERY the trait factor still reads
// every leaf.  ⚠ And the Rust design moves the hazard rather than removing it — a RESIDENT keyed by
// node id survives surgery, but it also cannot NOTICE a node being renumbered, so the test asserts
// that every declared leaf is still present and scored.
// ============================================================================

/// The `TraitModel` state as the reference's SLOT VOCABULARY.  ⚠ `trace_entries` is EMPTY and that is
/// BY CONSTRUCTION, not an omission: this is one of the six residents the resident split measured as
/// carrying sampler state while contributing no trace column, which is exactly why the checkpoint
/// declaration and the trace declaration had to become two different lists.
impl crate::engine::slots::SampledSlots for TraitModel {
    fn slot_names(&self) -> Vec<String> {
        let mut n = vec![
            "trait.exchangeabilities".to_string(),
            "trait.frequencies".to_string(),
            "trait.rate".to_string(),
        ];
        // ⚠ CONDITIONAL, and it must track `sampled_slots` exactly: declaring a name the values do
        // not carry is how a round-trip census reports a slot as LOST on every non-BSSVS run.
        if self.sampled.indicators.is_some() {
            n.push("trait.indicators".to_string());
        }
        n
    }
    fn sampled_slots(&self) -> crate::engine::slots::SlotList {
        use crate::engine::slots::SlotValue;
        let mut out = vec![
            ("trait.exchangeabilities".to_string(), SlotValue::RealArray(self.sampled.exch.clone())),
            ("trait.frequencies".to_string(), SlotValue::RealArray(self.sampled.freq.clone())),
            ("trait.rate".to_string(), SlotValue::scalar(self.sampled.rate)),
        ];
        // ⚠ BSSVS is OPTIONAL: the reference registers `trait.indicators` only when bssvs is on, so a
        // non-BSSVS run must emit NO such slot rather than an empty one — an empty IntegerArray would
        // restore as "every indicator off", i.e. a trait model with no reachable transitions.
        if let Some(ind) = self.sampled.indicators.as_ref() {
            out.push((
                "trait.indicators".to_string(),
                SlotValue::IntegerArray(ind.iter().map(|&b| b as i64).collect()),
            ));
        }
        out
    }

    fn restore_slots(&mut self, slots: &crate::engine::slots::SlotList) -> Result<(), String> {
        use crate::engine::slots::{ints, opt_slot, reals, scalar};
        self.sampled.exch = reals(slots, "trait.exchangeabilities")?.to_vec();
        self.sampled.freq = reals(slots, "trait.frequencies")?.to_vec();
        self.sampled.rate = scalar(slots, "trait.rate")?;
        // ⚠ BSSVS is OPTIONAL and the ABSENCE is the signal — an empty IntegerArray would restore
        // as "every indicator off", i.e. a trait model with no reachable transitions.
        match (opt_slot(slots, "trait.indicators").is_some(), self.sampled.indicators.is_some()) {
            (true, true) => {
                self.sampled.indicators =
                    Some(ints(slots, "trait.indicators")?.iter().map(|&x| x as u8).collect())
            }
            (false, false) => {}
            (present, bssvs) => {
                return Err(format!(
                    "slot 'trait.indicators' present={present} but this run has bssvs={bssvs}"
                ))
            }
        }
        Ok(())
    }
    fn trace_entries(&self) -> Vec<(String, f64)> {
        Vec::new()
    }
}

#[cfg(test)]
mod trait_persistence_tests {
    use super::*;

    fn fixture() -> HistoryData {
        let ung: Vec<[usize; 2]> = (0..4).map(|i| [i, i]).collect();
        HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![(0, 4, 0.3), (1, 4, 0.4), (2, 5, 0.5), (3, 5, 0.25), (4, 6, 0.2), (5, 6, 0.35)],
            seq_len: (0..7).map(|k| (k, 4)).collect(),
            seqs: vec![
                (0, vec![0, 1, 2, 3]), (1, vec![0, 2, 2, 3]), (2, vec![1, 1, 2, 3]), (3, vec![0, 1, 3, 3]),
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

    /// D = 3 demes with the four leaves in THREE different states and a NON-flat stationary, so the
    /// trait factor is a substantive number that a dropped leaf would visibly move.
    fn model() -> TraitModel {
        parse_trait(r#"{"d":3,"freq":[0.5,0.3,0.2],"rate":1.3,"leaf_trait":[[0,0],[1,1],[2,2],[3,1]]}"#)
            .expect("the trait payload is non-empty so parse_trait must yield a model")
    }

    /// **The trait factor survives history SURGERY: after a prune the remaining leaves are still
    /// read, and after the matching re-graft the likelihood returns to its original value.**
    ///
    /// ★ The round trip is the assertion.  `delete_branch` + `add_branch` is how every topology and
    /// realign move rebuilds its proposal, and the trait map is a RESIDENT that the surgery never
    /// sees — so "the factor still works afterwards" is a claim about NODE IDENTITY surviving the
    /// rebuild, not about the map being copied correctly.  ⛔ A surgery that renumbered a node would
    /// leave the resident pointing at a node that no longer carries that trait: still finite, still
    /// plausible, silently scoring the wrong deme.
    #[test]
    fn the_trait_factor_survives_a_prune_and_regraft_round_trip() {
        let h = History::from_data(&fixture());
        let tm = model();
        let before = trait_log_likelihood(&h, &tm);
        assert!(before.is_finite() && before < -0.5, "the trait factor is {before} — too small to discriminate");

        // Prune the leaf 0 at its parent 4.
        let (h_main, h_sub, l_removed) = delete_branch(&h, 4, 0);
        assert!(l_removed > 0.0, "the removed branch has length {l_removed}");
        assert!(
            !h_main.tree.iter().any(|&bk| { let (a, b) = parse_branch(bk); a == 0 || b == 0 }),
            "node 0 is still in the pruned tree"
        );
        // The pruned subtree is the single leaf 0 — and its TRAIT is still declared on the resident,
        // which is the structural fact that makes the re-graft safe.
        assert!(tm.cfg.leaf_trait.contains_key(&0), "the resident lost the pruned leaf's trait");

        // Re-graft it where it came from, with the original pairwise alignment.
        let ung: Vec<[usize; 2]> = (0..4).map(|i| [i, i]).collect();
        let regrafted = add_branch(4, 0, &h_main, &h_sub, l_removed, ung);
        let after = trait_log_likelihood(&regrafted, &tm);
        assert!(
            (after - before).abs() < 1e-9,
            "the prune/re-graft round trip moved the trait factor: {before} → {after}"
        );
        // Every declared leaf is back in the tree.
        let nodes = get_tree_nodes(&regrafted.tree);
        for (&n, _) in tm.cfg.leaf_trait.iter() {
            assert!(nodes.contains(&n), "leaf {n} is declared on the resident but absent from the tree");
        }
    }

    /// **Every declared leaf is READ: dropping one from the resident moves the likelihood.**
    ///
    /// ⛔ The round trip above is satisfied by a factor that reads NO leaves at all (a constant is
    /// perfectly round-trip-stable).  This is the test that says each declaration is consumed — one
    /// leaf at a time, so a factor that read only the first, or only the leaves of one subtree, fails.
    #[test]
    fn every_declared_leaf_contributes_to_the_trait_factor() {
        let h = History::from_data(&fixture());
        let full = model();
        let base = trait_log_likelihood(&h, &full);
        for drop in 0..4u32 {
            let mut tm = model();
            tm.cfg.leaf_trait.remove(&drop);
            let got = trait_log_likelihood(&h, &tm);
            assert!(got.is_finite(), "dropping leaf {drop} gave {got}");
            assert!(
                (got - base).abs() > 1e-6,
                "dropping leaf {drop} left the trait factor at {base} — that leaf is never read"
            );
            // Dropping a leaf can only RAISE the likelihood (one fewer observation to explain).
            assert!(got > base, "dropping leaf {drop} lowered the likelihood ({base} → {got})");
        }
    }

    /// **The trait CLOCK RATE scales the branch lengths — found by a perturbation that did NOT bite.**
    ///
    /// ⚠ Added because reverting `*v *= tm.rate` to `*v *= 1.0` left all three tests above GREEN: the
    /// round trip, the per-leaf drop and the state re-assignment are all insensitive to the overall
    /// branch scale.  ⛔ A dropped rate is a silent modelling error — the trait process would run at
    /// the substitution clock instead of its own, with every likelihood still finite.
    ///
    /// ★ Pinned by a LIMIT rather than a recorded number: as `rate → 0` every branch becomes length 0,
    /// the transition matrices approach the identity, and the column likelihood approaches
    /// `logπ` of the (necessarily single) observed state — which is `−∞` here, because the four
    /// leaves are NOT all in the same deme and a zero-length tree cannot explain a disagreement.
    #[test]
    fn the_trait_clock_rate_scales_the_branch_lengths() {
        let h = History::from_data(&fixture());
        let mut slow = model();
        slow.sampled.rate = 0.05;
        let mut fast = model();
        fast.sampled.rate = 5.0;
        let (a, b) = (trait_log_likelihood(&h, &slow), trait_log_likelihood(&h, &fast));
        assert!(a.is_finite() && b.is_finite(), "slow {a} / fast {b}");
        assert!((a - b).abs() > 1e-3, "a 100× rate change moved the likelihood by only {}", (a - b).abs());
        // A SLOW clock cannot explain leaves in three different demes, so it must score WORSE.
        assert!(a < b, "the slow clock ({a}) scored better than the fast one ({b}) on disagreeing leaves");
        // ⚠ The `rate > 0` guard is a refusal, not a clamp.
        let mut zero = model();
        zero.sampled.rate = 0.0;
        assert_eq!(trait_log_likelihood(&h, &zero), f64::NEG_INFINITY, "a zero rate did not refuse");
        let mut neg = model();
        neg.sampled.rate = -1.0;
        assert_eq!(trait_log_likelihood(&h, &neg), f64::NEG_INFINITY, "a negative rate did not refuse");
    }

    /// **A leaf's declared STATE matters, not merely its presence.**
    ///
    /// ⚠ The complement of the test above, and it closes the one reading that survives it: a factor
    /// that counted observations without using them would pass the drop test (fewer observations ⇒
    /// different number) while being blind to WHICH deme each leaf is in.
    #[test]
    fn the_declared_trait_state_changes_the_likelihood() {
        let h = History::from_data(&fixture());
        let base = trait_log_likelihood(&h, &model());
        let mut moved = model();
        moved.cfg.leaf_trait.insert(0, 2); // leaf 0: deme 0 → deme 2
        let got = trait_log_likelihood(&h, &moved);
        assert!(got.is_finite());
        assert!((got - base).abs() > 1e-6, "re-assigning a leaf's deme left the likelihood at {base}");
        // ⛔ NON-VACUITY on the MODEL: a flat stationary with flat exchangeabilities would make many
        //    re-assignments equivalent, so the fixture's π is asserted non-uniform.
        let spread = model().sampled.freq.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
            - model().sampled.freq.iter().cloned().fold(f64::INFINITY, f64::min);
        assert!(spread > 0.1, "the trait stationary is nearly flat (spread {spread}) — states are interchangeable");
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/trait-ctmc.test.ts` — the IN-LIB half: the §A5 GENERATOR, the BSSVS
// prior, and a closed-form pin of the likelihood.
//
// ⚠ `mod trait_persistence_tests` above (W12-89) covers surgery-survival, per-leaf contribution,
// declared-state sensitivity and the clock rate.  This module covers what remains: the generator's
// own invariants, indicator MASKING, the connectivity refusal, and the BSSVS prior's closed form.
//
// ⛔ The suite's `sampleAncestralTrait` block is a DROPPED-BECAUSE at BLOCK granularity, not a port:
// ✔ `grep sample_ancestral_trait rust/src/` finds nothing, AND the TS function has ZERO production
// callers either (only its own definition and that test), so its absence is not a capability loss.
// ============================================================================
#[cfg(test)]
mod trait_generator_tests {
    use super::*;

    /// D = 4 with DISTINCT equilibrium entries and exchangeabilities chosen so no two routes carry
    /// the same FLUX.
    ///
    /// ⚠⚠ A CORRECTION TO THIS COMMENT'S FIRST VERSION, measured.  I wrote that flux-distinctness
    /// is what lets the invariants see a permuted exchangeability index.  ✔ FALSE: reversibility,
    /// zero row sums and the unit expected rate are permutation-invariant BY CONSTRUCTION — `S` stays
    /// symmetric under any relabelling and the normaliser is recomputed from the SAME permuted `S`,
    /// so `exch[k] → exch[len−1−k]` leaves all three GREEN on any fixture.  ⇒ what catches a
    /// permutation is the ENTRYWISE pin below, and what flux-distinctness buys is that the entrywise
    /// pin is not satisfied by a swap of two equal-valued routes.
    fn d4() -> (usize, Vec<f64>, Vec<f64>) {
        let d = 4usize;
        // (0,1),(0,2),(0,3),(1,2),(1,3),(2,3) in trait_exch_pairs order.
        let exch = vec![0.11, 0.29, 0.53, 0.71, 1.13, 1.97];
        let freq = vec![0.4, 0.3, 0.2, 0.1];
        (d, exch, freq)
    }

    #[test]
    fn the_fixture_has_no_flux_tie() {
        let (d, exch, freq) = d4();
        let mut flux: Vec<f64> = trait_exch_pairs(d)
            .iter()
            .enumerate()
            .map(|(k, &(i, j))| exch[k] * freq[i] * freq[j])
            .collect();
        let n = flux.len();
        flux.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for w in flux.windows(2) {
            assert!(
                (w[1] - w[0]).abs() > 1e-6,
                "two routes carry the same flux ({} and {}) — permuting their exchangeabilities would \
                 be invisible to every invariant below",
                w[0], w[1]
            );
        }
        assert_eq!(n, 6, "D=4 must give 6 exchangeability routes, got {n}");
        // The stationary must be NON-UNIFORM too, or Λ is symmetric and a transposed index is free.
        assert!(freq.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - freq.iter().cloned().fold(f64::INFINITY, f64::min) > 0.1);
    }

    /// **Λ is REVERSIBLE w.r.t. π, its rows sum to zero, and its EXPECTED RATE is exactly 1 —
    /// three independent claims, read three different ways.**
    ///
    /// ⚠ The expected rate is assembled from the OFF-DIAGONALS (`Σ_i π_i Σ_{j≠i} Λ_ij`), NOT from
    /// `−Λ_ii`.  ⛔ Production DEFINES the diagonal as the negated off-diagonal row sum, so reading
    /// it back would make "rows sum to zero" and "unit rate" the SAME identity read twice, and the
    /// diagonal would never be checked at all.
    #[test]
    fn the_trait_generator_is_reversible_with_zero_row_sums_and_unit_expected_rate() {
        let (d, exch, freq) = d4();
        let q = build_trait_rate_matrix(d, &exch, &freq, None);

        for i in 0..d {
            for j in 0..d {
                if i == j {
                    continue;
                }
                assert!(q[i * d + j] > 0.0, "Λ[{i}][{j}] = {} is not a positive rate", q[i * d + j]);
                let lhs = freq[i] * q[i * d + j];
                let rhs = freq[j] * q[j * d + i];
                assert!((lhs - rhs).abs() < 1e-12 * lhs.max(1e-300), "detailed balance fails at ({i},{j})");
            }
            let row: f64 = (0..d).map(|j| q[i * d + j]).sum();
            assert!(row.abs() < 1e-12, "row {i} sums to {row}, not 0");
        }
        let rate: f64 = (0..d).map(|i| freq[i] * (0..d).filter(|&j| j != i).map(|j| q[i * d + j]).sum::<f64>()).sum();
        assert!((rate - 1.0).abs() < 1e-12, "the expected rate is {rate}, not 1");
    }

    /// **Each off-diagonal is `S_ij·π_j / rate` — the ENTRYWISE closed form, which is the only
    /// assertion here that can see a permuted exchangeability index.**
    ///
    /// ⛔ The normaliser is assembled INDEPENDENTLY (`Σ_i π_i Σ_{j≠i} S_ij π_j`) rather than read
    /// back off the matrix, so a wrong `scale` and a wrong `S` are separable.  ✔ Proven necessary:
    /// reversing the exchangeability vector leaves every invariant in the sibling test green and
    /// fails only this one.
    #[test]
    fn each_off_diagonal_is_the_exchangeability_times_the_target_frequency_over_the_rate() {
        let (d, exch, freq) = d4();
        let q = build_trait_rate_matrix(d, &exch, &freq, None);

        // Independently assembled S (symmetric, zero diagonal) and its unit-rate normaliser.
        let mut s = vec![0.0f64; d * d];
        for (k, &(i, j)) in trait_exch_pairs(d).iter().enumerate() {
            s[i * d + j] = exch[k];
            s[j * d + i] = exch[k];
        }
        let rate: f64 = (0..d)
            .map(|i| freq[i] * (0..d).filter(|&j| j != i).map(|j| s[i * d + j] * freq[j]).sum::<f64>())
            .sum();
        assert!(rate > 0.0, "the un-normalised expected rate is {rate}");

        for i in 0..d {
            for j in 0..d {
                if i == j {
                    continue;
                }
                let want = s[i * d + j] * freq[j] / rate;
                assert!(
                    (q[i * d + j] - want).abs() < 1e-12 * want,
                    "Λ[{i}][{j}] = {} against the closed form S_ij·π_j/rate = {want}",
                    q[i * d + j]
                );
            }
        }
        // ⛔ NON-VACUITY: the off-diagonals must be mutually DISTINCT, or a permuted index could
        //    land on an equal value and the pin would not discriminate.
        let mut offs: Vec<f64> = (0..d).flat_map(|i| (0..d).filter(move |&j| j != i).map(move |j| (i, j))).map(|(i, j)| q[i * d + j]).collect();
        offs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let ties = offs.windows(2).filter(|w| (w[1] - w[0]).abs() < 1e-9).count();
        assert_eq!(ties, 0, "{ties} pair(s) of off-diagonals are equal — a permutation could hide there");
    }

    /// **A MASKED BSSVS route is exactly ZERO, while reversibility AND the unit-rate budget
    /// survive — the masking happens BEFORE the normalisation.**
    ///
    /// ⛔ The order is the content.  Masking a route removes flux, so a generator that normalised
    /// FIRST would end up with an expected rate below 1 — still reversible, still rows-sum-zero,
    /// still finite, and silently running the trait process slow.
    #[test]
    fn a_masked_route_is_exactly_zero_and_the_unit_rate_budget_survives() {
        let (d, exch, freq) = d4();
        // Mask route (0,2) — index 1 in trait_exch_pairs order.
        let mut ind = vec![1u8; 6];
        ind[1] = 0;
        assert!(trait_indicators_connected(&ind, d), "the masked graph must still be CONNECTED, or the refusal fires instead");

        let q = build_trait_rate_matrix(d, &exch, &freq, Some(&ind));
        assert_eq!(q[2].to_bits(), 0.0_f64.to_bits(), "Λ[0][2] is {} — the mask did not zero it", q[2]);
        assert_eq!(q[2 * d].to_bits(), 0.0_f64.to_bits(), "Λ[2][0] is {} — the mask is not symmetric", q[2 * d]);

        for i in 0..d {
            let row: f64 = (0..d).map(|j| q[i * d + j]).sum();
            assert!(row.abs() < 1e-12, "masked row {i} sums to {row}");
            for j in 0..d {
                if i == j {
                    continue;
                }
                let (lhs, rhs) = (freq[i] * q[i * d + j], freq[j] * q[j * d + i]);
                assert!((lhs - rhs).abs() < 1e-12 * lhs.max(1e-300), "masked detailed balance fails at ({i},{j})");
            }
        }
        let rate: f64 = (0..d).map(|i| freq[i] * (0..d).filter(|&j| j != i).map(|j| q[i * d + j]).sum::<f64>()).sum();
        assert!((rate - 1.0).abs() < 1e-12, "the MASKED expected rate is {rate}, not 1 — normalisation ran before masking");

        // ⛔ NON-VACUITY: masking must actually MOVE the other rates, or "the budget survives" is a
        //    claim about an unchanged matrix.
        let un = build_trait_rate_matrix(d, &exch, &freq, None);
        let moved = (0..d * d).filter(|&k| (q[k] - un[k]).abs() > 1e-9).count();
        assert!(moved >= 4, "only {moved} entries moved under masking");
    }

    /// **A DISCONNECTED indicator set is refused with `−∞`, and the refusal propagates.**
    ///
    /// ⚠ The fixture isolates state 3 by cutting ALL THREE of its routes, which is the only way to
    /// disconnect a D=4 graph without also removing an edge the connectivity walk never needed.
    #[test]
    fn a_disconnected_indicator_set_is_refused() {
        let d = 4usize;
        let pairs = trait_exch_pairs(d);
        let mut ind = vec![1u8; pairs.len()];
        for (k, &(i, j)) in pairs.iter().enumerate() {
            if i == 3 || j == 3 {
                ind[k] = 0;
            }
        }
        assert!(!trait_indicators_connected(&ind, d), "the fixture is still connected");
        assert_eq!(trait_bssvs_log_prior(&ind, d, 3.0), f64::NEG_INFINITY, "a disconnected set was not refused");
        // ⛔ NON-VACUITY: the all-on set must be ACCEPTED and finite, or the refusal is unconditional.
        let all_on = vec![1u8; pairs.len()];
        assert!(trait_indicators_connected(&all_on, d));
        assert!(trait_bssvs_log_prior(&all_on, d, 3.0).is_finite());
    }

    /// **The BSSVS prior is a truncated Poisson over a uniform choice of configuration, matched
    /// against its CLOSED FORM.**
    ///
    /// `log p(δ) = [K ln μ − μ − lnΓ(K+1)] − [lnΓ(M+1) − lnΓ(K+1) − lnΓ(M−K+1)]` with `M = D(D−1)/2`.
    /// ⚠ The `lnΓ(K+1)` terms do NOT cancel in the implementation's spelling and are not cancelled
    /// here either — the reference is assembled from the two named pieces so a dropped `log_choose`
    /// is visible.
    #[test]
    fn the_bssvs_prior_matches_its_closed_form() {
        let d = 4usize;
        let pairs = trait_exch_pairs(d);
        let m = pairs.len() as f64;
        let lg = crate::numerics::gamma::log_gamma;
        let mu = 2.5_f64;
        let mut seen: Vec<f64> = Vec::new();
        // Keep the graph CONNECTED while varying K: always keep a spanning path 0-1-2-3.
        let spanning: Vec<usize> = pairs
            .iter()
            .enumerate()
            .filter(|(_, &(i, j))| (i, j) == (0, 1) || (i, j) == (1, 2) || (i, j) == (2, 3))
            .map(|(k, _)| k)
            .collect();
        assert_eq!(spanning.len(), 3, "the spanning path must be 3 edges on D=4");
        for extra in 0..=3usize {
            let mut ind = vec![0u8; pairs.len()];
            for &k in &spanning {
                ind[k] = 1;
            }
            let mut added = 0;
            for k in 0..pairs.len() {
                if added == extra {
                    break;
                }
                if ind[k] == 0 {
                    ind[k] = 1;
                    added += 1;
                }
            }
            assert!(trait_indicators_connected(&ind, d));
            let k_on = ind.iter().filter(|&&x| x > 0).count() as f64;
            let want = (k_on * mu.ln() - mu - lg(k_on + 1.0)) - (lg(m + 1.0) - lg(k_on + 1.0) - lg(m - k_on + 1.0));
            let got = trait_bssvs_log_prior(&ind, d, mu);
            assert!((got - want).abs() < 1e-12, "K={k_on}: prior {got} vs the closed form {want}");
            seen.push(got);
        }
        // ⛔ NON-VACUITY: at least TWO of the four K-values must give distinguishable priors.  ⚠ The
        //    floor is PAIR-EXISTENTIAL, not pair-universal: `f(K)` is not monotone in K and two
        //    K-values can coincide for an ordinary μ (at μ² = 3 the K=5 and K=3 cases are EXACTLY
        //    equal), so requiring every pair to differ makes the test fail on arithmetic rather than
        //    on a defect.
        let spread = seen.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
            - seen.iter().cloned().fold(f64::INFINITY, f64::min);
        assert!(spread > 0.1, "the four K-values span only {spread} — the prior barely reads K");
    }
}

// ★ The CHECKPOINT pair for this file's residents, generated from ONE field list each so the
// capture and the restore cannot disagree about which groups travel.  See
// `engine::checkpoint` for the rule and `engine::residents` for the census that checks it.
crate::impl_resident_state!(TraitModel, sampled, adapt);

