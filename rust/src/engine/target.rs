//! Target assembly: priors, `SubFactor`/`IndelFactor`, `engine_likelihood`/`engine_prior`, normal draws, score-accept helpers.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

/// Port of `ts/priors.ts exponentialBranchLengthPrior`: the iid `Exp(rate)` per-branch
/// length prior `Σ_b [ln(rate) − rate·ℓ_b]` (−∞ if any branch length is non-positive or
/// non-finite).  `rate = None` ⇒ the prior is absent (contributes 0), so a run without
/// `--bl-prior-rate` is byte-identical to the no-prior chain.
pub(crate) fn log_bl_prior(h: &(impl HistoryRead + ?Sized), rate: Option<f64>) -> f64 {
    let rate = match rate {
        Some(x) => x,
        None => return 0.0,
    };
    let log_rate = rate.dln();
    let mut s = 0.0;
    // Sum in CANONICAL sorted-BranchKey order (NOT FxHashMap iteration order) so the sum is
    // content-determined + bit-identical to the TS `exponentialBranchLengthPrior` (canonicalized to
    // match) — the same non-canonical-order fix as `log_indel_history` (a840f559).  Rust `BranchKey`
    // (min<<32|max) and TS (min·2²⁶+max) both sort min-major/max-minor, so the ordering agrees.
    let mut keys: Vec<BranchKey> = h.branch_length_keys();
    keys.sort_unstable();
    for bk in keys {
        let ell = h.branch_length(bk);
        if !(ell > 0.0) || !ell.is_finite() {
            return f64::NEG_INFINITY;
        }
        s += log_rate - rate * ell;
    }
    s
}

/// Port of `ts/substmodels/indel-rates.ts indelRatesPrior` log-density in stored (λ,μ,r)
/// coords: `ln(h) − h·λ + ln(λ) − 2·ln(μ) − logKNorm` (the λ/μ² Jacobian from (λ,λ/μ,r)→(λ,μ,r)),
/// `−∞` out of support (λ>0, μ>0, 0<κ=λ/μ<kappaMax, 0<r<1).  The `indel` tuple is `(h, kappaMax)`:
/// `kappaMax` is the `--indel-kappa-max` upper bound of the `U(0,kappaMax)` prior on κ (the TS
/// `kappaRange=[0,kappaMax]`, `kLo=0` always); `logKNorm = ln(kappaMax)` (= TS `Util.log(kHi−kLo)`).
/// At the DEFAULT `kappaMax = 1.0`: support `κ<1`, `logKNorm = ln(1) = 0` ⇒ BYTE-IDENTICAL to the
/// pre-flag path.  `indel = None` ⇒ the term is absent (contributes 0).
pub(crate) fn log_indel_rates_prior(lam: f64, mu: f64, r: f64, indel: Option<(f64, f64)>) -> f64 {
    let (h, kappa_max) = match indel {
        Some(x) => x,
        None => return 0.0,
    };
    let kappa = if mu > 0.0 { lam / mu } else { -1.0 };
    if !(lam > 0.0 && mu > 0.0 && kappa > 0.0 && kappa < kappa_max && r > 0.0 && r < 1.0) {
        return f64::NEG_INFINITY;
    }
    h.dln() - h * lam + lam.dln() - 2.0 * mu.dln() - kappa_max.dln()
}

/// §A0 Seam 1 — the SUBSTITUTION half of the likelihood target.  `Folded` is the ordinary mixture
/// generator (`q/π/mix`), scored by `log_sub_history_mix` (bit-identical to the pre-seam call).  A
/// substitution-override plugin (CAT, RASER, codon-site-ω, branch-ω, MutSel — the TS
/// `factorOverride('substitution-felsenstein')`) adds an `Override(&dyn SubOverride)` arm here; the
/// moves keep their raw `q/π` for the PROPOSAL HMM / carried-CLV scorer (the base/scorer generator,
/// [[align-proposal-base-vs-current-sub]]) while THIS factor scores the TARGET re-score.  Borrows the
/// caller's slices — no clone, no per-eval alloc.
pub(crate) enum SubFactor<'a> {
    Folded { q: &'a [f64], pi: &'a [f64], mix: MixtureCfg },
    /// codon-site-ω (`--sample-site-omega`): the per-COLUMN ω-mixture override — `Σ_col ColumnLogProb(col |
    /// Q^(z_col))` reading the resident's coord-key→cell z-map (the TS `codonSiteOmegaPrior` subOverride).
    /// Distinct from Folded (no single q; per-column grid dispatch); the `table` arg is unused (codon default).
    SiteOmega(&'a SiteOmegaResident),
    /// branch-ω (`--branch-omega`): the per-BRANCH ω-model override — the masked Felsenstein peel where each
    /// branch uses its class's GY94 generator (the TS `branchOmegaPrior` subOverride / `computeLogSubBranchwise`).
    BranchOmega(&'a BranchOmegaResident),
    /// branch-site-ω (`--branch-site-omega`): the per-COLUMN 4-class × per-BRANCH masked override — the assigned
    /// site-class's masked Felsenstein peel per column (the TS `branchSiteOmegaPrior` subOverride).
    BranchSiteOmega(&'a BranchSiteOmegaResident),
    /// MutSel-sites (`--sample-mutsel-sites`): the per-COLUMN K-class profile mixture — `Σ_col ColumnLogProb(col |
    /// Q(F^{(z_col)}))` over the K SAMPLED AA fitness profiles (the TS `mutSelSitesPrior` subOverride).
    MutSelSites(&'a MutSelSitesResident),
    /// CAT (`--sample-cat`): the per-COLUMN growable-K DP profile mixture — `Σ_col ColumnLogProb(col |
    /// Q^(z_col))` over the occupied class profiles (the TS `catPoissonPrior` subOverride).
    Cat(&'a CatResident),
    /// Partitions (`--partition`): the GIVEN-label per-column category selector — each column peeled under its
    /// category's generator (base Q [linked] or Q_k [unlinked]) with r_k-scaled branch lengths (TS `partitionRatePrior`).
    Partition(&'a PartitionResident),
    /// C-mixture (`--sample-cmixture`): the immutable site-class PROFILE mixture (LG+C) — the C-block
    /// augmented peel `Σ_col log Σ_c w_c·f_c` over per-class Q_c=ρ·π^c (the TS folded BlockyRateMatrix).
    CMixture(&'a CMixtureResident),
    /// TKF-DP cap-2 (`--sample-tkfdp`): the Potts column-clustering cluster-aware sub likelihood — per cluster
    /// `fSub` (profile-mixture singleton peel) + `fCoupExcess` (pair pPmarg − Σ singletons) under the FIXED
    /// partition (the TS `clusterAwareSubstitutionLogL`; §A1 Inc 2).
    TkfDp(&'a TkfDpResident),
    /// RASER per-site ν (`--sample-raser-persite`): the per-COLUMN ν-mixture override — `Σ_col ColumnLogProb(col |
    /// Q^(z_col))` over the FIXED ν-grid of m·A COMPOUND generators, reading the resident's coord-key→cell z-map
    /// (the TS `raserPerSitePrior` subOverride).  Twin of SiteOmega; `table` is the m·A leaf-broadcast CSR.
    SiteNu(&'a SiteNuResident),
}
impl SubFactor<'_> {
    #[inline]
    pub(crate) fn log_sub(&self, h: &History, table: &ObsTable) -> f64 {
        match self {
            // C2a: RESULT-LEVEL substitution tempering `logSub·(1/T_sub)` (`ts/mcmc.ts` `invT_sub·felsenstein`,
            // line 1147) for the common replica substitution models (base / +Γ / +I / GTR — all Folded).
            // `mix.t_sub == 1` ⇒ byte-identical.
            //
            // ⛔⛔ THE NINE OWNER ARMS BELOW DO **NOT** TEMPER, and the reference DOES
            // (`ts/mcmc.ts` wraps the subOverride in `temperSubLogL(invT_sub, …)`).  So an owner
            // that reached a non-1 `T_sub` would make the native silently ignore the tempering
            // while the reference applied it — a cross-tier disagreement with no error anywhere.
            //
            // ⚠ This comment used to call that "an exotic combination", which UNDERSTATES it and
            // invites someone to lift a refusal without noticing.  It is not exotic: it is
            // UNREACHABLE, by two independent refusals, and that is now a CHECKED fact —
            // `move_classes.rs::sub_tempering_reachability`.  There are exactly two routes to a
            // non-1 `T_sub`: `--replica` (per-rung `temperature_sub`) and `betaPower` (which has
            // written this same axis since 2026-12-16).  Replica refuses all nine via
            // `carried_across_replica_blocks: false`; `marginal-likelihood` accepts none of them.
            // ⇒ the three owners replica DOES carry (`--sample-raser`, `--sample-mutsel`,
            // `--sample-gy-omega`) are exactly the three that own the generator by MUTATING `q`/
            // `pi`, so they take THIS arm and are tempered correctly.
            //
            // ⛔ IF YOU LIFT EITHER REFUSAL for one of the nine, you must temper its arm in the
            // same change — the guard above will go red until you do.
            SubFactor::Folded { q, pi, mix } => temper_logsub(log_sub_history_mix(h, q, pi, *mix, table), mix.t_sub),
            SubFactor::SiteOmega(rs) => rs.log_sub(h, table),
            SubFactor::BranchOmega(rs) => rs.log_sub(h, table),
            SubFactor::BranchSiteOmega(rs) => rs.log_sub(h, table),
            SubFactor::MutSelSites(rs) => rs.log_sub(h, table),
            SubFactor::Cat(rs) => rs.log_sub(h, table),
            SubFactor::Partition(rs) => rs.log_sub(h, table),
            SubFactor::CMixture(rs) => rs.log_sub(h, table),
            SubFactor::TkfDp(rs) => rs.log_sub(h), // cap-2 cluster-aware sub (table unused — profile mixture, canonical residues)
            SubFactor::SiteNu(rs) => rs.log_sub(h, table),
        }
    }
}

/// Cluster A — the resident per-column / per-branch / cluster substitution OWNERS, as ONE all-`Copy`
/// pure-data descriptor (nine shared refs).  Replaces nine positional `Option<&…>` arguments at every
/// factor-dispatch and owner-prior site, so the dispatch is written ONCE
/// ([`SubOwnerRef::sub_factor`]) and the owner prior ONCE ([`owner_log_prior`]) instead of being
/// re-spelled at ~16 call sites and in two "KEEP IN SYNC" thirteen-arm if/else chains.
///
/// These nine are the owners that install a `'substitution-felsenstein'` factor OVERRIDE and are
/// therefore [`SubFactor`] TAGS.  `gtr` / `gy94` / `raser` / `mutsel` are deliberately absent: they own
/// the generator by MUTATING the resident `q`/`pi`, so `SubFactor::Folded { q, pi }` already IS their
/// correct factor.  (They do contribute an owner PRIOR — hence [`owner_log_prior`]'s extra arguments.)
#[derive(Clone, Copy, Default)]
pub(crate) struct SubOwnerRef<'a> {
    pub(crate) site_omega: Option<&'a SiteOmegaResident>,
    pub(crate) branch_omega: Option<&'a BranchOmegaResident>,
    pub(crate) branch_site_omega: Option<&'a BranchSiteOmegaResident>,
    pub(crate) mutsel_sites: Option<&'a MutSelSitesResident>,
    pub(crate) cat: Option<&'a CatResident>,
    pub(crate) partition: Option<&'a PartitionResident>,
    pub(crate) cmixture: Option<&'a CMixtureResident>,
    pub(crate) tkfdp: Option<&'a TkfDpResident>,
    pub(crate) site_nu: Option<&'a SiteNuResident>,
}

impl<'a> SubOwnerRef<'a> {
    /// Build the core-move substitution factor: one of the per-column/per-branch ω overrides when its
    /// resident is active (mutually exclusive — all own the substitution factor), else the ordinary
    /// `Folded` generator.  Used at the treeScale/branchSlide (+ param) cur_ll sites so those moves
    /// re-score through the override.  `SubOwnerRef::default()` (all `None`) returns EXACTLY
    /// `Folded { q, pi, mix }` — the identity relied on wherever a folded chain is guaranteed.
    #[inline]
    pub(crate) fn sub_factor(&self, q: &'a [f64], pi: &'a [f64], mix: MixtureCfg) -> SubFactor<'a> {
        match (
            self.site_omega,
            self.branch_omega,
            self.branch_site_omega,
            self.mutsel_sites,
            self.cat,
            self.partition,
            self.cmixture,
            self.tkfdp,
            self.site_nu,
        ) {
            (Some(rs), _, _, _, _, _, _, _, _) => SubFactor::SiteOmega(rs),
            (_, Some(rs), _, _, _, _, _, _, _) => SubFactor::BranchOmega(rs),
            (_, _, Some(rs), _, _, _, _, _, _) => SubFactor::BranchSiteOmega(rs),
            (_, _, _, Some(rs), _, _, _, _, _) => SubFactor::MutSelSites(rs),
            (_, _, _, _, Some(rs), _, _, _, _) => SubFactor::Cat(rs),
            (_, _, _, _, _, Some(rs), _, _, _) => SubFactor::Partition(rs),
            (_, _, _, _, _, _, Some(rs), _, _) => SubFactor::CMixture(rs),
            (_, _, _, _, _, _, _, Some(rs), _) => SubFactor::TkfDp(rs),
            (_, _, _, _, _, _, _, _, Some(rs)) => SubFactor::SiteNu(rs),
            (None, None, None, None, None, None, None, None, None) => SubFactor::Folded { q, pi, mix },
        }
    }

    /// Is ANY of the nine resident — i.e. does this chain install a TS `'substitution-felsenstein'`
    /// factor OVERRIDE through one of the per-column / per-branch owners?
    ///
    /// Exists so that "does the TS reference have a non-empty `factorOverrides`?" — the gate on the
    /// reattach-weight carried-CLV fast path (TS `useFastLogSub`) and on several other
    /// override-sensitive seams — is asked ONCE against this struct instead of re-spelled as a
    /// per-call-site `a.is_none() && b.is_none() && …` hand-list.  Adding an owner FIELD above is then
    /// enough; no call site needs editing.
    #[inline]
    pub(crate) fn is_factor_override(&self) -> bool {
        self.site_omega.is_some()
            || self.branch_omega.is_some()
            || self.branch_site_omega.is_some()
            || self.mutsel_sites.is_some()
            || self.cat.is_some()
            || self.partition.is_some()
            || self.cmixture.is_some()
            || self.tkfdp.is_some()
            || self.site_nu.is_some()
    }
}

/// Cluster A — the ONE active substitution-OWNER prior term, as a pure tag dispatch.
///
/// This replaces the two verbatim thirteen-arm if/else chains (`EngineState::log_prior_full`'s
/// `owner_prior` and `run_move`'s `owner_prior`, the second of which literally carried a "KEEP IN SYNC"
/// comment).  The owners are MUTUALLY EXCLUSIVE (asserted in `EngineState::new`), so the chain returns a
/// single scalar; the arm ORDER is preserved exactly.
///
/// `mutsel` / `raser` are passed separately because they own the generator by mutating `q` rather than
/// by being a [`SubFactor`] tag (see [`SubOwnerRef`]); GY94 + GTR priors ride inside `engine_prior`.
///
/// ⚠ This returns the owner term ALONE.  It must NOT be folded into the surrounding prior sum in any
/// new order: the flat left-fold `(((engine_prior + owner) + mixdom) + bl) + dated` is what makes a
/// combined chain bit-identical to TS `sumPrior` (f64 addition is non-associative — task #83).
pub(crate) fn owner_log_prior(
    o: &SubOwnerRef,
    mutsel: Option<&MutSelModel>,
    raser: Option<&RaserModel>,
    h: &History,
) -> f64 {
    if let Some(rs) = o.site_omega {
        site_omega_log_prior(rs, h)
    } else if let Some(rs) = o.branch_omega {
        branch_omega_log_prior(rs)
    } else if let Some(rs) = o.branch_site_omega {
        branch_site_omega_log_prior(rs, h)
    } else if let Some(rs) = o.mutsel_sites {
        mutsel_sites_log_prior(rs, h)
    } else if let Some(rs) = o.cat {
        cat_log_prior(rs, h)
    } else if let Some(rs) = o.partition {
        partition_log_prior(rs)
    } else if let Some(rs) = o.cmixture {
        cmixture_log_prior(rs)
    } else if let Some(rs) = o.tkfdp {
        rs.owner_log_prior(h) // cap-2 crp + Potts + α_z prior (the substitution-owner prior)
    } else if let Some(rs) = o.site_nu {
        site_nu_log_prior(rs, h) // raserPerSite Dir(δ) weights + Σ n_g·ln w_g
    } else if let Some(ms) = mutsel {
        mutsel_scalar_prior(&ms.sampled.fitness, &ms.cfg.free_indices, ms.prior.fitness_prior_sd, ms.sampled.kappa, ms.prior.kappa_shape, ms.prior.kappa_rate, ms.cfg.sample_kappa)
    } else if let Some(rs) = raser {
        raser_scalar_prior(rs.sampled.nu, rs.sampled.alpha, rs.prior.nu_shape, rs.prior.nu_rate, rs.prior.alpha_shape, rs.prior.alpha_rate, rs.cfg.sample_alpha)
    } else {
        0.0
    }
}

/// §A0 Seam 1 — the INDEL half of the likelihood target.  `Rates` is the ordinary TKF92 per-branch
/// indel score (bit-identical to the pre-seam call).  An indel-override plugin (Electric Monk ⇒ a
/// `ConstantZero` arm, MixFrag ⇒ a per-branch pair-HMM — the TS `factorOverride('indel-pairhmm')`)
/// adds its arm here.
pub(crate) enum IndelFactor<'a> {
    /// `temp_indel` = C2a MC³ indel-axis temperature `T_indel` (1.0 ⇒ untempered); PER-TRANSITION scaling
    /// of the base-TKF92 pair-HMM (woven into `log_indel_history`).
    Rates { lambda: f64, mu: f64, r: f64, temp_indel: f64 },
    /// Electric Monk (`--electric-monk`): the indel model is OFF ⇒ `logIndel ≡ 0` everywhere (the TS
    /// `factorOverride('indel-pairhmm')` returning a constant 0).  Carries no state — a proper variant,
    /// not a flag.  The TKF92 joint pair-HMM + the `(deg−1)` root-length correction never even build.
    ConstantZero,
    /// MixFrag (`--mixfrag`): a finite fragment-type mixture replaces TKF92's single fragment-extension
    /// `r` (the TS `factorOverride('indel-pairhmm')` = `mixfragIndelScore`).  λ/μ are the CURRENT chain
    /// rates; the mixture is resident (borrowed from `EngineState`).  Scored by [`mixfrag_indel_score`].
    /// `temp_indel`: as `Rates`, but a factorOverride (MixFrag) is tempered RESULT-LEVEL (`ts/mcmc.ts`
    /// line 1060 `invT_indel·indelOverride`), NOT per-transition — the EvolMoves override convention.
    Override { lambda: f64, mu: f64, mixture: &'a crate::models::mixfrag::MixFragMixture, temp_indel: f64 },
}
impl IndelFactor<'_> {
    #[inline]
    pub(crate) fn log_indel(&self, h: &(impl HistoryRead + ?Sized)) -> f64 {
        match self {
            IndelFactor::Rates { lambda, mu, r, temp_indel } => log_indel_history(h, *lambda, *mu, *r, *temp_indel),
            IndelFactor::ConstantZero => 0.0,
            IndelFactor::Override { lambda, mu, mixture, temp_indel } => {
                let v = mixfrag_indel_score(h, *lambda, *mu, mixture);
                if *temp_indel == 1.0 { v } else { v / *temp_indel }
            }
        }
    }
    /// True iff this is the ordinary base-TKF92 indel (no `indel-pairhmm` factorOverride).  An override
    /// (Electric Monk / MixFrag) makes TS's `factorOverrides.size > 0`, which DISABLES the reattach-weight
    /// carried-CLV fast path (`useFastLogSub`, mcmc-runner.ts:3141) — so the engine must gate on this too,
    /// else it scores the reattach weight's logSub via the fast peel where TS uses the exact peel (a ~1e-14
    /// fast-vs-exact divergence surfaced by the MixFrag chain).
    #[inline]
    pub(crate) fn is_rates(&self) -> bool {
        matches!(self, IndelFactor::Rates { .. })
    }
}

/// The LIKELIHOOD only (`logSub + logIndel`) — the quantity the runner CARRIES as `currentLL`
/// (`ts/mcmc-runner.ts:3967` `evalLL`), SEPARATE from the prior.  This separation is load-bearing
/// for bit-identity: the runner computes `logHR = op + (newLL − currentLL) + (newPrior − currentPrior)`
/// so the prior terms cancel to EXACTLY 0 when unchanged (align/topology) and the sampled prior enters
/// as its own clean delta (param moves).  Folding the prior into the likelihood target — as the old
/// `engine_full_target` did — loses ~1e-14 in the `(L+P)−(L+P)` catastrophic cancellation.
///
// ── §A5 Lemey discrete-trait phylogeography CTMC (ts/phylogeo/trait-ctmc.ts) — NUMERIC CORE ──────────
// An ADDITIVE third likelihood factor: a reversible D-state trait CTMC Felsenstein on ONE trait "column"
// (leaf traits from leafAnnotations; internals marginalised), unit-rate-normalised with the absolute scale
// in `trait.rate` × branch lengths.  The term's logProb carries the PARAM PRIORS (Dir exch + Dir freq +
// Gamma rate + BSSVS); the trait DATA likelihood is a `likelihoodFactorOverride` the runner ADDS to the
// (tempered) target.  This block is the self-contained, cargo-verifiable core + term-op math (bit-faithful
// to the TS by construction, reusing the engine's reversible-Felsenstein primitives); it is
// `#[allow(dead_code)]` until the parent threads it (the invasive part — `engine_likelihood`'s 41 call
// sites gain a trait factor, + the 4 term-op dispatch arms — lands via the build→gate loop, spec in the
// fork report).


/// §A5 diagnostic VALUE export: the trait-CTMC Felsenstein log-likelihood of a history under a trait
/// config — for the direct parity gate vs TS `traitLogLikelihood` on EVOLVED (spliced-topology) histories
/// (the term-op/§A5 gates only exercise the h0 topology). `NaN` on an empty/invalid trait config.
pub fn engine_trait_loglik_impl(d: &HistoryData, trait_json: &str) -> f64 {
    match parse_trait(trait_json) {
        Some(tm) => trait_log_likelihood(&History::from_data(d), &tm),
        None => f64::NAN,
    }
}

/// §A2 INC-3 diagnostic VALUE export: run the branch-site-ω born-only column repair (the
/// `onHistoryProposed` hook) on a GIVEN (old,new) history pair + branch-site wire + base generator q/pi
/// + seed, returning a JSON `{"log_hr": <f64>, "z_patch": [[coordKey, "class"], ...]}` where `log_hr` is
/// the FULL repair Hastings correction INCLUDING the `ℓ_base` subtraction (= TS
/// `branchSiteColumnChangingRepair.logHR`) and `z_patch` is the serialized repaired class map (coord-key →
/// class, sorted by key).  The direct value gate vs TS — the non-vacuous proof of record, independent of
/// the crashing gapped-codon realign kernel (the §A5c-style bisection).  `base_q`/`base_pi` = GY94(ω=1).
pub fn engine_branch_site_repair_probe_impl(
    old: &HistoryData, newd: &HistoryData, bs_wire_json: &str, base_q: &[f64], base_pi: &[f64], seed: u32,
) -> String {
    let rs = match parse_branch_site_omega_json(bs_wire_json) {
        Some(r) => r,
        None => return "{\"err\":\"bad bs wire\"}".to_string(),
    };
    let h = History::from_data(old);
    let h_prime = History::from_data(newd);
    let table = ObsTable::default();
    let mut child = MersenneTwister::new(seed);
    let rep = branch_site_column_changing_repair(&h, &rs, &h_prime, &mut child, &table);
    let l_base_new = log_sub_history(&h_prime, base_q, base_pi, &table);
    let l_base_old = log_sub_history(&h, base_q, base_pi, &table);
    let hook = (rep.l_bs_new - l_base_new) - (rep.l_bs_old - l_base_old) + (rep.rev_seat - rep.fwd_seat);
    let mut pairs: Vec<(&String, usize)> = rep.new_z_map.iter().map(|(k, v)| (k, *v)).collect();
    pairs.sort_by(|a, b| a.0.cmp(b.0)); // deterministic (sorted by coord key)
    let mut z_items = String::new();
    for (i, (k, v)) in pairs.iter().enumerate() {
        if i > 0 {
            z_items.push(',');
        }
        // serde_json::to_string(k) quotes the key (handles escaping); the class as a JSON string.
        z_items.push_str(&format!("[{},\"{}\"]", serde_json::to_string(k).unwrap(), v));
    }
    let hr_json = if hook.is_finite() { format!("{}", hook) } else { "null".to_string() };
    format!("{{\"log_hr\":{},\"z_patch\":[{}]}}", hr_json, z_items)
}

/// §A0 Seam 1: dispatches through [`SubFactor`]/[`IndelFactor`] so a plugin can override either half.
/// The `sub + indel` association (sub first) is the bit-identity contract; preserve it.
pub(crate) fn engine_likelihood(h: &History, sub: &SubFactor, indel: &IndelFactor, table: &ObsTable, trait_model: Option<&TraitModel>) -> f64 {
    // The trait-CTMC DATA likelihood (ts traitCTMCTerm's `'trait-ctmc'` LikelihoodFactorOverride) is an
    // ADDITIVE third factor on the tempered chain target — it enters `cur_ll`/`new_ll` at EVERY call site
    // (all 40 are chain-target computations), so a tree/bl/align move's accept tracks its tree/bl
    // dependence.  `None` (no trait model) ⇒ +0 exactly ⇒ byte-identical to the pre-trait engine.
    sub.log_sub(h, table) + indel.log_indel(h) + trait_model.map_or(0.0, |tm| trait_log_likelihood(h, tm))
}

/// GTR prior arguments `(exch, freq, a_rho, b_rho, a_pi)` for [`engine_prior`]; `None` ⇒ no GTR term
/// (contributes +0 exactly).  A borrowed view so a GTR arm can pass the PROPOSED exch/freq for `newPrior`
/// and the resident ones for `curPrior` without a clone of the model.
pub(crate) type GtrPriorArgs<'a> = Option<(&'a [f64], &'a [f64], f64, f64, f64)>;

/// The substitution/indel/branch-length prior subtotal (the runner's `sumPrior` restricted to the
/// engine_prior families) in the EXACT CLI `priorTerms` REGISTRATION order (`ts/run-analysis.ts`):
/// gtr → gamma(α) → invariable(β) → indel-rates → gy94 → branch-length.  f64 addition is non-associative,
/// so a 3+-substitution-family model (notably GTR+I+G) needs THIS grouping — `(gtr+α)+β`, NOT the earlier
/// `(β+α)+gtr` — to be bit-identical to runMCMC's flat `sumPrior` left-fold (task #83).  Each absent term
/// is +0 (exact).  Callers add any active substitution-OWNER term + the MixDom param prior AFTER this, and
/// fold the Mode-2 dated terms on last (CLI order; see `mode2_log_prior_onto` / `param_prior_resident`).
/// Does NOT depend on the generator q/π (the prior is over the raw params), only on the history (bl) + the params.
pub(crate) fn engine_prior(
    h: &(impl HistoryRead + ?Sized), lambda: f64, mu: f64, r: f64,
    bl_prior_rate: Option<f64>, indel_prior_h: Option<(f64, f64)>, sub: SubModel, gtr: GtrPriorArgs, gy94: Gy94PriorArgs,
) -> f64 {
    let gtr_prior = match gtr {
        None => 0.0,
        Some((e, f, ar, br, ap)) => gtr_full_prior(e, f, ar, br, ap),
    };
    // The +Γ (gamma shape α) and +I (invariable p_inv β) priors, kept SEPARATE so the full sum below
    // folds them in the exact CLI `priorTerms` registration order.  run-analysis.ts registers the
    // substitution priors as: gtr → gamma(α) → invariable(β) → indel → [one substitution-owner / gy94]
    // → bl.  f64 addition is non-associative, so a model with 3+ simultaneously-active substitution
    // families — notably GTR+I+G, the commonest empirical nucleotide model — needs THIS grouping to be
    // bit-identical to runMCMC's `sumPrior` left-fold.  (An earlier (β+α)+gtr grouping diverged ~1e-15
    // from the CLI's (gtr+α)+β; see task #83.)  Two-family reorderings stay bit-identical by IEEE
    // addition commutativity, so this is byte-neutral for every ≤2-substitution-family config.
    let (alpha_prior, beta_prior) = match sub.moves {
        Some(sm) => (
            if sm.has_gamma { log_alpha_prior_exp(sub.mix.gamma_alpha, sm.alpha_prior_rate) } else { 0.0 },
            if sm.has_invariable { log_beta_density(sub.mix.p_inv, sm.beta_a, sm.beta_b) } else { 0.0 },
        ),
        None => (0.0, 0.0),
    };
    // GY94 sits in the substitution-owner slot (registered AFTER indel in the CLI order); mutually
    // exclusive with GTR (both own the substitution generator) ⇒ at most one of gtr_prior/gy94_prior
    // is non-zero, so GTR's leading position and GY94's post-indel position never both bind at once.
    let gy94_prior = match gy94 {
        None => 0.0,
        Some((om, ka, osh, ort, ksh, krt, sk)) => gy94_full_prior(om, ka, osh, ort, ksh, krt, sk),
    };
    gtr_prior + alpha_prior + beta_prior + log_indel_rates_prior(lambda, mu, r, indel_prior_h) + gy94_prior + log_bl_prior(h, bl_prior_rate)
}

/// Standard-normal variate by Box-Muller, byte-identical to `ts/substmodels/indel-rates.ts
/// sampleNormal`: `u1 = max(1e-300, rng())`, `u2 = rng()`, `√(−2 ln u1)·cos(2π u2)` (the
/// `ln`/`cos` are the same wasm `libm` `detmath` binds to ⇒ bit-identical under WASM).
pub(crate) fn sample_normal(rng: &mut MersenneTwister) -> f64 {
    let u1 = rng.random().max(1e-300);
    let u2 = rng.random();
    (-2.0 * u1.dln()).sqrt() * (2.0 * std::f64::consts::PI * u2).dcos()
}

/// Standard-normal by Box-Muller, byte-identical to `ts/mcmc-runner.ts standardNormal` — the
/// reattachMTM/pendant generator, DISTINCT from `sample_normal` (indel): it RESAMPLES `u` until
/// `u > 0` (a `while` loop consuming extra rng draws on the u=0 case MT19937 can produce, ~1/2³²)
/// rather than clamping to 1e-300, so its rng budget differs from `sample_normal` on that draw.
/// Never conflate the two — the pendant multiplier MUST use this.
pub(crate) fn standard_normal<R: FnMut() -> f64>(rng: &mut R) -> f64 {
    let mut u = rng();
    while u <= 0.0 {
        u = rng();
    }
    (-2.0 * u.dln()).sqrt() * (2.0 * std::f64::consts::PI * rng()).dcos()
}

/// Port of `ts/mcmc-runner.ts logNormalMultiplierSample`: `source·exp(σ·standard_normal())` — the
/// reattachMTM resampled-pendant proposal (`ℓ_mx = ℓ_jx·exp(σ·N)`).  1 pendant draw (via standard_normal).
pub(crate) fn log_normal_multiplier_sample<R: FnMut() -> f64>(rng: &mut R, source: f64, sigma: f64) -> f64 {
    source * (sigma * standard_normal(rng)).dexp()
}

/// Port of `ts/mcmc-runner.ts logNormalMultiplierLogDensity`: `log q(target | source)` for
/// `target = source·exp(σ·N)` (⇒ `log target ∼ N(log source, σ)`, carrying the `−log target`
/// Jacobian).  `−∞` on a non-positive length (out of support).
pub(crate) fn log_normal_multiplier_log_density(target: f64, source: f64, sigma: f64) -> f64 {
    if !(target > 0.0) || !(source > 0.0) {
        return NEG_INF;
    }
    let z = (target.dln() - source.dln()) / sigma;
    -target.dln() - sigma.dln() - 0.5 * (2.0 * std::f64::consts::PI).dln() - 0.5 * z * z
}

/// Validation entry: the logNormal-multiplier pendant sample (fresh MT19937 `seed`) + its reverse
/// log-density, for a bit-check vs TS `logNormalMultiplierSample`/`logNormalMultiplierLogDensity`.
pub fn engine_log_normal_multiplier(source: f64, sigma: f64, target: f64, seed: u32) -> String {
    let mut rng = MersenneTwister::new(seed);
    let sampled = log_normal_multiplier_sample(&mut || rng.random(), source, sigma);
    let density = log_normal_multiplier_log_density(target, source, sigma);
    format!("{{\"sampled\":{sampled:?},\"density\":{density:?}}}")
}

/// The INITIAL log-space slide width for every indel axis (`ts/substmodels/indel-rates.ts`
/// `kappaSigma`/`rateSigma`/`rSigma` default 0.3).  σ is ADAPTED per axis by [`EngineState::step`]
/// (the iter-99 finalise, even at burnIn=0 — see that method); `EngineState.indel_sigma` holds the
/// live per-axis widths.  `burnIn>0`'s multiple adaptations are DEFERRED (no burnIn param).
pub(crate) const SIGMA_INDEL: f64 = 0.3;

/// One decorrelated indel-parameter slide (axis 2 = κ=λ/μ holding μ; 3 = scale λ,μ by
/// `s=e^{σz}`; 4 = r), a port of the three `IndelSlideOperator` `step` strategies.  Returns
/// the proposed `[λ,μ,r]` and the proposal Hastings ratio (the transform Jacobian).
pub(crate) fn indel_axis_step(axis: u8, lam: f64, mu: f64, r: f64, z: f64, sigma: f64) -> ([f64; 3], f64) {
    let lg = |x: f64| (x / (1.0 - x)).dln();
    let expit = |y: f64| 1.0 / (1.0 + (-y).dexp());
    match axis {
        2 => {
            let kappa = lam / mu;
            let kn = expit(lg(kappa) + sigma * z);
            // W6.A-13 (#198): the HR in LOGIT space — `1 − κ` is never materialised.  See
            // `numerics::math::kappa_logit_slide_log_hr` for the identity and the measured table.
            ([kn * mu, mu, r], crate::numerics::math::kappa_logit_slide_log_hr(kappa, sigma * z))
        }
        3 => {
            let s = (sigma * z).dexp();
            ([lam * s, mu * s, r], 2.0 * s.dln())
        }
        _ => {
            let rn = expit(lg(r) + sigma * z);
            ([lam, mu, rn], ((rn * (1.0 - rn)) / (r * (1.0 - r))).dln())
        }
    }
}

/// Apply a branch-length change set to `h`, score the LIKELIHOOD (+ the prior DELTA), draw the
/// accept `ln(rng())`, accept iff `ln(u) < hr + (newLL − curLL) + (newPrior − curPrior)`, and
/// REVERT on reject.  Returns `(new_curLL [likelihood], logAccept, accepted)`.  `cur_ll` is the
/// CARRIED likelihood.  Mirrors the runner's `execute` accept exactly (the accept draw comes AFTER
/// the move's own proposal draws).  For treeScale/branchSlide only the branch-length prior differs
/// (others cancel), so `newPrior − curPrior = 0` when `--bl-prior-rate` is absent.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_score_accept(
    h: &mut History, changes: &[(BranchKey, f64)], hr: f64, cur_ll: f64,
    rng: &mut MersenneTwister, q: &[f64], pi: &[f64], lambda: f64, mu: f64, r: f64,
    bl_prior_rate: Option<f64>, indel_prior_h: Option<(f64, f64)>, sub: SubModel, gtr: GtrPriorArgs, gy94: Gy94PriorArgs, caps: CapCfg, table: &ObsTable,
    indel_factor: &IndelFactor, owner: SubOwnerRef, owner_prior: f64,
    trait_ref: Option<&TraitModel>) -> (f64, f64, bool) {
    let old: Vec<(BranchKey, f64)> = changes.iter().map(|&(bk, _)| (bk, *h.branch_length.get(&bk).unwrap())).collect();
    // `owner_prior` = the active substitution-OWNER term's prior NOT already inside `engine_prior` (site-ω /
    // branch-ω / mutsel / raser; GY94 & GTR ride in engine_prior via their args; 0 when none active).  A
    // branch-length move leaves it CONSTANT, but it must still be INCLUDED in both cur/new prior so the runner's
    // `sumPrior(proposed) − currentPrior = (E_new + O) − (E_cur + O)` cancels it BIT-EXACTLY — dropping it makes
    // `(E_new+O)−(E_cur+O)` (TS) vs `E_new−E_cur` (engine) diverge by ~1e-15 when a bl/indel prior E is also
    // active (adversarial-review Finding 1).  Zero ⇒ byte-identical to the pre-fix path.
    // ★ W6.A-9 (T0.1 / #101): the §A5 trait prior, folded AFTER bl — the reference's registration order
    // (`exponentialBranchLength` :1220, `traitCTMC` :1240).  ⛔ This function already RECEIVED `trait_ref` and
    // used it ONLY for `engine_likelihood`, never for the prior.  A branch-length move leaves the trait prior
    // CONSTANT, so it cancels analytically in `new − cur` — but the same argument applies to `owner_prior`,
    // which the comment directly below says must be included for exactly this reason: a shared addend changes
    // the f64 fold seed, so `(a+T)−(b+T) ≠ a−b`.  Omitting it diverged 3.553e-15 from TS whenever trait was
    // co-active with a bl/indel/gtr prior.  `trait_ref: None` ⇒ `+0.0` ⇒ byte-identical for every non-trait run.
    let trait_c = trait_ref.map_or(0.0, trait_prior);
    // curPrior BEFORE applying the change (reads the resident branch lengths).
    let cur_prior = engine_prior(h, lambda, mu, r, None, indel_prior_h, sub, gtr, gy94) + owner_prior + log_bl_prior(h, bl_prior_rate) + trait_c; // bl AFTER owner (CLI order; task #83), trait AFTER bl (W6.A-9)
    for &(bk, nl) in changes {
        h.branch_length.insert(bk, nl);
    }
    // codon-site-ω re-scores the per-column ω-mixture (the branch-length change shifts every grid cell's
    // ColumnLLCache); else the ordinary folded generator.
    let new_ll = engine_likelihood(h, &owner.sub_factor(q, pi, sub.mix), indel_factor, table, trait_ref);
    let new_prior = engine_prior(h, lambda, mu, r, None, indel_prior_h, sub, gtr, gy94) + owner_prior + log_bl_prior(h, bl_prior_rate) + trait_c; // bl AFTER owner (CLI order; task #83), trait AFTER bl (W6.A-9)
    // ⛔ β is NOT applied here any more.  It used to scale the TOTAL likelihood at this one site
    //    (and its two siblings), which tempered the INDEL model and reached only treeScale /
    //    branchSlide / the term-op arm — so a rung at β<1 mixed kernels reversible w.r.t. DIFFERENT
    //    laws.  β is now the `'sub'` temperature on `mix.t_sub` (`engine/run.rs`), applied inside
    let log_accept = hr + (new_ll - cur_ll) + (new_prior - cur_prior);
    let accept_draw = rng.random().dln();
    // treeScale/branchSlide change only branch lengths ⇒ respectsLengthCap can trip only on the
    // branch-length cap (seqLen unchanged); applied post-accept exactly as the runner does.
    let accepted = accept_draw < log_accept && respects_length_cap(h, &caps);
    let new_cur = if accepted {
        new_ll
    } else {
        for &(bk, ol) in &old {
            h.branch_length.insert(bk, ol);
        }
        cur_ll
    };
    (new_cur, log_accept, accepted)
}

/// The MixDom (slice 2b) branch-length accept for treeScale/branchSlide: identical to
/// [`apply_score_accept`] except the TARGET `new_ll` is the ordered forward
/// `mixdom_forward_logz_ordered(H, ψ)` (ψ unchanged — a branch-length change does not touch homology/
/// ordering), not base TKF92.  `hr` is the proposal Jacobian/Q-ratio; the prior delta is `engine_prior`
/// (bl-prior only — MixDom's sub is trivial, no indel-rate prior) matching the runner's `priorLogProb`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_score_accept_mixdom(
    h: &mut History, changes: &[(BranchKey, f64)], hr: f64, cur_ll: f64,
    rng: &mut MersenneTwister, md: &MixDomResident, sub: SubModel, lambda: f64, mu: f64, r: f64,
    bl_prior_rate: Option<f64>, caps: CapCfg, table: &ObsTable,
) -> (f64, f64, bool) {
    let old: Vec<(BranchKey, f64)> = changes.iter().map(|&(bk, _)| (bk, *h.branch_length.get(&bk).unwrap())).collect();
    // CLI order: mixdomTrain (owns the sub factor, registered ~975) BEFORE exponentialBranchLength (bl, 1159).
    // engine_prior(bl=None) is 0 here (MixDom's sub is trivial — no gtr/α/β/indel/gy94), then the OWNER prior
    // (mixdom_param_prior) seeds the fold, then bl is appended LAST — matching TS's flat sumPrior
    // (0 + paramPrior) + bl.  Omitting paramPrior left the bl delta seeded by 0, diverging ~1e-13 from TS's
    // paramPrior-seeded fold on every accepted bl move (#88 — same prior-sum class as #83).
    let cur_prior = engine_prior(h, lambda, mu, r, None, None, sub, None, None) + mixdom_param_prior(md) + log_bl_prior(h, bl_prior_rate);
    for &(bk, nl) in changes {
        h.branch_length.insert(bk, nl);
    }
    let new_ll = mixdom_forward_logz_ordered(h, &md.sampled.params, &md.sampled.psi, &md.cfg.leaf_names, table);
    let new_prior = engine_prior(h, lambda, mu, r, None, None, sub, None, None) + mixdom_param_prior(md) + log_bl_prior(h, bl_prior_rate);
    // ⛔ β is NOT applied here any more.  It used to scale the TOTAL likelihood at this one site
    //    (and its two siblings), which tempered the INDEL model and reached only treeScale /
    //    branchSlide / the term-op arm — so a rung at β<1 mixed kernels reversible w.r.t. DIFFERENT
    //    laws.  β is now the `'sub'` temperature on `mix.t_sub` (`engine/run.rs`), applied inside
    let log_accept = hr + (new_ll - cur_ll) + (new_prior - cur_prior);
    let accept_draw = rng.random().dln();
    let accepted = accept_draw < log_accept && respects_length_cap(h, &caps);
    let new_cur = if accepted {
        new_ll
    } else {
        for &(bk, ol) in &old {
            h.branch_length.insert(bk, ol);
        }
        cur_ll
    };
    (new_cur, log_accept, accepted)
}

/// CO-3 summed-out-MSA branch-length accept for treeScale/branchSlide: identical to `apply_score_accept_mixdom`
/// except the TARGET `new_ll` is `ell(h, anc)` (the summed-out sequence target; anc UNCHANGED — a bl move does
/// not touch homology) and there is NO owner param prior (the summed-out term's `logProb ≡ 0`).  `engine_prior`
/// with a trivial `sub` + no gtr/gy94/indel is 0 here; only the bl-prior moves (appended LAST, CLI order).
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_score_accept_summed_out(
    h: &mut History, changes: &[(BranchKey, f64)], hr: f64, cur_ll: f64,
    rng: &mut MersenneTwister, so: &SummedOutResident, sub: SubModel, q: &[f64], pi: &[f64], lambda: f64, mu: f64, r: f64,
    bl_prior_rate: Option<f64>, caps: CapCfg,
) -> (f64, f64, bool) {
    let old: Vec<(BranchKey, f64)> = changes.iter().map(|&(bk, _)| (bk, *h.branch_length.get(&bk).unwrap())).collect();
    let cur_prior = engine_prior(h, lambda, mu, r, None, None, sub, None, None) + log_bl_prior(h, bl_prior_rate);
    for &(bk, nl) in changes {
        h.branch_length.insert(bk, nl);
    }
    let new_ll = summed_out_ell(h, so, &so.sampled.anc, q, pi, lambda, mu, r);
    let new_prior = engine_prior(h, lambda, mu, r, None, None, sub, None, None) + log_bl_prior(h, bl_prior_rate);
    // ⛔ β is NOT applied here any more.  It used to scale the TOTAL likelihood at this one site
    //    (and its two siblings), which tempered the INDEL model and reached only treeScale /
    //    branchSlide / the term-op arm — so a rung at β<1 mixed kernels reversible w.r.t. DIFFERENT
    //    laws.  β is now the `'sub'` temperature on `mix.t_sub` (`engine/run.rs`), applied inside
    let log_accept = hr + (new_ll - cur_ll) + (new_prior - cur_prior);
    let accept_draw = rng.random().dln();
    let accepted = accept_draw < log_accept && respects_length_cap(h, &caps);
    let new_cur = if accepted {
        new_ll
    } else {
        for &(bk, ol) in &old {
            h.branch_length.insert(bk, ol);
        }
        cur_ll
    };
    (new_cur, log_accept, accepted)
}

#[derive(Serialize)]
pub struct MoveTraceRecord {
    /// 0 = treeScale, 1 = branchSlide, 2 = indelKappaSlide, 3 = indelRateScale, 4 = indelRSlide.
    pub move_type: u8,
    pub log_hr: f64,
    pub accepted: bool,
}

/// The indel-rate move config (`ts/substmodels/indel-rates.ts indelRatesPrior`): the λ-prior
/// rate `h` (the term is scored + its 3 slides join the selection pool iff present) + the
/// per-axis selection weights.  Slide widths START at [`SIGMA_INDEL`] and ADAPT per axis (the
/// iter-99 finalise in [`EngineState::step`], even at burnIn=0).  `kappaRange` fixed to the
/// default `[0,1]` in v1.
#[derive(Clone, Copy)]
pub struct IndelMoveCfg {
    pub h: f64,
    /// `--indel-kappa-max`: upper bound of the `U(0,kappa_max)` prior on κ=λ/μ (0<kappa_max≤1; the process
    /// needs μ>λ i.e. κ<1 for a finite equilibrium length).  Default 1.0 = full natural support ⇒
    /// byte-identical to the pre-flag path (support κ<1, `logKNorm=ln(1)=0`).  Port of TS `kappaRange=[0,k]`.
    pub kappa_max: f64,
    pub w_kappa: f64,
    pub w_rate: f64,
    pub w_r: f64,
}

/// ★ **W6.A-9's byte-neutrality rests on this, and it lives one file away from the claim.**
///
/// `full_prior_from_param` and `apply_score_accept` both append `+ trait_c` to a subtotal whose
/// right-most addend is `log_bl_prior(...)`.  With no trait model `trait_c == +0.0`, and `x + 0.0 == x`
/// bit-exactly for every f64 EXCEPT `-0.0` (`(-0.0) + (+0.0) == +0.0`, a different bit pattern) and a
/// signalling NaN (which Rust arithmetic never mints).  A sum is `-0.0` only when BOTH addends are, so the
/// subtotal cannot be `-0.0` provided `log_bl_prior` never is — which is what this pins.
///
/// ⛔ It is not decoration: `log_prior_full` escapes the engine into `logPriors[]`, and Rust formats
/// `-0.0` as `-0`, so a sign-of-zero flip is an OBSERVABLE byte difference in a shipped artifact, not a
/// no-op.  Change the accumulator's seed below from `0.0` to something that can be `-0.0`, or reorder the
/// fold in `full_prior_from_param` so `trait_c` follows a term that can be `-0.0`, and this fails.
#[cfg(test)]
mod bl_prior_zero_sign_tests {
    use super::*;

    /// `x + 0.0 != x` bitwise for exactly `-0.0` among the finite values — the premise of the pin.
    #[test]
    fn adding_positive_zero_is_bit_neutral_except_for_negative_zero() {
        for x in [1.0f64, -1.0, 0.0, f64::INFINITY, f64::NEG_INFINITY, f64::MIN_POSITIVE, -f64::MIN_POSITIVE] {
            assert_eq!((x + 0.0).to_bits(), x.to_bits(), "x + 0.0 must be bit-neutral for {x}");
        }
        // The one finite counterexample, stated as a FACT so the doc above cannot drift back to the
        // false "bit-exact for every finite p" form.
        assert_ne!(((-0.0f64) + 0.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(((-0.0f64) + 0.0).to_bits(), 0.0f64.to_bits());
    }

    /// The load-bearing invariant: `log_bl_prior` never returns `-0.0`, on ANY path.
    #[test]
    fn log_bl_prior_never_returns_negative_zero() {
        let neg_zero = (-0.0f64).to_bits();
        let mk = || History {
            tree: Default::default(), branch_length: Default::default(),
            seq_len: Default::default(), seqs: Default::default(), pairwise: Default::default(),
        };
        // (1) the `None` path — a literal `+0.0`.
        let h = mk();
        assert_ne!(log_bl_prior(&h, None).to_bits(), neg_zero, "the rate=None path must return +0.0");
        assert_eq!(log_bl_prior(&h, None).to_bits(), 0.0f64.to_bits());
        // (2) the empty-branch-set path — the `+0.0` seed, returned untouched.
        assert_ne!(log_bl_prior(&h, Some(1.0)).to_bits(), neg_zero, "the empty-tree path must return +0.0");
        // (3) a real sum that lands exactly on zero: with rate = 1, each term is `ln(1) - 1*ell = -ell`,
        //     so a single branch of length 0 would give -0.0 — except ell must be > 0, which the guard
        //     enforces by returning -inf.  Walk a spread of rates/lengths and assert none is -0.0.
        for rate in [1e-6f64, 0.5, 1.0, 2.0, 1e6] {
            for ell in [1e-12f64, 1.0, 1.0 / rate, 1e9] {
                let mut hh = mk();
                hh.branch_length.insert(crate::tree::make_branch_key(0, 1), ell);
                let v = log_bl_prior(&hh, Some(rate));
                assert_ne!(v.to_bits(), neg_zero, "log_bl_prior returned -0.0 at rate={rate} ell={ell}");
            }
        }
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/electric-monk-felsenstein.test.ts`.
//
// ✔ MEASURED: `engine_log_indel` has **ZERO test callers** repo-wide (one production site,
// `wasm_api.rs:2108`), and `IndelFactor::ConstantZero` has **zero value-level coverage** — the only
// test references to it are the SOURCE-TEXT guards in `state.rs mod factor_source_guards`, which
// assert that every `engine_likelihood` call site READS the resident factor. Those are valuable and
// orthogonal: they say the right factor is consulted, never that `ConstantZero` scores 0.
//
// ⚠ The TS suite's `makeTargetLogLikelihood` has no single-function counterpart — the composed target
// is assembled across `SubFactor::log_sub` + `IndelFactor::log_indel` and totalled in
// `EngineState::recompute_cur_ll`. ⇒ the port drives the two FACTORS, which is where the override
// lives, rather than inventing a wrapper that does not exist.
// ============================================================================
#[cfg(test)]
mod electric_monk_indel_tests {
    use super::*;
    use crate::engine::{HistoryData, PairwiseData};

    /// Two leaves under a root, with a GAP: leaf 1 is one residue shorter, so the alignment has a real
    /// indel to score and `logIndel` is not trivially zero for the wrong reason.
    fn gapped_pair() -> HistoryData {
        HistoryData {
            edges: vec![[0, 2], [1, 2]],
            branch_length: vec![(0, 2, 0.4), (1, 2, 0.6)],
            seq_len: vec![(0, 4), (1, 3), (2, 4)],
            seqs: vec![(0, vec![0, 1, 2, 3]), (1, vec![0, 1, 3])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 2, pairs: vec![[0, 0], [1, 1], [2, 2], [3, 3]] },
                // leaf 1 is MISSING the third column ⇒ a deletion on that branch.
                PairwiseData { lo: 1, hi: 2, pairs: vec![[0, 0], [1, 1], [2, 3]] },
            ],
        }
    }

    /// **TS blocks: "the indel override drops the indel factor: target === pure substitution" and
    /// "indel contribution is provably removed (L_off = L_full − logIndel)".**
    ///
    /// ⛔ The second is the one with content. "Returns 0" is trivially checkable and says nothing about
    /// the composed target; what matters is that turning the override ON removes EXACTLY the base
    /// TKF92 indel term and nothing else — i.e. the substitution half is untouched.
    #[test]
    fn the_constant_zero_override_removes_exactly_the_indel_term() {
        let d = gapped_pair();
        let h = History::from_data(&d);
        let (lambda, mu, r) = (0.03f64, 0.04f64, 0.45f64);

        let rates = IndelFactor::Rates { lambda, mu, r, temp_indel: 1.0 };
        let off = IndelFactor::ConstantZero;

        let full = rates.log_indel(&h);
        let none = off.log_indel(&h);

        assert_eq!(none, 0.0, "ConstantZero scored {none}, not 0");
        assert!(none.to_bits() == 0.0f64.to_bits(), "ConstantZero returned -0.0, not +0.0");

        // ⛔ NON-VACUITY, and the whole point: the term it removes must be SUBSTANTIAL. A fixture with
        //    no indel would make "the override removes the indel term" true of a no-op.
        assert!(full.is_finite(), "the base indel score is non-finite: {full}");
        assert!(
            full < -1.0,
            "the base indel score is {full} — too close to 0 for this test to distinguish an override \
             from an unaltered factor"
        );

        // `L_off = L_full − logIndel`, exactly: the composed target differs by the indel term alone.
        // Expressed over the FACTORS, since the engine has no single `makeTargetLogLikelihood`.
        let (q, pi) = {
            let mut q = vec![0.0f64; 16];
            for i in 0..4 {
                for j in 0..4 {
                    q[i * 4 + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
                }
            }
            (q, vec![0.25f64; 4])
        };
        let sub = SubFactor::Folded { q: &q, pi: &pi, mix: MixtureCfg::trivial() };
        let log_sub = sub.log_sub(&h, &ObsTable::default());
        assert!(log_sub.is_finite() && log_sub < 0.0, "the substitution half is {log_sub}");

        let target_full = log_sub + full;
        let target_off = log_sub + none;

        // ⚠ **BITWISE IS NOT AVAILABLE FOR THIS IDENTITY, and my first version asserted it and failed
        //    by 1 ULP** (−7.956087568653834 vs −7.956087568653835). `(a + b) − b ≠ a` in f64: adding
        //    the indel term and subtracting it back does not restore the bits. This is the same
        //    non-associativity the repo records as the Class-E pattern — a term that cancels
        //    ANALYTICALLY does not cancel in floating point.
        assert!(
            (target_full - full - target_off).abs() < 1e-12,
            "L_off != L_full − logIndel: {target_off} vs {}",
            target_full - full
        );
        // ★ The identity that IS exact, and the stronger one: with the override the composed target is
        //   the substitution half UNCHANGED — not "equal after a round trip", but the same bits.
        //   ⚠ Relies on `log_sub + 0.0 == log_sub` bitwise, which holds for every finite value EXCEPT
        //      −0.0; asserted non-zero just above, so the exception cannot apply here.
        assert_eq!(
            target_off.to_bits(),
            log_sub.to_bits(),
            "adding ConstantZero perturbed the substitution half: {target_off} vs {log_sub}"
        );
        // ★ And the SUBSTITUTION half must be bit-identical with and without the override — the
        //   override owns the indel factor and must not perturb the other one.
        assert_eq!(
            log_sub.to_bits(),
            sub.log_sub(&h, &ObsTable::default()).to_bits(),
            "the substitution factor is not a pure function of its inputs"
        );
    }

    /// **TS block: "no override (undefined / empty config) reproduces base TKF92 bit-exactly".**
    ///
    /// ⛔ The default-off contract. Every golden cell, every `native-cli` byte-identity gate and every
    /// engine test runs with `indel_off` at its `false` default; if `Rates` ever stopped reproducing
    /// the plain TKF92 score, all of them would re-baseline at once.
    #[test]
    fn the_default_indel_factor_is_bit_identical_to_the_plain_tkf92_score() {
        let d = gapped_pair();
        let h = History::from_data(&d);
        for &(lambda, mu, r) in &[(0.03f64, 0.04f64, 0.45f64), (0.01, 0.011, 0.5), (0.1, 0.2, 0.0)] {
            let via_factor = IndelFactor::Rates { lambda, mu, r, temp_indel: 1.0 }.log_indel(&h);
            let direct = crate::engine::engine_log_indel(&d, lambda, mu, r);
            assert_eq!(
                via_factor.to_bits(),
                direct.to_bits(),
                "the Rates factor ({via_factor}) and engine_log_indel ({direct}) disagree at \
                 λ={lambda} μ={mu} r={r}"
            );
            assert!(via_factor.is_finite() && via_factor < 0.0, "indel score {via_factor} at r={r}");
        }
        // ⛔ NON-VACUITY: the three parameter sets must give three DIFFERENT scores, or the equality
        //    above is being checked three times against one number.
        let s: Vec<u64> = [(0.03f64, 0.04f64, 0.45f64), (0.01, 0.011, 0.5), (0.1, 0.2, 0.0)]
            .iter()
            .map(|&(l, m, rr)| crate::engine::engine_log_indel(&d, l, m, rr).to_bits())
            .collect();
        assert!(s[0] != s[1] && s[1] != s[2] && s[0] != s[2], "the indel score ignores its parameters");
    }

    /// **TS block: "missing-data remap leaves the substitution likelihood unchanged (wildcard =
    /// summed out)".**
    ///
    /// ⛔ This is what makes `--electric-monk` a FIXED-ALIGNMENT profile rather than a different model:
    /// a gap ingested as an all-ones wildcard must contribute the same as marginalising that leaf out,
    /// which for a 2-leaf tree means the column scores as if the leaf were absent.
    ///
    /// ⚠ The ingest half of the TS block (gap → wildcard → rectangular history) is `ObsTable::iupac`'s
    /// job and is covered by `likelihood.rs`'s own tests; what is asserted here is the CONSEQUENCE the
    /// TS block checks — that the wildcard is a true summing-out.
    #[test]
    fn a_wildcard_leaf_is_summed_out_rather_than_scored_as_a_residue() {
        // One column, two leaves under a root. Leaf 1 observes a WILDCARD (all four states).
        let one_col = |l1_state: Option<u32>| HistoryData {
            edges: vec![[0, 2], [1, 2]],
            branch_length: vec![(0, 2, 0.5), (1, 2, 0.5)],
            seq_len: vec![(0, 1), (1, if l1_state.is_some() { 1 } else { 0 }), (2, 1)],
            seqs: match l1_state {
                Some(s) => vec![(0, vec![0]), (1, vec![s])],
                None => vec![(0, vec![0])],
            },
            pairwise: vec![
                PairwiseData { lo: 0, hi: 2, pairs: vec![[0, 0]] },
                PairwiseData { lo: 1, hi: 2, pairs: if l1_state.is_some() { vec![[0, 0]] } else { vec![] } },
            ],
        };
        let mut q = vec![0.0f64; 16];
        for i in 0..4 {
            for j in 0..4 {
                q[i * 4 + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
            }
        }
        let pi = vec![0.25f64; 4];

        // Leaf 1 ABSENT from the column ⇒ the column is a one-leaf peel.
        let absent = crate::engine::engine_log_sub(&one_col(None), &q, &pi, &ObsTable::default());
        // Leaf 1 present at each of the four states; summing those likelihoods must recover `absent`,
        // because the transition rows sum to 1 — that IS "the wildcard is summed out".
        let summed: f64 = (0..4u32)
            .map(|s| crate::engine::engine_log_sub(&one_col(Some(s)), &q, &pi, &ObsTable::default()).exp())
            .sum();
        assert!(
            (summed.ln() - absent).abs() < 1e-12,
            "Σ_s P(leaf = s) = {} but the leaf-absent column scores {absent} — a wildcard is NOT \
             equivalent to summing the leaf out",
            summed.ln()
        );
        // ⛔ NON-VACUITY: the four per-state likelihoods must genuinely DIFFER, or the sum is 4× one
        //    number and the identity is arithmetic rather than a statement about the peel.
        let per: Vec<f64> = (0..4u32)
            .map(|s| crate::engine::engine_log_sub(&one_col(Some(s)), &q, &pi, &ObsTable::default()))
            .collect();
        assert!((per[0] - per[1]).abs() > 1e-3, "the matched and mismatched states score alike: {per:?}");
    }
}

// ============================================================================
// ★★ W12 port of the ANALYTIC half of `ts/__tests__/pendant-multiplier-proposal.test.ts`.
//
// ⛔ The pendant multiplier is why reattach DB holds.  `\secref{timingwrapper}`'s source-independent
// `q(ℓ_mx)` was REPLACED by `ℓ_mx = ℓ_jx·exp(σ·N)` precisely because a run-constant rate baked from the
// INITIAL branch lengths drifted on resume — and the replacement is correct only because the
// multiplier's inversion symmetry leaves exactly the `−log ℓ` Jacobian.  That identity is arithmetic,
// not a chain property, and nothing tested it.
// ============================================================================
#[cfg(test)]
mod pendant_multiplier_tests {
    use super::*;

    /// **The inversion symmetry: `log q(b|a) − log q(a|b) == −log b + log a`.**
    ///
    /// ⛔ THE DB identity, and it is the whole reason the proposal is legal. The Gaussian core is
    /// symmetric in `log`, so everything cancels except the two `−log target` Jacobians — i.e. the
    /// Hastings ratio IS exactly the multiplier's Jacobian, with no residual depending on σ or on the
    /// lengths' scale. A proposal that forgot the `−log target` term would leave a residual here and
    /// bias every reattach toward shorter (or longer) pendants.
    #[test]
    fn the_log_normal_multiplier_hastings_ratio_is_exactly_its_jacobian() {
        for &sigma in &[0.1f64, 1.0, 3.0] {
            for &(a, b) in &[(0.1f64, 2.0f64), (1.0, 1.0), (1e-6, 1e3), (7.25, 0.125)] {
                let fwd = log_normal_multiplier_log_density(b, a, sigma);
                let rev = log_normal_multiplier_log_density(a, b, sigma);
                let want = -b.dln() + a.dln();
                assert!(
                    (fwd - rev - want).abs() < 1e-12,
                    "σ={sigma} a={a} b={b}: ratio {} != Jacobian {want}", fwd - rev
                );
            }
        }
        // ⛔ NON-VACUITY: the identity must not be trivially 0 on the fixtures — `a == b` is the one
        //    case where it is, and it is kept only as the degenerate anchor.
        let nz = [(0.1f64, 2.0f64), (1e-6, 1e3), (7.25, 0.125)]
            .iter().filter(|&&(a, b)| (-b.dln() + a.dln()).abs() > 1.0).count();
        assert_eq!(nz, 3, "the fixtures do not exercise a non-zero Jacobian");
    }

    /// **The density integrates to 1 over the TARGET length — it is a density in `ℓ`, not in `log ℓ`.**
    ///
    /// ⛔ That is exactly what the `−log target` Jacobian buys, and getting it wrong is invisible to the
    /// symmetry test above (dropping the Jacobian from BOTH legs cancels there). Integrated in `log`
    /// space with the change of variables `dℓ = ℓ d(log ℓ)`, so the quadrature does not have to resolve
    /// the lognormal's sharp left tail.
    #[test]
    fn the_log_normal_multiplier_density_normalises_over_the_target_length() {
        for &(source, sigma) in &[(1.0f64, 0.5f64), (0.3, 1.0), (4.0, 0.25)] {
            // ∫ q(t|s) dt = ∫ q(t|s)·t d(log t), over ±8σ about log(source).
            let c = source.dln();
            let (lo, hi) = (c - 8.0 * sigma, c + 8.0 * sigma);
            let n = 40_000;
            let h = (hi - lo) / n as f64;
            let mut acc = 0.0f64;
            for i in 0..n {
                let u = lo + (i as f64 + 0.5) * h;
                let t = u.dexp();
                acc += log_normal_multiplier_log_density(t, source, sigma).dexp() * t * h;
            }
            assert!((acc - 1.0).abs() < 1e-6, "source={source} σ={sigma}: ∫ = {acc}");
        }
    }

    /// **Out of support: a non-positive length on EITHER side is `−∞`.**
    ///
    /// ⚠ Both sides matter. A zero-length pendant is reachable — `delete_branch` can leave one — and a
    /// `log(0)` that produced `−∞` only on the forward leg would give a `(−∞) − (−∞) = NaN` Hastings
    /// ratio rather than a clean reject.
    #[test]
    fn a_non_positive_pendant_length_is_out_of_support_on_both_legs() {
        for &bad in &[0.0f64, -1.0, -1e-300] {
            assert_eq!(log_normal_multiplier_log_density(bad, 1.0, 0.5), NEG_INF, "target {bad}");
            assert_eq!(log_normal_multiplier_log_density(1.0, bad, 0.5), NEG_INF, "source {bad}");
        }
        assert!(log_normal_multiplier_log_density(1e-300, 1.0, 0.5).is_finite(), "a tiny POSITIVE length was refused");
    }

    /// **The sampler and the density agree: `exp(σ·N)` scaling, and σ → 0 is the identity.**
    #[test]
    fn the_sampler_scales_the_source_and_degenerates_to_the_identity_at_zero_sigma() {
        let mut rng = MersenneTwister::new(42);
        let mut f = || rng.random();
        // σ = 0 ⇒ exp(0) = 1 exactly ⇒ the source is returned BITWISE.
        for &src in &[0.25f64, 1.0, 9.5] {
            assert_eq!(log_normal_multiplier_sample(&mut f, src, 0.0).to_bits(), src.to_bits(), "σ=0 moved {src}");
        }
        // At σ > 0 the draws are positive, spread, and centred on the source in LOG space.
        let draws: Vec<f64> = (0..4000).map(|_| log_normal_multiplier_sample(&mut f, 2.0, 0.5)).collect();
        assert!(draws.iter().all(|&x| x > 0.0), "a non-positive pendant was sampled");
        let mean_log = draws.iter().map(|&x| x.dln()).sum::<f64>() / draws.len() as f64;
        assert!((mean_log - 2.0f64.dln()).abs() < 0.05, "mean log {mean_log} != log 2");
        let var_log = draws.iter().map(|&x| (x.dln() - mean_log).powi(2)).sum::<f64>() / draws.len() as f64;
        assert!((var_log - 0.25).abs() < 0.03, "var log {var_log} != σ² = 0.25");
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/pluggable-target.test.ts` — the ADDITIVITY of `engine_likelihood`.
//
// The TS suite builds targets whose factors return KNOWN CONSTANTS, precisely so the composition is
// checkable without the Felsenstein path.  Rust has no `makeTargetLogLikelihood`; the composition it
// asserts lives in `engine_likelihood`, and `IndelFactor::ConstantZero` is a genuine constant indel
// override that re-expresses the suite's "indel factor replaced by a constant" case exactly.
//
// ✔ GREPPED FIRST.  `engine_likelihood` has ONE test caller repo-wide
// (`engine/tests.rs tkfdp_and_mixfrag_own_separate_factors_and_compose_orthogonally`), which pins a
// TWO-term split at 1e-12 with `trait_model = None` — so it cannot see the trait term and its
// tolerance structurally cannot see a re-association.
//
// ⚠ TWO SIBLING MODULES EXIST AND THIS ONE DOES NOT REPEAT THEM.  `electric_monk_indel_tests` (this
// file) drives the two FACTORS and adds them by hand, never calling `engine_likelihood`;
// `topology/regraft.rs mod weight_assembly_tests` makes the three-term claim for the reattach WEIGHT
// (`history_weight_target`), a different function on a different path.  ⇒ what is new here is the
// claim at `engine_likelihood` ITSELF — the accept path's `cur_ll`/`new_ll` for every move — and the
// FOLD ORDER pinned BITWISE.
//
// ⛔ DECLARED NON-PORT: the TS block "a target overriding NEITHER factor is rejected at
// construction" has NO Rust subject.  `SubFactor`/`IndelFactor` are CLOSED enums; "overrides
// neither" is the default variant pair (`Folded` + `Rates`), i.e. the base model, not an error
// state.  There is nothing to refuse, so no refusal is invented.
//
// ⛔ AND A CROSS-SITE EQUALITY IS DELIBERATELY *NOT* ASSERTED.  ✔ MEASURED: `history_weight_target`
// takes no `SubFactor` at all — only a `TargetSpace` — so for any per-column / per-branch owner
// (Cat, SiteOmega, BranchOmega, MutSelSites, Partition, CMixture, SiteNu, TkfDp, BranchSiteOmega)
// the weight's substitution term is the SPACE's generator, not the owner's factor.  Whether that is
// a defect or the intended decoupling is an OPEN QUESTION (port-debt register row A-6), and a test
// asserting equality would silently pick a side.
// ============================================================================
#[cfg(test)]
mod engine_likelihood_additivity_tests {
    use super::*;

    /// Three leaves under one internal node, UNEQUAL branch lengths, and a GAP (leaf 1 skips column 2).
    ///
    /// ⛔ The gap is load-bearing: it is what makes `log_indel` SUBSTANTIAL.  On an ungapped
    /// alignment the indel half sits near the no-indel value, and "the override removes the indel
    /// term" becomes a statement about ~0.
    fn gapped_triple() -> History {
        History::from_data(&HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 3]],
            branch_length: vec![(0, 3, 0.3), (1, 3, 0.55), (2, 3, 0.8)],
            seq_len: vec![(0, 4), (1, 3), (2, 4), (3, 4)],
            seqs: vec![(0, vec![0, 1, 2, 3]), (1, vec![0, 2, 3]), (2, vec![1, 1, 2, 0])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 3, pairs: vec![[0, 0], [1, 1], [2, 2], [3, 3]] },
                PairwiseData { lo: 1, hi: 3, pairs: vec![[0, 0], [1, 1], [2, 3]] },
                PairwiseData { lo: 2, hi: 3, pairs: vec![[0, 0], [1, 1], [2, 2], [3, 3]] },
            ],
        })
    }

    fn dna() -> (Vec<f64>, Vec<f64>) {
        let pi = vec![0.4, 0.3, 0.2, 0.1];
        let exch = vec![1.0, 2.6, 0.8, 1.3, 0.9, 1.7];
        (crate::kernels::block_gibbs::build_gtr_q(&exch, &pi, true), pi)
    }

    /// **`engine_likelihood` is the sum of its three factors, in THAT ORDER, BITWISE.**
    ///
    /// ★ The order is pinned, not just the value.  f64 `+` is not associative, so
    /// `(sub + indel) + trait` and `sub + (indel + trait)` are different numbers; the first is what
    /// the reference folds and what every accept decision has been scored against.  ⛔ A tolerance
    /// comparison — which is what the single existing caller uses — structurally cannot see a
    /// re-association, and a re-association silently re-baselines every chain.
    #[test]
    fn the_composed_likelihood_is_the_three_factor_sum_in_fold_order() {
        let h = gapped_triple();
        let (q, pi) = dna();
        let table = ObsTable::default();
        let sub = SubFactor::Folded { q: &q, pi: &pi, mix: MixtureCfg::trivial() };
        let indel = IndelFactor::Rates { lambda: 0.05, mu: 0.06, r: 0.4, temp_indel: 1.0 };
        let tm = parse_trait(r#"{"d":3,"freq":[0.5,0.3,0.2],"rate":1.3,"leaf_trait":[[0,0],[1,1],[2,2]]}"#)
            .expect("the trait payload is non-empty");

        let (s, i, t) = (sub.log_sub(&h, &table), indel.log_indel(&h), trait_log_likelihood(&h, &tm));
        assert!(s.is_finite() && i.is_finite() && t.is_finite(), "{s} / {i} / {t}");
        // ⛔ NON-VACUITY: all three must be SUBSTANTIAL, or the sum is dominated by one term and a
        //    dropped factor would be invisible.
        for (name, v) in [("sub", s), ("indel", i), ("trait", t)] {
            assert!(v < -0.5, "the {name} term is {v} — too small to see if it were dropped");
        }

        let got = engine_likelihood(&h, &sub, &indel, &table, Some(&tm));
        assert_eq!(got.to_bits(), ((s + i) + t).to_bits(), "the composed target is not `(sub + indel) + trait`");
        // ⚠⚠ A MEASURED NON-ASSERTION, and the honest limit of this test.  The OTHER association
        //    `sub + (indel + trait)` is BITWISE EQUAL on this fixture — the three terms are of
        //    similar magnitude, so the two groupings round identically.  ✔ So the test SWEEPS 40
        //    trait rates over four decades, requires at least one to separate them, and
        //    the test asserts the engine's grouping ONLY at those rates, so the fold-order claim is
        //    exercised rather than asserted vacuously.
        let mut separated = 0usize;
        for k in 0..40usize {
            let mut tm2 = tm.clone();
            tm2.sampled.rate = 0.01 * 1.3f64.powi(k as i32);
            let t2 = trait_log_likelihood(&h, &tm2);
            if !t2.is_finite() {
                continue;
            }
            if ((s + i) + t2).to_bits() != (s + (i + t2)).to_bits() {
                separated += 1;
                // Where the groupings DO differ, the engine must use the reference's one.
                let g = engine_likelihood(&h, &sub, &indel, &table, Some(&tm2));
                assert_eq!(
                    g.to_bits(), ((s + i) + t2).to_bits(),
                    "at trait rate {} the engine folds `sub + (indel + trait)`, not `(sub + indel) + trait`",
                    tm2.sampled.rate
                );
            }
        }
        assert!(
            separated > 0,
            "no trait rate in four decades separated the two associations — the fold-order claim is \
             untestable on this fixture and would need a different one"
        );
    }

    /// **A `None` trait model contributes EXACTLY `+0.0`, and a `ConstantZero` indel owner EXACTLY
    /// removes the indel term — both BITWISE.**
    ///
    /// ★ These are the two byte-neutrality claims the rest of the engine rests on: every non-trait
    /// chain and every `--electric-monk` chain must be bit-identical to a build without those
    /// features.  ⛔ Bitwise rather than to a tolerance, because `+0.0` is exact and anything else
    /// means a factor ran.
    #[test]
    fn an_absent_trait_and_a_constant_zero_indel_owner_are_exact() {
        let h = gapped_triple();
        let (q, pi) = dna();
        let table = ObsTable::default();
        let sub = SubFactor::Folded { q: &q, pi: &pi, mix: MixtureCfg::trivial() };
        let rates = IndelFactor::Rates { lambda: 0.05, mu: 0.06, r: 0.4, temp_indel: 1.0 };

        let s = sub.log_sub(&h, &table);
        let no_trait = engine_likelihood(&h, &sub, &rates, &table, None);
        assert_eq!(no_trait.to_bits(), (s + rates.log_indel(&h)).to_bits(), "a None trait model moved the target");

        let monk = engine_likelihood(&h, &sub, &IndelFactor::ConstantZero, &table, None);
        assert_eq!(monk.to_bits(), s.to_bits(), "a ConstantZero indel owner left a residue in the target");
        // ⛔ NON-VACUITY: the TKF92 owner must give a DIFFERENT number, or "removes the indel term"
        //    is a claim about an indel term that is always zero.
        assert!((no_trait - monk).abs() > 0.5, "the TKF92 indel owner contributes only {}", (no_trait - monk).abs());
    }

    /// **The two FACTORS are orthogonal: changing the indel owner cannot move the substitution term,
    /// and changing the generator cannot move the indel term.**
    ///
    /// ⚠ Weaker than it sounds and said so: it is a property of the TYPE (`log_sub` takes no indel
    /// data and `log_indel` takes no generator), so it could only fail if a factor reached into
    /// shared mutable state.  ⛔ It is kept because that is exactly what the `factor_source_guards`
    /// class WAS — eleven move sites re-spelling a factor by hand — and because a cached `cur_ll`
    /// threaded between them is the live hazard.
    #[test]
    fn the_substitution_and_indel_factors_are_orthogonal() {
        let h = gapped_triple();
        let (q, pi) = dna();
        let table = ObsTable::default();
        let sub = SubFactor::Folded { q: &q, pi: &pi, mix: MixtureCfg::trivial() };
        let other_pi = vec![0.25, 0.25, 0.25, 0.25];
        let other_q = crate::kernels::block_gibbs::build_gtr_q(&[1.0; 6], &other_pi, true);
        let sub2 = SubFactor::Folded { q: &other_q, pi: &other_pi, mix: MixtureCfg::trivial() };
        let a = IndelFactor::Rates { lambda: 0.05, mu: 0.06, r: 0.4, temp_indel: 1.0 };
        let b = IndelFactor::Rates { lambda: 0.2, mu: 0.25, r: 0.1, temp_indel: 1.0 };

        let s1 = sub.log_sub(&h, &table);
        let s2 = sub2.log_sub(&h, &table);
        assert!((s1 - s2).abs() > 0.1, "the two generators give near-identical logSub — the fixture is blind");
        let (ia, ib) = (a.log_indel(&h), b.log_indel(&h));
        assert!((ia - ib).abs() > 0.1, "the two indel owners give near-identical logIndel");

        // Changing the indel owner moves the total by EXACTLY the indel difference.
        let d_indel = engine_likelihood(&h, &sub, &b, &table, None) - engine_likelihood(&h, &sub, &a, &table, None);
        assert!((d_indel - (ib - ia)).abs() < 1e-12, "changing the indel owner moved {d_indel}, not {}", ib - ia);
        // ...and changing the generator by EXACTLY the substitution difference.
        let d_sub = engine_likelihood(&h, &sub2, &a, &table, None) - engine_likelihood(&h, &sub, &a, &table, None);
        assert!((d_sub - (s2 - s1)).abs() < 1e-12, "changing the generator moved {d_sub}, not {}", s2 - s1);
    }
}
