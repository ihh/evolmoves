//! Substitution-model CONFIG + resident state + JSON wires (rate mixture, GTR, GY94, RASER, MutSel, site-ω/ν, MixFrag sampling, branch(-site)-ω, CAT, partitions, C-mixture).
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

/// IMMUTABLE +I/+Γ move config (weights, slide σ, prior params, term-presence flags).  `Copy` so it
/// rides in [`SubModel`] through every move without borrow-threading.  `has_invariable`/`has_gamma`
/// mirror the TS `terms[]` presence (a term contributes its op to the pool even at weight 0), so the
/// term-op selection order + tail fall-through match the runner.
#[derive(Clone, Copy)]
pub struct SubMoveCfg {
    pub has_invariable: bool,
    pub w_pinv: f64,
    pub p_inv_sigma: f64, // logit-RW σ (TS default 0.5)
    pub beta_a: f64,      // Beta(a,b) prior on p_inv (TS default 1,1 ⇒ uniform ⇒ logProb 0)
    pub beta_b: f64,
    pub has_gamma: bool,
    pub w_alpha: f64,
    pub alpha_sigma: f64,      // log-RW σ (TS default 0.3)
    pub alpha_prior_rate: f64, // Exp(rate) prior on α (TS default rate 1); lognormal prior is DEFERRED
}

/// The substitution model threaded through every move: mutable mixture STATE + immutable MOVE config.
/// `Copy` (all scalars/bools) so it passes by value; the moves read it for scoring, only `run_move`'s
/// param arms mutate the resident copy.  Default = `{ trivial, None }` ⇒ byte-identical to the pre-1b engine.
#[derive(Clone, Copy)]
pub struct SubModel {
    pub mix: MixtureCfg,
    pub moves: Option<SubMoveCfg>,
}
impl SubModel {
    pub fn none() -> Self {
        SubModel { mix: MixtureCfg::trivial(), moves: None }
    }
}

/// JSON wire form of the substitution-model config at the wasm boundary (the initial mixture STATE +
/// the +I/+Γ move config).  An empty JSON string ⇒ [`SubModel::none`] (the default, byte-identical).
#[derive(serde::Deserialize)]
pub struct SubModelWire {
    pub p_inv: f64,
    pub gamma_alpha: f64,
    pub gamma_k: usize,
    pub has_invariable: bool,
    pub w_pinv: f64,
    pub p_inv_sigma: f64,
    pub beta_a: f64,
    pub beta_b: f64,
    pub has_gamma: bool,
    pub w_alpha: f64,
    pub alpha_sigma: f64,
    pub alpha_prior_rate: f64,
}
impl SubModelWire {
    pub fn to_sub_model(&self) -> SubModel {
        SubModel {
            mix: MixtureCfg { p_inv: self.p_inv, gamma_alpha: self.gamma_alpha, gamma_k: self.gamma_k, t_sub: 1.0, t_indel: 1.0 },
            moves: Some(SubMoveCfg {
                has_invariable: self.has_invariable,
                w_pinv: self.w_pinv,
                p_inv_sigma: self.p_inv_sigma,
                beta_a: self.beta_a,
                beta_b: self.beta_b,
                has_gamma: self.has_gamma,
                w_alpha: self.w_alpha,
                alpha_sigma: self.alpha_sigma,
                alpha_prior_rate: self.alpha_prior_rate,
            }),
        }
    }
}

/// Parse the wasm sub-model JSON (`""` ⇒ [`SubModel::none`]; malformed ⇒ also none).
pub fn parse_sub_model_json(s: &str) -> SubModel {
    if s.is_empty() {
        return SubModel::none();
    }
    match serde_json::from_str::<SubModelWire>(s) {
        Ok(w) => w.to_sub_model(),
        Err(_) => SubModel::none(),
    }
}

/// Log density of `Beta(a,b)` at `x∈(0,1)` — port of `ts/substmodels/invariable.ts logBetaDensity`
/// (boundary ⇒ −∞).  `Beta(1,1)` ⇒ 0 (uniform).
pub fn log_beta_density(x: f64, a: f64, b: f64) -> f64 {
    if !(x > 0.0) || !(x < 1.0) {
        return NEG_INF;
    }
    let log_b = crate::numerics::gamma::log_gamma(a) + crate::numerics::gamma::log_gamma(b) - crate::numerics::gamma::log_gamma(a + b);
    -log_b + (a - 1.0) * x.dln() + (b - 1.0) * (1.0 - x).dln()
}

/// Log density of the Γ-shape α under the Exp(rate) prior — port of `ts/substmodels/gamma.ts
/// logAlphaPrior` (`'exp'` kind): `ln(rate) − rate·α`; `α≤0` ⇒ −∞.  (The `lognormal` prior is DEFERRED.)
pub fn log_alpha_prior_exp(alpha: f64, rate: f64) -> f64 {
    if !(alpha > 0.0) {
        return NEG_INF;
    }
    rate.dln() - rate * alpha
}

// ============================================================================
// GTR Holmes-Rubin block-Gibbs substitution sampler (P2 GTR — freq default + exch).
// ============================================================================

/// The GTR substitution model when the chain SAMPLES the generator (`gtrBlockGibbsPrior`): the
/// mutable exchangeabilities + frequencies (the resident `q`/`pi` are DERIVED from them via
/// `build_gtr_q`, rebuilt on an accepted freq/exch move) + the two block-Gibbs moves' config +
/// their K/S ADAPTATION state.  A GTR chain's `q`/`pi` are STATE-derived (not a fixed input);
/// every move's `logSub` uses the current GTR Q, and freq/exch resample it.  NOT `Copy` (Vec
/// fields); lives only in [`EngineState`] and is touched only by `run_move`'s freq/exch arms.
#[derive(Clone)]
pub struct GtrModel {
    /// ★ THE SAMPLER STATE, and nothing else.  `slots()` returns exactly this field, so "which of
    /// my fields are sampled" is a FIELD rather than a subset each consumer re-derives.
    pub sampled: GtrSampled,
    /// Adaptation state.  ⛔ NOT sampler state, and NOT an AUXILIARY variable either — the two have
    /// different correctness arguments in `doc/tex/main.tex`.  An auxiliary (a state path φ, a
    /// forward/matched-reverse trajectory, `u_f ~ U(0,1)`) is drawn INSIDE one proposal, enters the
    /// Hastings ratio and is MARGINALIZED OUT, so DB holds on the augmented space.  These persist
    /// ACROSS iterations, enter no Hastings ratio, and are in no target: they are kernel tuning,
    /// correct by *"diminishing adaptation"* (`main.tex:3923, 3936, 4030, 4047, 6478`).
    /// ⇒ restoring one on resume resumes the KERNEL, which is legitimate; restoring it into
    /// `sampled` would assert it is part of π, which it is not.
    pub adapt: GtrAdapt,
    /// Hyperparameters of this term's own prior.  Fixed for a run.
    pub prior: GtrPrior,
    /// Fixed configuration, including the two move weights.
    pub cfg: GtrCfg,
}

/// GTR sampler state: the two vectors a `--gtr` chain actually moves.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct GtrSampled {
    pub exch: Vec<f64>, // upper-tri i<j lex, length A(A−1)/2
    pub freq: Vec<f64>, // length A (= the GTR Q's eqm)
}

/// GTR adaptation state: the freq K-throughput hill-climb + the S acceptance-target tuning.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct GtrAdapt {
    pub freq_k: usize, // adaptive block size (init clamp(round(K0),2,A))
    pub freq_s: f64,   // adaptive concentration (init max(2,S0))
    pub freq_n_adapt: usize,
    pub freq_last_tput: f64,
    pub freq_k_dir: i64,
    pub freq_win: (u32, u32), // (proposed, accepted) since last adapt
    pub exch_k: usize, // adaptive block size (init clamp(round(K0),1,numPairs))
    pub exch_win: (u32, u32),
}

/// GTR prior hyperparameters: Dirichlet(a_pi) on the frequencies, Gamma(a_rho,b_rho) on the
/// exchangeabilities.
#[derive(Clone)]
pub struct GtrPrior {
    pub a_pi: f64,
    pub a_rho: f64,
    pub b_rho: f64,
}

/// GTR fixed configuration.  ⚠ The two move WEIGHTS live here, not in `prior`: a weight selects how
/// often a move is proposed and appears nowhere in the term's density.
#[derive(Clone)]
pub struct GtrCfg {
    pub normalize: bool,
    pub w_freq: f64, // frequency block move (`freqBlockGibbs`, CLI default weight 1)
    pub w_exch: f64, // exchangeability block move (`exchBlockGibbs`, CLI default weight 0)
}

/// ⛔ The SAMPLED/FIXED split for GTR, and the case that shows SLOTS and TRACE COLUMNS are different
/// vocabularies.  Of this struct's 16 fields, the TypeScript stateSchema
/// (`ts/substmodels/gtr-blockgibbs.ts`) declares THREE: `gtr.exchangeabilities`, `gtr.frequencies` and
/// `gtr.normalize` — the last seeded as `[normalize ? 1 : 0]`, i.e. CONFIGURATION carried in the slot
/// map so the term reads it as a field instead of capturing it in a closure (the HARD RULE).
///
/// ⛔ The other thirteen are NOT slots, and the reason is the one worth recording.  Eight of them
/// (`freq_k`, `freq_s`, `freq_n_adapt`, `freq_last_tput`, `freq_k_dir`, `freq_win`, `exch_k`,
/// `exch_win`) are OPERATOR ADAPTATION STATE.  ✔ MEASURED: `GtrResumeState` captures all ten —
/// parameters AND adaptation — in ONE struct with no marker, while TS keeps adaptation in a SEPARATE
/// channel (`Operator.serializeState()`, snapshot-keyed `${termName}.${op.name}`).  That conflation
/// matters beyond tidiness: a model parameter MAY be shared across families under `--families`, and
/// adaptation state NEVER may — each family's operator adapts to its own acceptance rate — and today
/// nothing anywhere records that distinction.  Keeping `SampledSlots` to the TS slot vocabulary keeps
/// the two channels apart, as the reference does.
/// ⛔⛔ **`sampled_slots()` IS NOT `self.sampled`, and the difference is load-bearing.**  The slot
/// MAP mirrors `ts/priors.ts`'s registration list, which is the cross-tier census contract — and TS
/// registers `gtr.normalize` there even though it is CONFIGURATION, *"so the term reads it as a
/// field rather than capturing it in a closure"* (its own words).  ⇒ the TS slot map is a
/// serialization surface, NOT an answer to "what does this chain sample".
///
/// ★ Those are two different questions, and before the split this type could only answer the first.
/// `self.sampled` answers the second: it is what a checkpoint restores as the chain's POSITION.
/// ⚠ Increment 4 (`set_slot` → checkpoint) must therefore not assume `slots ≡ sampled`: a config-
/// carried slot is writable at SEED time and must not be restorable as sampler state mid-chain.
impl crate::engine::slots::SampledSlots for GtrModel {
    fn slot_names(&self) -> Vec<String> {
        ["gtr.exchangeabilities", "gtr.frequencies", "gtr.normalize"].iter().map(|s| s.to_string()).collect()
    }
    fn sampled_slots(&self) -> crate::engine::slots::SlotList {
        use crate::engine::slots::SlotValue;
        vec![
            ("gtr.exchangeabilities".to_string(), SlotValue::RealArray(self.sampled.exch.clone())),
            ("gtr.frequencies".to_string(), SlotValue::RealArray(self.sampled.freq.clone())),
            // TS: `m.set('gtr.normalize', { kind: 'RealArray', value: [normalize ? 1 : 0] })`.
            ("gtr.normalize".to_string(), SlotValue::scalar(if self.cfg.normalize { 1.0 } else { 0.0 })),
        ]
    }

    fn restore_slots(&mut self, slots: &crate::engine::slots::SlotList) -> Result<(), String> {
        use crate::engine::slots::{reals, verify_config_flag};
        self.sampled.exch = reals(slots, "gtr.exchangeabilities")?.to_vec();
        self.sampled.freq = reals(slots, "gtr.frequencies")?.to_vec();
        // ⚠ CONFIGURATION, verified not adopted — see `verify_config_flag`.
        verify_config_flag(slots, "gtr.normalize", self.cfg.normalize)?;
        Ok(())
    }
    /// ⚠ NOT the identity: the writer FLATTENS each array into indexed columns under an ABBREVIATED
    /// prefix (`gtr.exchangeabilities` -> `gtr.exch{i}`), and does not trace `gtr.normalize` at all —
    /// it is configuration carried in the slot map (TS seeds it `[normalize ? 1 : 0]` so the term
    /// reads it as a field rather than capturing it in a closure) and never changes.
    fn trace_entries(&self) -> Vec<(String, f64)> {
        self.sampled.exch
            .iter()
            .enumerate()
            .map(|(i, e)| (format!("gtr.exch{i}"), *e))
            .chain(self.sampled.freq.iter().enumerate().map(|(a, f)| (format!("gtr.freq{a}"), *f)))
            .collect()
    }
}

/// C-mixture: class weights, per-class equilibria and the shared exchangeabilities.
impl crate::engine::slots::SampledSlots for CMixtureResident {
    fn slot_names(&self) -> Vec<String> {
        ["mix.weights", "mix.frequencies", "mix.exchangeabilities", "mix.normalize"]
            .iter().map(|s| s.to_string()).collect()
    }
    fn sampled_slots(&self) -> crate::engine::slots::SlotList {
        use crate::engine::slots::SlotValue;
        vec![
            ("mix.weights".to_string(), SlotValue::RealArray(self.sampled.weights.clone())),
            (
                "mix.frequencies".to_string(),
                SlotValue::RealArray(self.sampled.frequencies.iter().flatten().copied().collect()),
            ),
            (
                "mix.exchangeabilities".to_string(),
                SlotValue::RealArray(self.sampled.exchangeabilities.clone()),
            ),
            // ⚠ CONFIGURATION, registered by the reference for the same reason `gtr.normalize` is
            // (`m.set('mix.normalize', { kind: 'RealArray', value: [normalize ? 1 : 0] })`) — so the
            // term reads it as a field rather than capturing it.  It was MISSING here, found by the
            // same per-term comparison against the reference's `stateSchema` that found CAT's three.
            ("mix.normalize".to_string(), SlotValue::scalar(if self.cfg.normalize { 1.0 } else { 0.0 })),
        ]
    }

    fn restore_slots(&mut self, slots: &crate::engine::slots::SlotList) -> Result<(), String> {
        use crate::engine::slots::{chunked, reals, verify_config_flag};
        self.sampled.weights = reals(slots, "mix.weights")?.to_vec();
        let w = self.sampled.frequencies.first().map(|r| r.len()).unwrap_or(0);
        self.sampled.frequencies =
            chunked(reals(slots, "mix.frequencies")?, w, "mix.frequencies")?;
        self.sampled.exchangeabilities = reals(slots, "mix.exchangeabilities")?.to_vec();
        verify_config_flag(slots, "mix.normalize", self.cfg.normalize)?;
        Ok(())
    }
    fn trace_entries(&self) -> Vec<(String, f64)> {
        let mut out: Vec<(String, f64)> = self
            .sampled.weights.iter().enumerate().map(|(k, w)| (format!("cmixture.weight{k}"), *w)).collect();
        for (k, f) in self.sampled.frequencies.iter().enumerate() {
            out.extend(f.iter().enumerate().map(|(a, v)| (format!("cmixture.freq{k}_{a}"), *v)));
        }
        out.extend(
            self.sampled.exchangeabilities.iter().enumerate().map(|(i, v)| (format!("cmixture.exch{i}"), *v)),
        );
        out
    }
}

/// MutSel: ⚠ the fitness columns are indexed by `free_indices`, a SUBSET of `0..fitness.len()` (one
/// amino acid is pinned as the reference), and `mutsel.kappa` appears only when it is sampled.
/// Neither shape is expressible as a flat `0..n` rendering, which is why renderings are a method.
impl crate::engine::slots::SampledSlots for MutSelModel {
    fn slot_names(&self) -> Vec<String> {
        let mut v = vec!["mutsel.fitness".to_string()];
        if self.cfg.sample_kappa {
            v.push("mutsel.kappa".to_string());
        }
        v
    }
    fn sampled_slots(&self) -> crate::engine::slots::SlotList {
        use crate::engine::slots::SlotValue;
        let mut v = vec![("mutsel.fitness".to_string(), SlotValue::RealArray(self.sampled.fitness.clone()))];
        if self.cfg.sample_kappa {
            v.push(("mutsel.kappa".to_string(), SlotValue::scalar(self.sampled.kappa)));
        }
        v
    }

    fn restore_slots(&mut self, slots: &crate::engine::slots::SlotList) -> Result<(), String> {
        use crate::engine::slots::{opt_slot, reals, scalar};
        self.sampled.fitness = reals(slots, "mutsel.fitness")?.to_vec();
        // ⚠ κ is emitted only when the run samples it, so its ABSENCE is meaningful and a
        // disagreement between payload and run is a checkpoint that does not fit.
        match (opt_slot(slots, "mutsel.kappa").is_some(), self.cfg.sample_kappa) {
            (true, true) => self.sampled.kappa = scalar(slots, "mutsel.kappa")?,
            (false, false) => {}
            (present, sampling) => {
                return Err(format!(
                    "slot 'mutsel.kappa' present={present} but this run samples kappa={sampling}"
                ))
            }
        }
        Ok(())
    }
    fn trace_entries(&self) -> Vec<(String, f64)> {
        let mut out: Vec<(String, f64)> = self
            .cfg.free_indices.iter().map(|&i| (format!("mutsel.f{i}"), self.sampled.fitness[i])).collect();
        if self.cfg.sample_kappa {
            out.push(("mutsel.kappa".into(), self.sampled.kappa));
        }
        out
    }
}

/// CAT: the per-class profiles, rendered with NESTED indices `cat.p{c}_{a}`.
impl crate::engine::slots::SampledSlots for CatResident {
    /// ⛔⛔ IT DECLARED **ONE** SLOT AND HOLDS **FOUR** PIECES OF STATE — found by writing the
    /// INVERSE, which is the only thing that could have.  ✔ MEASURED: `ts/cluster/cat.ts` registers
    /// `column.catClass`, `cat.profiles`, `cat.alphaZ` and (under CAT-GTR) `cat.rho`; the port
    /// declared `cat.profiles` alone, while `CatResumeState` — the independently-derived answer to
    /// *"what must survive a checkpoint"* — carries all four (`z_map`, `profiles`, `alpha_z`,
    /// `rho`).  A generic channel built on the old declaration would have written a CAT checkpoint
    /// with the partition, the DP concentration and the shared exchangeabilities missing, and the
    /// resume would have succeeded.
    ///
    /// ★ `cat.rho` is CONDITIONAL, exactly as the reference makes it
    /// (`...(gtr ? [CAT_RHO_SLOT] : [])`): F81/Poisson CAT has no shared ρ, and emitting an empty
    /// slot would restore as "ρ is the empty vector" rather than "there is no ρ".
    fn slot_names(&self) -> Vec<String> {
        let mut v = vec![
            "column.catClass".to_string(),
            "cat.profiles".to_string(),
            "cat.alphaZ".to_string(),
        ];
        if self.sampled.rho.is_some() {
            v.push("cat.rho".to_string());
        }
        v
    }
    fn sampled_slots(&self) -> crate::engine::slots::SlotList {
        use crate::engine::slots::SlotValue;
        // ⛔ SORTED + stringified, the convention every StringMap slot in this file uses
        // ([[canonical-enumeration-ledger-reproducibility]]).
        let z: Vec<(String, String)> =
            self.sampled.z_map.iter().map(|(k, v)| (k.clone(), v.to_string())).collect();
        // ⚠ ordered by `sort_js_object_keys` at construction — see its doc.
        let mut out = vec![
            ("column.catClass".to_string(), SlotValue::string_map(z)),
            (
                "cat.profiles".to_string(),
                SlotValue::RealArray(self.sampled.profiles.iter().flatten().copied().collect()),
            ),
            ("cat.alphaZ".to_string(), SlotValue::scalar(self.sampled.alpha_z)),
        ];
        if let Some(rho) = self.sampled.rho.as_ref() {
            out.push(("cat.rho".to_string(), SlotValue::RealArray(rho.clone())));
        }
        out
    }

    fn restore_slots(&mut self, slots: &crate::engine::slots::SlotList) -> Result<(), String> {
        use crate::engine::slots::{chunked, class_map, opt_slot, reals, scalar};
        self.sampled.z_map = class_map(slots, "column.catClass")?;
        // ⛔ The width is the alphabet (fixed by this run); the COUNT comes from the payload,
        // because the DP grows K as the chain runs.
        let w = self.sampled.profiles.first().map(|r| r.len()).unwrap_or(0);
        self.sampled.profiles = chunked(reals(slots, "cat.profiles")?, w, "cat.profiles")?;
        self.sampled.alpha_z = scalar(slots, "cat.alphaZ")?;
        match (opt_slot(slots, "cat.rho").is_some(), self.sampled.rho.is_some()) {
            (true, true) => self.sampled.rho = Some(reals(slots, "cat.rho")?.to_vec()),
            (false, false) => {}
            (present, gtr) => {
                return Err(format!(
                    "slot 'cat.rho' present={present} but this run is CAT-GTR={gtr}"
                ))
            }
        }
        Ok(())
    }
    fn trace_entries(&self) -> Vec<(String, f64)> {
        let mut out = Vec::new();
        for (c, prof) in self.sampled.profiles.iter().enumerate() {
            out.extend(prof.iter().enumerate().map(|(a, v)| (format!("cat.p{c}_{a}"), *v)));
        }
        out
    }
}

/// §I3b — the resumable `--gtr` run-state: the DRIFTED exch/freq + the block-Gibbs K/S ADAPTATION state
/// (`freq_k`/`freq_s`/`freq_n_adapt`/`freq_last_tput`/`freq_k_dir`/`freq_win`, `exch_k`/`exch_win`).  The FIXED
/// config (`normalize`/`w_freq`/`a_pi`/`w_exch`/`a_rho`/`b_rho`) is NOT carried — it is rebuilt from the run's
/// GTR config on resume, so only the drifted + adapted fields round-trip.  Restoring these (then rebuilding
/// the resident `q=build_gtr_q(exch,freq)` + re-scoring `cur_ll`) makes a GTR checkpoint→resume byte-identical,
/// including across the once-at-iter-99 K/S adapt (which reads the full-window `freq_win`/`exch_win` counts).
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct GtrResumeState {
    pub exch: Vec<f64>,
    pub freq: Vec<f64>,
    pub freq_k: usize,
    pub freq_s: f64,
    pub freq_n_adapt: usize,
    pub freq_last_tput: f64,
    pub freq_k_dir: i64,
    pub freq_win: (u32, u32),
    pub exch_k: usize,
    pub exch_win: (u32, u32),
}

impl GtrResumeState {
    pub fn from_model(gm: &GtrModel) -> Self {
        GtrResumeState {
            exch: gm.sampled.exch.clone(),
            freq: gm.sampled.freq.clone(),
            freq_k: gm.adapt.freq_k,
            freq_s: gm.adapt.freq_s,
            freq_n_adapt: gm.adapt.freq_n_adapt,
            freq_last_tput: gm.adapt.freq_last_tput,
            freq_k_dir: gm.adapt.freq_k_dir,
            freq_win: gm.adapt.freq_win,
            exch_k: gm.adapt.exch_k,
            exch_win: gm.adapt.exch_win,
        }
    }
    /// Restore the drifted + adapted fields into a freshly-constructed `GtrModel` (leaving its fixed config —
    /// `normalize`/`w_freq`/`a_pi`/`w_exch`/`a_rho`/`b_rho` — intact).
    pub fn apply_to(&self, gm: &mut GtrModel) {
        gm.sampled.exch = self.exch.clone();
        gm.sampled.freq = self.freq.clone();
        gm.adapt.freq_k = self.freq_k;
        gm.adapt.freq_s = self.freq_s;
        gm.adapt.freq_n_adapt = self.freq_n_adapt;
        gm.adapt.freq_last_tput = self.freq_last_tput;
        gm.adapt.freq_k_dir = self.freq_k_dir;
        gm.adapt.freq_win = self.freq_win;
        gm.adapt.exch_k = self.exch_k;
        gm.adapt.exch_win = self.exch_win;
    }
}

/// §I3b — the resumable `--sample-cat` DP run-state: the GROWABLE per-class `profiles` (K×A, K varies with the
/// DP), the column→class `z_map`, the DP concentration `alpha_z`, and (CAT-GTR only) the shared `rho`.  The
/// FIXED config (base_eqm/a_pi/α-prior/a_rho/normalize/aux_classes/kappas/widths/weights/leaf_names) is NOT
/// carried — it is rebuilt from the run's CAT config on resume.  `z_map` is serialized SORTED (its
/// `FxHashMap` iteration order is non-deterministic) so the checkpoint bytes are stable; `profiles` stays a
/// NESTED `Vec<Vec<f64>>` (carries K and A exactly — unlike the lossy flattened `MoveChainOut.final_cat`),
/// and `rho` round-trips as `Option` (None = CAT-Poisson, bit-identical to no-ρ).
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct CatResumeState {
    pub z_map: Vec<(String, usize)>,
    pub profiles: Vec<Vec<f64>>,
    pub alpha_z: f64,
    pub rho: Option<Vec<f64>>,
}

impl CatResumeState {
    pub fn from_model(cr: &CatResident) -> Self {
        let mut z_map: Vec<(String, usize)> = cr.sampled.z_map.iter().map(|(k, &v)| (k.clone(), v)).collect();
        z_map.sort_unstable();
        CatResumeState { z_map, profiles: cr.sampled.profiles.clone(), alpha_z: cr.sampled.alpha_z, rho: cr.sampled.rho.clone() }
    }
    /// Restore the drifted DP state into a freshly-constructed `CatResident` (leaving its fixed config intact).
    pub fn apply_to(&self, cr: &mut CatResident) {
        cr.sampled.z_map = self.z_map.iter().cloned().collect();
        cr.sampled.profiles = self.profiles.clone();
        cr.sampled.alpha_z = self.alpha_z;
        cr.sampled.rho = self.rho.clone();
    }
}

/// §I3b — the resumable `--mixdom` / `--sample-mixdom` run-state.  MixDom OWNS BOTH factors; its drifted state
/// is the ψ indel-ordering auxiliary (`FxHashMap<BranchKey,Vec<u8>>`, variable-size) + the per-domain params
/// (freq/exch/ins_rate/del_rate), `dom_dist`, `kappa_main`, AND the block-Gibbs K/S adaptation (freq_k/s +
/// train_window).  The FIXED config (ext/frag/leaf_names/a/f/weights/priors) is rebuilt from the d3f1 wire, NOT
/// carried.  The lossy `MoveChainOut.final_mixdom` (flattened, no adaptation) + parity-only `final_psi` can't
/// drive a byte-identical resume ⇒ this structured state is required.  `q`/`pi` are the FIXED decoupled base
/// (NOT derived from the mixture params) and are never rebuilt; the resume re-scores via the ORDERED forward.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct MixDomResumeState {
    /// per-domain `(freq, exch, ins_rate, del_rate)`.
    pub domains: Vec<(Vec<f64>, Vec<f64>, f64, f64)>,
    pub dom_dist: Vec<f64>,
    pub kappa_main: f64,
    /// ψ rows, canonical lo→hi (same shape/order as `final_psi`).
    pub psi: Vec<(Node, Node, Vec<u8>)>,
    pub freq_k: usize,
    pub freq_s: f64,
    pub freq_nadapt: u32,
    pub freq_last_tput: f64,
    pub freq_kdir: i64,
    pub exch_k: usize,
    pub kappa_sigma: f64,
    pub rate_sigma: f64,
    pub train_window: [(u32, u32); 4],
}

impl MixDomResumeState {
    pub fn from_resident(md: &MixDomResident) -> Self {
        let domains = md
            .sampled.params
            .domains
            .iter()
            .map(|dm| (dm.freq.clone(), dm.exch.clone(), dm.ins_rate, dm.del_rate))
            .collect();
        let mut psi: Vec<(Node, Node, Vec<u8>)> =
            md.sampled.psi.iter().map(|(&bk, p)| { let (lo, hi) = parse_branch(bk); (lo, hi, p.clone()) }).collect();
        psi.sort_unstable_by_key(|&(a, b, _)| (a, b));
        MixDomResumeState {
            domains,
            dom_dist: md.sampled.params.dom_dist.clone(),
            kappa_main: md.sampled.params.kappa_main,
            psi,
            freq_k: md.adapt.freq_k,
            freq_s: md.adapt.freq_s,
            freq_nadapt: md.adapt.freq_nadapt,
            freq_last_tput: md.adapt.freq_last_tput,
            freq_kdir: md.adapt.freq_kdir,
            exch_k: md.adapt.exch_k,
            kappa_sigma: md.adapt.kappa_sigma,
            rate_sigma: md.adapt.rate_sigma,
            train_window: md.adapt.train_window,
        }
    }
    /// Restore the drifted params + ψ + adaptation into a freshly-constructed `MixDomResident` (leaving its
    /// fixed config — ext/frag/leaf_names/a/f/weights/priors — intact).
    pub fn apply_to(&self, md: &mut MixDomResident) {
        for (dm, (freq, exch, ins_rate, del_rate)) in md.sampled.params.domains.iter_mut().zip(self.domains.iter()) {
            dm.freq = freq.clone();
            dm.exch = exch.clone();
            dm.ins_rate = *ins_rate;
            dm.del_rate = *del_rate;
        }
        md.sampled.params.dom_dist = self.dom_dist.clone();
        md.sampled.params.kappa_main = self.kappa_main;
        md.sampled.psi = self.psi.iter().map(|(lo, hi, p)| (make_branch_key(*lo, *hi), p.clone())).collect();
        md.adapt.freq_k = self.freq_k;
        md.adapt.freq_s = self.freq_s;
        md.adapt.freq_nadapt = self.freq_nadapt;
        md.adapt.freq_last_tput = self.freq_last_tput;
        md.adapt.freq_kdir = self.freq_kdir;
        md.adapt.exch_k = self.exch_k;
        md.adapt.kappa_sigma = self.kappa_sigma;
        md.adapt.rate_sigma = self.rate_sigma;
        md.adapt.train_window = self.train_window;
    }
}

/// The GTR-frequency conditional pseudocount vector `Dirichlet(a_pi,…,a_pi)` (length A) — the term's
/// frequency prior (`gtrBlockGibbsPrior.logProb`'s Dirichlet part).
pub(crate) fn gtr_freq_prior_alpha(a: usize, a_pi: f64) -> Vec<f64> {
    vec![a_pi; a]
}

/// The FULL GTR term prior `Σ_index logGammaPdf(exch_i; a_ρ,b_ρ) + logDirichletDensity(freq; a_π)`,
/// summed in index order EXACTLY as TS `gtrBlockGibbsPrior.logProb`.  A GTR move's prior delta is the
/// difference of this over the proposed vs current (exch, freq), matching the runner's
/// `sumPrior(proposed) − sumPrior(current)` bit-for-bit — including the f64 association of adding the
/// (unchanged) other block to BOTH sums before subtracting.  This replaced the per-block Gamma delta
/// (`Σ_block(new−old)`), which is the same math in a different association (~2e-15 off — a Phase-1
/// summation-STRATEGY discrepancy).
pub(crate) fn gtr_full_prior(exch: &[f64], freq: &[f64], a_rho: f64, b_rho: f64, a_pi: f64) -> f64 {
    let mut lp = 0.0f64;
    for &x in exch {
        lp += crate::kernels::block_gibbs::log_gamma_pdf(x, a_rho, b_rho);
    }
    lp += crate::kernels::block_gibbs::log_dirichlet_density(freq, &gtr_freq_prior_alpha(freq.len(), a_pi));
    lp
}

/// JSON wire form of the GTR block-Gibbs config at the wasm boundary.  Empty string ⇒ `None`.
#[derive(serde::Serialize, serde::Deserialize, Clone)]
pub struct GtrModelWire {
    pub exch: Vec<f64>,
    pub freq: Vec<f64>,
    pub normalize: bool,
    pub w_freq: f64,
    pub freq_k: usize,
    pub freq_s: f64,
    pub a_pi: f64,
    pub w_exch: f64,
    pub exch_k: usize,
    pub a_rho: f64,
    pub b_rho: f64,
}
impl GtrModelWire {
    pub fn to_gtr_model(self) -> GtrModel {
        let a = self.freq.len();
        let num_pairs = a * (a.saturating_sub(1)) / 2;
        // TS FreqBlockOperator / ExchBlockOperator constructor clamps (freq K∈[2,A], S≥2; exch K∈[1,numPairs]).
        let freq_k = self.freq_k.clamp(2, a.max(2));
        let exch_k = self.exch_k.clamp(1, num_pairs.max(1));
        GtrModel {
            sampled: GtrSampled { exch: self.exch, freq: self.freq },
            adapt: GtrAdapt {
                freq_k,
                freq_s: self.freq_s.max(2.0),
                freq_n_adapt: 0,
                freq_last_tput: -1.0,
                freq_k_dir: 1,
                freq_win: (0, 0),
                exch_k,
                exch_win: (0, 0),
            },
            prior: GtrPrior { a_pi: self.a_pi, a_rho: self.a_rho, b_rho: self.b_rho },
            cfg: GtrCfg { normalize: self.normalize, w_freq: self.w_freq, w_exch: self.w_exch },
        }
    }
}

/// Parse the wasm GTR JSON (`""` ⇒ `None`; malformed ⇒ also `None`).
pub fn parse_gtr_model_json(s: &str) -> Option<GtrModel> {
    if s.is_empty() {
        return None;
    }
    serde_json::from_str::<GtrModelWire>(s).ok().map(|w| w.to_gtr_model())
}

// ---------------------------------------------------------------------------
// Goldman-Yang (GY94) codon substitution factor (§18.1) — port of
// `ts/substmodels/goldman-yang.ts goldmanYangKaKsPrior`.
// ---------------------------------------------------------------------------

/// GY94 codon model state (`--sample-gy-omega`).  Owns ω (dN/dS) + κ (ts/tv) — the resident `q`/`pi`
/// are DERIVED from them + the FIXED `codon_freqs` via [`crate::models::codon::build_gy94_rate_matrix`], `q`
/// rebuilt on an accepted ω/κ slide (`pi` never changes — the codon freqs are not resampled, UNLIKE
/// GTR).  The sibling of [`GtrModel`] but simpler: a multiplicative scalar slide (arm 12/13 pattern),
/// no block-Gibbs / E-step, and σ is FIXED at `initialSigma` (`ScalarLogSlideOperator.adapt` guards
/// `if(!isBurnIn) return` ⇒ never fires for the engine's `burnIn=0`, so no adaptation state).  Mutually
/// exclusive with `gtr` (both own the substitution generator).  NOT `Copy` (Vec field).
#[derive(Clone)]
pub struct Gy94Model {
    /// ★ THE SAMPLER STATE, and nothing else (see `GtrModel`'s note on why this is a FIELD).
    pub sampled: Gy94Sampled,
    pub adapt: Gy94Adapt,
    pub prior: Gy94Prior,
    pub cfg: Gy94Cfg,
}

/// GY94 sampler state: the two scalars the ω/κ slides move.
/// ⚠ `kappa` is sampler state whenever `cfg.sample_kappa`; when that is false it is a fixed
/// scalar that still lives here, because the SLOT it maps to does not change shape with a flag.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct Gy94Sampled {
    pub omega: f64, // current ω (mutated by omegaSlide on accept)
    pub kappa: f64, // current κ (mutated by kappaSlide on accept, if sample_kappa)
}

/// GY94 adaptation state.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct Gy94Adapt {
    pub sigma: f64, // INITIAL log-space RW step σ (CO-4 Tier B: seeds guarded_log_sigma[16/17]; adapted during burn-in, fixed at burnIn=0)
}

/// GY94 prior hyperparameters: ω ~ Gamma(omega_shape, omega_rate), κ ~ Gamma(kappa_*).
#[derive(Clone)]
pub struct Gy94Prior {
    pub omega_shape: f64,
    pub omega_rate: f64,
    pub kappa_shape: f64,
    pub kappa_rate: f64,
}

/// GY94 fixed configuration.  ⚠ `codon_freqs` is the FIXED codon equilibrium — an input, not a
/// sampled vector — so it is configuration however large it is.
#[derive(Clone)]
pub struct Gy94Cfg {
    pub codon_freqs: Vec<f64>, // length 61, STANDARD_CODON_ORDER order (FIXED — the codon eqm)
    pub normalize: bool,
    pub w_omega: f64,     // omegaSlide selection weight
    pub w_kappa: f64,     // kappaSlide selection weight (only pooled when sample_kappa)
    pub sample_kappa: bool,
}

/// ⛔ The SAMPLED/FIXED split for GY94, declared once.  Of this struct's 12 fields exactly TWO
/// drift as the chain runs: `omega` (mutated by `omegaSlide` on accept) and `kappa` (by
/// `kappaSlide`, when `sample_kappa`).  The other ten — `codon_freqs`, `normalize`, the two move
/// weights, `sigma`, and the four Gamma prior hyperparameters — are FIXED configuration supplied
/// by the command line on every run, and must NOT be resumed, traced or shared across families.
/// ⚠ `kappa` is listed unconditionally even when `sample_kappa` is false: it is then a constant,
/// and a slot vocabulary that CHANGED SHAPE with a config flag would make the trace's column set
/// depend on the run, which is exactly what the scalar-trace writer does today.
impl crate::engine::slots::SampledSlots for Gy94Model {
    fn slot_names(&self) -> Vec<String> {
        vec!["codon.omega".to_string(), "codon.kappa".to_string()]
    }
    fn sampled_slots(&self) -> crate::engine::slots::SlotList {
        use crate::engine::slots::SlotValue;
        vec![
            ("codon.omega".to_string(), SlotValue::scalar(self.sampled.omega)),
            ("codon.kappa".to_string(), SlotValue::scalar(self.sampled.kappa)),
        ]
    }

    fn restore_slots(&mut self, slots: &crate::engine::slots::SlotList) -> Result<(), String> {
        use crate::engine::slots::scalar;
        self.sampled.omega = scalar(slots, "codon.omega")?;
        self.sampled.kappa = scalar(slots, "codon.kappa")?;
        Ok(())
    }
    fn trace_entries(&self) -> Vec<(String, f64)> {
        vec![("codon.omega".into(), self.sampled.omega), ("codon.kappa".into(), self.sampled.kappa)]
    }
}

/// GY94 prior arguments `(ω, κ, ω_shape, ω_rate, κ_shape, κ_rate, sample_kappa)` for [`engine_prior`];
/// `None` ⇒ no GY94 term (contributes +0).  A GY94 arm passes the PROPOSED ω/κ for `newPrior` and the
/// resident ones for `curPrior`.  All scalars (no borrow), so it is `Copy`.
pub(crate) type Gy94PriorArgs = Option<(f64, f64, f64, f64, f64, f64, bool)>;

/// The FULL GY94 term prior `logGammaPdf(ω; ω_shape,ω_rate) [+ logGammaPdf(κ; κ_shape,κ_rate) when
/// sample_kappa]`, summed in ω-then-κ order EXACTLY as TS `goldmanYangKaKsPrior.logProb`.  Reuses
/// [`crate::kernels::block_gibbs::log_gamma_pdf`], which is byte-identical to the TS `logGammaDensity` (same
/// Lanczos `logGamma`, same `sh·ln(rt) − logΓ(sh) + (sh−1)·ln(x) − rt·x` form).
pub(crate) fn gy94_full_prior(omega: f64, kappa: f64, o_sh: f64, o_rt: f64, k_sh: f64, k_rt: f64, sample_kappa: bool) -> f64 {
    let mut lp = crate::kernels::block_gibbs::log_gamma_density(omega, o_sh, o_rt);
    if sample_kappa {
        lp += crate::kernels::block_gibbs::log_gamma_density(kappa, k_sh, k_rt);
    }
    lp
}

/// JSON wire form of the GY94 config at the wasm boundary.  Empty string ⇒ `None`.
#[derive(serde::Serialize, serde::Deserialize, Clone)]
pub struct Gy94ModelWire {
    pub omega: f64,
    pub kappa: f64,
    pub codon_freqs: Vec<f64>,
    pub normalize: bool,
    pub w_omega: f64,
    pub w_kappa: f64,
    pub sample_kappa: bool,
    pub sigma: f64,
    pub omega_shape: f64,
    pub omega_rate: f64,
    pub kappa_shape: f64,
    pub kappa_rate: f64,
}
impl Gy94ModelWire {
    pub fn to_gy94_model(self) -> Gy94Model {
        Gy94Model {
            sampled: Gy94Sampled { omega: self.omega, kappa: self.kappa },
            adapt: Gy94Adapt { sigma: self.sigma },
            prior: Gy94Prior {
                omega_shape: self.omega_shape,
                omega_rate: self.omega_rate,
                kappa_shape: self.kappa_shape,
                kappa_rate: self.kappa_rate,
            },
            cfg: Gy94Cfg {
                codon_freqs: self.codon_freqs,
                normalize: self.normalize,
                w_omega: self.w_omega,
                w_kappa: self.w_kappa,
                sample_kappa: self.sample_kappa,
            },
        }
    }
}

/// Parse the wasm GY94 JSON (`""` ⇒ `None`; malformed ⇒ also `None`).
pub fn parse_gy94_model_json(s: &str) -> Option<Gy94Model> {
    if s.is_empty() {
        return None;
    }
    serde_json::from_str::<Gy94ModelWire>(s).ok().map(|w| w.to_gy94_model())
}

/// RASER-global-ν covarion/SSRV substitution sampler state (`--sample-raser`).  Owns ν (switching rate)
/// + optionally α (the +Γ shape of the m rate classes) — the resident `q` is the DENSE m·A COMPOUND
/// generator DERIVED from the FIXED base A×A `base_q`/`base_pi` + the current ν/α via
/// [`crate::models::raser::build_raser_compound_q`] (rebuilt on an accepted ν/α slide; the compound STATIONARY
/// `π(k,x)=w_k·base_pi(x)` is ν- AND α-independent ⇒ `pi` never changes).  Sibling of [`Gy94Model`]: a
/// multiplicative scalar slide (arm 16/17 pattern), σ FIXED (`LogSlideOperator.adapt` guards
/// `if(!isBurnIn) return` ⇒ never fires for the engine's `burnIn=0`).  Because the compound is a bigger
/// (m·A) alphabet the LIKELIHOOD peel uses the m·A leaf-broadcast ObsTable (set in [`EngineState::new`]);
/// RASER × align/topology (whose PROPOSAL scores at the A-alphabet base — see
/// [[align-proposal-base-vs-current-sub]]) needs a dual obs-table and is DEFERRED-BY-NAME.  Mutually
/// exclusive with `gtr`/`gy94` (all own the substitution generator).  NOT `Copy` (Vec fields).
#[derive(Clone)]
pub struct RaserModel {
    /// ★ THE SAMPLER STATE, and nothing else (see `GtrModel`'s note).
    pub sampled: RaserSampled,
    pub adapt: RaserAdapt,
    pub prior: RaserPrior,
    pub cfg: RaserCfg,
}

/// RASER sampler state: the switching rate and (when sampled) the Γ shape.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct RaserSampled {
    pub nu: f64,    // current ν switching rate (mutated by nuSlide on accept)
    pub alpha: f64, // current Γ shape α (mutated by alphaSlide on accept, if sample_alpha)
}

/// RASER adaptation state.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct RaserAdapt {
    pub sigma: f64, // INITIAL log-space RW step σ (CO-4 Tier B: seeds guarded_log_sigma[59 ν / 60 α]; adapted during burn-in, fixed at burnIn=0)
}

/// RASER prior hyperparameters.
#[derive(Clone)]
pub struct RaserPrior {
    pub nu_shape: f64,    // ν ~ Gamma(shape, rate) prior (raserPrior default {1,1})
    pub nu_rate: f64,
    pub alpha_shape: f64, // α ~ Gamma(shape, rate) prior (raserPrior default {2,1})
    pub alpha_rate: f64,
}

/// RASER fixed configuration.  ⚠ `base_q`/`base_pi` are the FIXED input generator the compound
/// ν-process is built over — inputs, not sampled vectors.
#[derive(Clone)]
pub struct RaserCfg {
    pub base_q: Vec<f64>,  // A×A base generator (row-major, FIXED)
    pub base_pi: Vec<f64>, // A base eqm (FIXED)
    pub m: usize,          // # Γ rate classes (FIXED)
    pub sample_alpha: bool,
    pub w_nu: f64,         // nuSlide selection weight
    pub w_alpha: f64,      // alphaSlide selection weight (only pooled when sample_alpha)
}

/// ⛔ The SAMPLED/FIXED split for RASER, declared once.  Of this struct's 13 fields exactly TWO
/// drift: `nu` (the switching rate, mutated by `nuSlide`) and `alpha` (the Gamma shape, by
/// `alphaSlide` when `sample_alpha`).  `base_q` / `base_pi` / `m` are the FIXED base generator;
/// the rest are prior hyperparameters, move weights and the proposal width.
/// ⚠ The slot NAME for `alpha` is `raser.gammaAlpha`, not `raser.alpha` — these are the
/// TypeScript slot names, and inventing a tidier one here would silently break every cross-tier
/// comparison that keys on them.
impl crate::engine::slots::SampledSlots for RaserModel {
    fn slot_names(&self) -> Vec<String> {
        vec!["raser.nu".to_string(), "raser.gammaAlpha".to_string()]
    }
    fn sampled_slots(&self) -> crate::engine::slots::SlotList {
        use crate::engine::slots::SlotValue;
        vec![
            ("raser.nu".to_string(), SlotValue::scalar(self.sampled.nu)),
            ("raser.gammaAlpha".to_string(), SlotValue::scalar(self.sampled.alpha)),
        ]
    }

    fn restore_slots(&mut self, slots: &crate::engine::slots::SlotList) -> Result<(), String> {
        use crate::engine::slots::scalar;
        self.sampled.nu = scalar(slots, "raser.nu")?;
        self.sampled.alpha = scalar(slots, "raser.gammaAlpha")?;
        Ok(())
    }
    fn trace_entries(&self) -> Vec<(String, f64)> {
        vec![("raser.nu".into(), self.sampled.nu), ("raser.gammaAlpha".into(), self.sampled.alpha)]
    }
}

impl RaserModel {
    /// The dense m·A compound generator + stationary at the CURRENT (ν, α), via the shared
    /// [`crate::models::raser::build_raser_compound_q`] (uniform switch weights 1/m).
    pub(crate) fn compound(&self) -> (Vec<f64>, Vec<f64>) {
        let rates = crate::numerics::gamma::yang_gamma_rates(self.cfg.m, self.sampled.alpha);
        let sw = vec![1.0 / self.cfg.m as f64; self.cfg.m];
        crate::models::raser::build_raser_compound_q(&self.cfg.base_q, &self.cfg.base_pi, &rates, self.sampled.nu, &sw)
    }
}

/// The FULL RASER term prior `logGammaPdf(ν; ν_shape,ν_rate) [+ logGammaPdf(α; α_shape,α_rate) when
/// sample_alpha]`, in ν-then-α order EXACTLY as TS `raserPrior.logProb`.  Reuses
/// [`crate::kernels::block_gibbs::log_gamma_pdf`] (byte-identical to the TS `logGammaDensity`).
pub(crate) fn raser_scalar_prior(nu: f64, alpha: f64, nu_sh: f64, nu_rt: f64, a_sh: f64, a_rt: f64, sample_alpha: bool) -> f64 {
    let mut lp = crate::kernels::block_gibbs::log_gamma_density(nu, nu_sh, nu_rt);
    if sample_alpha {
        lp += crate::kernels::block_gibbs::log_gamma_density(alpha, a_sh, a_rt);
    }
    lp
}

/// JSON wire form of the RASER config at the wasm boundary.  Empty string ⇒ `None`.
#[derive(serde::Serialize, serde::Deserialize, Clone)]
pub struct RaserModelWire {
    pub base_q: Vec<f64>,
    pub base_pi: Vec<f64>,
    pub m: usize,
    pub nu: f64,
    pub alpha: f64,
    pub sample_alpha: bool,
    pub sigma: f64,
    pub w_nu: f64,
    pub w_alpha: f64,
    pub nu_shape: f64,
    pub nu_rate: f64,
    pub alpha_shape: f64,
    pub alpha_rate: f64,
}
impl RaserModelWire {
    pub fn to_raser_model(self) -> RaserModel {
        RaserModel {
            sampled: RaserSampled { nu: self.nu, alpha: self.alpha },
            adapt: RaserAdapt { sigma: self.sigma },
            prior: RaserPrior { nu_shape: self.nu_shape, nu_rate: self.nu_rate, alpha_shape: self.alpha_shape, alpha_rate: self.alpha_rate },
            cfg: RaserCfg { base_q: self.base_q, base_pi: self.base_pi, m: self.m, sample_alpha: self.sample_alpha, w_nu: self.w_nu, w_alpha: self.w_alpha },
        }
    }
}

/// Parse the wasm RASER JSON (`""` ⇒ `None`; malformed ⇒ also `None`).
pub fn parse_raser_model_json(s: &str) -> Option<RaserModel> {
    if s.is_empty() {
        return None;
    }
    serde_json::from_str::<RaserModelWire>(s).ok().map(|w| w.to_raser_model())
}

/// MutSel (mutation-selection) codon substitution sampler state (`--sample-mutsel`).  Owns a
/// length-`dim` scaled-fitness vector (`dim`=20 AA [default] or 61 codon; one coordinate is the FIXED
/// reference held at its initial value, the rest are the `free_indices`) + optionally κ (ts/tv) — the
/// resident `q`/`pi` are DERIVED from them + the FIXED `nuc_freqs` via `crate::models::codon::build_mutsel_*`.
/// SAME 61-codon alphabet as GY94 (no compound alphabet ⇒ composes with align/topology, unlike RASER).
/// Two DIVERGENCES from [`Gy94Model`]: (a) the fitness is a VECTOR ⇒ fitnessSlide picks a random free
/// index (an rng draw) then an ADDITIVE Gaussian step (logHR=0); (b) `pi ∝ (∏φ)·e^{F}` CHANGES with F
/// ⇒ a fitnessSlide accept rebuilds BOTH `q` and `pi` (a κ-slide rebuilds only `q` — π is κ-independent).
/// Mutually exclusive with `gtr`/`gy94`/`raser`.  NOT `Copy` (Vec fields).
#[derive(Clone)]
pub struct MutSelModel {
    /// ★ THE SAMPLER STATE, and nothing else (see `GtrModel`'s note).
    pub sampled: MutSelSampled,
    pub adapt: MutSelAdapt,
    pub prior: MutSelPrior,
    pub cfg: MutSelCfg,
}

/// MutSel sampler state.  ⚠ `fitness` is the WHOLE vector including the pinned reference entry;
/// which coordinates actually move is `cfg.free_indices`, a fixed index set.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct MutSelSampled {
    pub fitness: Vec<f64>, // scaled fitness (len 20 aa / 61 codon; reference held fixed)
    pub kappa: f64,        // current κ (mutated by kappaSlide on accept, if sample_kappa)
}

/// MutSel adaptation state: the two RW step sizes.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct MutSelAdapt {
    pub sigma_fitness: f64, // additive-RW step σ (fitnessSlide; fixed at burnIn=0)
    pub sigma_kappa: f64,   // multiplicative-RW step σ (kappaSlide; fixed at burnIn=0)
}

/// MutSel prior hyperparameters.
#[derive(Clone)]
pub struct MutSelPrior {
    pub fitness_prior_sd: f64, // zero-mean Gaussian prior SD per free fitness
    pub kappa_shape: f64,      // κ ~ Gamma(shape, rate) prior
    pub kappa_rate: f64,
}

/// MutSel fixed configuration.
#[derive(Clone)]
pub struct MutSelCfg {
    pub free_indices: Vec<usize>, // the sampled coordinates (reference excluded)
    pub nuc_freqs: Vec<f64>,      // length-4 ACGT mutation freqs (FIXED)
    pub codon_mode: bool,         // false ⇒ 20-AA fitness (build_mutsel_rate_matrix); true ⇒ 61-codon
    pub sample_kappa: bool,
    pub normalize: bool,
    pub w_fitness: f64,           // fitnessSlide selection weight
    pub w_kappa: f64,             // kappaSlide selection weight (only pooled when sample_kappa)
}

impl MutSelModel {
    /// The 61-codon MutSel generator + stationary at the given fitness/κ (mode-appropriate builder).
    pub(crate) fn build_q(&self, fitness: &[f64], kappa: f64) -> (Vec<f64>, Vec<f64>) {
        if self.cfg.codon_mode {
            crate::models::codon::build_mutsel_rate_matrix_codon(fitness, kappa, &self.cfg.nuc_freqs, self.cfg.normalize)
                .expect("engine: MutSel codon-level Q build")
        } else {
            crate::models::codon::build_mutsel_rate_matrix(fitness, kappa, &self.cfg.nuc_freqs, self.cfg.normalize)
                .expect("engine: MutSel AA-level Q build")
        }
    }
}

/// `log N(x | 0, sd²)` with the full normaliser — byte-identical to TS `mutsel.ts logNormalZeroMean`
/// (`−0.5·ln(2π·v) − x²/(2v)`, `v=sd²`; same libm ln on WASM via det-math).
pub(crate) fn mutsel_log_normal_zero_mean(x: f64, sd: f64) -> f64 {
    let v = sd * sd;
    -0.5 * (2.0 * std::f64::consts::PI * v).dln() - (x * x) / (2.0 * v)
}

/// The FULL MutSel term prior `Σ_{k free} logN(F_k;0,sd) [+ logGammaPdf(κ) when sample_kappa]`, in the
/// free-index-then-κ order of TS `mutSelPrior.logProb` (the free indices in their stored order).
pub(crate) fn mutsel_scalar_prior(fitness: &[f64], free_indices: &[usize], sd: f64, kappa: f64, k_sh: f64, k_rt: f64, sample_kappa: bool) -> f64 {
    let mut lp = 0.0f64;
    for &k in free_indices {
        lp += mutsel_log_normal_zero_mean(fitness[k], sd);
    }
    if sample_kappa {
        lp += crate::kernels::block_gibbs::log_gamma_density(kappa, k_sh, k_rt);
    }
    lp
}

/// JSON wire form of the MutSel config at the wasm boundary.  Empty string ⇒ `None`.
#[derive(serde::Serialize, serde::Deserialize, Clone)]
pub struct MutSelModelWire {
    pub fitness: Vec<f64>,
    pub free_indices: Vec<usize>,
    pub kappa: f64,
    pub nuc_freqs: Vec<f64>,
    pub codon_mode: bool,
    pub sample_kappa: bool,
    pub normalize: bool,
    pub sigma_fitness: f64,
    pub sigma_kappa: f64,
    pub w_fitness: f64,
    pub w_kappa: f64,
    pub fitness_prior_sd: f64,
    pub kappa_shape: f64,
    pub kappa_rate: f64,
}
impl MutSelModelWire {
    pub fn to_mutsel_model(self) -> MutSelModel {
        MutSelModel {
            sampled: MutSelSampled { fitness: self.fitness, kappa: self.kappa },
            adapt: MutSelAdapt { sigma_fitness: self.sigma_fitness, sigma_kappa: self.sigma_kappa },
            prior: MutSelPrior { fitness_prior_sd: self.fitness_prior_sd, kappa_shape: self.kappa_shape, kappa_rate: self.kappa_rate },
            cfg: MutSelCfg { free_indices: self.free_indices, nuc_freqs: self.nuc_freqs, codon_mode: self.codon_mode, sample_kappa: self.sample_kappa, normalize: self.normalize, w_fitness: self.w_fitness, w_kappa: self.w_kappa },
        }
    }
}

/// Parse the wasm MutSel JSON (`""` ⇒ `None`; malformed ⇒ also `None`).
pub fn parse_mutsel_model_json(s: &str) -> Option<MutSelModel> {
    if s.is_empty() {
        return None;
    }
    serde_json::from_str::<MutSelModelWire>(s).ok().map(|w| w.to_mutsel_model())
}

/// codon-site-ω (FUBAR) resident state (`--sample-site-omega`).  The FIRST per-COLUMN-latent substitution
/// override: owns a coord-key→ω-grid-cell map (`z_map`, resampled by reassignGibbs) + the grid mixture
/// weights (`weights`, resampled by weightGibbs); the substitution factor is `Σ_col ColumnLogProb(col |
/// Q^(z_col))` over the FIXED GY94 ω-grid (`grid_omegas` × κ × `codon_freqs`).  FIXED-alignment (the z is
/// column-keyed) — mutually exclusive with align/topology (guarded in `new`).  NOT `Copy` (Vec/map fields).
#[derive(Clone)]
pub struct SiteOmegaResident {
    /// This term's sampler state — the chain's POSITION.
    pub sampled: SiteOmegaSampled,
    /// This term's prior hyperparameters — fixed for a run.
    pub prior: SiteOmegaPrior,
    /// This term's fixed configuration, including move WEIGHTS (a weight is in no density).
    pub cfg: SiteOmegaCfg,
}

/// `SiteOmegaResident`'s sampler state — the chain's POSITION.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct SiteOmegaSampled {
    #[serde(with = "crate::engine::checkpoint::canonical_map")]
    pub z_map: FxHashMap<String, usize>,
    pub weights: Vec<f64>,
}

/// `SiteOmegaResident`'s prior hyperparameters — fixed for a run.
#[derive(Clone)]
pub struct SiteOmegaPrior {
    pub delta: f64,
}

/// `SiteOmegaResident`'s fixed configuration, including move WEIGHTS (a weight is in no density).
#[derive(Clone)]
pub struct SiteOmegaCfg {
    pub grid_omegas: Vec<f64>,
    pub kappa: f64,
    pub codon_freqs: Vec<f64>,
    pub normalize: bool,
    pub leaf_names: Option<FxHashMap<Node, String>>,
    pub w_reassign: f64,
    pub w_weight: f64,
    pub subsample: f64,
}

impl SiteOmegaResident {
    /// The per-column ω-mixture log-sub reading the resident z-map (the SubFactor::SiteOmega dispatch).
    /// Threads the RESIDENT obs-table into the per-cell Felsenstein leaf CLVs (IUPAC/ambiguity expansion),
    /// exactly as the GY94/RASER/MutSel arms do — for a plain 61-codon input this is the default per-state
    /// broadcast (byte-identical to `ObsTable::default()`), but codon IUPAC ambiguity must use the CSR.
    pub(crate) fn log_sub(&self, h: &History, obs_table: &ObsTable) -> f64 {
        site_omega_log_sub_h(h, &self.cfg.grid_omegas, self.cfg.kappa, &self.cfg.codon_freqs, self.cfg.normalize, self.cfg.leaf_names.as_ref(), Some(&self.sampled.z_map), None, obs_table)
    }
    pub(crate) fn g(&self) -> usize {
        self.cfg.grid_omegas.len()
    }
}

/// JSON wire form of the codon-site-ω config at the wasm boundary.  Empty string ⇒ `None`.
#[derive(serde::Serialize, serde::Deserialize, Clone)]
pub struct SiteOmegaWire {
    pub grid_omegas: Vec<f64>,
    pub kappa: f64,
    pub codon_freqs: Vec<f64>,
    pub normalize: bool,
    #[serde(default)]
    pub z_map: Vec<(String, usize)>,       // seed (usually empty ⇒ all cell 0)
    pub weights: Vec<f64>,                 // length G (usually uniform 1/G)
    pub delta: f64,
    #[serde(default)]
    pub leaf_names: Vec<(Node, String)>,   // node→name (empty ⇒ id-order canonicalization)
    pub w_reassign: f64,
    pub w_weight: f64,
    pub subsample: f64,
}
impl SiteOmegaWire {
    pub fn to_resident(self) -> SiteOmegaResident {
        SiteOmegaResident {
            sampled: SiteOmegaSampled { z_map: self.z_map.into_iter().collect(), weights: self.weights },
            prior: SiteOmegaPrior { delta: self.delta },
            cfg: SiteOmegaCfg { grid_omegas: self.grid_omegas, kappa: self.kappa, codon_freqs: self.codon_freqs, normalize: self.normalize, leaf_names: if self.leaf_names.is_empty() { None } else { Some(self.leaf_names.into_iter().collect()) }, w_reassign: self.w_reassign, w_weight: self.w_weight, subsample: self.subsample },
        }
    }
}

/// Parse the wasm codon-site-ω JSON (`""` ⇒ `None`; malformed ⇒ also `None`).
pub fn parse_site_omega_json(s: &str) -> Option<SiteOmegaResident> {
    if s.is_empty() {
        return None;
    }
    serde_json::from_str::<SiteOmegaWire>(s).ok().map(|w| w.to_resident())
}

/// RASER per-site ν (FUBAR-on-ν) resident state (`--sample-raser-persite`).  The per-COLUMN-latent covarion
/// override: owns a coord-key→ν-grid-cell map (`z_map`, resampled by reassignGibbs) + the grid mixture
/// weights (`weights`, resampled by weightGibbs); the substitution factor is `Σ_col ColumnLogProb(col |
/// Q^(z_col))` over a FIXED ν-grid of m·A COMPOUND (rate-class × residue) generators
/// ([`crate::models::raser::build_raser_compound_q`]; cell 0 = ν=0 = static-rate).  The structural TWIN of
/// [`SiteOmegaResident`] — the ONLY difference is the per-cell generator (compound vs GY94) + the m·A
/// leaf-broadcast obs-table.  ν AND α are FIXED (NOT sampled) ⇒ the grid is static ⇒ only the two Gibbs
/// ops (reassign + weight), NO slides (contrast the global `RaserModel`).  FIXED-alignment (z is
/// column-keyed) — mutually exclusive with align/topology (guarded in `new`); the m rate classes live
/// INSIDE the compound ⇒ a folded +Γ sub-mixture would double-count (asserted trivial in `new`, like RASER).
/// NOT `Copy` (Vec/map fields).
#[derive(Clone)]
pub struct SiteNuResident {
    /// This term's sampler state — the chain's POSITION.
    pub sampled: SiteNuSampled,
    /// This term's prior hyperparameters — fixed for a run.
    pub prior: SiteNuPrior,
    /// This term's fixed configuration, including move WEIGHTS (a weight is in no density).
    pub cfg: SiteNuCfg,
}

/// `SiteNuResident`'s sampler state — the chain's POSITION.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct SiteNuSampled {
    #[serde(with = "crate::engine::checkpoint::canonical_map")]
    pub z_map: FxHashMap<String, usize>,
    pub weights: Vec<f64>,
}

/// `SiteNuResident`'s prior hyperparameters — fixed for a run.
#[derive(Clone)]
pub struct SiteNuPrior {
    pub delta: f64,
}

/// `SiteNuResident`'s fixed configuration, including move WEIGHTS (a weight is in no density).
#[derive(Clone)]
pub struct SiteNuCfg {
    pub grid_q: Vec<(Vec<f64>, Vec<f64>)>,
    pub a: usize,
    pub m: usize,
    pub leaf_names: Option<FxHashMap<Node, String>>,
    pub w_reassign: f64,
    pub w_weight: f64,
    pub subsample: f64,
}

impl SiteNuResident {
    /// The per-column ν-mixture log-sub reading the resident z-map (the SubFactor::SiteNu dispatch).  The
    /// `obs_table` MUST be the m·A leaf-broadcast CSR (set in `EngineState::new`) so each leaf residue x
    /// lights up `{k·A+x}` for all m rate classes — the compound peel (== the global RASER peel path).
    pub(crate) fn log_sub(&self, h: &History, obs_table: &ObsTable) -> f64 {
        site_nu_log_sub_h(h, &self.cfg.grid_q, self.cfg.leaf_names.as_ref(), Some(&self.sampled.z_map), None, obs_table)
    }
    #[allow(dead_code)]
    pub(crate) fn g(&self) -> usize {
        self.cfg.grid_q.len()
    }
}

/// JSON wire form of the RASER per-site config at the wasm boundary.  Empty string ⇒ `None`.  Carries the
/// BASE (single-class) `base_q`/`base_pi` + `m`/`alpha`/`nu_grid`; `to_resident` builds the G compound
/// generators ONCE via `build_raser_compound_q(base_q, base_pi, yang_gamma_rates(m,alpha), ν, [1/m;m])` —
/// the EXACT pattern `RaserModel::compound` uses (uniform switch weights 1/m; α fixed, used only here).
#[derive(serde::Serialize, serde::Deserialize, Clone)]
pub struct SiteNuWire {
    pub base_q: Vec<f64>,
    pub base_pi: Vec<f64>,
    pub m: usize,
    pub alpha: f64,
    pub nu_grid: Vec<f64>,
    #[serde(default)]
    pub z_map: Vec<(String, usize)>,       // seed (usually empty ⇒ all cell 0)
    pub weights: Vec<f64>,                 // length G (usually uniform 1/G)
    pub delta: f64,
    #[serde(default)]
    pub leaf_names: Vec<(Node, String)>,   // node→name (empty ⇒ id-order canonicalization)
    pub w_reassign: f64,
    pub w_weight: f64,
    pub subsample: f64,
}
impl SiteNuWire {
    pub fn to_resident(self) -> SiteNuResident {
        let a = self.base_pi.len();
        let rates = crate::numerics::gamma::yang_gamma_rates(self.m, self.alpha);
        let sw = vec![1.0 / self.m as f64; self.m];
        let grid_q: Vec<(Vec<f64>, Vec<f64>)> = self
            .nu_grid
            .iter()
            .map(|&nu| crate::models::raser::build_raser_compound_q(&self.base_q, &self.base_pi, &rates, nu, &sw))
            .collect();
        SiteNuResident {
            sampled: SiteNuSampled { z_map: self.z_map.into_iter().collect(), weights: self.weights },
            prior: SiteNuPrior { delta: self.delta },
            cfg: SiteNuCfg { grid_q: grid_q, a: a, m: self.m, leaf_names: if self.leaf_names.is_empty() { None } else { Some(self.leaf_names.into_iter().collect()) }, w_reassign: self.w_reassign, w_weight: self.w_weight, subsample: self.subsample },
        }
    }
}

/// Parse the wasm RASER-per-site JSON (`""` ⇒ `None`; malformed ⇒ also `None`).
pub fn parse_site_nu_json(s: &str) -> Option<SiteNuResident> {
    if s.is_empty() {
        return None;
    }
    serde_json::from_str::<SiteNuWire>(s).ok().map(|w| w.to_resident())
}

/// MixFrag param-SAMPLING config (`--sample-mixfrag`, port of `mixfragSamplingTarget`'s opts).  Present ⇒
/// the resident MixFrag mixture is MUTABLE sampled state: two MH logit-slides (`mixfragExtSlide` op 114 /
/// `mixfragWeightSlide` op 115) + the prior (r_f~U(0,1) support + w~Dir(α0)).  Absent ⇒ the FIXED override
/// (`--mixfrag`, byte-identical to the pre-sampling engine).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MixFragSampleCfg {
    pub ext_weight: f64,     // mixfragExtSlide selection weight (default 1)
    pub weight_weight: f64,  // mixfragWeightSlide selection weight (default 1; op absent if F<2)
    pub ext_sigma: f64,      // mixfragExtSlide initial σ (default 0.3; adapted at iter 99, clamp[1e-3,5])
    pub weight_sigma: f64,   // mixfragWeightSlide initial σ (default 0.3)
    pub weight_conc: f64,    // symmetric Dirichlet concentration α0 of the weight prior (default 1)
}

/// Wire form of the `mixfrag_json` wasm arg.  The FIXED-override `--mixfrag` sends `{exts,weights}` (no
/// `sample` ⇒ `None` ⇒ byte-identical); `--sample-mixfrag` sends `{exts,weights,sample:{…}}`.  Extending
/// the EXISTING arg's schema (vs a new positional arg) avoids the wasm call-site surgery.
#[derive(serde::Serialize, serde::Deserialize, Clone)]
pub struct MixFragWire {
    pub exts: Vec<f64>,
    pub weights: Vec<f64>,
    #[serde(default)]
    pub sample: Option<MixFragSampleCfg>,
}

/// Parse the wasm `mixfrag_json` into the resident mixture + optional sampling cfg (`""`/malformed ⇒ None).
pub fn parse_mixfrag_json(s: &str) -> Option<(crate::models::mixfrag::MixFragMixture, Option<MixFragSampleCfg>)> {
    if s.is_empty() {
        return None;
    }
    serde_json::from_str::<MixFragWire>(s).ok().map(|w| {
        (crate::models::mixfrag::MixFragMixture { exts: w.exts, weights: w.weights }, w.sample)
    })
}

/// MixFrag mixture param prior — port of `mixfragSamplingTarget.logProb`: `r_f~U(0,1)` support guard (density
/// 0 within (0,1), −∞ outside) + `w~Dir(α0)` (`log_dirichlet_density(weights, [α0;F])`).  Folded into the
/// resident prior (the #74 full-sumPrior rule) so it cancels across non-mixfrag moves + deltas across the slides.
/// ★ `pub` (not `pub(crate)`) because the `[[bin]]` coupled `--families` driver scores the SHARED
/// mixfrag prior itself — the sibling `mixfrag_indel_score_from_data` is `pub` for the same reason.
/// ⛔ Re-implementing it there would be a DUPLICATED DERIVATION of a prior, the class this estate
/// keeps recording (the `tkfdp_log_prior` CRP copy, measured).
pub fn mixfrag_log_prior(mix: &crate::models::mixfrag::MixFragMixture, conc: f64) -> f64 {
    for &r in &mix.exts {
        if !(r > 0.0 && r < 1.0) {
            return f64::NEG_INFINITY;
        }
    }
    for &w in &mix.weights {
        if !(w > 0.0) {
            return f64::NEG_INFINITY;
        }
    }
    let alpha = vec![conc; mix.weights.len()];
    crate::kernels::block_gibbs::log_dirichlet_density(&mix.weights, &alpha)
}

/// branch-ω (PAML two-ratio branch model) resident state (`--branch-omega`).  The per-BRANCH
/// generator-dispatch override (distinct from codon-site-ω's per-COLUMN latent): each branch is assigned
/// to an ω-class — `fg_set` members ⇒ class 1 (foreground), all others ⇒ class 0 (background) — and that
/// class's GY94 `Q(ω_c,κ,π)` supplies the branch's `exp(Q·t)` in the ORDINARY Felsenstein peel
/// (`branch_masked_felsenstein_params`).  FIXED-topology (the `fg_set` is a run constant, resolved TS-side
/// against the SAME canonical root); the per-class ω's slide (C `ClassOmegaSlide` ops).  NOT `Copy`.
#[derive(Clone)]
pub struct BranchOmegaResident {
    /// ★ THE SAMPLER STATE, and nothing else (see `GtrModel`'s note).
    pub sampled: BranchOmegaSampled,
    pub adapt: BranchOmegaAdapt,
    pub prior: BranchOmegaPrior,
    pub cfg: BranchOmegaCfg,
}

/// Branch-ω sampler state: the C per-class ω's.  ⚠ κ is NOT here — this term registers only
/// `omegaSlide0`/`omegaSlide1`, so κ is a fixed input (`cfg.kappa`).
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct BranchOmegaSampled {
    pub grid_omegas: Vec<f64>, // the C per-class ω's (=branchSub.classParams; MUTATED by the slides)
}

/// Branch-ω adaptation state.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct BranchOmegaAdapt {
    pub sigma: Vec<f64>, // per-class RW σ (adapted in burn-in; classOf is {0,1} but all C slide)
}

/// Branch-ω prior hyperparameters.
#[derive(Clone)]
pub struct BranchOmegaPrior {
    pub omega_shape: f64, // per-class ω ~ Gamma(shape, rate) prior
    pub omega_rate: f64,
}

/// Branch-ω fixed configuration, including the foreground branch set.
#[derive(Clone)]
pub struct BranchOmegaCfg {
    pub kappa: f64,
    pub codon_freqs: Vec<f64>,        // length 61 (need not be normalised)
    pub normalize: bool,
    pub fg_set: FxHashSet<BranchKey>, // foreground branches (class 1); every other branch is class 0
    pub w_omega: f64,                 // per-class slide selection weight (same for every class, like TS)
}

/// Branch-ω: the per-class ω grid.  ⚠ ALL declared classes are traced, not only the two the
/// current `classOf` assigns, because every one gets a slide and enters the prior.
impl crate::engine::slots::SampledSlots for BranchOmegaResident {
    fn slot_names(&self) -> Vec<String> {
        vec!["branchSub.classParams".to_string()]
    }
    fn sampled_slots(&self) -> crate::engine::slots::SlotList {
        use crate::engine::slots::SlotValue;
        vec![("branchSub.classParams".to_string(), SlotValue::RealArray(self.sampled.grid_omegas.clone()))]
    }

    fn restore_slots(&mut self, slots: &crate::engine::slots::SlotList) -> Result<(), String> {
        use crate::engine::slots::reals;
        self.sampled.grid_omegas = reals(slots, "branchSub.classParams")?.to_vec();
        Ok(())
    }
    fn trace_entries(&self) -> Vec<(String, f64)> {
        self.sampled.grid_omegas.iter().enumerate().map(|(c, w)| (format!("branchOmega.w{c}"), *w)).collect()
    }
}

impl BranchOmegaResident {
    /// classOf(b) = fg ? 1 : 0 — ALWAYS {0,1} (matches TS `fgSet.has(b) ? 1 : 0`), even when C>2 (classes
    /// ≥2 exist in `grid_omegas` + get slide ops + enter the prior, but are never assigned to a branch).
    pub(crate) fn class_of(&self, bk: BranchKey) -> usize {
        if self.cfg.fg_set.contains(&bk) { 1 } else { 0 }
    }
    /// The per-branch masked ω-model log-sub (the SubFactor::BranchOmega dispatch), threading the resident
    /// obs-table (IUPAC/ambiguity CSR) into the per-class Felsenstein leaf CLVs.
    pub(crate) fn log_sub(&self, h: &History, obs_table: &ObsTable) -> f64 {
        branch_omega_log_sub_h(h, &self.sampled.grid_omegas, self.cfg.kappa, &self.cfg.codon_freqs, self.cfg.normalize, &self.cfg.fg_set, obs_table)
    }
    pub(crate) fn c(&self) -> usize {
        self.sampled.grid_omegas.len()
    }
}

/// JSON wire form of the branch-ω config at the wasm boundary.  Empty string ⇒ `None`.  `fg_set` is a list
/// of `[lo, hi]` canonical node pairs (the foreground BranchKeys, resolved TS-side against the canonical
/// root — a fixed-topology run constant; topology-move re-keying is the named later increment).
#[derive(serde::Serialize, serde::Deserialize, Clone)]
pub struct BranchOmegaWire {
    pub grid_omegas: Vec<f64>,
    pub kappa: f64,
    pub codon_freqs: Vec<f64>,
    pub normalize: bool,
    #[serde(default)]
    pub fg_set: Vec<(Node, Node)>,
    pub omega_shape: f64,
    pub omega_rate: f64,
    pub sigma: Vec<f64>,
    pub w_omega: f64,
}
impl BranchOmegaWire {
    pub fn to_resident(self) -> BranchOmegaResident {
        BranchOmegaResident {
            sampled: BranchOmegaSampled { grid_omegas: self.grid_omegas },
            adapt: BranchOmegaAdapt { sigma: self.sigma },
            prior: BranchOmegaPrior { omega_shape: self.omega_shape, omega_rate: self.omega_rate },
            cfg: BranchOmegaCfg { kappa: self.kappa, codon_freqs: self.codon_freqs, normalize: self.normalize, fg_set: self.fg_set.into_iter().map(|(lo, hi)| make_branch_key(lo, hi)).collect(), w_omega: self.w_omega },
        }
    }
}

/// Parse the wasm branch-ω JSON (`""` ⇒ `None`; malformed ⇒ also `None`).
pub fn parse_branch_omega_json(s: &str) -> Option<BranchOmegaResident> {
    if s.is_empty() {
        return None;
    }
    serde_json::from_str::<BranchOmegaWire>(s).ok().map(|w| w.to_resident())
}

/// Native-CLI foreground-clade branch-set resolver — the Rust port of TS `foregroundBranchSet`
/// (`ts/substmodels/branch-omega.ts:59-74`), for the `--branch-omega` native path (the wasm path has TS
/// resolve it and pass `fg_set` pairs; the native binary has no TS).  Given the foreground LEAF node ids,
/// resolve against the SAME canonical root the `branch_omega_log_sub_h` peel uses
/// (`canonical_root` = max node id), via `directed_topology`:
///   fg = mrca(leaf_ids)  — climb from leaf_ids[0] until Descendants(node) ⊇ leaf_ids (tree.ts mrca)
///   stem edge (parent→fg); `clade_mode` ALSO adds the induced subtree branches of Descendants(fg)∪{fg}.
/// Stem mode with fg == root (whole-tree clade, no parent) ⇒ `Err` (TS throws).  Returns canonical
/// `(lo,hi)` node pairs — set-deduplicated like the TS `Set<BranchKey>` (to_resident re-keys via
/// `make_branch_key`).  Root-dependence is load-bearing: a different root re-orients mrca/stem/clade.
pub fn branch_omega_foreground_set(d: &HistoryData, leaf_ids: &[Node], clade_mode: bool) -> Result<Vec<(Node, Node)>, String> {
    use crate::tree::{canonical_root, directed_topology, make_branch_key, parse_branch, Tree};
    use rustc_hash::FxHashSet;
    if leaf_ids.is_empty() {
        return Err("branch-omega: empty foreground taxon set".into());
    }
    let mut tree = Tree::default();
    for e in &d.edges {
        tree.insert(make_branch_key(e[0], e[1]));
    }
    if tree.is_empty() {
        return Err("branch-omega: empty tree".into());
    }
    let root = canonical_root(&tree);
    let dir = directed_topology(&tree, root);
    // Descendants(start): DFS over dir.children, INCLUDING `start` itself (tree.ts:318-330).
    let descendants = |start: Node| -> FxHashSet<Node> {
        let mut out = FxHashSet::default();
        let mut stack = vec![start];
        while let Some(n) = stack.pop() {
            if !out.insert(n) {
                continue;
            }
            if let Some(ch) = dir.children.get(&n) {
                for &c in ch {
                    stack.push(c);
                }
            }
        }
        out
    };
    // mrca: climb from leaf_ids[0] until Descendants(node) ⊇ leaf_set; None parent ⇒ reached root.
    let leaf_set: FxHashSet<Node> = leaf_ids.iter().copied().collect();
    let mut node = leaf_ids[0];
    let fg = loop {
        let desc = descendants(node);
        if leaf_set.iter().all(|s| desc.contains(s)) {
            break node;
        }
        match dir.parent.get(&node) {
            Some(&p) => node = p,
            None => break node,
        }
    };
    let mut fg_keys: FxHashSet<BranchKey> = FxHashSet::default();
    match dir.parent.get(&fg) {
        None => {
            if !clade_mode {
                return Err("branch-omega: the foreground clade spans the whole tree (its MRCA is the root) — no stem edge in stem mode".into());
            }
        }
        Some(&p) => {
            fg_keys.insert(make_branch_key(p, fg));
        }
    }
    if clade_mode {
        let mut clade_nodes = descendants(fg);
        clade_nodes.insert(fg);
        for &b in &tree {
            let (i, j) = parse_branch(b);
            if clade_nodes.contains(&i) && clade_nodes.contains(&j) {
                fg_keys.insert(b);
            }
        }
    }
    Ok(fg_keys.iter().map(|&b| parse_branch(b)).collect())
}

/// branch-site-ω (Yang-Nielsen model A) resident (`--branch-site-omega`).  The FIRST two-plugin composition:
/// a per-COLUMN 4-class mixture (codon-site-ω pattern) whose per-class factor is a per-BRANCH masked
/// Felsenstein peel (branch-ω pattern) over THREE GY94 generators `Q(ω0)/Q(1)/Q(ω2)`.  The 4 site-classes
/// (0/1/2a/2b) assign each branch a generator jointly by class AND foreground status (`SITE_CLASS_GRIDQ`).
/// z-map is coord-key→class(0..3); weights length 4; ω0/ω2 sampled (ω1≡1 fixed).  FIXED alignment + topology.
#[derive(Clone)]
pub struct BranchSiteOmegaResident {
    /// This term's sampler state — the chain's POSITION.
    pub sampled: BranchSiteOmegaSampled,
    /// This term's adaptation state — kernel tuning, outside π, correct by *diminishing adaptation* (`doc/tex/main.tex:3923` et seq).  ⛔ NOT an auxiliary variable: an auxiliary is drawn per-proposal and marginalized out, these persist across iterations and enter no Hastings ratio.
    pub adapt: BranchSiteOmegaAdapt,
    /// This term's prior hyperparameters — fixed for a run.
    pub prior: BranchSiteOmegaPrior,
    /// This term's fixed configuration, including move WEIGHTS (a weight is in no density).
    pub cfg: BranchSiteOmegaCfg,
}

/// `BranchSiteOmegaResident`'s sampler state — the chain's POSITION.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct BranchSiteOmegaSampled {
    pub omega0: f64,
    pub omega2: f64,
    #[serde(with = "crate::engine::checkpoint::canonical_map")]
    pub z_map: FxHashMap<String, usize>,
    pub weights: Vec<f64>,
}

/// `BranchSiteOmegaResident`'s adaptation state — kernel tuning, outside π, correct by *diminishing adaptation* (`doc/tex/main.tex:3923` et seq).  ⛔ NOT an auxiliary variable: an auxiliary is drawn per-proposal and marginalized out, these persist across iterations and enter no Hastings ratio.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct BranchSiteOmegaAdapt {
    pub sigma0: f64,
    pub sigma2: f64,
}

/// `BranchSiteOmegaResident`'s prior hyperparameters — fixed for a run.
#[derive(Clone)]
pub struct BranchSiteOmegaPrior {
    pub delta: f64,
    pub omega0_shape: f64,
    pub omega0_rate: f64,
    pub omega2_shape: f64,
    pub omega2_rate: f64,
}

/// `BranchSiteOmegaResident`'s fixed configuration, including move WEIGHTS (a weight is in no density).
#[derive(Clone)]
pub struct BranchSiteOmegaCfg {
    pub kappa: f64,
    pub codon_freqs: Vec<f64>,
    pub normalize: bool,
    pub fg_set: FxHashSet<BranchKey>,
    pub leaf_names: Option<FxHashMap<Node, String>>,
    pub w_reassign: f64,
    pub w_weight: f64,
    pub w_omega0: f64,
    pub w_omega2: f64,
    pub subsample: f64,
    pub moving: bool,
}

/// The per-branch gridQ index (into `[Q(ω0)=0, Q(1)=1, Q(ω2)=2]`) for site-class `k` (0/1/2a/2b) on a branch
/// with foreground status `fg` — the Zhang-Nielsen-Yang 2005 Table 1, one explicit table (the error-prone
/// cell is class-2b BACKGROUND = Q(1)=1, NOT Q(ω0)).  Port of `SITE_CLASS_OF`.
pub(crate) fn site_class_gridq(site_class: usize, fg: bool) -> usize {
    match site_class {
        0 => 0,                              // ω0 everywhere
        1 => 1,                              // ω1≡1 everywhere
        2 => if fg { 2 } else { 0 },         // 2a: fg Q(ω2), bg Q(ω0)
        _ => if fg { 2 } else { 1 },         // 2b: fg Q(ω2), bg Q(1)   (bg is Q(1), NOT Q(ω0))
    }
}

impl BranchSiteOmegaResident {
    pub(crate) fn log_sub(&self, h: &History, obs_table: &ObsTable) -> f64 {
        branch_site_omega_log_sub_h(h, self.cfg.kappa, &self.cfg.codon_freqs, self.cfg.normalize, &self.cfg.fg_set, self.sampled.omega0, self.sampled.omega2, self.cfg.leaf_names.as_ref(), Some(&self.sampled.z_map), None, obs_table)
    }
}

/// JSON wire form of the branch-site-ω config.  Empty ⇒ `None`.  `fg_set` = `[lo,hi]` pairs (fixed-topology
/// run constant, resolved TS-side against the canonical root).
#[derive(serde::Serialize, serde::Deserialize, Clone)]
pub struct BranchSiteOmegaWire {
    pub kappa: f64,
    pub codon_freqs: Vec<f64>,
    pub normalize: bool,
    #[serde(default)]
    pub fg_set: Vec<(Node, Node)>,
    pub omega0: f64,
    pub omega2: f64,
    #[serde(default)]
    pub z_map: Vec<(String, usize)>,
    pub weights: Vec<f64>,
    pub delta: f64,
    pub omega0_shape: f64,
    pub omega0_rate: f64,
    pub omega2_shape: f64,
    pub omega2_rate: f64,
    #[serde(default)]
    pub leaf_names: Vec<(Node, String)>,
    pub sigma0: f64,
    pub sigma2: f64,
    pub w_reassign: f64,
    pub w_weight: f64,
    pub w_omega0: f64,
    pub w_omega2: f64,
    pub subsample: f64,
    #[serde(default)]
    pub moving: bool,
}
impl BranchSiteOmegaWire {
    pub fn to_resident(self) -> BranchSiteOmegaResident {
        BranchSiteOmegaResident {
            sampled: BranchSiteOmegaSampled { omega0: self.omega0, omega2: self.omega2, z_map: self.z_map.into_iter().collect(), weights: self.weights },
            adapt: BranchSiteOmegaAdapt { sigma0: self.sigma0, sigma2: self.sigma2 },
            prior: BranchSiteOmegaPrior { delta: self.delta, omega0_shape: self.omega0_shape, omega0_rate: self.omega0_rate, omega2_shape: self.omega2_shape, omega2_rate: self.omega2_rate },
            cfg: BranchSiteOmegaCfg { kappa: self.kappa, codon_freqs: self.codon_freqs, normalize: self.normalize, fg_set: self.fg_set.into_iter().map(|(lo, hi)| make_branch_key(lo, hi)).collect(), leaf_names: if self.leaf_names.is_empty() { None } else { Some(self.leaf_names.into_iter().collect()) }, w_reassign: self.w_reassign, w_weight: self.w_weight, w_omega0: self.w_omega0, w_omega2: self.w_omega2, subsample: self.subsample, moving: self.moving },
        }
    }
}

/// Parse the wasm branch-site-ω JSON (`""` ⇒ `None`; malformed ⇒ also `None`).
pub fn parse_branch_site_omega_json(s: &str) -> Option<BranchSiteOmegaResident> {
    if s.is_empty() {
        return None;
    }
    serde_json::from_str::<BranchSiteOmegaWire>(s).ok().map(|w| w.to_resident())
}

/// MutSel-sites (fixed-K MutSel-CAT) resident state (`--sample-mutsel-sites`).  The mutation-selection
/// analogue of codon-site-ω: a per-COLUMN K-class mixture, but the mixing axis is a full amino-acid
/// SAMPLED fitness PROFILE (not a fixed ω-grid cell), so each class carries its OWN 20-AA scaled-fitness
/// vector and the K MutSel generators `Q(F^{(k)})` are rebuilt whenever a profile changes.  The substitution
/// factor is `Σ_col ColumnLogProb(col | Q(F^{(z_col)}))` over the resident z-map (the TS `mutSelSitesPrior`
/// subOverride).  Three moves: reassignGibbs (per-column class), weightGibbs (conjugate Dirichlet), and the
/// per-class ADDITIVE fitness slide.  FIXED-alignment (z column-keyed) ⇒ align/topology guarded off in `new`.
/// Mutually exclusive with the other substitution owners.  NOT `Copy` (Vec/map fields).
#[derive(Clone)]
pub struct MutSelSitesResident {
    /// This term's sampler state — the chain's POSITION.
    pub sampled: MutSelSitesSampled,
    /// This term's adaptation state — kernel tuning, outside π, correct by *diminishing adaptation* (`doc/tex/main.tex:3923` et seq).  ⛔ NOT an auxiliary variable: an auxiliary is drawn per-proposal and marginalized out, these persist across iterations and enter no Hastings ratio.
    pub adapt: MutSelSitesAdapt,
    /// This term's prior hyperparameters — fixed for a run.
    pub prior: MutSelSitesPrior,
    /// This term's fixed configuration, including move WEIGHTS (a weight is in no density).
    pub cfg: MutSelSitesCfg,
}

/// `MutSelSitesResident`'s sampler state — the chain's POSITION.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct MutSelSitesSampled {
    pub profiles: Vec<Vec<f64>>,
    #[serde(with = "crate::engine::checkpoint::canonical_map")]
    pub z_map: FxHashMap<String, usize>,
    pub weights: Vec<f64>,
}

/// `MutSelSitesResident`'s adaptation state — kernel tuning, outside π, correct by *diminishing adaptation* (`doc/tex/main.tex:3923` et seq).  ⛔ NOT an auxiliary variable: an auxiliary is drawn per-proposal and marginalized out, these persist across iterations and enter no Hastings ratio.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct MutSelSitesAdapt {
    pub sigma_fitness: f64,
}

/// `MutSelSitesResident`'s prior hyperparameters — fixed for a run.
#[derive(Clone)]
pub struct MutSelSitesPrior {
    pub delta: f64,
    pub fitness_prior_sd: f64,
}

/// `MutSelSitesResident`'s fixed configuration, including move WEIGHTS (a weight is in no density).
#[derive(Clone)]
pub struct MutSelSitesCfg {
    pub free_indices: Vec<usize>,
    pub kappa: f64,
    pub nuc_freqs: Vec<f64>,
    pub normalize: bool,
    pub leaf_names: Option<FxHashMap<Node, String>>,
    pub w_reassign: f64,
    pub w_weight: f64,
    pub w_fitness: f64,
}

impl MutSelSitesResident {
    /// The per-column MutSel-profile mixture log-sub reading the resident z-map (the SubFactor::MutSelSites
    /// dispatch).  Threads the RESIDENT obs-table into the per-class Felsenstein leaf CLVs (codon IUPAC).
    pub(crate) fn log_sub(&self, h: &History, obs_table: &ObsTable) -> f64 {
        mutsel_sites_log_sub_h(h, &self.sampled.profiles, self.cfg.kappa, &self.cfg.nuc_freqs, self.cfg.normalize, self.cfg.leaf_names.as_ref(), Some(&self.sampled.z_map), None, obs_table)
    }
    pub(crate) fn k(&self) -> usize {
        self.sampled.profiles.len()
    }
}

/// JSON wire form of the MutSel-sites config at the wasm boundary.  Empty string ⇒ `None`.  `profiles` is a
/// nested `K × 20` array (`profile k = profiles[k]`); the reference AA is held at 0 by the TS caller.
#[derive(serde::Serialize, serde::Deserialize, Clone)]
pub struct MutSelSitesWire {
    pub profiles: Vec<Vec<f64>>,
    pub free_indices: Vec<usize>,
    pub kappa: f64,
    pub nuc_freqs: Vec<f64>,
    pub normalize: bool,
    #[serde(default)]
    pub z_map: Vec<(String, usize)>,
    pub weights: Vec<f64>,
    pub delta: f64,
    pub fitness_prior_sd: f64,
    #[serde(default)]
    pub leaf_names: Vec<(Node, String)>,
    pub sigma_fitness: f64,
    pub w_reassign: f64,
    pub w_weight: f64,
    pub w_fitness: f64,
}
impl MutSelSitesWire {
    pub fn to_resident(self) -> MutSelSitesResident {
        MutSelSitesResident {
            sampled: MutSelSitesSampled { profiles: self.profiles, z_map: self.z_map.into_iter().collect(), weights: self.weights },
            adapt: MutSelSitesAdapt { sigma_fitness: self.sigma_fitness },
            prior: MutSelSitesPrior { delta: self.delta, fitness_prior_sd: self.fitness_prior_sd },
            cfg: MutSelSitesCfg { free_indices: self.free_indices, kappa: self.kappa, nuc_freqs: self.nuc_freqs, normalize: self.normalize, leaf_names: if self.leaf_names.is_empty() { None } else { Some(self.leaf_names.into_iter().collect()) }, w_reassign: self.w_reassign, w_weight: self.w_weight, w_fitness: self.w_fitness },
        }
    }
}

/// Parse the wasm MutSel-sites JSON (`""` ⇒ `None`; malformed ⇒ also `None`).
pub fn parse_mutsel_sites_json(s: &str) -> Option<MutSelSitesResident> {
    if s.is_empty() {
        return None;
    }
    serde_json::from_str::<MutSelSitesWire>(s).ok().map(|w| w.to_resident())
}

/// CAT (PhyloBayes-style Dirichlet-process site-profile mixture) resident state (`--sample-cat`).  A
/// per-COLUMN class assignment under a GROWABLE-K Dirichlet process (unlike the FIXED-K codon-site-ω /
/// MutSel-sites): a class is a single-column substitution PROFILE (an A-vector equilibrium π^(c)), its
/// generator the F81/Poisson `Q_ij=π_j` (CAT-Poisson) or the shared-exchangeability `Q_ij=ρ_ij·π_j`
/// (CAT-GTR).  The substitution factor is `Σ_col ColumnLogProb(col | Q^(class(col)))`; the prior is the
/// Ewens CRP over class occupancies + a symmetric Dirichlet(a_π) on each occupied profile + a Gamma(α)
/// on the concentration [+ a Dirichlet(a_ρ) on the shared ρ under CAT-GTR].  Moves (added per slice):
/// reassignGibbs (Neal Alg-8 growable), alphaZSlice (slice sampler), profileSlide + rhoSlide
/// (Dirichlet-RW).  FIXED-alignment (z column-keyed) ⇒ align/topology guarded off.  NOT `Copy`.
#[derive(Clone)]
pub struct CatResident {
    /// This term's sampler state — the fields this term's moves MUTATE.
    pub sampled: CatSampled,
    /// This term's prior hyperparameters — fixed for a run.
    pub prior: CatPrior,
    /// This term's fixed configuration, including move WEIGHTS (a weight is not in the density).
    pub cfg: CatCfg,
}

/// `CatResident`'s sampler state — the fields this term's moves MUTATE.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct CatSampled {
    #[serde(with = "crate::engine::checkpoint::canonical_map")]
    pub z_map: FxHashMap<String, usize>, // coord-key → class-id 0..K-1 (absent ⇒ 0); growable across reassign
    pub profiles: Vec<Vec<f64>>,         // K × A profiles (class c = profiles[c]); K grows/shrinks with the DP
    pub alpha_z: f64,                    // DP concentration (mutated by the α slice)
    pub rho: Option<Vec<f64>>,           // CAT-GTR shared exchangeabilities (None ⇒ F81/Poisson; bit-identical)
}

/// `CatResident`'s prior hyperparameters — fixed for a run.
#[derive(Clone)]
pub struct CatPrior {
    pub a_pi: f64,                       // symmetric Dirichlet base-measure concentration on each profile
    pub alpha_shape: f64,                // α ~ Gamma(shape, rate) prior
    pub alpha_rate: f64,
    pub a_rho: f64,                      // CAT-GTR: symmetric Dirichlet concentration on the shared ρ simplex
}

/// `CatResident`'s fixed configuration, including move WEIGHTS (a weight is not in the density).
#[derive(Clone)]
pub struct CatCfg {
    pub base_eqm: Vec<f64>,              // base equilibrium (absent-class guard + the alphabet size A)
    pub normalize: bool,
    pub leaf_names: Option<FxHashMap<Node, String>>,
    pub aux_classes: usize,              // Neal Alg-8 auxiliary count m
    pub subsample: f64,                  // reassign per-sweep column subsample (>=1 ⇒ all, no filter rng)
    pub profile_kappa: f64,              // profileSlide Dirichlet-RW proposal concentration
    pub rho_kappa: f64,                  // rhoSlide Dirichlet-RW proposal concentration
    pub slice_width: f64,                // α slice-sampler stepping-out width
    pub w_reassign: f64,
    pub w_alpha: f64,
    pub w_profile: f64,
    pub w_rho: f64,
    pub w_profile_informed: f64,
    pub profile_informed_conc: f64,
}

impl CatResident {
    /// The per-column CAT profile-mixture log-sub reading the resident z-map (the SubFactor::Cat dispatch).
    pub(crate) fn log_sub(&self, h: &History, obs_table: &ObsTable) -> f64 {
        cat_log_sub_h(h, &self.sampled.profiles, &self.cfg.base_eqm, self.sampled.rho.as_deref(), self.cfg.normalize, self.cfg.leaf_names.as_ref(), Some(&self.sampled.z_map), None, obs_table)
    }
}

/// JSON wire form of the CAT config at the wasm boundary.  Empty string ⇒ `None`.  `profiles` is a nested
/// `K × A` array; `rho` empty ⇒ CAT-Poisson.
#[derive(serde::Serialize, serde::Deserialize, Clone)]
pub struct CatWire {
    #[serde(default)]
    pub z_map: Vec<(String, usize)>,
    pub profiles: Vec<Vec<f64>>,
    pub alpha_z: f64,
    #[serde(default)]
    pub rho: Vec<f64>,
    pub base_eqm: Vec<f64>,
    pub a_pi: f64,
    pub alpha_shape: f64,
    pub alpha_rate: f64,
    pub a_rho: f64,
    pub normalize: bool,
    #[serde(default)]
    pub leaf_names: Vec<(Node, String)>,
    pub aux_classes: usize,
    pub subsample: f64,
    pub profile_kappa: f64,
    pub rho_kappa: f64,
    pub slice_width: f64,
    pub w_reassign: f64,
    pub w_alpha: f64,
    pub w_profile: f64,
    pub w_rho: f64,
    /// T2.3: data-informed profile move weight + Dir(δ) concentration; absent in the wire ⇒ 0 / fall back to
    /// `a_pi` (TS `profileInformedConc ?? aPi`) ⇒ the pre-T2.3 CAT config is byte-identical (op not pooled).
    #[serde(default)]
    pub w_profile_informed: f64,
    #[serde(default)]
    pub profile_informed_conc: Option<f64>,
}
impl CatWire {
    pub fn to_resident(self) -> CatResident {
        let profile_informed_conc = self.profile_informed_conc.unwrap_or(self.a_pi);
        CatResident {
            sampled: CatSampled { z_map: self.z_map.into_iter().collect(), profiles: self.profiles, alpha_z: self.alpha_z, rho: if self.rho.is_empty() { None } else { Some(self.rho) } },
            prior: CatPrior { a_pi: self.a_pi, alpha_shape: self.alpha_shape, alpha_rate: self.alpha_rate, a_rho: self.a_rho },
            cfg: CatCfg { base_eqm: self.base_eqm, normalize: self.normalize, leaf_names: if self.leaf_names.is_empty() { None } else { Some(self.leaf_names.into_iter().collect()) }, aux_classes: self.aux_classes, subsample: self.subsample, profile_kappa: self.profile_kappa, rho_kappa: self.rho_kappa, slice_width: self.slice_width, w_reassign: self.w_reassign, w_alpha: self.w_alpha, w_profile: self.w_profile, w_rho: self.w_rho, w_profile_informed: self.w_profile_informed, profile_informed_conc: profile_informed_conc },
        }
    }
}

/// Parse the wasm CAT JSON (`""` ⇒ `None`; malformed ⇒ also `None`).
pub fn parse_cat_json(s: &str) -> Option<CatResident> {
    if s.is_empty() {
        return None;
    }
    serde_json::from_str::<CatWire>(s).ok().map(|w| w.to_resident())
}

/// Partitions (F2.6 within-locus category partitions) resident state (`--partition`).  The GIVEN-label
/// per-column substitution selector: each build_msa column j carries a FIXED category `labels[j]` (0..K-1,
/// from `--partition codon`/ranges), and category k evolves at relative rate `r_k = q_k/p_k` (q = the
/// sampled rate-mass simplex, p_k = the fixed category column-proportion) implemented by SCALING the branch
/// lengths by r_k (reusing the base generator's eigendecomp — exp(Q·r_k·b)).  `linked-rate` (default) shares
/// the base Q; `unlinked-gtr` gives each category its OWN GTR `Q_k=build_gtr_q(exch_k,freq_k)` ON TOP of r_k.
/// FIXED-alignment (labels column-keyed) ⇒ align/topology guarded off.  NOT `Copy`.
#[derive(Clone)]
pub struct PartitionResident {
    /// This term's sampler state — the fields this term's moves MUTATE.
    pub sampled: PartitionSampled,
    /// This term's adaptation state — kernel tuning, outside π, correct by *diminishing adaptation* (`doc/tex/main.tex:3923` et seq).  ⛔ NOT an auxiliary variable: an auxiliary is drawn per-proposal and marginalized out, these persist across iterations and enter no Hastings ratio.
    pub adapt: PartitionAdapt,
    /// This term's prior hyperparameters — fixed for a run.
    pub prior: PartitionPrior,
    /// This term's fixed configuration, including move WEIGHTS (a weight is not in the density).
    pub cfg: PartitionCfg,
}

/// `PartitionResident`'s sampler state — the fields this term's moves MUTATE.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct PartitionSampled {
    pub q: Vec<f64>,             // rate-mass simplex (length K; q_k=p_k·r_k; mutated by rateSlide); r_k=q_k/p_k
    pub freqs: Vec<Vec<f64>>,    // unlinked: per-category π_k (K×A); mutated by freqSlide
    pub exch: Vec<Vec<f64>>,     // unlinked: per-category ρ_k (K×E, scale-free); mutated by exchSlide
}

/// `PartitionResident`'s adaptation state — kernel tuning, outside π, correct by *diminishing adaptation* (`doc/tex/main.tex:3923` et seq).  ⛔ NOT an auxiliary variable: an auxiliary is drawn per-proposal and marginalized out, these persist across iterations and enter no Hastings ratio.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct PartitionAdapt {
    pub freq_kappa: f64,
    pub exch_kappa: f64,
}

/// `PartitionResident`'s prior hyperparameters — fixed for a run.
#[derive(Clone)]
pub struct PartitionPrior {
    pub delta: f64,              // symmetric Dirichlet concentration on q
    pub a_freq: f64,             // unlinked: Dirichlet concentration on each π_k
    pub a_exch: f64,             // unlinked: Dirichlet concentration on each normalised ρ_k
}

/// `PartitionResident`'s fixed configuration, including move WEIGHTS (a weight is not in the density).
#[derive(Clone)]
pub struct PartitionCfg {
    pub labels: Vec<usize>,      // per build_msa column → category 0..K-1 (GIVEN, fixed; build_msa order)
    pub p: Vec<f64>,             // category column-proportions p_k = m_k/m (fixed, derived from labels)
    pub unlinked: bool,          // unlinked-gtr ⇒ per-category own GTR; else linked-rate (shared base Q)
    pub base_q: Vec<f64>,        // the base generator (row-major A², linked-rate); unused under unlinked
    pub base_pi: Vec<f64>,       // the base equilibrium (length A)
    pub normalize: bool,
    pub rate_kappa: f64,         // rateSlide Dirichlet-RW proposal concentration
    pub w_rate: f64,
    pub w_freq: f64,
    pub w_exch: f64,
}

/// Within-locus partitions: the rate simplex plus, under `unlinked-gtr`, a per-category GTR.
/// ⚠ NESTED indices (`partition.freq{k}_{a}`) — a two-level rendering.
impl crate::engine::slots::SampledSlots for PartitionResident {
    fn slot_names(&self) -> Vec<String> {
        ["partition.rates", "partition.freqs", "partition.exch"].iter().map(|s| s.to_string()).collect()
    }
    fn sampled_slots(&self) -> crate::engine::slots::SlotList {
        use crate::engine::slots::SlotValue;
        vec![
            ("partition.rates".to_string(), SlotValue::RealArray(self.sampled.q.clone())),
            ("partition.freqs".to_string(), SlotValue::RealArray(self.sampled.freqs.iter().flatten().copied().collect())),
            ("partition.exch".to_string(), SlotValue::RealArray(self.sampled.exch.iter().flatten().copied().collect())),
        ]
    }

    fn restore_slots(&mut self, slots: &crate::engine::slots::SlotList) -> Result<(), String> {
        use crate::engine::slots::{chunked, reals};
        self.sampled.q = reals(slots, "partition.rates")?.to_vec();
        let wf = self.sampled.freqs.first().map(|r| r.len()).unwrap_or(0);
        self.sampled.freqs = chunked(reals(slots, "partition.freqs")?, wf, "partition.freqs")?;
        let we = self.sampled.exch.first().map(|r| r.len()).unwrap_or(0);
        self.sampled.exch = chunked(reals(slots, "partition.exch")?, we, "partition.exch")?;
        Ok(())
    }
    fn trace_entries(&self) -> Vec<(String, f64)> {
        let mut out: Vec<(String, f64)> =
            (0..self.sampled.q.len()).map(|k| (format!("partition.q{k}"), self.sampled.q[k])).collect();
        for (k, f) in self.sampled.freqs.iter().enumerate() {
            out.extend(f.iter().enumerate().map(|(a, v)| (format!("partition.freq{k}_{a}"), *v)));
        }
        for (k, e) in self.sampled.exch.iter().enumerate() {
            out.extend(e.iter().enumerate().map(|(a, v)| (format!("partition.exch{k}_{a}"), *v)));
        }
        out
    }
}

impl PartitionResident {
    /// The partitioned per-column log-sub reading the resident labels + rate-mass q (the SubFactor::Partition
    /// dispatch): each column peeled under its category's generator (base Q [linked] or Q_k [unlinked]) with
    /// branch lengths scaled by r_k=q_k/p_k.
    pub(crate) fn log_sub(&self, h: &History, obs_table: &ObsTable) -> f64 {
        partition_log_sub_h(h, self, obs_table)
    }
    pub(crate) fn k(&self) -> usize {
        self.cfg.p.len()
    }
}

/// JSON wire form of the partition config at the wasm boundary.  Empty string ⇒ `None`.  `freqs`/`exch` are
/// nested `K × ·` arrays (empty under linked-rate).
#[derive(serde::Serialize, serde::Deserialize, Clone)]
pub struct PartitionWire {
    pub labels: Vec<usize>,
    pub p: Vec<f64>,
    pub q: Vec<f64>,
    pub unlinked: bool,
    pub base_q: Vec<f64>,
    pub base_pi: Vec<f64>,
    #[serde(default)]
    pub freqs: Vec<Vec<f64>>,
    #[serde(default)]
    pub exch: Vec<Vec<f64>>,
    pub delta: f64,
    pub a_freq: f64,
    pub a_exch: f64,
    pub normalize: bool,
    pub rate_kappa: f64,
    pub freq_kappa: f64,
    pub exch_kappa: f64,
    pub w_rate: f64,
    pub w_freq: f64,
    pub w_exch: f64,
}
impl PartitionWire {
    pub fn to_resident(self) -> PartitionResident {
        PartitionResident {
            sampled: PartitionSampled { q: self.q, freqs: self.freqs, exch: self.exch },
            adapt: PartitionAdapt { freq_kappa: self.freq_kappa, exch_kappa: self.exch_kappa },
            prior: PartitionPrior { delta: self.delta, a_freq: self.a_freq, a_exch: self.a_exch },
            cfg: PartitionCfg { labels: self.labels, p: self.p, unlinked: self.unlinked, base_q: self.base_q, base_pi: self.base_pi, normalize: self.normalize, rate_kappa: self.rate_kappa, w_rate: self.w_rate, w_freq: self.w_freq, w_exch: self.w_exch },
        }
    }
}

/// Parse the wasm partition JSON (`""` ⇒ `None`; malformed ⇒ also `None`).
pub fn parse_partition_json(s: &str) -> Option<PartitionResident> {
    if s.is_empty() {
        return None;
    }
    serde_json::from_str::<PartitionWire>(s).ok().map(|w| w.to_resident())
}

/// Native-CLI partition label resolver — ports TS `parsePartition` + `contiguify`
/// (`ts/substmodels/partition-rate.ts`) over the BUILT-MSA column count, in the SAME `build_msa` column
/// order the partition peel (`partition_log_sub_h`) uses (`canonical_root` + `directed_topology` +
/// `postorder` + `build_msa`).  Returns `(labels[per build_msa column → category 0..K-1], K)`.  `spec` =
/// "codon" (position mod 3) or 1-based inclusive ranges "lo-hi:name,..." (uncovered columns → a trailing
/// 'rest' category).  Labels are CONTIGUIFIED (empty categories dropped + renumbered ascending), matching TS.
pub fn partition_labels(d: &HistoryData, spec: &str) -> Result<(Vec<usize>, usize), String> {
    let h = History::from_data(d);
    if h.tree.is_empty() {
        return Err("partition: empty tree".into());
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(&h, root, &dir, &post);
    parse_partition_spec(spec, msa.len())
}

/// Port of TS `parsePartition(spec, nCols)` + `contiguify`.  Pure (no History) — the column count is given.
pub(crate) fn parse_partition_spec(spec: &str, n_cols: usize) -> Result<(Vec<usize>, usize), String> {
    if n_cols == 0 {
        return Err("parsePartition: nCols must be a positive integer".into());
    }
    let s = spec.trim();
    let raw: Vec<i64> = if s == "codon" || s == "codon-position" || s == "codon123" {
        (0..n_cols).map(|i| (i % 3) as i64).collect()
    } else {
        // Explicit ranges "lo-hi:name,..." (1-based inclusive); name→idx in first-appearance order.
        let mut ordered: Vec<String> = Vec::new();
        let mut labels: Vec<i64> = vec![-1; n_cols];
        for part in s.split(',') {
            let t = part.trim();
            if t.is_empty() {
                continue;
            }
            let (range, name) = t.split_once(':').ok_or_else(|| format!("parsePartition: bad range spec '{t}' (expected 'lo-hi:name', e.g. '1-100:A')"))?;
            let (lo_s, hi_s) = range.split_once('-').ok_or_else(|| format!("parsePartition: bad range spec '{t}' (expected 'lo-hi:name', e.g. '1-100:A')"))?;
            let lo: usize = lo_s.trim().parse().map_err(|_| format!("parsePartition: bad range '{t}' (need 1 ≤ lo ≤ hi)"))?;
            let hi: usize = hi_s.trim().parse().map_err(|_| format!("parsePartition: bad range '{t}' (need 1 ≤ lo ≤ hi)"))?;
            let name = name.trim().to_string();
            if lo < 1 || hi < lo {
                return Err(format!("parsePartition: bad range '{t}' (need 1 ≤ lo ≤ hi)"));
            }
            if name.is_empty() {
                return Err(format!("parsePartition: empty category name in '{t}'"));
            }
            let idx = match ordered.iter().position(|n| n == &name) {
                Some(i) => i,
                None => {
                    ordered.push(name);
                    ordered.len() - 1
                }
            };
            for c in lo..=hi {
                if c <= n_cols {
                    labels[c - 1] = idx as i64;
                }
            }
        }
        // Uncovered columns → a trailing 'rest' category (only if any exist).
        let mut rest_idx: i64 = -1;
        let mut ordered_len = ordered.len();
        for l in labels.iter_mut() {
            if *l == -1 {
                if rest_idx == -1 {
                    rest_idx = ordered_len as i64;
                    ordered_len += 1;
                }
                *l = rest_idx;
            }
        }
        if ordered_len == 0 {
            return Err(format!("parsePartition: no categories parsed from '{spec}'"));
        }
        labels
    };
    // contiguify: used = sorted-unique raw labels; remap each to its ascending position; K = used.len().
    let mut used: Vec<i64> = raw.clone();
    used.sort_unstable();
    used.dedup();
    let labels: Vec<usize> = raw.iter().map(|&c| used.iter().position(|&u| u == c).unwrap()).collect();
    Ok((labels, used.len()))
}

/// C-mixture (immutable site-class PROFILE mixture, LG+C / `--sample-cmixture`) resident state.  The
/// substitution model is a C-class BlockyRateMatrix `Q_c = ρ·π^(c)` — classes SHARE one exchangeability
/// vector ρ and differ only in their equilibria π^(c) — folded into the canonical `mix.*` slots (NOT a
/// factorOverride; scored via the profile-mixture augmented peel).  Three data-informed block-Gibbs moves
/// (Holmes-Rubin mixture E-step): mixing weights (Dir(α_w+n_c)), per-class profile (uniformization-Dirichlet
/// sub-simplex block), shared-ρ (pooled Gamma block, default off).  Mutually exclusive with the other
/// substitution owners.  NOT `Copy`.
#[derive(Clone)]
pub struct CMixtureResident {
    /// This term's sampler state — the fields this term's moves MUTATE.
    pub sampled: CMixtureSampled,
    /// This term's adaptation state — kernel tuning, outside π, correct by *diminishing adaptation* (`doc/tex/main.tex:3923` et seq).  ⛔ NOT an auxiliary variable: an auxiliary is drawn per-proposal and marginalized out, these persist across iterations and enter no Hastings ratio.
    pub adapt: CMixtureAdapt,
    /// This term's prior hyperparameters — fixed for a run.
    pub prior: CMixturePrior,
    /// This term's fixed configuration, including move WEIGHTS (a weight is not in the density).
    pub cfg: CMixtureCfg,
}

/// `CMixtureResident`'s sampler state — the fields this term's moves MUTATE.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct CMixtureSampled {
    pub weights: Vec<f64>,           // C class weights (mutated by weightGibbs)
    pub frequencies: Vec<Vec<f64>>,  // C × A per-class equilibria π^(c) (mutated by profileGibbs)
    pub exchangeabilities: Vec<f64>, // shared ρ, length A(A−1)/2 (mutated by exchGibbs)
}

/// `CMixtureResident`'s adaptation state — kernel tuning, outside π, correct by *diminishing adaptation* (`doc/tex/main.tex:3923` et seq).  ⛔ NOT an auxiliary variable: an auxiliary is drawn per-proposal and marginalized out, these persist across iterations and enter no Hastings ratio.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct CMixtureAdapt {
    pub profile_k: usize,
    pub profile_s: f64,
    pub profile_n_adapt: i64,
    pub profile_last_tput: f64,
    pub profile_k_dir: i64,
    pub exch_k: usize,
    pub profile_win: (u32, u32),
    pub exch_win: (u32, u32),
}

/// `CMixtureResident`'s prior hyperparameters — fixed for a run.
#[derive(Clone)]
pub struct CMixturePrior {
    pub alpha_w: f64,                // symmetric Dirichlet prior concentration on the weights
    pub a_pi: f64,                   // Dirichlet prior pseudocount on each class's π^(c)
    pub a_rho: f64,                  // Gamma prior shape on each shared exchangeability
    pub b_rho: f64,                  // Gamma prior rate on each shared exchangeability
}

/// `CMixtureResident`'s fixed configuration, including move WEIGHTS (a weight is not in the density).
#[derive(Clone)]
pub struct CMixtureCfg {
    pub normalize: bool,             // per-class unit-rate normalisation
    pub a: usize,                    // alphabet size A
    pub w_weight: f64,
    pub w_profile: f64,
    pub w_exch: f64,
    pub class_q_raw: Vec<Vec<f64>>,
}

impl CMixtureResident {
    /// The profile-mixture log-sub (the SubFactor::CMixture dispatch): `Σ_col log Σ_c w_c·f_c(col)` over the
    /// C class generators `Q_c=build_gtr_q(ρ,π^(c))`, the C-block augmented Felsenstein == TS computeLogSub
    /// on the folded BlockyRateMatrix.
    pub(crate) fn log_sub(&self, h: &History, obs_table: &ObsTable) -> f64 {
        cmixture_log_sub_h(h, self, obs_table)
    }
    pub(crate) fn c(&self) -> usize {
        self.sampled.weights.len()
    }
    /// The per-class generators.  With a loaded-RAW `class_q_raw` (fixed-cmixture base) return it verbatim —
    /// bit-matching TS's loaded `getClassDense(c)` (the extract→`build_gtr_q` rebuild is ~1e-15 off the loaded
    /// raw Q for empirical mixtures like lg-c10).  Else (sampling path) rebuild `Q_c = build_gtr_q(ρ, π^(c),
    /// normalize)` — == TS `mixtureRateMatrixFromSlots` `buildGtrRateMatrix(exch, π^(c), normalize)`.
    pub(crate) fn class_qs(&self) -> Vec<Vec<f64>> {
        if !self.cfg.class_q_raw.is_empty() {
            return self.cfg.class_q_raw.clone();
        }
        self.sampled.frequencies
            .iter()
            .map(|pi_c| crate::kernels::block_gibbs::build_gtr_q(&self.sampled.exchangeabilities, pi_c, self.cfg.normalize))
            .collect()
    }
}

/// JSON wire form of the C-mixture config at the wasm boundary.  Empty string ⇒ `None`.  `frequencies` is a
/// nested `C × A` array; `exchangeabilities` is the shared length-A(A−1)/2 vector.
/// (`Serialize` is used by the native `--sample-tkfdp` path to build the `tkfdp.cmixture_json` string from a
/// loaded C-mixture model — the snake_case field keys round-trip exactly through `parse_cmixture_json`.)
#[derive(serde::Serialize, serde::Deserialize, Clone)]
pub struct CMixtureWire {
    pub weights: Vec<f64>,
    pub frequencies: Vec<Vec<f64>>,
    pub exchangeabilities: Vec<f64>,
    pub normalize: bool,
    pub a: usize,
    pub alpha_w: f64,
    pub a_pi: f64,
    pub a_rho: f64,
    pub b_rho: f64,
    pub w_weight: f64,
    pub w_profile: f64,
    pub w_exch: f64,
    pub profile_k: usize,
    pub profile_s: f64,
    pub exch_k: usize,
    /// OPTIONAL loaded-raw per-class Q (row-major A·A each).  Absent/empty ⇒ rebuild from exch/freq (the
    /// `--sample-cmixture` round-trip path, unchanged).  Set only by the fixed-cmixture TKF-DP path so the
    /// engine scores with the loaded raw Q (bit-matching TS's loaded `getClassDense`).
    #[serde(default)]
    pub class_q: Vec<Vec<f64>>,
}
impl CMixtureWire {
    pub fn to_resident(self) -> CMixtureResident {
        // Clamp the adaptive block sizes / concentration to the TS operator-constructor bounds
        // (MixProfileOperator: K∈[2,A], S≥2; MixExchOperator: K∈[1,numPairs]) so a chain starts where TS does.
        let a = self.a;
        let num_pairs = (a * (a.saturating_sub(1)) / 2).max(1);
        CMixtureResident {
            sampled: CMixtureSampled { weights: self.weights, frequencies: self.frequencies, exchangeabilities: self.exchangeabilities },
            adapt: CMixtureAdapt { profile_k: self.profile_k.clamp(2, a.max(2)), profile_s: self.profile_s.max(2.0), profile_n_adapt: 0, profile_last_tput: -1.0, profile_k_dir: 1, exch_k: self.exch_k.clamp(1, num_pairs), profile_win: (0, 0), exch_win: (0, 0) },
            prior: CMixturePrior { alpha_w: self.alpha_w, a_pi: self.a_pi, a_rho: self.a_rho, b_rho: self.b_rho },
            cfg: CMixtureCfg { normalize: self.normalize, a: a, w_weight: self.w_weight, w_profile: self.w_profile, w_exch: self.w_exch, class_q_raw: self.class_q },
        }
    }
}

/// Parse the wasm C-mixture JSON (`""` ⇒ `None`; malformed ⇒ also `None`).
pub fn parse_cmixture_json(s: &str) -> Option<CMixtureResident> {
    if s.is_empty() {
        return None;
    }
    serde_json::from_str::<CMixtureWire>(s).ok().map(|w| w.to_resident())
}

/// ★★ **W12-110 — the partition SPEC PARSER (`ts/__tests__/partition-rate.test.ts`'s
/// `parsePartition` describe).**
///
/// ⛔ `config.rs` had no test module for this; `parse_partition_spec` had zero test callers, despite
/// being the function that decides which COLUMN gets which rate — a mis-parse silently assigns the
/// wrong evolutionary rate to every site and still produces a finite, plausible likelihood.
///
/// ⚠ The port returns `(labels, k)` where the reference returns `{labels, names}`.  The NAMES are a
/// display concern the engine has no use for, so what is asserted is the label VECTOR (the thing the
/// likelihood reads) plus the CATEGORY COUNT — and the count is what carries the reference's
/// contiguous-relabel and first-appearance-order claims, since both are statements about how many
/// distinct categories survive and in what order the labels number them.

/// The `SiteOmegaResident` state as the reference's SLOT VOCABULARY.  ⚠ `trace_entries` is EMPTY and that is
/// BY CONSTRUCTION, not an omission: this is one of the six residents the resident split measured as
/// carrying sampler state while contributing no trace column, which is exactly why the checkpoint
/// declaration and the trace declaration had to become two different lists.
impl crate::engine::slots::SampledSlots for SiteOmegaResident {
    fn slot_names(&self) -> Vec<String> {
        ["site.omegaClass", "siteOmega.weights"].iter().map(|s| s.to_string()).collect()
    }
    fn sampled_slots(&self) -> crate::engine::slots::SlotList {
        use crate::engine::slots::SlotValue;
        // ⛔ SORTED + stringified: the reference's StringMap is `Map<string, string>`, and a
        // serialised slot with a hash-order iteration is the canonical-enumeration defect
        // ([[canonical-enumeration-ledger-reproducibility]]).
        let z: Vec<(String, String)> =
            self.sampled.z_map.iter().map(|(k, v)| (k.clone(), v.to_string())).collect();
        // ⚠ ordered by `sort_js_object_keys` at construction — see its doc.
        vec![
            ("site.omegaClass".to_string(), SlotValue::string_map(z)),
            ("siteOmega.weights".to_string(), SlotValue::RealArray(self.sampled.weights.clone())),
        ]
    }

    fn restore_slots(&mut self, slots: &crate::engine::slots::SlotList) -> Result<(), String> {
        use crate::engine::slots::{class_map, reals};
        self.sampled.z_map = class_map(slots, "site.omegaClass")?;
        self.sampled.weights = reals(slots, "siteOmega.weights")?.to_vec();
        Ok(())
    }
    fn trace_entries(&self) -> Vec<(String, f64)> {
        Vec::new()
    }
}

/// The `SiteNuResident` state as the reference's SLOT VOCABULARY.  ⚠ `trace_entries` is EMPTY and that is
/// BY CONSTRUCTION, not an omission: this is one of the six residents the resident split measured as
/// carrying sampler state while contributing no trace column, which is exactly why the checkpoint
/// declaration and the trace declaration had to become two different lists.
impl crate::engine::slots::SampledSlots for SiteNuResident {
    fn slot_names(&self) -> Vec<String> {
        ["site.nuClass", "siteNu.weights"].iter().map(|s| s.to_string()).collect()
    }
    fn sampled_slots(&self) -> crate::engine::slots::SlotList {
        use crate::engine::slots::SlotValue;
        // ⛔ SORTED + stringified: the reference's StringMap is `Map<string, string>`, and a
        // serialised slot with a hash-order iteration is the canonical-enumeration defect
        // ([[canonical-enumeration-ledger-reproducibility]]).
        let z: Vec<(String, String)> =
            self.sampled.z_map.iter().map(|(k, v)| (k.clone(), v.to_string())).collect();
        // ⚠ ordered by `sort_js_object_keys` at construction — see its doc.
        vec![
            ("site.nuClass".to_string(), SlotValue::string_map(z)),
            ("siteNu.weights".to_string(), SlotValue::RealArray(self.sampled.weights.clone())),
        ]
    }

    fn restore_slots(&mut self, slots: &crate::engine::slots::SlotList) -> Result<(), String> {
        use crate::engine::slots::{class_map, reals};
        self.sampled.z_map = class_map(slots, "site.nuClass")?;
        self.sampled.weights = reals(slots, "siteNu.weights")?.to_vec();
        Ok(())
    }
    fn trace_entries(&self) -> Vec<(String, f64)> {
        Vec::new()
    }
}

/// The `BranchSiteOmegaResident` state as the reference's SLOT VOCABULARY.  ⚠ `trace_entries` is EMPTY and that is
/// BY CONSTRUCTION, not an omission: this is one of the six residents the resident split measured as
/// carrying sampler state while contributing no trace column, which is exactly why the checkpoint
/// declaration and the trace declaration had to become two different lists.
impl crate::engine::slots::SampledSlots for BranchSiteOmegaResident {
    fn slot_names(&self) -> Vec<String> {
        ["branchSite.siteClass", "branchSite.weights", "branchSite.omegas"].iter().map(|s| s.to_string()).collect()
    }
    fn sampled_slots(&self) -> crate::engine::slots::SlotList {
        use crate::engine::slots::SlotValue;
        // ⛔ SORTED + stringified: the reference's StringMap is `Map<string, string>`, and a
        // serialised slot with a hash-order iteration is the canonical-enumeration defect
        // ([[canonical-enumeration-ledger-reproducibility]]).
        let z: Vec<(String, String)> =
            self.sampled.z_map.iter().map(|(k, v)| (k.clone(), v.to_string())).collect();
        // ⚠ ordered by `sort_js_object_keys` at construction — see its doc.
        vec![
            ("branchSite.siteClass".to_string(), SlotValue::string_map(z)),
            ("branchSite.weights".to_string(), SlotValue::RealArray(self.sampled.weights.clone())),
            // ⛔ ORDER IS THE REFERENCE'S: `[omega0, omega2]`, as `sampleInitial` writes
            // `[cfg.initialOmegas[0], cfg.initialOmegas[1]]`.  A swap here is a silently different
            // model (omega2 is the >=1 positive-selection class), not a cosmetic difference.
            ("branchSite.omegas".to_string(),
             SlotValue::RealArray(vec![self.sampled.omega0, self.sampled.omega2])),
        ]
    }

    fn restore_slots(&mut self, slots: &crate::engine::slots::SlotList) -> Result<(), String> {
        use crate::engine::slots::{class_map, reals};
        self.sampled.z_map = class_map(slots, "branchSite.siteClass")?;
        self.sampled.weights = reals(slots, "branchSite.weights")?.to_vec();
        // ⛔ ORDER IS THE REFERENCE'S `[omega0, omega2]` — a swap is a silently different model,
        // since omega2 is the >=1 positive-selection class.  The arity is CHECKED, not assumed.
        match reals(slots, "branchSite.omegas")? {
            [o0, o2] => {
                self.sampled.omega0 = *o0;
                self.sampled.omega2 = *o2;
            }
            other => {
                return Err(format!(
                    "slot 'branchSite.omegas' has {} element(s), expected [omega0, omega2]",
                    other.len()
                ))
            }
        }
        Ok(())
    }
    fn trace_entries(&self) -> Vec<(String, f64)> {
        Vec::new()
    }
}

/// The `MutSelSitesResident` state as the reference's SLOT VOCABULARY.  ⚠ `trace_entries` is EMPTY and that is
/// BY CONSTRUCTION, not an omission: this is one of the six residents the resident split measured as
/// carrying sampler state while contributing no trace column, which is exactly why the checkpoint
/// declaration and the trace declaration had to become two different lists.
impl crate::engine::slots::SampledSlots for MutSelSitesResident {
    fn slot_names(&self) -> Vec<String> {
        ["site.mutselClass", "siteMutsel.weights", "siteMutsel.fitness"].iter().map(|s| s.to_string()).collect()
    }
    fn sampled_slots(&self) -> crate::engine::slots::SlotList {
        use crate::engine::slots::SlotValue;
        // ⛔ SORTED + stringified: the reference's StringMap is `Map<string, string>`, and a
        // serialised slot with a hash-order iteration is the canonical-enumeration defect
        // ([[canonical-enumeration-ledger-reproducibility]]).
        let z: Vec<(String, String)> =
            self.sampled.z_map.iter().map(|(k, v)| (k.clone(), v.to_string())).collect();
        // ⚠ ordered by `sort_js_object_keys` at construction — see its doc.
        vec![
            ("site.mutselClass".to_string(), SlotValue::string_map(z)),
            ("siteMutsel.weights".to_string(), SlotValue::RealArray(self.sampled.weights.clone())),
            // the per-class profiles FLATTENED, the `cat.profiles` convention in this same file
            ("siteMutsel.fitness".to_string(),
             SlotValue::RealArray(self.sampled.profiles.iter().flatten().copied().collect())),
        ]
    }

    fn restore_slots(&mut self, slots: &crate::engine::slots::SlotList) -> Result<(), String> {
        use crate::engine::slots::{chunked, class_map, reals};
        self.sampled.z_map = class_map(slots, "site.mutselClass")?;
        self.sampled.weights = reals(slots, "siteMutsel.weights")?.to_vec();
        let w = self.sampled.profiles.first().map(|r| r.len()).unwrap_or(0);
        self.sampled.profiles =
            chunked(reals(slots, "siteMutsel.fitness")?, w, "siteMutsel.fitness")?;
        Ok(())
    }
    fn trace_entries(&self) -> Vec<(String, f64)> {
        Vec::new()
    }
}


// ⛔ PLACEMENT IS LOAD-BEARING: this block sits ABOVE the file's first column-0 `#[cfg(test)]`.
//   Every source census (`engine::source_census::production_src`) truncates a file there, so a
//   resident declared below the cut compiles and runs correctly while being INVISIBLE to
//   `every_checkpoint_resident_can_declare_its_state` and its siblings — the I7a trap, hit for the
//   third time in this estate when this very block was first appended at EOF.  The repair is
//   correct PLACEMENT, never a smarter predicate.
/// ★ The MixFrag fragtype-mixture RESIDENT — added 2026-12-26 to close the last `--checkpoint`
/// capability gap (row 16 of the W6.B burn-down).  Before it, MixFrag's state lived as FOUR loose
/// `EngineState` fields (`mixfrag`, `mixfrag_sample`, `mixfrag_sigma`, `mixfrag_window`) with no
/// resident to hang a `SampledSlots` impl on, so `capture_sampled_slots()` carried NOTHING for it
/// and a `--sample-mixfrag` resume silently restarted the mixture from the start value while the
/// rng stream continued.
///
/// ⛔ THE SLOT IS DECLARED ONLY WHEN THE MIXTURE IS SAMPLED, and that is the reference's own shape
/// rather than a convenience: `mixfragSamplingTarget` owns `mixfrag.mixture`, while the FIXED
/// `mixfragIndelTarget` (`--mixfrag`) registers NO slot at all.  A fixed mixture is CONFIGURATION
/// rebuilt from argv, and adopting it from a checkpoint would let a checkpoint silently override
/// the user's flags — the `gtr.normalize` distinction I7c drew, applied to an indel owner.
pub struct MixFragResident {
    /// The chain's POSITION: the mixture itself.  Sampled iff `cfg.sample.is_some()`.
    pub sampled: MixFragSampled,
    /// The two slides' adaptive widths + their acceptance windows (the iter-99 σ-adapt source).
    pub adapt: MixFragAdapt,
    /// Fixed configuration.  `sample: None` ⇒ the FIXED `--mixfrag` override (no slot, no slides).
    pub cfg: MixFragResCfg,
}

/// `MixFragResident`'s sampler state — the chain's POSITION.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct MixFragSampled {
    pub mixture: crate::models::mixfrag::MixFragMixture,
}

/// `MixFragResident`'s adaptation state: per-slide σ `[ext, weight]` + `[(proposed, accepted); 2]`.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct MixFragAdapt {
    pub sigma: [f64; 2],
    pub window: [(u32, u32); 2],
}

/// `MixFragResident`'s fixed configuration.
#[derive(Clone)]
pub struct MixFragResCfg {
    pub sample: Option<MixFragSampleCfg>,
}

impl crate::engine::slots::SampledSlots for MixFragResident {
    fn slot_names(&self) -> Vec<String> {
        // ⛔ EMPTY for a FIXED `--mixfrag` — see the type doc.  Not a clamp: it is what the
        //   reference's two terms do, and the census compares this list to `sampled_slots()`'s keys.
        if self.cfg.sample.is_some() { vec!["mixfrag.mixture".into()] } else { Vec::new() }
    }
    fn sampled_slots(&self) -> crate::engine::slots::SlotList {
        let mut out = crate::engine::slots::SlotList::new();
        if self.cfg.sample.is_some() {
            // The reference's own packing (`mixtureToSlot`): [r_1..r_F, w_1..w_F], length 2F.
            let m = &self.sampled.mixture;
            let mut v = m.exts.clone();
            v.extend_from_slice(&m.weights);
            out.push(("mixfrag.mixture".into(), crate::engine::slots::SlotValue::RealArray(v)));
        }
        out
    }
    fn restore_slots(&mut self, slots: &crate::engine::slots::SlotList) -> Result<(), String> {
        if self.cfg.sample.is_none() { return Ok(()); }
        for (name, val) in slots {
            if name != "mixfrag.mixture" { continue; }
            if let crate::engine::slots::SlotValue::RealArray(v) = val {
                // `slotToMixture`: the first half are the extensions, the second the weights.
                assert!(v.len() % 2 == 0 && !v.is_empty(),
                    "mixfrag.mixture must be [r_1..r_F, w_1..w_F] (even, non-empty), got {}", v.len());
                let f = v.len() / 2;
                self.sampled.mixture.exts = v[..f].to_vec();
                self.sampled.mixture.weights = v[f..].to_vec();
            }
        }
        Ok(())
    }
    fn trace_entries(&self) -> Vec<(String, f64)> { Vec::new() }
}

#[cfg(test)]
mod partition_spec_tests {
    use super::*;

    /// TS `codon-position: column i → i mod 3`.
    #[test]
    fn a_codon_partition_labels_by_column_modulo_three() {
        let (labels, k) = parse_partition_spec("codon", 9).expect("codon/9");
        assert_eq!(labels, vec![0, 1, 2, 0, 1, 2, 0, 1, 2]);
        assert_eq!(k, 3);
        // All three documented spellings must agree — they are one behaviour, not three.
        for alias in ["codon-position", "codon123"] {
            assert_eq!(parse_partition_spec(alias, 9).expect(alias), (labels.clone(), 3), "alias {alias}");
        }
    }

    /// TS `codon-position with < 3 columns drops empty positions (contiguous relabel)`.
    ///
    /// ⛔ The CONTIGUITY is the point: an empty category would leave a gap in the label space, and
    /// every consumer (`p_k = m_k/m`, the length-K rate simplex, the per-category prefels map) indexes
    /// by label.  A non-contiguous labelling gives a category with `p_k = 0`, hence `r_k = q_k/0`.
    #[test]
    fn an_underfull_codon_partition_relabels_contiguously() {
        assert_eq!(parse_partition_spec("codon", 2).expect("codon/2"), (vec![0, 1], 2));
        assert_eq!(parse_partition_spec("codon", 1).expect("codon/1"), (vec![0], 1));
    }

    /// TS `explicit ranges: 1-based inclusive, first-appearance category order`.
    ///
    /// ⚠ 1-BASED INCLUSIVE is load-bearing and silent if wrong: an off-by-one shifts every category
    /// boundary by one column, which no likelihood check would flag.
    #[test]
    fn explicit_ranges_are_one_based_inclusive_and_numbered_by_first_appearance() {
        let (labels, k) = parse_partition_spec("1-3:gene1,4-6:gene2,7-9:gene1", 9).expect("ranges");
        assert_eq!(labels, vec![0, 0, 0, 1, 1, 1, 0, 0, 0]);
        assert_eq!(k, 2, "the re-used name gene1 opened a second category");
    }

    /// TS `uncovered columns fall into a trailing "rest" category`.
    #[test]
    fn uncovered_columns_fall_into_a_trailing_category() {
        let (labels, k) = parse_partition_spec("1-2:stem,5-6:stem", 6).expect("stem");
        assert_eq!(labels, vec![0, 0, 1, 1, 0, 0]);
        assert_eq!(k, 2, "the uncovered columns did not form their own category");
        // ...and a spec that covers EVERYTHING opens no trailing category.
        let (_, k_full) = parse_partition_spec("1-6:all", 6).expect("all");
        assert_eq!(k_full, 1, "a fully-covered spec invented a trailing category");
    }

    /// TS `rejects malformed range specs` — all four, each asserted to FAIL rather than to produce a
    /// degenerate labelling.
    ///
    /// ⛔ A parser that silently treated `5-1:x` as empty, or `abc` as "one category covering
    /// everything", would run a chain with the wrong partition and no diagnostic anywhere.
    #[test]
    fn every_malformed_spec_is_refused() {
        for bad in ["abc", "5-1:x", "1-2:"] {
            assert!(parse_partition_spec(bad, 4).is_err(), "spec {bad:?} was accepted");
        }
        assert!(parse_partition_spec("codon", 0).is_err(), "nCols = 0 was accepted");

        // ⚠ **THE EMPTY SPEC IS *NOT* MALFORMED, and I had to measure the reference to find out.**
        // I added `""` to the list above on the assumption that an empty spec is a user error; ✔ the
        // reference ACCEPTS it, returning one all-covering `rest` category
        // (`{labels:[0,0,0,0], names:['rest']}`).  That falls straight out of its
        // uncovered-columns rule — with no ranges given, every column is uncovered — so refusing it
        // here would be a NARROWING, not a tightening.  Pinned at the agreeing value so neither tier
        // can drift onto my wrong assumption.
        assert_eq!(
            parse_partition_spec("", 4).expect("the empty spec must be ACCEPTED, as the reference accepts it"),
            (vec![0, 0, 0, 0], 1)
        );
    }

    /// ★ **EVERY LABEL IS IN RANGE AND EVERY CATEGORY IS OCCUPIED, on every spec form.**  The
    /// reference does not state this; it is the invariant the four cells above collectively imply and
    /// that every consumer depends on (`p_k = 0` ⇒ a division by zero in the rate reparameterisation).
    #[test]
    fn the_labelling_is_always_a_surjection_onto_zero_to_k_minus_one() {
        let cases: &[(&str, usize)] = &[
            ("codon", 9), ("codon", 2), ("codon", 1),
            ("1-3:gene1,4-6:gene2,7-9:gene1", 9),
            ("1-2:stem,5-6:stem", 6),
            ("1-6:all", 6),
            ("3-4:mid", 7),
        ];
        for &(spec, n) in cases {
            let (labels, k) = parse_partition_spec(spec, n).unwrap_or_else(|e| panic!("{spec}/{n}: {e}"));
            assert_eq!(labels.len(), n, "{spec}/{n}: {} labels for {n} columns", labels.len());
            assert!(labels.iter().all(|&l| l < k), "{spec}/{n}: a label is >= k = {k}");
            for c in 0..k {
                assert!(labels.contains(&c), "{spec}/{n}: category {c} is EMPTY — p_c would be 0");
            }
        }
    }
}

// ★ The CHECKPOINT pair for this file's residents, generated from ONE field list each so the
// capture and the restore cannot disagree about which groups travel.  See
// `engine::checkpoint` for the rule and `engine::residents` for the census that checks it.
crate::impl_resident_state!(GtrModel, sampled, adapt);
crate::impl_resident_state!(Gy94Model, sampled, adapt);
crate::impl_resident_state!(RaserModel, sampled, adapt);
crate::impl_resident_state!(MutSelModel, sampled, adapt);
crate::impl_resident_state!(SiteOmegaResident, sampled);
crate::impl_resident_state!(BranchOmegaResident, sampled, adapt);
crate::impl_resident_state!(BranchSiteOmegaResident, sampled, adapt);
crate::impl_resident_state!(MutSelSitesResident, sampled, adapt);
crate::impl_resident_state!(CatResident, sampled);
crate::impl_resident_state!(PartitionResident, sampled, adapt);
crate::impl_resident_state!(CMixtureResident, sampled, adapt);
crate::impl_resident_state!(SiteNuResident, sampled);
crate::impl_resident_state!(MixFragResident, sampled, adapt);







/// ★ The folded rate mixture's INITIAL α draw, extracted so the chain seeder and the coupled
/// `--families` driver share ONE derivation rather than each spelling the inverse-CDF by hand.
///
/// ⛔ It is a SINGLE `rng.random()`, and the count is load-bearing: the reference draws α once per
/// *term* on its seeding stream, so a second draw here would re-phase every later move.  The
/// `max(1e-300)` floor is the reference's own (`Math.max(1e-300, rng())`), guarding `ln 0`.
pub fn draw_initial_gamma_alpha(rng: &mut crate::numerics::rng::MersenneTwister, prior_rate: f64) -> f64 {
    use crate::numerics::detm::DetMath;
    let u = rng.random().max(1e-300);
    -u.dln() / prior_rate
}

/// The folded rate mixture's INITIAL `p_inv` draw — `Beta(a, b)` as the ratio of two Gammas, which is
/// how the reference draws it, so the TWO gamma draws (not one beta draw) are the rng signature.
pub fn draw_initial_pinv(rng: &mut crate::numerics::rng::MersenneTwister, beta_a: f64, beta_b: f64) -> f64 {
    let x = crate::kernels::block_gibbs::sample_gamma_dirichlet(beta_a, rng);
    let y = crate::kernels::block_gibbs::sample_gamma_dirichlet(beta_b, rng);
    x / (x + y)
}
